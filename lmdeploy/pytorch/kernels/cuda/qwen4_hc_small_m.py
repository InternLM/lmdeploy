# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vLLM Qwen4 small-M up/mix kernel specialized for 35B-A3B on SM90.

Adapted from vLLM's qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py
at f5a4f7dd22f8dffb19d42c4c47365b21b886e2b0.
"""

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32
from cutlass.cute import Tensor
from cutlass.cute.runtime import make_fake_tensor

_STREAMS = 4
_HIDDEN = 2048
_RANK = 256
_COLUMNS = 16
_GROUP_ROWS = 8
_THREADS = 32 * _STREAMS


class _HcUpGateMixSmallM:

    def __init__(self, row_groups_per_cta: int):
        self.row_groups_per_cta = row_groups_per_cta

    @cute.jit
    def __call__(self, low: Tensor, xn: Tensor, weight: Tensor, out: Tensor, stream: CUstream):
        rows_per_cta = _GROUP_ROWS * self.row_groups_per_cta
        self.kernel(low, xn, weight, out).launch(
            grid=(_HIDDEN // _COLUMNS, cute.ceil_div(low.shape[0], rows_per_cta), 1),
            block=(_THREADS, 1, 1), stream=stream, min_blocks_per_mp=4)

    @cute.kernel
    def kernel(self, low: Tensor, inputs: Tensor, weight: Tensor, out: Tensor):
        row_groups_per_cta: cutlass.Constexpr = self.row_groups_per_cta
        rows_per_cta: cutlass.Constexpr = _GROUP_ROWS * row_groups_per_cta
        dtype = low.element_type
        rows = low.shape[0]
        k_tiles = _RANK // 32
        # The padding shifts alternate shared-memory rows by 16 banks.
        smem_row_stride = _RANK + 32
        allocator = cutlass.memory.SmemAllocator()
        shared_bytes = max(rows_per_cta * smem_row_stride * 2, _STREAMS * rows_per_cta * _COLUMNS * 4)
        shared = allocator.allocate_array(cutlass.Uint8, shared_bytes, byte_alignment=16)
        staged_low = cute.make_tensor(
            cute.recast_ptr(shared, dtype=dtype),
            cute.make_layout((rows_per_cta, _RANK), stride=(smem_row_stride, 1)))
        staged_vectors = cute.logical_divide(staged_low, (None, 8))
        low_vectors = cute.logical_divide(low, (None, 8))
        # Once the MMAs finish, reuse the low-rank staging memory for the four products.
        gated_values = cute.make_tensor(
            cute.recast_ptr(shared, dtype=Float32),
            cute.make_layout((_STREAMS, rows_per_cta, _COLUMNS), stride=(rows_per_cta * _COLUMNS, _COLUMNS, 1)))

        thread_id, _, _ = cute.arch.thread_idx()
        column_tile, row_tile, _ = cute.arch.block_idx()
        stream_id = cute.arch.make_warp_uniform(thread_id // 32)
        lane_id = thread_id % 32
        lane_group = lane_id // 4
        lane_in_group = lane_id % 4
        first_column = column_tile * _COLUMNS
        first_row = row_tile * rows_per_cta

        # Each warp handles one stream. Each lane loads eight contiguous values
        # from both of its weight rows for each 32-wide rank tile.
        stream_column = stream_id * _HIDDEN + first_column + lane_group
        offset = weight.layout((stream_column, lane_in_group * 8))
        lane_weight = cute.make_tensor(
            weight.iterator + cute.assume(offset, divby=8),
            cute.make_layout((8, 2, k_tiles), stride=(1, 8 * _RANK, 32)))
        weight_regs = cute.make_rmem_tensor((8, 2, k_tiles), dtype)
        load_weight = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), dtype, num_bits_per_copy=128,
                                          l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE)
        cute.copy(load_weight, lane_weight, weight_regs)
        # MMA A alternates value pairs from the two hidden rows. Its two K halves
        # take the first and last four values of each lane's vector, respectively.
        mma_weights = cute.make_tensor(weight_regs.iterator,
                                       cute.make_layout(((2, 2, 2), 2, k_tiles), stride=((1, 8, 2), 4, 16)))
        load_low = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
                                       dtype, num_bits_per_copy=128)
        copy_vector = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
        copy_pair = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=32)
        mma = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(dtype, Float32, (16, 8, 16)))

        vectors_per_row = _RANK // 8
        tile_vectors = rows_per_cta * vectors_per_row
        for step in cutlass.range_constexpr(cute.ceil_div(tile_vectors, _THREADS)):
            vector = step * _THREADS + thread_id
            tile_row = vector // vectors_per_row
            token = first_row + tile_row
            if (vector < tile_vectors) & (token < rows):
                column = vector % vectors_per_row
                cute.copy(load_low, low_vectors[token, (None, column)], staged_vectors[tile_row, (None, column)])
        cute.arch.cp_async_commit_group()

        stream_values = []
        for row_group in cutlass.range_constexpr(row_groups_per_cta):
            for index in cutlass.range_constexpr(4):
                tile_row = _GROUP_ROWS * row_group + 2 * lane_in_group + (index & 1)
                token = cute.min(first_row + tile_row, rows - 1)
                column = stream_column + 8 * (index >> 1)
                stream_values.append(Float32(inputs[token, column]))
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        accumulators = []
        for _ in cutlass.range_constexpr(row_groups_per_cta):
            acc = cute.make_rmem_tensor(4, Float32)
            acc.fill(0.0)
            accumulators.append(acc)
        for k_tile in cutlass.range_constexpr(k_tiles):
            for row_group in cutlass.range_constexpr(row_groups_per_cta):
                tile_row = _GROUP_ROWS * row_group + lane_group
                low_vector = cute.make_rmem_tensor(8, dtype)
                cute.copy(copy_vector, staged_vectors[tile_row, (None, k_tile * 4 + lane_in_group)], low_vector)
                acc = accumulators[row_group]
                for half in cutlass.range_constexpr(2):
                    weight_fragment = cute.make_rmem_tensor(8, dtype)
                    cute.copy(copy_pair, mma_weights[None, half, k_tile], weight_fragment)
                    low_fragment = cute.make_tensor(low_vector.iterator + 4 * half, 4)
                    cute.mma_atom_call(mma, acc, weight_fragment, low_fragment, acc)
        cute.arch.sync_threads()

        # Keep the GEMM accumulator and weighted products in FP32 through the
        # ordered stream sum. Invalid token rows are masked at the final store.
        for row_group in cutlass.range_constexpr(row_groups_per_cta):
            acc = accumulators[row_group]
            for index in cutlass.range_constexpr(4):
                tile_row = _GROUP_ROWS * row_group + 2 * lane_in_group + (index & 1)
                column = lane_group + 8 * (index >> 1)
                gate = cute.math.rcp(1.0 + cute.math.exp(-acc[index]), approx=True)
                gated_values[stream_id, tile_row, column] = gate * stream_values[4 * row_group + index]
        cute.arch.sync_threads()

        for step in cutlass.range_constexpr(cute.ceil_div(rows_per_cta * _COLUMNS, _THREADS)):
            idx = step * _THREADS + thread_id
            tile_row = idx // _COLUMNS
            column = idx % _COLUMNS
            row = first_row + tile_row
            if row < rows:
                total = gated_values[0, tile_row, column]
                for stream in cutlass.range_constexpr(1, _STREAMS):
                    total += gated_values[stream, tile_row, column]
                out[row, first_column + column] = dtype(total * (1.0 / _STREAMS))


def build_hc_up_gate_mix_small_m(device: torch.device):
    """Compile once per device with a symbolic token count and the current CUDA
    stream."""
    width = _STREAMS * _HIDDEN
    compiled = {}
    for row_groups_per_cta in (1, 2, 4):
        rows = cute.sym_int()
        with torch.cuda.device(device):
            compiled[row_groups_per_cta] = cute.compile(
                _HcUpGateMixSmallM(row_groups_per_cta),
                make_fake_tensor(BFloat16, (rows, _RANK), (cute.sym_int64(divisibility=8), 1), assumed_align=16),
                make_fake_tensor(BFloat16, (rows, width), (width, 1), assumed_align=2),
                make_fake_tensor(BFloat16, (width, _RANK), (_RANK, 1), assumed_align=16),
                make_fake_tensor(BFloat16, (rows, _HIDDEN), (_HIDDEN, 1), assumed_align=16),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options='--enable-tvm-ffi')

    def up_gate_mix(low: torch.Tensor, xn: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = xn.new_empty((*xn.shape[:-1], _HIDDEN))
        low_2d = low.view(-1, _RANK)
        tokens = low_2d.size(0)
        row_groups_per_cta = 4 if tokens > 32 else (2 if tokens > 16 else 1)
        compiled[row_groups_per_cta](low_2d, xn.view(-1, width), weight, out.view(-1, _HIDDEN))
        return out

    return up_gate_mix
