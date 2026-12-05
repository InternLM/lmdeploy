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
_ROWS = 8
_THREADS = 32 * _STREAMS


@cute.kernel
def _up_gate_mix(low: Tensor, inputs: Tensor, weight: Tensor, out: Tensor):
    dtype = low.element_type
    rows = low.shape[0]
    k_tiles = _RANK // 32
    # The padding shifts alternate shared-memory rows by 16 banks.
    smem_row_stride = _RANK + 32
    allocator = cutlass.memory.SmemAllocator()
    shared = allocator.allocate_array(cutlass.Uint8, _ROWS * smem_row_stride * 2, byte_alignment=16)
    staged_low = cute.make_tensor(
        cute.recast_ptr(shared, dtype=dtype), cute.make_layout((_ROWS, _RANK), stride=(smem_row_stride, 1)))
    staged_vectors = cute.logical_divide(staged_low, (None, 8))
    low_vectors = cute.logical_divide(low, (None, 8))
    # Once the MMAs finish, reuse the low-rank staging memory for the four products.
    gated_values = cute.make_tensor(
        cute.recast_ptr(shared, dtype=Float32),
        cute.make_layout((_STREAMS, _ROWS, _COLUMNS), stride=(_ROWS * _COLUMNS, _COLUMNS, 1)))

    thread_id, _, _ = cute.arch.thread_idx()
    column_tile, row_tile, _ = cute.arch.block_idx()
    stream_id = cute.arch.make_warp_uniform(thread_id // 32)
    lane_id = thread_id % 32
    lane_group = lane_id // 4
    lane_in_group = lane_id % 4
    first_column = column_tile * _COLUMNS
    first_row = row_tile * _ROWS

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
    for step in cutlass.range_constexpr(_ROWS * vectors_per_row // _THREADS):
        vector = step * _THREADS + thread_id
        tile_row = vector // vectors_per_row
        token = first_row + tile_row
        if token < rows:
            column = vector % vectors_per_row
            cute.copy(load_low, low_vectors[token, (None, column)], staged_vectors[tile_row, (None, column)])
    cute.arch.cp_async_commit_group()

    stream_values = []
    for index in cutlass.range_constexpr(4):
        tile_row = 2 * lane_in_group + (index & 1)
        token = cute.min(first_row + tile_row, rows - 1)
        column = stream_column + 8 * (index >> 1)
        stream_values.append(Float32(inputs[token, column]))
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()

    acc = cute.make_rmem_tensor(4, Float32)
    acc.fill(0.0)
    for k_tile in cutlass.range_constexpr(k_tiles):
        low_vector = cute.make_rmem_tensor(8, dtype)
        cute.copy(copy_vector, staged_vectors[lane_group, (None, k_tile * 4 + lane_in_group)], low_vector)
        for half in cutlass.range_constexpr(2):
            weight_fragment = cute.make_rmem_tensor(8, dtype)
            cute.copy(copy_pair, mma_weights[None, half, k_tile], weight_fragment)
            low_fragment = cute.make_tensor(low_vector.iterator + 4 * half, 4)
            cute.mma_atom_call(mma, acc, weight_fragment, low_fragment, acc)
    cute.arch.sync_threads()

    # Keep the GEMM accumulator and weighted products in FP32 through the
    # ordered stream sum. Invalid token rows are masked at the final store.
    for index in cutlass.range_constexpr(4):
        tile_row = 2 * lane_in_group + (index & 1)
        column = lane_group + 8 * (index >> 1)
        gate = cute.math.rcp(1.0 + cute.math.exp(-acc[index]), approx=True)
        gated_values[stream_id, tile_row, column] = gate * stream_values[index]
    cute.arch.sync_threads()

    tile_row = thread_id // _COLUMNS
    column = thread_id % _COLUMNS
    row = first_row + tile_row
    if row < rows:
        total = gated_values[0, tile_row, column]
        for stream in cutlass.range_constexpr(1, _STREAMS):
            total += gated_values[stream, tile_row, column]
        out[row, first_column + column] = dtype(total * (1.0 / _STREAMS))


@cute.jit
def _launch(low: Tensor, xn: Tensor, weight: Tensor, out: Tensor, stream: CUstream):
    # The surrounding LMDeploy kernels use ordinary CUDA stream dependencies.
    _up_gate_mix(low, xn, weight, out).launch(
        grid=(_HIDDEN // _COLUMNS, cute.ceil_div(low.shape[0], _ROWS), 1),
        block=(_THREADS, 1, 1), stream=stream, min_blocks_per_mp=4)


def build_hc_up_gate_mix_small_m(device: torch.device):
    """Compile once per device with a symbolic token count and the current CUDA
    stream."""
    rows = cute.sym_int()
    width = _STREAMS * _HIDDEN
    with torch.cuda.device(device):
        launch = cute.compile(
            _launch,
            make_fake_tensor(BFloat16, (rows, _RANK), (_RANK, 1), assumed_align=16),
            make_fake_tensor(BFloat16, (rows, width), (width, 1), assumed_align=2),
            make_fake_tensor(BFloat16, (width, _RANK), (_RANK, 1), assumed_align=16),
            make_fake_tensor(BFloat16, (rows, _HIDDEN), (_HIDDEN, 1), assumed_align=16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options='--enable-tvm-ffi')

    def up_gate_mix(low: torch.Tensor, xn: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = xn.new_empty((*xn.shape[:-1], _HIDDEN))
        launch(low.view(-1, _RANK), xn.view(-1, width), weight, out.view(-1, _HIDDEN))
        return out

    return up_gate_mix
