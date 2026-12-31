# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from vLLM DeepSeek-V4.1 CuTe DSL sparse MLA (Apache-2.0).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unpadded SM80/SM90 CuTe DSL sparse MLA kernel for DeepSeek-V4.1.

Reads LMDeploy's exact 584-byte V4 split-page FP8 layout from both the sliding
window cache and (optionally) the paged compressed KV cache:
  - Per page/slot of ``block_size`` rows:
      ``[block_size * 576 value bytes | block_size * 8 scale bytes]``
  - Per row values (576 B): 448 FP8 E4M3 NoPE dims + 64 BF16 RoPE dims
  - Per row scales (8 B): 7 UE8M0 scale bytes (1 per 64 NoPE dims) + 1 pad byte

Because the MMA tiles place keys/dims on M (16) and query heads on N (8),
``head_rows = 8`` for TP8 (``h_q <= 8``, 2 resident CTAs/SM) and ``16`` for
TP4/TP2 (``h_q in {16, 32}``), completely avoiding the 64-head zero padding
required by FlashMLA SM90 sparse kernels.

Supports single-token decode, fixed multi-token verify (``s_q = 1..6``),
packed variable ``q_lens`` verify (``T = sum(q_lens)``), and bidirectional
draft attention (single unified ring or Region A SWA + Region B ephemeral KV).

Note: Do NOT add ``from __future__ import annotations`` here; CuTe DSL
evaluates parameter and ``@cute.struct`` annotations at decoration time.
"""

import ctypes
import math
import threading
from functools import cache

import torch

from lmdeploy.pytorch.consts import V41_PACKED_TOKEN_DIM as V41_RECORD_BYTES
from lmdeploy.pytorch.consts import V41_PAYLOAD_BYTES as V41_VALUES_BYTES
from lmdeploy.pytorch.consts import V41_SCALE_BYTES as V41_SCALES_BYTES

try:
    from lmdeploy.pytorch.kernels.cuda.utils import get_device_props
except ImportError:

    def get_device_props(device=None):
        if device is None:
            device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return {'compute_capability': (props.major, props.minor)}

V41_MLA_DIM = 512
V41_FP8_DIMS = 448

_MAX_GRID_ROWS = 65535
_MAX_INT32 = (1 << 31) - 1

_HEADS = 16
_KEYS = 64
_THREADS = 256
_WARPS = _THREADS // 32
_LOG2E = math.log2(math.e)
_E4M3_SCALE_BF16X2 = 0x7B807B80
_NEGATIVE_ZERO_BF16X2 = 0x80008000

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Constexpr, Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, warp
    from cutlass.cute.runtime import make_fake_stream, make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTE = True
    _GMEM = cutlass.AddressSpace.gmem if hasattr(cutlass, 'AddressSpace') else cute.AddressSpace.gmem
    _LOAD_CACHE_GLOBAL = (
        cute.nvgpu.LoadCacheMode.GLOBAL if hasattr(cute.nvgpu, 'LoadCacheMode') else cpasync.LoadCacheMode.GLOBAL
    )
    _SmemAllocator = (
        cutlass.memory.SmemAllocator
        if hasattr(cutlass, 'memory') and hasattr(cutlass.memory, 'SmemAllocator')
        else cutlass.utils.SmemAllocator
    )
except ImportError:
    _HAS_CUTE = False


def _resolve_cuda_device_index(device: torch.device | str | int | None) -> int | None:
    """Resolve a torch device specifier into a concrete integer CUDA device
    index."""
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return None
        return device.index if device.index is not None else torch.cuda.current_device()
    return int(device)


def can_launch_v41_sparse_mla_cute(rows: int, max_stride: int = 0) -> bool:
    """Return whether ``rows`` and int32 strides fit CuTe grid/addressing
    limits."""
    return 0 <= rows <= _MAX_GRID_ROWS and 0 <= max_stride <= _MAX_INT32


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    """Return a contiguous tensor whose base pointer is ``align``-byte aligned.

    ``Tensor.contiguous()`` is a no-op on already-contiguous views with a
    misaligned storage offset; allocate fresh aligned storage and copy in that
    case so 128-bit ``cp.async`` and vectorized loads never fault.
    """
    if tensor.is_contiguous() and (tensor.numel() == 0 or (tensor.data_ptr() % align) == 0):
        return tensor
    buf = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    buf.copy_(tensor)
    return buf


def is_v41_sparse_mla_cute_available(device: torch.device | str | int | None = None) -> bool:
    """Return whether the CuTe DSL unpadded sparse MLA kernel can run on
    ``device``."""
    if not _HAS_CUTE or not torch.cuda.is_available():
        return False
    dev_idx = _resolve_cuda_device_index(device)
    if dev_idx is None:
        return False
    cc_major, _ = get_device_props(dev_idx)['compute_capability']
    return cc_major >= 8


if _HAS_CUTE:

    def _asm(result, operands, text, constraints, *, side_effects=False, loc, ip):
        return llvm.inline_asm(
            result,
            operands,
            text,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _load_s32(address: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [Int64(address).ir_value(loc=loc, ip=ip)],
                'ld.global.nc.s32 $0, [$1];',
                '=r,l',
                loc=loc,
                ip=ip,
            )
        )

    def _issue(kind: str, address: Int64, *, loc, ip):
        return llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            f'ld.global.nc.{kind} $0, [$1];',
            '=r,l',
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _issue_u32(address: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(_issue('u32', address, loc=loc, ip=ip))

    @dsl_user_op
    def _issue_s32(address: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(_issue('s32', address, loc=loc, ip=ip))

    @dsl_user_op
    def _byte_perm(a: Uint32, b: Uint32, selector: int, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                f'prmt.b32 $0, $1, $2, {selector:#x};',
                '=r,r,r',
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _fma_bf16x2(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                    Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                'fma.rn.bf16x2 $0, $1, $2, $3;',
                '=r,r,r,r',
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _e4m3x2_bf16(word: Uint32, pair: Constexpr[int], scale: Uint32) -> Uint32:
        x = _byte_perm(word, Uint32(0), 0x4140 + 0x0202 * pair)
        x = ((x << 8) & 0x80008000) | ((x << 4) & 0x07F007F0)
        neg_zero = Uint32(_NEGATIVE_ZERO_BF16X2)
        x = _fma_bf16x2(x, Uint32(_E4M3_SCALE_BF16X2), neg_zero)
        return _fma_bf16x2(x, scale, neg_zero)

    @cute.jit
    def _ue8m0_bf16x2(code: Uint32) -> Uint32:
        return code * Uint32(0x00800080)

    @cute.jit
    def _finish_pair(
        acc_even: Float32,
        acc_odd: Float32,
        top: Float32,
        denominator: Float32,
        dim: Int32,
        out_row: cute.Tensor,
    ):
        even = Float32(0.0)
        odd = Float32(0.0)
        if top != -Float32.inf and denominator != Float32.inf:
            even = (acc_even / denominator).to(BFloat16).to(Float32)
            odd = (acc_odd / denominator).to(BFloat16).to(Float32)
        out_row[dim] = even.to(BFloat16)
        out_row[dim + 1] = odd.to(BFloat16)

    class _V41SparseMlaPartial:
        """Partial sparse MLA for V4.1 584-byte split-page FP8 records."""

        def __init__(self, has_compressed: bool, head_rows: int):
            assert head_rows in (8, _HEADS)
            self.has_compressed = has_compressed
            self.head_rows = head_rows

        @cute.jit
        def __call__(
            self,
            q: cute.Pointer,
            part: cute.Pointer,
            stats: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            swa_cache: Int64,
            swa_indices: Int64,
            swa_lens: Int64,
            cmp_cache: Int64,
            cmp_indices: Int64,
            cmp_lens: Int64,
            rows: Int32,
            heads: Int32,
            q_row_stride: Int32,
            swa_index_stride: Int32,
            swa_cols: Int32,
            cmp_index_stride: Int32,
            cmp_cols: Int32,
            swa_block_size: Int32,
            swa_block_bytes: Int64,
            num_swa_slots: Int32,
            cmp_block_size: Int32,
            cmp_block_bytes: Int64,
            num_comp_pages: Int32,
            splits: Int32,
            chunks_per_split: Int32,
            scale_log2: Float32,
            out_row_stride: Int32,
            stream: cuda.CUstream,
        ):
            head_rows = self.head_rows
            atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
            q_layout = cute.tile_to_shape(atom, (head_rows, V41_MLA_DIM), (0, 1))
            k_layout = cute.tile_to_shape(atom, (_KEYS, V41_MLA_DIM), (0, 1))
            p_layout = cute.tile_to_shape(atom, (head_rows, _KEYS), (0, 1))
            s_layout = cute.make_layout(
                (2, head_rows, _KEYS),
                stride=(head_rows * (_KEYS + 4), _KEYS + 4, 1),
            )

            @cute.struct
            class Storage:
                q: cute.struct.Align[cute.struct.MemRange[BFloat16, head_rows * V41_MLA_DIM], 1024]
                k: cute.struct.Align[cute.struct.MemRange[BFloat16, _KEYS * V41_MLA_DIM], 1024]
                p: cute.struct.Align[cute.struct.MemRange[BFloat16, head_rows * _KEYS], 1024]
                s: cute.struct.Align[cute.struct.MemRange[Float32, 2 * head_rows * (_KEYS + 4)], 16]
                record: cute.struct.Align[cute.struct.MemRange[Int64, 2 * _KEYS], 16]
                kind: cute.struct.MemRange[Int32, 2 * _KEYS]
                scale_offset: cute.struct.MemRange[Int32, 2 * _KEYS]
                row_max: cute.struct.MemRange[Float32, _HEADS]
                row_sum: cute.struct.MemRange[Float32, _HEADS]
                factor: cute.struct.MemRange[Float32, _HEADS]

            thread_layout = cute.make_layout((4, 64), stride=(64, 1))
            value_layout = cute.make_layout((1, 8))
            load_q = cute.make_tiled_copy_tv(
                cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=_LOAD_CACHE_GLOBAL),
                    BFloat16,
                    num_bits_per_copy=128,
                ),
                thread_layout,
                value_layout,
            )
            store_k = cute.make_tiled_copy_tv(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
                ),
                thread_layout,
                value_layout,
            )
            atom_mma = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
            mma_s = cute.make_tiled_mma(atom_mma, (_WARPS // 2, 1, 1))
            mma_o = cute.make_tiled_mma(atom_mma, (_WARPS, 1, 1))
            head_groups = (heads + head_rows - 1) // head_rows
            self.kernel(
                q,
                part,
                stats,
                sink,
                out,
                swa_cache,
                swa_indices,
                swa_lens,
                cmp_cache,
                cmp_indices,
                cmp_lens,
                heads,
                q_row_stride,
                swa_index_stride,
                swa_cols,
                cmp_index_stride,
                cmp_cols,
                swa_block_size,
                swa_block_bytes,
                num_swa_slots,
                cmp_block_size,
                cmp_block_bytes,
                num_comp_pages,
                splits,
                chunks_per_split,
                scale_log2,
                out_row_stride,
                q_layout,
                k_layout,
                p_layout,
                s_layout,
                load_q,
                store_k,
                mma_s,
                mma_o,
                Storage,
            ).launch(
                grid=(splits, rows, head_groups),
                block=[_THREADS, 1, 1],
                smem=Storage.size_in_bytes(),  # type: ignore[attr-defined]
                stream=stream,
                min_blocks_per_mp=_HEADS // head_rows,
            )

        @cute.jit
        def _load_slot(
            self,
            index: Int32,
            row: Int32,
            swa_len: Int32,
            cmp_len: Int32,
            swa_indices: Int64,
            swa_index_stride: Int32,
            cmp_indices: Int64,
            cmp_index_stride: Int32,
        ) -> Int32:
            slot = Int32(-1)
            if index < swa_len:
                slot = _issue_s32(
                    swa_indices + (Int64(row) * Int64(swa_index_stride) + Int64(index)) * 4
                )
            if cutlass.const_expr(self.has_compressed):  # noqa: SIM102
                if index >= swa_len and index < swa_len + cmp_len:
                    slot = _issue_s32(
                        cmp_indices
                        + (Int64(row) * Int64(cmp_index_stride) + Int64(index - swa_len)) * 4
                    )
            return slot

        @cute.jit
        def _stage_key(
            self,
            key: Int32,
            index: Int32,
            slot: Int32,
            swa_len: Int32,
            swa_cache: Int64,
            swa_block_size: Int32,
            swa_block_bytes: Int64,
            num_swa_slots: Int32,
            cmp_cache: Int64,
            cmp_block_size: Int32,
            cmp_block_bytes: Int64,
            num_comp_pages: Int32,
            record: cute.Tensor,
            kind: cute.Tensor,
            scale_offset: cute.Tensor,
        ):
            address = swa_cache
            code = Int32(0)
            offset = Int32(0)
            if slot >= 0:
                is_comp = Int32(0)
                if cutlass.const_expr(self.has_compressed):  # noqa: SIM102
                    if index >= swa_len:
                        is_comp = Int32(1)
                if is_comp == 0:
                    page = slot // swa_block_size
                    if page < num_swa_slots:
                        row_in_page = slot % swa_block_size
                        address = (
                            swa_cache
                            + Int64(page) * swa_block_bytes
                            + Int64(row_in_page * V41_VALUES_BYTES)
                        )
                        code = Int32(1)
                        offset = swa_block_size * V41_VALUES_BYTES + row_in_page * (
                            V41_SCALES_BYTES - V41_VALUES_BYTES
                        )
                else:
                    page = slot // cmp_block_size
                    if page < num_comp_pages:
                        row_in_page = slot % cmp_block_size
                        address = (
                            cmp_cache
                            + Int64(page) * cmp_block_bytes
                            + Int64(row_in_page * V41_VALUES_BYTES)
                        )
                        code = Int32(2)
                        offset = cmp_block_size * V41_VALUES_BYTES + row_in_page * (
                            V41_SCALES_BYTES - V41_VALUES_BYTES
                        )
            record[key] = address
            kind[key] = code
            scale_offset[key] = offset

        @cute.kernel
        def kernel(
            self,
            q_base: cute.Pointer,
            part_base: cute.Pointer,
            stats_base: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            swa_cache: Int64,
            swa_indices: Int64,
            swa_lens: Int64,
            cmp_cache: Int64,
            cmp_indices: Int64,
            cmp_lens: Int64,
            heads: Int32,
            q_row_stride: Int32,
            swa_index_stride: Int32,
            swa_cols: Int32,
            cmp_index_stride: Int32,
            cmp_cols: Int32,
            swa_block_size: Int32,
            swa_block_bytes: Int64,
            num_swa_slots: Int32,
            cmp_block_size: Int32,
            cmp_block_bytes: Int64,
            num_comp_pages: Int32,
            splits: Int32,
            chunks_per_split: Int32,
            scale_log2: Float32,
            out_row_stride: Int32,
            q_layout: cute.ComposedLayout,
            k_layout: cute.ComposedLayout,
            p_layout: cute.ComposedLayout,
            s_layout: cute.Layout,
            load_q: cute.TiledCopy,
            store_k: cute.TiledCopy,
            mma_s: cute.TiledMma,
            mma_o: cute.TiledMma,
            Storage: cutlass.Constexpr,
        ):
            tid, _, _ = cute.arch.thread_idx()
            split, row, group = cute.arch.block_idx()
            head_rows = self.head_rows
            head0 = group * head_rows

            smem = _SmemAllocator()
            storage = smem.allocate(Storage)
            sQ = storage.q.get_tensor(q_layout)
            sK = storage.k.get_tensor(k_layout)
            sP = storage.p.get_tensor(p_layout)
            sS = storage.s.get_tensor(s_layout)
            stages = cute.make_layout((2, _KEYS), stride=(_KEYS, 1))
            sRecord = storage.record.get_tensor(stages)
            sKind = storage.kind.get_tensor(stages)
            sScaleOffset = storage.scale_offset.get_tensor(stages)
            row_max = storage.row_max.get_tensor(cute.make_layout(_HEADS))
            row_sum = storage.row_sum.get_tensor(cute.make_layout(_HEADS))
            factor = storage.factor.get_tensor(cute.make_layout(_HEADS))
            sVt = cute.composition(sK, cute.make_layout((V41_MLA_DIM, _KEYS), stride=(_KEYS, 1)))

            q_offset = cute.assume(
                Int64(row) * Int64(q_row_stride) + Int64(head0) * V41_MLA_DIM, divby=8
            )
            gQ = cute.make_tensor(
                q_base + q_offset, cute.make_layout((head_rows, V41_MLA_DIM), stride=(V41_MLA_DIM, 1))
            )
            thr_load_q = load_q.get_slice(tid)
            tQgQ = thr_load_q.partition_S(gQ)
            tQsQ = thr_load_q.partition_D(sQ)
            tQcQ = thr_load_q.partition_S(cute.make_identity_tensor((head_rows, V41_MLA_DIM)))
            for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
                if head0 + tQcQ[0, m, 0][0] < heads:
                    cute.copy(load_q, tQgQ[None, m, None], tQsQ[None, m, None])
                else:
                    tQsQ[None, m, None].fill(0)
            cute.arch.cp_async_commit_group()
            if tid < _HEADS:
                row_max[tid] = -Float32.inf
                row_sum[tid] = Float32(0.0)
                factor[tid] = Float32(0.0)

            half = tid // (_THREADS // 2)
            thr_s = mma_s.get_slice(tid % (_THREADS // 2))
            tSrK = thr_s.make_fragment_A(thr_s.partition_A(sK))
            tSrQ = thr_s.make_fragment_B(thr_s.partition_B(sQ))
            tScS = thr_s.partition_C(cute.make_identity_tensor((_KEYS, head_rows)))
            thr_o = mma_o.get_slice(tid)
            tOrVt = thr_o.make_fragment_A(thr_o.partition_A(sVt))
            tOrP = thr_o.make_fragment_B(thr_o.partition_B(sP))
            acc_O = cute.make_rmem_tensor(
                thr_o.partition_shape_C((V41_MLA_DIM, head_rows)), Float32
            )
            acc_O.fill(0.0)
            tOcO = thr_o.partition_C(cute.make_identity_tensor((V41_MLA_DIM, head_rows)))

            copy_k = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
                ),
                mma_s,
            )
            copy_q = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
                ),
                mma_s,
            )
            copy_vt = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
                ),
                mma_o,
            )
            copy_p = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
                ),
                mma_o,
            )
            thr_copy_k = copy_k.get_slice(tid % (_THREADS // 2))
            thr_copy_q = copy_q.get_slice(tid % (_THREADS // 2))
            thr_copy_vt = copy_vt.get_slice(tid)
            thr_copy_p = copy_p.get_slice(tid)
            tSsK = thr_copy_k.partition_S(sK)
            tSrK_view = thr_copy_k.retile(tSrK)
            tSsQ = thr_copy_q.partition_S(sQ)
            tSrQ_view = thr_copy_q.retile(tSrQ)
            tOsVt = thr_copy_vt.partition_S(sVt)
            tOrVt_view = thr_copy_vt.retile(tOrVt)
            tOsP = thr_copy_p.partition_S(sP)
            tOrP_view = thr_copy_p.retile(tOrP)

            thr_store_k = store_k.get_slice(tid)
            tKsK = thr_store_k.partition_D(sK)
            rK = cute.make_rmem_tensor_like(tKsK, BFloat16)
            raw = cute.make_rmem_tensor(cute.make_layout((_KEYS // 4, 4)), Uint32)
            dim_chunk = tid % 64
            v4_bf16 = dim_chunk * 8 >= V41_FP8_DIMS
            v4_value_offset = dim_chunk * 8
            if v4_bf16:
                v4_value_offset = V41_FP8_DIMS + (dim_chunk * 8 - V41_FP8_DIMS) * 2
            swa_len = cutlass.min(cutlass.max(_load_s32(swa_lens + Int64(row) * 4), Int32(0)), swa_cols)
            cmp_len = Int32(0)
            if cutlass.const_expr(self.has_compressed):
                cmp_len = cutlass.min(cutlass.max(_load_s32(cmp_lens + Int64(row) * 4), Int32(0)), cmp_cols)
            chunks = (swa_len + cmp_len + _KEYS - 1) // _KEYS
            chunk_begin = split * chunks_per_split
            chunk_end = cutlass.min(chunk_begin + chunks_per_split, chunks)

            if tid < _KEYS and chunk_begin < chunk_end:
                index = chunk_begin * _KEYS + tid
                slot = self._load_slot(
                    index,
                    row,
                    swa_len,
                    cmp_len,
                    swa_indices,
                    swa_index_stride,
                    cmp_indices,
                    cmp_index_stride,
                )
                self._stage_key(
                    tid,
                    index,
                    slot,
                    swa_len,
                    swa_cache,
                    swa_block_size,
                    swa_block_bytes,
                    num_swa_slots,
                    cmp_cache,
                    cmp_block_size,
                    cmp_block_bytes,
                    num_comp_pages,
                    sRecord[0, None],
                    sKind[0, None],
                    sScaleOffset[0, None],
                )
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            warp_idx = tid // 32
            lane = tid % 32
            for chunk in cutlass.range(chunk_begin, chunk_end, unroll=1):
                stage = (chunk - chunk_begin) % 2
                next_index = (chunk + 1) * _KEYS + tid
                next_slot = Int32(-1)
                if tid < _KEYS and chunk + 1 < chunk_end:
                    next_slot = self._load_slot(
                        next_index,
                        row,
                        swa_len,
                        cmp_len,
                        swa_indices,
                        swa_index_stride,
                        cmp_indices,
                        cmp_index_stride,
                    )

                for m in cutlass.range_constexpr(_KEYS // 4):
                    key = tid // 64 + 4 * m
                    record = sRecord[stage, key]
                    first = record + Int64(v4_value_offset)
                    third = first + 8
                    if not v4_bf16:
                        third = (
                            record
                            + Int64(sScaleOffset[stage, key])
                            + Int64(dim_chunk // 32 * 4)
                        )
                    raw[m, 0] = _issue_u32(first)
                    raw[m, 1] = _issue_u32(first + 4)
                    raw[m, 2] = _issue_u32(third)
                    if v4_bf16:
                        raw[m, 3] = _issue_u32(first + 12)

                for m in cutlass.range_constexpr(_KEYS // 4):
                    key = tid // 64 + 4 * m
                    kind = sKind[stage, key]
                    values = cute.recast_tensor(rK[None, m, None], Uint32)
                    if kind == 0:
                        values.fill(0)
                    elif v4_bf16:
                        for i in cutlass.range_constexpr(4):
                            values[i] = raw[m, i]
                    else:
                        scale_byte = dim_chunk // 8
                        scale_u32 = _ue8m0_bf16x2((raw[m, 2] >> (scale_byte % 4 * 8)) & 0xFF)
                        for i in cutlass.range_constexpr(2):
                            values[i] = _e4m3x2_bf16(raw[m, 0], i, scale_u32)
                            values[2 + i] = _e4m3x2_bf16(raw[m, 1], i, scale_u32)
                    cute.copy(store_k, rK[None, m, None], tKsK[None, m, None])

                if tid < _KEYS and chunk + 1 < chunk_end:
                    self._stage_key(
                        tid,
                        next_index,
                        next_slot,
                        swa_len,
                        swa_cache,
                        swa_block_size,
                        swa_block_bytes,
                        num_swa_slots,
                        cmp_cache,
                        cmp_block_size,
                        cmp_block_bytes,
                        num_comp_pages,
                        sRecord[1 - stage, None],
                        sKind[1 - stage, None],
                        sScaleOffset[1 - stage, None],
                    )
                cute.arch.barrier()

                acc_S = cute.make_rmem_tensor(
                    thr_s.partition_shape_C((_KEYS, head_rows)), Float32
                )
                acc_S.fill(0.0)
                k_steps = cute.size(tSsK.shape[2]) // 2
                for kk in cutlass.range_constexpr(k_steps):
                    k = half * k_steps + kk
                    cute.copy(copy_k, tSsK[None, None, k], tSrK_view[None, None, kk])
                    cute.copy(copy_q, tSsQ[None, None, k], tSrQ_view[None, None, kk])
                    cute.gemm(
                        mma_s, acc_S, tSrK[None, None, kk], tSrQ[None, None, kk], acc_S
                    )
                for i in cutlass.range_constexpr(cute.size(acc_S)):
                    key, head = tScS[i]
                    sS[half, head, key] = acc_S[i]
                cute.arch.barrier()

                rows_per_warp = head_rows // _WARPS
                for r in cutlass.range_constexpr(rows_per_warp):
                    head = warp_idx * rows_per_warp + r
                    s0 = -Float32.inf
                    s1 = -Float32.inf
                    if sKind[stage, lane] != 0:
                        s0 = (sS[0, head, lane] + sS[1, head, lane]) * scale_log2
                    if sKind[stage, lane + 32] != 0:
                        s1 = (sS[0, head, lane + 32] + sS[1, head, lane + 32]) * scale_log2
                    top = cute.arch.fmax(s0, s1)
                    for offset in cutlass.range_constexpr(5):
                        top = cute.arch.fmax(
                            top, cute.arch.shuffle_sync_bfly(top, offset=1 << offset)
                        )
                    previous = row_max[head]
                    current = cute.arch.fmax(previous, top)
                    base = current
                    if current == -Float32.inf:
                        base = Float32(0.0)
                    p0 = cute.math.exp2(s0 - base, fastmath=True)
                    p1 = cute.math.exp2(s1 - base, fastmath=True)
                    sP[head, lane] = p0.to(BFloat16)
                    sP[head, lane + 32] = p1.to(BFloat16)
                    total = p0 + p1
                    for offset in cutlass.range_constexpr(5):
                        total = total + cute.arch.shuffle_sync_bfly(
                            total, offset=1 << offset
                        )
                    rescale = cute.math.exp2(previous - base, fastmath=True)
                    cute.arch.sync_warp()
                    if lane == 0:
                        row_max[head] = current
                        row_sum[head] = row_sum[head] * rescale + total
                        factor[head] = rescale
                cute.arch.barrier()

                for i in cutlass.range_constexpr(cute.size(acc_O)):
                    acc_O[i] = acc_O[i] * factor[tOcO[i][1]]
                for k in cutlass.range_constexpr(cute.size(tOsP.shape[2])):
                    cute.copy(copy_vt, tOsVt[None, None, k], tOrVt_view[None, None, k])
                    cute.copy(copy_p, tOsP[None, None, k], tOrP_view[None, None, k])
                    cute.gemm(
                        mma_o, acc_O, tOrVt[None, None, k], tOrP[None, None, k], acc_O
                    )
                cute.arch.barrier()

            sO = storage.k.get_tensor(
                cute.make_layout((head_rows, V41_MLA_DIM), stride=(V41_MLA_DIM + 4, 1)), dtype=Float32
            )
            for i in cutlass.range_constexpr(cute.size(acc_O)):
                dim, head = tOcO[i]
                sO[head, dim] = acc_O[i]
            cute.arch.barrier()

            lanes = _THREADS // head_rows
            out_head = tid // lanes
            first_dim = (tid % lanes) * 2
            if splits == 1:
                if tid < head_rows and head0 + tid < heads:
                    gSink = cute.make_tensor(sink, cute.make_layout(heads))
                    top = row_max[tid]
                    denominator = Float32(0.0)
                    if top != -Float32.inf:
                        sink_val = gSink[head0 + tid]
                        if sink_val == Float32.inf:
                            denominator = Float32.inf
                        else:
                            denominator = row_sum[tid] + cute.math.exp2(
                                sink_val * _LOG2E - top, fastmath=True
                            )
                    factor[tid] = denominator
                cute.arch.barrier()
                if head0 + out_head < heads:
                    gOut = cute.make_tensor(
                        out
                        + Int64(row) * Int64(out_row_stride)
                        + Int64(head0 + out_head) * V41_MLA_DIM,
                        cute.make_layout(V41_MLA_DIM),
                    )
                    for j in cutlass.range_constexpr(V41_MLA_DIM // (2 * lanes)):
                        dim = first_dim + 2 * lanes * j
                        _finish_pair(
                            sO[out_head, dim],
                            sO[out_head, dim + 1],
                            row_max[out_head],
                            factor[out_head],
                            dim,
                            gOut,
                        )
            else:
                item = (Int64(row) * Int64(splits) + Int64(split)) * Int64(heads)
                if head0 + out_head < heads:
                    gPart = cute.make_tensor(
                        part_base + (item + Int64(head0 + out_head)) * V41_MLA_DIM,
                        cute.make_layout(V41_MLA_DIM),
                    )
                    for j in cutlass.range_constexpr(V41_MLA_DIM // (2 * lanes)):
                        dim = first_dim + 2 * lanes * j
                        gPart[dim] = sO[out_head, dim]
                        gPart[dim + 1] = sO[out_head, dim + 1]
                if tid < head_rows and head0 + tid < heads:
                    gStats = cute.make_tensor(
                        stats_base + (item + Int64(head0 + tid)) * 2, cute.make_layout(2)
                    )
                    gStats[0] = row_max[tid]
                    gStats[1] = row_sum[tid]

    class _V41SparseMlaMerge:
        """Combine split outputs of each (token, head), add sink, and
        normalize."""

        @cute.jit
        def __call__(
            self,
            part: cute.Pointer,
            stats: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            rows: Int32,
            heads: Int32,
            splits: Int32,
            out_row_stride: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                part,
                stats,
                sink,
                out,
                heads,
                splits,
                out_row_stride,
            ).launch(grid=(rows, heads, 1), block=[V41_MLA_DIM // 4, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            part: cute.Pointer,
            stats: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            heads: Int32,
            splits: Int32,
            out_row_stride: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            row, head, _ = cute.arch.block_idx()
            dim = tid * 4
            first = (Int64(row) * Int64(splits)) * Int64(heads) + Int64(head)
            gStats = cute.make_tensor(
                stats + first * 2, cute.make_layout((2, splits), stride=(1, heads * 2))
            )
            gPart = cute.make_tensor(
                part + first * V41_MLA_DIM + dim,
                cute.make_layout((4, splits), stride=(1, heads * V41_MLA_DIM)),
            )
            top = -Float32.inf
            for s in cutlass.range(splits, unroll=4):
                top = cute.arch.fmax(top, gStats[0, s])
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            acc.fill(0.0)
            denominator = Float32(0.0)
            if top != -Float32.inf:
                for s in cutlass.range(splits, unroll=4):
                    weight = cute.math.exp2(gStats[0, s] - top, fastmath=True)
                    denominator = denominator + gStats[1, s] * weight
                    for i in cutlass.range_constexpr(4):
                        acc[i] = acc[i] + gPart[i, s] * weight
                gSink = cute.make_tensor(sink, cute.make_layout(heads))
                sink_val = gSink[head]
                if sink_val == Float32.inf:
                    denominator = Float32.inf
                else:
                    denominator = denominator + cute.math.exp2(
                        sink_val * _LOG2E - top, fastmath=True
                    )
            gOut = cute.make_tensor(
                out + Int64(row) * Int64(out_row_stride) + Int64(head) * V41_MLA_DIM,
                cute.make_layout(V41_MLA_DIM),
            )
            for i in cutlass.range_constexpr(2):
                _finish_pair(
                    acc[2 * i],
                    acc[2 * i + 1],
                    top,
                    denominator,
                    dim + 2 * i,
                    gOut,
                )

    def _fake_ptr(dtype: type[cutlass.Numeric], align: int):
        return make_ptr(dtype, align, _GMEM, assumed_align=align)

    def _tensor_ptr(dtype: type[cutlass.Numeric], tensor: torch.Tensor, align: int):
        return make_ptr(dtype, tensor.data_ptr(), _GMEM, assumed_align=align)

    @cache
    def _partial_kernel(device_index: int, has_compressed: bool, head_rows: int):
        with torch.cuda.device(device_index):
            return cute.compile(
                _V41SparseMlaPartial(has_compressed, head_rows),
                _fake_ptr(BFloat16, 16),
                _fake_ptr(Float32, 16),
                _fake_ptr(Float32, 8),
                _fake_ptr(Float32, 4),
                _fake_ptr(BFloat16, 4),
                *(Int64(0),) * 6,
                *(Int32(1),) * 8,
                Int64(1),
                Int32(1),
                Int32(1),
                Int64(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Float32(1.0),
                Int32(1),
                make_fake_stream(),
            )

    @cache
    def _merge_kernel(device_index: int):
        with torch.cuda.device(device_index):
            return cute.compile(
                _V41SparseMlaMerge(),
                _fake_ptr(Float32, 16),
                _fake_ptr(Float32, 8),
                _fake_ptr(Float32, 4),
                _fake_ptr(BFloat16, 8),
                *(Int32(1),) * 4,
                make_fake_stream(),
            )

    def _current_cu_stream(device_index: int) -> cuda.CUstream:
        return cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream)

    class _PartialArgs(ctypes.Structure):
        _fields_ = [
            ('q', ctypes.c_uint64),
            ('part', ctypes.c_uint64),
            ('stats', ctypes.c_uint64),
            ('sink', ctypes.c_uint64),
            ('out', ctypes.c_uint64),
            ('swa_cache', ctypes.c_int64),
            ('swa_idx', ctypes.c_int64),
            ('swa_l', ctypes.c_int64),
            ('cmp_cache', ctypes.c_int64),
            ('cmp_idx', ctypes.c_int64),
            ('cmp_l', ctypes.c_int64),
            ('tokens', ctypes.c_int32),
            ('heads', ctypes.c_int32),
            ('q_stride', ctypes.c_int32),
            ('swa_idx_stride', ctypes.c_int32),
            ('swa_cols', ctypes.c_int32),
            ('cmp_idx_stride', ctypes.c_int32),
            ('cmp_cols', ctypes.c_int32),
            ('swa_bs', ctypes.c_int32),
            ('swa_bb', ctypes.c_int64),
            ('num_swa', ctypes.c_int32),
            ('cmp_bs', ctypes.c_int32),
            ('cmp_bb', ctypes.c_int64),
            ('num_cmp', ctypes.c_int32),
            ('splits', ctypes.c_int32),
            ('cps', ctypes.c_int32),
            ('scale', ctypes.c_float),
            ('out_stride', ctypes.c_int32),
            ('stream', ctypes.c_uint64),
        ]

    class _MergeArgs(ctypes.Structure):
        _fields_ = [
            ('part', ctypes.c_uint64),
            ('stats', ctypes.c_uint64),
            ('sink', ctypes.c_uint64),
            ('out', ctypes.c_uint64),
            ('tokens', ctypes.c_int32),
            ('heads', ctypes.c_int32),
            ('splits', ctypes.c_int32),
            ('out_stride', ctypes.c_int32),
            ('stream', ctypes.c_uint64),
        ]

    class _FastCuteLauncher:
        """Direct C-API launcher bypassing per-call CuTe DSL Python arg
        marshalling."""

        def __init__(self, compiled, args_cls, device_index: int):
            with torch.cuda.device(device_index):
                exe = compiled.to(None)
            capi = getattr(exe, 'capi_func', None)
            if capi is None:
                raise AttributeError('JitExecutor missing capi_func')
            has_res = bool(getattr(exe, '_has_cuda_result', False))
            kptrs = tuple(getattr(exe, '_kernel_ptrs', None) or ())
            self.exe = exe
            self.capi = capi
            self.has_res = has_res
            self.device_index = device_index
            self._args_cls = args_cls
            self._kptrs = kptrs
            self._tls = threading.local()

        def _get_slot(self):
            slot = getattr(self._tls, 'slot', None)
            if slot is None:
                args_cls = self._args_cls
                n = len(args_cls._fields_)
                extra = (1 if self.has_res else 0) + len(self._kptrs)
                args = args_cls()
                cuda_res = ctypes.c_int32(0)
                packed = (ctypes.c_void_p * (n + extra))()
                base = ctypes.addressof(args)
                for i, (fname, _) in enumerate(args_cls._fields_):
                    packed[i] = base + getattr(args_cls, fname).offset
                idx = n
                if self.has_res:
                    packed[idx] = ctypes.addressof(cuda_res)
                    idx += 1
                for ptr in self._kptrs:
                    packed[idx] = ptr
                    idx += 1
                slot = (args, cuda_res, packed)
                self._tls.slot = slot
            return slot

        @property
        def args(self):
            """Return the calling thread's dedicated ctypes argument struct."""
            return self._get_slot()[0]

        def call(self) -> None:
            """Launch the compiled kernel using the calling thread's bound
            slot."""
            _, cuda_res, packed = self._get_slot()
            if self.has_res:
                cuda_res.value = 0
            self.capi(packed)
            if self.has_res and cuda_res.value != 0:
                raise RuntimeError(f'v41_sparse_mla_cute CUDA launch failed with error code {cuda_res.value}')

    @cache
    def _partial_fast_launcher(device_index: int, has_compressed: bool, head_rows: int) -> _FastCuteLauncher | None:
        try:
            return _FastCuteLauncher(
                _partial_kernel(device_index, has_compressed, head_rows),
                _PartialArgs,
                device_index,
            )
        except Exception:
            return None

    @cache
    def _merge_fast_launcher(device_index: int) -> _FastCuteLauncher | None:
        try:
            return _FastCuteLauncher(_merge_kernel(device_index), _MergeArgs, device_index)
        except Exception:
            return None


@cache
def _multiprocessors(device_index: int) -> int:
    """Return the SM count of the specified CUDA device."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def default_v41_sparse_mla_splits(items: int, chunks: int, head_rows: int, device_index: int) -> int:
    """Return split-K count filling one wave of resident CTAs (capped at
    ``chunks``)."""
    # Avoid launching _V41SparseMlaMerge (~3.1us) for tiny 2-chunk SWA-only layers (L0/L1).
    if chunks <= 2 or items <= 0:
        return 1
    resident = _multiprocessors(device_index) * (_HEADS // head_rows)
    return max(1, min(chunks, resident // items))


def _normalize_v4_cache(cache: torch.Tensor, name: str, device: torch.device) -> tuple[torch.Tensor, int, int]:
    """Preserve the outer page stride of a split V4 FP8 cache viewed as
    ``[blocks, block_size, 584]`` uint8."""
    if cache.device != device:
        raise ValueError(f'{name} must be on device {device}, got {cache.device}.')
    c = cache
    if c.dim() == 4 and c.size(2) == 1:
        c = c.squeeze(2)
    if c.dim() != 3 or c.size(2) != V41_RECORD_BYTES:
        raise ValueError(
            f'{name} must have shape [blocks, block_size, (1,) {V41_RECORD_BYTES}], got {tuple(cache.shape)}.'
        )
    if c.dtype == torch.float8_e4m3fn:
        c = c.view(torch.uint8)
    elif c.dtype != torch.uint8:
        raise TypeError(f'{name} must be float8_e4m3fn or uint8, got {c.dtype}.')
    if c.stride(1) != V41_RECORD_BYTES or c.stride(2) != 1:
        c = _ensure_aligned_contiguous(c, align=4)
    if c.numel() > 0 and (c.data_ptr() % 4 != 0 or c.stride(0) % 4 != 0):
        raise ValueError(f'{name} must be 4-byte aligned (ptr={c.data_ptr()}, stride0={c.stride(0)}).')
    return c, c.size(1), c.stride(0)


def _normalize_indices(indices: torch.Tensor, tokens: int, name: str, device: torch.device) -> torch.Tensor:
    """Validate and normalize sparse KV index tensors to contiguous int32."""
    if indices.device != device:
        raise ValueError(f'{name} must be on device {device}, got {indices.device}.')
    if indices.is_floating_point() or indices.dtype == torch.bool:
        raise TypeError(f'{name} must be an integer tensor, got {indices.dtype}.')
    idx = indices
    if idx.dim() == 3 and idx.size(1) == 1:
        idx = idx.squeeze(1)
    if idx.dim() != 2 or idx.size(0) != tokens:
        raise ValueError(f'{name} must have shape [{tokens}, (1,) K], got {tuple(indices.shape)}.')
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if idx.stride(1) != 1 or (idx.numel() > 0 and idx.data_ptr() % 4 != 0):
        idx = _ensure_aligned_contiguous(idx, align=4)
    return idx


def _normalize_lens(lens: torch.Tensor, tokens: int, name: str, device: torch.device) -> torch.Tensor:
    """Validate and normalize sparse sequence-length tensors to contiguous
    int32."""
    if lens.device != device:
        raise ValueError(f'{name} must be on device {device}, got {lens.device}.')
    if lens.is_floating_point() or lens.dtype == torch.bool:
        raise TypeError(f'{name} must be an integer tensor, got {lens.dtype}.')
    t = lens.reshape(-1)
    if t.numel() != tokens:
        raise ValueError(f'{name} length {t.numel()} != tokens {tokens}.')
    if t.dtype != torch.int32:
        t = t.to(torch.int32)
    return _ensure_aligned_contiguous(t, align=4)


def warmup_v41_sparse_mla_cute(
    device: torch.device | str | int | None = None,
    heads: int | tuple[int, ...] = (8, 16),
    has_compressed_options: tuple[bool, ...] = (False, True),
) -> None:
    """Pre-compile CuTe sparse MLA kernels for ``device`` before CUDA graph
    capture."""
    if not is_v41_sparse_mla_cute_available(device):
        return
    dev_idx = _resolve_cuda_device_index(device)
    if dev_idx is None:
        return
    head_list = (heads,) if isinstance(heads, int) else tuple(heads)
    head_rows_set = {8 if h <= 8 else _HEADS for h in head_list}
    for hr in sorted(head_rows_set):
        for has_comp in has_compressed_options:
            _partial_kernel(dev_idx, bool(has_comp), hr)
            _partial_fast_launcher(dev_idx, bool(has_comp), hr)
    _merge_kernel(dev_idx)
    _merge_fast_launcher(dev_idx)


def v41_sparse_mla_cute(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    compressed_cache: torch.Tensor | None = None,
    compressed_indices: torch.Tensor | None = None,
    compressed_lens: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    scale: float = V41_MLA_DIM**-0.5,
    out: torch.Tensor | None = None,
    *,
    splits: int | None = None,
) -> torch.Tensor:
    """Execute unpadded CuTe DSL sparse MLA over V4.1 584-byte FP8 caches.

    Computes a single softmax over ``concat(swa_keys, compressed_keys)`` plus
    ``attn_sink`` without deduplicating overlapping positions. Rows with zero
    valid keys (or all ``-1`` slots, or ``attn_sink == +inf``) produce exact
    zeros.

    Args:
        q: ``[T, H, 512]`` (or ``[B, S, H, 512]``) BF16 query tensor on CUDA.
        swa_cache: ``[num_slots, ring_cap, (1,) 584]`` FP8/uint8 SWA ring cache.
        swa_indices: ``[T, (1,) W]`` int32 global SWA slot indices (``-1`` pad).
        swa_lens: ``[T]`` int32 number of SWA slots to read per query token.
        compressed_cache: Optional ``[num_blocks, epb, (1,) 584]`` FP8/uint8
            secondary cache (paged compressed KV or Region-B draft KV).
        compressed_indices: Optional ``[T, (1,) K]`` int32 secondary indices.
        compressed_lens: Optional ``[T]`` int32 secondary lengths.
        attn_sink: Optional ``[H]`` FP32 attention sink logits (default ``-inf``).
        scale: Softmax scale (default ``512 ** -0.5``).
        out: Optional pre-allocated BF16 output matching ``q.shape``.
        splits: Optional explicit split-K factor (default auto-tuned per SM count).

    Returns:
        BF16 output tensor with the exact shape of ``q``.
    """
    orig_shape = q.shape
    q_3d = q.flatten(0, 1) if q.dim() == 4 else q
    if q_3d.dim() != 3 or q_3d.size(2) != V41_MLA_DIM:
        raise ValueError(
            f'q must have shape [T, H, {V41_MLA_DIM}] or [B, S, H, {V41_MLA_DIM}], got {tuple(orig_shape)}.'
        )
    if q_3d.dtype != torch.bfloat16:
        raise TypeError(f'v41_sparse_mla_cute requires bfloat16 q, got {q_3d.dtype}.')

    tokens, heads, _ = q_3d.shape
    device = q_3d.device

    if out is not None:
        if out.shape != orig_shape or out.dtype != torch.bfloat16 or out.device != device:
            raise ValueError(f'out must match q shape/dtype/device {tuple(orig_shape)}/bf16/{device}.')

    if attn_sink is not None:
        if attn_sink.device != device:
            raise ValueError(f'attn_sink must be on device {device}, got {attn_sink.device}.')
        if not attn_sink.is_floating_point():
            raise TypeError(f'attn_sink must be a floating-point tensor, got {attn_sink.dtype}.')
        if attn_sink.numel() < heads:
            raise ValueError(f'attn_sink length {attn_sink.numel()} < heads {heads}.')

    swa_u8, swa_block_size, swa_block_bytes = _normalize_v4_cache(swa_cache, 'swa_cache', device)
    swa_idx = _normalize_indices(swa_indices, tokens, 'swa_indices', device)
    swa_l = _normalize_lens(swa_lens, tokens, 'swa_lens', device)

    swa_cols = swa_idx.size(1)
    num_swa_slots = swa_u8.size(0)
    has_compressed = compressed_cache is not None
    cmp_u8 = None
    cmp_idx = None
    cmp_l = None
    cmp_block_size = 1
    cmp_block_bytes = 0
    num_comp_pages = 0
    cmp_indices_stride = 0
    cmp_cols = 0
    if has_compressed:
        if compressed_indices is None or compressed_lens is None:
            raise ValueError('compressed_indices and compressed_lens are required when compressed_cache is provided.')
        cmp_u8, cmp_block_size, cmp_block_bytes = _normalize_v4_cache(compressed_cache, 'compressed_cache', device)
        cmp_idx = _normalize_indices(compressed_indices, tokens, 'compressed_indices', device)
        cmp_l = _normalize_lens(compressed_lens, tokens, 'compressed_lens', device)
        num_comp_pages = cmp_u8.size(0)
        cmp_indices_stride = cmp_idx.stride(0)
        cmp_cols = cmp_idx.size(1)

    if heads > _MAX_GRID_ROWS:
        raise ValueError(f'v41_sparse_mla_cute heads={heads} exceeds CUDA grid limit {_MAX_GRID_ROWS}.')

    if q_3d.stride(2) != 1 or q_3d.stride(1) != V41_MLA_DIM or q_3d.stride(0) % 8 != 0 or q_3d.data_ptr() % 16 != 0:
        q_3d = _ensure_aligned_contiguous(q_3d, align=16)

    out_tensor = torch.empty(orig_shape, dtype=torch.bfloat16, device=device) if out is None else out
    out_3d = out_tensor.view(tokens, heads, V41_MLA_DIM) if out_tensor.dim() == 4 else out_tensor
    out_needs_copyback = False
    out_work = out_3d
    if (tokens > 0 and heads > 0
            and (out_3d.stride(2) != 1 or out_3d.stride(1) != V41_MLA_DIM or out_3d.stride(0) % 4 != 0
                 or out_3d.data_ptr() % 8 != 0)):
        out_work = torch.empty((tokens, heads, V41_MLA_DIM), dtype=torch.bfloat16, device=device)
        out_needs_copyback = True

    max_stride = max(
        q_3d.stride(0),
        out_work.stride(0),
        swa_idx.stride(0),
        swa_cols,
        swa_block_size,
        num_swa_slots,
        cmp_indices_stride,
        cmp_cols,
        cmp_block_size,
        num_comp_pages,
    )
    if not can_launch_v41_sparse_mla_cute(tokens, max_stride):
        raise ValueError(
            f'v41_sparse_mla_cute launch limits exceeded: rows={tokens} (max {_MAX_GRID_ROWS}), '
            f'max_stride={max_stride} (max {_MAX_INT32}).'
        )
    if not q_3d.is_cuda:
        raise ValueError('v41_sparse_mla_cute requires CUDA tensors.')
    if not _HAS_CUTE:
        raise RuntimeError('cutlass.cute is not available; cannot run v41_sparse_mla_cute.')

    if tokens == 0 or heads == 0:
        return out_tensor

    max_keys = swa_cols + cmp_cols
    swa_empty = num_swa_slots == 0 or swa_block_size == 0
    cmp_empty = (not has_compressed) or num_comp_pages == 0 or cmp_block_size == 0
    if max_keys == 0 or (swa_empty and cmp_empty):
        out_tensor.zero_()
        return out_tensor

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if attn_sink is None:
        sink = torch.full((heads,), float('-inf'), dtype=torch.float32, device=device)
    else:
        sink = attn_sink.reshape(-1)[:heads]
        if sink.dtype != torch.float32:
            sink = sink.to(dtype=torch.float32)
        sink = _ensure_aligned_contiguous(sink, align=4)

    if swa_empty:
        # Provide a valid >=584 B base address for speculative kind==0 loads while
        # num_swa_slots=0 ensures every SWA key is masked out cleanly.
        assert cmp_u8 is not None
        swa_cache_ptr = cmp_u8.data_ptr()
        swa_block_size = 1
        swa_block_bytes = 0
        num_swa_slots = 0
    else:
        swa_cache_ptr = swa_u8.data_ptr()

    if has_compressed:
        assert cmp_u8 is not None and cmp_idx is not None and cmp_l is not None
        cmp_cache_ptr = cmp_u8.data_ptr() if not cmp_empty else swa_cache_ptr
        if cmp_empty:
            cmp_block_size = 1
            cmp_block_bytes = 0
            num_comp_pages = 0
        cmp_indices_ptr = cmp_idx.data_ptr()
        cmp_lens_ptr = cmp_l.data_ptr()
    else:
        cmp_cache_ptr = 0
        cmp_indices_ptr = 0
        cmp_lens_ptr = 0

    chunks = (max_keys + _KEYS - 1) // _KEYS
    head_rows = 8 if heads <= 8 else _HEADS
    head_groups = (heads + head_rows - 1) // head_rows
    if splits is None:
        splits_eff = default_v41_sparse_mla_splits(tokens * head_groups, chunks, head_rows, dev_idx)
    else:
        splits_eff = max(1, min(int(splits), chunks))
    chunks_per_split = (chunks + splits_eff - 1) // splits_eff
    splits_eff = (chunks + chunks_per_split - 1) // chunks_per_split

    work = 0 if splits_eff == 1 else tokens * splits_eff * heads
    part = torch.empty((work, V41_MLA_DIM), dtype=torch.float32, device=device)
    stats = torch.empty((work, 2), dtype=torch.float32, device=device)
    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
    scale_log2 = float(scale) * _LOG2E

    fast_partial = _partial_fast_launcher(dev_idx, has_compressed, head_rows)
    if fast_partial is not None:
        pa = fast_partial.args
        pa.q = q_3d.data_ptr()
        pa.part = part.data_ptr()
        pa.stats = stats.data_ptr()
        pa.sink = sink.data_ptr()
        pa.out = out_work.data_ptr()
        pa.swa_cache = swa_cache_ptr
        pa.swa_idx = swa_idx.data_ptr()
        pa.swa_l = swa_l.data_ptr()
        pa.cmp_cache = cmp_cache_ptr
        pa.cmp_idx = cmp_indices_ptr
        pa.cmp_l = cmp_lens_ptr
        pa.tokens = tokens
        pa.heads = heads
        pa.q_stride = q_3d.stride(0)
        pa.swa_idx_stride = swa_idx.stride(0)
        pa.swa_cols = swa_cols
        pa.cmp_idx_stride = cmp_indices_stride
        pa.cmp_cols = cmp_cols
        pa.swa_bs = swa_block_size
        pa.swa_bb = swa_block_bytes
        pa.num_swa = num_swa_slots
        pa.cmp_bs = cmp_block_size
        pa.cmp_bb = cmp_block_bytes
        pa.num_cmp = num_comp_pages
        pa.splits = splits_eff
        pa.cps = chunks_per_split
        pa.scale = scale_log2
        pa.out_stride = out_work.stride(0)
        pa.stream = stream_ptr
        fast_partial.call()
    else:
        stream = _current_cu_stream(dev_idx)
        _partial_kernel(dev_idx, has_compressed, head_rows)(
            _tensor_ptr(BFloat16, q_3d, 16),
            _tensor_ptr(Float32, part, 16),
            _tensor_ptr(Float32, stats, 8),
            _tensor_ptr(Float32, sink, 4),
            _tensor_ptr(BFloat16, out_work, 4),
            Int64(swa_cache_ptr),
            Int64(swa_idx.data_ptr()),
            Int64(swa_l.data_ptr()),
            Int64(cmp_cache_ptr),
            Int64(cmp_indices_ptr),
            Int64(cmp_lens_ptr),
            Int32(tokens),
            Int32(heads),
            Int32(q_3d.stride(0)),
            Int32(swa_idx.stride(0)),
            Int32(swa_cols),
            Int32(cmp_indices_stride),
            Int32(cmp_cols),
            Int32(swa_block_size),
            Int64(swa_block_bytes),
            Int32(num_swa_slots),
            Int32(cmp_block_size),
            Int64(cmp_block_bytes),
            Int32(num_comp_pages),
            Int32(splits_eff),
            Int32(chunks_per_split),
            Float32(scale_log2),
            Int32(out_work.stride(0)),
            stream,
        )
    if splits_eff > 1:
        fast_merge = _merge_fast_launcher(dev_idx)
        if fast_merge is not None:
            ma = fast_merge.args
            ma.part = part.data_ptr()
            ma.stats = stats.data_ptr()
            ma.sink = sink.data_ptr()
            ma.out = out_work.data_ptr()
            ma.tokens = tokens
            ma.heads = heads
            ma.splits = splits_eff
            ma.out_stride = out_work.stride(0)
            ma.stream = stream_ptr
            fast_merge.call()
        else:
            stream = _current_cu_stream(dev_idx)
            _merge_kernel(dev_idx)(
                _tensor_ptr(Float32, part, 16),
                _tensor_ptr(Float32, stats, 8),
                _tensor_ptr(Float32, sink, 4),
                _tensor_ptr(BFloat16, out_work, 8),
                Int32(tokens),
                Int32(heads),
                Int32(splits_eff),
                Int32(out_work.stride(0)),
                stream,
            )

    if out_needs_copyback:
        out_3d.copy_(out_work)
    return out_tensor
