# Copyright (c) OpenMMLab. All rights reserved.
"""Shared sparse-index top-k kernels for MLA/NSA indexers.

The CUDA graph constraint is the important bit here: score width is a padded
graph bucket, but the real per-row length is carried by ``kv_seqlens``.  This
module therefore specializes only on model-config ``K`` and keeps the row
length as device data.
"""

from __future__ import annotations

import tilelang
import tilelang.language as T
import torch

tilelang.set_log_level('WARNING')

_SUPPORTED_TOPK = (512, 2048)
_FILL = -1
_THREADS = 1024
_RADIX_BITS = 8
_RADIX_SIZE = 1 << _RADIX_BITS
_STATE_SELECTED_BIN = 0
_STATE_COUNT_ABOVE = 1
_STATE_EMIT_GT_COUNT = 0
_STATE_EMIT_EQ_COUNT = 1

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}


def _ordered_fp32_key(score, canonical_zero: bool = False):
    """Map fp32 to an integer key whose unsigned order matches fp32 order."""
    if canonical_zero:
        score = T.if_then_else(score == 0, T.float32(0), score)
    bits = T.reinterpret(score, T.uint32)
    sign_mask = T.cast(0x80000000, T.uint32)
    all_ones = T.cast(0xFFFFFFFF, T.uint32)
    return T.if_then_else(T.bitwise_and(bits, sign_mask) == T.cast(0, T.uint32),
                          T.bitwise_xor(bits, sign_mask),
                          T.bitwise_xor(bits, all_ones))


def is_sparse_index_topk_supported(k: int) -> bool:
    """Return whether the TileLang byte-radix path has a compiled
    specialization."""
    return k in _SUPPORTED_TOPK


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _sparse_index_topk_byte_radix_kernel(top_k: int,
                                         fill: int = _FILL,
                                         threads: int = _THREADS,
                                         deterministic: bool = False,
                                         capacity: int = 0):
    num_tokens = T.dynamic('num_tokens')
    score_width = T.dynamic('score_width')
    score_stride = T.dynamic('score_stride')

    @T.macro
    def select(Scores, Out, row, seqlen):
        tidx = T.get_thread_binding(0)
        histogram = T.alloc_shared((_RADIX_SIZE,), T.int32)
        shared_state = T.alloc_shared((2,), T.int32)

        # If the real row length fits inside top_k, every valid position
        # is selected.
        if seqlen <= top_k:
            for i in T.Parallel(top_k):
                Out[row, i] = T.if_then_else(i < seqlen, i, fill)
        else:
            # Byte-radix threshold search.  Each round fixes one byte of the
            # fp32-order key and narrows the selected prefix until the final
            # threshold key is known.
            prefix_key = T.alloc_var(T.uint32)
            prefix_mask = T.alloc_var(T.uint32)
            rank = T.alloc_var(T.int32)
            prefix_key = T.cast(0, T.uint32)
            prefix_mask = T.cast(0, T.uint32)
            rank = top_k

            for round_idx in T.Unroll(4):
                shift = 24 - round_idx * _RADIX_BITS
                byte_mask = T.cast(255, T.uint32) << shift

                for bin_idx in T.Parallel(_RADIX_SIZE):
                    histogram[bin_idx] = 0

                pos = T.alloc_var(T.int32)
                pos = tidx
                while pos < seqlen:
                    key = _ordered_fp32_key(Scores[row, pos], deterministic)
                    if T.bitwise_and(key, prefix_mask) == prefix_key:
                        bin_u32 = T.bitwise_and(key >> shift, T.cast(255, T.uint32))
                        T.atomic_add(histogram[T.cast(bin_u32, T.int32)], 1)
                    pos += threads

                T.sync_threads()

                # One inclusive scan replaces a serial histogram walk in
                # each bin's thread. Counts remain exact integers.
                T.cumsum(histogram)
                T.sync_threads()
                if tidx < _RADIX_SIZE:
                    above_count = T.alloc_var(T.int32)
                    below_count = T.alloc_var(T.int32)
                    above_count = histogram[_RADIX_SIZE - 1] - histogram[tidx]
                    below_count = 0
                    if tidx > 0:
                        below_count = histogram[tidx - 1]
                    if above_count < rank and histogram[_RADIX_SIZE - 1] - below_count >= rank:
                        shared_state[_STATE_SELECTED_BIN] = tidx
                        shared_state[_STATE_COUNT_ABOVE] = above_count

                T.sync_threads()

                threshold_bin = shared_state[_STATE_SELECTED_BIN]
                prefix_key = T.bitwise_or(prefix_key, T.cast(threshold_bin, T.uint32) << shift)
                prefix_mask = T.bitwise_or(prefix_mask, byte_mask)
                rank -= shared_state[_STATE_COUNT_ABOVE]

            threshold_key = prefix_key

            if deterministic:
                # Preserve the radix threshold but emit in logical-index
                # order. Atomic output offsets vary between launches and
                # change sparse attention's BF16 softmax tile boundaries.
                # ``rank`` is the number of cutoff ties still needed; take
                # the lowest logical ids, independent of batch/CTA order.
                # The low/high halves count greater/equal keys together.
                # Each tile has at most 1024 entries, so neither count
                # can carry across the 16-bit boundary.
                counts_scan = T.alloc_shared((threads // 32, 32), T.uint32)
                warp_totals = T.alloc_shared((threads // 32,), T.uint32)
                emitted = T.alloc_var(T.int32)
                equal_seen = T.alloc_var(T.int32)
                emitted = 0
                equal_seen = 0
                for tile in T.serial(T.ceildiv(seqlen, threads)):
                    position = tile * threads + tidx
                    stable_key = T.alloc_var(T.uint32)
                    stable_key = T.cast(0, T.uint32)
                    if position < seqlen:
                        stable_key = _ordered_fp32_key(Scores[row, position], True)
                    counts_scan[tidx // 32, tidx % 32] = (
                        T.cast(position < seqlen and stable_key > threshold_key, T.uint32) +
                        (T.cast(position < seqlen and stable_key == threshold_key, T.uint32) << 16))
                    T.sync_threads()
                    # One row per warp avoids the shared 1D scan's serial
                    # walk over all 32 segments in warp zero.
                    T.cumsum(counts_scan, dim=1)
                    T.sync_threads()
                    for warp in T.Parallel(threads // 32):
                        warp_totals[warp] = counts_scan[warp, 31]
                    T.sync_threads()
                    T.cumsum(warp_totals)
                    T.sync_threads()
                    prefix = T.alloc_var(T.uint32)
                    prefix = counts_scan[tidx // 32, tidx % 32]
                    if tidx >= 32:
                        prefix += warp_totals[tidx // 32 - 1]
                    greater_prefix = T.cast(T.bitwise_and(prefix, T.uint32(65535)), T.int32)
                    equal_prefix = T.cast(prefix >> 16, T.int32)
                    selected = position < seqlen and (
                        stable_key > threshold_key or
                        (stable_key == threshold_key and equal_seen + equal_prefix <= rank))
                    if selected:
                        selected_prefix = (greater_prefix + T.min(equal_seen + equal_prefix, rank) -
                                           T.min(equal_seen, rank))
                        Out[row, emitted + selected_prefix - 1] = position
                    greater_total = T.cast(
                        T.bitwise_and(warp_totals[threads // 32 - 1], T.uint32(65535)), T.int32)
                    equal_total = T.cast(warp_totals[threads // 32 - 1] >> 16, T.int32)
                    emitted += greater_total + T.min(equal_seen + equal_total, rank) - T.min(equal_seen, rank)
                    equal_seen += equal_total
                    T.sync_threads()

            else:
                # Preserve the existing unordered path for other callers.
                # Reuse shared_state as counters for above/equal cutoff.
                if tidx == 0:
                    shared_state[_STATE_EMIT_GT_COUNT] = 0
                    shared_state[_STATE_EMIT_EQ_COUNT] = 0
                T.sync_threads()

                out_pos_buf = T.alloc_local((1,), T.int32)
                pos_emit_gt = T.alloc_var(T.int32)
                pos_emit_gt = tidx
                while pos_emit_gt < seqlen:
                    key = _ordered_fp32_key(Scores[row, pos_emit_gt])
                    if key > threshold_key:
                        out_pos_buf[0] = T.atomic_add(
                            shared_state[_STATE_EMIT_GT_COUNT], 1, return_prev=True)
                        if out_pos_buf[0] < top_k:
                            Out[row, out_pos_buf[0]] = pos_emit_gt
                    pos_emit_gt += threads

                T.sync_threads()
                gt_count = shared_state[_STATE_EMIT_GT_COUNT]

                # Tie order remains unspecified in the default path.
                pos_emit_eq = T.alloc_var(T.int32)
                pos_emit_eq = tidx
                while pos_emit_eq < seqlen:
                    key = _ordered_fp32_key(Scores[row, pos_emit_eq])
                    if key == threshold_key:
                        out_pos_buf[0] = gt_count + T.atomic_add(
                            shared_state[_STATE_EMIT_EQ_COUNT], 1, return_prev=True)
                        if out_pos_buf[0] < top_k:
                            Out[row, out_pos_buf[0]] = pos_emit_eq
                    pos_emit_eq += threads

    if capacity:

        @T.prim_func
        def sparse_index_topk_compact_kernel_(
            Scores: T.StridedTensor[(num_tokens, score_width), (score_stride, 1), T.float32],
            Seqlens: T.Tensor[(num_tokens,), T.int32],
            Out: T.Tensor[(num_tokens, top_k), T.int32],
            Packed: T.Tensor[(num_tokens, capacity), T.float32],
            Ids: T.Tensor[(num_tokens, capacity), T.int32],
            Size: T.Tensor[(num_tokens,), T.int32],
        ):
            _ = score_stride, capacity
            with T.Kernel(num_tokens, threads=threads) as row:
                # Valid compact rows contain at least top_k scores.
                if Size[row] > 0:
                    select(Packed, Out, row, Size[row])
                    T.sync_threads()
                    for i in T.Parallel(top_k):
                        Out[row, i] = Ids[row, Out[row, i]]
                else:
                    select(Scores, Out, row, T.min(Seqlens[row], score_width))

        return sparse_index_topk_compact_kernel_

    @T.prim_func
    def sparse_index_topk_byte_radix_kernel_(
        Scores: T.StridedTensor[(num_tokens, score_width), (score_stride, 1), T.float32],
        Seqlens: T.Tensor[(num_tokens,), T.int32],
        Out: T.Tensor[(num_tokens, top_k), T.int32],
    ):
        _ = score_stride, top_k
        with T.Kernel(num_tokens, threads=threads) as row:
            select(Scores, Out, row, T.min(Seqlens[row], score_width))

    return sparse_index_topk_byte_radix_kernel_


def sparse_index_topk(scores: torch.Tensor,
                      q_seqlens: torch.Tensor | None,
                      kv_seqlens: torch.Tensor,
                      k: int,
                      fill: int = _FILL,
                      descending: bool = True,
                      sorted: bool = False,
                      deterministic: bool = False) -> torch.Tensor:
    """Return top-k score indices for padded sparse-index score rows.

    Pass q_seqlens=None if kv_seqlens already has one length per row.
    The returned ids are packed but not score-sorted.  Sparse attention
    consumes them as a set of valid KV positions; avoiding final sorting is the
    point of this selector. Rows shorter than ``k`` are padded with ``fill``.
    With ``deterministic=True``, cutoff ties prefer lower logical ids and the
    selected ids are emitted in ascending index order (not score order).
    """
    if not descending:
        raise ValueError('sparse_index_topk only supports descending=True.')
    if sorted:
        raise ValueError('sparse_index_topk does not support sorted output.')
    if not is_sparse_index_topk_supported(k):
        raise ValueError(f'sparse_index_topk supports k in {_SUPPORTED_TOPK}, got {k}.')
    assert scores.is_cuda and kv_seqlens.is_cuda
    assert scores.dtype == torch.float32
    assert kv_seqlens.dtype == torch.int32
    assert scores.stride(-1) == 1

    num_tokens = scores.size(0)
    if num_tokens != kv_seqlens.size(0):
        assert q_seqlens is not None and q_seqlens.is_cuda and q_seqlens.dtype in (torch.int32, torch.int64)
        kv_seqlens = torch.repeat_interleave(kv_seqlens, q_seqlens, output_size=num_tokens)
    else:
        kv_seqlens = kv_seqlens.contiguous()

    out = torch.empty((num_tokens, k), device=scores.device, dtype=torch.int32)
    # Long KPool rows determine the tail of a ragged decode graph. Bound
    # scratch space by the number of rows, regardless of the real lengths.
    if (deterministic and k == 512 and 0 < num_tokens <= 128 and 16384 <= scores.size(1) <= 131072
            and torch.cuda.get_device_capability(scores.device) == (9, 0)):
        from .sparse_index_candidates import CAPACITY, compact_candidates
        candidates = compact_candidates(scores, kv_seqlens, k)
        kernel = _sparse_index_topk_byte_radix_kernel(k, fill, _THREADS, deterministic, CAPACITY)
        kernel(scores, kv_seqlens, out, *candidates)
    else:
        _sparse_index_topk_byte_radix_kernel(k, fill, _THREADS, deterministic)(scores, kv_seqlens, out)
    return out
