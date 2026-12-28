# Copyright (c) OpenMMLab. All rights reserved.
"""Two-pass stable BF16 sort for stochastic speculative verification."""

import tilelang
import tilelang.language as T
import torch

from lmdeploy.pytorch.kernels.cuda.sparse_index_dcp_topk import _block_prefix_sum
from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import _PASS_CONFIGS


def _desc(value):
    """CUB descending keys, with both signs of zero in the same bin."""
    # Read back the original bits (including -0 and NaN payloads) after sorting.
    bits = T.cast(T.reinterpret(value, T.uint16), T.uint32)
    return T.if_then_else(
        (bits & T.uint32(32767)) == T.uint32(0),
        T.uint32(32767),
        T.if_then_else(bits >= T.uint32(32768), bits, bits ^ T.uint32(32767)),
    )


_RADIX_CONFIG = {**_PASS_CONFIGS, tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}


@tilelang.jit(pass_configs=_RADIX_CONFIG)
def _segmented_radix_sort(n: int):
    """Stable one-row segments, one pass per byte of the BF16 key."""
    items = 16
    m = T.dynamic('m')
    blocks = (n + 256 * items - 1) // (256 * items)

    @T.macro
    def local_histogram(X, Tmp, Hist, high):
        with T.Kernel(blocks, m, threads=256) as (block, row):
            tid = T.get_thread_binding(0)
            bins = T.alloc_shared((8, 256), T.int32)
            for warp in T.Unroll(8):
                bins[warp, tid] = 0
            T.sync_threads()
            for i in T.Unroll(items):
                col = (block * items + i) * 256 + tid
                if col < n:
                    if high:
                        digit = T.cast(T.cast(Tmp[row, col], T.uint32) >> 24, T.int32)
                        T.atomic_add(bins[tid // 32, digit], 1)
                    else:
                        digit = T.cast(_desc(X[row, col]) & T.uint32(255), T.int32)
                        T.atomic_add(bins[tid // 32, digit], 1)
            T.sync_threads()
            total = T.alloc_var(T.int32, init=0)
            for warp in T.Unroll(8):
                total += bins[warp, tid]
            Hist[row, block, tid] = total

    @T.macro
    def scan(Hist):
        # The output base for a digit includes all smaller digits across
        # the row plus all earlier tiles of that same digit.
        with T.Kernel(m, threads=256) as row:
            tid = T.get_thread_binding(0)
            warp_totals = T.alloc_shared((8,), T.int32)
            prefix = T.alloc_local((blocks,), T.int32)
            total = T.alloc_var(T.int32, init=0)
            for i in T.Unroll(blocks):
                prefix[i] = total
                total += Hist[row, i, tid]
            base = _block_prefix_sum(total, warp_totals, 256) - total
            for i in T.Unroll(blocks):
                Hist[row, i, tid] = base + prefix[i]

    @T.macro
    def scatter(X, Tmp, Hist, Val, Indices, high):
        # Process each warp's 512 inputs in original order. Equal digits
        # are ranked by warp, iteration, then lane. This preserves vocab-ID
        # order within BF16 ties, which matters for seeded sampling.
        with T.Kernel(blocks, m, threads=256) as (block, row):
            tid = T.get_thread_binding(0)
            lane = tid % 32
            warp = tid // 32
            lower = (T.uint32(1) << lane) - T.uint32(1)
            bins = T.alloc_shared((8, 256), T.int32)
            warp_totals = T.alloc_shared((8,), T.int32)
            bases = T.alloc_shared((256,), T.int32)
            packed = T.alloc_shared((256 * items,), T.uint32)
            keys = T.alloc_local((items,), T.uint32)
            ranks = T.alloc_local((items,), T.int32)
            for w in T.Unroll(8):
                bins[w, tid] = 0
            for j in T.Unroll(items):
                pos = (warp * items + j) * 32 + lane
                col = block * (256 * items) + pos
                # Only the last tile has padding. It sorts after all
                # real keys by stability and is discarded on writeback.
                keys[j] = T.uint32(0xFFFFFFFF)
                if col < n:
                    if high:
                        keys[j] = T.cast(Tmp[row, col], T.uint32)
                    else:
                        k = _desc(X[row, col])
                        # Current digit in the top byte, next digit
                        # just below and a tile-local offset in low bits.
                        keys[j] = (k << 24) | ((k >> 8) << 16) | T.cast(pos, T.uint32)
            T.sync_threads()
            for j in T.Unroll(items):
                digit = T.cast(keys[j] >> 24, T.int32)
                mask = T.match_any_sync(digit)
                ordinal = T.cast(T.popcount(mask & lower), T.int32)
                ranks[j] = bins[warp, digit] + ordinal
                T.sync_warp()
                if ordinal == 0:
                    bins[warp, digit] = ranks[j] + T.cast(T.popcount(mask), T.int32)
                T.sync_warp()
            T.sync_threads()
            total = T.alloc_var(T.int32, init=0)
            for w in T.Unroll(8):
                total += bins[w, tid]
            local = T.alloc_var(T.int32)
            local = _block_prefix_sum(total, warp_totals, 256) - total
            # Reorder into a contiguous shared tile, then write the
            # tile's digit runs to the corresponding global bases.
            bases[tid] = Hist[row, block, tid] - local
            for w in T.Unroll(8):
                size = T.alloc_var(T.int32)
                size = bins[w, tid]
                bins[w, tid] = local
                local += size
            T.sync_threads()
            for j in T.Unroll(items):
                digit = T.cast(keys[j] >> 24, T.int32)
                dst = bins[warp, digit] + ranks[j]
                packed[dst] = keys[j]
            T.sync_threads()
            for j in T.Unroll(items):
                pos = j * 256 + tid
                if block * (256 * items) + pos < n:
                    v = packed[pos]
                    out = bases[T.cast(v >> 24, T.int32)] + pos
                    if high:
                        src = T.cast(v & T.uint32(0xFFFFFF), T.int32)
                        Indices[row, out] = src
                        Val[row, out] = X[row, src]
                    else:
                        src = block * (256 * items) + T.cast(v & T.uint32(0xFFFF), T.int32)
                        # Carry the high digit and the full 24-bit
                        # original column across passes in one word.
                        Tmp[row, out] = T.cast((v << 8) & T.uint32(0xFF000000), T.int32) | src

    @T.prim_func
    def segmented_radix_sort(
        X: T.Tensor[(m, n), T.bfloat16],
        Tmp: T.Tensor[(m, n), T.int32],
        Hist: T.Tensor[(m, blocks, 256), T.int32],
        Val: T.Tensor[(m, n), T.bfloat16],
        Indices: T.Tensor[(m, n), T.int32],
    ):
        local_histogram(X, Tmp, Hist, False)
        scan(Hist)
        scatter(X, Tmp, Hist, Val, Indices, False)
        local_histogram(X, Tmp, Hist, True)
        scan(Hist)
        scatter(X, Tmp, Hist, Val, Indices, True)

    return segmented_radix_sort


def sort_bf16_rows(x: torch.Tensor):
    """Sort descending on the verified speculative top-p path."""
    rows, vocab = x.shape
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    assert 1 < rows <= 128 and 65536 <= vocab <= 163840
    blocks = (vocab + 4095) // 4096
    values = torch.empty_like(x)
    ids = torch.empty_like(x, dtype=torch.int32)
    tmp = torch.empty_like(ids)
    histogram = ids.new_empty((rows, blocks, 256))
    _segmented_radix_sort(vocab)(x, tmp, histogram, values, ids)
    return values, ids
