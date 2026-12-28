# Copyright (c) OpenMMLab. All rights reserved.
"""Bound the work of deterministic Top-K on long, ragged KPool rows."""

import torch
import triton
import triton.language as tl

CAPACITY = 4096
_SAMPLE = 2048
_TILE = 2048
_MAX_GROUPS = 131072


@triton.jit
def _candidate_length(Lengths, row, width):
    # Never select from a truncated prefix. A zero candidate count sends
    # this row to the full selector with its original length.
    length = tl.load(Lengths + row)
    return tl.where(length <= width, length, 0)


@triton.jit
def _estimate_pivot(Scores, Lengths, Pivot, width, stride, SAMPLE: tl.constexpr):
    row = tl.program_id(0)
    length = _candidate_length(Lengths, row, width)
    if length <= SAMPLE:
        return
    # A loose lower bound normally leaves about twice K entries. The
    # full-row counts below validate it, including for biased samples.
    columns = tl.arange(0, SAMPLE) * length // SAMPLE
    values = tl.load(Scores + row.to(tl.int64) * stride + columns)
    low = tl.min(values, 0)
    high = tl.max(values, 0)
    for _ in tl.static_range(8):
        mid = (low + high) * 0.5
        count = tl.sum((values >= mid).to(tl.int32), 0)
        enough = count * length >= 1024 * SAMPLE
        low = tl.where(enough, mid, low)
        high = tl.where(enough, high, mid)
    # Choosing an actual score lets us trim long runs of ties.
    pivot = tl.min(tl.where(values >= low, values, float('inf')), 0)
    tl.store(Pivot + row, pivot)


@triton.jit
def _classify(Scores, Pivot, row, columns, length, stride):
    values = tl.load(Scores + row.to(tl.int64) * stride + columns, columns < length, 0.)
    pivot = tl.load(Pivot + row)
    higher = (columns < length) & (values > pivot)
    ties = (columns < length) & (values == pivot)
    # Both counters fit in 16 bits within one tile. Split before summing tiles.
    flags = higher.to(tl.int32) | (ties.to(tl.int32) << 16)
    return values, higher, ties, flags


@triton.jit
def _count_candidates(Scores, Lengths, Pivot, Counts, width, stride,
                      SAMPLE: tl.constexpr, TILE: tl.constexpr, CAP: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    length = _candidate_length(Lengths, row, width)
    dest = Counts + row * tl.num_programs(1) + tile
    if length <= SAMPLE or tile * TILE >= length:
        tl.store(dest, 0)
        return
    columns = tile * TILE + tl.arange(0, TILE)
    values, _, _, flags = _classify(Scores, Pivot, row, columns, length, stride)
    # Defer NaNs and subnormals to the original FP32 radix key, independently
    # of the comparison/flush-to-zero modes of the two kernel compilers.
    bits = values.to(tl.int32, bitcast=True) & 0x7fffffff
    unusual = (bits > 0x7f800000) | ((bits > 0) & (bits < 0x00800000))
    count = tl.where(tl.max(unusual.to(tl.int32), 0) != 0, CAP + 1, tl.sum(flags, 0))
    tl.store(dest, count)


@triton.jit
def _pack_candidates(Scores, Lengths, Pivot, Counts, Packed, Ids, Sizes, width, stride,
                     K: tl.constexpr, SAMPLE: tl.constexpr, TILE: tl.constexpr,
                     CAP: tl.constexpr, N_TILES: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    length = _candidate_length(Lengths, row, width)
    if length <= SAMPLE or tile * TILE >= length:
        if tile == 0:
            tl.store(Sizes + row, 0)
        return
    tiles = tl.arange(0, N_TILES)
    counts = tl.load(Counts + row * tl.num_programs(1) + tiles, tiles < tl.num_programs(1), 0)
    above = tl.sum(counts & 65535, 0)
    equal = tl.sum(counts >> 16, 0)
    needed = tl.maximum(0, K - above)
    total = above + tl.minimum(equal, needed)
    # If there are at least K winners, no lower score can be in the top K.
    # Zero asks the selector to use the unfiltered row, with no CPU sync.
    if tile == 0:
        tl.store(Sizes + row, tl.where((total >= K) & (total <= CAP), total, 0))
    if total < K or total > CAP:
        return

    before = tl.where(tiles < tile, counts, 0)
    columns = tile * TILE + tl.arange(0, TILE)
    values, higher, ties, flags = _classify(Scores, Pivot, row, columns, length, stride)
    prefix = tl.cumsum(flags, 0)
    higher_end = tl.sum(before & 65535, 0) + (prefix & 65535)
    ties_end = tl.sum(before >> 16, 0) + (prefix >> 16)
    keep = higher | (ties & (ties_end <= needed))
    # Compact in logical order so the radix selector's tie break and
    # attention's reduction order are identical to a full scan.
    index = row * CAP + higher_end + tl.minimum(ties_end, needed) - 1
    tl.store(Packed + index, values, keep)
    tl.store(Ids + index, columns, keep)


def compact_candidates(scores: torch.Tensor, lengths: torch.Tensor, k: int):
    """Return scores, ascending original indices, and checked sizes per row."""
    # CUDA graphs pad scores to the entire KV pool. Bound the grid by
    # the scan budget and check eligibility per row on every replay.
    rows, width = scores.shape
    width = min(width, _MAX_GROUPS)
    stride = scores.stride(0)
    tiles = triton.cdiv(width, _TILE)
    pivot = scores.new_empty(rows)
    counts = lengths.new_empty((rows, tiles))
    packed = scores.new_empty((rows, CAPACITY))
    ids = lengths.new_empty((rows, CAPACITY))
    sizes = lengths.new_empty(rows)
    _estimate_pivot[(rows,)](scores, lengths, pivot, width, stride, _SAMPLE)
    _count_candidates[(rows, tiles)](scores, lengths, pivot, counts, width, stride, _SAMPLE, _TILE, CAPACITY)
    _pack_candidates[(rows, tiles)](scores, lengths, pivot, counts, packed, ids, sizes, width, stride, k,
                                    _SAMPLE, _TILE, CAPACITY, triton.next_power_of_2(tiles))
    return packed, ids, sizes
