# Copyright (c) OpenMMLab. All rights reserved.
"""Row-local scan whose arithmetic tree is independent of the row count."""
import torch
import triton
import triton.language as tl


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _scan_tiles(Input, Local, Sums, stride_b, stride_v, N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr,
                LOGITS: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    base = Input + row * stride_b
    x = tl.load(base + col * stride_v, col < N, other=0.).to(tl.float64)
    if LOGITS:
        maximum = tl.load(base).to(tl.float64)  # scores are sorted descending
        x = tl.where(col < N, tl.exp(x - maximum), 0.)
    # Parallel addition can round adjacent prefixes in different orders.
    prefix = tl.associative_scan(tl.cumsum(x, 0), 0, _max)
    tl.store(Local + row * N + col, prefix, col < N)
    tl.store(Sums + row * TILES + tile, tl.max(prefix, 0))


@triton.jit
def _scan_ends(Sums, Ends, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.full((), 0, tl.float64)
    for start in range(0, TILES, BLOCK):
        col = start + lane
        x = tl.load(Sums + row * TILES + col, col < TILES, other=0.)
        ends = acc + tl.associative_scan(tl.cumsum(x, 0), 0, _max)
        tl.store(Ends + row * TILES + col, ends, col < TILES)
        acc = tl.max(ends, 0)


@triton.jit
def _finish_scan(Local, Ends, Out, TopP, stride_b, stride_v, stride_p, N: tl.constexpr, TILES: tl.constexpr,
                 BLOCK: tl.constexpr, FILTER: tl.constexpr, FILTER_VALUE: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    col = tile * BLOCK + lane
    # Use adjacent ends of the same monotone sequence as bounds. Subtracting
    # the tile sum from an inclusive end can lose an earlier, smaller mass.
    ends = Ends + row * TILES
    begin = tl.load(ends + tile - 1, tile > 0, other=0.)
    end = tl.load(ends + tile)
    if FILTER:
        # For the first lane the exclusive mass is exactly the previous tile end.
        local = tl.load(Local + row * N + col - 1, (lane > 0) & (col < N), other=0.)
    else:
        local = tl.load(Local + row * N + col, col < N, other=0.)
    total = begin + local
    total = tl.where(total > end, end, total)
    if FILTER:
        top_p = tl.load(TopP + row * stride_p).to(tl.float64)
        cutoff = top_p * tl.load(ends + TILES - 1)
        mask = (col < N) & (col != 0) & (top_p < 1.) & (total > cutoff)
        tl.store(Out + row * stride_b + col * stride_v, FILTER_VALUE, mask)
    else:
        tl.store(Out + row * N + col, total, col < N)


def _fixed_scan(x, top_p=None, filter_value=0.):
    rows, n = x.shape
    filtering = top_p is not None
    out = x if filtering else torch.empty_like(x)
    if rows and n:
        tiles = triton.cdiv(n, 128)
        local = torch.empty((rows, n), device=x.device, dtype=torch.float64)
        sums = torch.empty((rows, tiles), device=x.device, dtype=torch.float64)
        ends = torch.empty_like(sums)
        _scan_tiles[(rows, tiles)](x, local, sums, *x.stride(), n, tiles, 128, filtering, num_warps=4)
        _scan_ends[(rows,)](sums, ends, tiles, 128, num_warps=4)
        _finish_scan[(rows, tiles)](local, ends, out, top_p, *out.stride(), top_p.stride(0) if filtering else 0,
                                    n, tiles, 128, filtering, filter_value, num_warps=4)
    return out


def fixed_probability_cumsum(probs: torch.Tensor):
    """Inclusive FP32 scan of contiguous nonnegative probabilities."""
    assert probs.is_cuda and probs.ndim == 2 and probs.dtype == torch.float32 and probs.is_contiguous()
    return _fixed_scan(probs)


def filter_top_p_sorted_(scores, top_p, filter_value):
    """Filter sorted logits in place using their exclusive unnormalized
    mass."""
    return _fixed_scan(scores, top_p, filter_value)
