# Copyright (c) OpenMMLab. All rights reserved.
"""Top-p filtering for large-vocabulary BF16 speculative verification."""
import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version
from triton.language.extra.cuda import libdevice

logger = logging.getLogger(__name__)
_VERIFIED_TORCH = ((2, 11), (2, 12), (2, 13), (2, 14))


@lru_cache
def _supports_scan() -> bool:
    # The grouping and rounding below match the innermost-dimension scan in
    # these releases of ATen/native/cuda/ScanUtils.cuh. Recheck before widening.
    try:
        if (Version(torch.__version__).release[:2] in _VERIFIED_TORCH
                and Version(triton.__version__).release[:2] in ((3, 6), (3, 7), (3, 8))):
            return True
    except InvalidVersion:
        pass
    logger.info('Using PyTorch for speculative top-p filtering (unverified torch=%s, triton=%s).',
                torch.__version__, triton.__version__)
    return False


@triton.jit
def _spec_topp_partial(P, Partial, Sums, vocab, PAD: tl.constexpr):
    """Compute all row-local trees independent of the previous tile."""
    row, tile = tl.program_id(0), tl.program_id(1)
    off = tl.arange(0, 1024)
    col = tile * 1024 + off
    prefix = tl.load(P + row * vocab + col, col < vocab, 0.)

    # ATen uses a Sklansky inclusive scan with the previous tile total
    # folded into column zero *before* the scan. BF16 addition isn't
    # associative. Defer the leftmost join at each level so the remaining
    # trees cover [0], [1], [2,3], [4,7], ..., [512,1023] independently.
    for m in tl.static_range(9):
        span = 1 << m
        pairs = tl.reshape(prefix, (512 // (1 << m), 2 << m))
        offset = tl.arange(0, 2 << m)
        # Broadcast exactly one BF16 partial per pair of subtrees.
        left = tl.sum(tl.where(offset[None, :] == span - 1, pairs.to(tl.float32), 0.), 1)
        bias = tl.reshape(tl.broadcast_to(left[:, None], (512 // (1 << m), 2 << m)), (1024,))
        join = ((off & span) != 0) & (off >= 2 * span)
        prefix = tl.where(join, (prefix.to(tl.float32) + bias).to(tl.bfloat16), prefix)
    tl.store(Partial + row * vocab + col, prefix, col < vocab)
    # The rightmost elements of the eleven groups are at 2**i - 1.
    group = 31 - libdevice.clz(off + 1)
    dst = (row // 32 * PAD + tile * 11 + group) * 32 + row % 32
    tl.store(Sums + dst, prefix, (off & (off + 1)) == 0)


@triton.jit
def _spec_topp_carry(Sums, Offsets, PAD: tl.constexpr, UNROLL: tl.constexpr):
    """Perform the deferred joins in order, one row per lane."""
    lane = tl.program_id(0) * (PAD * 32) + tl.arange(0, 32)
    carry = tl.full((32,), 0., tl.bfloat16)
    for base in tl.range(0, PAD, UNROLL, num_stages=1):
        values = ()
        # Load ahead to hide memory latency along this serial chain.
        for j in tl.static_range(UNROLL):
            values += (tl.load(Sums + (base + j) * 32 + lane),)
        for j in tl.static_range(UNROLL):
            tl.store(Offsets + (base + j) * 32 + lane, carry)
            carry = (carry.to(tl.float32) + values[j].to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _spec_topp_scatter(Scores, Ids, P, TopP, Partial, Offsets, Drafts, Bonus, vocab, width, PAD: tl.constexpr):
    """Apply the exact rounded exclusive prefix and write kept logits."""
    row, tile = tl.program_id(0), tl.program_id(1)
    threshold = tl.load(TopP + row)
    base = (row // 32 * PAD + tile * 11) * 32 + row % 32
    start = tl.load(Offsets + base).to(tl.float32)
    largest = tl.load(P + row * vocab + tile * 1024).to(tl.float32)
    # Each group's prefix is nonnegative, and probabilities are sorted.
    # Subtract the largest probability for a conservative lower bound.
    # Tile zero must always keep column zero, even for a negative threshold.
    if ((start - largest).to(tl.bfloat16).to(tl.float32) > threshold) & (tile != 0):
        return

    off = tl.arange(0, 1024)
    col = tile * 1024 + off
    idx = row * vocab + col
    p = tl.load(P + idx, col < vocab, 0.)
    local = tl.load(Partial + idx, col < vocab, 0.)
    group = 32 - libdevice.clz(off)
    bias = tl.load(Offsets + base + group * 32)
    inclusive = (bias.to(tl.float32) + local.to(tl.float32)).to(tl.bfloat16)
    exclusive = (inclusive.to(tl.float32) - p.to(tl.float32)).to(tl.bfloat16)
    # Match masked_fill_(exclusive > top_p) for NaNs too.
    drop = exclusive.to(tl.float32) > threshold
    keep = ((drop == 0) | (col == 0)) & (col < vocab)
    value = tl.load(Scores + idx, keep, other=-float('inf'))
    request = row // width
    pos = row % width
    if pos == width - 1:
        tl.store(Bonus + request * vocab + col, value, keep)
    else:
        dest = tl.load(Ids + idx, keep, other=0)
        tl.store(Drafts + (request * (width - 1) + pos) * vocab + dest, value, keep)


def _filter(scores, ids, probs, top_p, width):
    rows, vocab = scores.shape
    batch = rows // width
    tiles = triton.cdiv(vocab, 1024)
    unroll = 128
    pad = triton.cdiv(tiles * 11, unroll) * unroll
    partial = torch.empty_like(probs)
    sums = probs.new_zeros((triton.cdiv(rows, 32), pad, 32))
    offsets = torch.empty_like(sums)
    drafts = scores.new_full((batch, width - 1, vocab), -torch.inf)
    bonus = scores.new_full((batch, vocab), -torch.inf)
    _spec_topp_partial[(rows, tiles)](probs, partial, sums, vocab, pad, num_warps=1)
    _spec_topp_carry[(triton.cdiv(rows, 32),)](sums, offsets, pad, unroll, num_warps=1)
    _spec_topp_scatter[(rows, tiles)](scores, ids, probs, top_p, partial, offsets, drafts, bonus, vocab, width, pad,
                                     num_warps=2)
    return drafts, bonus


@lru_cache
def _supports_sort() -> bool:
    # For these row sizes torch.sort uses stable radix ordering. Verify
    # ordering of BF16 zeros, infinities and NaN payloads before widening.
    from importlib.metadata import PackageNotFoundError, version
    try:
        tilelang_version = version('tilelang')
        if (Version(torch.__version__).release[:2] in _VERIFIED_TORCH
                and Version(tilelang_version).release[:3] == (0, 1, 11)):
            return True
    except PackageNotFoundError:
        tilelang_version = 'not installed'
    except InvalidVersion:
        pass
    logger.info('Using torch.sort for speculative top-p filtering (unverified torch=%s, tilelang=%s).',
                torch.__version__, tilelang_version)
    return False


def try_spec_topp(logits: torch.Tensor, top_p: torch.Tensor):
    """Restore filtered draft positions to vocab order and keep bonus rows
    sorted."""
    batch, width, vocab = logits.shape
    rows = batch * width
    # These bounds give ATen 512 threads (1024 columns) per scan block.
    if not (logits.is_cuda and logits.dtype == torch.bfloat16
            and width > 1 and 1 < rows <= 128 and 65536 <= vocab <= 262144
            and top_p.shape == (rows,) and top_p.device == logits.device
            and top_p.dtype == torch.float32 and top_p.is_contiguous()
            and torch.cuda.get_device_capability(logits.device)[0] == 9 and _supports_scan()):
        return None

    flat = logits.reshape(rows, vocab).contiguous()
    if vocab <= 163840 and _supports_sort():
        from .spec_sort import sort_bf16_rows
        scores, ids = sort_bf16_rows(flat)
    else:
        scores, ids = flat.sort(dim=1, descending=True)
    probs = scores.softmax(-1)
    drafts, bonus = _filter(scores, ids, probs, top_p, width)
    if batch == 1:
        # ATen uses CUB for a single row, not the multi-row scan above.
        # Reuse the sorted row and probabilities, before any masking.
        p = probs[-1:]
        drop = p.cumsum(1) - p > top_p[-1:]
        drop[:, 0] = False
        bonus = scores[-1:].masked_fill_(drop, -torch.inf)
    # Only the final rows enter the sampler, which returns ids of the
    # same dtype as its indices. Preserve its int64 contract.
    return drafts, bonus, ids.view(batch, width, vocab)[:, -1].long()
