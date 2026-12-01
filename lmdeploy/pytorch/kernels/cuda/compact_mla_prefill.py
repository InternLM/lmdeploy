# Copyright (c) OpenMMLab. All rights reserved.
"""Prefill FA3 with bounded, batched reconstruction of compact NCP history."""
from dataclasses import dataclass
from functools import cache
from itertools import accumulate

import torch
import triton
import triton.language as tl

from .packed_linear import packed_linear

# Historical latent, packed projection and materialized K/V use < 384 MiB at 8192 rows.
# Query/output and the FA3 workspace are separate and scale with the current batch.
_HISTORY_TILE_ROWS = 8192


@dataclass(frozen=True)
class _HistoryTile:
    query_rows: slice
    slots: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int


@dataclass(frozen=True)
class ExpandedHistory:
    tiles: list[_HistoryTile]
    old_rows: torch.Tensor | None
    new_rows: slice | torch.Tensor | None


def prepare_expansion(meta, history, lengths, page_size, capacity=None):
    """Pack actual history across requests; each tile intersects a contiguous
    range of requests."""
    capacity = _HISTORY_TILE_ROWS if capacity is None else capacity
    if capacity < 1:
        raise ValueError('history tile capacity must be positive')
    if not any(history):
        return ExpandedHistory([], None, None)
    table = meta.block_offsets
    device = table.device
    qs = tuple(accumulate(lengths, initial=0))
    joined = qs[-1] + sum(history) <= capacity
    tiles = []
    pending = []
    free = capacity
    old_rows = []
    new_rows = []

    def flush():
        first, last = pending[0][0], pending[-1][0]
        ks = [0] * (last - first + 1)
        slots = []
        for i, start, count in pending:
            pos = torch.arange(start, start + count, device=device)
            slots.append(table[i, pos // page_size].long() * page_size + pos % page_size)
            ks[i - first] = count
        # In joined mode even a request with zero history has its new K/V in this call.
        if joined:
            first, last = 0, len(lengths) - 1
            ks = [h + q for h, q in zip(history, lengths)]
        cu_q = meta.cu_seqlens_q[first:last + 2]
        if first:
            cu_q = cu_q - qs[first]
        cu_k = torch.tensor(tuple(accumulate(ks, initial=0)), dtype=torch.int32, device=device)
        slots = slots[0] if len(slots) == 1 else torch.cat(slots)
        tiles.append(_HistoryTile(slice(qs[first], qs[last + 1]), slots, cu_q, cu_k,
                                  max(lengths[first:last + 1]), max(ks)))

    offset = 0
    for i, (h, q) in enumerate(zip(history, lengths)):
        if joined and len(lengths) > 1:
            old_rows.append(torch.arange(offset, offset + h, device=device))
            new_rows.append(torch.arange(offset + h, offset + h + q, device=device))
            offset += h + q
        start = 0
        while start < h:
            count = min(h - start, free)
            pending.append((i, start, count))
            free -= count
            start += count
            if not free:
                flush()
                pending.clear()
                free = capacity
    if pending:
        flush()
    if joined and len(lengths) == 1:
        return ExpandedHistory(tiles, None, slice(history[0], history[0] + lengths[0]))
    return ExpandedHistory(tiles, torch.cat(old_rows) if joined else None, torch.cat(new_rows) if joined else None)


@triton.jit
def _unpack(raw, pages, scales, gain, slots, dest, key, value, JOINED: tl.constexpr, HEADS: tl.constexpr):
    row = tl.program_id(0)
    heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    src = tl.load(slots + row)
    out = tl.load(dest + row) if JOINED else row
    d = tl.arange(0, 256)
    scale = tl.load(scales + src * 24 + heads)
    raw_base = (row * 24 + heads[:, None]) * 448
    k = tl.load(raw + raw_base + d[None, :], d[None, :] < 192, 0).to(tl.float32)
    k = k * scale[:, None] * tl.load(gain + d, d < 192, 0).to(tl.float32)[None, :]
    pos = tl.load(pages + src * 576 + 512 + d - 192, d >= 192, 0)
    v = tl.load(raw + raw_base + 192 + d[None, :])
    dst = (out * 24 + heads[:, None]) * 256 + d[None, :]
    tl.store(key + dst, tl.where(d[None, :] < 192, k, pos[None, :]))
    tl.store(value + dst, v)


@cache
def _prefill_ops():
    try:
        from ncp_flash_mla import prefill
    except ImportError:
        return None
    return prefill


def _expand(pages, scales, weights, slots, dest, count):
    ops = _prefill_ops()
    if ops is not None:
        return ops.expand_kv(pages, scales, slots, dest, weights.kv_up, weights.k_content_norm, output_rows=count)
    latent = pages.view(-1, 576)[slots, :512].contiguous()
    raw = packed_linear(latent, weights.kv_up)
    key = raw.new_empty((count, 24, 256))
    value = torch.empty_like(key)
    _unpack[(slots.numel(), 3)](raw, pages, scales, weights.k_content_norm, slots, dest, key, value,
                                 JOINED=dest is not None, HEADS=8, enable_fp_fusion=False)
    return key, value


@triton.jit
def _merge(acc, sums, partial, lse, sa: tl.constexpr, sb: tl.constexpr, pa: tl.constexpr, pb: tl.constexpr,
           pr: tl.constexpr, ph: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    x = tl.load(sums + row * sa + head * sb)
    y = tl.load(lse + row * pa + head * pb)
    top = tl.maximum(x, y)
    top = tl.where(top == -float('inf'), 0., top)
    a, b = tl.exp(x - top), tl.exp(y - top)
    total = a + b
    d = (row * 24 + head) * 256 + tl.arange(0, 256)
    lhs = tl.load(acc + d).to(tl.float32)
    rhs = tl.load(partial + row * pr + head * ph + tl.arange(0, 256)).to(tl.float32)
    tl.store(acc + d, (a * lhs + b * rhs) / tl.where(total > 0, total, 1.))
    tl.store(sums + row * sa + head * sb, top + tl.log(total))


def _merge_history(output, sums, partial, lse):
    ops = _prefill_ops()
    if ops is not None:
        return ops.merge_lse(output, sums, partial, lse)
    _merge[(len(partial), partial.size(1))](output, sums, partial, lse, *sums.stride(), *lse.stride(),
                                           partial.stride(0), partial.stride(1))


def expanded_prefill(query, key, value, pages, scales, weights, meta, plan):
    from flash_attn_interface import flash_attn_varlen_func as attention

    if plan.new_rows is not None:
        tile, = plan.tiles
        k, v = _expand(pages, scales, weights, tile.slots, plan.old_rows, len(key) + tile.slots.numel())
        k[plan.new_rows] = key
        v[plan.new_rows] = value
        return attention(query, k, v, tile.cu_q, tile.cu_k, tile.max_q, tile.max_k,
                         causal=True, softmax_scale=1 / 16)
    out, lse = attention(query, key, value, meta.cu_seqlens_q, meta.cu_seqlens_q,
                         meta.max_q_seqlen, meta.max_q_seqlen, causal=True, softmax_scale=1 / 16,
                         return_attn_probs=True)[:2]
    acc = out.float().contiguous()
    sums = lse.T.contiguous()
    for tile in plan.tiles:
        k, v = _expand(pages, scales, weights, tile.slots, None, tile.slots.numel())
        partial, old_lse = attention(query[tile.query_rows], k, v, tile.cu_q, tile.cu_k,
                                     tile.max_q, tile.max_k, causal=False, softmax_scale=1 / 16,
                                     return_attn_probs=True)[:2]
        _merge_history(acc[tile.query_rows], sums[tile.query_rows], partial, old_lse.T)
        del k, v
    return acc.to(query.dtype)
