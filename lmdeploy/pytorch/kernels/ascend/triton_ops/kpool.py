# Copyright (c) OpenMMLab. All rights reserved.
"""Decode updates for GLM's four-token BF16 index pools."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kpool_update_kernel(keys, scores, tail_k, tail_s, ids, history, cache, table, ape,
                         state_stride, ring_stride, page_stride, table_stride,
                         RING: tl.constexpr, STEPS: tl.constexpr, ENTRIES: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    state = tl.load(ids + row)
    if state >= 0:
        start = tl.maximum(tl.load(history + row), 0)
        base = state.to(tl.int64) * state_stride
        slot = tl.arange(0, 4)
        dim = tl.arange(0, D)
        offsets = slot[:, None] * D + dim[None, :]
        read = base + (start % RING) * ring_stride + offsets
        k = tl.load(tail_k + read)
        s = tl.load(tail_s + read)
        for step in range(STEPS):
            pos = start + step
            lane = pos % 4
            token = (row * STEPS + step) * D + dim
            key = tl.load(keys + token)
            score = tl.load(scores + token)
            k = tl.where(slot[:, None] == lane, key[None, :], k)
            s = tl.where(slot[:, None] == lane, score[None, :], s)
            if lane == 3:
                logits = s.to(tl.float32) + tl.load(ape + offsets).to(tl.float32)
                w = tl.exp(logits - tl.max(logits, axis=0)[None, :])
                pooled = tl.sum(k.to(tl.float32) * w, axis=0) / tl.sum(w, axis=0)
                group = pos // 4
                page = tl.load(table + row * table_stride + group // ENTRIES)
                tl.store(cache + page.to(tl.int64) * page_stride + (group % ENTRIES) * D + dim, pooled)
            # A later rejection can resume from any intermediate checkpoint.
            keep = slot[:, None] < ((pos + 1) % 4)
            write = base + ((pos + 1) % RING) * ring_stride + offsets
            tl.store(tail_k + write, tl.where(keep, k, 0.))
            tl.store(tail_s + write, tl.where(keep, s, 0.))


def update_pools(key, score, tail_k, tail_s, ids, history, cache, table, ape, steps):
    """Return False for layouts that require the Torch path."""
    if (not 1 <= steps <= 4 or key.shape != (ids.numel() * steps, 128) or score.shape != key.shape
            or tail_k.shape != tail_s.shape or tail_k.stride() != tail_s.stride()
            or tail_k.shape[-2:] != (4, 128) or tail_k.stride()[-2:] != (128, 1)
            or cache.shape[2:] != (1, 128) or cache.stride(1) != 128 or cache.stride(-1) != 1
            or table.stride(1) != 1 or ape.shape != (4, 128)
            or any(t.dtype != torch.bfloat16 for t in (key, score, tail_k, tail_s, cache))
            or not all(t.is_contiguous() for t in (key, score, ids, history, ape))):
        return False
    ring, stride = (tail_k.size(1), tail_k.stride(1)) if tail_k.dim() == 4 else (1, 0)
    _kpool_update_kernel[(ids.numel(),)](
        key, score, tail_k, tail_s, ids, history, cache, table, ape,
        tail_k.stride(0), stride, cache.stride(0), table.stride(0),
        RING=ring, STEPS=steps, ENTRIES=cache.size(1), D=128)
    return True


@triton.jit
def _expand_indices(groups, lengths, output, TOPK: tl.constexpr, POOL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    width = TOPK + POOL - 1
    budget = TOPK // POOL
    length = tl.load(lengths + row).to(tl.int32)
    closed = length // POOL
    rank = cols // POOL
    lane = cols % POOL
    if groups is None:
        group = rank
    else:
        picked = tl.load(groups + row * budget + rank, mask=rank < budget, other=-1).to(tl.int32)
        # Preserve Top-K order only for rows whose closed pools do not all fit.
        group = tl.where(closed > budget, picked, rank)
    history = tl.minimum(closed, budget)
    valid = (rank < history) & (group >= 0) & (group < closed)
    tail = (rank == history) & (lane < length % POOL)
    token = tl.where(valid, group * POOL + lane, tl.where(tail, closed * POOL + lane, -1))
    tl.store(output + row * width + cols, token, mask=cols < width)


def expand_indices(groups: torch.Tensor | None, lengths: torch.Tensor, topk: int, pool_size: int):
    """Expand complete pools and append only the visible part of the current
    pool."""
    width = topk + pool_size - 1
    out = lengths.new_empty((lengths.numel(), width), dtype=torch.int32)
    block = 1024
    if groups is not None:
        groups = groups.contiguous()
    _expand_indices[(lengths.numel(), triton.cdiv(width, block))](
        groups, lengths.contiguous(), out, TOPK=topk, POOL=pool_size, BLOCK=block)
    return out


@triton.jit
def _append_causal_tail(indices, visible, output, TOPK: tl.constexpr, POOL: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, TILE)
    length = tl.load(visible + row)
    tail_start = length // POOL * POOL
    history = tl.minimum(tail_start, TOPK)
    width = TOPK + POOL - 1
    offset = row * width + cols
    selected = tl.load(indices + offset, mask=cols < history, other=-1)
    lane = cols - history
    token = tl.where((lane >= 0) & (lane < length - tail_start), tail_start + lane, selected)
    tl.store(output + offset, token, mask=cols < width)


def append_causal_tail(indices, visible, topk, pool_size):
    """CANN returns token indices for closed pools in TND order."""
    width = topk + pool_size - 1
    if indices.numel() != visible.numel() * width:
        raise ValueError('Unexpected PoolKeyIndexer output width.')
    output = indices.new_empty((visible.numel(), width), dtype=torch.int32)
    _append_causal_tail[(visible.numel(),)](
        indices.contiguous(), visible.contiguous(), output,
        TOPK=topk, POOL=pool_size, TILE=triton.next_power_of_2(width))
    return output
