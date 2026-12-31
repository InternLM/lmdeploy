# Copyright (c) OpenMMLab. All rights reserved.
"""Metadata for fixed-width non-causal SWA draft queries."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tokens(start, kv, slot, seq, pos, out_slot, ring, N: tl.constexpr, Q: tl.constexpr,
            W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = t // Q
    offset = t % Q
    mask = t < N
    absolute = tl.load(start + row, mask, 0) + offset
    length = tl.load(kv + row, mask, 0)
    sid = tl.load(slot + row, mask, -1)
    tl.store(seq + t, row, mask)
    tl.store(pos + t, offset, mask)
    tl.store(out_slot + t, sid, mask)
    tl.store(ring + t, tl.where(absolute < tl.maximum(length - W, 0), -1, absolute % C), mask)


@triton.jit
def _lengths(start, q, lens, flat, cu, N: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    length = tl.minimum(tl.load(start + row, row < N, 0), W) + tl.load(q + row, row < N, 0)
    tl.store(lens + row, length, row < N)
    tl.store(flat + row, length, row < N)
    tl.store(cu, 0)
    tl.store(cu + row + 1, tl.cumsum(length.to(tl.int32), 0), row < N)


def rectangular_swa_meta(start, q, kv, slot, cu_q, width, window, capacity):
    """Query rows are packed at constant width, including padded graph rows."""
    batch = q.numel()
    tokens = batch * width
    seq = start.new_empty(tokens)
    pos = cu_q.new_empty(tokens)
    out_slot = slot.new_empty(tokens)
    ring = start.new_empty(tokens)
    lens = start.new_empty(batch)
    flat = q.new_empty(batch, dtype=torch.int32)
    cu = flat.new_empty(batch + 1)
    _tokens[(triton.cdiv(tokens, 128),)](start, kv, slot, seq, pos, out_slot, ring, tokens, width, window,
                                        capacity, 128)
    _lengths[(1,)](start, q, lens, flat, cu, batch, window, triton.next_power_of_2(batch))
    return seq, pos, out_slot, ring, lens, flat, cu
