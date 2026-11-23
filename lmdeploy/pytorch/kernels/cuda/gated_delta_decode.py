# Copyright (c) OpenMMLab. All rights reserved.
"""Pack a single live GDN chunk per decoding request into graph-stable
storage."""
import triton
import triton.language as tl


@triton.jit
def _pack_tail(old, new, packed, slots, offsets, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    pos = tl.program_id(1)
    start = tl.load(offsets + req)
    end = tl.load(offsets + req + 1)
    if start + pos < end:
        col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        if start + pos + 1 == end:
            value = tl.load(new + req * WIDTH + col, col < WIDTH, 0)
        else:
            slot = tl.load(slots + req)
            value = tl.load(old + slot * STRIDE + pos * WIDTH + col, col < WIDTH, 0)
        tl.store(packed + (start + pos) * WIDTH + col, value, col < WIDTH)


@triton.jit
def _commit_boundary(state, final, slots, offsets, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    slot = tl.load(slots + req)
    if (slot > 0) & (tl.load(offsets + req + 1) - tl.load(offsets + req) == 64):
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(final + req * WIDTH + col, col < WIDTH, 0)
        tl.store(state + slot * STRIDE + col, value, col < WIDTH)


def pack_decode_tail(old, new, packed, slots, offsets):
    width = new.numel() // slots.numel()
    _pack_tail[(len(slots), 64, triton.cdiv(width, 256))](
        old, new.contiguous(), packed, slots, offsets, old.stride(0), width, 256)


def commit_decode_boundary(state, final, slots, offsets):
    width = final.numel() // slots.numel()
    _commit_boundary[(len(slots), triton.cdiv(width, 1024))](
        state, final.contiguous(), slots, offsets, state.stride(0), width, 1024)


@triton.jit
def _store_rows(dst, src, slots, positions, DROW: tl.constexpr, DPOS: tl.constexpr, WIDTH: tl.constexpr,
                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot > 0:
        offset = slot.to(tl.int64) * DROW
        if DPOS:
            offset += tl.load(positions + row) * DPOS
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        data = tl.load(src + row * WIDTH + col, col < WIDTH, 0)
        tl.store(dst + offset + col, data, col < WIDTH)


def store_decode_rows(dst, src, slots, positions=None):
    """Write each active request to its own state slot; zero denotes graph
    padding."""
    width = src.numel() // slots.numel()
    pos_stride = dst.stride(1) if positions is not None else 0
    _store_rows[(len(slots), triton.cdiv(width, 256))](
        dst, src.contiguous(), slots, slots if positions is None else positions,
        dst.stride(0), pos_stride, width, 256)
