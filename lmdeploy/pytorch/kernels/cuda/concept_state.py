# Copyright (c) OpenMMLab. All rights reserved.
"""Packed four-position pooling and causal concept state transitions."""
import triton
import triton.language as tl


@triton.jit
def pool_rows(inputs, carries, outputs, row_indices, slots, WIDTH: tl.constexpr,
              CARRY_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row)
    for source in tl.static_range(len(inputs)):
        total = tl.full((BLOCK,), 0.0, tl.float32)
        for i in tl.static_range(4):
            index = tl.load(row_indices + row * 4 + i)
            fresh = tl.load(inputs[source] + index * WIDTH + col, (index >= 0) & (col < WIDTH), 0)
            old = tl.load(carries[source] + slot * CARRY_STRIDES[source][0]
                          + (-index - 1) * CARRY_STRIDES[source][1] + col, (index < 0) & (col < WIDTH), 0)
            total += tl.where(index >= 0, fresh, old).to(tl.float32)
        tl.store(outputs[source] + row * WIDTH + col, total * 0.25, col < WIDTH)


@triton.jit
def update_carry(inputs, carries, row_indices, slots, WIDTH: tl.constexpr,
                 CARRY_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    tail = tl.program_id(1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + request)
    if slot == 0:
        return
    index = tl.load(row_indices + request * 3 + tail)
    for source in tl.static_range(len(inputs)):
        dst = carries[source] + slot * CARRY_STRIDES[source][0] + tail * CARRY_STRIDES[source][1] + col
        fresh = tl.load(inputs[source] + index * WIDTH + col, (index >= 0) & (col < WIDTH), 0)
        # An old row can survive only before any group completes. Its old and
        # new carry index are identical, so no program reads another writer.
        old = tl.load(dst, (index < 0) & (index != -4) & (col < WIDTH), 0)
        tl.store(dst, tl.where(index >= 0, fresh, old), col < WIDTH)


@triton.jit
def align_rows(inputs, latest, outputs, choices, WIDTH: tl.constexpr,
               LATEST_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(choices + row)
    for source in tl.static_range(len(inputs)):
        fresh = tl.load(inputs[source] + index * WIDTH + col, (index >= 0) & (col < WIDTH), 0)
        old = tl.load(latest[source] + (-index - 1) * LATEST_STRIDES[source] + col,
                      (index < 0) & (col < WIDTH), 0)
        tl.store(outputs[source] + row * WIDTH + col, tl.where(index >= 0, fresh, old), col < WIDTH)


@triton.jit
def update_latest(inputs, latest, last_rows, slots, WIDTH: tl.constexpr,
                  LATEST_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(last_rows + request)
    slot = tl.load(slots + request)
    if slot == 0:
        return
    for source in tl.static_range(len(inputs)):
        value = tl.load(inputs[source] + row * WIDTH + col, col < WIDTH, 0)
        tl.store(latest[source] + slot * LATEST_STRIDES[source] + col, value, col < WIDTH)


@triton.jit
def _add_indexed_rows(streams, strides, delta, choices, outputs, rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(choices + row)
    update = tl.load(delta + source * WIDTH + cols, cols < WIDTH, 0).to(tl.float32)
    for role in tl.static_range(len(streams)):
        x = tl.load(streams[role] + row * strides[role] + cols, cols < WIDTH, 0).to(tl.float32)
        tl.store(outputs + (role * rows + row) * WIDTH + cols, x + update, cols < WIDTH)


def add_indexed_rows(streams, delta, indices):
    """Broadcast a compact delta directly into one or four packed text
    outputs."""
    rows, width = streams[0].shape
    streams = tuple(x if x.stride(-1) == 1 else x.contiguous() for x in streams)
    out = delta.new_empty((len(streams), rows, width))
    if rows:
        _add_indexed_rows[(rows, triton.cdiv(width, 512))](
            streams, tuple(x.stride(0) for x in streams), delta.contiguous(), indices, out, rows, width, 512)
    return out.unbind()
