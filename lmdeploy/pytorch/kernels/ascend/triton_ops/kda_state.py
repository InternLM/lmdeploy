# Copyright (c) OpenMMLab. All rights reserved.
"""Gather, scatter or stage rows of the Ascend KDA state pool."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_state_rows(src, dst, src_ids, dst_ids, size: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    src_row = row if src_ids is None else tl.load(src_ids + row)
    dst_row = row if dst_ids is None else tl.load(dst_ids + row)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(src + src_row.to(tl.int64) * size + offsets, mask=offsets < size, other=0.)
    tl.store(dst + dst_row.to(tl.int64) * size + offsets, values, mask=(dst_row >= 0) & (offsets < size))


def copy_state_rows(src: torch.Tensor, dst: torch.Tensor, src_ids=None, dst_ids=None):
    """Copy disjoint FP32 state rows.

    An omitted index selects consecutive rows.
    """
    count = src_ids.numel() if src_ids is not None else dst_ids.numel()
    size = src[0].numel()
    block = 8192
    _copy_state_rows[(count, triton.cdiv(size, block))](src, dst, src_ids, dst_ids, size, BLOCK=block)


@triton.jit
def _store_slots(src, dst, rows, slots, row_stride, slot_stride, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    row = tl.load(rows + i).to(tl.int64)
    if row >= 0:
        slot = tl.load(slots + i).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(src + i * SIZE + cols, mask=cols < SIZE, other=0.)
        tl.store(dst + row * row_stride + slot * slot_stride + cols, values, mask=cols < SIZE)


def store_slots(dst, rows, slots, values):
    """Scatter contiguous payloads into strided cache slots without writing
    padding rows."""
    size = dst.shape[2:].numel()
    if not dst[0, 0].is_contiguous() or values.numel() != rows.numel() * size:
        raise ValueError('Expected one contiguous cache payload per row.')
    block = min(triton.next_power_of_2(size), 8192)
    _store_slots[(rows.numel(), triton.cdiv(size, block))](
        values.contiguous(), dst, rows.contiguous(), slots.contiguous(), dst.stride(0), dst.stride(1),
        SIZE=size, BLOCK=block)
