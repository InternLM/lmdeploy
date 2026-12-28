# Copyright (c) OpenMMLab. All rights reserved.
import triton
import triton.language as tl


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
