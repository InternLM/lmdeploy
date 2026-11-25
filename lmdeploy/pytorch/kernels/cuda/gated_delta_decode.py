# Copyright (c) OpenMMLab. All rights reserved.
"""Write the convolution history of live NCP decode rows to their request
slots."""
import triton
import triton.language as tl


@triton.jit
def _store_rows(dst, src, slots, DROW: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot > 0:
        offset = slot.to(tl.int64) * DROW
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        data = tl.load(src + row * WIDTH + col, col < WIDTH, 0)
        tl.store(dst + offset + col, data, col < WIDTH)


def store_decode_rows(dst, src, slots):
    """Write each active request to its own state slot; zero denotes graph
    padding."""
    width = src.numel() // slots.numel()
    _store_rows[(len(slots), triton.cdiv(width, 256))](
        dst, src.contiguous(), slots, dst.stride(0), width, 256)
