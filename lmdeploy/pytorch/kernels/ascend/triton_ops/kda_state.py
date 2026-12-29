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
    if src_ids is not None:
        src_ids = src_ids.contiguous()
    if dst_ids is not None:
        dst_ids = dst_ids.contiguous()
    size = src[0].numel()
    block = 8192
    _copy_state_rows[(count, triton.cdiv(size, block))](src, dst, src_ids, dst_ids, size, BLOCK=block)
