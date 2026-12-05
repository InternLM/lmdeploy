# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper BF16 routing schedules, by the rows executed by this call."""
import torch

from ..utils import is_hopper


def supports_fused_routes(spec, rows):
    return (spec.eps == 1e-6 and rows.is_cuda and rows.dtype == torch.bfloat16
            and rows.ndim == 2 and rows.shape[1] == 4096 and is_hopper(rows.device))


def cross_schedule(sources, rows, captured):
    """Two launches amortize well at small graph shapes; eager favors one
    launch."""
    if captured:
        if rows <= (64 if sources == 3 else 32):
            return 'split'
    elif rows <= (1024 if sources == 3 else 768):
        return 'full'
    # The batched W1 changes the order of the reduction. Keep the row-wise W1
    # for large five-source inputs where the tiled projection exceeded tolerance.
    if sources == 5 and (rows < 64 or rows > 1024):
        return 'coefficients'
    return 'tiled_coefficients'
