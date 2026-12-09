# Copyright (c) OpenMMLab. All rights reserved.
"""Checkpoint-specific V4.1 FP8 conversion for grouped output weights."""

import torch


def dequantize_wo_a_shard(weight: torch.Tensor, scale: torch.Tensor,
                          groups: int, tp_size: int = 1, tp_rank: int = 0,
                          block_size: int = 32) -> torch.Tensor:
    """Return [local groups, input width, output width] in BF16.

    Official V4.1 stores ``wo_a`` as [groups*out, in] with 32x32 E8M0
    scales. V4.0 used 128x128 and must not be reused for this checkpoint.
    """
    if weight.ndim != 2 or scale.ndim != 2 or groups < 1 or tp_size < 1:
        raise ValueError('Invalid V4.1 wo_a geometry.')
    out, width = weight.shape
    if out % groups or groups % tp_size or not 0 <= tp_rank < tp_size:
        raise ValueError('V4.1 wo_a groups must divide checkpoint rows and TP size.')
    if out % block_size or width % block_size or scale.shape != (out // block_size, width // block_size):
        raise ValueError('V4.1 wo_a scale shape does not match 32x32 weight blocks.')
    groups_per_rank = groups // tp_size
    rows_per_rank = groups_per_rank * (out // groups)
    first = tp_rank * rows_per_rank
    weight = weight[first:first + rows_per_rank]
    scale = scale[first // block_size:(first + rows_per_rank) // block_size]
    dequant = weight.float().unflatten(0, (-1, block_size)).unflatten(-1, (-1, block_size))
    dequant = (dequant * scale.float()[:, None, :, None]).flatten(2, 3).flatten(0, 1)
    return dequant.reshape(groups_per_rank, out // groups, width).transpose(-1, -2).contiguous().bfloat16()
