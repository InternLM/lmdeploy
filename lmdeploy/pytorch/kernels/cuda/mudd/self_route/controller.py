# Copyright (c) OpenMMLab. All rights reserved.
"""Decode-only Self-MUDD controller with short output width."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from ..router import _activate_project, _project_router_scores


@triton.jit
def _split_project(x, weight, out, rows: tl.constexpr, width: tl.constexpr,
                  groups: tl.constexpr, columns: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    part = tl.program_id(1)
    col = tl.arange(0, columns)
    k = part * (4096 // groups) + tl.arange(0, tile)
    acc = tl.full((16, columns), 0., tl.float32)
    for block in range(4096 // (groups * tile)):
        inner = block * tile + k
        v = tl.load(x + row[:, None] * 4096 + inner[None, :], row[:, None] < rows, 0.)
        w = tl.load(weight + col[None, :] * 4096 + inner[:, None], col[None, :] < width, 0.)
        acc = tl.dot(v, w, acc)
    tl.store(out + (part * rows + row[:, None]) * width + col[None, :], acc,
             (row[:, None] < rows) & (col[None, :] < width))


def decode_self_scores(normalized, weights, spec, pair_bias=None, padded_router_w1=None):
    """Project live decode rows with the same W1 accumulation as the Self
    router."""
    rows = normalized.size(0)
    width = weights.router_w1.size(0)
    columns = max(16, triton.next_power_of_2(width))
    grid = triton.cdiv(rows, 16)
    scores = normalized.new_empty((rows, width))

    if spec.clock != 'concept':
        # Text W1 accumulates the full 4096-wide contraction in order.
        _project_router_scores[(grid,)](
            normalized, weights.router_w1, weights.router_w2, scores, rows, width, columns, 256, pair_bias,
            num_warps=4, enable_fp_fusion=False)
        return scores

    if spec.compute_streams == 1 or width % 8 == 0:
        # Aligned and padded concept W1 use cuBLAS. Preserve its operand
        # shape and let the fused epilogue consume the stored BF16 values.
        projection = weights.router_w1
        if spec.compute_streams == 1:
            projection = padded_router_w1
            if projection is None:
                projection = F.pad(weights.router_w1, (0, 0, 0, -width % 8))
        partials = F.linear(normalized, projection)[:, :width].contiguous()
        groups = 1
    else:
        # Unaligned concept W1 sums eight 512-element FP32 partials in order.
        groups = 8
        partials = normalized.new_empty((groups, rows, width), dtype=torch.float32)
        _split_project[(grid, groups)](
            normalized, weights.router_w1, partials, rows, width, groups, columns, 128, num_warps=4)

    _activate_project[(grid,)](
        partials, weights.router_w2, scores, rows, width, groups, columns, pair_bias,
        num_warps=4, enable_fp_fusion=False)
    return scores
