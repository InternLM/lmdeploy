# Copyright (c) OpenMMLab. All rights reserved.
"""FP32 Sinkhorn normalization of GLM's four residual streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_kernel(weights, output, rows, eps: tl.constexpr, iters: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = row[:, None] * 16 + tl.arange(0, 4)[None, :]
    mask = row[:, None] < rows
    a = tl.load(weights + offsets, mask=mask, other=0.)
    b = tl.load(weights + offsets + 4, mask=mask, other=0.)
    c = tl.load(weights + offsets + 8, mask=mask, other=0.)
    d = tl.load(weights + offsets + 12, mask=mask, other=0.)
    # Match the sequential column reduction of torch.sum(dim=-2) on A3.
    denom = a + b + c + d + eps
    a, b, c, d = a / denom, b / denom, c / denom, d / denom
    for _ in range(iters - 1):
        a = a / (tl.sum(a, axis=1)[:, None] + eps)
        b = b / (tl.sum(b, axis=1)[:, None] + eps)
        c = c / (tl.sum(c, axis=1)[:, None] + eps)
        d = d / (tl.sum(d, axis=1)[:, None] + eps)
        denom = a + b + c + d + eps
        a, b, c, d = a / denom, b / denom, c / denom, d / denom
    tl.store(output + offsets, a, mask=mask)
    tl.store(output + offsets + 4, b, mask=mask)
    tl.store(output + offsets + 8, c, mask=mask)
    tl.store(output + offsets + 12, d, mask=mask)


def sinkhorn(weights: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    """Normalize each four-stream mixing matrix with alternating column and row
    reductions."""
    weights = weights.contiguous()
    out = torch.empty_like(weights)
    rows = weights.numel() // 16
    block = 8
    _sinkhorn_kernel[(triton.cdiv(rows, block),)](weights, out, rows, eps, iters, BLOCK=block)
    return out
