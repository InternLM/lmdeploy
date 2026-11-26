# Copyright (c) OpenMMLab. All rights reserved.
"""BF16 projection over live rows with explicit FP32 accumulation."""
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['rows'])
def _packed_mm(x, weight, bias, output, rows, width: tl.constexpr, features: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               groups: tl.constexpr, has_bias: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    blocks: tl.constexpr = tl.cdiv(tl.cdiv(features, BK), groups)
    acc = tl.full((BM, BN), 0, tl.float32)
    for group in range(groups):
        partial = tl.full((BM, BN), 0, tl.float32)
        for tile in range(blocks):
            k = (group * blocks + tile) * BK + inner
            a = tl.load(x + row[:, None] * features + k[None, :],
                        (row[:, None] < rows) & (k[None, :] < features), other=0.)
            b = tl.load(weight + col[None, :] * features + k[:, None],
                        (col[None, :] < width) & (k[:, None] < features), other=0.)
            partial = tl.dot(a, b, partial)
        acc += partial
    if has_bias:
        acc += tl.load(bias + col, col < width, other=0.).to(tl.float32)[None, :]
    tl.store(output + row[:, None] * width + col[None, :], acc,
             (row[:, None] < rows) & (col[None, :] < width))


def packed_linear(x, weight, bias=None, *, groups=1, tile_n=None):
    """Project live rows.

    Narrow concept routers sum independent FP32 partials in order.
    """
    rows, features = x.shape
    width = weight.shape[0]
    if rows >= 256 and width > 64 and groups == 1:
        return F.linear(x, weight, bias)
    output = x.new_empty((rows, width))
    if rows:
        if tile_n is None:
            tile_n = 32 if groups > 1 else 64
        tile_k = 64 if groups > 1 else 128
        grid = (triton.cdiv(rows, 16), triton.cdiv(width, tile_n))
        _packed_mm[grid](x.contiguous(), weight.contiguous(), bias, output, rows, width, features,
                         16, tile_n, tile_k, groups, bias is not None, enable_fp_fusion=False)
    return output
