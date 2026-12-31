# Copyright (c) OpenMMLab. All rights reserved.
"""Fused RMS scaling, gate and HC reduction after the FP32 head projection."""
import triton
import triton.language as tl


@triton.jit
def _collapse(X, M, S, B, Y, D: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
              EPS: tl.constexpr, HC_EPS: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    ss = tl.full((K,), 0, tl.float32)
    for i in tl.static_range(H):
        x = tl.load(X + (row * H + i) * D + k, k < D, 0).to(tl.float32)
        ss += x * x
    inv = tl.rsqrt(tl.sum(ss, 0) / (H * D) + EPS)
    scale = tl.load(S)
    y = tl.full((K,), 0, tl.float32)
    for i in tl.static_range(H):
        mix = tl.load(M + row * H + i)
        gate = tl.sigmoid(mix * inv * scale + tl.load(B + i)) + HC_EPS
        x = tl.load(X + (row * H + i) * D + k, k < D, 0).to(tl.float32)
        y += gate * x
    tl.store(Y + row * D + k, y, k < D)


def collapse(h, mixes, scale, base, eps, hc_eps):
    heads, width = h.shape[-2:]
    out = h.new_empty((*h.shape[:-2], width))
    if out.numel():
        _collapse[(out.numel() // width,)](h, mixes, scale, base, out, width, heads,
                                          triton.next_power_of_2(width), eps, hc_eps, enable_fp_fusion=False)
    return out
