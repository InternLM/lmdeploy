# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main Q/K norm with the Qwen4 f247de72 Hopper reduction order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_main_rms_norm(X, W, Y, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 256)
    x = tl.load(X + row * 256 + cols).to(tl.float32)

    # The upstream main-head fusion handles eight adjacent features per lane.
    # Form four square pairs before the balanced sum and warp reduction.
    even, odd = tl.split(x.reshape(32, 4, 2))
    pairs = tl.fma(even, even, odd * odd)
    first, second = tl.split(pairs.reshape(32, 2, 2))
    lo, hi = tl.split(first + second)
    inv_rms = tl.rsqrt(tl.sum(lo + hi) / 256 + EPS)

    weight = tl.load(W + cols)
    tl.store(Y + row * 256 + cols, (x * inv_rms) * weight)


def try_qsa_main_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Select the measured BF16 inference path for contiguous Hopper heads."""
    if (x.ndim not in (2, 3) or x.shape[-1] != 256 or weight.shape != (256,) or x.numel() == 0
            or x.dtype != torch.bfloat16 or weight.dtype != torch.float32 or not x.is_cuda
            or torch.version.cuda is None or torch.is_grad_enabled() or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or torch.cuda.get_device_capability(x.device) != (9, 0)):
        return None

    out = torch.empty_like(x)
    _qsa_main_rms_norm[(x.numel() // 256,)](x, weight, out, eps, num_warps=1)
    return out
