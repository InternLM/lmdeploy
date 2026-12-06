# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE convolution-input RMSNorm with the f247de72 SM90 reduction
order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ple_conv_rmsnorm(X, W, Y, EPS: tl.constexpr, STREAMS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    feature = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + feature).to(tl.float32)

    # Four warps process eight contiguous values per lane in each 1024-value
    # half. The reference sums adjacent square pairs, then joins the halves.
    even, odd = tl.split(x.reshape((2, 128, 4, 2)))
    pairs = tl.fma(even, even, odd * odd)
    lo, hi = tl.split(pairs.reshape((2, 128, 2, 2)))
    lo, hi = tl.split(lo + hi)
    first, second = tl.split((lo + hi).trans())
    inv_rms = tl.rsqrt(tl.sum(first + second) / 2048 + EPS)

    weight = tl.load(W + (row % STREAMS) * 2048 + feature).to(tl.float32)
    tl.store(Y + row * 2048 + feature, (x * inv_rms) * (1.0 + weight))


def ple_conv_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply the observed Hopper RMSNorm to contiguous BF16 PLE stream rows."""
    out = torch.empty_like(hidden_states)
    _ple_conv_rmsnorm[(hidden_states.numel() // 2048,)](hidden_states,
                                                     weight,
                                                     out,
                                                     eps,
                                                     weight.numel() // 2048,
                                                     num_warps=4)
    return out


def try_ple_conv_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, hidden_size: int,
                         eps: float) -> torch.Tensor | None:
    """Select the measured inference path for the supported PLE geometry."""
    if (hidden_size != 2048 or not hidden_states.is_cuda or torch.version.cuda is None
            or torch.is_grad_enabled() or hidden_states.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16 or hidden_states.numel() == 0
            or hidden_states.shape[-1] != weight.numel() or weight.numel() % hidden_size
            or weight.device != hidden_states.device or not hidden_states.is_contiguous()
            or not weight.is_contiguous() or torch.cuda.get_device_capability(hidden_states.device) != (9, 0)):
        return None
    return ple_conv_rmsnorm(hidden_states, weight, eps)
