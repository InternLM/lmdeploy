# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE convolution-input RMSNorm with the f247de72 SM90 reduction
order."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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


@triton.jit
def _ple_prefill_conv_residual(Current, Hidden, Gated, Weight, History, Source, HasHistory, Out,
                               TOKENS: tl.constexpr, SLOT_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr,
                               BT: tl.constexpr, BC: tl.constexpr):
    tile = tl.program_id(1)
    row = tile * BT + tl.arange(0, BT)
    feature = tl.program_id(0) * BC + tl.arange(0, BC)
    offset = row[:, None] * 8192 + feature[None, :]
    mask = row[:, None] < TOKENS
    acc = tl.full((BT, BC), 0, tl.float32)
    # Four oldest-to-newest taps. Only the first tile can see the saved window.
    has_history = tl.load(HasHistory, tile == 0, other=False)
    slot = tl.load(Source, tile == 0, other=0).to(tl.int64)
    for tap in tl.static_range(4):
        delay = (3 - tap) * 3
        value = tl.load(Current + offset - delay * 8192, mask & (row[:, None] >= delay), other=0)
        if delay > 0:
            if tile == 0:
                old = tl.load(History + slot * SLOT_STRIDE + (row + 9 - delay)[:, None] * TIME_STRIDE
                              + feature[None, :], has_history & (row[:, None] < delay), other=0)
                value = tl.where(row[:, None] < delay, old, value)
        w = tl.load(Weight + feature * 4 + tap).to(tl.float32)
        acc = tl.fma(value.to(tl.float32), w[None, :], acc)

    # Keep the three BF16 materialization points from the eager operations.
    conv = acc.to(tl.bfloat16).to(tl.float32)
    silu = tl.div_rn(conv, 1.0 + libdevice.exp(-conv)).to(tl.bfloat16).to(tl.float32)
    gated = tl.load(Gated + offset, mask, other=0).to(tl.float32)
    residual = tl.load(Hidden + offset, mask, other=0).to(tl.float32)
    update = (gated + silu).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, residual + update, mask)


def try_ple_prefill_conv_residual(current: torch.Tensor, hidden: torch.Tensor, gated: torch.Tensor,
                                  weight: torch.Tensor, history: torch.Tensor, source: torch.Tensor,
                                  has_history: torch.Tensor) -> torch.Tensor | None:
    """Apply the width-four PLE update for a single packed Hopper prefill."""
    if (not hidden.is_cuda or torch.is_grad_enabled() or hidden.shape[-1] != 8192 or weight.shape != (8192, 4)
            or history.shape[1:] != (9, 8192) or history.stride(-1) != 1 or source.numel() != 1
            or torch.cuda.get_device_capability(hidden.device) != (9, 0)
            or any(x.dtype != torch.bfloat16 or x.device != hidden.device for x in
                   (current, hidden, gated, weight, history))
            or not all(x.is_contiguous() for x in (current, hidden, gated, weight))):
        return None
    out = torch.empty_like(hidden)
    bt, bc = 16, 256
    _ple_prefill_conv_residual[(8192 // bc, triton.cdiv(hidden.size(0), bt))](
        current, hidden, gated, weight, history, source, has_history, out, hidden.size(0), *history.stride()[:2],
        bt, bc, num_warps=4)
    return out
