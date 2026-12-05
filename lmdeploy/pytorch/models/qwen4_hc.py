# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 gated residuals, adapted from vLLM's Qwen4 hyperconnections."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as nn_module


def _use_triton(residual: torch.Tensor) -> bool:
    return (residual.is_cuda and torch.version.cuda is not None and residual.dtype == torch.bfloat16
            and residual.numel() > 0 and residual.stride(-1) == 1 and not torch.is_grad_enabled())


class GroupedGemmaRMSNorm(nn.Module):
    """Normalize each residual stream with its own offset scale."""

    def __init__(self, hidden_size: int, hc_count: int, eps: float, dtype: torch.dtype, device=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hc_count * hidden_size, dtype=dtype, device=device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        streams = hidden_states.float().unflatten(-1, (-1, self.hidden_size))
        inverse_rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = (streams * inverse_rms).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(hidden_states.dtype)


class Qwen4GatedResidual(nn.Module):
    """Read from the residual streams and gate the corresponding write back."""

    def __init__(self, config, dtype: torch.dtype, device=None, *, use_combine: bool = True):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hyper_size = self.hc_count * self.hidden_size
        linear_kwargs = dict(bias=False, dtype=dtype, device=device)
        self.hc_norm = GroupedGemmaRMSNorm(self.hidden_size, self.hc_count, config.rms_norm_eps, dtype, device)
        self.input_mix_weight_down = nn.Linear(hyper_size, config.hc_lowrank, **linear_kwargs)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hyper_size, **linear_kwargs)
        self.block_inject_weight = nn.Linear(hyper_size, self.hc_count, **linear_kwargs) if use_combine else None

    def mix(self, hyper_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and per-stream injection logits."""
        weight = self.hc_norm.weight
        if (_use_triton(hyper_input) and hyper_input.size(-1) == weight.numel()
                and weight.device == hyper_input.device and weight.is_contiguous()):
            from ..kernels.cuda.qwen4_hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu, try_hc_up_gate_mix_small_m

            normalized = grouped_gemma_rmsnorm(hyper_input, weight, self.hc_norm.eps, self.hc_count)
            lowrank = hc_silu(self.input_mix_weight_down(normalized), self.hc_count, normalized.dtype)
            up = self.input_mix_weight_up
            mixed = None
            # Preserve the Linear call when callers instrument or replace it.
            if (normalized.numel() <= 16 * weight.numel() and type(up) is nn.Linear and up.bias is None
                    and 'forward' not in vars(up) and not torch.is_autocast_enabled()
                    and not (up._forward_hooks or up._forward_pre_hooks
                             or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)):
                mixed = try_hc_up_gate_mix_small_m(lowrank, normalized, up.weight, self.hc_count)
            if mixed is None:
                mixed = hc_gate_mix(normalized, up(lowrank), self.hc_count)
        else:
            normalized = self.hc_norm(hyper_input)
            lowrank = self.input_mix_weight_down(normalized)
            lowrank = F.silu(lowrank.float() / self.hc_count).to(normalized.dtype)
            logits = self.input_mix_weight_up(lowrank)
            streams = normalized.float().unflatten(-1, (self.hc_count, self.hidden_size))
            gates = logits.float().sigmoid().reshape_as(streams)
            mixed = (streams * gates).mean(dim=-2).to(hyper_input.dtype)
        injection = None if self.block_inject_weight is None else self.block_inject_weight(normalized)
        return mixed, injection

    def combine(self, hyper_input: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        """Apply a block result to the same unnormalized residual streams."""
        if self.block_inject_weight is None or injection is None:
            raise ValueError('Qwen4 gated residual combine requires injection logits from mix().')
        leading_shape = hyper_input.shape[:-1]
        if (_use_triton(hyper_input) and hyper_input.size(-1) == self.hc_count * self.hidden_size
                and block_output.shape == (*leading_shape, self.hidden_size)
                and injection.shape == (*leading_shape, self.hc_count)
                and block_output.device == injection.device == hyper_input.device
                and block_output.stride(-1) == injection.stride(-1) == 1):
            from ..kernels.cuda.qwen4_hc import hc_combine

            return hc_combine(hyper_input, block_output, injection, self.hc_count)

        streams = hyper_input.float().unflatten(-1, (self.hc_count, self.hidden_size))
        gates = 2.0 * torch.sigmoid(injection.float() / self.hc_count)
        combined = torch.addcmul(streams, block_output.float().unsqueeze(-2), gates.unsqueeze(-1))
        return combined.flatten(-2).to(hyper_input.dtype)
