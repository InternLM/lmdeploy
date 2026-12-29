# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-PyTorch FP32 reference implementation for Qwen4 gated residuals."""

import torch
import torch.nn.functional as F

from ..gated_residual import GatedResidualImpl


class DefaultGatedResidualImpl(GatedResidualImpl):
    """Pure-PyTorch FP32 reference implementation for Qwen4 gated residuals."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        use_combine: bool = True,
        tiled_norm: bool | None = None,
    ):
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.eps = eps
        self.use_combine = use_combine
        self.tiled_norm = tiled_norm

    def _grouped_gemma_rmsnorm(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        streams = hidden_states.float().unflatten(-1, (-1, self.hidden_size))
        inverse_rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = (streams * inverse_rms).flatten(-2)
        return (normalized * (1.0 + weight.float())).to(hidden_states.dtype)

    def mix(
        self,
        hyper_input: torch.Tensor,
        hc_norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None = None,
        *,
        normalized: torch.Tensor | None = None,
        medium_small_m: bool = False,
        down_fn=None,
        up_fn=None,
        inject_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and optional per-stream injection
        logits."""
        if normalized is None:
            normalized = self._grouped_gemma_rmsnorm(hyper_input, hc_norm_weight)
        lowrank = down_fn(normalized) if down_fn is not None else F.linear(normalized, down_weight)
        lowrank = F.silu(lowrank.float() / self.hc_count).to(normalized.dtype)
        logits = up_fn(lowrank) if up_fn is not None else F.linear(lowrank, up_weight)
        streams = normalized.float().unflatten(-1, (self.hc_count, self.hidden_size))
        gates = logits.float().sigmoid().reshape_as(streams)
        mixed = (streams * gates).mean(dim=-2).to(hyper_input.dtype)
        if inject_fn is not None:
            injection = inject_fn(normalized)
        elif inject_weight is not None:
            injection = F.linear(normalized, inject_weight)
        else:
            injection = None
        return mixed, injection

    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a block result to the unnormalized residual streams."""
        if not self.use_combine or injection is None:
            raise ValueError('Qwen4 gated residual combine requires injection logits from mix().')
        streams = hyper_input.float().unflatten(-1, (self.hc_count, self.hidden_size))
        gates = 2.0 * torch.sigmoid(injection.float() / self.hc_count)
        combined = torch.addcmul(streams, block_output.float().unsqueeze(-2), gates.unsqueeze(-1))
        return combined.flatten(-2).to(hyper_input.dtype)

    def combine_and_normalize(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write back a block output without fused next-layer normalization."""
        return self.combine(hyper_input, block_output, injection), None

    @staticmethod
    def _moe_block_output(
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        routed = down.float().sum(dim=1).to(down.dtype).float()
        block = routed + shared.float() * torch.sigmoid(gate.float())
        return block.reshape(*hyper_input.shape[:-1], -1)

    def combine_moe(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce routed MoE outputs, combine shared expert in FP32, and apply
        HC writeback."""
        block_output = self._moe_block_output(hyper_input, down, shared, gate)
        return self.combine(hyper_input, block_output, injection)

    def combine_moe_and_normalize(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Combine MoE outputs with HC writeback without fused next-layer
        normalization."""
        block_output = self._moe_block_output(hyper_input, down, shared, gate)
        return self.combine_and_normalize(
            hyper_input,
            block_output,
            injection,
            next_norm_weight,
            next_eps,
            next_tiled_norm,
        )
