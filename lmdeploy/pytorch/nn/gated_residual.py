# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-dispatched Qwen4 gated residual module."""

import torch
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.gated_residual import (
    GatedResidualBuildSpec,
    set_hc_medium_small_m,  # noqa: F401
)
from lmdeploy.pytorch.models.patch import get_build_model_context

from .linear import build_colwise_linear


class GroupedGemmaRMSNorm(nn.Module):
    """Normalize each residual stream with its own offset scale."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        eps: float,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(
            torch.zeros(hc_count * hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the streams packed along the final dimension.

        Compute the inverse RMS in FP32 per ``hidden_size`` features, apply the per-channel scale ``1 + weight``,
        and return the original shape and dtype.
        """
        streams = hidden_states.float().unflatten(-1, (-1, self.hidden_size))
        inverse_rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = (streams * inverse_rms).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(hidden_states.dtype)


class GatedResidual(nn.Module):
    """Read from the residual streams and gate the corresponding write back."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        *,
        use_combine: bool = True,
        tiled_norm: bool | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.eps = eps
        self.use_combine = use_combine
        self._tiled_norm = tiled_norm

        hyper_size = hc_count * hidden_size
        self.hc_norm = GroupedGemmaRMSNorm(hidden_size, hc_count, eps, dtype, device)
        self.input_mix_weight_down = build_colwise_linear(
            hyper_size, hc_lowrank, bias=False, dtype=dtype, device=device, is_tp=False)
        self.input_mix_weight_up = build_colwise_linear(
            hc_lowrank, hyper_size, bias=False, dtype=dtype, device=device, is_tp=False)
        self.block_inject_weight = (
            build_colwise_linear(hyper_size, hc_count, bias=False, dtype=dtype, device=device, is_tp=False)
            if use_combine
            else None
        )
        self.impl = get_backend().build_op(
            GatedResidualBuildSpec(
                hidden_size=hidden_size,
                hc_count=hc_count,
                hc_lowrank=hc_lowrank,
                eps=eps,
                use_combine=use_combine,
                tiled_norm=tiled_norm,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    @classmethod
    def from_config(
        cls,
        config,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        *,
        use_combine: bool = True,
        tiled_norm: bool | None = None,
    ) -> 'GatedResidual':
        """Construct a ``GatedResidual`` from a Qwen4 text config."""
        return cls(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            eps=config.rms_norm_eps,
            dtype=dtype,
            device=device,
            use_combine=use_combine,
            tiled_norm=tiled_norm,
        )

    @property
    def tiled_norm(self) -> bool | None:
        return self._tiled_norm

    @tiled_norm.setter
    def tiled_norm(self, value: bool | None) -> None:
        self._tiled_norm = value
        if hasattr(self, 'impl') and hasattr(self.impl, 'tiled_norm'):
            self.impl.tiled_norm = value

    def process_weights_after_loading(self) -> None:
        """Prepare backend-owned packed layouts after checkpoint loading or reload."""
        inject_weight = self.block_inject_weight.weight if self.block_inject_weight is not None else None
        self.impl.update_weights(self.input_mix_weight_down.weight, inject_weight)

    def release_resources(self) -> None:
        """Release backend-owned ephemeral buffers (e.g., on sleep or reset)."""
        self.impl.release_resources()

    def set_medium_small_m(self, enabled: bool) -> bool:
        """Toggle medium small-M threshold on the current thread."""
        return self.impl.set_medium_small_m(enabled)

    def supports_fused_layer_loop(
        self,
        residual: torch.Tensor,
        num_tokens: int,
        is_decoding: bool,
        global_is_decoding: bool,
        is_dummy: bool,
    ) -> tuple[bool, bool]:
        """Return ``(use_fused_hc, short_decode)`` for the decoder layer loop."""
        return self.impl.supports_fused_layer_loop(residual, num_tokens, is_decoding, global_is_decoding, is_dummy)

    def mix(
        self,
        hyper_input: torch.Tensor,
        *,
        normalized: torch.Tensor | None = None,
        medium_small_m: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and optional per-stream injection logits."""
        inject_weight = self.block_inject_weight.weight if self.block_inject_weight is not None else None
        has_lora = any(
            m is not None and bool(getattr(m, 'lora_adapters', None))
            for m in (self.input_mix_weight_down, self.input_mix_weight_up, self.block_inject_weight)
        )
        return self.impl.mix(
            hyper_input,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            inject_weight,
            normalized=normalized,
            medium_small_m=medium_small_m,
            down_fn=self.input_mix_weight_down if has_lora else None,
            up_fn=self.input_mix_weight_up if has_lora else None,
            inject_fn=self.block_inject_weight if has_lora else None,
        )

    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a block result to the same unnormalized residual streams."""
        return self.impl.combine(hyper_input, block_output, injection)

    def combine_and_normalize(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        next_hc: 'GatedResidual | None',
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write back and optionally prepare the next HC read."""
        if next_hc is None:
            return self.combine(hyper_input, block_output, injection), None
        return self.impl.combine_and_normalize(
            hyper_input,
            block_output,
            injection,
            next_hc.hc_norm.weight,
            next_hc.hc_norm.eps,
            next_hc.tiled_norm,
        )

    def combine_moe(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse MoE route reduction, shared combine, and HC combine when eligible."""
        return self.impl.combine_moe(hyper_input, down, shared, gate, injection)

    def combine_moe_and_normalize(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
        next_hc: 'GatedResidual | None',
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fuse MoE route reduction, shared combine, HC combine, and next HC RMSNorm."""
        if next_hc is None:
            return self.combine_moe(hyper_input, down, shared, gate, injection), None
        return self.impl.combine_moe_and_normalize(
            hyper_input,
            down,
            shared,
            gate,
            injection,
            next_hc.hc_norm.weight,
            next_hc.hc_norm.eps,
            next_hc.tiled_norm,
        )
