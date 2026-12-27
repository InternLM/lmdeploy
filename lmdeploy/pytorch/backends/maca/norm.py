# Copyright (c) OpenMMLab. All rights reserved.
"""MACA normalization operator implementations."""

import torch

from ..norm import RMSNormGatedImpl, RMSNormImpl


class MacaRMSNormImpl(RMSNormImpl):
    """MACA RMSNorm preserving FP32 weights for zero-centered norms."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        self.hidden_size = hidden_size
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None):
        """Apply RMSNorm with optional fused residual add."""
        from lmdeploy.pytorch.kernels.maca.rms_norm import rms_norm

        if residual is None:
            return rms_norm(x, weight, self.eps)
        return rms_norm(x, weight, self.eps, residual=residual)


class MacaRMSNormGatedImpl(RMSNormGatedImpl):
    """MACA gated RMSNorm supporting SiLU/Swish and Sigmoid activations."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = 'silu'):
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        z: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ):
        """Apply gated RMSNorm with FP32 internal accumulation."""
        from lmdeploy.pytorch.kernels.maca.rms_norm_gated import rms_norm_gated

        norm_input = x if residual is None else x.float() + residual.float()
        output = rms_norm_gated(
            norm_input,
            weight,
            None,
            z=z,
            eps=self.eps,
            norm_before_gate=True,
            activation=self.activation,
        )
        if residual is not None:
            output = output.to(x.dtype)
        if not prenorm:
            return output
        residual_dtype = residual.dtype if residual is not None else (torch.float32 if residual_in_fp32 else x.dtype)
        return output, norm_input.to(residual_dtype)
