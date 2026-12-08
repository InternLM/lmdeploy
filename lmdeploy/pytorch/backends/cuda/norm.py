# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.kernels.cuda import rms_norm

from ..default.norm import DefaultRMSNormGatedImpl
from ..norm import RMSNormImpl


class CudaRMSNormGatedImpl(DefaultRMSNormGatedImpl):
    """Use FLA's original CUDA calculation with externally owned weights."""

    def forward(self, x, weight, z, residual=None, prenorm=False, residual_in_fp32=False):
        from .batch_invariant import is_batch_invariant_policy_enabled
        if self._fla_forward is None and is_batch_invariant_policy_enabled():
            import triton
            from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1
            # The backend now owns execution; keep the original BI reduction geometry.
            layer_norm_gated_fwd_kernel.fn.configs = [triton.Config({'BT': 16}, num_warps=8, num_stages=3)]
            layer_norm_gated_fwd_kernel1.fn.configs = [triton.Config({}, num_warps=8, num_stages=3)]
        return super().forward(x, weight, z, residual, prenorm, residual_in_fp32)


class TritonRMSNormImpl(RMSNormImpl):
    """Triton RMS norm implementation."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        self.hidden_size = hidden_size
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor = None):
        """forward."""
        if residual is None:
            x = rms_norm(x, weight, self.eps)
            return x
        else:
            x, residual = rms_norm(x, weight, self.eps, residual=residual)
            return x, residual
