# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA normalization with zero-centered scale and packed projection."""
import torch

from ..norm_linear import ChunkedRMSNormBuildSpec, ChunkedRMSNormImpl, NormLinearImpl


class CudaNormLinearImpl(NormLinearImpl):
    def forward(self, x: torch.Tensor, weight: torch.Tensor,
                norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.norm_linear import norm_linear
        return norm_linear(x, weight, norm_weight, eps)


class CudaChunkedRMSNormImpl(ChunkedRMSNormImpl):
    def __init__(self, spec: ChunkedRMSNormBuildSpec):
        self.spec = spec

    def forward(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
        if not len(hidden):
            return hidden
        if hidden.shape[0] <= self.spec.rows:
            return zero_centered_rms_norm(hidden, weight, self.spec.eps)
        return torch.cat([zero_centered_rms_norm(part, weight, self.spec.eps)
                          for part in hidden.split(self.spec.rows)])
