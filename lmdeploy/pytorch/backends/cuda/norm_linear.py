# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA normalization with explicit padded GEMM and norm shapes."""
import torch
from torch.nn import functional as F

from ..norm_linear import ChunkedRMSNormBuildSpec, ChunkedRMSNormImpl, NormLinearImpl


class CudaNormLinearImpl(NormLinearImpl):
    def forward(self, x: torch.Tensor, weight: torch.Tensor, rows: int,
                norm_weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.norm_linear import norm_linear
        return norm_linear(x, weight, rows, norm_weight, eps)


class CudaChunkedRMSNormImpl(ChunkedRMSNormImpl):
    def __init__(self, spec: ChunkedRMSNormBuildSpec):
        self.spec = spec

    def forward(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
        if not len(hidden):
            return hidden
        rows = self.spec.rows
        parts = []
        for part in hidden.split(rows):
            padded = F.pad(part, (0, 0, 0, rows - len(part)))
            output = zero_centered_rms_norm(padded, weight, self.spec.eps)
            parts.append(output[:len(part)].clone() if len(part) < rows else output)
        return torch.cat(parts) if len(parts) > 1 else parts[0]
