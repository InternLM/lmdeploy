# Copyright (c) OpenMMLab. All rights reserved.
"""Parameter-free wrappers for bounded projection and normalization."""
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.norm_linear import ChunkedRMSNormBuildSpec, NormLinearBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context


class NormLinear:
    """Apply the NormLinearImpl padded projection contract."""

    def __init__(self):
        self.impl = get_backend().build_op(NormLinearBuildSpec(),
            enable_deterministic=get_build_model_context().enable_deterministic)

    def __call__(self, x: Tensor, weight: Tensor, rows: int, norm_weight: Tensor | None = None,
                 eps: float = 1e-6) -> Tensor:
        return self.impl.forward(x, weight, rows, norm_weight, eps)


class ChunkedRMSNorm:
    """Apply the ChunkedRMSNormImpl zero-centered normalization contract."""

    def __init__(self, eps: float, rows: int = 512):
        self.impl = get_backend().build_op(ChunkedRMSNormBuildSpec(eps, rows),
            enable_deterministic=get_build_model_context().enable_deterministic)

    def __call__(self, x: Tensor, weight: Tensor) -> Tensor:
        return self.impl.forward(x, weight)
