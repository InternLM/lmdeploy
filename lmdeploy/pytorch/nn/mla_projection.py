# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.mla_projection import MLAProjectionBuildSpec, MLAProjectionWeights
from lmdeploy.pytorch.models.patch import get_build_model_context


class MLAProjection:
    def __init__(self):
        self.impl = get_backend().build_op(
            MLAProjectionBuildSpec(), enable_deterministic=get_build_model_context().enable_deterministic)

    def __call__(self, query: Tensor, key: Tensor, positions: Tensor, inv_freq: Tensor, factor: float,
                 rows: int, weights: MLAProjectionWeights) -> tuple[Tensor, Tensor, Tensor]:
        return self.impl.forward(query, key, positions, inv_freq, factor, rows, weights)

    def output(self, hidden: Tensor, weight: Tensor, rows: int) -> Tensor:
        return self.impl.output(hidden, weight, rows)
