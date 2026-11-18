# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.residual_mlp import ResidualMLPBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context


class ResidualMLP:
    def __init__(self):
        self.impl = get_backend().build_op(
            ResidualMLPBuildSpec(), enable_deterministic=get_build_model_context().enable_deterministic)

    def normalize(self, hidden: Tensor, weight: Tensor, block: int) -> Tensor:
        return self.impl.normalize(hidden, weight, block)

    def __call__(self, attention: Tensor, residual: Tensor, attention_scale: Tensor, post_scale: Tensor,
                 mlp_scale: Tensor, fc1: Tensor, fc2: Tensor, rows: int, block: int) -> Tensor:
        return self.impl.forward(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, rows, block)
