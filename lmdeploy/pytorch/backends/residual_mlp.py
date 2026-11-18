# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


class ResidualMLPImpl(ABC):
    @abstractmethod
    def normalize(self, hidden: Tensor, weight: Tensor, block: int) -> Tensor:
        """Normalize [T,4096] BF16 inputs with the rounded effective scale."""

    @abstractmethod
    def forward(self, attention: Tensor, residual: Tensor, attention_scale: Tensor, post_scale: Tensor,
                mlp_scale: Tensor, fc1: Tensor, fc2: Tensor, rows: int, block: int) -> Tensor:
        """Apply the attention residual, SwiGLU MLP and final residual to [T,D]
        rows without mutating inputs."""


@dataclass(frozen=True)
class ResidualMLPBuildSpec(BuildSpec[ResidualMLPImpl]):
    """Use the XTuner fused residual and normalization boundaries."""
