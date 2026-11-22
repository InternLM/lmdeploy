# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


@dataclass(frozen=True)
class MLAProjectionWeights:
    q_down: Tensor
    q_norm: Tensor
    q_up: Tensor
    kv_down: Tensor
    kv_norm: Tensor
    kv_up: Tensor
    q_content_norm: Tensor
    k_content_norm: Tensor
    q_pos_norm: Tensor
    k_pos_norm: Tensor


class MLAProjectionImpl(ABC):
    @abstractmethod
    def forward(self, query: Tensor, key: Tensor, positions: Tensor, inv_freq: Tensor, factor: float,
                weights: MLAProjectionWeights) -> tuple[Tensor, Tensor, Tensor]:
        """Read [T,D] BF16 streams, [T] positions and FP32 rotary frequencies.

        Return owned contiguous expanded Q, K and V [T,H,256]. The caller owns KV cache writes.
        """

    @abstractmethod
    def project_output(self, hidden: Tensor, weight: Tensor) -> Tensor:
        """Project packed attention rows [T, H*V] through the [D, H*V]
        weight."""


@dataclass(frozen=True)
class MLAProjectionBuildSpec(BuildSpec[MLAProjectionImpl]):
    """Expanded MLA with the XTuner Q/K normalization and rotary order."""
