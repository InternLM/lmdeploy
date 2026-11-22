# Copyright (c) OpenMMLab. All rights reserved.
"""Packed projection and zero-centered RMS normalization contracts."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


class NormLinearImpl(ABC):
    """Apply zero-centered RMS norm and a projection to packed rows."""

    @abstractmethod
    def forward(self, x: Tensor, weight: Tensor, norm_weight: Tensor,
                eps: float = 1e-6) -> Tensor:
        """Return owned [T, O] for x [..., D], flattened to T rows.

        weight is [O, D] and norm_weight is [D]. The inputs share a dtype and device. Normalize using the zero-centered
        scale before GEMM.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class NormLinearBuildSpec(BuildSpec[NormLinearImpl]):
    """Construct a projection with zero-centered RMS norm."""


class ChunkedRMSNormImpl(ABC):
    """Apply zero-centered RMS norm in bounded chunks."""

    @abstractmethod
    def forward(self, x: Tensor, weight: Tensor) -> Tensor:
        """Read x [T, D] and weight [D]; return normalized [T, D].

        The scale is (1 + weight), not a pre-rounded BF16 sum. All tensors share dtype/device; CUDA NCP uses BF16.
        Nonempty outputs own their storage. Empty input is returned unchanged. The chunk size bounds the number of live
        rows.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class ChunkedRMSNormBuildSpec(BuildSpec[ChunkedRMSNormImpl]):
    """Use positive epsilon and row-block size for bounded RMS
    normalization."""
    eps: float
    rows: int = 512
