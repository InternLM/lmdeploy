# Copyright (c) OpenMMLab. All rights reserved.
"""Bounded projection and zero-centered RMS normalization contracts."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


class NormLinearImpl(ABC):
    """Project padded row blocks, optionally after zero-centered RMS norm."""

    @abstractmethod
    def forward(self, x: Tensor, weight: Tensor, rows: int, norm_weight: Tensor | None = None,
                eps: float = 1e-6) -> Tensor:
        """Return owned [T, O] for x [..., D], flattened to T rows.

        weight is [O, D]; optional norm_weight is [D]. All tensors are
        read-only and share a device/dtype (BF16 for CUDA NCP). Split into
        positive-size blocks of `rows`, zero-pad the last block, optionally
        apply RMS norm with scale (1 + norm_weight), then GEMM. Trim padding
        without retaining oversized storage. Output has x's dtype/device and
        never aliases x or weights. The padded shape and normalization
        rounding are part of this operator's numerical contract.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class NormLinearBuildSpec(BuildSpec[NormLinearImpl]):
    """Construct a bounded projection operator with optional zero-centered
    norm."""


class ChunkedRMSNormImpl(ABC):
    """Apply zero-centered RMS norm with a fixed padded row shape."""

    @abstractmethod
    def forward(self, x: Tensor, weight: Tensor) -> Tensor:
        """Read x [T, D] and weight [D]; return normalized [T, D].

        The scale is (1 + weight), not a pre-rounded BF16 sum. All tensors share dtype/device; CUDA NCP uses BF16.
        Inputs remain unchanged and nonempty outputs own their storage. Empty input is returned unchanged. The final row
        block is padded to the spec's rows before normalization.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class ChunkedRMSNormBuildSpec(BuildSpec[ChunkedRMSNormImpl]):
    """Use positive epsilon and row-block size for bounded RMS
    normalization."""
    eps: float
    rows: int = 512
