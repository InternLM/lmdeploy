# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .base import BuildSpec


class LinearBlockedF8Impl(ABC):
    """Linear BlockedF8 implementation api."""

    def __init__(self):
        self.scale_fmt: str | None = None

    def update_weights(self, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        """Update weights."""
        return weight, scale, bias

    def set_scale_fmt(self, scale_fmt: str | None):
        """Set scale fmt."""
        self.scale_fmt = scale_fmt

    @abstractmethod
    def forward(self,
                x,
                weight: torch.Tensor,
                scale: torch.Tensor,
                bias: torch.Tensor | None = None,
                all_reduce: bool = False,
                group: dist.ProcessGroup | None = None,
                rank: int = 0,
                scatter_size: list[int] = None):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class LinearBlockedF8BuildSpec(BuildSpec[LinearBlockedF8Impl]):
    """Immutable requirements for constructing a blocked-FP8 linear
    operator."""

    in_features: int
    out_features: int
    block_size: int
    bias: bool
    output_dtype: torch.dtype | None
    fp8_dtype: torch.dtype
    scale_fmt: str | None


class V41GroupedWoAImpl(ABC):
    """Optional packed block-32 projection.

    The model retains the dense weights.
    """

    @abstractmethod
    def is_available(self, device=None) -> bool:
        raise NotImplementedError

    def pack_weights(self, weight, scale):
        return None

    def alloc_counters(self, packed_weight):
        return None

    def get_max_tokens(self) -> int:
        return 0

    def forward_bmm(self, x, weight, scale, output, *, counters=None):
        return None


@dataclass(frozen=True)
class V41GroupedWoABuildSpec(BuildSpec[V41GroupedWoAImpl]):
    num_groups: int
    in_features: int
    out_features: int
    output_dtype: torch.dtype | None = None
