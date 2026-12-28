# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


class ConceptInjectionImpl(ABC):
    def prepare_weights(self, weight: Tensor, diagonal: Tensor, *, prepared_scale: bool = False) -> None:
        """Refresh backend-private fp32 weight caches after a weight reload."""

    @abstractmethod
    def forward(self, hidden: Tensor, weight: Tensor, diagonal: Tensor, *,
                prepared_scale: bool = False) -> Tensor:
        """Read [T,D] aligned concepts and two [D] scales.

        Return owned BF16 [T,D] deltas.
        """

    def forward_add(self, streams: tuple[Tensor, ...], hidden: Tensor, weight: Tensor, diagonal: Tensor, *,
                    prepared_scale: bool = False) -> tuple[Tensor, ...]:
        """Compute concept deltas and add them to each aligned stream."""
        delta = self.forward(hidden, weight, diagonal, prepared_scale=prepared_scale)
        return tuple(stream + delta for stream in streams)


@dataclass(frozen=True)
class ConceptInjectionBuildSpec(BuildSpec[ConceptInjectionImpl]):
    """Normalize the aligned concept before applying its learned diagonal."""
