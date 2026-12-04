# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


class ConceptInjectionImpl(ABC):
    @abstractmethod
    def forward(self, hidden: Tensor, weight: Tensor, diagonal: Tensor, *,
                prepared_scale: bool = False) -> Tensor:
        """Read [T,D] aligned concepts and two [D] scales.

        Return owned BF16 [T,D] deltas.
        """


@dataclass(frozen=True)
class ConceptInjectionBuildSpec(BuildSpec[ConceptInjectionImpl]):
    """Normalize the aligned concept before applying its learned diagonal."""
