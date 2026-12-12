# Copyright (c) OpenMMLab. All rights reserved.
"""Backend contract and shared pure-PyTorch sort filter for NCP V2 sampling."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from .base import BuildSpec


def sort_and_mask_top_k(scores: Tensor, k: Tensor | None) -> tuple[Tensor, Tensor]:
    """Sort logits and retain all ties at the k-th value."""
    ordered, ids = scores.sort(dim=-1)
    if k is not None:
        threshold = ordered.gather(1, (scores.size(1) - k.long()).unsqueeze(1))
        ordered.masked_fill_(ordered < threshold, -float('inf'))
    return ordered, ids


def filter_top_k_top_p_sort(scores: Tensor, k: Tensor | None, p: Tensor | None) -> Tensor:
    """Filter logits with ascending PyTorch sort for per-row top-k/top-p."""
    if k is None and p is None:
        return scores
    ordered, ids = sort_and_mask_top_k(scores, k)
    if p is not None:
        low_tail = ordered.softmax(-1).cumsum(-1) <= (1. - p[:, None])
        low_tail[:, -1] = False
        ordered.masked_fill_(low_tail, -float('inf'))
    return scores.scatter_(1, ids, ordered)


class NCPSamplingImpl(ABC):
    """Match the target vLLM-NCP V2 temperature, filter and Gumbel sampler."""

    @abstractmethod
    def apply_temperature(self, scores: Tensor, temperature: Tensor) -> Tensor:
        """Scale scores in place using per-sequence temperatures."""
        raise NotImplementedError

    @abstractmethod
    def filter_top_k_top_p(self, scores: Tensor, k: Tensor | None, p: Tensor | None) -> Tensor:
        """Mask tokens outside each sequence's top-k and top-p cutoffs."""
        raise NotImplementedError

    @abstractmethod
    def sample_gumbel(self, scores: Tensor, seeds: Tensor, offsets: Tensor) -> Tensor:
        """Sample token IDs from filtered logits using seeded Gumbel-max."""
        raise NotImplementedError


@dataclass(frozen=True)
class NCPSamplingBuildSpec(BuildSpec[NCPSamplingImpl]):
    """Build descriptor for the NCP autoregressive sampler."""
