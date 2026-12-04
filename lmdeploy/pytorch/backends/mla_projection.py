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
    q_norm_gain: Tensor | None = None
    kv_norm_gain: Tensor | None = None


class MLAProjectionImpl(ABC):
    def supports_compact(self, dtype, config) -> bool:
        return False

    def prepare_compact_plan(self, metadata, page_size, history, lengths):
        return None

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        """Append compact records and attend over each request's visible
        history."""
        raise NotImplementedError

    @abstractmethod
    def forward(self, query: Tensor, key: Tensor, positions: Tensor, inv_freq: Tensor, factor: float,
                weights: MLAProjectionWeights) -> tuple[Tensor, Tensor, Tensor]:
        """Read [T,D] BF16 streams, [T] positions and FP32 rotary frequencies.

        Return owned contiguous expanded Q, K and V [T,H,256]. The caller owns KV cache writes.
        """

    @abstractmethod
    def project_output(self, hidden: Tensor, weight: Tensor, *, decoding: bool = False) -> Tensor:
        """Project packed attention rows [T, H*V] through the [D, H*V]
        weight."""


@dataclass(frozen=True)
class MLAProjectionBuildSpec(BuildSpec[MLAProjectionImpl]):
    """Expanded MLA with the per-head Q/K normalization and rotary order."""
