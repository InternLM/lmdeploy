# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend interface, build spec, and state-cache helpers for Qwen4 PLE."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .base import BuildSpec

if TYPE_CHECKING:
    from ..config import StateCacheSpec
    from ..model_inputs import StepContext


PLE_TOKEN_STATE = 'qwen4_ple_tokens'
PLE_CONV_STATE = 'qwen4_ple_conv'


def ple_layer_indices(config) -> list[int]:
    """Translate the checkpoint's one-based PLE layer numbers."""
    indices = sorted({layer_id - 1 for layer_id in (config.ple_layer_ids or ())})
    if any(index < 0 or index >= config.num_hidden_layers for index in indices):
        raise ValueError('Qwen4 PLE layer IDs must refer to existing decoder layers.')
    return indices


def ple_conv_history_size(config) -> int:
    """Return the number of past tokens spanned by the dilated PLE
    convolution."""
    return (config.ple_conv_kernel_size - 1) * config.ngram_size


def ple_state_cache_specs(config, dtype: torch.dtype) -> list['StateCacheSpec']:
    """Declare history attached to each request or compact checkpoint."""
    from ..config import StateCacheSpec

    layer_ids = ple_layer_indices(config)
    if not layer_ids:
        return []
    return [
        StateCacheSpec(PLE_TOKEN_STATE, (config.ngram_size - 1, ), torch.int64, layer_ids=layer_ids),
        StateCacheSpec(PLE_CONV_STATE, (ple_conv_history_size(config), config.hc_count * config.hidden_size),
                       dtype, layer_ids=layer_ids),
    ]


class PLEImpl(ABC):
    """Backend interface for Qwen4 position-learning enhancement (PLE)."""

    def warm_streams(self, device: torch.device) -> None:
        """Optionally warm backend-owned streams ahead of graph capture."""

    def release_graph_resources(self) -> None:
        """Release transient execution streams (PLE has no packed weights)."""
        self.release_resources()

    def release_resources(self) -> None:
        """Release backend-owned ephemeral resources (streams, scratch
        buffers)."""

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        context: 'StepContext',
        *,
        layer_idx: int,
        layer_multipliers: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
        embedding_weight: torch.Tensor,
        embedding_scale: torch.Tensor | None,
        key_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        value_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        norm_conv_weight: torch.Tensor,
        conv_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Add the PLE update to ``[..., hc_count * hidden_size]``
        activations."""
        raise NotImplementedError


@dataclass(frozen=True)
class PLEBuildSpec(BuildSpec[PLEImpl]):
    """Immutable build specification for Qwen4 PLE operators."""

    hidden_size: int
    hc_count: int
    ple_embed_dim: int
    ngram_size: int
    heads_per_ngram: int
    ple_conv_kernel_size: int
    eos_token_id: int
    eps: float = 1e-6
