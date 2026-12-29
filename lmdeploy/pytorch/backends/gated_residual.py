# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend interface and build spec for Qwen4 gated residuals."""

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from .base import BuildSpec

_HC_MEDIUM_SMALL_M = threading.local()


def set_hc_medium_small_m(enabled: bool) -> bool:
    """Set whether medium small-M rows (<= 64) use the small-M HC kernel on
    this thread."""
    prev = getattr(_HC_MEDIUM_SMALL_M, 'enabled', False)
    _HC_MEDIUM_SMALL_M.enabled = bool(enabled)
    return prev


def get_hc_medium_small_m() -> bool:
    """Return whether medium small-M HC dispatch is enabled on this thread."""
    return bool(getattr(_HC_MEDIUM_SMALL_M, 'enabled', False))


class GatedResidualImpl(ABC):
    """Backend interface for Qwen4 gated residual (hyper-connection)
    operators."""

    tiled_norm: bool | None = None

    def update_weights(self, down_weight: torch.Tensor, inject_weight: torch.Tensor | None) -> None:
        """Prepare optional backend-owned weight layouts after weight loading
        or reload."""

    def release_resources(self) -> None:
        """Release backend-owned ephemeral buffers (e.g., on sleep or
        reset)."""

    def set_medium_small_m(self, enabled: bool) -> bool:
        """Toggle medium small-M threshold on the current thread."""
        return set_hc_medium_small_m(enabled)

    def supports_fused_layer_loop(
        self,
        residual: torch.Tensor,
        num_tokens: int,
        is_decoding: bool,
        global_is_decoding: bool,
        is_dummy: bool,
    ) -> tuple[bool, bool]:
        """Return ``(use_fused_hc, short_decode)`` for the decoder layer
        loop."""
        return False, False

    @abstractmethod
    def mix(
        self,
        hyper_input: torch.Tensor,
        hc_norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None = None,
        *,
        normalized: torch.Tensor | None = None,
        medium_small_m: bool = False,
        down_fn=None,
        up_fn=None,
        inject_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and optional per-stream injection
        logits."""
        raise NotImplementedError

    @abstractmethod
    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a block output to the unnormalized residual streams."""
        raise NotImplementedError

    @abstractmethod
    def combine_and_normalize(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write back a block output and optionally prepare the next HC
        normalization."""
        raise NotImplementedError

    @abstractmethod
    def combine_moe(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce routed MoE outputs, combine the shared expert, and apply HC
        writeback."""
        raise NotImplementedError

    @abstractmethod
    def combine_moe_and_normalize(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Combine MoE outputs with HC writeback and optionally normalize for
        the next HC read."""
        raise NotImplementedError


@dataclass(frozen=True)
class GatedResidualBuildSpec(BuildSpec[GatedResidualImpl]):
    """Immutable build specification for Qwen4 gated residual operators."""

    hidden_size: int
    hc_count: int
    hc_lowrank: int
    eps: float = 1e-6
    use_combine: bool = True
    tiled_norm: bool | None = None
