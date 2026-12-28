# Copyright (c) OpenMMLab. All rights reserved.
"""Depth-routing contracts; parameters and source selection belong to
models."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

from torch import Tensor

from .base import BuildSpec

MuddStreams = tuple[Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class SelfMuddWeights:
    """Borrowed parameters for S sources and R computed streams, W = S * R.

    Norm weights are [D], router_w1 is [W, D], router_w2 is [W, W], static_weight is [R, S], and post_norm is [R, D].
    CUDA NCP uses BF16 tensors on the input device. The operator never updates these parameters.
    """
    router_norm: Tensor
    source_norm: Tensor
    router_w1: Tensor
    router_w2: Tensor
    static_weight: Tensor
    post_norm: Tensor
    router_gain: Tensor | None = None
    source_gain: Tensor | None = None
    post_gain: Tensor | None = None


class SelfMuddInputNorm(NamedTuple):
    """Next attention's RMS gain and number of input streams (Q/K or Q/K/V)."""
    gain: Tensor
    num_streams: int


class SelfMuddImpl(ABC):
    """Mix selected layer outputs into the next layer's Q/K/V/residual
    streams."""

    def supports_input_norm(self, current: Tensor) -> bool:
        """Whether this backend can normalize Self outputs for their next
        attention layer."""
        return False

    def prepare_weights(self, router_w1: Tensor, router_w2: Tensor) -> None:
        """Refresh optional backend-private packed router layouts after loading
        model weights."""

    def prepare_route_weights(self, weights: SelfMuddWeights) -> None:
        """Refresh every derived weight cache from one complete weight bundle."""
        self.prepare_weights(weights.router_w1, weights.router_w2)

    @abstractmethod
    def forward(self, current: Tensor, history: tuple[Tensor, ...], weights: SelfMuddWeights,
                decoding: bool = False, input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        """Read current [T, D] and S-1 history tensors with identical row
        order.

        Return four [T, D] tensors in Q/K/V/residual order, with the input dtype/device. Inputs and parameters are read-
        only; output storage does not alias them. With input_norm, the consumed Q/K[/V] are already normalized; V
        aliases K for MLA. The residual retains the raw Self output. For compute_streams=1 all four references share the
        single computed residual, so callers must not write in-place. CUDA NCP requires T > 0, D=4096, BF16, S in [2, 5]
        and eps=1e-6. History contains depth sources for these positions, not temporal state.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class SelfMuddBuildSpec(BuildSpec[SelfMuddImpl]):
    """Source and output stream counts, normalization epsilon and execution
    clock."""
    num_sources: int
    compute_streams: int
    eps: float
    clock: str = 'text'


@dataclass(frozen=True)
class CrossMuddWeights:
    """Borrowed BF16 parameters for S cross-stage sources and W=4*S.

    router_norm and source_norm are [D]; router_w1 is [W, D], router_w2 [W, W], static_logits [4, S], post_norm [4, D],
    and gate [4]. All parameters are read-only and on the input device.
    """
    router_norm: Tensor
    source_norm: Tensor
    router_w1: Tensor
    router_w2: Tensor
    static_logits: Tensor
    post_norm: Tensor
    gate: Tensor
    router_gain: Tensor | None = None
    source_gain: Tensor | None = None
    post_gain: Tensor | None = None


class CrossMuddImpl(ABC):
    """Route row-aligned sources; the caller owns causal position alignment."""

    def prepare_weights(self, router_w1: Tensor, router_w2: Tensor) -> None:
        """Refresh optional backend-private packed router layouts after loading
        model weights."""

    def prepare_route_weights(self, weights: CrossMuddWeights) -> None:
        """Refresh every derived weight cache from one complete weight bundle."""
        self.prepare_weights(weights.router_w1, weights.router_w2)

    @abstractmethod
    def inverse_rms(self, rows: Tensor) -> Tensor:
        """Return owned reciprocal RMS [T, 1], rounded to rows' dtype/device.

        Read-only rows are [T, D]. This factor excludes the learned norm scale and may be shared across routes using the
        same current or source rows.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, current: Tensor, sources: tuple[Tensor, ...], streams: MuddStreams,
                reciprocal: Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: Tensor | None = None) -> MuddStreams:
        """Return four owned [T, D] streams after gated cross-source addition.

        Sources are normalized during mixing. Optional contiguous int64 source_rows maps each text row to a shared
        source row. Residuals follow the row order, BF16 dtype and device of current. The reciprocal is computed from
        current. Outputs own their storage. All inputs and weights are read-only.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class CrossMuddBuildSpec(BuildSpec[CrossMuddImpl]):
    """Normalization epsilon and whether W1 is rounded before GELU."""
    eps: float
    materialize_projection: bool = False
