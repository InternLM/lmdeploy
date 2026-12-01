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
    padded_router_w1: Tensor | None = None
    packed_decode_w1: Tensor | None = None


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

    def prepare_prefill_weights(self, w1: Tensor, w2: Tensor):
        """Refresh optional packed Self router layouts after loading model
        weights."""


    def prepare_decode_weights(self, router_w1: Tensor) -> Tensor | None:
        """Return an optional backend layout to refresh after each complete
        weight load."""
        return None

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
    """Source/stream counts and the checkpoint's projection rounding policy."""
    num_sources: int
    compute_streams: int
    round_router_projection: bool
    eps: float
    use_xtuner_rounding: bool = False
    clock: str = 'text'


@dataclass(frozen=True)
class CrossMuddWeights:
    """Borrowed BF16 parameters for S cross-stage sources and W=4*S.

    router_norm and source_norm are [D]; router_w1 is [W, D], router_w2 [W, W], static_logits [4, S], post_norm [4, D],
    and gate [4]. The optional decoder XTuner W1 has W rounded up to a multiple of eight. All parameters are read-only
    and on the input device.
    """
    router_norm: Tensor
    source_norm: Tensor
    router_w1: Tensor
    router_w2: Tensor
    static_logits: Tensor
    post_norm: Tensor
    gate: Tensor
    padded_router_w1: Tensor | None = None
    router_gain: Tensor | None = None
    source_gain: Tensor | None = None
    post_gain: Tensor | None = None
    float_w2: Tensor | None = None
    float_logits: Tensor | None = None
    gate_gain: Tensor | None = None
    indexed_w2: Tensor | None = None
    indexed_logits: Tensor | None = None


class CrossMuddImpl(ABC):
    """Route row-aligned sources; the caller owns causal position alignment."""

    @abstractmethod
    def inverse_rms(self, rows: Tensor) -> Tensor:
        """Return owned reciprocal RMS [T, 1], rounded to rows' dtype/device.

        Read-only rows are [T, D]. This factor excludes the learned norm scale and may be shared across routes using the
        same current or source rows.
        """
        raise NotImplementedError

    @abstractmethod
    def route_weights(self, current: Tensor, reciprocal: Tensor, weights: CrossMuddWeights) -> Tensor:
        """Return owned routing probabilities [T, 4, S] in the input dtype.

        current is [T, D]; reciprocal [T, 1] must come from inverse_rms on those same rows. CUDA NCP requires BF16,
        D=4096 and S in {3, 5}. All input tensors and parameters are read-only and share a device.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, current: Tensor, sources: tuple[Tensor, ...], streams: MuddStreams,
                reciprocal: Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: Tensor | None = None) -> MuddStreams:
        """Return four owned [T, D] streams after gated cross-source addition.

        XTuner consumes raw [T,D] sources and normalizes them inside the CUDA reduction. The default path consumes
        source * inverse_rms(source), excluding the learned scale. Optional contiguous int64 source_rows maps each text
        row to a shared source row. Residual streams always follow current's row order, BF16 dtype and device. The
        reciprocal describes current, not a source. Read- only inputs/weights are never mutated; results do not alias
        them. No request state is allocated or published.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class CrossMuddBuildSpec(BuildSpec[CrossMuddImpl]):
    """Normalization epsilon and whether W1 is rounded before GELU."""
    eps: float
    materialize_projection: bool = False
    use_xtuner_rounding: bool = False
