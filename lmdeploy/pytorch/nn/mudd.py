# Copyright (c) OpenMMLab. All rights reserved.
"""Backend-dispatched depth routing without ownership of model parameters."""
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.mudd import (
    CrossMuddBuildSpec,
    CrossMuddWeights,
    MuddStreams,
    SelfMuddBuildSpec,
    SelfMuddInputNorm,
    SelfMuddWeights,
)
from lmdeploy.pytorch.models.patch import get_build_model_context


class SelfMudd:
    """Select a backend for the SelfMuddImpl contract."""

    def __init__(self, spec: SelfMuddBuildSpec):
        self.impl = get_backend().build_op(spec,
            enable_deterministic=get_build_model_context().enable_deterministic)

    def supports_input_norm(self, current: Tensor) -> bool:
        return self.impl.supports_input_norm(current)

    def prepare_prefill_weights(self, w1: Tensor, w2: Tensor):
        self.impl.prepare_prefill_weights(w1, w2)

    def prepare_decode_weights(self, router_w1: Tensor) -> Tensor | None:
        return self.impl.prepare_decode_weights(router_w1)

    def __call__(self, current: Tensor, history: tuple[Tensor, ...], weights: SelfMuddWeights,
                 decoding: bool = False, input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        return self.impl.forward(current, history, weights, decoding=decoding, input_norm=input_norm)


class CrossMudd:
    """Select a backend for the CrossMuddImpl contract."""

    def __init__(self, spec: CrossMuddBuildSpec):
        self.impl = get_backend().build_op(spec,
            enable_deterministic=get_build_model_context().enable_deterministic)

    def inverse_rms(self, rows: Tensor) -> Tensor:
        return self.impl.inverse_rms(rows)

    def route_weights(self, current: Tensor, reciprocal: Tensor, weights: CrossMuddWeights) -> Tensor:
        return self.impl.route_weights(current, reciprocal, weights)

    def __call__(self, current: Tensor, sources: tuple[Tensor, ...], streams: MuddStreams,
                 reciprocal: Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: Tensor | None = None) -> MuddStreams:
        return self.impl.forward(current, sources, streams, reciprocal, weights, decoding=decoding,
                                 source_rows=source_rows)
