# Copyright (c) OpenMMLab. All rights reserved.
"""Backend-dispatched depth routing without ownership of model parameters."""
from torch import Tensor, nn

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


class SelfMudd(nn.Module):
    """Select a backend for the SelfMuddImpl contract."""

    def __init__(self, spec: SelfMuddBuildSpec):
        super().__init__()
        self.impl = get_backend().build_op(
            spec, enable_deterministic=get_build_model_context().enable_deterministic)

    def supports_input_norm(self, current: Tensor) -> bool:
        return self.impl.supports_input_norm(current)

    def prepare_weights(self, router_w1: Tensor, router_w2: Tensor) -> None:
        self.impl.prepare_weights(router_w1, router_w2)

    def prepare_route_weights(self, weights: SelfMuddWeights) -> None:
        self.impl.prepare_route_weights(weights)

    def forward(self, current: Tensor, history: tuple[Tensor, ...], weights: SelfMuddWeights,
                decoding: bool = False, input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        return self.impl.forward(current, history, weights, decoding=decoding, input_norm=input_norm)


class CrossMudd(nn.Module):
    """Select a backend for the CrossMuddImpl contract."""

    def __init__(self, spec: CrossMuddBuildSpec):
        super().__init__()
        self.impl = get_backend().build_op(
            spec, enable_deterministic=get_build_model_context().enable_deterministic)

    def prepare_weights(self, router_w1: Tensor, router_w2: Tensor) -> None:
        self.impl.prepare_weights(router_w1, router_w2)

    def prepare_route_weights(self, weights: CrossMuddWeights) -> None:
        self.impl.prepare_route_weights(weights)

    def inverse_rms(self, rows: Tensor) -> Tensor:
        return self.impl.inverse_rms(rows)

    def forward(self, current: Tensor, sources: tuple[Tensor, ...], streams: MuddStreams,
                reciprocal: Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: Tensor | None = None) -> MuddStreams:
        return self.impl.forward(current, sources, streams, reciprocal, weights, decoding=decoding,
                                 source_rows=source_rows)
