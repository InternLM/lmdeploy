# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA implementations of explicit Self-MUDD and Cross-MUDD routing."""
import torch

from ..mudd import (
    CrossMuddBuildSpec,
    CrossMuddImpl,
    CrossMuddWeights,
    MuddStreams,
    SelfMuddBuildSpec,
    SelfMuddImpl,
    SelfMuddWeights,
)


class CudaSelfMuddImpl(SelfMuddImpl):
    def __init__(self, spec: SelfMuddBuildSpec):
        self.spec = spec

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...],
                weights: SelfMuddWeights) -> MuddStreams:
        if self.spec.use_xtuner_rounding:
            from lmdeploy.pytorch.kernels.cuda.mudd.xtuner.self_route import self_mudd_route
        else:
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route import self_mudd_route
        return self_mudd_route(current, history, weights, self.spec)


class CudaCrossMuddImpl(CrossMuddImpl):
    def __init__(self, spec: CrossMuddBuildSpec):
        self.spec = spec

    def inverse_rms(self, rows: torch.Tensor) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.mudd.router import shared_inverse_rms
        return shared_inverse_rms(rows, self.spec.eps)

    def route_weights(self, current: torch.Tensor, reciprocal: torch.Tensor,
                      weights: CrossMuddWeights) -> torch.Tensor:
        if self.spec.use_xtuner_rounding:
            from lmdeploy.pytorch.kernels.cuda.mudd.xtuner.cross_route import cross_scores
            scores = cross_scores(current, reciprocal, weights, self.spec.materialize_projection)
            return torch.softmax(scores.float() + weights.static_logits.float(), dim=-1).to(current.dtype)
        from lmdeploy.pytorch.kernels.cuda.mudd.router import cross_mudd_weights
        return cross_mudd_weights(current.contiguous(), weights.router_norm, weights.router_w1,
                                  weights.router_w2, weights.static_logits, reciprocal.contiguous(),
                                  self.spec.materialize_projection)

    def forward(self, current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: MuddStreams,
                reciprocal: torch.Tensor, weights: CrossMuddWeights) -> MuddStreams:
        if self.spec.use_xtuner_rounding:
            from lmdeploy.pytorch.kernels.cuda.mudd.xtuner.cross_route import cross_route
            return cross_route(self.spec, weights, current, sources, streams, reciprocal)
        from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import cross_mudd_streams
        return cross_mudd_streams(self.route_weights(current, reciprocal, weights), sources,
                                  weights.source_norm + 1.0, weights.post_norm + 1.0,
                                  torch.tanh(weights.gate), streams, self.spec.eps)
