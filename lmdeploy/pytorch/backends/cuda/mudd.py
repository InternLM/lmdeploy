# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA implementations of explicit Self-MUDD and Cross-MUDD routing."""
from functools import cache

import torch

from lmdeploy.pytorch.kernels.cuda.mudd.selection import cross_schedule, supports_fused_routes

from ..mudd import (
    CrossMuddBuildSpec,
    CrossMuddImpl,
    CrossMuddWeights,
    MuddStreams,
    SelfMuddBuildSpec,
    SelfMuddImpl,
    SelfMuddInputNorm,
    SelfMuddWeights,
)


@cache
def _has_input_norm_kernel():
    try:
        from lmdeploy.pytorch.kernels.cuda.mudd.self_route.attention_inputs import mix_attention_inputs
    except ImportError:
        return False
    return callable(mix_attention_inputs)


class CudaSelfMuddImpl(SelfMuddImpl):
    def __init__(self, spec: SelfMuddBuildSpec):
        self.spec = spec
        self.self_scores_runtime = None

    def supports_input_norm(self, current: torch.Tensor) -> bool:
        return supports_fused_routes(self.spec, current) and _has_input_norm_kernel()

    def prepare_decode_weights(self, router_w1: torch.Tensor) -> torch.Tensor | None:
        spec = self.spec
        if (spec.use_xtuner_rounding and spec.clock == 'text' and spec.num_sources == 2 and spec.compute_streams == 4
                and spec.eps == 1e-6 and router_w1.is_cuda):
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route.two_source_scores import prepare_text_self_scores
            prepared = prepare_text_self_scores(router_w1)
            if prepared is not None:
                self.self_scores_runtime, packed = prepared
                return packed
        self.self_scores_runtime = None
        return None

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...],
                weights: SelfMuddWeights, decoding: bool = False,
                input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        if self.spec.use_xtuner_rounding:
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route.ordered import self_mudd_route
            return self_mudd_route(current, history, weights, self.spec, decoding=decoding,
                                   self_scores_runtime=self.self_scores_runtime, input_norm=input_norm)
        else:
            if input_norm is not None:
                raise ValueError('Fused attention input normalization requires the ordered Self route.')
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
            from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.ordered import cross_scores
            scores = cross_scores(current, reciprocal, weights, self.spec.materialize_projection)
            return torch.softmax(scores.float() + weights.static_logits.float(), dim=-1).to(current.dtype)
        from lmdeploy.pytorch.kernels.cuda.mudd.router import cross_mudd_weights
        return cross_mudd_weights(current.contiguous(), weights.router_norm, weights.router_w1,
                                  weights.router_w2, weights.static_logits, reciprocal.contiguous(),
                                  self.spec.materialize_projection)

    def forward(self, current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: MuddStreams,
                reciprocal: torch.Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: torch.Tensor | None = None) -> MuddStreams:
        if self.spec.use_xtuner_rounding:
            if supports_fused_routes(self.spec, current) and len(sources) in (3, 5):
                from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.fused import (
                    create_cross_gelu_table,
                    cross_route_full,
                )
                from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.split import cross_route_split

                schedule = cross_schedule(len(sources), current.size(0), torch.cuda.is_current_stream_capturing())
                if schedule == 'full':
                    return cross_route_full(current, sources, streams, reciprocal, weights,
                                            create_cross_gelu_table(current.device), source_rows=source_rows)
                return cross_route_split(current, sources, streams, reciprocal, weights,
                                         separate_coefficients=schedule != 'split',
                                         tiled_projection=schedule == 'tiled_coefficients', source_rows=source_rows)
            from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.ordered import cross_route
            return cross_route(self.spec, weights, current, sources, streams, reciprocal,
                               decoding=decoding, source_rows=source_rows)
        from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import cross_mudd_streams
        return cross_mudd_streams(self.route_weights(current, reciprocal, weights), sources,
                                  weights.source_norm + 1.0, weights.post_norm + 1.0,
                                  torch.tanh(weights.gate), streams, self.spec.eps, source_rows=source_rows)
