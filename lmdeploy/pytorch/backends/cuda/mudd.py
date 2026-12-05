# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA implementations of explicit Self-MUDD and Cross-MUDD routing."""
from functools import cache

import torch

from lmdeploy.pytorch.configurations.ncp import warn_missing_optional_dep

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


@cache
def _hopper_self():
    try:
        from lmdeploy.pytorch.kernels.cuda.mudd.self_route.hopper import self_mudd
    except ModuleNotFoundError as exc:
        if exc.name in ('cutlass', 'cutlass.cute', 'cuda', 'cuda.bindings'):
            warn_missing_optional_dep(
                'hopper_self_mudd',
                'Optional Hopper Self-MUDD dependency %s is not installed; '
                'falling back to ordered Triton Self-MUDD kernels.',
                exc.name,
            )
            return None
        raise
    return self_mudd


class CudaSelfMuddImpl(SelfMuddImpl):
    def __init__(self, spec: SelfMuddBuildSpec):
        self.prefill_layout = None
        self.spec = spec
        self.self_scores_runtime = None

    def supports_input_norm(self, current: torch.Tensor) -> bool:
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        return supports_fused_routes(self.spec, current) and _has_input_norm_kernel()

    def prepare_prefill_weights(self, w1, w2):
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        if not supports_fused_routes(self.spec, w1) or _hopper_self() is None:
            return
        from lmdeploy.pytorch.kernels.cuda.mudd.self_route.hopper import prepare_prefill_layout
        layout = prepare_prefill_layout(w1, w2, self.spec.num_sources, self.spec.compute_streams)
        if self.prefill_layout is None:
            self.prefill_layout = layout
        else:
            for dst, src in zip(self.prefill_layout, layout):
                dst.copy_(src)

    def prepare_decode_weights(self, router_w1: torch.Tensor) -> torch.Tensor | None:
        spec = self.spec
        if (spec.clock == 'text' and spec.num_sources == 2 and spec.compute_streams == 4
                and spec.eps == 1e-6 and router_w1.is_cuda):
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route import two_source_scores as _two_source_scores
            prepared = _two_source_scores.prepare_text_self_scores(router_w1)
            if prepared is not None:
                self.self_scores_runtime, packed = prepared
                return packed
        self.self_scores_runtime = None
        return None

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...],
                weights: SelfMuddWeights, decoding: bool = False,
                input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        from lmdeploy.pytorch.kernels.cuda.mudd.self_route import ordered as _self_ordered
        from lmdeploy.pytorch.kernels.cuda.ncp.dispatch import SELF_MUDD_HOPPER_MAX_ROWS
        if (input_norm is None and self.prefill_layout is not None and weights.router_gain is not None
                and 0 < len(current) <= SELF_MUDD_HOPPER_MAX_ROWS
                and supports_fused_routes(self.spec, current) and _hopper_self() is not None):
            return _hopper_self()(
                current,
                history,
                dict(vars(weights), prefill_layout=self.prefill_layout),
                self.spec.clock,
                phase='decode' if decoding else 'prefill',
            )
        return _self_ordered.self_mudd_route(current, history, weights, self.spec, decoding=decoding,
                                             self_scores_runtime=self.self_scores_runtime, input_norm=input_norm)


class CudaCrossMuddImpl(CrossMuddImpl):
    def __init__(self, spec: CrossMuddBuildSpec):
        self.spec = spec

    def inverse_rms(self, rows: torch.Tensor) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.cuda.mudd import router as _mudd_router
        return _mudd_router.shared_inverse_rms(rows, self.spec.eps)

    def forward(self, current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: MuddStreams,
                reciprocal: torch.Tensor, weights: CrossMuddWeights, decoding: bool = False,
                source_rows: torch.Tensor | None = None) -> MuddStreams:
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import cross_schedule, supports_fused_routes
        if supports_fused_routes(self.spec, current) and len(sources) in (3, 5):
            schedule = cross_schedule(len(sources), current.size(0), torch.cuda.is_current_stream_capturing())
            if schedule == 'full':
                from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import fused as _cross_fused
                return _cross_fused.cross_route_full(current, sources, streams, reciprocal, weights,
                                                     _cross_fused.create_cross_gelu_table(current.device),
                                                     source_rows=source_rows)
            from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import split as _cross_split
            return _cross_split.cross_route_split(current, sources, streams, reciprocal, weights,
                                                  separate_coefficients=schedule != 'split',
                                                  tiled_projection=schedule == 'tiled_coefficients',
                                                  source_rows=source_rows)
        from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import ordered as _cross_ordered
        return _cross_ordered.cross_route(self.spec, weights, current, sources, streams, reciprocal,
                                          decoding=decoding, source_rows=source_rows)
