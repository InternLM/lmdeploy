# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA implementations of explicit Self-MUDD and Cross-MUDD routing."""
from functools import cache

import torch
from torch.nn import functional as F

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


def _refresh_tensor(existing: torch.Tensor | None, value: torch.Tensor) -> torch.Tensor:
    """Copy packed weights in place when geometry matches to preserve CUDA
    graph addresses."""
    detached = value.detach()
    if (existing is None or existing.shape != detached.shape
            or existing.dtype != detached.dtype or existing.device != detached.device):
        return detached.clone()
    existing.copy_(detached)
    return existing


class CudaSelfMuddImpl(torch.nn.Module, SelfMuddImpl):
    def __init__(self, spec: SelfMuddBuildSpec):
        super().__init__()
        self.spec = spec
        self.self_scores_runtime = None
        for name in ('packed_decode_w1', 'padded_router_w1', 'prefill_w1', 'prefill_w1_fragments', 'prefill_w2'):
            self.register_buffer(name, None, persistent=False)

    @property
    def prefill_layout(self):
        if self.prefill_w1 is None:
            return None
        return self.prefill_w1, self.prefill_w1_fragments, self.prefill_w2

    def supports_input_norm(self, current: torch.Tensor) -> bool:
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        from lmdeploy.pytorch.kernels.cuda.ncp.dispatch import SELF_MUDD_INPUT_NORM_MAX_ROWS
        spec = self.spec
        return (spec.clock == 'text' and spec.compute_streams == 4 and spec.num_sources in (2, 3)
                and 0 < len(current) <= SELF_MUDD_INPUT_NORM_MAX_ROWS
                and supports_fused_routes(spec, current) and _has_input_norm_kernel())

    def prepare_weights(self, router_w1: torch.Tensor, router_w2: torch.Tensor) -> None:
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        spec = self.spec
        if supports_fused_routes(spec, router_w1) and _hopper_self() is not None:
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route.hopper import prepare_prefill_layout
            layout = prepare_prefill_layout(router_w1, router_w2, spec.num_sources, spec.compute_streams)
            if self.prefill_layout is not None:
                layout = tuple(_refresh_tensor(dst, src) for dst, src in zip(self.prefill_layout, layout))
            self.prefill_w1, self.prefill_w1_fragments, self.prefill_w2 = layout
        else:
            self.prefill_w1 = self.prefill_w1_fragments = self.prefill_w2 = None
        if (spec.clock == 'text' and spec.num_sources == 2 and spec.compute_streams == 4
                and spec.eps == 1e-6 and router_w1.is_cuda):
            from lmdeploy.pytorch.kernels.cuda.mudd.self_route import two_source_scores as _two_source_scores
            prepared = _two_source_scores.prepare_text_self_scores(router_w1)
            if prepared is not None:
                self.self_scores_runtime, packed = prepared
                self.packed_decode_w1 = _refresh_tensor(self.packed_decode_w1, packed)
            else:
                self.self_scores_runtime = None
                self.packed_decode_w1 = None
        else:
            self.self_scores_runtime = None
            self.packed_decode_w1 = None
        if spec.compute_streams == 1 and spec.num_sources in (3, 5):
            padded = F.pad(router_w1, (0, 0, 0, 8 - router_w1.size(0)))
            self.padded_router_w1 = _refresh_tensor(self.padded_router_w1, padded)

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...],
                weights: SelfMuddWeights, decoding: bool = False,
                input_norm: SelfMuddInputNorm | None = None) -> MuddStreams:
        spec = self.spec
        if (current.ndim != 2 or current.shape[-1] != 4096 or current.dtype != torch.bfloat16
                or not current.is_cuda or spec.eps != 1e-6 or not 2 <= spec.num_sources <= 5):
            raise ValueError('Self-MUDD requires CUDA BF16 packed rows with width 4096 and epsilon 1e-6.')
        from lmdeploy.pytorch.kernels.cuda.mudd.selection import supports_fused_routes
        from lmdeploy.pytorch.kernels.cuda.mudd.self_route import ordered as _self_ordered
        from lmdeploy.pytorch.kernels.cuda.ncp.dispatch import SELF_MUDD_HOPPER_MAX_ROWS
        if (input_norm is None and self.prefill_layout is not None and weights.router_gain is not None
                and 0 < len(current) <= SELF_MUDD_HOPPER_MAX_ROWS
                and supports_fused_routes(spec, current) and _hopper_self() is not None):
            hopper_weights = {
                'router_norm': weights.router_norm,
                'router_w1': weights.router_w1,
                'router_w2': weights.router_w2,
                'static_weight': weights.static_weight,
                'router_gain': weights.router_gain,
                'source_gain': weights.source_gain,
                'post_gain': weights.post_gain,
                'prefill_layout': self.prefill_layout,
            }
            return _hopper_self()(
                current,
                history,
                hopper_weights,
                spec.clock,
                phase='decode' if decoding else 'prefill',
            )
        return _self_ordered.self_mudd_route(
            current,
            history,
            weights,
            spec,
            decoding=decoding,
            self_scores_runtime=self.self_scores_runtime,
            input_norm=input_norm,
            padded_router_w1=self.padded_router_w1,
            packed_decode_w1=self.packed_decode_w1,
        )


class CudaCrossMuddImpl(torch.nn.Module, CrossMuddImpl):
    def __init__(self, spec: CrossMuddBuildSpec):
        super().__init__()
        self.spec = spec
        self.register_buffer('padded_router_w1', None, persistent=False)

    def prepare_weights(self, router_w1: torch.Tensor, router_w2: torch.Tensor) -> None:
        if self.spec.materialize_projection:
            padded = F.pad(router_w1, (0, 0, 0, -router_w1.size(0) % 8))
            self.padded_router_w1 = _refresh_tensor(self.padded_router_w1, padded)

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
                                          decoding=decoding, source_rows=source_rows,
                                          padded_router_w1=self.padded_router_w1)
