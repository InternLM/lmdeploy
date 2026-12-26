# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent Self-MUDD and Cross-MUDD routing."""

import torch

from ..mudd import (
    CrossMuddImpl,
    MuddStreams,
    SelfMuddImpl,
    SelfMuddWeights,
)

_GELU_SCALE = 0.7071067811865476
# Cross-MUDD epilogue operates on 4 fixed role streams (one per residual role).
_CROSS_ROLES = 4


def _refresh_float_cache(tensor, cache):
    """Refresh an owned fp32 copy, preserving captured pointers when
    possible."""
    if (cache is not None and cache.shape == tensor.shape and cache.dtype == torch.float32
            and cache.device == tensor.device):
        cache.copy_(tensor.detach())
        return cache
    return tensor.detach().to(dtype=torch.float32, copy=True)


def _cached_float(tensor, cache, source):
    """Return an owned fp32 copy of ``tensor`` and its source identity.

    The source identity replaces version-counter checks: inference-mode tensors
    do not expose reliable versions, and distinct parameters can both report
    version zero. ``prepare_weights`` refreshes the cache in place on reload.
    """
    if (cache is not None and source is tensor and cache.shape == tensor.shape
            and cache.dtype == torch.float32 and cache.device == tensor.device):
        return cache, source
    return tensor.detach().to(dtype=torch.float32, copy=True), tensor


def _inv_rms(values: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)


def _gelu(values: torch.Tensor) -> torch.Tensor:
    return 0.5 * values * (1.0 + torch.erf(values * _GELU_SCALE))


def _gain(gain, weight):
    return gain if gain is not None else weight + 1.0


def _project_router(norm_f, weight, dtype):
    out = norm_f @ weight.float().transpose(-1, -2)
    return out.to(dtype)


class DefaultSelfMuddImpl(SelfMuddImpl):
    def __init__(self, spec):
        self.spec = spec
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_w1_src = None
        self._router_w2_src = None

    def supports_input_norm(self, current: torch.Tensor) -> bool:
        return False

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = _refresh_float_cache(router_w1, self._router_w1_f32)
        self._router_w2_f32 = _refresh_float_cache(router_w2, self._router_w2_f32)
        self._router_w1_src = router_w1
        self._router_w2_src = router_w2

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...], weights: SelfMuddWeights,
                decoding: bool = False, input_norm=None) -> MuddStreams:
        spec = self.spec
        num_sources, compute_streams = spec.num_sources, spec.compute_streams
        if len(history) + 1 != num_sources:
            raise ValueError('Self-MUDD history must contain the configured depth sources.')
        if not len(current):
            empty = current.new_empty(current.shape)
            return (empty,) * 4
        dtype = current.dtype
        width = current.shape[-1]
        x = current.reshape(-1, width)
        x_f = x.float()
        eps = spec.eps
        router_gain = _gain(weights.router_gain, weights.router_norm).float()
        source_gain = _gain(weights.source_gain, weights.source_norm).float()
        post_gain = _gain(weights.post_gain, weights.post_norm)
        post_gain = post_gain.reshape(compute_streams, width).float()

        norm = ((x_f * _inv_rms(x_f, eps)) * router_gain).to(dtype)
        self._router_w1_f32, self._router_w1_src = _cached_float(
            weights.router_w1, self._router_w1_f32, self._router_w1_src)
        self._router_w2_f32, self._router_w2_src = _cached_float(
            weights.router_w2, self._router_w2_f32, self._router_w2_src)
        hidden = (norm.float() @ self._router_w1_f32.transpose(-1, -2)).to(dtype)
        hidden = _gelu(hidden.float()).to(dtype)
        scores = (hidden.float() @ self._router_w2_f32.transpose(-1, -2)).to(dtype).view(-1, compute_streams,
                                                                                         num_sources)
        logits = scores.float() + weights.static_weight.float()
        probs = torch.softmax(logits, dim=-1)
        if num_sources == 2:
            # Reference rounding contract: with two sources the softmax
            # probabilities pass through BF16 before the FP32 mix. Do not
            # remove — downstream scores are sensitive to this rounding.
            probs = probs.to(dtype).float()

        sources = (*history, current)
        normed = []
        for source in sources:
            source_f = source.reshape(-1, width).float()
            normed.append((source_f * _inv_rms(source_f, eps)) * source_gain)

        mix = torch.zeros((len(x), compute_streams, width), dtype=torch.float32, device=x.device)
        for i, normed_source in enumerate(normed):
            mix = mix + normed_source.unsqueeze(1) * probs[:, :, i].unsqueeze(-1)
        out_inv = _inv_rms(mix, eps)
        if num_sources == 4:
            # Reference rounding contract: with four sources the FP32 mix is
            # rounded to BF16 before the post-norm multiply. Do not remove —
            # downstream scores are sensitive to this rounding.
            mix_post = mix.to(dtype).float()
        else:
            mix_post = mix

        if compute_streams == 1:
            out = (x_f + (mix_post[:, 0] * out_inv[:, 0]) * post_gain[0]).to(dtype)
            out = out.reshape(current.shape).contiguous()
            return (out,) * 4
        # Fused per-role epilogue: one broadcast elementwise chain over
        # [T, R, D] instead of R separate mul/mul/add/cast dispatches.
        # Bit-exact: identical op order per element, verified at op level.
        out_all = (x_f.unsqueeze(1) + (mix_post * out_inv) * post_gain).to(dtype)
        return tuple(out_all[:, role].reshape(current.shape).contiguous() for role in range(compute_streams))


class DefaultCrossMuddImpl(CrossMuddImpl):
    def __init__(self, spec):
        self.spec = spec
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_w1_src = None
        self._router_w2_src = None

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = _refresh_float_cache(router_w1, self._router_w1_f32)
        self._router_w2_f32 = _refresh_float_cache(router_w2, self._router_w2_f32)
        self._router_w1_src = router_w1
        self._router_w2_src = router_w2

    def inverse_rms(self, rows: torch.Tensor) -> torch.Tensor:
        return _inv_rms(rows.float(), self.spec.eps).to(rows.dtype)

    def forward(self, current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: MuddStreams,
                reciprocal: torch.Tensor, weights, decoding: bool = False,
                source_rows: torch.Tensor | None = None) -> MuddStreams:
        spec = self.spec
        num_sources = len(sources)
        if num_sources < 2:
            raise ValueError('Cross-MUDD requires at least two sources.')
        if not len(current):
            return tuple(stream.new_empty(stream.shape) for stream in streams)
        dtype = current.dtype
        width = current.shape[-1]
        x = current.reshape(-1, width)
        eps = spec.eps
        router_gain = _gain(weights.router_gain, weights.router_norm).float()
        source_gain = _gain(weights.source_gain, weights.source_norm).float()
        post_gain = _gain(weights.post_gain, weights.post_norm).reshape(_CROSS_ROLES, width).float()

        norm = ((x.float() * reciprocal.float()) * router_gain).to(dtype)
        self._router_w1_f32, self._router_w1_src = _cached_float(
            weights.router_w1, self._router_w1_f32, self._router_w1_src)
        self._router_w2_f32, self._router_w2_src = _cached_float(
            weights.router_w2, self._router_w2_f32, self._router_w2_src)
        hidden = (norm.float() @ self._router_w1_f32.transpose(-1, -2)).to(dtype)
        hidden = _gelu(hidden.float()).to(dtype)
        scores = (hidden.float() @ self._router_w2_f32.transpose(-1, -2)).to(dtype).view(-1, _CROSS_ROLES, num_sources)
        probs = torch.softmax(scores.float() + weights.static_logits.float(), dim=-1)

        normed = []
        for source in sources:
            if source_rows is not None:
                source = source.index_select(0, source_rows)
            source_f = source.reshape(-1, width).float()
            normed.append((source_f * _inv_rms(source_f, eps)) * source_gain)

        mix = torch.zeros((len(x), _CROSS_ROLES, width), dtype=torch.float32, device=x.device)
        for i, normed_source in enumerate(normed):
            mix = mix + normed_source.unsqueeze(1) * probs[:, :, i].unsqueeze(-1)
        out_inv = _inv_rms(mix, eps)
        gate = torch.tanh(weights.gate.float())
        if len(current) <= 128:
            # Fused per-role epilogue: stack the bases once and run one broadcast
            # elementwise chain over [T, 4, D] instead of 4 separate
            # cast/mul/mul/add/cast dispatches. Bit-exact: identical op order per
            # element, verified at op level. Restricted to small row counts:
            # at prefill-sized T the extra stack/contiguous copies cost more
            # than the saved dispatches.
            base_all = torch.stack([stream.reshape(-1, width) for stream in streams]).float().permute(1, 0, 2)
            update_all = (gate.reshape(1, _CROSS_ROLES, 1) *
                          ((mix * out_inv) * post_gain.reshape(1, _CROSS_ROLES, width)))
            out_all = (base_all + update_all).to(dtype)
            return tuple(out_all[:, role].reshape(streams[role].shape).contiguous() for role in range(_CROSS_ROLES))
        outputs = []
        for role in range(_CROSS_ROLES):
            base = streams[role].reshape(-1, width).float()
            update = gate[role] * ((mix[:, role] * out_inv[:, role]) * post_gain[role])
            outputs.append((base + update).to(dtype).reshape(streams[role].shape).contiguous())
        return tuple(outputs)
