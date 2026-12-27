# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent Self-MUDD and Cross-MUDD routing."""
import os

import torch
from torch.nn import functional as F

from ..mudd import (
    CrossMuddImpl,
    MuddStreams,
    SelfMuddImpl,
    SelfMuddWeights,
)
from .rms_norm_fusion import fused_rms_norm, is_npu_tensor

try:
    from ...kernels.ascend.triton_ops.ncp_mudd_mix import fused_mudd_mix, MAX_SOURCES
except Exception:  # pragma: no cover - non-ascend builds without triton
    fused_mudd_mix = None
    MAX_SOURCES = 0

try:
    from ...kernels.ascend.triton_ops.ncp_mudd_epilogue import (fused_cross_mudd_epilogue,
                                                                fused_self_mudd_epilogue)
except Exception:  # pragma: no cover - non-ascend builds without triton
    fused_self_mudd_epilogue = None
    fused_cross_mudd_epilogue = None

# it790: aclnn fp32 narrow-N GEMM ([M, D] @ [D, W], W = router width 8..36)
# switches kernel at M > 256 (224-240/256 rows diverge at fp32-eps scale vs the
# 256-row kernel; M-sweep onset > 256, W-invariant). The eager reference runs
# M=256 (predictor) / M=1 (decode), while the in-graph trace layout is a
# 1024-row zero-padded buffer, so the router mm1 diverges from eager under
# bit-exact inputs (probe2 first recorded divergence a1 + x4). Chunk to the
# eager row count (same pattern as residual_mlp._chunked_linear) so every
# chunk hits the 256-row kernel. mm2 ([T, W] @ [W, W]) is bit-identical at all
# M (it790) and is NOT chunked.
_GEMM_EAGER_ROW_CHUNK = 256


def _chunked_router_mm1(x_f: torch.Tensor, weight_f: torch.Tensor) -> torch.Tensor:
    rows = x_f.shape[0]
    if rows <= _GEMM_EAGER_ROW_CHUNK:
        return x_f @ weight_f.transpose(-1, -2)
    return torch.cat([
        x_f[i:i + _GEMM_EAGER_ROW_CHUNK] @ weight_f.transpose(-1, -2)
        for i in range(0, rows, _GEMM_EAGER_ROW_CHUNK)
    ], 0)


# Kill-switch for golden-gate attribution: ``NCP_MUDD_TRITON=0`` routes the
# source mix back to the eager mul/add loop (default ON).
_FUSED_MIX_ENABLED = os.environ.get('NCP_MUDD_TRITON', '1') == '1'

# Round1 qwen35_op_replacement_audit candidates (2026-12-22). Both PROMOTED to
# default ON after the worker card6 flags-on eager golden gate:
# real-b1 4093/4096 vs XTuner (baseline round2gdnfused 4092, H200/XTuner 4093;
# +1, no drop). Card0 daemon golden real-b1+random-b1 is the final gate.
# - ``NCP_MUDD_NPU_GELU=1`` replaces the exact-erf ``0.5*x*(1+erf(x/sqrt(2)))``
#   chain (mul/erf/add/mul/mul, 5 dispatches) with one aclnnGelu
#   (``torch.ops.npu.npu_gelu(approximate='none')``). fp32 erf implementations
#   differ by <=9.5e-7 absolute, so the bf16 the router consumes flips by one
#   ulp on ~5e-5 of unit-scale elements (7.4% only in the |x|>6 saturation
#   tails where gelu ~1e-18 and the flip is numerically void). Near-tie class,
#   NOT bit-exact: downstream router probs delta <=1.2e-6, argmax 0/128 flips;
#   op-level 3.9-5.8x (53-81us -> 12-14us). Set ``NCP_MUDD_NPU_GELU=0`` to
#   route back to the eager erf chain for attribution.
# - ``NCP_MUDD_NPU_RSTD=1`` computes ``inverse_rms`` from the rstd output of
#   aclnnRmsNorm instead of the square/mean/rsqrt chain. Bit-exact at the bf16
#   contract across the sweep (0/162084 flips, scales 0.05/1/3, eps 1e-5/1e-6;
#   ut rows 64/128/1024 all BIT-EXACT).
_NPU_GELU_ENABLED = os.environ.get('NCP_MUDD_NPU_GELU', '1') == '1'
_NPU_RSTD_ENABLED = os.environ.get('NCP_MUDD_NPU_RSTD', '1') == '1'

# Round3 small-op candidates (2026-12-22, this worker; BOTH default OFF until
# the golden gate promotes them):
# - ``NCP_MUDD_CONST_F32=1`` caches the constant fp32 views of the borrowed
#   bf16 route weights (router/source/post gains, static weight/logits, gate
#   and the ResidualMLP scales) on the impl with the same version-checked
#   ``_cached_float`` pattern already used for router_w1/router_w2. The eager
#   chain re-casts these read-only constants every forward (~4 kernels per
#   Self-MUDD, ~5 per Cross-MUDD, ~3 per ResidualMLP call; ~380 cast kernels
#   per decode step across the 8+16+8 layer stacks). Bit-exact: casting a
#   constant twice yields identical values.
# - ``NCP_MUDD_EPILOGUE_TRITON=1`` fuses the row epilogues into one Triton
#   kernel each (see kernels/ascend/triton_ops/ncp_mudd_epilogue.py):
#   Self-MUDD/ResidualMLP ``x + mixed*gain -> bf16`` (mul/add/cast + R
#   contiguous copies -> 1 kernel writing R bf16 outputs) and Cross-MUDD
#   ``base + gate*(mixed*gain) -> bf16`` (stack/float/mul/mul/add/cast + 4
#   contiguous copies -> 1 kernel). Same fp32 op order per element => bit-exact.
#
#   Default ON since 2026-12-23 card0 gate keep (direction
#   decode_b16_cast_elim_q3batchB, verdict
#   runs/perf/castelim_card0_gate_verdict.json): decode b16
#   31.264 -> 29.597 ms (-5.33%, past the pre-declared 5% bar; F32-only arm
#   was +0.40% and stays OFF). BOTH-ON eager golden parity 0 position diffs
#   vs gdncast on real-b1 + random-b1; b1/b4 no-regression vs best.
#   ``NCP_MUDD_EPILOGUE_TRITON=0`` restores the legacy eager epilogues.
_CONST_F32_ENABLED = os.environ.get('NCP_MUDD_CONST_F32', '0') == '1'
_EPILOGUE_ENABLED = os.environ.get('NCP_MUDD_EPILOGUE_TRITON', '1') != '0'

# Host-cut candidate (round 20261223_112111, default ON since 2026-12-23
# card0 gate keep; ``NCP_MUDD_HOSTCUT=0`` restores legacy path):
# - Identity+version keyed fp32 constant/gain caches.  The legacy
#   ``_cached_float`` compared ``cache._version == tensor._version``; under
#   ``torch.inference_mode()`` (model_agent.py:1503/556) every cached fp32
#   tensor is an inference tensor whose ``._version`` raises, so the check
#   missed on EVERY call and paid two caught exceptions per constant.  The
#   host-cut cache stores ``(src, src_version, fp32)`` and version-checks only
#   the regular parameter/buffer source.  Values are the identical
#   ``src.detach().float()`` cast => bit-exact.
# - Drop the redundant trailing ``.contiguous()`` in Cross-MUDD (base+update
#   is already contiguous; reshape returns a contiguous view).
# - Skip the no-op ``.contiguous()`` dispatch in ``inverse_rms`` when the fp32
#   cast is already contiguous.
_HOSTCUT_ENABLED = os.environ.get('NCP_MUDD_HOSTCUT', '1') == '1'
# prefill_b1_inplacecopy_fusion (round 20261223_094050): batched per-role
# epilogue for the len>128 (prefill) CrossMudd branch - one broadcast fp32
# chain over [T, 4, D] + shared downcast instead of 4 per-role chains.
# Bit-exact; gated for the paired card0 bench. Default flipped 0->1 on
# 2026-12-23 (it165) with the gated_delta_chunk flip (same env var, tested
# together in the card0 chain): golden parity (0,[]) both b1 cases,
# prefill b1 167.734 ms (PASS70). NCP_INPLACECOPY_FUSION=0 restores the
# per-role chains.
_INPLACE_FUSION_ENABLED = os.environ.get('NCP_INPLACECOPY_FUSION', '1') == '1'


def _src_version(tensor):
    # Inference tensors do not track a version counter (accessing ``._version``
    # raises RuntimeError).  Model weights/buffers are regular tensors; the
    # guard keeps inference-tensor sources on an identity-only key instead of
    # raising on every call.
    return -1 if tensor.is_inference() else tensor._version


def _hc_f32(tensor, cache):
    """Identity+version keyed fp32 cache entry ``(src, version, fp32)``."""
    if cache is not None and cache[0] is tensor:
        if cache[1] == _src_version(tensor):
            return cache[2], cache
    ver = _src_version(tensor)
    out = tensor.detach().float()
    return out, (tensor, ver, out)


def _hc_f32_shaped(tensor, cache, shape):
    """Same as ``_hc_f32`` but caches the reshaped fp32 tensor (avoids a fresh
    ``reshape`` view object each call, which would defeat the identity key)."""
    if cache is not None and cache[0] is tensor:
        if cache[1] == _src_version(tensor):
            return cache[2], cache
    ver = _src_version(tensor)
    out = tensor.detach().float().reshape(shape)
    return out, (tensor, ver, out)


def _hc_gate(src, cache):
    """Cached fp32 ``tanh(src.float())`` for the constant Cross-MUDD gate."""
    if cache is not None and cache[0] is src:
        if cache[1] == _src_version(src):
            return cache[2], cache
    ver = _src_version(src)
    out = torch.tanh(src.detach().float())
    return out, (src, ver, out)


def _fused_mix(normed: list[torch.Tensor], probs: torch.Tensor, x: torch.Tensor) -> torch.Tensor | None:
    """One-kernel fp32 source mix, bit-exact vs the eager mul/add loop (same
    op order per element).  Returns None when the fused kernel is unavailable
    or the source count exceeds the kernel's static pointer slots."""
    if fused_mudd_mix is None or not is_npu_tensor(x) or len(normed) > MAX_SOURCES:
        return None
    if not _FUSED_MIX_ENABLED:
        return None
    return fused_mudd_mix(normed, probs)

_GELU_SCALE = 0.7071067811865476
_EPS_CACHE = {}


def _ones(width: int, device: torch.device) -> torch.Tensor:
    """Cached fp32 ones weight so fused_rms_norm computes a bare x * inv_rms
    without materializing a new ones tensor per dispatch."""
    key = (width, device)
    ones = _EPS_CACHE.get(key)
    if ones is None:
        ones = torch.ones(width, dtype=torch.float32, device=device)
        _EPS_CACHE[key] = ones
    return ones


def _normed(source_f: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """source_f * inv_rms(source_f) * gain as one fused aclnnRmsNorm on NPU.

    Math identical to the eager chain (fp32 in/out); on NPU the manual
    square/mean/rsqrt/mul/mul chain collapses to one dispatch.  Same
    bit-exactness argument as residual_mlp.normalize_streams (op-level unit
    test ut_rms_norm_fusion.py)."""
    if is_npu_tensor(source_f):
        return fused_rms_norm(source_f, gain, eps)
    return (source_f * _inv_rms(source_f, eps)) * gain


def _tensor_version(tensor):
    """Return tensor version counter, or ``None`` for inference tensors.

    PyTorch inference-mode tensors (used during golden replay / inference) do
    not track a version counter and raise on ``tensor._version`` access.
    """
    try:
        return tensor._version
    except RuntimeError:
        return None


def _cached_float(tensor, cache):
    """Return a cached fp32 copy of ``tensor`` (aclnn cast dispatch saved);
    the cache is invalidated whenever shape/dtype/device/version changes."""
    if (cache is not None and cache.shape == tensor.shape and cache.dtype == torch.float32
            and cache.device == tensor.device
            and _tensor_version(cache) == _tensor_version(tensor)):
        return cache
    return tensor.detach().float()


def _const_f32(tensor, cache):
    """fp32 view of a read-only borrowed weight: served from the version-checked
    cache when ``NCP_MUDD_CONST_F32=1`` (identical values to a fresh cast)."""
    if tensor is None:
        return None
    if not _CONST_F32_ENABLED:
        return tensor.float()
    return _cached_float(tensor, cache)


def _inv_rms(values: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)


def _gelu(values: torch.Tensor) -> torch.Tensor:
    if _NPU_GELU_ENABLED and is_npu_tensor(values):
        return torch.ops.npu.npu_gelu(values, approximate='none')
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
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_f32 = None

    def supports_input_norm(self, current: torch.Tensor) -> bool:
        return False

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_f32 = None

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
        if _HOSTCUT_ENABLED:
            router_gain, self._router_gain_f32 = _hc_f32(
                _gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
            source_gain, self._source_gain_f32 = _hc_f32(
                _gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
            post_gain, self._post_gain_f32 = _hc_f32_shaped(
                _gain(weights.post_gain, weights.post_norm), self._post_gain_f32,
                (compute_streams, width))
        else:
            router_gain = _const_f32(_gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
            source_gain = _const_f32(_gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
            post_gain = _const_f32(_gain(weights.post_gain, weights.post_norm).reshape(compute_streams, width),
                                   self._post_gain_f32)
            self._router_gain_f32 = router_gain if isinstance(router_gain, torch.Tensor) else None
            self._source_gain_f32 = source_gain if isinstance(source_gain, torch.Tensor) else None
            self._post_gain_f32 = post_gain if isinstance(post_gain, torch.Tensor) else None

        if is_npu_tensor(x):
            norm = fused_rms_norm(x_f, router_gain, eps).to(dtype)
        else:
            norm = ((x_f * _inv_rms(x_f, eps)) * router_gain).to(dtype)
        if _HOSTCUT_ENABLED:
            router_w1_f, self._router_w1_f32 = _hc_f32(weights.router_w1, self._router_w1_f32)
            router_w2_f, self._router_w2_f32 = _hc_f32(weights.router_w2, self._router_w2_f32)
        else:
            self._router_w1_f32 = _cached_float(weights.router_w1, self._router_w1_f32)
            self._router_w2_f32 = _cached_float(weights.router_w2, self._router_w2_f32)
            router_w1_f, router_w2_f = self._router_w1_f32, self._router_w2_f32
        hidden = _chunked_router_mm1(norm.float(), router_w1_f).to(dtype)
        hidden = _gelu(hidden.float()).to(dtype)
        scores = (hidden.float() @ router_w2_f.transpose(-1, -2)).to(dtype).view(-1, compute_streams,
                                                                                 num_sources)
        if _HOSTCUT_ENABLED:
            static_f, self._static_f32 = _hc_f32(weights.static_weight, self._static_f32)
        else:
            static_f = _const_f32(weights.static_weight, self._static_f32)
            self._static_f32 = static_f if isinstance(static_f, torch.Tensor) else None
        logits = scores.float() + static_f
        probs = torch.softmax(logits, dim=-1)
        if num_sources == 2:
            probs = probs.to(dtype).float()

        sources = (*history, current)
        normed = []
        for source in sources:
            source_f = source.reshape(-1, width).float()
            normed.append(_normed(source_f, source_gain, eps))

        mix = _fused_mix(normed, probs, x)
        if mix is None:
            mix = torch.zeros((len(x), compute_streams, width), dtype=torch.float32, device=x.device)
            for i, normed_source in enumerate(normed):
                mix = mix + normed_source.unsqueeze(1) * probs[:, :, i].unsqueeze(-1)
        if num_sources == 4 or not is_npu_tensor(x):
            out_inv = _inv_rms(mix, eps)
        else:
            out_inv = None
        if num_sources == 4:
            # The eager chain rounds mix to bf16 (mix_post) but computes the
            # inverse-rms on the UNROUNDED mix; aclnnRmsNorm normalizes the
            # tensor it is given, so it cannot reproduce that split here
            # without changing semantics.  Keep the manual chain for this case.
            mix_post = mix.to(dtype).float()
        else:
            mix_post = mix

        if compute_streams == 1:
            if (_EPILOGUE_ENABLED and fused_self_mudd_epilogue is not None and is_npu_tensor(x)
                    and num_sources != 4):
                mixed = fused_rms_norm(mix_post[:, 0], _ones(width, x.device), eps)
                ep = fused_self_mudd_epilogue(mixed, x_f, post_gain.unsqueeze(0))
                if ep is not None:
                    out = ep[0].reshape(current.shape)
                    return (out, ) * 4
            if num_sources == 4 or not is_npu_tensor(x):
                out = (x_f + (mix_post[:, 0] * out_inv[:, 0]) * post_gain[0]).to(dtype)
            else:
                mixed = fused_rms_norm(mix_post[:, 0], _ones(width, x.device), eps)
                out = (x_f + mixed * post_gain[0]).to(dtype)
            out = out.reshape(current.shape).contiguous()
            return (out,) * 4
        # Fused per-role epilogue (num_sources==2 only, where mix_post is the
        # unrounded mix so aclnnRmsNorm sees the same tensor the eager chain
        # normalizes): one broadcast elementwise chain over [T, R, D] instead
        # of R separate mul/mul/add/cast dispatches.
        if (_EPILOGUE_ENABLED and fused_self_mudd_epilogue is not None and is_npu_tensor(x)
                and num_sources != 4):
            mixed = fused_rms_norm(mix_post, _ones(width, x.device), eps)
            ep = fused_self_mudd_epilogue(mixed, x_f, post_gain)
            if ep is not None:
                return tuple(o.reshape(current.shape) for o in ep)
        if num_sources == 4 or not is_npu_tensor(x):
            out_all = (x_f.unsqueeze(1) + (mix_post * out_inv) * post_gain).to(dtype)
        else:
            mixed = fused_rms_norm(mix_post, _ones(width, x.device), eps)
            out_all = (x_f.unsqueeze(1) + mixed * post_gain).to(dtype)
        return tuple(out_all[:, role].reshape(current.shape).contiguous() for role in range(compute_streams))


class DefaultCrossMuddImpl(CrossMuddImpl):
    def __init__(self, spec):
        self.spec = spec
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_logits_f32 = None
        self._gate_tanh_f32 = None

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_logits_f32 = None
        self._gate_tanh_f32 = None

    def inverse_rms(self, rows: torch.Tensor) -> torch.Tensor:
        if _NPU_RSTD_ENABLED and is_npu_tensor(rows):
            # aclnnRmsNorm's rstd output reproduces
            # rsqrt(mean(x^2, -1) + eps) bit-exactly at the bf16 contract
            # this reciprocal is consumed at (sweep: 0/162084 flips).
            ones = _ones(rows.shape[-1], rows.device)
            rows_f = rows.float()
            if not _HOSTCUT_ENABLED or not rows_f.is_contiguous():
                rows_f = rows_f.contiguous()
            return torch.ops.npu.npu_rms_norm(rows_f, ones, self.spec.eps)[1].to(rows.dtype)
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
        if _HOSTCUT_ENABLED:
            router_gain, self._router_gain_f32 = _hc_f32(
                _gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
            source_gain, self._source_gain_f32 = _hc_f32(
                _gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
            post_gain, self._post_gain_f32 = _hc_f32_shaped(
                _gain(weights.post_gain, weights.post_norm), self._post_gain_f32, (4, width))
        else:
            router_gain = _const_f32(_gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
            source_gain = _const_f32(_gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
            post_gain = _const_f32(_gain(weights.post_gain, weights.post_norm).reshape(4, width),
                                   self._post_gain_f32)
            self._router_gain_f32 = router_gain if isinstance(router_gain, torch.Tensor) else None
            self._source_gain_f32 = source_gain if isinstance(source_gain, torch.Tensor) else None
            self._post_gain_f32 = post_gain if isinstance(post_gain, torch.Tensor) else None

        norm = ((x.float() * reciprocal.float()) * router_gain).to(dtype)
        if _HOSTCUT_ENABLED:
            router_w1_f, self._router_w1_f32 = _hc_f32(weights.router_w1, self._router_w1_f32)
            router_w2_f, self._router_w2_f32 = _hc_f32(weights.router_w2, self._router_w2_f32)
        else:
            self._router_w1_f32 = _cached_float(weights.router_w1, self._router_w1_f32)
            self._router_w2_f32 = _cached_float(weights.router_w2, self._router_w2_f32)
            router_w1_f, router_w2_f = self._router_w1_f32, self._router_w2_f32
        hidden = _chunked_router_mm1(norm.float(), router_w1_f).to(dtype)
        hidden = _gelu(hidden.float()).to(dtype)
        scores = (hidden.float() @ router_w2_f.transpose(-1, -2)).to(dtype).view(-1, 4, num_sources)
        if _HOSTCUT_ENABLED:
            static_logits_f, self._static_logits_f32 = _hc_f32(weights.static_logits, self._static_logits_f32)
        else:
            static_logits_f = _const_f32(weights.static_logits, self._static_logits_f32)
            self._static_logits_f32 = static_logits_f if isinstance(static_logits_f, torch.Tensor) else None
        probs = torch.softmax(scores.float() + static_logits_f, dim=-1)

        normed = []
        for source in sources:
            if source_rows is not None:
                source = source.index_select(0, source_rows)
            source_f = source.reshape(-1, width).float()
            normed.append(_normed(source_f, source_gain, eps))

        mix = _fused_mix(normed, probs, x)
        if mix is None:
            mix = torch.zeros((len(x), 4, width), dtype=torch.float32, device=x.device)
            for i, normed_source in enumerate(normed):
                mix = mix + normed_source.unsqueeze(1) * probs[:, :, i].unsqueeze(-1)
        # ``gate`` is a constant weight: cache the fp32 tanh result itself (same
        # version-checked precedent as router_w1/w2) so the cast + tanh pair
        # does not re-launch every call.
        if _HOSTCUT_ENABLED:
            gate, self._gate_tanh_f32 = _hc_gate(weights.gate, self._gate_tanh_f32)
        else:
            gate = _cached_float(torch.tanh(_const_f32(weights.gate, self._gate_tanh_f32)), self._gate_tanh_f32) \
                if _CONST_F32_ENABLED else torch.tanh(weights.gate.float())
            self._gate_tanh_f32 = gate if isinstance(gate, torch.Tensor) else None
        if len(current) <= 128:
            # Fused per-role epilogue: stack the bases once and run one broadcast
            # elementwise chain over [T, 4, D] instead of 4 separate
            # cast/mul/mul/add/cast dispatches. Bit-exact: identical op order per
            # element, verified at op level. Restricted to small row counts:
            # at prefill-sized T the extra stack/contiguous copies cost more
            # than the saved dispatches.  With NCP_MUDD_EPILOGUE_TRITON=1 the
            # whole chain (stack/float/mul/mul/add/cast + 4 contiguous copies)
            # collapses into one Triton kernel writing the four bf16 outputs.
            if _EPILOGUE_ENABLED and fused_cross_mudd_epilogue is not None and is_npu_tensor(current):
                mixed = fused_rms_norm(mix, _ones(width, x.device), eps)
                ep = fused_cross_mudd_epilogue(mixed, [stream.reshape(-1, width) for stream in streams],
                                               post_gain, gate)
                if ep is not None:
                    return tuple(o.reshape(streams[role].shape) for role, o in enumerate(ep))
            base_all = torch.stack([stream.reshape(-1, width) for stream in streams]).float().permute(1, 0, 2)
            if is_npu_tensor(current):
                mixed = fused_rms_norm(mix, _ones(width, x.device), eps)
                update_all = gate.reshape(1, 4, 1) * (mixed * post_gain.reshape(1, 4, width))
            else:
                out_inv = _inv_rms(mix, eps)
                update_all = gate.reshape(1, 4, 1) * ((mix * out_inv) * post_gain.reshape(1, 4, width))
            out_all = (base_all + update_all).to(dtype)
            return tuple(out_all[:, role].reshape(streams[role].shape).contiguous() for role in range(4))
        if _INPLACE_FUSION_ENABLED:
            # Batched per-role epilogue (prefill-sized T): the four per-role
            # cast/mul/mul/mul/add/cast chains collapse into one broadcast fp32
            # chain over [T, 4, D] plus one shared downcast. Bit-exact: bases
            # are widened by the same bf16 -> fp32 cast (fused into the gather
            # copy), the update keeps the per-element op order
            # gate * ((mix * inv_rms) * gain) of the loop, and the final bf16
            # downcast is unchanged. The per-role .contiguous() at the end is a
            # real copy (the loop returned views under _HOSTCUT_ENABLED) but
            # the dispatch saving dominates in the host-bound prefill regime.
            out_inv = _inv_rms(mix, eps)
            bases = mix.new_empty((mix.shape[0], 4, width))
            for role in range(4):
                bases[:, role] = streams[role].reshape(-1, width)
            update_all = gate.reshape(1, 4, 1) * ((mix * out_inv)
                                                  * post_gain.reshape(1, 4, width))
            out_all = (bases + update_all).to(dtype)
            return tuple(out_all[:, role].reshape(streams[role].shape).contiguous()
                         for role in range(4))
        out_inv = _inv_rms(mix, eps)
        outputs = []
        for role in range(4):
            base = streams[role].reshape(-1, width).float()
            # mix[:, role] is a non-contiguous view; fusing here would add a
            # contiguous copy per role, so keep the manual chain (the
            # normalized-source fusion above already removed the
            # square/mean/rsqrt chain feeding the mix).
            update = gate[role] * ((mix[:, role] * out_inv[:, role]) * post_gain[role])
            out = (base + update).to(dtype).reshape(streams[role].shape)
            outputs.append(out if _HOSTCUT_ENABLED else out.contiguous())
        return tuple(outputs)
