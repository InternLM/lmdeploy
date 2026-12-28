# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP residual MLP and input normalization."""
import os

import torch

from lmdeploy.pytorch import envs as _envs
from torch.nn import functional as F

from ..residual_mlp import ResidualMLPImpl
from .rms_norm_fusion import fused_rms_norm, is_npu_tensor

_EPS = 1e-6

# Round3 candidate (default OFF): ``NCP_MUDD_CONST_F32=1`` caches the fp32
# views of the three read-only scales (3 cast kernels per layer per stage
# saved).  The Triton epilogue candidate for this tail was prototyped and
# dropped - see the note in ``_forward_npu``.
_CONST_F32_ENABLED = _envs.ncp_mudd_const_f32
# it787 (2026-12-26): the aclnn bf16 GEMM dispatches a different (reduced-
# precision accumulation) kernel for ANY M > 256 - at M=1024 the first MLP
# linear diverges from the M=256 eager kernel on ~255/256 rows (~1% relative
# at `packed`, runs/epilogue_shape_disc_it787/decision.json).  The piecewise
# in-graph predictor runs the epilogue at the 1024-row padded layout while
# eager real prefill runs 256 rows, so the in-graph epilogue carried a ~0.5%
# relative perturbation that mostly hid under the bf16 output ulp (3/256 rows
# at c0, it786) but amplified through the stack and flipped the first prefill
# argmax (STAGES=all freerun gate fail).  Fix: split both MLP linears into
# 256-row chunks whenever M > 256, so every chunk runs the exact M<=256
# kernel.  Op-level proof (runs/epilogue_fix_verify_it787/decision.json):
# chunked M=1024 == eager M=256 bit-exact at every step, pad rows stay zero,
# M<=256 and M=1 identities unchanged.  Eager serving (M<=256) is untouched.
_GEMM_EAGER_ROW_CHUNK = 256


def _chunked_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0]
    if rows <= _GEMM_EAGER_ROW_CHUNK:
        return F.linear(x, weight)
    return torch.cat(
        [F.linear(x[i:i + _GEMM_EAGER_ROW_CHUNK], weight)
         for i in range(0, rows, _GEMM_EAGER_ROW_CHUNK)], 0)
# Host-cut candidate (20261223_112111, default ON since 2026-12-23 card0 gate
# keep): identity+version keyed fp32 scale cache that works under
# torch.inference_mode() (the source gain buffer is a regular tensor; the
# cached fp32 output is an inference tensor).  Gate: golden real-b1/random-b1
# position-wise == baseline (0/4096 diffs); prefill b1 paired -7.5%.
_HOSTCUT_ENABLED = _envs.ncp_mudd_hostcut


def _inv_rms(values: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(-1, keepdim=True) + _EPS)


def _tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _cached_float(tensor, cache):
    if (cache is not None and cache.shape == tensor.shape and cache.dtype == torch.float32
            and cache.device == tensor.device
            and _tensor_version(cache) == _tensor_version(tensor)):
        return cache
    return tensor.detach().float()


class DefaultResidualMLPImpl(ResidualMLPImpl):
    def __init__(self):
        self._ones_cache = {}
        self._scales_f32_cache = [None, None, None]

    def prepare_weights(self, attention_scale, post_scale, mlp_scale):
        for index, scale in enumerate((attention_scale, post_scale, mlp_scale)):
            cache = self._scales_f32_cache[index]
            target = scale.detach().to(dtype=torch.float32)
            if (isinstance(cache, torch.Tensor) and cache.shape == target.shape
                    and cache.dtype == torch.float32 and cache.device == target.device):
                cache.copy_(target)
            else:
                self._scales_f32_cache[index] = target.to(dtype=torch.float32, copy=True)

    def _scale_f32(self, scale, index):
        """fp32 view of a read-only per-layer scale, refreshed by
        ``prepare_weights`` after weight loads (no stale ``_version`` key)."""
        cached = self._scales_f32_cache[index]
        if isinstance(cached, torch.Tensor):
            return cached
        return scale.detach().float()

    def _ones(self, width, device):
        """Cached fp32 ones weight so fused_rms_norm computes a bare
        x * inv_rms without materializing a new ones tensor per call."""
        key = (width, device)
        ones = self._ones_cache.get(key)
        if ones is None:
            ones = torch.ones(width, dtype=torch.float32, device=device)
            self._ones_cache[key] = ones
        return ones

    def normalize_streams(self, streams, gain, block, *, grouped=True):
        first = streams[0]
        if is_npu_tensor(first):
            # aclnnRmsNorm keeps fp32 accumulation internally; the op-level
            # unit test (ut_rms_norm_fusion.py) shows bit-identical bf16
            # outputs vs this class's eager fp32 reference.
            weight = gain if gain.dtype == first.dtype else gain.to(first.dtype)
            return tuple(fused_rms_norm(stream, weight, _EPS) for stream in streams)
        outputs = []
        gain_f = gain.float()
        for stream in streams:
            x_f = stream.float()
            out = (x_f * _inv_rms(x_f) * gain_f).to(stream.dtype)
            outputs.append(out.contiguous())
        return tuple(outputs)

    def normalize(self, hidden, weight, block):
        gain = weight + 1.0
        return self.normalize_streams((hidden,), gain, block)[0]

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        if not prepared_scales:
            attention_scale = attention_scale + 1.0
            post_scale = post_scale + 1.0
            mlp_scale = mlp_scale + 1.0
        if attention.numel() == 0:
            return attention.new_empty(attention.shape)
        if is_npu_tensor(attention):
            return self._forward_npu(attention, residual, self._scale_f32(attention_scale, 0),
                                     self._scale_f32(post_scale, 1), self._scale_f32(mlp_scale, 2), fc1, fc2)
        att_f = attention.float()
        res_f = residual.float()
        att_scale_f = attention_scale.float()
        post_scale_f = post_scale.float()
        mlp_scale_f = mlp_scale.float()
        att_inv = _inv_rms(att_f)
        # addcmul keeps the exact fp32 op order (res + (a * b)) with one
        # dispatch instead of two; bit-exactness verified at op level.
        combined = torch.addcmul(res_f, att_f * att_inv, att_scale_f)
        comb_inv = _inv_rms(combined)
        normalized = ((combined * comb_inv) * post_scale_f).to(attention.dtype)
        packed = F.linear(normalized, fc1).float()
        width = packed.shape[-1] // 2
        gate, up = packed[:, :width], packed[:, width:]
        activated = ((gate * torch.sigmoid(gate)) * up).to(attention.dtype)
        projected = F.linear(activated, fc2).float()
        proj_inv = _inv_rms(projected)
        output = torch.addcmul(combined, projected * proj_inv, mlp_scale_f)
        return output.to(attention.dtype)

    def _forward_npu(self, attention, residual, att_scale_f, post_scale_f, mlp_scale_f, fc1, fc2):
        """Same fp32 arithmetic as the eager path with each x * inv_rms(x)
        chain replaced by one fused aclnnRmsNorm call (ones weight)."""
        att_f = attention.float()
        res_f = residual.float()
        ones = self._ones(att_f.shape[-1], att_f.device)
        att_norm = fused_rms_norm(att_f, ones, _EPS)
        combined = torch.addcmul(res_f, att_norm, att_scale_f)
        normalized = fused_rms_norm(combined, post_scale_f, _EPS).to(attention.dtype)
        packed = _chunked_linear(normalized, fc1)
        # aclnnSwiglu (gate-first layout) is bit-identical to the eager fp32
        # silu(gate)*up chain computed on the bf16 linear output (op-level
        # probe: 100% bit-exact at rows 1/4/16/1024, both end-to-end and
        # op-level). Avoids materializing the fp32 packed tensor plus the
        # 4-kernel slice/sigmoid/mul/mul chain (~0.07ms/call).
        activated = torch.ops.npu.npu_swiglu(packed, -1)
        projected = _chunked_linear(activated, fc2).float()
        proj_norm = fused_rms_norm(projected, ones, _EPS)
        # NOTE: a Triton fusion of this tail (addcmul + cast -> one kernel) was
        # prototyped and reverted: at decode-sized rows the Triton launch cost
        # exceeds the two eager dispatches it replaces (0.320 -> 0.416 ms in the
        # component microbench), and the hook is unreachable at larger rows.
        output = torch.addcmul(combined, proj_norm, mlp_scale_f)
        return output.to(attention.dtype)
