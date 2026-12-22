# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP residual MLP and input normalization."""

import torch
from torch.nn import functional as F

from ..residual_mlp import ResidualMLPImpl
from .rms_norm_fusion import fused_rms_norm, is_npu_tensor

_EPS = 1e-6


def _inv_rms(values: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(-1, keepdim=True) + _EPS)


class DefaultResidualMLPImpl(ResidualMLPImpl):
    def __init__(self):
        self._ones_cache = {}

    def _ones(self, width, device):
        """Cached fp32 ones weight so fused_rms_norm computes a bare x *
        inv_rms without materializing a new ones tensor per call."""
        key = (width, device)
        ones = self._ones_cache.get(key)
        if ones is None:
            ones = torch.ones(width, dtype=torch.float32, device=device)
            self._ones_cache[key] = ones
        return ones

    def normalize_streams(self, streams, gain, block, *, grouped=True):
        first = streams[0]
        if is_npu_tensor(first):
            # aclnnRmsNorm keeps fp32 accumulation internally and is
            # bit-identical to this class's eager fp32 reference at bf16
            # outputs (op-level unit test in this repo).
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
            return self._forward_npu(attention, residual, attention_scale.float(), post_scale.float(),
                                     mlp_scale.float(), fc1, fc2)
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
        packed = F.linear(normalized, fc1).float()
        width = packed.shape[-1] // 2
        gate, up = packed[:, :width], packed[:, width:]
        activated = ((gate * torch.sigmoid(gate)) * up).to(attention.dtype)
        projected = F.linear(activated, fc2).float()
        proj_norm = fused_rms_norm(projected, ones, _EPS)
        output = torch.addcmul(combined, proj_norm, mlp_scale_f)
        return output.to(attention.dtype)
