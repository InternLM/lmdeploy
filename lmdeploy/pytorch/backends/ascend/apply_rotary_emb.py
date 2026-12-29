# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import Tensor

from lmdeploy.pytorch.kernels.ascend.apply_rotary_pos_emb import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleaved,
)

from ..apply_rotary_emb import ApplyRotaryEmbImpl


class AscendApplyRotaryEmbImpl(ApplyRotaryEmbImpl):
    """Apply rotary embedding implementation."""

    def __init__(self, enable_fp32_compute: bool = False):
        self.enable_fp32_compute = enable_fp32_compute

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        cos: Tensor,
        sin: Tensor,
        inplace: bool = True,
        complex_mode: bool = False,
        return_native_layout: bool = True,
    ):
        """forward."""
        if self.enable_fp32_compute:
            if complex_mode:
                raise NotImplementedError('FP32 interleaved RoPE is not supported on Ascend.')
            # Vision RoPE keeps its trigonometric tables in FP32. Round only once.
            def rotate(x):
                left, right = x.float().chunk(2, dim=-1)
                out = x.float() * cos.float() + torch.cat((-right, left), dim=-1) * sin.float()
                return x.copy_(out) if inplace else out.to(x.dtype)

            from ..default.apply_rotary_emb import _prepare_cos_sin

            cos, sin = _prepare_cos_sin(query, cos, sin, complex_mode)
            return rotate(query), rotate(key)
        if complex_mode:
            if inplace:
                q_embed = query
                k_embed = key
            else:
                q_embed = None
                k_embed = None
            return apply_rotary_pos_emb_interleaved(query, key, cos, sin, q_embed, k_embed, return_native_layout)
        if inplace:
            q_embed = None
            k_embed = None
        else:
            q_embed = query.new_empty(query.shape)
            k_embed = key.new_empty(key.shape)
        return apply_rotary_pos_emb(query, key, cos, sin, q_embed, k_embed)
