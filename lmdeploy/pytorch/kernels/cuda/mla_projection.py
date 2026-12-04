# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expanded MLA with per-head normalization and rotary rounding."""

import torch
import triton

from . import mla_normalization as kernel
from .packed_linear import packed_linear


def project_mla_inputs(q_input, k_input, weights, key_weight=None):
    """Project new rows to the query, latent and per-head KV intermediates."""
    n = len(q_input)

    q_down = packed_linear(q_input, weights.q_down).reshape(n, 1536).contiguous()
    kernel.qnorm[(n,)](
        q_down,
        weights.q_norm_gain if weights.q_norm_gain is not None else weights.q_norm + 1.0,
        n,
        1536,
        XBLOCK=1,
        R0_BLOCK=2048,
        num_warps=16,
        enable_fp_fusion=True,
    )
    qup = packed_linear(q_down, weights.q_up).reshape(n, 6144).contiguous()
    kv_down = packed_linear(k_input, weights.kv_down).reshape(n, 576).contiguous()
    latent = kv_down.new_empty((n, 512))
    kernel.kvnorm[(n,)](
        kv_down,
        weights.kv_norm_gain if weights.kv_norm_gain is not None else weights.kv_norm + 1.0,
        latent,
        n,
        512,
        XBLOCK=1,
        num_warps=4,
        enable_fp_fusion=True,
    )
    projection = weights.kv_up if key_weight is None else key_weight
    kvup = packed_linear(latent, projection).reshape(n, -1).contiguous()
    return qup, kv_down, latent, kvup


def project_mla(q_input, k_input, positions, inv_freq, factor, weights, *, compact=False, key_weight=None):
    """Project packed BF16 rows and rotate only the positional 64
    coordinates."""
    n = len(q_input)
    qup, kv_down, latent, kvup = project_mla_inputs(q_input, k_input, weights, key_weight)
    scales = latent.new_empty((n, 24), dtype=torch.float32) if compact else None
    qp = qup.new_empty((n, 24, 64))
    kp = qup.new_empty((n, 1, 64))
    query = qup.new_empty((n, 24, 256))
    key = torch.empty_like(query)
    kernel.qpos[(triton.cdiv(n * 24, 8),)](
        qup,
        weights.q_pos_norm,
        qp,
        n * 24,
        64,
        XBLOCK=8,
        num_warps=4,
        enable_fp_fusion=True,
    )
    kernel.kpos[(triton.cdiv(n, 8),)](
        kv_down,
        weights.k_pos_norm,
        kp,
        n,
        64,
        XBLOCK=8,
        num_warps=4,
        enable_fp_fusion=True,
    )
    kernel.qcontent[(triton.cdiv(n * 24, 64),)](
        qup,
        weights.q_content_norm,
        query,
        n * 24,
        192,
        XBLOCK=64,
        R0_BLOCK=64,
        num_warps=16,
        enable_fp_fusion=True,
    )
    kernel.kcontent[(triton.cdiv(n * 24, 64),)](
        kvup,
        weights.k_content_norm,
        key,
        n * 24,
        192,
        scale_ptr=scales,
        KEY_STRIDE=448 if key_weight is None else 192,
        WRITE_KEY=key_weight is None,
        XBLOCK=64,
        R0_BLOCK=64,
        num_warps=16,
        enable_fp_fusion=True,
    )
    kernel.rope[(triton.cdiv(n * 24 * 64, 1024),)](
        qp,
        positions.contiguous(),
        inv_freq,
        kp,
        query[:, :, 192:],
        key[:, :, 192:],
        n * 24 * 64,
        attention_factor=factor,
        XBLOCK=1024,
        num_warps=4,
        enable_fp_fusion=True,
    )
    value = kvup.reshape(n, 24, 448)[:, :, 192:].contiguous() if key_weight is None else None
    if compact:
        record = torch.cat((latent, key[:, 0, 192:]), dim=-1).contiguous()
        return query, key, value, record, scales
    return query, key, value
