# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 fusion arithmetic for the NCP 4096-wide profile.

Reduction layout and BF16 materialization points are part of the reference contract. Keep them explicit across Triton
compiler versions.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .ncp.dispatch import FFN_DOWN_PROJ_BMM_GROUPS, FFN_DOWN_PROJ_BMM_MAX_ROWS
from .packed_linear import grouped_bmm_linear, packed_linear
from .packed_swiglu import gate_up_swiglu


@triton.jit
def _inv_rms_4096(sum_sq):
    return libdevice.rsqrt((sum_sq / 4096.0) + 9.999999974752427e-07)


@triton.jit
def post_norm(
    attn_ptr,
    residual_ptr,
    attn_scale_ptr,
    post_scale_ptr,
    sums_ptr,
    out_ptr,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Record attention sum-of-squares and RMSNorm ``residual +
    norm(attn)``."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row

    attn_ss = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        val = tl.load(attn_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        attn_ss = tl.where(mask, attn_ss + val * val, attn_ss)
    attn_sum = tl.sum(attn_ss, 1)[:, None]
    tl.store(sums_ptr + row, attn_sum, xmask)
    inv_attn = _inv_rms_4096(attn_sum)

    comb_ss = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        res = tl.load(residual_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        attn = tl.load(attn_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        a_scale = tl.load(attn_scale_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        combined = res + (attn * inv_attn) * a_scale
        comb_ss = tl.where(mask, comb_ss + combined * combined, comb_ss)
    inv_comb = _inv_rms_4096(tl.sum(comb_ss, 1)[:, None])

    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        res = tl.load(residual_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        attn = tl.load(attn_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        a_scale = tl.load(attn_scale_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        p_scale = tl.load(post_scale_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        combined = res + (attn * inv_attn) * a_scale
        tl.store(out_ptr + (row_off + r0), (combined * inv_comb) * p_scale, mask)


@triton.jit
def finish(
    attention,
    output,
    proj_ptr,
    residual_ptr,
    sums_ptr,
    attn_scale_ptr,
    mlp_scale_ptr,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Write ``(residual + norm(attention)) + norm(projected_mlp)`` in BF16."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row

    proj_ss = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        val = tl.load(proj_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        proj_ss = tl.where(mask, proj_ss + val * val, proj_ss)
    inv_proj = _inv_rms_4096(tl.sum(proj_ss, 1)[:, None])
    inv_attn = _inv_rms_4096(tl.load(sums_ptr + row, xmask, eviction_policy='evict_last'))

    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        res = tl.load(residual_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        attn = tl.load(attention + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        a_scale = tl.load(attn_scale_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        proj = tl.load(proj_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        m_scale = tl.load(mlp_scale_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        combined = res + (attn * inv_attn) * a_scale
        tl.store(output + (row_off + r0), combined + (proj * inv_proj) * m_scale, mask)


@triton.jit
def _input_rms(query, key, value, scale, output, rows, BLOCK: tl.constexpr, GROUPED: tl.constexpr):
    hidden = query
    if GROUPED:
        stream = tl.program_id(1)
        if stream == 1:
            hidden = key
        elif stream == 2:
            hidden = value
        output += stream * rows * 4096
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    partial = tl.full((BLOCK,), 0, tl.float32)
    for chunk in range(4096 // BLOCK):
        indices = chunk * BLOCK + lanes
        values = tl.load(hidden + row * 4096 + indices).to(tl.float32)
        partial += values * values
    inverse = libdevice.rsqrt(tl.sum(partial, 0) / 4096.0 + 1.e-6)
    for chunk in range(4096 // BLOCK):
        indices = chunk * BLOCK + lanes
        values = tl.load(hidden + row * 4096 + indices).to(tl.float32)
        gamma = tl.load(scale + indices).to(tl.float32)
        tl.store(output + row * 4096 + indices, values * inverse * gamma)


def _normalize_with_gain(hidden, gain, block):
    x = hidden.contiguous()
    output = torch.empty_like(x)
    if len(x):
        _input_rms[(len(x),)](x, x, x, gain, output, len(x), block, False, num_warps=16)
    return output


def input_rms(hidden, weight, block):
    return _normalize_with_gain(hidden, weight + 1.0, block)


def normalize_streams(streams, gain, block, *, grouped=True):
    if not grouped:
        return tuple(_normalize_with_gain(x, gain, block) for x in streams)
    rows = len(streams[0])
    inputs = tuple(x.contiguous() for x in streams)
    output = inputs[0].new_empty((len(inputs), rows, 4096))
    if rows:
        query, key = inputs[:2]
        value = inputs[2] if len(inputs) == 3 else query
        _input_rms[(rows, len(inputs))](query, key, value, gain, output, rows, block, True, num_warps=16)
    return output.unbind()


def _down_project(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Keep the BF16 down projection stable across changes in active row
    count."""
    rows = hidden.size(0)
    groups = FFN_DOWN_PROJ_BMM_GROUPS
    out_features = weight.shape[0]
    if not 0 < rows < FFN_DOWN_PROJ_BMM_MAX_ROWS or out_features % groups:
        return packed_linear(hidden, weight)
    # A single GEMM can select a different K reduction at these row counts.
    # Batch independent output-channel groups so each dot product spans the full K.
    return grouped_bmm_linear(hidden, weight, groups)


def residual_mlp(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block, prepared_scales=False):
    n = len(residual)
    attention = attention.contiguous()
    residual = residual.contiguous()
    sums = attention.new_empty(n, dtype=torch.float32)
    normalized = torch.empty_like(attention)
    if not prepared_scales:
        attention_scale = attention_scale + 1.0
        post_scale = post_scale + 1.0
        mlp_scale = mlp_scale + 1.0
    post_norm[(n,)](attention, residual, attention_scale, post_scale, sums, normalized, n, 4096,
                    XBLOCK=1, R0_BLOCK=1024, num_warps=8, enable_fp_fusion=True)
    activated = gate_up_swiglu(normalized, fc1)
    projected = _down_project(activated, fc2)
    output = torch.empty_like(attention)
    finish[(n,)](attention, output, projected, residual, sums, attention_scale, mlp_scale, n, 4096,
                 XBLOCK=1, R0_BLOCK=block, num_warps=16, enable_fp_fusion=True)
    return output
