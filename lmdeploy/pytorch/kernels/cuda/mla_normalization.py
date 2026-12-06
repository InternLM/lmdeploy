# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameterized BF16 MLA normalization and rotary kernels.

Reduction layout and BF16 materialization points are part of the reference contract. Keep them explicit across Triton
compiler versions.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _inv_rms(sum_sq, dim: tl.constexpr):
    return libdevice.rsqrt((sum_sq / dim) + 9.999999974752427e-07)


@triton.jit
def _tiled_sum_sq(
    ptr,
    row_off,
    xmask,
    r0_base,
    DIM: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    acc = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, DIM, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < DIM) & xmask
        val = tl.load(ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        acc = tl.where(mask, acc + val * val, acc)
    return tl.sum(acc, 1)[:, None]


@triton.jit
def _deinterleave_pos_norm(
    x_ptr,
    weight_ptr,
    out_ptr,
    xnumel,
    ROW_STRIDE: tl.constexpr,
    COL_OFFSET: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """RMSNorm 64 positional channels and split even/odd pairs into halves."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    col = tl.arange(0, 64)[None, :].to(tl.int64)
    base = COL_OFFSET + ROW_STRIDE * row

    raw = tl.load(x_ptr + (base + col), xmask, other=0.0).to(tl.float32)
    inv_rms = _inv_rms(tl.sum(tl.where(xmask, raw * raw, 0.0), 1)[:, None], 64.0)

    is_even = col < 32
    even_col = 2 * col
    odd_col = 1 + 2 * (col - 32)
    even_val = (
        tl.load(x_ptr + (base + even_col), is_even & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        * inv_rms
    ) * tl.load(
        weight_ptr + tl.broadcast_to(even_col, [XBLOCK, 64]), is_even & xmask, eviction_policy='evict_last', other=0.0
    ).to(tl.float32)
    odd_val = (
        tl.load(x_ptr + (base + odd_col), (~is_even) & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        * inv_rms
    ) * tl.load(
        weight_ptr + tl.broadcast_to(odd_col, [XBLOCK, 64]), (~is_even) & xmask, eviction_policy='evict_last', other=0.0
    ).to(tl.float32)
    tl.store(out_ptr + (col + 64 * row), tl.where(is_even, even_val, odd_val), xmask)


@triton.jit
def _rotate_half(ptr, base_off, col, xmask):
    is_first = col < 32
    hi = -tl.load(ptr + (32 + base_off + col), is_first & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    lo = tl.load(ptr + (base_off + (col - 32)), (~is_first) & xmask, eviction_policy='evict_last', other=0.0).to(
        tl.float32
    )
    return tl.where(is_first, hi, lo)


@triton.jit
def kvnorm(x_ptr, weight_ptr, out_ptr, xnumel, r0_numel, XBLOCK: tl.constexpr):
    """RMSNorm the 512-wide latent prefix of packed 576-wide KV projections."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    col = tl.arange(0, 512)[None, :].to(tl.int64)
    val = tl.load(x_ptr + (col + 576 * row), xmask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + col, None, eviction_policy='evict_last').to(tl.float32)
    inv_rms = _inv_rms(tl.sum(tl.where(xmask, val * val, 0.0), 1)[:, None], 512.0)
    tl.store(out_ptr + (col + 512 * row), (val * inv_rms) * weight, xmask)


@triton.jit
def qnorm(x_ptr, weight_ptr, xnumel, r0_numel, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
    """In-place RMSNorm over 1536-wide Q down-projections."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 1536 * row
    inv_rms = _inv_rms(_tiled_sum_sq(x_ptr, row_off, xmask, r0_base, 1536, XBLOCK, R0_BLOCK), 1536.0)
    for r0_offset in range(0, 1536, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 1536
        mask = r0_mask & xmask
        val = tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tl.store(x_ptr + (row_off + r0), (val * inv_rms) * weight, mask)


@triton.jit
def qpos(x_ptr, weight_ptr, out_ptr, xnumel, r0_numel, XBLOCK: tl.constexpr):
    """RMSNorm and deinterleave Q positional channels ``[192:256]``."""
    _deinterleave_pos_norm(x_ptr, weight_ptr, out_ptr, xnumel, 256, 192, XBLOCK)


@triton.jit
def kpos(x_ptr, weight_ptr, out_ptr, xnumel, r0_numel, XBLOCK: tl.constexpr):
    """RMSNorm and deinterleave K positional channels ``[512:576]``."""
    _deinterleave_pos_norm(x_ptr, weight_ptr, out_ptr, xnumel, 576, 512, XBLOCK)


@triton.jit
def qcontent(
    x_ptr,
    weight_ptr,
    out_ptr,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    gain=None,
):
    """RMSNorm 192-wide Q content heads, optionally folding BF16 K gain."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    in_off = 256 * row
    inv_rms = _inv_rms(_tiled_sum_sq(x_ptr, in_off, xmask, r0_base, 192, XBLOCK, R0_BLOCK), 192.0)
    for r0_offset in range(0, 192, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 192
        mask = r0_mask & xmask
        val = tl.load(x_ptr + (in_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        normed = (val * inv_rms) * weight
        if gain is not None:
            # Absorption multiplies the BF16-rounded normalized Q by the BF16 K gain.
            adjusted = normed.to(tl.bfloat16).to(tl.float32) * tl.load(gain + r0, r0_mask, 0.0).to(tl.float32)
            tl.store(out_ptr + (192 * row + r0), adjusted, mask)
        else:
            tl.store(out_ptr + (in_off + r0), normed, mask)


@triton.jit
def rope(
    q_ptr,
    positions_ptr,
    inv_freq_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    xnumel,
    attention_factor: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """Apply scaled rotary embedding to deinterleaved 64-wide Q and K heads."""
    idx = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK).to(tl.int64)
    xmask = idx < xnumel
    token = idx // 1536
    head = idx // 64
    col = idx % 64

    q_val = tl.load(q_ptr + idx, xmask).to(tl.float32)
    pos = tl.load(positions_ptr + token, xmask, eviction_policy='evict_last').to(tl.float32)
    freq = tl.load(inv_freq_ptr + (idx % 32), xmask, eviction_policy='evict_last')
    k_val = tl.load(k_ptr + (col + 64 * token), xmask, eviction_policy='evict_last').to(tl.float32)

    angle = pos * freq
    cos_val = tl.cos(angle)
    sin_val = tl.sin(angle)
    q_rot = _rotate_half(q_ptr, 64 * head, col, xmask)
    k_rot = _rotate_half(k_ptr, 64 * token, col, xmask)

    q_out = (q_val * cos_val + q_rot * sin_val) * attention_factor
    k_out = (k_val * cos_val + k_rot * sin_val) * attention_factor
    tl.store(q_out_ptr + (col + 256 * head), q_out, xmask)
    tl.store(k_out_ptr + (col + 256 * head), k_out, xmask)


@triton.jit
def kcontent(
    x_ptr,
    weight_ptr,
    out_ptr,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    scale_ptr=None,
    KEY_STRIDE: tl.constexpr = 448,
    WRITE_KEY: tl.constexpr = True,
    table=None,
    totals=None,
    table_stride: tl.constexpr = 0,
    page_size: tl.constexpr = 0,
):
    """RMSNorm 192-wide K content heads with optional paged inverse-RMS
    write."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    in_off = KEY_STRIDE * row
    inv_rms = _inv_rms(_tiled_sum_sq(x_ptr, in_off, xmask, r0_base, 192, XBLOCK, R0_BLOCK), 192.0)

    if scale_ptr is not None:
        head = tl.reshape(row, (XBLOCK,))
        valid = tl.reshape(xmask, (XBLOCK,))
        if table is not None:
            seq = head // 24
            length = tl.load(totals + seq, valid, 0)
            valid = valid & (length > 0)
            pos = tl.maximum(length - 1, 0)
            page = tl.load(table + seq * table_stride + pos // page_size, valid, 0).to(tl.int64)
            head = (page * page_size + pos % page_size) * 24 + head % 24
        tl.store(scale_ptr + head, tl.reshape(inv_rms, (XBLOCK,)), valid)

    if WRITE_KEY:
        out_off = 256 * row
        for r0_offset in range(0, 192, R0_BLOCK):
            r0 = r0_offset + r0_base
            r0_mask = r0 < 192
            mask = r0_mask & xmask
            val = tl.load(x_ptr + (in_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tl.store(out_ptr + (out_off + r0), (val * inv_rms) * weight, mask)
