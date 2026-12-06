# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameterized BF16 two-source Self-MUDD kernels for the 4096-wide profile.

Reduction layout and BF16 probability materialization points are part of the reference contract. Keep them explicit
across Triton compiler versions.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..source_reductions import _inv_rms


@triton.jit
def self2_norm(
    x_ptr,
    gain_ptr,
    sums_ptr,
    out_ptr,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Record FP32 row sum-of-squares and write RMS-normalized 4096-wide
    rows."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row

    acc = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        val = tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        acc = tl.where(mask, acc + val * val, acc)
    sum_sq = tl.sum(acc, 1)[:, None]
    tl.store(sums_ptr + row, sum_sq, xmask)

    inv_rms = _inv_rms(sum_sq)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        val = tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        gain = tl.load(gain_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tl.store(out_ptr + (row_off + r0), (val * inv_rms) * gain, mask)


@triton.jit
def self2_prob(scores_ptr, bias_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    """Compute pairwise two-source softmax probabilities stored in BF16."""
    idx = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK).to(tl.int64)
    xmask = idx < xnumel
    bias_slot = idx % 8
    pair = idx // 2
    bias_pair = pair % 4

    logit = tl.load(scores_ptr + idx, xmask).to(tl.float32) + tl.load(
        bias_ptr + bias_slot, xmask, eviction_policy='evict_last'
    ).to(tl.float32)
    lhs = tl.load(scores_ptr + (2 * pair), xmask, eviction_policy='evict_last').to(tl.float32) + tl.load(
        bias_ptr + (2 * bias_pair), xmask, eviction_policy='evict_last'
    ).to(tl.float32)
    rhs = tl.load(scores_ptr + (1 + 2 * pair), xmask, eviction_policy='evict_last').to(tl.float32) + tl.load(
        bias_ptr + (1 + 2 * bias_pair), xmask, eviction_policy='evict_last'
    ).to(tl.float32)
    row_max = tl.maximum(lhs, rhs)
    prob = libdevice.exp(logit - row_max) / (libdevice.exp(lhs - row_max) + libdevice.exp(rhs - row_max))
    tl.store(out_ptr + idx, prob, xmask)


@triton.jit
def self2_mix(
    h0_ptr,
    sw_ptr,
    probs_ptr,
    x_ptr,
    sums_ptr,
    pw_ptr,
    scratch_ptr,
    out_ptr,
    xnumel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Mix history and current 4096-wide rows with BF16-rounded
    probabilities."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row
    stream_stride = (tl.zeros((), dtype=tl.int64) + xnumel) * 4096

    ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        val = tl.load(h0_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        ss0 = tl.where(mask, ss0 + val * val, ss0)
    inv0 = _inv_rms(tl.sum(ss0, 1)[:, None])
    inv_x = _inv_rms(tl.load(sums_ptr + row, xmask, eviction_policy='evict_last'))

    p00 = tl.load(probs_ptr + (8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p01 = tl.load(probs_ptr + (1 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p10 = tl.load(probs_ptr + (2 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p11 = tl.load(probs_ptr + (3 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p20 = tl.load(probs_ptr + (4 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p21 = tl.load(probs_ptr + (5 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p30 = tl.load(probs_ptr + (6 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)
    p31 = tl.load(probs_ptr + (7 + 8 * row), xmask, eviction_policy='evict_last').to(tl.float32)

    out_ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    out_ss1 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    out_ss2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    out_ss3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    # Reference Inductor PTX contracts fma(nx, p1, n0 * p0) on even lanes and
    # fma(n0, p0, nx * p1) on odd lanes from v2.b32 unpacking (constant per lane
    # because R0_BLOCK is even).
    is_even = (r0_base & 1) == 0
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        sw = tl.load(sw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        n0 = (
            tl.load(h0_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv0
        ) * sw
        nx = (
            tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32) * inv_x
        ) * sw
        m0 = tl.where(is_even, tl.fma(nx, p01, n0 * p00), tl.fma(n0, p00, nx * p01))
        m1 = tl.where(is_even, tl.fma(nx, p11, n0 * p10), tl.fma(n0, p10, nx * p11))
        m2 = tl.where(is_even, tl.fma(nx, p21, n0 * p20), tl.fma(n0, p20, nx * p21))
        m3 = tl.where(is_even, tl.fma(nx, p31, n0 * p30), tl.fma(n0, p30, nx * p31))
        out_ss0 = tl.where(mask, out_ss0 + m0 * m0, out_ss0)
        out_ss1 = tl.where(mask, out_ss1 + m1 * m1, out_ss1)
        out_ss2 = tl.where(mask, out_ss2 + m2 * m2, out_ss2)
        out_ss3 = tl.where(mask, out_ss3 + m3 * m3, out_ss3)
        tl.store(scratch_ptr + (row_off + r0), m0, mask)
        tl.store(scratch_ptr + (stream_stride + row_off + r0), m1, mask)
        tl.store(scratch_ptr + (2 * stream_stride + row_off + r0), m2, mask)
        tl.store(scratch_ptr + (3 * stream_stride + row_off + r0), m3, mask)

    out_inv0 = _inv_rms(tl.sum(out_ss0, 1)[:, None])
    out_inv1 = _inv_rms(tl.sum(out_ss1, 1)[:, None])
    out_inv2 = _inv_rms(tl.sum(out_ss2, 1)[:, None])
    out_inv3 = _inv_rms(tl.sum(out_ss3, 1)[:, None])

    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        vx = tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        m0 = tl.load(scratch_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0)
        pw0 = tl.load(pw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        m1 = tl.load(scratch_ptr + (stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0)
        pw1 = tl.load(pw_ptr + (4096 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        m2 = tl.load(scratch_ptr + (2 * stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0)
        pw2 = tl.load(pw_ptr + (8192 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        m3 = tl.load(scratch_ptr + (3 * stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0)
        pw3 = tl.load(pw_ptr + (12288 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tl.store(out_ptr + (row_off + r0), vx + (m0 * out_inv0) * pw0, mask)
        tl.store(out_ptr + (stream_stride + row_off + r0), vx + (m1 * out_inv1) * pw1, mask)
        tl.store(out_ptr + (2 * stream_stride + row_off + r0), vx + (m2 * out_inv2) * pw2, mask)
        tl.store(out_ptr + (3 * stream_stride + row_off + r0), vx + (m3 * out_inv3) * pw3, mask)
