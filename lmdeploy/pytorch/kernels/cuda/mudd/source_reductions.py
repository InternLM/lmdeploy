# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameterized BF16 MUDD fusion arithmetic for the NCP 4096-wide profile.

Reduction layout, left-to-right source accumulation, and BF16 materialization points are part of the reference contract
and must remain bit-exact across Triton compiler versions.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _inv_rms(sum_sq):
    return libdevice.rsqrt((sum_sq / 4096.0) + 9.999999974752427e-07)


@triton.jit
def _load_softmax_prob(
    scores_ptr,
    static_ptr,
    row_max,
    row_sum,
    row,
    row_mask,
    stream: tl.constexpr,
    src: tl.constexpr,
    NUM_SOURCES: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
):
    slot = stream * NUM_SOURCES + src
    score = tl.load(
        scores_ptr + (slot + (NUM_STREAMS * NUM_SOURCES) * row),
        row_mask,
        eviction_policy='evict_last',
    ).to(tl.float32)
    bias = tl.load(static_ptr + slot).to(tl.float32)
    return libdevice.exp((score + bias) - row_max) / row_sum


@triton.jit
def _mix_weighted_sources(
    n0,
    n1,
    n2,
    n3,
    n4,
    p0,
    p1,
    p2,
    p3,
    p4,
    NUM_SOURCES: tl.constexpr,
    ADD_ZERO_FIRST: tl.constexpr,
    FUSE_FIRST_TERM: tl.constexpr,
):
    """Accumulate normalized sources with explicit FMA contraction order.

    Matches the reference PTX contraction: ``fma(n0, p0, n1 * p1)`` for
    four-stream Self-MUDD and ``fma(n1, p1, n0 * p0 [+ 0.0])`` for
    single-stream Self-MUDD and Cross-MUDD.
    """
    if FUSE_FIRST_TERM:
        acc = tl.fma(n0, p0, n1 * p1)
    else:
        first = n0 * p0
        if ADD_ZERO_FIRST:
            first = first + 0.0
        acc = tl.fma(n1, p1, first)
    acc = tl.fma(n2, p2, acc)
    if NUM_SOURCES >= 4:
        acc = tl.fma(n3, p3, acc)
    if NUM_SOURCES >= 5:
        acc = tl.fma(n4, p4, acc)
    return acc


@triton.jit
def padded_gelu(
    in_ptr,
    out_ptr,
    numel,
    WIDTH: tl.constexpr,
    PADDED_WIDTH: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """Apply exact erf GELU while stripping row alignment padding."""
    offset = tl.program_id(0).to(tl.int64) * XBLOCK
    idx = offset + tl.arange(0, XBLOCK).to(tl.int64)
    mask = idx < numel
    col = idx % WIDTH
    row = idx // WIDTH
    val = tl.load(in_ptr + (col + PADDED_WIDTH * row), mask).to(tl.float32)
    out = (val * 0.5) * (libdevice.erf(val * 0.7071067811865476) + 1.0)
    tl.store(out_ptr + idx, out, mask)


@triton.jit
def softmax_stats(
    scores_ptr,
    static_ptr,
    max_ptr,
    sum_ptr,
    numel,
    NUM_SOURCES: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """Compute per-(row, stream) softmax max and exp-sum in source order."""
    offset = tl.program_id(0).to(tl.int64) * XBLOCK
    idx = offset + tl.arange(0, XBLOCK).to(tl.int64)
    mask = idx < numel
    stream = idx % 4

    l0 = tl.load(scores_ptr + NUM_SOURCES * idx, mask, eviction_policy='evict_last').to(tl.float32) + tl.load(
        static_ptr + NUM_SOURCES * stream, mask, eviction_policy='evict_last'
    ).to(tl.float32)
    l1 = tl.load(scores_ptr + (1 + NUM_SOURCES * idx), mask, eviction_policy='evict_last').to(tl.float32) + tl.load(
        static_ptr + (1 + NUM_SOURCES * stream), mask, eviction_policy='evict_last'
    ).to(tl.float32)
    l2 = tl.load(scores_ptr + (2 + NUM_SOURCES * idx), mask, eviction_policy='evict_last').to(tl.float32) + tl.load(
        static_ptr + (2 + NUM_SOURCES * stream), mask, eviction_policy='evict_last'
    ).to(tl.float32)
    row_max = tl.maximum(tl.maximum(l0, l1), l2)
    if NUM_SOURCES >= 4:
        l3 = tl.load(scores_ptr + (3 + NUM_SOURCES * idx), mask, eviction_policy='evict_last').to(tl.float32) + tl.load(
            static_ptr + (3 + NUM_SOURCES * stream), mask, eviction_policy='evict_last'
        ).to(tl.float32)
        row_max = tl.maximum(row_max, l3)
    if NUM_SOURCES >= 5:
        l4 = tl.load(scores_ptr + (4 + NUM_SOURCES * idx), mask, eviction_policy='evict_last').to(tl.float32) + tl.load(
            static_ptr + (4 + NUM_SOURCES * stream), mask, eviction_policy='evict_last'
        ).to(tl.float32)
        row_max = tl.maximum(row_max, l4)

    total = (libdevice.exp(l0 - row_max) + libdevice.exp(l1 - row_max)) + libdevice.exp(l2 - row_max)
    if NUM_SOURCES >= 4:
        total = total + libdevice.exp(l3 - row_max)
    if NUM_SOURCES >= 5:
        total = total + libdevice.exp(l4 - row_max)

    tl.store(max_ptr + idx, row_max, mask)
    tl.store(sum_ptr + idx, total, mask)


@triton.jit
def self_source_mix(
    x_ptr,
    sums_ptr,
    sw_ptr,
    scores_ptr,
    static_ptr,
    mx_ptr,
    tot_ptr,
    pw_ptr,
    scratch_ptr,
    out_ptr,
    h0_ptr,
    h1_ptr,
    h2_ptr,
    h3_ptr,
    xnumel,
    NUM_SOURCES: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Normalize, mix, post-normalize, and add residual for Self-MUDD rows.

    Supports ``NUM_SOURCES`` in ``(3, 4, 5)`` and ``NUM_STREAMS`` in ``(1, 4)``.
    For ``(S=4, R=4)``, callers pass ``out_ptr`` as ``scratch_ptr`` so the mixed
    sums round through BF16 before post-norm while preserving FP32 output RMS.
    """
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row
    stream_stride = (tl.zeros((), dtype=tl.int64) + xnumel) * 4096

    # Inline softmax stats for single-stream final projection (R == 1).
    if NUM_STREAMS == 1:
        l0 = tl.load(scores_ptr + NUM_SOURCES * row, xmask, eviction_policy='evict_last').to(tl.float32) + tl.load(
            static_ptr + 0
        ).to(tl.float32)
        l1 = tl.load(scores_ptr + (1 + NUM_SOURCES * row), xmask, eviction_policy='evict_last').to(
            tl.float32
        ) + tl.load(
            static_ptr + 1
        ).to(tl.float32)
        l2 = tl.load(scores_ptr + (2 + NUM_SOURCES * row), xmask, eviction_policy='evict_last').to(
            tl.float32
        ) + tl.load(
            static_ptr + 2
        ).to(tl.float32)
        mx0 = tl.maximum(tl.maximum(l0, l1), l2)
        if NUM_SOURCES >= 4:
            l3 = tl.load(scores_ptr + (3 + NUM_SOURCES * row), xmask, eviction_policy='evict_last').to(
                tl.float32
            ) + tl.load(static_ptr + 3).to(tl.float32)
            mx0 = tl.maximum(mx0, l3)
        if NUM_SOURCES >= 5:
            l4 = tl.load(scores_ptr + (4 + NUM_SOURCES * row), xmask, eviction_policy='evict_last').to(
                tl.float32
            ) + tl.load(static_ptr + 4).to(tl.float32)
            mx0 = tl.maximum(mx0, l4)
        tot0 = (libdevice.exp(l0 - mx0) + libdevice.exp(l1 - mx0)) + libdevice.exp(l2 - mx0)
        if NUM_SOURCES >= 4:
            tot0 = tot0 + libdevice.exp(l3 - mx0)
        if NUM_SOURCES >= 5:
            tot0 = tot0 + libdevice.exp(l4 - mx0)
    else:
        mx0 = tl.load(mx_ptr + (4 * row), xmask, eviction_policy='evict_last')
        tot0 = tl.load(tot_ptr + (4 * row), xmask, eviction_policy='evict_last')
        mx1 = tl.load(mx_ptr + (1 + 4 * row), xmask, eviction_policy='evict_last')
        tot1 = tl.load(tot_ptr + (1 + 4 * row), xmask, eviction_policy='evict_last')
        mx2 = tl.load(mx_ptr + (2 + 4 * row), xmask, eviction_policy='evict_last')
        tot2 = tl.load(tot_ptr + (2 + 4 * row), xmask, eviction_policy='evict_last')
        mx3 = tl.load(mx_ptr + (3 + 4 * row), xmask, eviction_policy='evict_last')
        tot3 = tl.load(tot_ptr + (3 + 4 * row), xmask, eviction_policy='evict_last')

    # History source sum-of-squares reductions.
    ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    ss1 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    if NUM_SOURCES >= 4:
        ss2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    if NUM_SOURCES >= 5:
        ss3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        v0 = tl.load(h0_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        ss0 = tl.where(mask, ss0 + v0 * v0, ss0)
        v1 = tl.load(h1_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        ss1 = tl.where(mask, ss1 + v1 * v1, ss1)
        if NUM_SOURCES >= 4:
            v2 = tl.load(h2_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            ss2 = tl.where(mask, ss2 + v2 * v2, ss2)
        if NUM_SOURCES >= 5:
            v3 = tl.load(h3_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            ss3 = tl.where(mask, ss3 + v3 * v3, ss3)

    inv0 = _inv_rms(tl.sum(ss0, 1)[:, None])
    inv1 = _inv_rms(tl.sum(ss1, 1)[:, None])
    if NUM_SOURCES >= 4:
        inv2 = _inv_rms(tl.sum(ss2, 1)[:, None])
    if NUM_SOURCES >= 5:
        inv3 = _inv_rms(tl.sum(ss3, 1)[:, None])
    inv_x = _inv_rms(tl.load(sums_ptr + row, xmask, eviction_policy='evict_last'))

    # Hoisted softmax probabilities per (stream, source).
    p00 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 0, NUM_SOURCES, NUM_STREAMS)
    p01 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 1, NUM_SOURCES, NUM_STREAMS)
    p02 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 2, NUM_SOURCES, NUM_STREAMS)
    p03 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 3, NUM_SOURCES, NUM_STREAMS)
        if NUM_SOURCES >= 4 else 0.0
    )
    p04 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 4, NUM_SOURCES, NUM_STREAMS)
        if NUM_SOURCES >= 5 else 0.0
    )
    if NUM_STREAMS == 4:
        p10 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 0, NUM_SOURCES, NUM_STREAMS)
        p11 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 1, NUM_SOURCES, NUM_STREAMS)
        p12 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 2, NUM_SOURCES, NUM_STREAMS)
        p13 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 3, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 4 else 0.0
        )
        p14 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 4, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 5 else 0.0
        )
        p20 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 0, NUM_SOURCES, NUM_STREAMS)
        p21 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 1, NUM_SOURCES, NUM_STREAMS)
        p22 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 2, NUM_SOURCES, NUM_STREAMS)
        p23 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 3, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 4 else 0.0
        )
        p24 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 4, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 5 else 0.0
        )
        p30 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 0, NUM_SOURCES, NUM_STREAMS)
        p31 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 1, NUM_SOURCES, NUM_STREAMS)
        p32 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 2, NUM_SOURCES, NUM_STREAMS)
        p33 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 3, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 4 else 0.0
        )
        p34 = (
            _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 4, NUM_SOURCES, NUM_STREAMS)
            if NUM_SOURCES >= 5 else 0.0
        )

    # Weighted mix pass + output sum-of-squares accumulation (always from FP32 mixed value).
    out_ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    if NUM_STREAMS == 4:
        out_ss1 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        out_ss2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        out_ss3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)

    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        sw = tl.load(sw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        n0 = (
            tl.load(h0_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv0
        ) * sw
        n1 = (
            tl.load(h1_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv1
        ) * sw
        nx = (
            tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32) * inv_x
        ) * sw
        if NUM_SOURCES == 3:
            s2, s3, s4 = nx, 0.0, 0.0
        elif NUM_SOURCES == 4:
            s2 = (
                tl.load(h2_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv2
            ) * sw
            s3, s4 = nx, 0.0
        else:
            s2 = (
                tl.load(h2_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv2
            ) * sw
            s3 = (
                tl.load(h3_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv3
            ) * sw
            s4 = nx

        m0 = _mix_weighted_sources(
            n0, n1, s2, s3, s4, p00, p01, p02, p03, p04, NUM_SOURCES, False, NUM_STREAMS == 4
        )
        out_ss0 = tl.where(mask, out_ss0 + m0 * m0, out_ss0)
        tl.store(scratch_ptr + (row_off + r0), m0, mask)
        if NUM_STREAMS == 4:
            m1 = _mix_weighted_sources(n0, n1, s2, s3, s4, p10, p11, p12, p13, p14, NUM_SOURCES, False, True)
            m2 = _mix_weighted_sources(n0, n1, s2, s3, s4, p20, p21, p22, p23, p24, NUM_SOURCES, False, True)
            m3 = _mix_weighted_sources(n0, n1, s2, s3, s4, p30, p31, p32, p33, p34, NUM_SOURCES, False, True)
            out_ss1 = tl.where(mask, out_ss1 + m1 * m1, out_ss1)
            out_ss2 = tl.where(mask, out_ss2 + m2 * m2, out_ss2)
            out_ss3 = tl.where(mask, out_ss3 + m3 * m3, out_ss3)
            tl.store(scratch_ptr + (stream_stride + row_off + r0), m1, mask)
            tl.store(scratch_ptr + (2 * stream_stride + row_off + r0), m2, mask)
            tl.store(scratch_ptr + (3 * stream_stride + row_off + r0), m3, mask)

    out_inv0 = _inv_rms(tl.sum(out_ss0, 1)[:, None])
    if NUM_STREAMS == 4:
        out_inv1 = _inv_rms(tl.sum(out_ss1, 1)[:, None])
        out_inv2 = _inv_rms(tl.sum(out_ss2, 1)[:, None])
        out_inv3 = _inv_rms(tl.sum(out_ss3, 1)[:, None])

    # Post-norm + residual writeback.
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        vx = tl.load(x_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        m0 = tl.load(scratch_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        pw0 = tl.load(pw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tl.store(out_ptr + (row_off + r0), vx + (m0 * out_inv0) * pw0, mask)
        if NUM_STREAMS == 4:
            m1 = tl.load(scratch_ptr + (stream_stride + row_off + r0), mask, eviction_policy='evict_first',
                         other=0.0).to(tl.float32)
            pw1 = tl.load(pw_ptr + (4096 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            m2 = tl.load(scratch_ptr + (2 * stream_stride + row_off + r0), mask, eviction_policy='evict_first',
                         other=0.0).to(tl.float32)
            pw2 = tl.load(pw_ptr + (8192 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            m3 = tl.load(scratch_ptr + (3 * stream_stride + row_off + r0), mask, eviction_policy='evict_first',
                         other=0.0).to(tl.float32)
            pw3 = tl.load(pw_ptr + (12288 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tl.store(out_ptr + (stream_stride + row_off + r0), vx + (m1 * out_inv1) * pw1, mask)
            tl.store(out_ptr + (2 * stream_stride + row_off + r0), vx + (m2 * out_inv2) * pw2, mask)
            tl.store(out_ptr + (3 * stream_stride + row_off + r0), vx + (m3 * out_inv3) * pw3, mask)
