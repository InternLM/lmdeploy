# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameterized BF16 Cross-MUDD fusion kernels for the NCP 4096-wide profile.

Reduction layout, block order, and left-to-right source accumulation are part of the reference contract and must remain
bit-exact across Triton compiler versions.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..source_reductions import _inv_rms, _load_softmax_prob, _mix_weighted_sources


@triton.jit
def cross_norm(x_ptr, inv_rms_ptr, gain_ptr, out_ptr, numel, XBLOCK: tl.constexpr):
    """Scale each 4096-wide row by its precomputed inverse RMS and gain."""
    offset = tl.program_id(0).to(tl.int64) * XBLOCK
    idx = offset + tl.arange(0, XBLOCK).to(tl.int64)
    mask = idx < numel
    row = idx // 4096
    col = idx % 4096
    val = tl.load(x_ptr + idx, mask).to(tl.float32)
    inv_rms = tl.load(inv_rms_ptr + row, mask, eviction_policy='evict_last').to(tl.float32)
    gain = tl.load(gain_ptr + col, mask, eviction_policy='evict_last').to(tl.float32)
    tl.store(out_ptr + idx, (val * inv_rms) * gain, mask)


@triton.jit
def _sum_sq_swapped_01(
    ptr,
    row_off,
    xmask,
    r0_base,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """Reduce FP32 row sum-of-squares in block order (1, 0, 2, 3, ...) via
    FMA."""
    acc = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, 4096 // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        val = tl.load(ptr + (row_off + r0), mask, eviction_policy='evict_last', other=0.0)
        acc = tl.where(mask, tl.fma(val, val, acc), acc)
    return tl.sum(acc, 1)[:, None]


@triton.jit
def _gated_post_norm_stream(
    stream_ptr,
    scratch_ptr,
    pw_ptr,
    out_ptr,
    gate_val,
    inv_rms,
    row_off,
    xmask,
    r0_base,
    R0_BLOCK: tl.constexpr,
):
    scale = libdevice.tanh(gate_val)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        base = tl.load(stream_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        mixed = tl.load(scratch_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0)
        pw = tl.load(pw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tl.store(out_ptr + (row_off + r0), base + scale * ((mixed * inv_rms) * pw), mask)


@triton.jit
def cross_source_mix(
    ss_ptr,
    scores_ptr,
    static_ptr,
    mx_ptr,
    tot_ptr,
    gate_ptr,
    pw_ptr,
    scratch_ptr,
    out_ptr,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    st0_ptr,
    st1_ptr,
    st2_ptr,
    st3_ptr,
    xnumel,
    NUM_SOURCES: tl.constexpr,
    SHARED_STREAM: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    source_rows=None,
):
    """Normalize source bank, mix 4 streams, post-normalize, and apply gated
    residual.

    Supports ``NUM_SOURCES`` in ``(3, 5)``, optional ``source_rows`` indirection,
    and ``SHARED_STREAM=True`` when all four residual streams alias ``st0_ptr``.
    """
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = row < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    row_off = 4096 * row
    src_row = (
        row
        if source_rows is None else tl.load(
            source_rows + row, xmask, eviction_policy='evict_last', other=0
        ).to(tl.int64)
    )
    src_off = 4096 * src_row
    stream_stride = (tl.zeros((), dtype=tl.int64) + xnumel) * 4096

    # Bank source sum-of-squares reductions.
    ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    ss1 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    ss2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    if NUM_SOURCES == 5:
        ss3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        ss4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        mask = (r0 < 4096) & xmask
        v0 = tl.load(b0_ptr + (src_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        v1 = tl.load(b1_ptr + (src_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        v2 = tl.load(b2_ptr + (src_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        ss0 = tl.where(mask, ss0 + v0 * v0, ss0)
        ss1 = tl.where(mask, ss1 + v1 * v1, ss1)
        ss2 = tl.where(mask, ss2 + v2 * v2, ss2)
        if NUM_SOURCES == 5:
            v3 = tl.load(b3_ptr + (src_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            v4 = tl.load(b4_ptr + (src_off + r0), mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            ss3 = tl.where(mask, ss3 + v3 * v3, ss3)
            ss4 = tl.where(mask, ss4 + v4 * v4, ss4)

    inv0 = _inv_rms(tl.sum(ss0, 1)[:, None])
    inv1 = _inv_rms(tl.sum(ss1, 1)[:, None])
    inv2 = _inv_rms(tl.sum(ss2, 1)[:, None])
    if NUM_SOURCES == 5:
        inv3 = _inv_rms(tl.sum(ss3, 1)[:, None])
        inv4 = _inv_rms(tl.sum(ss4, 1)[:, None])

    mx0 = tl.load(mx_ptr + (4 * row), xmask, eviction_policy='evict_last')
    tot0 = tl.load(tot_ptr + (4 * row), xmask, eviction_policy='evict_last')
    mx1 = tl.load(mx_ptr + (1 + 4 * row), xmask, eviction_policy='evict_last')
    tot1 = tl.load(tot_ptr + (1 + 4 * row), xmask, eviction_policy='evict_last')
    mx2 = tl.load(mx_ptr + (2 + 4 * row), xmask, eviction_policy='evict_last')
    tot2 = tl.load(tot_ptr + (2 + 4 * row), xmask, eviction_policy='evict_last')
    mx3 = tl.load(mx_ptr + (3 + 4 * row), xmask, eviction_policy='evict_last')
    tot3 = tl.load(tot_ptr + (3 + 4 * row), xmask, eviction_policy='evict_last')

    p00 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 0, NUM_SOURCES, 4)
    p01 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 1, NUM_SOURCES, 4)
    p02 = _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 2, NUM_SOURCES, 4)
    p03 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 3, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p04 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx0, tot0, row, xmask, 0, 4, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p10 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 0, NUM_SOURCES, 4)
    p11 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 1, NUM_SOURCES, 4)
    p12 = _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 2, NUM_SOURCES, 4)
    p13 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 3, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p14 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx1, tot1, row, xmask, 1, 4, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p20 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 0, NUM_SOURCES, 4)
    p21 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 1, NUM_SOURCES, 4)
    p22 = _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 2, NUM_SOURCES, 4)
    p23 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 3, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p24 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx2, tot2, row, xmask, 2, 4, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p30 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 0, NUM_SOURCES, 4)
    p31 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 1, NUM_SOURCES, 4)
    p32 = _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 2, NUM_SOURCES, 4)
    p33 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 3, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )
    p34 = (
        _load_softmax_prob(scores_ptr, static_ptr, mx3, tot3, row, xmask, 3, 4, NUM_SOURCES, 4)
        if NUM_SOURCES == 5 else 0.0
    )

    # Weighted mix pass (preserving "+ 0.0" on the first source for -0.0 sign parity).
    out_ss0 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    if SHARED_STREAM:
        out_ss1 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        out_ss2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        out_ss3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)

    for r0_offset in range(0, 4096, R0_BLOCK):
        r0 = r0_offset + r0_base
        r0_mask = r0 < 4096
        mask = r0_mask & xmask
        sg = tl.load(ss_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        n0 = (
            tl.load(b0_ptr + (src_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv0
        ) * sg
        n1 = (
            tl.load(b1_ptr + (src_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv1
        ) * sg
        n2 = (
            tl.load(b2_ptr + (src_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv2
        ) * sg
        if NUM_SOURCES == 5:
            n3 = (
                tl.load(b3_ptr + (src_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv3
            ) * sg
            n4 = (
                tl.load(b4_ptr + (src_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32) * inv4
            ) * sg
        else:
            n3, n4 = 0.0, 0.0

        m0 = _mix_weighted_sources(n0, n1, n2, n3, n4, p00, p01, p02, p03, p04, NUM_SOURCES, True, False)
        m1 = _mix_weighted_sources(n0, n1, n2, n3, n4, p10, p11, p12, p13, p14, NUM_SOURCES, True, False)
        m2 = _mix_weighted_sources(n0, n1, n2, n3, n4, p20, p21, p22, p23, p24, NUM_SOURCES, True, False)
        m3 = _mix_weighted_sources(n0, n1, n2, n3, n4, p30, p31, p32, p33, p34, NUM_SOURCES, True, False)
        out_ss0 = tl.where(mask, out_ss0 + m0 * m0, out_ss0)
        if SHARED_STREAM:
            out_ss1 = tl.where(mask, out_ss1 + m1 * m1, out_ss1)
            out_ss2 = tl.where(mask, out_ss2 + m2 * m2, out_ss2)
            out_ss3 = tl.where(mask, out_ss3 + m3 * m3, out_ss3)
        tl.store(scratch_ptr + (row_off + r0), m0, mask)
        tl.store(scratch_ptr + (stream_stride + row_off + r0), m1, mask)
        tl.store(scratch_ptr + (2 * stream_stride + row_off + r0), m2, mask)
        tl.store(scratch_ptr + (3 * stream_stride + row_off + r0), m3, mask)

    out_inv0 = _inv_rms(tl.sum(out_ss0, 1)[:, None])
    g0 = tl.load(gate_ptr + 0).to(tl.float32)
    g1 = tl.load(gate_ptr + 1).to(tl.float32)
    g2 = tl.load(gate_ptr + 2).to(tl.float32)
    g3 = tl.load(gate_ptr + 3).to(tl.float32)

    if SHARED_STREAM:
        out_inv1 = _inv_rms(tl.sum(out_ss1, 1)[:, None])
        out_inv2 = _inv_rms(tl.sum(out_ss2, 1)[:, None])
        out_inv3 = _inv_rms(tl.sum(out_ss3, 1)[:, None])
        s0 = libdevice.tanh(g0)
        s1 = libdevice.tanh(g1)
        s2 = libdevice.tanh(g2)
        s3 = libdevice.tanh(g3)
        for r0_offset in range(0, 4096, R0_BLOCK):
            r0 = r0_offset + r0_base
            r0_mask = r0 < 4096
            mask = r0_mask & xmask
            base = tl.load(st0_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            m0 = tl.load(scratch_ptr + (row_off + r0), mask, eviction_policy='evict_first', other=0.0)
            pw0 = tl.load(pw_ptr + r0, r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            m1 = tl.load(scratch_ptr + (stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0)
            pw1 = tl.load(pw_ptr + (4096 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            m2 = tl.load(
                scratch_ptr + (2 * stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0
            )
            pw2 = tl.load(pw_ptr + (8192 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            m3 = tl.load(
                scratch_ptr + (3 * stream_stride + row_off + r0), mask, eviction_policy='evict_first', other=0.0
            )
            pw3 = tl.load(pw_ptr + (12288 + r0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tl.store(out_ptr + (row_off + r0), base + s0 * ((m0 * out_inv0) * pw0), mask)
            tl.store(out_ptr + (stream_stride + row_off + r0), base + s1 * ((m1 * out_inv1) * pw1), mask)
            tl.store(out_ptr + (2 * stream_stride + row_off + r0), base + s2 * ((m2 * out_inv2) * pw2), mask)
            tl.store(out_ptr + (3 * stream_stride + row_off + r0), base + s3 * ((m3 * out_inv3) * pw3), mask)
    else:
        _gated_post_norm_stream(st0_ptr, scratch_ptr, pw_ptr, out_ptr, g0, out_inv0, row_off, xmask, r0_base, R0_BLOCK)
        out_inv1 = _inv_rms(
            _sum_sq_swapped_01(scratch_ptr + stream_stride, row_off, xmask, r0_base, XBLOCK, R0_BLOCK)
        )
        _gated_post_norm_stream(
            st1_ptr,
            scratch_ptr + stream_stride,
            pw_ptr + 4096,
            out_ptr + stream_stride,
            g1,
            out_inv1,
            row_off,
            xmask,
            r0_base,
            R0_BLOCK,
        )
        out_inv2 = _inv_rms(
            _sum_sq_swapped_01(scratch_ptr + 2 * stream_stride, row_off, xmask, r0_base, XBLOCK, R0_BLOCK)
        )
        _gated_post_norm_stream(
            st2_ptr,
            scratch_ptr + 2 * stream_stride,
            pw_ptr + 8192,
            out_ptr + 2 * stream_stride,
            g2,
            out_inv2,
            row_off,
            xmask,
            r0_base,
            R0_BLOCK,
        )
        out_inv3 = _inv_rms(
            _sum_sq_swapped_01(scratch_ptr + 3 * stream_stride, row_off, xmask, r0_base, XBLOCK, R0_BLOCK)
        )
        _gated_post_norm_stream(
            st3_ptr,
            scratch_ptr + 3 * stream_stride,
            pw_ptr + 12288,
            out_ptr + 3 * stream_stride,
            g3,
            out_inv3,
            row_off,
            xmask,
            r0_base,
            R0_BLOCK,
        )
