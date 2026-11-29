# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit XTuner fusion arithmetic for the NCP 4096-wide profile.

Reduction layout and BF16 materialization points are part of the reference contract. Keep them explicit across Triton
compiler versions.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .packed_linear import packed_linear


@triton.jit
def post_norm(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    in_ptr3,
    out_ptr0,
    out_ptr2,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    r0_numel = 4096
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    _tmp23 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp7 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp15 = tl.load(
            in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = 4096.0
        tmp10 = tmp4 / tmp9
        tmp11 = 9.999999974752427e-07
        tmp12 = tmp10 + tmp11
        tmp13 = libdevice.rsqrt(tmp12)
        tmp14 = tmp8 * tmp13
        tmp16 = tmp15.to(tl.float32)
        tmp17 = tmp14 * tmp16
        tmp18 = tmp17.to(tl.float32)
        tmp19 = tmp6 + tmp18
        tmp20 = tmp19.to(tl.float32)
        tmp21 = tmp20 * tmp20
        tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
        tmp24 = _tmp23 + tmp22
        _tmp23 = tl.where(r0_mask & xmask, tmp24, _tmp23)
    tmp23 = tl.sum(_tmp23, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp25 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp26 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp34 = tl.load(
            in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp44 = tl.load(
            in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp27 = tmp26.to(tl.float32)
        tmp28 = 4096.0
        tmp29 = tmp4 / tmp28
        tmp30 = 9.999999974752427e-07
        tmp31 = tmp29 + tmp30
        tmp32 = libdevice.rsqrt(tmp31)
        tmp33 = tmp27 * tmp32
        tmp35 = tmp34.to(tl.float32)
        tmp36 = tmp33 * tmp35
        tmp37 = tmp36.to(tl.float32)
        tmp38 = tmp25 + tmp37
        tmp39 = tmp38.to(tl.float32)
        tmp40 = tmp23 / tmp28
        tmp41 = tmp40 + tmp30
        tmp42 = libdevice.rsqrt(tmp41)
        tmp43 = tmp39 * tmp42
        tmp45 = tmp44.to(tl.float32)
        tmp46 = tmp43 * tmp45
        tmp47 = tmp46.to(tl.float32)
        tl.store(out_ptr2 + (r0_1 + 4096 * x0), tmp47, r0_mask & xmask)


@triton.jit
def finish(
    attention,
    output,
    in_ptr0,
    in_ptr1,
    in_ptr2,
    in_ptr3,
    in_ptr4,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    r0_numel = 4096
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp9 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp7 = tl.load(
            attention + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp16 = tl.load(
            in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp21 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp27 = tl.load(
            in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp8 = tmp7.to(tl.float32)
        tmp10 = 4096.0
        tmp11 = tmp9 / tmp10
        tmp12 = 9.999999974752427e-07
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp15 = tmp8 * tmp14
        tmp17 = tmp16.to(tl.float32)
        tmp18 = tmp15 * tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp6 + tmp19
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tmp4 / tmp10
        tmp24 = tmp23 + tmp12
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp22 * tmp25
        tmp28 = tmp27.to(tl.float32)
        tmp29 = tmp26 * tmp28
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp20 + tmp30
        tl.store(output + (r0_1 + 4096 * x0), tmp31, r0_mask & xmask)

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
    groups = 4
    out_features, in_features = weight.shape
    if not 0 < rows < 1024 or out_features % groups:
        return packed_linear(hidden, weight)
    # A single GEMM can select a different K reduction at these row counts.
    # Batch independent output-channel groups so each dot product spans the full K.
    output = hidden.new_empty((rows, out_features))
    group_width = out_features // groups
    weights = weight.reshape(groups, group_width, in_features)
    torch.bmm(hidden.expand(groups, -1, -1),
              weights.transpose(1, 2),
              out=output.view(rows, groups, group_width).transpose(0, 1))
    return output


def residual_mlp(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block, prepared_scales=False,
                 *, concept_clock=False):
    from .packed_swiglu import gate_up_swiglu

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
    activated = gate_up_swiglu(normalized, fc1, concept_clock=concept_clock)
    projected = _down_project(activated, fc2)
    output = torch.empty_like(attention)
    finish[(n,)](attention, output, projected, residual, sums, attention_scale, mlp_scale, n, 4096,
                 XBLOCK=1, R0_BLOCK=block, num_warps=16, enable_fp_fusion=True)
    return output
