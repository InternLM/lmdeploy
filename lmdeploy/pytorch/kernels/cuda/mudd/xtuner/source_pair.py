# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit XTuner fusion arithmetic for the NCP 4096-wide profile.

Reduction layout and BF16 materialization points are part of the reference contract. Keep them explicit across Triton
compiler versions.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def self2_norm(
    in_ptr0,
    in_ptr1,
    out_ptr1,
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
    tl.store(out_ptr1 + (x0), tmp4, None)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp14 = tl.load(
            in_ptr1 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 4096.0
        tmp9 = tmp4 / tmp8
        tmp10 = 9.999999974752427e-07
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tl.store(out_ptr2 + (r0_1 + 4096 * x0), tmp17, r0_mask)


@triton.jit
def self2_gelu(in_out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = 0.5
    tmp3 = tmp1 * tmp2
    tmp4 = 0.7071067811865476
    tmp5 = tmp1 * tmp4
    tmp6 = libdevice.erf(tmp5)
    tmp7 = 1.0
    tmp8 = tmp6 + tmp7
    tmp9 = tmp3 * tmp8
    tmp10 = tmp9.to(tl.float32)
    tl.store(in_out_ptr0 + (x0), tmp10, xmask)


@triton.jit
def self2_prob(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x3 = xindex
    x4 = xindex % 8
    x5 = xindex // 2
    x1 = (xindex // 2) % 4
    tmp0 = tl.load(in_ptr0 + (x3), xmask).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x4), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr0 + (2 * x5), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp5 = tl.load(in_ptr1 + (2 * x1), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp8 = tl.load(in_ptr0 + (1 + 2 * x5), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp9 = tl.load(in_ptr1 + (1 + 2 * x1), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6.to(tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tl.maximum(tmp7, tmp11)
    tmp13 = tmp3 - tmp12
    tmp14 = libdevice.exp(tmp13)
    tmp15 = tmp7 - tmp12
    tmp16 = libdevice.exp(tmp15)
    tmp17 = tmp11 - tmp12
    tmp18 = libdevice.exp(tmp17)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp14 / tmp19
    tmp21 = tmp20.to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp21, xmask)


@triton.jit
def self2_mix(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    in_ptr3,
    in_ptr4,
    in_ptr5,
    in_ptr6,
    in_ptr7,
    in_ptr8,
    in_ptr9,
    out_ptr1,
    out_ptr2,
    out_ptr3,
    out_ptr4,
    out_ptr9,
    out_ptr10,
    out_ptr11,
    out_ptr12,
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
    tmp18 = tl.load(in_ptr2 + (8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp22 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr2 + (1 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp35 = tl.load(in_ptr2 + (2 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp37 = tl.load(in_ptr2 + (3 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp41 = tl.load(in_ptr2 + (4 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp43 = tl.load(in_ptr2 + (5 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp47 = tl.load(in_ptr2 + (6 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp49 = tl.load(in_ptr2 + (7 + 8 * x0), None, eviction_policy='evict_last').to(
        tl.float32
    )
    _tmp55 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp59 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp63 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp67 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp14 = tl.load(
            in_ptr1 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp20 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp27 = tl.load(
            in_ptr5 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 4096.0
        tmp9 = tmp4 / tmp8
        tmp10 = 9.999999974752427e-07
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tmp19 = tmp17 * tmp18
        tmp21 = tmp20.to(tl.float32)
        tmp23 = tmp22 / tmp8
        tmp24 = tmp23 + tmp10
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp21 * tmp25
        tmp28 = tmp27.to(tl.float32)
        tmp29 = tmp26 * tmp28
        tmp30 = tmp29.to(tl.float32)
        tmp32 = tmp30 * tmp31
        tmp33 = tmp19 + tmp32
        tmp34 = tmp33.to(tl.float32)
        tmp36 = tmp17 * tmp35
        tmp38 = tmp30 * tmp37
        tmp39 = tmp36 + tmp38
        tmp40 = tmp39.to(tl.float32)
        tmp42 = tmp17 * tmp41
        tmp44 = tmp30 * tmp43
        tmp45 = tmp42 + tmp44
        tmp46 = tmp45.to(tl.float32)
        tmp48 = tmp17 * tmp47
        tmp50 = tmp30 * tmp49
        tmp51 = tmp48 + tmp50
        tmp52 = tmp51.to(tl.float32)
        tmp53 = tmp52 * tmp52
        tmp54 = tl.broadcast_to(tmp53, [XBLOCK, R0_BLOCK])
        tmp56 = _tmp55 + tmp54
        _tmp55 = tl.where(r0_mask & xmask, tmp56, _tmp55)
        tmp57 = tmp46 * tmp46
        tmp58 = tl.broadcast_to(tmp57, [XBLOCK, R0_BLOCK])
        tmp60 = _tmp59 + tmp58
        _tmp59 = tl.where(r0_mask & xmask, tmp60, _tmp59)
        tmp61 = tmp40 * tmp40
        tmp62 = tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK])
        tmp64 = _tmp63 + tmp62
        _tmp63 = tl.where(r0_mask & xmask, tmp64, _tmp63)
        tmp65 = tmp34 * tmp34
        tmp66 = tl.broadcast_to(tmp65, [XBLOCK, R0_BLOCK])
        tmp68 = _tmp67 + tmp66
        _tmp67 = tl.where(r0_mask & xmask, tmp68, _tmp67)
        tl.store(out_ptr1 + (r0_1 + 4096 * x0), tmp34, r0_mask)
        tl.store(out_ptr2 + (r0_1 + 4096 * x0), tmp40, r0_mask)
        tl.store(out_ptr3 + (r0_1 + 4096 * x0), tmp46, r0_mask)
        tl.store(out_ptr4 + (r0_1 + 4096 * x0), tmp52, r0_mask)
    tmp55 = tl.sum(_tmp55, 1)[:, None]
    tmp59 = tl.sum(_tmp59, 1)[:, None]
    tmp63 = tl.sum(_tmp63, 1)[:, None]
    tmp67 = tl.sum(_tmp67, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp69 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp70 = tl.load(
            out_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp77 = tl.load(
            in_ptr6 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp82 = tl.load(
            out_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp87 = tl.load(
            in_ptr7 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp92 = tl.load(
            out_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp97 = tl.load(
            in_ptr8 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp102 = tl.load(
            out_ptr4 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp107 = tl.load(
            in_ptr9 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp71 = 4096.0
        tmp72 = tmp67 / tmp71
        tmp73 = 9.999999974752427e-07
        tmp74 = tmp72 + tmp73
        tmp75 = libdevice.rsqrt(tmp74)
        tmp76 = tmp70 * tmp75
        tmp78 = tmp77.to(tl.float32)
        tmp79 = tmp76 * tmp78
        tmp80 = tmp79.to(tl.float32)
        tmp81 = tmp69 + tmp80
        tmp83 = tmp63 / tmp71
        tmp84 = tmp83 + tmp73
        tmp85 = libdevice.rsqrt(tmp84)
        tmp86 = tmp82 * tmp85
        tmp88 = tmp87.to(tl.float32)
        tmp89 = tmp86 * tmp88
        tmp90 = tmp89.to(tl.float32)
        tmp91 = tmp69 + tmp90
        tmp93 = tmp59 / tmp71
        tmp94 = tmp93 + tmp73
        tmp95 = libdevice.rsqrt(tmp94)
        tmp96 = tmp92 * tmp95
        tmp98 = tmp97.to(tl.float32)
        tmp99 = tmp96 * tmp98
        tmp100 = tmp99.to(tl.float32)
        tmp101 = tmp69 + tmp100
        tmp103 = tmp55 / tmp71
        tmp104 = tmp103 + tmp73
        tmp105 = libdevice.rsqrt(tmp104)
        tmp106 = tmp102 * tmp105
        tmp108 = tmp107.to(tl.float32)
        tmp109 = tmp106 * tmp108
        tmp110 = tmp109.to(tl.float32)
        tmp111 = tmp69 + tmp110
        tl.store(out_ptr9 + (r0_1 + 4096 * x0), tmp81, r0_mask)
        tl.store(out_ptr10 + (r0_1 + 4096 * x0), tmp91, r0_mask)
        tl.store(out_ptr11 + (r0_1 + 4096 * x0), tmp101, r0_mask)
        tl.store(out_ptr12 + (r0_1 + 4096 * x0), tmp111, r0_mask)
