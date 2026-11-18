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
def gelu3(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x0 = xindex % 3
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8 * x1), xmask).to(tl.float32)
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
    tl.store(out_ptr0 + (x2), tmp10, xmask)


@triton.jit
def mix3final(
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
    out_ptr5,
    out_ptr7,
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
    tmp0 = tl.load(in_ptr0 + (3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp1 = tl.load(in_ptr1 + (0)).to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, 1])
    tmp5 = tl.load(in_ptr0 + (1 + 3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp6 = tl.load(in_ptr1 + (1)).to(tl.float32)
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, 1])
    tmp11 = tl.load(in_ptr0 + (2 + 3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp12 = tl.load(in_ptr1 + (2)).to(tl.float32)
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, 1])
    tmp3 = tmp0 + tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp8 = tmp5 + tmp7
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tl.maximum(tmp4, tmp9)
    tmp14 = tmp11 + tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tl.maximum(tmp10, tmp15)
    tmp17 = tmp4 - tmp16
    tmp18 = libdevice.exp(tmp17)
    tmp19 = tmp9 - tmp16
    tmp20 = libdevice.exp(tmp19)
    tmp21 = tmp18 + tmp20
    tmp22 = tmp15 - tmp16
    tmp23 = libdevice.exp(tmp22)
    tmp24 = tmp21 + tmp23
    _tmp29 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp25 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp26 = tmp25.to(tl.float32)
        tmp27 = tmp26 * tmp26
        tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
        tmp30 = _tmp29 + tmp28
        _tmp29 = tl.where(r0_mask, tmp30, _tmp29)
    tmp29 = tl.sum(_tmp29, 1)[:, None]
    _tmp35 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp31 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp32 = tmp31.to(tl.float32)
        tmp33 = tmp32 * tmp32
        tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
        tmp36 = _tmp35 + tmp34
        _tmp35 = tl.where(r0_mask, tmp36, _tmp35)
    tmp35 = tl.sum(_tmp35, 1)[:, None]
    tmp49 = tl.load(in_ptr1 + (0)).to(tl.float32)
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK, R0_BLOCK])
    tmp68 = tl.load(in_ptr1 + (1)).to(tl.float32)
    tmp69 = tl.broadcast_to(tmp68, [XBLOCK, R0_BLOCK])
    tmp80 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr1 + (2)).to(tl.float32)
    tmp90 = tl.broadcast_to(tmp89, [XBLOCK, R0_BLOCK])
    _tmp102 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp37 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp45 = tl.load(
            in_ptr4 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp58 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp64 = tl.load(
            in_ptr5 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp78 = tl.load(
            in_ptr6 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp85 = tl.load(
            in_ptr8 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp38 = tmp37.to(tl.float32)
        tmp39 = 4096.0
        tmp40 = tmp29 / tmp39
        tmp41 = 9.999999974752427e-07
        tmp42 = tmp40 + tmp41
        tmp43 = libdevice.rsqrt(tmp42)
        tmp44 = tmp38 * tmp43
        tmp46 = tmp45.to(tl.float32)
        tmp47 = tmp44 * tmp46
        tmp48 = tmp47.to(tl.float32)
        tmp51 = tmp0 + tmp50
        tmp52 = tmp51.to(tl.float32)
        tmp53 = tmp52 - tmp16
        tmp54 = libdevice.exp(tmp53)
        tmp55 = tmp54 / tmp24
        tmp56 = tmp55.to(tl.float32)
        tmp57 = tmp48 * tmp56
        tmp59 = tmp58.to(tl.float32)
        tmp60 = tmp35 / tmp39
        tmp61 = tmp60 + tmp41
        tmp62 = libdevice.rsqrt(tmp61)
        tmp63 = tmp59 * tmp62
        tmp65 = tmp64.to(tl.float32)
        tmp66 = tmp63 * tmp65
        tmp67 = tmp66.to(tl.float32)
        tmp70 = tmp5 + tmp69
        tmp71 = tmp70.to(tl.float32)
        tmp72 = tmp71 - tmp16
        tmp73 = libdevice.exp(tmp72)
        tmp74 = tmp73 / tmp24
        tmp75 = tmp74.to(tl.float32)
        tmp76 = tmp67 * tmp75
        tmp77 = tmp57 + tmp76
        tmp79 = tmp78.to(tl.float32)
        tmp81 = tmp80 / tmp39
        tmp82 = tmp81 + tmp41
        tmp83 = libdevice.rsqrt(tmp82)
        tmp84 = tmp79 * tmp83
        tmp86 = tmp85.to(tl.float32)
        tmp87 = tmp84 * tmp86
        tmp88 = tmp87.to(tl.float32)
        tmp91 = tmp11 + tmp90
        tmp92 = tmp91.to(tl.float32)
        tmp93 = tmp92 - tmp16
        tmp94 = libdevice.exp(tmp93)
        tmp95 = tmp94 / tmp24
        tmp96 = tmp95.to(tl.float32)
        tmp97 = tmp88 * tmp96
        tmp98 = tmp77 + tmp97
        tmp99 = tmp98.to(tl.float32)
        tmp100 = tmp99 * tmp99
        tmp101 = tl.broadcast_to(tmp100, [XBLOCK, R0_BLOCK])
        tmp103 = _tmp102 + tmp101
        _tmp102 = tl.where(r0_mask, tmp103, _tmp102)
        tl.store(out_ptr5 + (r0_1 + 4096 * x0), tmp99, r0_mask)
    tmp102 = tl.sum(_tmp102, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp104 = tl.load(
            in_ptr6 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp105 = tl.load(
            out_ptr5 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp112 = tl.load(
            in_ptr9 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp106 = 4096.0
        tmp107 = tmp102 / tmp106
        tmp108 = 9.999999974752427e-07
        tmp109 = tmp107 + tmp108
        tmp110 = libdevice.rsqrt(tmp109)
        tmp111 = tmp105 * tmp110
        tmp113 = tmp112.to(tl.float32)
        tmp114 = tmp111 * tmp113
        tmp115 = tmp114.to(tl.float32)
        tmp116 = tmp104 + tmp115
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp116, r0_mask)
