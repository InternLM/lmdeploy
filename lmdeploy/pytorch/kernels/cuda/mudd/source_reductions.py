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
def stats3(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 4
    tmp0 = tl.load(in_ptr0 + (3 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp1 = tl.load(in_ptr1 + (3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp4 = tl.load(in_ptr0 + (1 + 3 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp5 = tl.load(in_ptr1 + (1 + 3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp9 = tl.load(in_ptr0 + (2 + 3 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp10 = tl.load(in_ptr1 + (2 + 3 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tl.maximum(tmp3, tmp7)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tl.maximum(tmp8, tmp12)
    tmp14 = tmp3 - tmp13
    tmp15 = libdevice.exp(tmp14)
    tmp16 = tmp7 - tmp13
    tmp17 = libdevice.exp(tmp16)
    tmp18 = tmp15 + tmp17
    tmp19 = tmp12 - tmp13
    tmp20 = libdevice.exp(tmp19)
    tmp21 = tmp18 + tmp20
    tl.store(out_ptr0 + (x2), tmp13, xmask)
    tl.store(out_ptr1 + (x2), tmp21, xmask)


@triton.jit
def mix3(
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
    in_ptr10,
    in_ptr11,
    in_ptr12,
    in_ptr13,
    in_ptr14,
    out_ptr6,
    out_ptr7,
    out_ptr8,
    out_ptr9,
    out_ptr14,
    out_ptr15,
    out_ptr16,
    out_ptr17,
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
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp24 = tl.load(in_ptr3 + (12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp25 = tl.load(in_ptr4 + (0)).to(tl.float32)
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp29 = tl.load(in_ptr5 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr6 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr3 + (1 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp47 = tl.load(in_ptr4 + (1)).to(tl.float32)
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK, R0_BLOCK])
    tmp57 = tl.load(in_ptr3 + (3 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp58 = tl.load(in_ptr4 + (3)).to(tl.float32)
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK, R0_BLOCK])
    tmp62 = tl.load(in_ptr5 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr6 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp69 = tl.load(in_ptr3 + (4 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp70 = tl.load(in_ptr4 + (4)).to(tl.float32)
    tmp71 = tl.broadcast_to(tmp70, [XBLOCK, R0_BLOCK])
    tmp80 = tl.load(in_ptr3 + (6 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp81 = tl.load(in_ptr4 + (6)).to(tl.float32)
    tmp82 = tl.broadcast_to(tmp81, [XBLOCK, R0_BLOCK])
    tmp85 = tl.load(in_ptr5 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr6 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr3 + (7 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp93 = tl.load(in_ptr4 + (7)).to(tl.float32)
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK, R0_BLOCK])
    tmp103 = tl.load(in_ptr3 + (9 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp104 = tl.load(in_ptr4 + (9)).to(tl.float32)
    tmp105 = tl.broadcast_to(tmp104, [XBLOCK, R0_BLOCK])
    tmp108 = tl.load(in_ptr5 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp111 = tl.load(in_ptr6 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp115 = tl.load(in_ptr3 + (10 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp116 = tl.load(in_ptr4 + (10)).to(tl.float32)
    tmp117 = tl.broadcast_to(tmp116, [XBLOCK, R0_BLOCK])
    tmp128 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp137 = tl.load(in_ptr3 + (5 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp138 = tl.load(in_ptr4 + (5)).to(tl.float32)
    tmp139 = tl.broadcast_to(tmp138, [XBLOCK, R0_BLOCK])
    tmp149 = tl.load(in_ptr3 + (8 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp150 = tl.load(in_ptr4 + (8)).to(tl.float32)
    tmp151 = tl.broadcast_to(tmp150, [XBLOCK, R0_BLOCK])
    tmp161 = tl.load(in_ptr3 + (11 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp162 = tl.load(in_ptr4 + (11)).to(tl.float32)
    tmp163 = tl.broadcast_to(tmp162, [XBLOCK, R0_BLOCK])
    tmp173 = tl.load(in_ptr3 + (2 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp174 = tl.load(in_ptr4 + (2)).to(tl.float32)
    tmp175 = tl.broadcast_to(tmp174, [XBLOCK, R0_BLOCK])
    _tmp187 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp191 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp195 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp199 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp12 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp20 = tl.load(
            in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp36 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp42 = tl.load(
            in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp126 = tl.load(
            in_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp133 = tl.load(
            in_ptr10 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = 4096.0
        tmp15 = tmp4 / tmp14
        tmp16 = 9.999999974752427e-07
        tmp17 = tmp15 + tmp16
        tmp18 = libdevice.rsqrt(tmp17)
        tmp19 = tmp13 * tmp18
        tmp21 = tmp20.to(tl.float32)
        tmp22 = tmp19 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp27 = tmp24 + tmp26
        tmp28 = tmp27.to(tl.float32)
        tmp30 = tmp28 - tmp29
        tmp31 = libdevice.exp(tmp30)
        tmp33 = tmp31 / tmp32
        tmp34 = tmp33.to(tl.float32)
        tmp35 = tmp23 * tmp34
        tmp37 = tmp36.to(tl.float32)
        tmp38 = tmp10 / tmp14
        tmp39 = tmp38 + tmp16
        tmp40 = libdevice.rsqrt(tmp39)
        tmp41 = tmp37 * tmp40
        tmp43 = tmp42.to(tl.float32)
        tmp44 = tmp41 * tmp43
        tmp45 = tmp44.to(tl.float32)
        tmp49 = tmp46 + tmp48
        tmp50 = tmp49.to(tl.float32)
        tmp51 = tmp50 - tmp29
        tmp52 = libdevice.exp(tmp51)
        tmp53 = tmp52 / tmp32
        tmp54 = tmp53.to(tl.float32)
        tmp55 = tmp45 * tmp54
        tmp56 = tmp35 + tmp55
        tmp60 = tmp57 + tmp59
        tmp61 = tmp60.to(tl.float32)
        tmp63 = tmp61 - tmp62
        tmp64 = libdevice.exp(tmp63)
        tmp66 = tmp64 / tmp65
        tmp67 = tmp66.to(tl.float32)
        tmp68 = tmp23 * tmp67
        tmp72 = tmp69 + tmp71
        tmp73 = tmp72.to(tl.float32)
        tmp74 = tmp73 - tmp62
        tmp75 = libdevice.exp(tmp74)
        tmp76 = tmp75 / tmp65
        tmp77 = tmp76.to(tl.float32)
        tmp78 = tmp45 * tmp77
        tmp79 = tmp68 + tmp78
        tmp83 = tmp80 + tmp82
        tmp84 = tmp83.to(tl.float32)
        tmp86 = tmp84 - tmp85
        tmp87 = libdevice.exp(tmp86)
        tmp89 = tmp87 / tmp88
        tmp90 = tmp89.to(tl.float32)
        tmp91 = tmp23 * tmp90
        tmp95 = tmp92 + tmp94
        tmp96 = tmp95.to(tl.float32)
        tmp97 = tmp96 - tmp85
        tmp98 = libdevice.exp(tmp97)
        tmp99 = tmp98 / tmp88
        tmp100 = tmp99.to(tl.float32)
        tmp101 = tmp45 * tmp100
        tmp102 = tmp91 + tmp101
        tmp106 = tmp103 + tmp105
        tmp107 = tmp106.to(tl.float32)
        tmp109 = tmp107 - tmp108
        tmp110 = libdevice.exp(tmp109)
        tmp112 = tmp110 / tmp111
        tmp113 = tmp112.to(tl.float32)
        tmp114 = tmp23 * tmp113
        tmp118 = tmp115 + tmp117
        tmp119 = tmp118.to(tl.float32)
        tmp120 = tmp119 - tmp108
        tmp121 = libdevice.exp(tmp120)
        tmp122 = tmp121 / tmp111
        tmp123 = tmp122.to(tl.float32)
        tmp124 = tmp45 * tmp123
        tmp125 = tmp114 + tmp124
        tmp127 = tmp126.to(tl.float32)
        tmp129 = tmp128 / tmp14
        tmp130 = tmp129 + tmp16
        tmp131 = libdevice.rsqrt(tmp130)
        tmp132 = tmp127 * tmp131
        tmp134 = tmp133.to(tl.float32)
        tmp135 = tmp132 * tmp134
        tmp136 = tmp135.to(tl.float32)
        tmp140 = tmp137 + tmp139
        tmp141 = tmp140.to(tl.float32)
        tmp142 = tmp141 - tmp62
        tmp143 = libdevice.exp(tmp142)
        tmp144 = tmp143 / tmp65
        tmp145 = tmp144.to(tl.float32)
        tmp146 = tmp136 * tmp145
        tmp147 = tmp79 + tmp146
        tmp148 = tmp147.to(tl.float32)
        tmp152 = tmp149 + tmp151
        tmp153 = tmp152.to(tl.float32)
        tmp154 = tmp153 - tmp85
        tmp155 = libdevice.exp(tmp154)
        tmp156 = tmp155 / tmp88
        tmp157 = tmp156.to(tl.float32)
        tmp158 = tmp136 * tmp157
        tmp159 = tmp102 + tmp158
        tmp160 = tmp159.to(tl.float32)
        tmp164 = tmp161 + tmp163
        tmp165 = tmp164.to(tl.float32)
        tmp166 = tmp165 - tmp108
        tmp167 = libdevice.exp(tmp166)
        tmp168 = tmp167 / tmp111
        tmp169 = tmp168.to(tl.float32)
        tmp170 = tmp136 * tmp169
        tmp171 = tmp125 + tmp170
        tmp172 = tmp171.to(tl.float32)
        tmp176 = tmp173 + tmp175
        tmp177 = tmp176.to(tl.float32)
        tmp178 = tmp177 - tmp29
        tmp179 = libdevice.exp(tmp178)
        tmp180 = tmp179 / tmp32
        tmp181 = tmp180.to(tl.float32)
        tmp182 = tmp136 * tmp181
        tmp183 = tmp56 + tmp182
        tmp184 = tmp183.to(tl.float32)
        tmp185 = tmp172 * tmp172
        tmp186 = tl.broadcast_to(tmp185, [XBLOCK, R0_BLOCK])
        tmp188 = _tmp187 + tmp186
        _tmp187 = tl.where(r0_mask & xmask, tmp188, _tmp187)
        tmp189 = tmp160 * tmp160
        tmp190 = tl.broadcast_to(tmp189, [XBLOCK, R0_BLOCK])
        tmp192 = _tmp191 + tmp190
        _tmp191 = tl.where(r0_mask & xmask, tmp192, _tmp191)
        tmp193 = tmp148 * tmp148
        tmp194 = tl.broadcast_to(tmp193, [XBLOCK, R0_BLOCK])
        tmp196 = _tmp195 + tmp194
        _tmp195 = tl.where(r0_mask & xmask, tmp196, _tmp195)
        tmp197 = tmp184 * tmp184
        tmp198 = tl.broadcast_to(tmp197, [XBLOCK, R0_BLOCK])
        tmp200 = _tmp199 + tmp198
        _tmp199 = tl.where(r0_mask & xmask, tmp200, _tmp199)
        tl.store(out_ptr6 + (r0_1 + 4096 * x0), tmp148, r0_mask & xmask)
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp160, r0_mask & xmask)
        tl.store(out_ptr8 + (r0_1 + 4096 * x0), tmp172, r0_mask & xmask)
        tl.store(out_ptr9 + (r0_1 + 4096 * x0), tmp184, r0_mask & xmask)
    tmp187 = tl.sum(_tmp187, 1)[:, None]
    tmp191 = tl.sum(_tmp191, 1)[:, None]
    tmp195 = tl.sum(_tmp195, 1)[:, None]
    tmp199 = tl.sum(_tmp199, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp201 = tl.load(
            in_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp202 = tl.load(
            out_ptr9 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp209 = tl.load(
            in_ptr11 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp214 = tl.load(
            out_ptr6 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp219 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp224 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp229 = tl.load(
            in_ptr13 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp234 = tl.load(
            out_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp239 = tl.load(
            in_ptr14 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp203 = 4096.0
        tmp204 = tmp199 / tmp203
        tmp205 = 9.999999974752427e-07
        tmp206 = tmp204 + tmp205
        tmp207 = libdevice.rsqrt(tmp206)
        tmp208 = tmp202 * tmp207
        tmp210 = tmp209.to(tl.float32)
        tmp211 = tmp208 * tmp210
        tmp212 = tmp211.to(tl.float32)
        tmp213 = tmp201 + tmp212
        tmp215 = tmp195 / tmp203
        tmp216 = tmp215 + tmp205
        tmp217 = libdevice.rsqrt(tmp216)
        tmp218 = tmp214 * tmp217
        tmp220 = tmp219.to(tl.float32)
        tmp221 = tmp218 * tmp220
        tmp222 = tmp221.to(tl.float32)
        tmp223 = tmp201 + tmp222
        tmp225 = tmp191 / tmp203
        tmp226 = tmp225 + tmp205
        tmp227 = libdevice.rsqrt(tmp226)
        tmp228 = tmp224 * tmp227
        tmp230 = tmp229.to(tl.float32)
        tmp231 = tmp228 * tmp230
        tmp232 = tmp231.to(tl.float32)
        tmp233 = tmp201 + tmp232
        tmp235 = tmp187 / tmp203
        tmp236 = tmp235 + tmp205
        tmp237 = libdevice.rsqrt(tmp236)
        tmp238 = tmp234 * tmp237
        tmp240 = tmp239.to(tl.float32)
        tmp241 = tmp238 * tmp240
        tmp242 = tmp241.to(tl.float32)
        tmp243 = tmp201 + tmp242
        tl.store(out_ptr14 + (r0_1 + 4096 * x0), tmp213, r0_mask & xmask)
        tl.store(out_ptr15 + (r0_1 + 4096 * x0), tmp223, r0_mask & xmask)
        tl.store(out_ptr16 + (r0_1 + 4096 * x0), tmp233, r0_mask & xmask)
        tl.store(out_ptr17 + (r0_1 + 4096 * x0), tmp243, r0_mask & xmask)


@triton.jit
def stats4(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 4
    tmp0 = tl.load(in_ptr0 + (4 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp1 = tl.load(in_ptr1 + (4 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp4 = tl.load(in_ptr0 + (1 + 4 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp5 = tl.load(in_ptr1 + (1 + 4 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp9 = tl.load(in_ptr0 + (2 + 4 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp10 = tl.load(in_ptr1 + (2 + 4 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp14 = tl.load(in_ptr0 + (3 + 4 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp15 = tl.load(in_ptr1 + (3 + 4 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tl.maximum(tmp3, tmp7)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tl.maximum(tmp8, tmp12)
    tmp16 = tmp14 + tmp15
    tmp17 = tmp16.to(tl.float32)
    tmp18 = tl.maximum(tmp13, tmp17)
    tmp19 = tmp3 - tmp18
    tmp20 = libdevice.exp(tmp19)
    tmp21 = tmp7 - tmp18
    tmp22 = libdevice.exp(tmp21)
    tmp23 = tmp20 + tmp22
    tmp24 = tmp12 - tmp18
    tmp25 = libdevice.exp(tmp24)
    tmp26 = tmp23 + tmp25
    tmp27 = tmp17 - tmp18
    tmp28 = libdevice.exp(tmp27)
    tmp29 = tmp26 + tmp28
    tl.store(out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr1 + (x2), tmp29, xmask)


@triton.jit
def mix4(
    in_out_ptr0,
    in_out_ptr1,
    in_out_ptr2,
    in_out_ptr3,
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
    in_ptr10,
    in_ptr11,
    in_ptr12,
    in_ptr13,
    in_ptr14,
    in_ptr15,
    in_ptr16,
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
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp12 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp30 = tl.load(in_ptr4 + (16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp31 = tl.load(in_ptr5 + (0)).to(tl.float32)
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
    tmp35 = tl.load(in_ptr6 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr7 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr4 + (1 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp53 = tl.load(in_ptr5 + (1)).to(tl.float32)
    tmp54 = tl.broadcast_to(tmp53, [XBLOCK, R0_BLOCK])
    tmp63 = tl.load(in_ptr4 + (4 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp64 = tl.load(in_ptr5 + (4)).to(tl.float32)
    tmp65 = tl.broadcast_to(tmp64, [XBLOCK, R0_BLOCK])
    tmp68 = tl.load(in_ptr6 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp71 = tl.load(in_ptr7 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp75 = tl.load(in_ptr4 + (5 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp76 = tl.load(in_ptr5 + (5)).to(tl.float32)
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK, R0_BLOCK])
    tmp86 = tl.load(in_ptr4 + (8 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp87 = tl.load(in_ptr5 + (8)).to(tl.float32)
    tmp88 = tl.broadcast_to(tmp87, [XBLOCK, R0_BLOCK])
    tmp91 = tl.load(in_ptr6 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr7 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp98 = tl.load(in_ptr4 + (9 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp99 = tl.load(in_ptr5 + (9)).to(tl.float32)
    tmp100 = tl.broadcast_to(tmp99, [XBLOCK, R0_BLOCK])
    tmp109 = tl.load(in_ptr4 + (12 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp110 = tl.load(in_ptr5 + (12)).to(tl.float32)
    tmp111 = tl.broadcast_to(tmp110, [XBLOCK, R0_BLOCK])
    tmp114 = tl.load(in_ptr6 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr7 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp121 = tl.load(in_ptr4 + (13 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp122 = tl.load(in_ptr5 + (13)).to(tl.float32)
    tmp123 = tl.broadcast_to(tmp122, [XBLOCK, R0_BLOCK])
    tmp142 = tl.load(in_ptr4 + (2 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp143 = tl.load(in_ptr5 + (2)).to(tl.float32)
    tmp144 = tl.broadcast_to(tmp143, [XBLOCK, R0_BLOCK])
    tmp155 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp164 = tl.load(in_ptr4 + (3 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp165 = tl.load(in_ptr5 + (3)).to(tl.float32)
    tmp166 = tl.broadcast_to(tmp165, [XBLOCK, R0_BLOCK])
    tmp175 = tl.load(in_ptr4 + (6 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp176 = tl.load(in_ptr5 + (6)).to(tl.float32)
    tmp177 = tl.broadcast_to(tmp176, [XBLOCK, R0_BLOCK])
    tmp186 = tl.load(in_ptr4 + (7 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp187 = tl.load(in_ptr5 + (7)).to(tl.float32)
    tmp188 = tl.broadcast_to(tmp187, [XBLOCK, R0_BLOCK])
    tmp197 = tl.load(in_ptr4 + (10 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp198 = tl.load(in_ptr5 + (10)).to(tl.float32)
    tmp199 = tl.broadcast_to(tmp198, [XBLOCK, R0_BLOCK])
    tmp208 = tl.load(in_ptr4 + (11 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp209 = tl.load(in_ptr5 + (11)).to(tl.float32)
    tmp210 = tl.broadcast_to(tmp209, [XBLOCK, R0_BLOCK])
    tmp219 = tl.load(in_ptr4 + (14 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp220 = tl.load(in_ptr5 + (14)).to(tl.float32)
    tmp221 = tl.broadcast_to(tmp220, [XBLOCK, R0_BLOCK])
    tmp230 = tl.load(in_ptr4 + (15 + 16 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp231 = tl.load(in_ptr5 + (15)).to(tl.float32)
    tmp232 = tl.broadcast_to(tmp231, [XBLOCK, R0_BLOCK])
    _tmp244 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp249 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp254 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp259 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp18 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp26 = tl.load(
            in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp42 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp48 = tl.load(
            in_ptr8 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp132 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp138 = tl.load(
            in_ptr9 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp153 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp160 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp19 = tmp18.to(tl.float32)
        tmp20 = 4096.0
        tmp21 = tmp4 / tmp20
        tmp22 = 9.999999974752427e-07
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp19 * tmp24
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp25 * tmp27
        tmp29 = tmp28.to(tl.float32)
        tmp33 = tmp30 + tmp32
        tmp34 = tmp33.to(tl.float32)
        tmp36 = tmp34 - tmp35
        tmp37 = libdevice.exp(tmp36)
        tmp39 = tmp37 / tmp38
        tmp40 = tmp39.to(tl.float32)
        tmp41 = tmp29 * tmp40
        tmp43 = tmp42.to(tl.float32)
        tmp44 = tmp16 / tmp20
        tmp45 = tmp44 + tmp22
        tmp46 = libdevice.rsqrt(tmp45)
        tmp47 = tmp43 * tmp46
        tmp49 = tmp48.to(tl.float32)
        tmp50 = tmp47 * tmp49
        tmp51 = tmp50.to(tl.float32)
        tmp55 = tmp52 + tmp54
        tmp56 = tmp55.to(tl.float32)
        tmp57 = tmp56 - tmp35
        tmp58 = libdevice.exp(tmp57)
        tmp59 = tmp58 / tmp38
        tmp60 = tmp59.to(tl.float32)
        tmp61 = tmp51 * tmp60
        tmp62 = tmp41 + tmp61
        tmp66 = tmp63 + tmp65
        tmp67 = tmp66.to(tl.float32)
        tmp69 = tmp67 - tmp68
        tmp70 = libdevice.exp(tmp69)
        tmp72 = tmp70 / tmp71
        tmp73 = tmp72.to(tl.float32)
        tmp74 = tmp29 * tmp73
        tmp78 = tmp75 + tmp77
        tmp79 = tmp78.to(tl.float32)
        tmp80 = tmp79 - tmp68
        tmp81 = libdevice.exp(tmp80)
        tmp82 = tmp81 / tmp71
        tmp83 = tmp82.to(tl.float32)
        tmp84 = tmp51 * tmp83
        tmp85 = tmp74 + tmp84
        tmp89 = tmp86 + tmp88
        tmp90 = tmp89.to(tl.float32)
        tmp92 = tmp90 - tmp91
        tmp93 = libdevice.exp(tmp92)
        tmp95 = tmp93 / tmp94
        tmp96 = tmp95.to(tl.float32)
        tmp97 = tmp29 * tmp96
        tmp101 = tmp98 + tmp100
        tmp102 = tmp101.to(tl.float32)
        tmp103 = tmp102 - tmp91
        tmp104 = libdevice.exp(tmp103)
        tmp105 = tmp104 / tmp94
        tmp106 = tmp105.to(tl.float32)
        tmp107 = tmp51 * tmp106
        tmp108 = tmp97 + tmp107
        tmp112 = tmp109 + tmp111
        tmp113 = tmp112.to(tl.float32)
        tmp115 = tmp113 - tmp114
        tmp116 = libdevice.exp(tmp115)
        tmp118 = tmp116 / tmp117
        tmp119 = tmp118.to(tl.float32)
        tmp120 = tmp29 * tmp119
        tmp124 = tmp121 + tmp123
        tmp125 = tmp124.to(tl.float32)
        tmp126 = tmp125 - tmp114
        tmp127 = libdevice.exp(tmp126)
        tmp128 = tmp127 / tmp117
        tmp129 = tmp128.to(tl.float32)
        tmp130 = tmp51 * tmp129
        tmp131 = tmp120 + tmp130
        tmp133 = tmp132.to(tl.float32)
        tmp134 = tmp10 / tmp20
        tmp135 = tmp134 + tmp22
        tmp136 = libdevice.rsqrt(tmp135)
        tmp137 = tmp133 * tmp136
        tmp139 = tmp138.to(tl.float32)
        tmp140 = tmp137 * tmp139
        tmp141 = tmp140.to(tl.float32)
        tmp145 = tmp142 + tmp144
        tmp146 = tmp145.to(tl.float32)
        tmp147 = tmp146 - tmp35
        tmp148 = libdevice.exp(tmp147)
        tmp149 = tmp148 / tmp38
        tmp150 = tmp149.to(tl.float32)
        tmp151 = tmp141 * tmp150
        tmp152 = tmp62 + tmp151
        tmp154 = tmp153.to(tl.float32)
        tmp156 = tmp155 / tmp20
        tmp157 = tmp156 + tmp22
        tmp158 = libdevice.rsqrt(tmp157)
        tmp159 = tmp154 * tmp158
        tmp161 = tmp160.to(tl.float32)
        tmp162 = tmp159 * tmp161
        tmp163 = tmp162.to(tl.float32)
        tmp167 = tmp164 + tmp166
        tmp168 = tmp167.to(tl.float32)
        tmp169 = tmp168 - tmp35
        tmp170 = libdevice.exp(tmp169)
        tmp171 = tmp170 / tmp38
        tmp172 = tmp171.to(tl.float32)
        tmp173 = tmp163 * tmp172
        tmp174 = tmp152 + tmp173
        tmp178 = tmp175 + tmp177
        tmp179 = tmp178.to(tl.float32)
        tmp180 = tmp179 - tmp68
        tmp181 = libdevice.exp(tmp180)
        tmp182 = tmp181 / tmp71
        tmp183 = tmp182.to(tl.float32)
        tmp184 = tmp141 * tmp183
        tmp185 = tmp85 + tmp184
        tmp189 = tmp186 + tmp188
        tmp190 = tmp189.to(tl.float32)
        tmp191 = tmp190 - tmp68
        tmp192 = libdevice.exp(tmp191)
        tmp193 = tmp192 / tmp71
        tmp194 = tmp193.to(tl.float32)
        tmp195 = tmp163 * tmp194
        tmp196 = tmp185 + tmp195
        tmp200 = tmp197 + tmp199
        tmp201 = tmp200.to(tl.float32)
        tmp202 = tmp201 - tmp91
        tmp203 = libdevice.exp(tmp202)
        tmp204 = tmp203 / tmp94
        tmp205 = tmp204.to(tl.float32)
        tmp206 = tmp141 * tmp205
        tmp207 = tmp108 + tmp206
        tmp211 = tmp208 + tmp210
        tmp212 = tmp211.to(tl.float32)
        tmp213 = tmp212 - tmp91
        tmp214 = libdevice.exp(tmp213)
        tmp215 = tmp214 / tmp94
        tmp216 = tmp215.to(tl.float32)
        tmp217 = tmp163 * tmp216
        tmp218 = tmp207 + tmp217
        tmp222 = tmp219 + tmp221
        tmp223 = tmp222.to(tl.float32)
        tmp224 = tmp223 - tmp114
        tmp225 = libdevice.exp(tmp224)
        tmp226 = tmp225 / tmp117
        tmp227 = tmp226.to(tl.float32)
        tmp228 = tmp141 * tmp227
        tmp229 = tmp131 + tmp228
        tmp233 = tmp230 + tmp232
        tmp234 = tmp233.to(tl.float32)
        tmp235 = tmp234 - tmp114
        tmp236 = libdevice.exp(tmp235)
        tmp237 = tmp236 / tmp117
        tmp238 = tmp237.to(tl.float32)
        tmp239 = tmp163 * tmp238
        tmp240 = tmp229 + tmp239
        tmp241 = tmp240.to(tl.float32)
        tmp242 = tmp241 * tmp241
        tmp243 = tl.broadcast_to(tmp242, [XBLOCK, R0_BLOCK])
        tmp245 = _tmp244 + tmp243
        _tmp244 = tl.where(r0_mask & xmask, tmp245, _tmp244)
        tmp246 = tmp218.to(tl.float32)
        tmp247 = tmp246 * tmp246
        tmp248 = tl.broadcast_to(tmp247, [XBLOCK, R0_BLOCK])
        tmp250 = _tmp249 + tmp248
        _tmp249 = tl.where(r0_mask & xmask, tmp250, _tmp249)
        tmp251 = tmp196.to(tl.float32)
        tmp252 = tmp251 * tmp251
        tmp253 = tl.broadcast_to(tmp252, [XBLOCK, R0_BLOCK])
        tmp255 = _tmp254 + tmp253
        _tmp254 = tl.where(r0_mask & xmask, tmp255, _tmp254)
        tmp256 = tmp174.to(tl.float32)
        tmp257 = tmp256 * tmp256
        tmp258 = tl.broadcast_to(tmp257, [XBLOCK, R0_BLOCK])
        tmp260 = _tmp259 + tmp258
        _tmp259 = tl.where(r0_mask & xmask, tmp260, _tmp259)
        tl.store(in_out_ptr0 + (r0_1 + 4096 * x0), tmp174, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 4096 * x0), tmp196, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 4096 * x0), tmp218, r0_mask & xmask)
        tl.store(in_out_ptr3 + (r0_1 + 4096 * x0), tmp240, r0_mask & xmask)
    tmp244 = tl.sum(_tmp244, 1)[:, None]
    tmp249 = tl.sum(_tmp249, 1)[:, None]
    tmp254 = tl.sum(_tmp254, 1)[:, None]
    tmp259 = tl.sum(_tmp259, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp261 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp262 = tl.load(
            in_out_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp270 = tl.load(
            in_ptr13 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp275 = tl.load(
            in_out_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp281 = tl.load(
            in_ptr14 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp286 = tl.load(
            in_out_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp292 = tl.load(
            in_ptr15 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp297 = tl.load(
            in_out_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp303 = tl.load(
            in_ptr16 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp263 = tmp262.to(tl.float32)
        tmp264 = 4096.0
        tmp265 = tmp259 / tmp264
        tmp266 = 9.999999974752427e-07
        tmp267 = tmp265 + tmp266
        tmp268 = libdevice.rsqrt(tmp267)
        tmp269 = tmp263 * tmp268
        tmp271 = tmp270.to(tl.float32)
        tmp272 = tmp269 * tmp271
        tmp273 = tmp272.to(tl.float32)
        tmp274 = tmp261 + tmp273
        tmp276 = tmp275.to(tl.float32)
        tmp277 = tmp254 / tmp264
        tmp278 = tmp277 + tmp266
        tmp279 = libdevice.rsqrt(tmp278)
        tmp280 = tmp276 * tmp279
        tmp282 = tmp281.to(tl.float32)
        tmp283 = tmp280 * tmp282
        tmp284 = tmp283.to(tl.float32)
        tmp285 = tmp261 + tmp284
        tmp287 = tmp286.to(tl.float32)
        tmp288 = tmp249 / tmp264
        tmp289 = tmp288 + tmp266
        tmp290 = libdevice.rsqrt(tmp289)
        tmp291 = tmp287 * tmp290
        tmp293 = tmp292.to(tl.float32)
        tmp294 = tmp291 * tmp293
        tmp295 = tmp294.to(tl.float32)
        tmp296 = tmp261 + tmp295
        tmp298 = tmp297.to(tl.float32)
        tmp299 = tmp244 / tmp264
        tmp300 = tmp299 + tmp266
        tmp301 = libdevice.rsqrt(tmp300)
        tmp302 = tmp298 * tmp301
        tmp304 = tmp303.to(tl.float32)
        tmp305 = tmp302 * tmp304
        tmp306 = tmp305.to(tl.float32)
        tmp307 = tmp261 + tmp306
        tl.store(in_out_ptr0 + (r0_1 + 4096 * x0), tmp274, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 4096 * x0), tmp285, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 4096 * x0), tmp296, r0_mask & xmask)
        tl.store(in_out_ptr3 + (r0_1 + 4096 * x0), tmp307, r0_mask & xmask)


@triton.jit
def stats5(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 4
    tmp0 = tl.load(in_ptr0 + (5 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp1 = tl.load(in_ptr1 + (5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp4 = tl.load(in_ptr0 + (1 + 5 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp5 = tl.load(in_ptr1 + (1 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp9 = tl.load(in_ptr0 + (2 + 5 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp10 = tl.load(in_ptr1 + (2 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp14 = tl.load(in_ptr0 + (3 + 5 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp15 = tl.load(in_ptr1 + (3 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp19 = tl.load(in_ptr0 + (4 + 5 * x2), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp20 = tl.load(in_ptr1 + (4 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tl.maximum(tmp3, tmp7)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tl.maximum(tmp8, tmp12)
    tmp16 = tmp14 + tmp15
    tmp17 = tmp16.to(tl.float32)
    tmp18 = tl.maximum(tmp13, tmp17)
    tmp21 = tmp19 + tmp20
    tmp22 = tmp21.to(tl.float32)
    tmp23 = tl.maximum(tmp18, tmp22)
    tmp24 = tmp3 - tmp23
    tmp25 = libdevice.exp(tmp24)
    tmp26 = tmp7 - tmp23
    tmp27 = libdevice.exp(tmp26)
    tmp28 = tmp25 + tmp27
    tmp29 = tmp12 - tmp23
    tmp30 = libdevice.exp(tmp29)
    tmp31 = tmp28 + tmp30
    tmp32 = tmp17 - tmp23
    tmp33 = libdevice.exp(tmp32)
    tmp34 = tmp31 + tmp33
    tmp35 = tmp22 - tmp23
    tmp36 = libdevice.exp(tmp35)
    tmp37 = tmp34 + tmp36
    tl.store(out_ptr0 + (x2), tmp23, xmask)
    tl.store(out_ptr1 + (x2), tmp37, xmask)


@triton.jit
def mix5(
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
    in_ptr10,
    in_ptr11,
    in_ptr12,
    in_ptr13,
    in_ptr14,
    in_ptr15,
    in_ptr16,
    in_ptr17,
    in_ptr18,
    out_ptr4,
    out_ptr5,
    out_ptr6,
    out_ptr7,
    out_ptr12,
    out_ptr13,
    out_ptr14,
    out_ptr15,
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
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp12 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp18 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp19 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask & xmask, tmp23, _tmp22)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    tmp36 = tl.load(in_ptr5 + (20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp37 = tl.load(in_ptr6 + (0)).to(tl.float32)
    tmp38 = tl.broadcast_to(tmp37, [XBLOCK, R0_BLOCK])
    tmp41 = tl.load(in_ptr7 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr8 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr5 + (1 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp59 = tl.load(in_ptr6 + (1)).to(tl.float32)
    tmp60 = tl.broadcast_to(tmp59, [XBLOCK, R0_BLOCK])
    tmp69 = tl.load(in_ptr5 + (5 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp70 = tl.load(in_ptr6 + (5)).to(tl.float32)
    tmp71 = tl.broadcast_to(tmp70, [XBLOCK, R0_BLOCK])
    tmp74 = tl.load(in_ptr7 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr8 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp81 = tl.load(in_ptr5 + (6 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp82 = tl.load(in_ptr6 + (6)).to(tl.float32)
    tmp83 = tl.broadcast_to(tmp82, [XBLOCK, R0_BLOCK])
    tmp92 = tl.load(in_ptr5 + (10 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp93 = tl.load(in_ptr6 + (10)).to(tl.float32)
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK, R0_BLOCK])
    tmp97 = tl.load(in_ptr7 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp100 = tl.load(in_ptr8 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp104 = tl.load(in_ptr5 + (11 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp105 = tl.load(in_ptr6 + (11)).to(tl.float32)
    tmp106 = tl.broadcast_to(tmp105, [XBLOCK, R0_BLOCK])
    tmp115 = tl.load(in_ptr5 + (15 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp116 = tl.load(in_ptr6 + (15)).to(tl.float32)
    tmp117 = tl.broadcast_to(tmp116, [XBLOCK, R0_BLOCK])
    tmp120 = tl.load(in_ptr7 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp123 = tl.load(in_ptr8 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp127 = tl.load(in_ptr5 + (16 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp128 = tl.load(in_ptr6 + (16)).to(tl.float32)
    tmp129 = tl.broadcast_to(tmp128, [XBLOCK, R0_BLOCK])
    tmp148 = tl.load(in_ptr5 + (2 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp149 = tl.load(in_ptr6 + (2)).to(tl.float32)
    tmp150 = tl.broadcast_to(tmp149, [XBLOCK, R0_BLOCK])
    tmp169 = tl.load(in_ptr5 + (3 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp170 = tl.load(in_ptr6 + (3)).to(tl.float32)
    tmp171 = tl.broadcast_to(tmp170, [XBLOCK, R0_BLOCK])
    tmp180 = tl.load(in_ptr5 + (7 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp181 = tl.load(in_ptr6 + (7)).to(tl.float32)
    tmp182 = tl.broadcast_to(tmp181, [XBLOCK, R0_BLOCK])
    tmp191 = tl.load(in_ptr5 + (8 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp192 = tl.load(in_ptr6 + (8)).to(tl.float32)
    tmp193 = tl.broadcast_to(tmp192, [XBLOCK, R0_BLOCK])
    tmp202 = tl.load(in_ptr5 + (12 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp203 = tl.load(in_ptr6 + (12)).to(tl.float32)
    tmp204 = tl.broadcast_to(tmp203, [XBLOCK, R0_BLOCK])
    tmp213 = tl.load(in_ptr5 + (13 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp214 = tl.load(in_ptr6 + (13)).to(tl.float32)
    tmp215 = tl.broadcast_to(tmp214, [XBLOCK, R0_BLOCK])
    tmp224 = tl.load(in_ptr5 + (17 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp225 = tl.load(in_ptr6 + (17)).to(tl.float32)
    tmp226 = tl.broadcast_to(tmp225, [XBLOCK, R0_BLOCK])
    tmp235 = tl.load(in_ptr5 + (18 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp236 = tl.load(in_ptr6 + (18)).to(tl.float32)
    tmp237 = tl.broadcast_to(tmp236, [XBLOCK, R0_BLOCK])
    tmp248 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp257 = tl.load(in_ptr5 + (9 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp258 = tl.load(in_ptr6 + (9)).to(tl.float32)
    tmp259 = tl.broadcast_to(tmp258, [XBLOCK, R0_BLOCK])
    tmp269 = tl.load(in_ptr5 + (14 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp270 = tl.load(in_ptr6 + (14)).to(tl.float32)
    tmp271 = tl.broadcast_to(tmp270, [XBLOCK, R0_BLOCK])
    tmp281 = tl.load(in_ptr5 + (19 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp282 = tl.load(in_ptr6 + (19)).to(tl.float32)
    tmp283 = tl.broadcast_to(tmp282, [XBLOCK, R0_BLOCK])
    tmp293 = tl.load(in_ptr5 + (4 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp294 = tl.load(in_ptr6 + (4)).to(tl.float32)
    tmp295 = tl.broadcast_to(tmp294, [XBLOCK, R0_BLOCK])
    _tmp307 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp311 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp315 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp319 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp24 = tl.load(
            in_ptr0 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp32 = tl.load(
            in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp48 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp54 = tl.load(
            in_ptr9 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp138 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp144 = tl.load(
            in_ptr10 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp159 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp165 = tl.load(
            in_ptr11 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp246 = tl.load(
            in_ptr12 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp253 = tl.load(
            in_ptr14 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = 4096.0
        tmp27 = tmp4 / tmp26
        tmp28 = 9.999999974752427e-07
        tmp29 = tmp27 + tmp28
        tmp30 = libdevice.rsqrt(tmp29)
        tmp31 = tmp25 * tmp30
        tmp33 = tmp32.to(tl.float32)
        tmp34 = tmp31 * tmp33
        tmp35 = tmp34.to(tl.float32)
        tmp39 = tmp36 + tmp38
        tmp40 = tmp39.to(tl.float32)
        tmp42 = tmp40 - tmp41
        tmp43 = libdevice.exp(tmp42)
        tmp45 = tmp43 / tmp44
        tmp46 = tmp45.to(tl.float32)
        tmp47 = tmp35 * tmp46
        tmp49 = tmp48.to(tl.float32)
        tmp50 = tmp22 / tmp26
        tmp51 = tmp50 + tmp28
        tmp52 = libdevice.rsqrt(tmp51)
        tmp53 = tmp49 * tmp52
        tmp55 = tmp54.to(tl.float32)
        tmp56 = tmp53 * tmp55
        tmp57 = tmp56.to(tl.float32)
        tmp61 = tmp58 + tmp60
        tmp62 = tmp61.to(tl.float32)
        tmp63 = tmp62 - tmp41
        tmp64 = libdevice.exp(tmp63)
        tmp65 = tmp64 / tmp44
        tmp66 = tmp65.to(tl.float32)
        tmp67 = tmp57 * tmp66
        tmp68 = tmp47 + tmp67
        tmp72 = tmp69 + tmp71
        tmp73 = tmp72.to(tl.float32)
        tmp75 = tmp73 - tmp74
        tmp76 = libdevice.exp(tmp75)
        tmp78 = tmp76 / tmp77
        tmp79 = tmp78.to(tl.float32)
        tmp80 = tmp35 * tmp79
        tmp84 = tmp81 + tmp83
        tmp85 = tmp84.to(tl.float32)
        tmp86 = tmp85 - tmp74
        tmp87 = libdevice.exp(tmp86)
        tmp88 = tmp87 / tmp77
        tmp89 = tmp88.to(tl.float32)
        tmp90 = tmp57 * tmp89
        tmp91 = tmp80 + tmp90
        tmp95 = tmp92 + tmp94
        tmp96 = tmp95.to(tl.float32)
        tmp98 = tmp96 - tmp97
        tmp99 = libdevice.exp(tmp98)
        tmp101 = tmp99 / tmp100
        tmp102 = tmp101.to(tl.float32)
        tmp103 = tmp35 * tmp102
        tmp107 = tmp104 + tmp106
        tmp108 = tmp107.to(tl.float32)
        tmp109 = tmp108 - tmp97
        tmp110 = libdevice.exp(tmp109)
        tmp111 = tmp110 / tmp100
        tmp112 = tmp111.to(tl.float32)
        tmp113 = tmp57 * tmp112
        tmp114 = tmp103 + tmp113
        tmp118 = tmp115 + tmp117
        tmp119 = tmp118.to(tl.float32)
        tmp121 = tmp119 - tmp120
        tmp122 = libdevice.exp(tmp121)
        tmp124 = tmp122 / tmp123
        tmp125 = tmp124.to(tl.float32)
        tmp126 = tmp35 * tmp125
        tmp130 = tmp127 + tmp129
        tmp131 = tmp130.to(tl.float32)
        tmp132 = tmp131 - tmp120
        tmp133 = libdevice.exp(tmp132)
        tmp134 = tmp133 / tmp123
        tmp135 = tmp134.to(tl.float32)
        tmp136 = tmp57 * tmp135
        tmp137 = tmp126 + tmp136
        tmp139 = tmp138.to(tl.float32)
        tmp140 = tmp10 / tmp26
        tmp141 = tmp140 + tmp28
        tmp142 = libdevice.rsqrt(tmp141)
        tmp143 = tmp139 * tmp142
        tmp145 = tmp144.to(tl.float32)
        tmp146 = tmp143 * tmp145
        tmp147 = tmp146.to(tl.float32)
        tmp151 = tmp148 + tmp150
        tmp152 = tmp151.to(tl.float32)
        tmp153 = tmp152 - tmp41
        tmp154 = libdevice.exp(tmp153)
        tmp155 = tmp154 / tmp44
        tmp156 = tmp155.to(tl.float32)
        tmp157 = tmp147 * tmp156
        tmp158 = tmp68 + tmp157
        tmp160 = tmp159.to(tl.float32)
        tmp161 = tmp16 / tmp26
        tmp162 = tmp161 + tmp28
        tmp163 = libdevice.rsqrt(tmp162)
        tmp164 = tmp160 * tmp163
        tmp166 = tmp165.to(tl.float32)
        tmp167 = tmp164 * tmp166
        tmp168 = tmp167.to(tl.float32)
        tmp172 = tmp169 + tmp171
        tmp173 = tmp172.to(tl.float32)
        tmp174 = tmp173 - tmp41
        tmp175 = libdevice.exp(tmp174)
        tmp176 = tmp175 / tmp44
        tmp177 = tmp176.to(tl.float32)
        tmp178 = tmp168 * tmp177
        tmp179 = tmp158 + tmp178
        tmp183 = tmp180 + tmp182
        tmp184 = tmp183.to(tl.float32)
        tmp185 = tmp184 - tmp74
        tmp186 = libdevice.exp(tmp185)
        tmp187 = tmp186 / tmp77
        tmp188 = tmp187.to(tl.float32)
        tmp189 = tmp147 * tmp188
        tmp190 = tmp91 + tmp189
        tmp194 = tmp191 + tmp193
        tmp195 = tmp194.to(tl.float32)
        tmp196 = tmp195 - tmp74
        tmp197 = libdevice.exp(tmp196)
        tmp198 = tmp197 / tmp77
        tmp199 = tmp198.to(tl.float32)
        tmp200 = tmp168 * tmp199
        tmp201 = tmp190 + tmp200
        tmp205 = tmp202 + tmp204
        tmp206 = tmp205.to(tl.float32)
        tmp207 = tmp206 - tmp97
        tmp208 = libdevice.exp(tmp207)
        tmp209 = tmp208 / tmp100
        tmp210 = tmp209.to(tl.float32)
        tmp211 = tmp147 * tmp210
        tmp212 = tmp114 + tmp211
        tmp216 = tmp213 + tmp215
        tmp217 = tmp216.to(tl.float32)
        tmp218 = tmp217 - tmp97
        tmp219 = libdevice.exp(tmp218)
        tmp220 = tmp219 / tmp100
        tmp221 = tmp220.to(tl.float32)
        tmp222 = tmp168 * tmp221
        tmp223 = tmp212 + tmp222
        tmp227 = tmp224 + tmp226
        tmp228 = tmp227.to(tl.float32)
        tmp229 = tmp228 - tmp120
        tmp230 = libdevice.exp(tmp229)
        tmp231 = tmp230 / tmp123
        tmp232 = tmp231.to(tl.float32)
        tmp233 = tmp147 * tmp232
        tmp234 = tmp137 + tmp233
        tmp238 = tmp235 + tmp237
        tmp239 = tmp238.to(tl.float32)
        tmp240 = tmp239 - tmp120
        tmp241 = libdevice.exp(tmp240)
        tmp242 = tmp241 / tmp123
        tmp243 = tmp242.to(tl.float32)
        tmp244 = tmp168 * tmp243
        tmp245 = tmp234 + tmp244
        tmp247 = tmp246.to(tl.float32)
        tmp249 = tmp248 / tmp26
        tmp250 = tmp249 + tmp28
        tmp251 = libdevice.rsqrt(tmp250)
        tmp252 = tmp247 * tmp251
        tmp254 = tmp253.to(tl.float32)
        tmp255 = tmp252 * tmp254
        tmp256 = tmp255.to(tl.float32)
        tmp260 = tmp257 + tmp259
        tmp261 = tmp260.to(tl.float32)
        tmp262 = tmp261 - tmp74
        tmp263 = libdevice.exp(tmp262)
        tmp264 = tmp263 / tmp77
        tmp265 = tmp264.to(tl.float32)
        tmp266 = tmp256 * tmp265
        tmp267 = tmp201 + tmp266
        tmp268 = tmp267.to(tl.float32)
        tmp272 = tmp269 + tmp271
        tmp273 = tmp272.to(tl.float32)
        tmp274 = tmp273 - tmp97
        tmp275 = libdevice.exp(tmp274)
        tmp276 = tmp275 / tmp100
        tmp277 = tmp276.to(tl.float32)
        tmp278 = tmp256 * tmp277
        tmp279 = tmp223 + tmp278
        tmp280 = tmp279.to(tl.float32)
        tmp284 = tmp281 + tmp283
        tmp285 = tmp284.to(tl.float32)
        tmp286 = tmp285 - tmp120
        tmp287 = libdevice.exp(tmp286)
        tmp288 = tmp287 / tmp123
        tmp289 = tmp288.to(tl.float32)
        tmp290 = tmp256 * tmp289
        tmp291 = tmp245 + tmp290
        tmp292 = tmp291.to(tl.float32)
        tmp296 = tmp293 + tmp295
        tmp297 = tmp296.to(tl.float32)
        tmp298 = tmp297 - tmp41
        tmp299 = libdevice.exp(tmp298)
        tmp300 = tmp299 / tmp44
        tmp301 = tmp300.to(tl.float32)
        tmp302 = tmp256 * tmp301
        tmp303 = tmp179 + tmp302
        tmp304 = tmp303.to(tl.float32)
        tmp305 = tmp292 * tmp292
        tmp306 = tl.broadcast_to(tmp305, [XBLOCK, R0_BLOCK])
        tmp308 = _tmp307 + tmp306
        _tmp307 = tl.where(r0_mask & xmask, tmp308, _tmp307)
        tmp309 = tmp280 * tmp280
        tmp310 = tl.broadcast_to(tmp309, [XBLOCK, R0_BLOCK])
        tmp312 = _tmp311 + tmp310
        _tmp311 = tl.where(r0_mask & xmask, tmp312, _tmp311)
        tmp313 = tmp268 * tmp268
        tmp314 = tl.broadcast_to(tmp313, [XBLOCK, R0_BLOCK])
        tmp316 = _tmp315 + tmp314
        _tmp315 = tl.where(r0_mask & xmask, tmp316, _tmp315)
        tmp317 = tmp304 * tmp304
        tmp318 = tl.broadcast_to(tmp317, [XBLOCK, R0_BLOCK])
        tmp320 = _tmp319 + tmp318
        _tmp319 = tl.where(r0_mask & xmask, tmp320, _tmp319)
        tl.store(out_ptr4 + (r0_1 + 4096 * x0), tmp268, r0_mask & xmask)
        tl.store(out_ptr5 + (r0_1 + 4096 * x0), tmp280, r0_mask & xmask)
        tl.store(out_ptr6 + (r0_1 + 4096 * x0), tmp292, r0_mask & xmask)
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp304, r0_mask & xmask)
    tmp307 = tl.sum(_tmp307, 1)[:, None]
    tmp311 = tl.sum(_tmp311, 1)[:, None]
    tmp315 = tl.sum(_tmp315, 1)[:, None]
    tmp319 = tl.sum(_tmp319, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp321 = tl.load(
            in_ptr12 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp322 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp329 = tl.load(
            in_ptr15 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp334 = tl.load(
            out_ptr4 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp339 = tl.load(
            in_ptr16 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp344 = tl.load(
            out_ptr5 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp349 = tl.load(
            in_ptr17 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp354 = tl.load(
            out_ptr6 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp359 = tl.load(
            in_ptr18 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp323 = 4096.0
        tmp324 = tmp319 / tmp323
        tmp325 = 9.999999974752427e-07
        tmp326 = tmp324 + tmp325
        tmp327 = libdevice.rsqrt(tmp326)
        tmp328 = tmp322 * tmp327
        tmp330 = tmp329.to(tl.float32)
        tmp331 = tmp328 * tmp330
        tmp332 = tmp331.to(tl.float32)
        tmp333 = tmp321 + tmp332
        tmp335 = tmp315 / tmp323
        tmp336 = tmp335 + tmp325
        tmp337 = libdevice.rsqrt(tmp336)
        tmp338 = tmp334 * tmp337
        tmp340 = tmp339.to(tl.float32)
        tmp341 = tmp338 * tmp340
        tmp342 = tmp341.to(tl.float32)
        tmp343 = tmp321 + tmp342
        tmp345 = tmp311 / tmp323
        tmp346 = tmp345 + tmp325
        tmp347 = libdevice.rsqrt(tmp346)
        tmp348 = tmp344 * tmp347
        tmp350 = tmp349.to(tl.float32)
        tmp351 = tmp348 * tmp350
        tmp352 = tmp351.to(tl.float32)
        tmp353 = tmp321 + tmp352
        tmp355 = tmp307 / tmp323
        tmp356 = tmp355 + tmp325
        tmp357 = libdevice.rsqrt(tmp356)
        tmp358 = tmp354 * tmp357
        tmp360 = tmp359.to(tl.float32)
        tmp361 = tmp358 * tmp360
        tmp362 = tmp361.to(tl.float32)
        tmp363 = tmp321 + tmp362
        tl.store(out_ptr12 + (r0_1 + 4096 * x0), tmp333, r0_mask & xmask)
        tl.store(out_ptr13 + (r0_1 + 4096 * x0), tmp343, r0_mask & xmask)
        tl.store(out_ptr14 + (r0_1 + 4096 * x0), tmp353, r0_mask & xmask)
        tl.store(out_ptr15 + (r0_1 + 4096 * x0), tmp363, r0_mask & xmask)


@triton.jit
def gelu5final(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x0 = xindex % 5
    x1 = xindex // 5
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
def mix5final(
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
    in_ptr10,
    in_ptr11,
    in_ptr12,
    in_ptr13,
    out_ptr6,
    out_ptr8,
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
    tmp0 = tl.load(in_ptr0 + (5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp1 = tl.load(in_ptr1 + (0)).to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, 1])
    tmp5 = tl.load(in_ptr0 + (1 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp6 = tl.load(in_ptr1 + (1)).to(tl.float32)
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, 1])
    tmp11 = tl.load(in_ptr0 + (2 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp12 = tl.load(in_ptr1 + (2)).to(tl.float32)
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, 1])
    tmp17 = tl.load(in_ptr0 + (3 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp18 = tl.load(in_ptr1 + (3)).to(tl.float32)
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, 1])
    tmp23 = tl.load(in_ptr0 + (4 + 5 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp24 = tl.load(in_ptr1 + (4)).to(tl.float32)
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, 1])
    tmp3 = tmp0 + tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp8 = tmp5 + tmp7
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tl.maximum(tmp4, tmp9)
    tmp14 = tmp11 + tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tl.maximum(tmp10, tmp15)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.maximum(tmp16, tmp21)
    tmp26 = tmp23 + tmp25
    tmp27 = tmp26.to(tl.float32)
    tmp28 = tl.maximum(tmp22, tmp27)
    tmp29 = tmp4 - tmp28
    tmp30 = libdevice.exp(tmp29)
    tmp31 = tmp9 - tmp28
    tmp32 = libdevice.exp(tmp31)
    tmp33 = tmp30 + tmp32
    tmp34 = tmp15 - tmp28
    tmp35 = libdevice.exp(tmp34)
    tmp36 = tmp33 + tmp35
    tmp37 = tmp21 - tmp28
    tmp38 = libdevice.exp(tmp37)
    tmp39 = tmp36 + tmp38
    tmp40 = tmp27 - tmp28
    tmp41 = libdevice.exp(tmp40)
    tmp42 = tmp39 + tmp41
    _tmp47 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp43 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp44 = tmp43.to(tl.float32)
        tmp45 = tmp44 * tmp44
        tmp46 = tl.broadcast_to(tmp45, [XBLOCK, R0_BLOCK])
        tmp48 = _tmp47 + tmp46
        _tmp47 = tl.where(r0_mask & xmask, tmp48, _tmp47)
    tmp47 = tl.sum(_tmp47, 1)[:, None]
    _tmp53 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp59 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp65 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp49 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp55 = tl.load(
            in_ptr4 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp61 = tl.load(
            in_ptr5 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp50 = tmp49.to(tl.float32)
        tmp51 = tmp50 * tmp50
        tmp52 = tl.broadcast_to(tmp51, [XBLOCK, R0_BLOCK])
        tmp54 = _tmp53 + tmp52
        _tmp53 = tl.where(r0_mask & xmask, tmp54, _tmp53)
        tmp56 = tmp55.to(tl.float32)
        tmp57 = tmp56 * tmp56
        tmp58 = tl.broadcast_to(tmp57, [XBLOCK, R0_BLOCK])
        tmp60 = _tmp59 + tmp58
        _tmp59 = tl.where(r0_mask & xmask, tmp60, _tmp59)
        tmp62 = tmp61.to(tl.float32)
        tmp63 = tmp62 * tmp62
        tmp64 = tl.broadcast_to(tmp63, [XBLOCK, R0_BLOCK])
        tmp66 = _tmp65 + tmp64
        _tmp65 = tl.where(r0_mask & xmask, tmp66, _tmp65)
    tmp53 = tl.sum(_tmp53, 1)[:, None]
    tmp59 = tl.sum(_tmp59, 1)[:, None]
    tmp65 = tl.sum(_tmp65, 1)[:, None]
    tmp79 = tl.load(in_ptr1 + (0)).to(tl.float32)
    tmp80 = tl.broadcast_to(tmp79, [XBLOCK, R0_BLOCK])
    tmp98 = tl.load(in_ptr1 + (1)).to(tl.float32)
    tmp99 = tl.broadcast_to(tmp98, [XBLOCK, R0_BLOCK])
    tmp118 = tl.load(in_ptr1 + (2)).to(tl.float32)
    tmp119 = tl.broadcast_to(tmp118, [XBLOCK, R0_BLOCK])
    tmp138 = tl.load(in_ptr1 + (3)).to(tl.float32)
    tmp139 = tl.broadcast_to(tmp138, [XBLOCK, R0_BLOCK])
    tmp150 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp159 = tl.load(in_ptr1 + (4)).to(tl.float32)
    tmp160 = tl.broadcast_to(tmp159, [XBLOCK, R0_BLOCK])
    _tmp172 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp67 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp75 = tl.load(
            in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp88 = tl.load(
            in_ptr5 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp94 = tl.load(
            in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp108 = tl.load(
            in_ptr3 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp114 = tl.load(
            in_ptr8 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp128 = tl.load(
            in_ptr4 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp134 = tl.load(
            in_ptr9 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp148 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp155 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp68 = tmp67.to(tl.float32)
        tmp69 = 4096.0
        tmp70 = tmp47 / tmp69
        tmp71 = 9.999999974752427e-07
        tmp72 = tmp70 + tmp71
        tmp73 = libdevice.rsqrt(tmp72)
        tmp74 = tmp68 * tmp73
        tmp76 = tmp75.to(tl.float32)
        tmp77 = tmp74 * tmp76
        tmp78 = tmp77.to(tl.float32)
        tmp81 = tmp0 + tmp80
        tmp82 = tmp81.to(tl.float32)
        tmp83 = tmp82 - tmp28
        tmp84 = libdevice.exp(tmp83)
        tmp85 = tmp84 / tmp42
        tmp86 = tmp85.to(tl.float32)
        tmp87 = tmp78 * tmp86
        tmp89 = tmp88.to(tl.float32)
        tmp90 = tmp65 / tmp69
        tmp91 = tmp90 + tmp71
        tmp92 = libdevice.rsqrt(tmp91)
        tmp93 = tmp89 * tmp92
        tmp95 = tmp94.to(tl.float32)
        tmp96 = tmp93 * tmp95
        tmp97 = tmp96.to(tl.float32)
        tmp100 = tmp5 + tmp99
        tmp101 = tmp100.to(tl.float32)
        tmp102 = tmp101 - tmp28
        tmp103 = libdevice.exp(tmp102)
        tmp104 = tmp103 / tmp42
        tmp105 = tmp104.to(tl.float32)
        tmp106 = tmp97 * tmp105
        tmp107 = tmp87 + tmp106
        tmp109 = tmp108.to(tl.float32)
        tmp110 = tmp53 / tmp69
        tmp111 = tmp110 + tmp71
        tmp112 = libdevice.rsqrt(tmp111)
        tmp113 = tmp109 * tmp112
        tmp115 = tmp114.to(tl.float32)
        tmp116 = tmp113 * tmp115
        tmp117 = tmp116.to(tl.float32)
        tmp120 = tmp11 + tmp119
        tmp121 = tmp120.to(tl.float32)
        tmp122 = tmp121 - tmp28
        tmp123 = libdevice.exp(tmp122)
        tmp124 = tmp123 / tmp42
        tmp125 = tmp124.to(tl.float32)
        tmp126 = tmp117 * tmp125
        tmp127 = tmp107 + tmp126
        tmp129 = tmp128.to(tl.float32)
        tmp130 = tmp59 / tmp69
        tmp131 = tmp130 + tmp71
        tmp132 = libdevice.rsqrt(tmp131)
        tmp133 = tmp129 * tmp132
        tmp135 = tmp134.to(tl.float32)
        tmp136 = tmp133 * tmp135
        tmp137 = tmp136.to(tl.float32)
        tmp140 = tmp17 + tmp139
        tmp141 = tmp140.to(tl.float32)
        tmp142 = tmp141 - tmp28
        tmp143 = libdevice.exp(tmp142)
        tmp144 = tmp143 / tmp42
        tmp145 = tmp144.to(tl.float32)
        tmp146 = tmp137 * tmp145
        tmp147 = tmp127 + tmp146
        tmp149 = tmp148.to(tl.float32)
        tmp151 = tmp150 / tmp69
        tmp152 = tmp151 + tmp71
        tmp153 = libdevice.rsqrt(tmp152)
        tmp154 = tmp149 * tmp153
        tmp156 = tmp155.to(tl.float32)
        tmp157 = tmp154 * tmp156
        tmp158 = tmp157.to(tl.float32)
        tmp161 = tmp23 + tmp160
        tmp162 = tmp161.to(tl.float32)
        tmp163 = tmp162 - tmp28
        tmp164 = libdevice.exp(tmp163)
        tmp165 = tmp164 / tmp42
        tmp166 = tmp165.to(tl.float32)
        tmp167 = tmp158 * tmp166
        tmp168 = tmp147 + tmp167
        tmp169 = tmp168.to(tl.float32)
        tmp170 = tmp169 * tmp169
        tmp171 = tl.broadcast_to(tmp170, [XBLOCK, R0_BLOCK])
        tmp173 = _tmp172 + tmp171
        _tmp172 = tl.where(r0_mask & xmask, tmp173, _tmp172)
        tl.store(out_ptr6 + (r0_1 + 4096 * x0), tmp169, r0_mask & xmask)
    tmp172 = tl.sum(_tmp172, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp174 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp175 = tl.load(
            out_ptr6 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp182 = tl.load(
            in_ptr13 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp176 = 4096.0
        tmp177 = tmp172 / tmp176
        tmp178 = 9.999999974752427e-07
        tmp179 = tmp177 + tmp178
        tmp180 = libdevice.rsqrt(tmp179)
        tmp181 = tmp175 * tmp180
        tmp183 = tmp182.to(tl.float32)
        tmp184 = tmp181 * tmp183
        tmp185 = tmp184.to(tl.float32)
        tmp186 = tmp174 + tmp185
        tl.store(out_ptr8 + (r0_1 + 4096 * x0), tmp186, r0_mask & xmask)
