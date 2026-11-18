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
def cross_mix_shared(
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
    out_ptr7,
    out_ptr8,
    out_ptr9,
    out_ptr10,
    out_ptr15,
    out_ptr16,
    out_ptr17,
    out_ptr18,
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
    tmp30 = tl.load(in_ptr4 + (12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp31 = tl.load(in_ptr5 + (0)).to(tl.float32)
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
    tmp35 = tl.load(in_ptr6 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr7 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr4 + (1 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp55 = tl.load(in_ptr5 + (1)).to(tl.float32)
    tmp56 = tl.broadcast_to(tmp55, [XBLOCK, R0_BLOCK])
    tmp65 = tl.load(in_ptr4 + (3 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp66 = tl.load(in_ptr5 + (3)).to(tl.float32)
    tmp67 = tl.broadcast_to(tmp66, [XBLOCK, R0_BLOCK])
    tmp70 = tl.load(in_ptr6 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr7 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp78 = tl.load(in_ptr4 + (4 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp79 = tl.load(in_ptr5 + (4)).to(tl.float32)
    tmp80 = tl.broadcast_to(tmp79, [XBLOCK, R0_BLOCK])
    tmp89 = tl.load(in_ptr4 + (6 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp90 = tl.load(in_ptr5 + (6)).to(tl.float32)
    tmp91 = tl.broadcast_to(tmp90, [XBLOCK, R0_BLOCK])
    tmp94 = tl.load(in_ptr6 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp97 = tl.load(in_ptr7 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp102 = tl.load(in_ptr4 + (7 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp103 = tl.load(in_ptr5 + (7)).to(tl.float32)
    tmp104 = tl.broadcast_to(tmp103, [XBLOCK, R0_BLOCK])
    tmp113 = tl.load(in_ptr4 + (9 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp114 = tl.load(in_ptr5 + (9)).to(tl.float32)
    tmp115 = tl.broadcast_to(tmp114, [XBLOCK, R0_BLOCK])
    tmp118 = tl.load(in_ptr6 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp121 = tl.load(in_ptr7 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp126 = tl.load(in_ptr4 + (10 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp127 = tl.load(in_ptr5 + (10)).to(tl.float32)
    tmp128 = tl.broadcast_to(tmp127, [XBLOCK, R0_BLOCK])
    tmp147 = tl.load(in_ptr4 + (5 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp148 = tl.load(in_ptr5 + (5)).to(tl.float32)
    tmp149 = tl.broadcast_to(tmp148, [XBLOCK, R0_BLOCK])
    tmp159 = tl.load(in_ptr4 + (8 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp160 = tl.load(in_ptr5 + (8)).to(tl.float32)
    tmp161 = tl.broadcast_to(tmp160, [XBLOCK, R0_BLOCK])
    tmp171 = tl.load(in_ptr4 + (11 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp172 = tl.load(in_ptr5 + (11)).to(tl.float32)
    tmp173 = tl.broadcast_to(tmp172, [XBLOCK, R0_BLOCK])
    tmp183 = tl.load(in_ptr4 + (2 + 12 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp184 = tl.load(in_ptr5 + (2)).to(tl.float32)
    tmp185 = tl.broadcast_to(tmp184, [XBLOCK, R0_BLOCK])
    _tmp197 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp201 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp205 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp209 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp44 = tl.load(
            in_ptr2 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp50 = tl.load(
            in_ptr8 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp137 = tl.load(
            in_ptr1 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp143 = tl.load(
            in_ptr9 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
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
        tmp42 = 0.0
        tmp43 = tmp41 + tmp42
        tmp45 = tmp44.to(tl.float32)
        tmp46 = tmp16 / tmp20
        tmp47 = tmp46 + tmp22
        tmp48 = libdevice.rsqrt(tmp47)
        tmp49 = tmp45 * tmp48
        tmp51 = tmp50.to(tl.float32)
        tmp52 = tmp49 * tmp51
        tmp53 = tmp52.to(tl.float32)
        tmp57 = tmp54 + tmp56
        tmp58 = tmp57.to(tl.float32)
        tmp59 = tmp58 - tmp35
        tmp60 = libdevice.exp(tmp59)
        tmp61 = tmp60 / tmp38
        tmp62 = tmp61.to(tl.float32)
        tmp63 = tmp53 * tmp62
        tmp64 = tmp43 + tmp63
        tmp68 = tmp65 + tmp67
        tmp69 = tmp68.to(tl.float32)
        tmp71 = tmp69 - tmp70
        tmp72 = libdevice.exp(tmp71)
        tmp74 = tmp72 / tmp73
        tmp75 = tmp74.to(tl.float32)
        tmp76 = tmp29 * tmp75
        tmp77 = tmp76 + tmp42
        tmp81 = tmp78 + tmp80
        tmp82 = tmp81.to(tl.float32)
        tmp83 = tmp82 - tmp70
        tmp84 = libdevice.exp(tmp83)
        tmp85 = tmp84 / tmp73
        tmp86 = tmp85.to(tl.float32)
        tmp87 = tmp53 * tmp86
        tmp88 = tmp77 + tmp87
        tmp92 = tmp89 + tmp91
        tmp93 = tmp92.to(tl.float32)
        tmp95 = tmp93 - tmp94
        tmp96 = libdevice.exp(tmp95)
        tmp98 = tmp96 / tmp97
        tmp99 = tmp98.to(tl.float32)
        tmp100 = tmp29 * tmp99
        tmp101 = tmp100 + tmp42
        tmp105 = tmp102 + tmp104
        tmp106 = tmp105.to(tl.float32)
        tmp107 = tmp106 - tmp94
        tmp108 = libdevice.exp(tmp107)
        tmp109 = tmp108 / tmp97
        tmp110 = tmp109.to(tl.float32)
        tmp111 = tmp53 * tmp110
        tmp112 = tmp101 + tmp111
        tmp116 = tmp113 + tmp115
        tmp117 = tmp116.to(tl.float32)
        tmp119 = tmp117 - tmp118
        tmp120 = libdevice.exp(tmp119)
        tmp122 = tmp120 / tmp121
        tmp123 = tmp122.to(tl.float32)
        tmp124 = tmp29 * tmp123
        tmp125 = tmp124 + tmp42
        tmp129 = tmp126 + tmp128
        tmp130 = tmp129.to(tl.float32)
        tmp131 = tmp130 - tmp118
        tmp132 = libdevice.exp(tmp131)
        tmp133 = tmp132 / tmp121
        tmp134 = tmp133.to(tl.float32)
        tmp135 = tmp53 * tmp134
        tmp136 = tmp125 + tmp135
        tmp138 = tmp137.to(tl.float32)
        tmp139 = tmp10 / tmp20
        tmp140 = tmp139 + tmp22
        tmp141 = libdevice.rsqrt(tmp140)
        tmp142 = tmp138 * tmp141
        tmp144 = tmp143.to(tl.float32)
        tmp145 = tmp142 * tmp144
        tmp146 = tmp145.to(tl.float32)
        tmp150 = tmp147 + tmp149
        tmp151 = tmp150.to(tl.float32)
        tmp152 = tmp151 - tmp70
        tmp153 = libdevice.exp(tmp152)
        tmp154 = tmp153 / tmp73
        tmp155 = tmp154.to(tl.float32)
        tmp156 = tmp146 * tmp155
        tmp157 = tmp88 + tmp156
        tmp158 = tmp157.to(tl.float32)
        tmp162 = tmp159 + tmp161
        tmp163 = tmp162.to(tl.float32)
        tmp164 = tmp163 - tmp94
        tmp165 = libdevice.exp(tmp164)
        tmp166 = tmp165 / tmp97
        tmp167 = tmp166.to(tl.float32)
        tmp168 = tmp146 * tmp167
        tmp169 = tmp112 + tmp168
        tmp170 = tmp169.to(tl.float32)
        tmp174 = tmp171 + tmp173
        tmp175 = tmp174.to(tl.float32)
        tmp176 = tmp175 - tmp118
        tmp177 = libdevice.exp(tmp176)
        tmp178 = tmp177 / tmp121
        tmp179 = tmp178.to(tl.float32)
        tmp180 = tmp146 * tmp179
        tmp181 = tmp136 + tmp180
        tmp182 = tmp181.to(tl.float32)
        tmp186 = tmp183 + tmp185
        tmp187 = tmp186.to(tl.float32)
        tmp188 = tmp187 - tmp35
        tmp189 = libdevice.exp(tmp188)
        tmp190 = tmp189 / tmp38
        tmp191 = tmp190.to(tl.float32)
        tmp192 = tmp146 * tmp191
        tmp193 = tmp64 + tmp192
        tmp194 = tmp193.to(tl.float32)
        tmp195 = tmp182 * tmp182
        tmp196 = tl.broadcast_to(tmp195, [XBLOCK, R0_BLOCK])
        tmp198 = _tmp197 + tmp196
        _tmp197 = tl.where(r0_mask & xmask, tmp198, _tmp197)
        tmp199 = tmp170 * tmp170
        tmp200 = tl.broadcast_to(tmp199, [XBLOCK, R0_BLOCK])
        tmp202 = _tmp201 + tmp200
        _tmp201 = tl.where(r0_mask & xmask, tmp202, _tmp201)
        tmp203 = tmp158 * tmp158
        tmp204 = tl.broadcast_to(tmp203, [XBLOCK, R0_BLOCK])
        tmp206 = _tmp205 + tmp204
        _tmp205 = tl.where(r0_mask & xmask, tmp206, _tmp205)
        tmp207 = tmp194 * tmp194
        tmp208 = tl.broadcast_to(tmp207, [XBLOCK, R0_BLOCK])
        tmp210 = _tmp209 + tmp208
        _tmp209 = tl.where(r0_mask & xmask, tmp210, _tmp209)
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp158, r0_mask & xmask)
        tl.store(out_ptr8 + (r0_1 + 4096 * x0), tmp170, r0_mask & xmask)
        tl.store(out_ptr9 + (r0_1 + 4096 * x0), tmp182, r0_mask & xmask)
        tl.store(out_ptr10 + (r0_1 + 4096 * x0), tmp194, r0_mask & xmask)
    tmp197 = tl.sum(_tmp197, 1)[:, None]
    tmp201 = tl.sum(_tmp201, 1)[:, None]
    tmp205 = tl.sum(_tmp205, 1)[:, None]
    tmp209 = tl.sum(_tmp209, 1)[:, None]
    tmp212 = tl.load(in_ptr11 + (0)).to(tl.float32)
    tmp213 = tl.broadcast_to(tmp212, [XBLOCK, R0_BLOCK])
    tmp228 = tl.load(in_ptr11 + (1)).to(tl.float32)
    tmp229 = tl.broadcast_to(tmp228, [XBLOCK, R0_BLOCK])
    tmp242 = tl.load(in_ptr11 + (2)).to(tl.float32)
    tmp243 = tl.broadcast_to(tmp242, [XBLOCK, R0_BLOCK])
    tmp256 = tl.load(in_ptr11 + (3)).to(tl.float32)
    tmp257 = tl.broadcast_to(tmp256, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp211 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp215 = tl.load(
            out_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp222 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp231 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp236 = tl.load(
            in_ptr13 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp245 = tl.load(
            out_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp250 = tl.load(
            in_ptr14 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp259 = tl.load(
            out_ptr9 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp264 = tl.load(
            in_ptr15 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp214 = libdevice.tanh(tmp213)
        tmp216 = 4096.0
        tmp217 = tmp209 / tmp216
        tmp218 = 9.999999974752427e-07
        tmp219 = tmp217 + tmp218
        tmp220 = libdevice.rsqrt(tmp219)
        tmp221 = tmp215 * tmp220
        tmp223 = tmp222.to(tl.float32)
        tmp224 = tmp221 * tmp223
        tmp225 = tmp224.to(tl.float32)
        tmp226 = tmp214 * tmp225
        tmp227 = tmp211 + tmp226
        tmp230 = libdevice.tanh(tmp229)
        tmp232 = tmp205 / tmp216
        tmp233 = tmp232 + tmp218
        tmp234 = libdevice.rsqrt(tmp233)
        tmp235 = tmp231 * tmp234
        tmp237 = tmp236.to(tl.float32)
        tmp238 = tmp235 * tmp237
        tmp239 = tmp238.to(tl.float32)
        tmp240 = tmp230 * tmp239
        tmp241 = tmp211 + tmp240
        tmp244 = libdevice.tanh(tmp243)
        tmp246 = tmp201 / tmp216
        tmp247 = tmp246 + tmp218
        tmp248 = libdevice.rsqrt(tmp247)
        tmp249 = tmp245 * tmp248
        tmp251 = tmp250.to(tl.float32)
        tmp252 = tmp249 * tmp251
        tmp253 = tmp252.to(tl.float32)
        tmp254 = tmp244 * tmp253
        tmp255 = tmp211 + tmp254
        tmp258 = libdevice.tanh(tmp257)
        tmp260 = tmp197 / tmp216
        tmp261 = tmp260 + tmp218
        tmp262 = libdevice.rsqrt(tmp261)
        tmp263 = tmp259 * tmp262
        tmp265 = tmp264.to(tl.float32)
        tmp266 = tmp263 * tmp265
        tmp267 = tmp266.to(tl.float32)
        tmp268 = tmp258 * tmp267
        tmp269 = tmp211 + tmp268
        tl.store(out_ptr15 + (r0_1 + 4096 * x0), tmp227, r0_mask & xmask)
        tl.store(out_ptr16 + (r0_1 + 4096 * x0), tmp241, r0_mask & xmask)
        tl.store(out_ptr17 + (r0_1 + 4096 * x0), tmp255, r0_mask & xmask)
        tl.store(out_ptr18 + (r0_1 + 4096 * x0), tmp269, r0_mask & xmask)
