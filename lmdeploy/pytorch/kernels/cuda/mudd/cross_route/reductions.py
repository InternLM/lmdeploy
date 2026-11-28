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
def cross_norm(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 4096
    x0 = xindex % 4096
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp2 = tmp0 * tmp1
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x2), tmp4, xmask)


@triton.jit
def cross_mix_3(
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
    out_ptr7,
    out_ptr8,
    out_ptr9,
    out_ptr10,
    out_ptr12,
    out_ptr14,
    out_ptr16,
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
        tmp195 = tmp194 * tmp194
        tmp196 = tl.broadcast_to(tmp195, [XBLOCK, R0_BLOCK])
        tmp198 = _tmp197 + tmp196
        _tmp197 = tl.where(r0_mask & xmask, tmp198, _tmp197)
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp158, r0_mask & xmask)
        tl.store(out_ptr8 + (r0_1 + 4096 * x0), tmp170, r0_mask & xmask)
        tl.store(out_ptr9 + (r0_1 + 4096 * x0), tmp182, r0_mask & xmask)
        tl.store(out_ptr10 + (r0_1 + 4096 * x0), tmp194, r0_mask & xmask)
    tmp197 = tl.sum(_tmp197, 1)[:, None]
    tmp200 = tl.load(in_ptr11 + (0)).to(tl.float32)
    tmp201 = tl.broadcast_to(tmp200, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp199 = tl.load(
            in_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp203 = tl.load(
            out_ptr10 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp210 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp202 = libdevice.tanh(tmp201)
        tmp204 = 4096.0
        tmp205 = tmp197 / tmp204
        tmp206 = 9.999999974752427e-07
        tmp207 = tmp205 + tmp206
        tmp208 = libdevice.rsqrt(tmp207)
        tmp209 = tmp203 * tmp208
        tmp211 = tmp210.to(tl.float32)
        tmp212 = tmp209 * tmp211
        tmp213 = tmp212.to(tl.float32)
        tmp214 = tmp202 * tmp213
        tmp215 = tmp199 + tmp214
        tl.store(out_ptr12 + (r0_1 + 4096 * x0), tmp215, r0_mask & xmask)
    _tmp219 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp216 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp217 = tmp216 * tmp216
        tl.broadcast_to(tmp217, [XBLOCK, R0_BLOCK])
        tmp220 = tl.fma(tmp216, tmp216, _tmp219)
        _tmp219 = tl.where(r0_mask & xmask, tmp220, _tmp219)
    tmp219 = tl.sum(_tmp219, 1)[:, None]
    tmp222 = tl.load(in_ptr11 + (1)).to(tl.float32)
    tmp223 = tl.broadcast_to(tmp222, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp221 = tl.load(
            in_ptr13 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp225 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp232 = tl.load(
            in_ptr14 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp224 = libdevice.tanh(tmp223)
        tmp226 = 4096.0
        tmp227 = tmp219 / tmp226
        tmp228 = 9.999999974752427e-07
        tmp229 = tmp227 + tmp228
        tmp230 = libdevice.rsqrt(tmp229)
        tmp231 = tmp225 * tmp230
        tmp233 = tmp232.to(tl.float32)
        tmp234 = tmp231 * tmp233
        tmp235 = tmp234.to(tl.float32)
        tmp236 = tmp224 * tmp235
        tmp237 = tmp221 + tmp236
        tl.store(out_ptr14 + (r0_1 + 4096 * x0), tmp237, r0_mask & xmask)
    _tmp241 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp238 = tl.load(
            out_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp239 = tmp238 * tmp238
        tl.broadcast_to(tmp239, [XBLOCK, R0_BLOCK])
        tmp242 = tl.fma(tmp238, tmp238, _tmp241)
        _tmp241 = tl.where(r0_mask & xmask, tmp242, _tmp241)
    tmp241 = tl.sum(_tmp241, 1)[:, None]
    tmp244 = tl.load(in_ptr11 + (2)).to(tl.float32)
    tmp245 = tl.broadcast_to(tmp244, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp243 = tl.load(
            in_ptr15 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp247 = tl.load(
            out_ptr8 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp254 = tl.load(
            in_ptr16 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp246 = libdevice.tanh(tmp245)
        tmp248 = 4096.0
        tmp249 = tmp241 / tmp248
        tmp250 = 9.999999974752427e-07
        tmp251 = tmp249 + tmp250
        tmp252 = libdevice.rsqrt(tmp251)
        tmp253 = tmp247 * tmp252
        tmp255 = tmp254.to(tl.float32)
        tmp256 = tmp253 * tmp255
        tmp257 = tmp256.to(tl.float32)
        tmp258 = tmp246 * tmp257
        tmp259 = tmp243 + tmp258
        tl.store(out_ptr16 + (r0_1 + 4096 * x0), tmp259, r0_mask & xmask)
    _tmp263 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp260 = tl.load(
            out_ptr9 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp261 = tmp260 * tmp260
        tl.broadcast_to(tmp261, [XBLOCK, R0_BLOCK])
        tmp264 = tl.fma(tmp260, tmp260, _tmp263)
        _tmp263 = tl.where(r0_mask & xmask, tmp264, _tmp263)
    tmp263 = tl.sum(_tmp263, 1)[:, None]
    tmp266 = tl.load(in_ptr11 + (3)).to(tl.float32)
    tmp267 = tl.broadcast_to(tmp266, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp265 = tl.load(
            in_ptr17 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp269 = tl.load(
            out_ptr9 + (r0_1 + 4096 * x0),
            r0_mask & xmask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp276 = tl.load(
            in_ptr18 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp268 = libdevice.tanh(tmp267)
        tmp270 = 4096.0
        tmp271 = tmp263 / tmp270
        tmp272 = 9.999999974752427e-07
        tmp273 = tmp271 + tmp272
        tmp274 = libdevice.rsqrt(tmp273)
        tmp275 = tmp269 * tmp274
        tmp277 = tmp276.to(tl.float32)
        tmp278 = tmp275 * tmp277
        tmp279 = tmp278.to(tl.float32)
        tmp280 = tmp268 * tmp279
        tmp281 = tmp265 + tmp280
        tl.store(out_ptr18 + (r0_1 + 4096 * x0), tmp281, r0_mask & xmask)


@triton.jit
def cross_mix_5(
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
    in_ptr19,
    in_ptr20,
    in_ptr21,
    in_ptr22,
    out_ptr5,
    out_ptr6,
    out_ptr7,
    out_ptr8,
    out_ptr10,
    out_ptr12,
    out_ptr14,
    out_ptr16,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    source_rows=None,
):
    r0_numel = 4096
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    source_row = x0 if source_rows is None else tl.load(source_rows + x0).to(tl.int64)
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp28 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp6 = tl.load(
            in_ptr1 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp12 = tl.load(
            in_ptr2 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp18 = tl.load(
            in_ptr3 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp24 = tl.load(
            in_ptr4 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask, tmp11, _tmp10)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask, tmp17, _tmp16)
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp19 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask, tmp23, _tmp22)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = tmp25 * tmp25
        tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
        tmp29 = _tmp28 + tmp27
        _tmp28 = tl.where(r0_mask, tmp29, _tmp28)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    tmp28 = tl.sum(_tmp28, 1)[:, None]
    tmp42 = tl.load(in_ptr6 + (20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp43 = tl.load(in_ptr7 + (0)).to(tl.float32)
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK, R0_BLOCK])
    tmp47 = tl.load(in_ptr8 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr9 + (4 * x0), xmask, eviction_policy='evict_last')
    tmp66 = tl.load(in_ptr6 + (1 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp67 = tl.load(in_ptr7 + (1)).to(tl.float32)
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK, R0_BLOCK])
    tmp77 = tl.load(in_ptr6 + (5 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp78 = tl.load(in_ptr7 + (5)).to(tl.float32)
    tmp79 = tl.broadcast_to(tmp78, [XBLOCK, R0_BLOCK])
    tmp82 = tl.load(in_ptr8 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr9 + (1 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp90 = tl.load(in_ptr6 + (6 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp91 = tl.load(in_ptr7 + (6)).to(tl.float32)
    tmp92 = tl.broadcast_to(tmp91, [XBLOCK, R0_BLOCK])
    tmp101 = tl.load(in_ptr6 + (10 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp102 = tl.load(in_ptr7 + (10)).to(tl.float32)
    tmp103 = tl.broadcast_to(tmp102, [XBLOCK, R0_BLOCK])
    tmp106 = tl.load(in_ptr8 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp109 = tl.load(in_ptr9 + (2 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp114 = tl.load(in_ptr6 + (11 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp115 = tl.load(in_ptr7 + (11)).to(tl.float32)
    tmp116 = tl.broadcast_to(tmp115, [XBLOCK, R0_BLOCK])
    tmp125 = tl.load(in_ptr6 + (15 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp126 = tl.load(in_ptr7 + (15)).to(tl.float32)
    tmp127 = tl.broadcast_to(tmp126, [XBLOCK, R0_BLOCK])
    tmp130 = tl.load(in_ptr8 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp133 = tl.load(in_ptr9 + (3 + 4 * x0), xmask, eviction_policy='evict_last')
    tmp138 = tl.load(in_ptr6 + (16 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp139 = tl.load(in_ptr7 + (16)).to(tl.float32)
    tmp140 = tl.broadcast_to(tmp139, [XBLOCK, R0_BLOCK])
    tmp159 = tl.load(in_ptr6 + (2 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp160 = tl.load(in_ptr7 + (2)).to(tl.float32)
    tmp161 = tl.broadcast_to(tmp160, [XBLOCK, R0_BLOCK])
    tmp180 = tl.load(in_ptr6 + (3 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp181 = tl.load(in_ptr7 + (3)).to(tl.float32)
    tmp182 = tl.broadcast_to(tmp181, [XBLOCK, R0_BLOCK])
    tmp191 = tl.load(in_ptr6 + (7 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp192 = tl.load(in_ptr7 + (7)).to(tl.float32)
    tmp193 = tl.broadcast_to(tmp192, [XBLOCK, R0_BLOCK])
    tmp202 = tl.load(in_ptr6 + (8 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp203 = tl.load(in_ptr7 + (8)).to(tl.float32)
    tmp204 = tl.broadcast_to(tmp203, [XBLOCK, R0_BLOCK])
    tmp213 = tl.load(in_ptr6 + (12 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp214 = tl.load(in_ptr7 + (12)).to(tl.float32)
    tmp215 = tl.broadcast_to(tmp214, [XBLOCK, R0_BLOCK])
    tmp224 = tl.load(in_ptr6 + (13 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp225 = tl.load(in_ptr7 + (13)).to(tl.float32)
    tmp226 = tl.broadcast_to(tmp225, [XBLOCK, R0_BLOCK])
    tmp235 = tl.load(in_ptr6 + (17 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp236 = tl.load(in_ptr7 + (17)).to(tl.float32)
    tmp237 = tl.broadcast_to(tmp236, [XBLOCK, R0_BLOCK])
    tmp246 = tl.load(in_ptr6 + (18 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp247 = tl.load(in_ptr7 + (18)).to(tl.float32)
    tmp248 = tl.broadcast_to(tmp247, [XBLOCK, R0_BLOCK])
    tmp267 = tl.load(in_ptr6 + (9 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp268 = tl.load(in_ptr7 + (9)).to(tl.float32)
    tmp269 = tl.broadcast_to(tmp268, [XBLOCK, R0_BLOCK])
    tmp279 = tl.load(in_ptr6 + (14 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp280 = tl.load(in_ptr7 + (14)).to(tl.float32)
    tmp281 = tl.broadcast_to(tmp280, [XBLOCK, R0_BLOCK])
    tmp291 = tl.load(in_ptr6 + (19 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp292 = tl.load(in_ptr7 + (19)).to(tl.float32)
    tmp293 = tl.broadcast_to(tmp292, [XBLOCK, R0_BLOCK])
    tmp303 = tl.load(in_ptr6 + (4 + 20 * x0), xmask, eviction_policy='evict_last').to(
        tl.float32
    )
    tmp304 = tl.load(in_ptr7 + (4)).to(tl.float32)
    tmp305 = tl.broadcast_to(tmp304, [XBLOCK, R0_BLOCK])
    _tmp317 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp30 = tl.load(
            in_ptr0 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp38 = tl.load(
            in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp56 = tl.load(
            in_ptr4 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp62 = tl.load(
            in_ptr10 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp149 = tl.load(
            in_ptr1 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp155 = tl.load(
            in_ptr11 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp170 = tl.load(
            in_ptr3 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp176 = tl.load(
            in_ptr12 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp257 = tl.load(
            in_ptr2 + (r0_1 + 4096 * source_row),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp263 = tl.load(
            in_ptr13 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp31 = tmp30.to(tl.float32)
        tmp32 = 4096.0
        tmp33 = tmp4 / tmp32
        tmp34 = 9.999999974752427e-07
        tmp35 = tmp33 + tmp34
        tmp36 = libdevice.rsqrt(tmp35)
        tmp37 = tmp31 * tmp36
        tmp39 = tmp38.to(tl.float32)
        tmp40 = tmp37 * tmp39
        tmp41 = tmp40.to(tl.float32)
        tmp45 = tmp42 + tmp44
        tmp46 = tmp45.to(tl.float32)
        tmp48 = tmp46 - tmp47
        tmp49 = libdevice.exp(tmp48)
        tmp51 = tmp49 / tmp50
        tmp52 = tmp51.to(tl.float32)
        tmp53 = tmp41 * tmp52
        tmp54 = 0.0
        tmp55 = tmp53 + tmp54
        tmp57 = tmp56.to(tl.float32)
        tmp58 = tmp28 / tmp32
        tmp59 = tmp58 + tmp34
        tmp60 = libdevice.rsqrt(tmp59)
        tmp61 = tmp57 * tmp60
        tmp63 = tmp62.to(tl.float32)
        tmp64 = tmp61 * tmp63
        tmp65 = tmp64.to(tl.float32)
        tmp69 = tmp66 + tmp68
        tmp70 = tmp69.to(tl.float32)
        tmp71 = tmp70 - tmp47
        tmp72 = libdevice.exp(tmp71)
        tmp73 = tmp72 / tmp50
        tmp74 = tmp73.to(tl.float32)
        tmp75 = tmp65 * tmp74
        tmp76 = tmp55 + tmp75
        tmp80 = tmp77 + tmp79
        tmp81 = tmp80.to(tl.float32)
        tmp83 = tmp81 - tmp82
        tmp84 = libdevice.exp(tmp83)
        tmp86 = tmp84 / tmp85
        tmp87 = tmp86.to(tl.float32)
        tmp88 = tmp41 * tmp87
        tmp89 = tmp88 + tmp54
        tmp93 = tmp90 + tmp92
        tmp94 = tmp93.to(tl.float32)
        tmp95 = tmp94 - tmp82
        tmp96 = libdevice.exp(tmp95)
        tmp97 = tmp96 / tmp85
        tmp98 = tmp97.to(tl.float32)
        tmp99 = tmp65 * tmp98
        tmp100 = tmp89 + tmp99
        tmp104 = tmp101 + tmp103
        tmp105 = tmp104.to(tl.float32)
        tmp107 = tmp105 - tmp106
        tmp108 = libdevice.exp(tmp107)
        tmp110 = tmp108 / tmp109
        tmp111 = tmp110.to(tl.float32)
        tmp112 = tmp41 * tmp111
        tmp113 = tmp112 + tmp54
        tmp117 = tmp114 + tmp116
        tmp118 = tmp117.to(tl.float32)
        tmp119 = tmp118 - tmp106
        tmp120 = libdevice.exp(tmp119)
        tmp121 = tmp120 / tmp109
        tmp122 = tmp121.to(tl.float32)
        tmp123 = tmp65 * tmp122
        tmp124 = tmp113 + tmp123
        tmp128 = tmp125 + tmp127
        tmp129 = tmp128.to(tl.float32)
        tmp131 = tmp129 - tmp130
        tmp132 = libdevice.exp(tmp131)
        tmp134 = tmp132 / tmp133
        tmp135 = tmp134.to(tl.float32)
        tmp136 = tmp41 * tmp135
        tmp137 = tmp136 + tmp54
        tmp141 = tmp138 + tmp140
        tmp142 = tmp141.to(tl.float32)
        tmp143 = tmp142 - tmp130
        tmp144 = libdevice.exp(tmp143)
        tmp145 = tmp144 / tmp133
        tmp146 = tmp145.to(tl.float32)
        tmp147 = tmp65 * tmp146
        tmp148 = tmp137 + tmp147
        tmp150 = tmp149.to(tl.float32)
        tmp151 = tmp10 / tmp32
        tmp152 = tmp151 + tmp34
        tmp153 = libdevice.rsqrt(tmp152)
        tmp154 = tmp150 * tmp153
        tmp156 = tmp155.to(tl.float32)
        tmp157 = tmp154 * tmp156
        tmp158 = tmp157.to(tl.float32)
        tmp162 = tmp159 + tmp161
        tmp163 = tmp162.to(tl.float32)
        tmp164 = tmp163 - tmp47
        tmp165 = libdevice.exp(tmp164)
        tmp166 = tmp165 / tmp50
        tmp167 = tmp166.to(tl.float32)
        tmp168 = tmp158 * tmp167
        tmp169 = tmp76 + tmp168
        tmp171 = tmp170.to(tl.float32)
        tmp172 = tmp22 / tmp32
        tmp173 = tmp172 + tmp34
        tmp174 = libdevice.rsqrt(tmp173)
        tmp175 = tmp171 * tmp174
        tmp177 = tmp176.to(tl.float32)
        tmp178 = tmp175 * tmp177
        tmp179 = tmp178.to(tl.float32)
        tmp183 = tmp180 + tmp182
        tmp184 = tmp183.to(tl.float32)
        tmp185 = tmp184 - tmp47
        tmp186 = libdevice.exp(tmp185)
        tmp187 = tmp186 / tmp50
        tmp188 = tmp187.to(tl.float32)
        tmp189 = tmp179 * tmp188
        tmp190 = tmp169 + tmp189
        tmp194 = tmp191 + tmp193
        tmp195 = tmp194.to(tl.float32)
        tmp196 = tmp195 - tmp82
        tmp197 = libdevice.exp(tmp196)
        tmp198 = tmp197 / tmp85
        tmp199 = tmp198.to(tl.float32)
        tmp200 = tmp158 * tmp199
        tmp201 = tmp100 + tmp200
        tmp205 = tmp202 + tmp204
        tmp206 = tmp205.to(tl.float32)
        tmp207 = tmp206 - tmp82
        tmp208 = libdevice.exp(tmp207)
        tmp209 = tmp208 / tmp85
        tmp210 = tmp209.to(tl.float32)
        tmp211 = tmp179 * tmp210
        tmp212 = tmp201 + tmp211
        tmp216 = tmp213 + tmp215
        tmp217 = tmp216.to(tl.float32)
        tmp218 = tmp217 - tmp106
        tmp219 = libdevice.exp(tmp218)
        tmp220 = tmp219 / tmp109
        tmp221 = tmp220.to(tl.float32)
        tmp222 = tmp158 * tmp221
        tmp223 = tmp124 + tmp222
        tmp227 = tmp224 + tmp226
        tmp228 = tmp227.to(tl.float32)
        tmp229 = tmp228 - tmp106
        tmp230 = libdevice.exp(tmp229)
        tmp231 = tmp230 / tmp109
        tmp232 = tmp231.to(tl.float32)
        tmp233 = tmp179 * tmp232
        tmp234 = tmp223 + tmp233
        tmp238 = tmp235 + tmp237
        tmp239 = tmp238.to(tl.float32)
        tmp240 = tmp239 - tmp130
        tmp241 = libdevice.exp(tmp240)
        tmp242 = tmp241 / tmp133
        tmp243 = tmp242.to(tl.float32)
        tmp244 = tmp158 * tmp243
        tmp245 = tmp148 + tmp244
        tmp249 = tmp246 + tmp248
        tmp250 = tmp249.to(tl.float32)
        tmp251 = tmp250 - tmp130
        tmp252 = libdevice.exp(tmp251)
        tmp253 = tmp252 / tmp133
        tmp254 = tmp253.to(tl.float32)
        tmp255 = tmp179 * tmp254
        tmp256 = tmp245 + tmp255
        tmp258 = tmp257.to(tl.float32)
        tmp259 = tmp16 / tmp32
        tmp260 = tmp259 + tmp34
        tmp261 = libdevice.rsqrt(tmp260)
        tmp262 = tmp258 * tmp261
        tmp264 = tmp263.to(tl.float32)
        tmp265 = tmp262 * tmp264
        tmp266 = tmp265.to(tl.float32)
        tmp270 = tmp267 + tmp269
        tmp271 = tmp270.to(tl.float32)
        tmp272 = tmp271 - tmp82
        tmp273 = libdevice.exp(tmp272)
        tmp274 = tmp273 / tmp85
        tmp275 = tmp274.to(tl.float32)
        tmp276 = tmp266 * tmp275
        tmp277 = tmp212 + tmp276
        tmp278 = tmp277.to(tl.float32)
        tmp282 = tmp279 + tmp281
        tmp283 = tmp282.to(tl.float32)
        tmp284 = tmp283 - tmp106
        tmp285 = libdevice.exp(tmp284)
        tmp286 = tmp285 / tmp109
        tmp287 = tmp286.to(tl.float32)
        tmp288 = tmp266 * tmp287
        tmp289 = tmp234 + tmp288
        tmp290 = tmp289.to(tl.float32)
        tmp294 = tmp291 + tmp293
        tmp295 = tmp294.to(tl.float32)
        tmp296 = tmp295 - tmp130
        tmp297 = libdevice.exp(tmp296)
        tmp298 = tmp297 / tmp133
        tmp299 = tmp298.to(tl.float32)
        tmp300 = tmp266 * tmp299
        tmp301 = tmp256 + tmp300
        tmp302 = tmp301.to(tl.float32)
        tmp306 = tmp303 + tmp305
        tmp307 = tmp306.to(tl.float32)
        tmp308 = tmp307 - tmp47
        tmp309 = libdevice.exp(tmp308)
        tmp310 = tmp309 / tmp50
        tmp311 = tmp310.to(tl.float32)
        tmp312 = tmp266 * tmp311
        tmp313 = tmp190 + tmp312
        tmp314 = tmp313.to(tl.float32)
        tmp315 = tmp314 * tmp314
        tmp316 = tl.broadcast_to(tmp315, [XBLOCK, R0_BLOCK])
        tmp318 = _tmp317 + tmp316
        _tmp317 = tl.where(r0_mask, tmp318, _tmp317)
        tl.store(out_ptr5 + (r0_1 + 4096 * x0), tmp278, r0_mask)
        tl.store(out_ptr6 + (r0_1 + 4096 * x0), tmp290, r0_mask)
        tl.store(out_ptr7 + (r0_1 + 4096 * x0), tmp302, r0_mask)
        tl.store(out_ptr8 + (r0_1 + 4096 * x0), tmp314, r0_mask)
    tmp317 = tl.sum(_tmp317, 1)[:, None]
    tmp320 = tl.load(in_ptr15 + (0)).to(tl.float32)
    tmp321 = tl.broadcast_to(tmp320, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp319 = tl.load(
            in_ptr14 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp323 = tl.load(
            out_ptr8 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp330 = tl.load(
            in_ptr16 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp322 = libdevice.tanh(tmp321)
        tmp324 = 4096.0
        tmp325 = tmp317 / tmp324
        tmp326 = 9.999999974752427e-07
        tmp327 = tmp325 + tmp326
        tmp328 = libdevice.rsqrt(tmp327)
        tmp329 = tmp323 * tmp328
        tmp331 = tmp330.to(tl.float32)
        tmp332 = tmp329 * tmp331
        tmp333 = tmp332.to(tl.float32)
        tmp334 = tmp322 * tmp333
        tmp335 = tmp319 + tmp334
        tl.store(out_ptr10 + (r0_1 + 4096 * x0), tmp335, r0_mask)
    _tmp339 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp336 = tl.load(
            out_ptr5 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp337 = tmp336 * tmp336
        tl.broadcast_to(tmp337, [XBLOCK, R0_BLOCK])
        tmp340 = tl.fma(tmp336, tmp336, _tmp339)
        _tmp339 = tl.where(r0_mask, tmp340, _tmp339)
    tmp339 = tl.sum(_tmp339, 1)[:, None]
    tmp342 = tl.load(in_ptr15 + (1)).to(tl.float32)
    tmp343 = tl.broadcast_to(tmp342, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp341 = tl.load(
            in_ptr17 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp345 = tl.load(
            out_ptr5 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp352 = tl.load(
            in_ptr18 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp344 = libdevice.tanh(tmp343)
        tmp346 = 4096.0
        tmp347 = tmp339 / tmp346
        tmp348 = 9.999999974752427e-07
        tmp349 = tmp347 + tmp348
        tmp350 = libdevice.rsqrt(tmp349)
        tmp351 = tmp345 * tmp350
        tmp353 = tmp352.to(tl.float32)
        tmp354 = tmp351 * tmp353
        tmp355 = tmp354.to(tl.float32)
        tmp356 = tmp344 * tmp355
        tmp357 = tmp341 + tmp356
        tl.store(out_ptr12 + (r0_1 + 4096 * x0), tmp357, r0_mask)
    _tmp361 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp358 = tl.load(
            out_ptr6 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp359 = tmp358 * tmp358
        tl.broadcast_to(tmp359, [XBLOCK, R0_BLOCK])
        tmp362 = tl.fma(tmp358, tmp358, _tmp361)
        _tmp361 = tl.where(r0_mask, tmp362, _tmp361)
    tmp361 = tl.sum(_tmp361, 1)[:, None]
    tmp364 = tl.load(in_ptr15 + (2)).to(tl.float32)
    tmp365 = tl.broadcast_to(tmp364, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp363 = tl.load(
            in_ptr19 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp367 = tl.load(
            out_ptr6 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp374 = tl.load(
            in_ptr20 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp366 = libdevice.tanh(tmp365)
        tmp368 = 4096.0
        tmp369 = tmp361 / tmp368
        tmp370 = 9.999999974752427e-07
        tmp371 = tmp369 + tmp370
        tmp372 = libdevice.rsqrt(tmp371)
        tmp373 = tmp367 * tmp372
        tmp375 = tmp374.to(tl.float32)
        tmp376 = tmp373 * tmp375
        tmp377 = tmp376.to(tl.float32)
        tmp378 = tmp366 * tmp377
        tmp379 = tmp363 + tmp378
        tl.store(out_ptr14 + (r0_1 + 4096 * x0), tmp379, r0_mask)
    _tmp383 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for block in range(0, r0_numel // R0_BLOCK):
        r0_offset = tl.where(block == 0, 1, tl.where(block == 1, 0, block)) * R0_BLOCK
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp380 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_last',
            other=0.0,
        )
        tmp381 = tmp380 * tmp380
        tl.broadcast_to(tmp381, [XBLOCK, R0_BLOCK])
        tmp384 = tl.fma(tmp380, tmp380, _tmp383)
        _tmp383 = tl.where(r0_mask, tmp384, _tmp383)
    tmp383 = tl.sum(_tmp383, 1)[:, None]
    tmp386 = tl.load(in_ptr15 + (3)).to(tl.float32)
    tmp387 = tl.broadcast_to(tmp386, [XBLOCK, R0_BLOCK])
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_1 = r0_index
        tmp385 = tl.load(
            in_ptr21 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        ).to(tl.float32)
        tmp389 = tl.load(
            out_ptr7 + (r0_1 + 4096 * x0),
            r0_mask,
            eviction_policy='evict_first',
            other=0.0,
        )
        tmp396 = tl.load(
            in_ptr22 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp388 = libdevice.tanh(tmp387)
        tmp390 = 4096.0
        tmp391 = tmp383 / tmp390
        tmp392 = 9.999999974752427e-07
        tmp393 = tmp391 + tmp392
        tmp394 = libdevice.rsqrt(tmp393)
        tmp395 = tmp389 * tmp394
        tmp397 = tmp396.to(tl.float32)
        tmp398 = tmp395 * tmp397
        tmp399 = tmp398.to(tl.float32)
        tmp400 = tmp388 * tmp399
        tmp401 = tmp385 + tmp400
        tl.store(out_ptr16 + (r0_1 + 4096 * x0), tmp401, r0_mask)


@triton.jit
def gelu_pad3(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x0 = xindex % 12
    x1 = xindex // 12
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 16 * x1), xmask).to(tl.float32)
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
def gelu_pad5(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
    xmask = xindex < xnumel
    x0 = xindex % 20
    x1 = xindex // 20
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 24 * x1), xmask).to(tl.float32)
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
