# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 fusion arithmetic for the NCP 4096-wide profile.

Reduction layout and BF16 materialization points are part of the reference contract. Keep them explicit across Triton
compiler versions.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# IEEE-754 float32 representation of 1e-5 used by the reference concept-route RMSNorm.
_CONCEPT_ROUTE_EPS = tl.constexpr(9.999999747378752e-06)


@triton.jit
def concept_injection(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    out_ptr1,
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
        _tmp4 = tl.where(r0_mask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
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
        tmp18 = tl.load(
            in_ptr2 + (r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0
        ).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = 4096.0
        tmp9 = tmp4 / tmp8
        tmp10 = _CONCEPT_ROUTE_EPS
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp13 * tmp15
        tmp17 = tmp16.to(tl.float32)
        tmp19 = tmp17 * tmp18
        tl.store(out_ptr1 + (r0_1 + 4096 * x0), tmp19, r0_mask & xmask)

@triton.jit(do_not_specialize=['s0_stride', 's1_stride', 's2_stride', 's3_stride'])
def _concept_injection_add(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,
    o0_ptr, o1_ptr, o2_ptr, o3_ptr,
    s0_stride, s1_stride, s2_stride, s3_stride,
    NUM_STREAMS: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, R0_BLOCK).to(tl.int64)
    hidden = tl.load(in_ptr0 + row * 4096 + cols).to(tl.float32)
    sum_sq = tl.sum(hidden * hidden, axis=0)
    inv_rms = libdevice.rsqrt(sum_sq / 4096.0 + _CONCEPT_ROUTE_EPS)
    scale = tl.load(in_ptr1 + cols, eviction_policy='evict_last').to(tl.float32)
    diag = tl.load(in_ptr2 + cols, eviction_policy='evict_last').to(tl.float32)
    # Materialize the BF16 delta before stream addition so rounding matches separate add_rows bit-for-bit.
    delta = ((hidden * inv_rms) * scale * diag).to(tl.bfloat16).to(tl.float32)
    out_off = row * 4096 + cols
    s0 = tl.load(s0_ptr + row * s0_stride.to(tl.int64) + cols).to(tl.float32)
    tl.store(o0_ptr + out_off, (s0 + delta).to(tl.bfloat16))
    if NUM_STREAMS == 4:
        s1 = tl.load(s1_ptr + row * s1_stride.to(tl.int64) + cols).to(tl.float32)
        tl.store(o1_ptr + out_off, (s1 + delta).to(tl.bfloat16))
        s2 = tl.load(s2_ptr + row * s2_stride.to(tl.int64) + cols).to(tl.float32)
        tl.store(o2_ptr + out_off, (s2 + delta).to(tl.bfloat16))
        s3 = tl.load(s3_ptr + row * s3_stride.to(tl.int64) + cols).to(tl.float32)
        tl.store(o3_ptr + out_off, (s3 + delta).to(tl.bfloat16))


def inject_concept(hidden, weight, diagonal, *, prepared_scale: bool = False):
    output = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    scale = (weight if prepared_scale else weight + 1.0).contiguous()
    concept_injection[(len(hidden),)](hidden.contiguous(), scale, diagonal.contiguous(), output, len(hidden), 4096,
                                      XBLOCK=1, R0_BLOCK=4096, num_warps=16, enable_fp_fusion=True)
    return output


def inject_concept_add(streams, hidden, weight, diagonal, *, prepared_scale: bool = False):
    """Fuse concept injection and BF16 addition into 1 or 4 aligned streams."""
    num_streams = len(streams)
    if (num_streams not in (1, 4) or not hidden.is_cuda or hidden.ndim != 2
            or hidden.shape[1] != 4096 or hidden.dtype != torch.bfloat16
            or weight.device != hidden.device or diagonal.device != hidden.device
            or weight.shape != (4096,) or diagonal.shape != (4096,)
            or weight.stride(0) != 1 or diagonal.stride(0) != 1
            or any(not s.is_cuda or s.device != hidden.device or s.shape != hidden.shape
                   or s.dtype != torch.bfloat16 or s.stride(-1) != 1 for s in streams)):
        delta = inject_concept(hidden, weight, diagonal, prepared_scale=prepared_scale)
        return tuple(stream + delta for stream in streams)
    outputs = tuple(torch.empty_like(stream, memory_format=torch.contiguous_format) for stream in streams)
    rows = len(hidden)
    if rows == 0:
        return outputs
    scale = weight if prepared_scale else weight + 1.0
    s0 = streams[0]
    o0 = outputs[0]
    if num_streams == 4:
        s1, s2, s3 = streams[1], streams[2], streams[3]
        o1, o2, o3 = outputs[1], outputs[2], outputs[3]
    else:
        s1 = s2 = s3 = s0
        o1 = o2 = o3 = o0
    _concept_injection_add[(rows,)](
        hidden.contiguous(), scale, diagonal,
        s0, s1, s2, s3,
        o0, o1, o2, o3,
        s0.stride(0), s1.stride(0), s2.stride(0), s3.stride(0),
        NUM_STREAMS=num_streams, R0_BLOCK=4096, num_warps=16, enable_fp_fusion=True,
    )
    return outputs
