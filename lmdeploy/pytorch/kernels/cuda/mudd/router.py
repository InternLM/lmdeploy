# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MUDD controller projections and explicit softmax boundaries."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..packed_linear import packed_linear


def project_concept_router(hidden, weight):
    """Keep FP32 accumulation through W1 for unaligned concept router
    widths."""
    if weight.shape[0] % 8:
        return packed_linear(hidden, weight, groups=8)
    return F.linear(hidden, weight)


@triton.jit
def _w2(
    activated,
    weight,
    output,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 16,
    BK: tl.constexpr = 16,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.load(
        activated + row[:, None] * WIDTH + k[None, :],
        (row[:, None] < ROWS) & (k[None, :] < WIDTH),
        0,
    )
    b = tl.load(
        weight + col[None, :] * WIDTH + k[:, None],
        (col[None, :] < WIDTH) & (k[:, None] < WIDTH),
        0,
    )
    value = tl.dot(a, b, allow_tf32=False, out_dtype=tl.float32)
    tl.store(
        output + row[:, None] * WIDTH + col[None, :],
        value,
        (row[:, None] < ROWS) & (col[None, :] < WIDTH),
    )


@triton.jit
def _inverse_rms(hidden, output, EPS: tl.constexpr, VECTOR: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 32 * VECTOR)
    partial = tl.full((32 * VECTOR,), 0.0, tl.float32)
    for k in range(4096 // (32 * VECTOR)):
        x = tl.load(hidden + row * 4096 + k * (32 * VECTOR) + cols).to(tl.float32)
        partial += x * x
    partial = tl.reshape(partial, (32, VECTOR))
    lanes = tl.arange(0, 32)
    total = tl.gather(partial, tl.full((32, 1), 0, tl.int32), 1)
    for i in tl.static_range(1, VECTOR):
        total += tl.gather(partial, tl.full((32, 1), i, tl.int32), 1)
    total = tl.reshape(total, (32,))
    for i in tl.static_range(5):
        total += tl.gather(total, (lanes + (1 << i)) % 32, 0)
    mean = total * (1.0 / 4096)
    tl.store(output + row + lanes, libdevice.rsqrt(mean + EPS), mask=lanes == 0)


def shared_inverse_rms(current, eps):
    # The BF16 scale is shared by both cross routers. The training profile
    # assigns four consecutive columns per lane, then reduces neighboring
    # lane pairs in increasing shuffle order, independently of batch size.
    if (
        current.shape[-1] != 4096
        or not current.is_cuda
        or torch.version.hip is not None
        or current.dtype != torch.bfloat16
        or current.numel() == 0
    ):
        return (
            (current.float().square().mean(-1, keepdim=True) + eps)
            .rsqrt()
            .to(current.dtype)
        )
    x = current.contiguous()
    shape = (*x.shape[:-1], 1)
    inv = x.new_empty(shape)
    _inverse_rms[(inv.numel(),)](x, inv, eps, 4, num_warps=1, enable_fp_fusion=False)
    return inv


@triton.jit
def router_gelu(in_out_ptr0, xnumel, XBLOCK: tl.constexpr):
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
def _two_source_probs(logits, bias, col):
    # Scores and the probability are stored in BF16 in the two-source reference.
    scores = logits.to(tl.bfloat16).to(tl.float32) + tl.load(bias + col, col < 8, 0.)[None, :].to(tl.float32)
    pair = tl.reshape(scores, (16, 8, 2))
    lhs, rhs = tl.split(pair)
    maximum = tl.maximum(lhs, rhs)
    lhs = libdevice.exp(lhs - maximum)
    rhs = libdevice.exp(rhs - maximum)
    total = lhs + rhs
    return tl.reshape(tl.join(lhs / total, rhs / total), (16, 16))


@triton.jit
def _activate_project(partials, weight, scores, rows: tl.constexpr, width: tl.constexpr,
                      groups: tl.constexpr, tile: tl.constexpr, pair_bias=None):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.arange(0, tile)
    at = row[:, None] * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    total = tl.full((16, tile), 0, tl.float32)
    for group in tl.static_range(groups):
        total += tl.load(partials + group * rows * width + at, valid, 0.).to(tl.float32)
    raw = total.to(tl.bfloat16).to(tl.float32)
    active = ((raw * .5) * (libdevice.erf(raw * .7071067811865476) + 1.)).to(tl.bfloat16)
    w = tl.load(weight + col[:, None] + col[None, :] * width,
                (col[:, None] < width) & (col[None, :] < width), 0.)
    value = tl.dot(active, w)
    if pair_bias is not None:
        value = _two_source_probs(value, pair_bias, col)
    tl.store(scores + at, value, valid)


@triton.jit
def _project_router_scores(hidden, w1, w2, out, rows: tl.constexpr, width: tl.constexpr,
                    columns: tl.constexpr, tile: tl.constexpr, pair_bias=None):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.arange(0, columns)
    k = tl.arange(0, tile)
    acc = tl.full((16, columns), 0., tl.float32)
    for block in range(4096 // tile):
        inner = block * tile + k
        x = tl.load(hidden + row[:, None] * 4096 + inner[None, :], row[:, None] < rows, 0.)
        weight = tl.load(w1 + col[None, :] * 4096 + inner[:, None], col[None, :] < width, 0.)
        acc = tl.dot(x, weight, acc)
    raw = acc.to(tl.bfloat16).to(tl.float32)
    active = ((raw * .5) * (libdevice.erf(raw * .7071067811865476) + 1.)).to(tl.bfloat16)
    weight = tl.load(w2 + col[:, None] + col[None, :] * width,
                     (col[:, None] < width) & (col[None, :] < width), 0.)
    value = tl.dot(active, weight)
    if pair_bias is not None:
        value = _two_source_probs(value, pair_bias, col)
    tl.store(out + row[:, None] * width + col[None, :], value,
             (row[:, None] < rows) & (col[None, :] < width))
