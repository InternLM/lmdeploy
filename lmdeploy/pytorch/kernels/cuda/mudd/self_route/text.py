# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-MUDD kernels for the BF16, 4096-wide text and concept towers."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...packed_linear import packed_linear
from ..router import _w2, router_gelu
from .controller import decode_self_scores


@triton.jit
def _router_norm(x, weight, normalized, sums, rows, block: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)
    col = tl.arange(0, block)
    partial = tl.full((1, block), 0.0, tl.float32)
    for k in range(4096 // block):
        addr = row[:, None] * 4096 + k * block + col[None, :]
        v = tl.load(x + addr, row[:, None] < rows, 0).to(tl.float32)
        partial += v * v
    ss = tl.sum(partial, 1)
    tl.store(sums + row, ss, row < rows)
    inv = libdevice.rsqrt(ss / 4096.0 + 1.0e-6)
    for k in range(4096 // block):
        column = k * block + col
        addr = row[:, None] * 4096 + column[None, :]
        v = tl.load(x + addr, row[:, None] < rows, 0).to(tl.float32)
        w = (
            (tl.load(weight + column).to(tl.float32) + 1.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        tl.store(normalized + addr, v * inv[:, None] * w[None, :], row[:, None] < rows)


@triton.jit
def _weights(scores, bias, probs, groups, sources: tl.constexpr, roles: tl.constexpr):
    group = tl.program_id(0) * 128 + tl.arange(0, 128)
    maximum = tl.full((128,), -float('inf'), tl.float32)
    logits = ()
    for i in tl.static_range(sources):
        x = tl.load(scores + group * sources + i, group < groups, 0).to(tl.float32)
        x += tl.load(bias + (group % roles) * sources + i).to(tl.float32)
        maximum = tl.maximum(maximum, x)
        logits += (x,)
    total = tl.full((128,), 0.0, tl.float32)
    for i in tl.static_range(sources):
        total += libdevice.exp(logits[i] - maximum)
    if sources == 2:
        for i in tl.static_range(sources):
            prob = libdevice.exp(logits[i] - maximum) / total
            tl.store(probs + group * sources + i, prob, group < groups)
    else:
        tl.store(probs + group * sources, maximum, group < groups)
        tl.store(probs + group * sources + 1, total, group < groups)


@triton.jit
def _mix(
    history,
    current,
    current_ss,
    source_weight,
    scores,
    bias,
    probs,
    post_weight,
    scratch,
    output,
    rows,
    sources: tl.constexpr,
    roles: tl.constexpr,
    xb: tl.constexpr,
    rb: tl.constexpr,
):
    row = tl.program_id(0) * xb + tl.arange(0, xb)
    role = tl.program_id(1)
    lane = tl.arange(0, rb)
    valid = row < rows
    invs = ()
    for i in tl.static_range(sources - 1):
        partial = tl.full((xb, rb), 0.0, tl.float32)
        for k in range(4096 // rb):
            addr = row[:, None] * 4096 + k * rb + lane[None, :]
            x = tl.load(history[i] + addr, valid[:, None], 0).to(tl.float32)
            partial += x * x
        invs += (libdevice.rsqrt(tl.sum(partial, 1) / 4096.0 + 1.0e-6),)
    invs += (libdevice.rsqrt(tl.load(current_ss + row, valid, 0) / 4096.0 + 1.0e-6),)
    pointers = history + (current,)
    partial = tl.full((xb, rb), 0.0, tl.float32)
    for k in range(4096 // rb):
        col = k * rb + lane
        addr = row[:, None] * 4096 + col[None, :]
        w = (
            (tl.load(source_weight + col).to(tl.float32) + 1.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        for i in tl.static_range(sources):
            x = tl.load(pointers[i] + addr, valid[:, None], 0).to(tl.float32)
            group = row * roles + role
            if sources == 2:
                prob = tl.load(probs + group * sources + i, valid, 0).to(tl.float32)
            else:
                score = tl.load(scores + group * sources + i, valid, 0).to(tl.float32)
                score += tl.load(bias + role * sources + i).to(tl.float32)
                maximum = tl.load(probs + group * sources, valid, 0)
                total = tl.load(probs + group * sources + 1, valid, 0)
                prob = libdevice.exp(score - maximum) / total
            term = (x * invs[i][:, None] * w[None, :]) * prob[:, None]
            if i == 0:
                mixed = term
            else:
                mixed += term
        tl.store(scratch + role * rows * 4096 + addr, mixed, valid[:, None])
        partial += mixed * mixed
    inv = libdevice.rsqrt(tl.sum(partial, 1) / 4096.0 + 1.0e-6)
    for k in range(4096 // rb):
        col = k * rb + lane
        addr = row[:, None] * 4096 + col[None, :]
        mixed = tl.load(scratch + role * rows * 4096 + addr, valid[:, None], 0).to(
            tl.float32
        )
        w = (
            (tl.load(post_weight + role * 4096 + col).to(tl.float32) + 1.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x = tl.load(current + addr, valid[:, None], 0).to(tl.float32)
        tl.store(
            output + role * rows * 4096 + addr,
            x + (mixed * inv[:, None]) * w[None, :],
            valid[:, None],
        )


def _router_projection(weights, normalized):
    # The GELU input retains the packed output-channel layout.
    width = weights.router_w1.shape[0]
    weight = weights.router_w1
    if width % 8:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, -width % 8))
    projection = packed_linear(normalized, weight)
    router_gelu[(triton.cdiv(projection.numel(), 512),)](
        projection, projection.numel(), XBLOCK=512, num_warps=4, enable_fp_fusion=True
    )
    return projection[:, :width].contiguous()


def route_text_sources(spec, weights, current, history, decoding=False, input_norm=None):
    x = current.contiguous().view(-1, 4096)
    rows = len(x)
    sources, roles = spec.num_sources, spec.compute_streams
    width = sources * roles
    text = spec.clock == 'text'
    block = 4096 if text else 2048
    normalized = torch.empty_like(x)
    sums = x.new_empty(rows, dtype=torch.float32)
    _router_norm[(rows,)](
        x,
        weights.router_norm,
        normalized,
        sums,
        rows,
        block,
        num_warps=16,
    )
    if decoding and 0 < rows <= 64:
        scores = decode_self_scores(normalized, weights, spec)
    else:
        hidden = _router_projection(weights, normalized)
        scores = torch.empty_like(hidden)
        _w2[(triton.cdiv(rows, 64), triton.cdiv(width, 16))](
            hidden,
            weights.router_w2,
            scores,
            rows,
            width,
            BK=max(16, triton.next_power_of_2(width)),
            num_warps=2,
        )
    # Two-source routes store BF16 weights. For wider routes only the FP32
    # softmax statistics cross the kernel boundary. Computing the final
    # division inside the source mix preserves the original rounding.
    probs = x.new_empty((rows, width), dtype=x.dtype if sources == 2 else torch.float32)
    _weights[(triton.cdiv(rows * roles, 128),)](
        scores,
        weights.static_weight,
        probs,
        rows * roles,
        sources,
        roles,
    )
    if input_norm is not None:
        from .attention_inputs import mix_attention_inputs
        return mix_attention_inputs(x, history, sums, scores, probs, weights, input_norm)
    shape = (roles, rows, 4096)
    scratch = x.new_empty(shape, dtype=x.dtype if sources == 4 else torch.float32)
    out = x.new_empty(shape)
    xb = 2 if sources == 4 else 1
    rb = 2048 if (roles, sources) == (1, 5) else 1024
    warps = 4 if not text and (roles, sources) == (4, 3) else 8
    _mix[(triton.cdiv(rows, xb), roles)](
        tuple(h.contiguous() for h in history),
        x,
        sums,
        weights.source_norm,
        scores,
        weights.static_weight,
        probs,
        weights.post_norm,
        scratch,
        out,
        rows,
        sources,
        roles,
        xb,
        rb,
        num_warps=warps,
    )
    streams = tuple(s.view_as(current) for s in out.unbind(0))
    return streams * 4 if roles == 1 else streams
