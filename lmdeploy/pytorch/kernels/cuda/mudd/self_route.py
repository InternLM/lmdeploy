# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-MUDD source mixing with explicit BF16 rounding boundaries."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

from .router import _w1_gelu, _w2


@triton.jit
def _router_norm(x, weight, normalized, sums, rows, block: tl.constexpr):
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    col = tl.arange(0, block)
    partial = tl.full((2, block), 0.0, tl.float32)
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
        w = tl.load(weight + column).to(tl.float32) + 1.0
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
        w = tl.load(source_weight + col).to(tl.float32) + 1.0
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
        w = tl.load(post_weight + role * 4096 + col).to(tl.float32) + 1.0
        x = tl.load(current + addr, valid[:, None], 0).to(tl.float32)
        tl.store(
            output + role * rows * 4096 + addr,
            x + (mixed * inv[:, None]) * w[None, :],
            valid[:, None],
        )


def _final_projection(router_w1, normalized, projection_rows):
    # The single-stream W1 stores BF16 to a padded, contiguous output before
    # GELU. Keeping its physical layout also fixes the cuBLAS algorithm.
    width = router_w1.shape[0]
    weight = normalized.new_zeros((4096, triton.next_power_of_2(max(width, 8))))
    weight[:, :width].copy_(router_w1.T)
    parts = []
    for part in normalized.split(projection_rows):
        padded = normalized.new_zeros((projection_rows, 4096))
        padded[: len(part)].copy_(part)
        projection = torch.mm(padded, weight)[: len(part), :width]
        parts.append(F.gelu(projection.float()).to(normalized.dtype))
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def self_mudd_route(current, history, weights, spec):
    x = current.contiguous().view(-1, 4096)
    rows = len(x)
    sources, roles = spec.num_sources, spec.compute_streams
    width = sources * roles
    text = spec.projection_rows == 8192
    block = 4096 if text else 2048
    normalized = torch.empty_like(x)
    sums = x.new_empty(rows, dtype=torch.float32)
    _router_norm[(triton.cdiv(rows, 2),)](
        x,
        weights.router_norm,
        normalized,
        sums,
        rows,
        block,
        num_warps=16 if text else 8,
    )
    if roles == 1:
        hidden = _final_projection(weights.router_w1, normalized, spec.projection_rows)
    else:
        hidden = x.new_empty((rows, width))
        _w1_gelu[(triton.cdiv(rows, 64), triton.cdiv(width, 16))](
            normalized,
            weights.router_w1,
            hidden,
            rows,
            width,
            MATERIALIZE_BF16=spec.round_router_projection,
            num_warps=4,
        )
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
