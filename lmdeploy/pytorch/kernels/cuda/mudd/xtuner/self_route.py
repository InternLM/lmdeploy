# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XTuner Self-MUDD routing, preserving source-specific rounding.

The text and concept reference matrices use different GEMM and reduction layouts. Padding never enters a temporal
operator or request state.
"""

import torch
import triton
from torch.nn import functional as F

from .final_projection import gelu3, mix3final
from .source_pair import self2_gelu, self2_mix, self2_norm, self2_prob
from .source_reductions import (
    gelu5final,
    mix3,
    mix4,
    mix5,
    mix5final,
    stats3,
    stats4,
    stats5,
)
from .text_route import route_text_sources


def _route_two_sources(spec, weights, current, history):
    assert (spec.num_sources, spec.compute_streams) == (2, 4)
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    gamma = weights.router_norm + 1.0
    sw = weights.source_norm + 1.0
    pw = weights.post_norm + 1.0
    sums = x.new_empty(n, dtype=torch.float32)
    norm = torch.empty_like(x)
    self2_norm[(n,)](
        x,
        gamma,
        sums,
        norm,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=2048,
        num_warps=16,
        enable_fp_fusion=True,
    )
    score_parts = []
    for part in norm.split(spec.projection_rows):
        padded = x.new_zeros((spec.projection_rows, 4096))
        padded[: len(part)] = part
        hidden = F.linear(padded, weights.router_w1)
        self2_gelu[(triton.cdiv(hidden.numel(), 512),)](
            hidden, hidden.numel(), XBLOCK=512, num_warps=4, enable_fp_fusion=True
        )
        score_parts.append(F.linear(hidden, weights.router_w2)[: len(part)])
    scores = torch.cat(score_parts).contiguous()
    probs = torch.empty_like(scores)
    self2_prob[(triton.cdiv(n * 8, 512),)](
        scores,
        weights.static_weight,
        probs,
        n * 8,
        XBLOCK=512,
        num_warps=4,
        enable_fp_fusion=True,
    )
    scratch = x.new_empty((4, n, 4096), dtype=torch.float32)
    output = x.new_empty((4, n, 4096))
    self2_mix[(n,)](
        history[0].contiguous(),
        sw,
        probs,
        x,
        sums,
        sw,
        pw[0],
        pw[1],
        pw[2],
        pw[3],
        *scratch.unbind(),
        *output.unbind(),
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=1024,
        num_warps=8,
        enable_fp_fusion=True,
    )
    return tuple(v.view_as(current) for v in output.unbind())


def _route_three_source_final(spec, weights, current, history):
    assert (spec.num_sources, spec.compute_streams) == (3, 1)
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    norm = torch.empty_like(x)
    sums = x.new_empty(n, dtype=torch.float32)
    self2_norm[(n,)](
        x,
        weights.router_norm + 1.0,
        sums,
        norm,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=4096,
        num_warps=16,
        enable_fp_fusion=True,
    )
    weight = x.new_zeros((8, 4096))
    weight[:3] = weights.router_w1
    parts = []
    for part in norm.split(spec.projection_rows):
        pad = x.new_zeros((spec.projection_rows, 4096))
        pad[: len(part)] = part
        raw = F.linear(pad, weight)
        hidden = x.new_empty((spec.projection_rows, 3))
        gelu3[(triton.cdiv(spec.projection_rows * 3, 128),)](
            raw,
            hidden,
            spec.projection_rows * 3,
            XBLOCK=128,
            num_warps=4,
            enable_fp_fusion=True,
        )
        parts.append(F.linear(hidden, weights.router_w2)[: len(part)])
    scores = torch.cat(parts).contiguous()
    temp = x.new_empty(x.shape, dtype=torch.float32)
    out = torch.empty_like(x)
    sw = weights.source_norm + 1.0
    pw = weights.post_norm + 1.0
    mix3final[(n,)](
        scores,
        weights.static_weight,
        history[0].contiguous(),
        history[1].contiguous(),
        sw,
        sw,
        x,
        sums,
        sw,
        pw,
        temp,
        out,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=1024,
        num_warps=8,
        enable_fp_fusion=True,
    )
    return (out.view_as(current),) * 4


def _route_concept_sources(spec, weights, current, history):
    S, R = spec.num_sources, spec.compute_streams
    assert spec.projection_rows == 2048 and S != 2
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    norm = torch.empty_like(x)
    sums = x.new_empty(n, dtype=torch.float32)
    self2_norm[(n,)](
        x,
        weights.router_norm + 1.0,
        sums,
        norm,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=2048,
        num_warps=16,
        enable_fp_fusion=True,
    )
    score_parts = []
    for part in norm.split(spec.projection_rows):
        padded = x.new_zeros((spec.projection_rows, 4096))
        padded[: len(part)] = part
        if R == 4:
            hidden = F.linear(padded, weights.router_w1)
            block = 512 if S == 5 else 128
            self2_gelu[(triton.cdiv(hidden.numel(), block),)](
                hidden, hidden.numel(), XBLOCK=block, num_warps=4, enable_fp_fusion=True
            )
        else:
            weight = x.new_zeros((8, 4096))
            weight[:5] = weights.router_w1
            raw = F.linear(padded, weight)
            hidden = x.new_empty((spec.projection_rows, 5))
            gelu5final[(triton.cdiv(hidden.numel(), 256),)](
                raw,
                hidden,
                hidden.numel(),
                XBLOCK=256,
                num_warps=4,
                enable_fp_fusion=True,
            )
        score_parts.append(F.linear(hidden, weights.router_w2)[: len(part)])
    scores = torch.cat(score_parts).contiguous()
    h = [z.contiguous() for z in history]
    sw = weights.source_norm + 1.0
    pw = weights.post_norm + 1.0
    out = x.new_empty((R, n, 4096))
    scratch = x.new_empty((R, n, 4096), dtype=torch.float32)
    if R == 1:
        mix5final[(n,)](
            scores,
            weights.static_weight,
            h[0],
            h[2],
            h[3],
            h[1],
            sw,
            sw,
            sw,
            sw,
            x,
            sums,
            sw,
            pw,
            *scratch.unbind(),
            *out.unbind(),
            n,
            4096,
            XBLOCK=1,
            R0_BLOCK=1024,
            num_warps=8,
            enable_fp_fusion=True,
        )
    else:
        mx = x.new_empty((n, 4), dtype=torch.float32)
        tot = torch.empty_like(mx)
        {3: stats3, 4: stats4, 5: stats5}[S][(triton.cdiv(n * 4, 128),)](
            scores,
            weights.static_weight,
            mx,
            tot,
            n * 4,
            XBLOCK=128,
            num_warps=4,
            enable_fp_fusion=True,
        )
        if S == 3:
            args = [
                h[0],
                h[1],
                sw,
                scores,
                weights.static_weight,
                mx,
                tot,
                sw,
                x,
                sums,
                sw,
                *pw.unbind(),
                *scratch.unbind(),
                *out.unbind(),
            ]
        elif S == 4:
            args = [
                *out.unbind(),
                h[0],
                h[2],
                h[1],
                sw,
                scores,
                weights.static_weight,
                mx,
                tot,
                sw,
                sw,
                x,
                sums,
                sw,
                *pw.unbind(),
            ]
        else:
            args = [
                h[0],
                h[2],
                h[3],
                h[1],
                sw,
                scores,
                weights.static_weight,
                mx,
                tot,
                sw,
                sw,
                sw,
                x,
                sums,
                sw,
                *pw.unbind(),
                *scratch.unbind(),
                *out.unbind(),
            ]
        {3: mix3, 4: mix4, 5: mix5}[S][(n,)](
            *args,
            n,
            4096,
            XBLOCK=1,
            R0_BLOCK=512 if S == 4 else 1024,
            num_warps=8,
            enable_fp_fusion=True,
        )
    result = tuple(v.view_as(current) for v in out.unbind())
    return result * 4 if R == 1 else result


def self_mudd_route(current, history, weights, spec):
    key = spec.num_sources, spec.compute_streams
    if key == (2, 4):
        return _route_two_sources(spec, weights, current, history)
    if key == (3, 1):
        return _route_three_source_final(spec, weights, current, history)
    if spec.clock == 'concept':
        return _route_concept_sources(spec, weights, current, history)
    return route_text_sources(spec, weights, current, history)
