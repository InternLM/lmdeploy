# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 Self-MUDD routing, preserving source-specific rounding.

Text and concept routes keep their source-specific reduction and channel layouts.
"""

import torch
import triton
from torch.nn import functional as F

from ...packed_linear import packed_linear
from ..router import project_concept_router, router_gelu
from ..source_reductions import (
    gelu5final,
    mix3,
    mix4,
    mix5,
    mix5final,
    stats3,
    stats4,
    stats5,
)
from .controller import decode_self_scores
from .final_projection import gelu3, mix3final
from .text import route_text_sources
from .two_source_ops import self2_mix, self2_norm, self2_prob


def _two_source_scores(spec, weights, x, gamma, decoding):
    n = len(x)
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
    if decoding and 0 < n <= 64:
        probs = decode_self_scores(norm, weights, spec, pair_bias=weights.static_weight)
    else:
        project = packed_linear if spec.clock == 'text' else project_concept_router
        hidden = project(norm, weights.router_w1)
        router_gelu[(triton.cdiv(hidden.numel(), 512),)](
            hidden, hidden.numel(), XBLOCK=512, num_warps=4, enable_fp_fusion=True
        )
        scores = F.linear(hidden, weights.router_w2)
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
    return sums, probs


def _route_two_sources(spec, weights, current, history, decoding=False, self_scores_runtime=None, input_norm=None,
                       packed_decode_w1=None):
    assert (spec.num_sources, spec.compute_streams) == (2, 4)
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    gamma = (weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0)
    sw = (weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0)
    pw = (weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0)
    if (decoding and 0 < n <= 64 and self_scores_runtime is not None and packed_decode_w1 is not None
            and self_scores_runtime.device == x.device):
        sums, probs = self_scores_runtime(x, gamma, packed_decode_w1, weights.router_w2, weights.static_weight)
    else:
        sums, probs = _two_source_scores(spec, weights, x, gamma, decoding)
    if input_norm is not None:
        from .attention_inputs import mix_attention_inputs
        return mix_attention_inputs(x, history, sums, probs, probs, weights, input_norm)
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


def _route_three_source_final(spec, weights, current, history, decoding=False, padded_router_w1=None):
    assert (spec.num_sources, spec.compute_streams) == (3, 1)
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    norm = torch.empty_like(x)
    sums = x.new_empty(n, dtype=torch.float32)
    self2_norm[(n,)](
        x,
        (weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0),
        sums,
        norm,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=4096,
        num_warps=16,
        enable_fp_fusion=True,
    )
    if decoding and 0 < n <= 64:
        scores = decode_self_scores(norm, weights, spec, padded_router_w1=padded_router_w1)
    else:
        weight = padded_router_w1
        if weight is None:
            weight = F.pad(weights.router_w1, (0, 0, 0, 8 - 3))
        project = packed_linear if spec.clock == 'text' else project_concept_router
        raw = project(norm, weight)
        hidden = x.new_empty((n, 3))
        gelu3[(triton.cdiv(n * 3, 128),)](
            raw,
            hidden,
            n * 3,
            XBLOCK=128,
            num_warps=4,
            enable_fp_fusion=True,
        )
        scores = F.linear(hidden, weights.router_w2)
    temp = x.new_empty(x.shape, dtype=torch.float32)
    out = torch.empty_like(x)
    sw = (weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0)
    pw = (weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0)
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


def _route_concept_sources(spec, weights, current, history, decoding=False, padded_router_w1=None):
    S, R = spec.num_sources, spec.compute_streams
    assert spec.clock == 'concept' and S != 2
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    norm = torch.empty_like(x)
    sums = x.new_empty(n, dtype=torch.float32)
    self2_norm[(n,)](
        x,
        (weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0),
        sums,
        norm,
        n,
        4096,
        XBLOCK=1,
        R0_BLOCK=2048,
        num_warps=16,
        enable_fp_fusion=True,
    )
    if decoding and 0 < n <= 64:
        scores = decode_self_scores(norm, weights, spec, padded_router_w1=padded_router_w1)
    else:
        if R == 4:
            hidden = project_concept_router(norm, weights.router_w1)
            block = 512 if S == 5 else 128
            router_gelu[(triton.cdiv(hidden.numel(), block),)](
                hidden, hidden.numel(), XBLOCK=block, num_warps=4, enable_fp_fusion=True
            )
        else:
            weight = padded_router_w1
            if weight is None:
                weight = F.pad(weights.router_w1, (0, 0, 0, 8 - 5))
            raw = F.linear(norm, weight)
            hidden = x.new_empty((n, 5))
            gelu5final[(triton.cdiv(hidden.numel(), 256),)](
                raw,
                hidden,
                hidden.numel(),
                XBLOCK=256,
                num_warps=4,
                enable_fp_fusion=True,
            )
        scores = F.linear(hidden, weights.router_w2)
    if decoding and R == 4 and n <= 64:
        from .decode import decode_self_mix
        return decode_self_mix(current, history, scores, sums, weights)
    h = [z.contiguous() for z in history]
    sw = (weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0)
    pw = (weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0)
    out = x.new_empty((R, n, 4096))
    if (S, R) != (4, 4):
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


def self_mudd_route(current, history, weights, spec, decoding=False, self_scores_runtime=None, input_norm=None,
                    padded_router_w1=None, packed_decode_w1=None):
    key = spec.num_sources, spec.compute_streams
    if input_norm is not None and not (decoding and spec.clock == 'text' and key in ((2, 4), (3, 4))
                                       and input_norm.num_streams in (2, 3)):
        raise ValueError('Fused Self writeback requires a two- or three-source text decode route.')
    if key == (2, 4):
        return _route_two_sources(spec, weights, current, history, decoding, self_scores_runtime, input_norm,
                                  packed_decode_w1=packed_decode_w1)
    if key == (3, 1):
        return _route_three_source_final(spec, weights, current, history, decoding=decoding,
                                         padded_router_w1=padded_router_w1)
    if spec.clock == 'concept':
        return _route_concept_sources(spec, weights, current, history, decoding=decoding,
                                      padded_router_w1=padded_router_w1)
    return route_text_sources(spec, weights, current, history, decoding=decoding, input_norm=input_norm)
