# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-MUDD with the ordered fusion and reduction boundaries."""

import torch
import triton
from torch.nn import functional as F

from ...packed_linear import packed_linear
from ..router import project_concept_router, router_gelu
from ..source_reductions import padded_gelu, softmax_stats
from .reductions import cross_norm, cross_source_mix


def cross_scores(current, reciprocal, weights, materialize_projection, *, padded_router_w1=None):
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    sources = weights.static_logits.shape[-1]
    width = sources * 4
    norm = torch.empty_like(x)
    gain = (weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0).contiguous()
    cross_norm[(triton.cdiv(n * 4096, 1024),)](
        x,
        reciprocal.contiguous(),
        gain,
        norm,
        n * 4096,
        XBLOCK=1024,
        num_warps=4,
        enable_fp_fusion=True,
    )
    if materialize_projection:
        router_w1 = padded_router_w1
        if router_w1 is None:
            router_w1 = F.pad(weights.router_w1, (0, 0, 0, -width % 8))
        raw = packed_linear(norm, router_w1)
        h = x.new_empty((n, width))
        padded_width = width + (-width % 8)
        padded_gelu[(triton.cdiv(h.numel(), 512),)](
            raw,
            h,
            h.numel(),
            WIDTH=width,
            PADDED_WIDTH=padded_width,
            XBLOCK=512,
            num_warps=8,
            enable_fp_fusion=True,
        )
    else:
        h = project_concept_router(norm, weights.router_w1)
        router_gelu[(triton.cdiv(h.numel(), 256),)](
            h, h.numel(), XBLOCK=256, num_warps=4, enable_fp_fusion=True
        )
    # Keep tensor-core accumulation when BLAS would select a single-row GEMV.
    scores = packed_linear(h, weights.router_w2) if n == 1 else F.linear(h, weights.router_w2)
    return scores.view(n, 4, sources)


def cross_route(spec, weights, current, bank, streams, reciprocal, decoding=False, source_rows=None,
                padded_router_w1=None):
    x = current.reshape(-1, 4096)
    n = len(x)
    if source_rows is not None and len(bank) != 5:
        raise ValueError('Only Predictor sources use a concept index.')
    if decoding and n <= 64 and source_rows is None:
        from .decode_mix import decode_mix
        from .decode_scores import decode_scores
        gain = weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0
        scores = decode_scores(x, reciprocal, gain, weights.router_w1, weights.router_w2, spec.materialize_projection)
        return decode_mix(scores, weights, bank, streams, spec.materialize_projection)
    scores = cross_scores(current, reciprocal, weights, spec.materialize_projection,
                          padded_router_w1=padded_router_w1)
    temp = torch.empty((4, n, 4096), device=x.device, dtype=torch.float32)
    out = torch.empty((4, n, 4096), device=x.device, dtype=x.dtype)
    S = len(bank)
    banks = [z.contiguous() for z in bank]
    ss = (weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0).contiguous()
    pw = (weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0).contiguous()
    static_logits = weights.static_logits.contiguous()
    gate = weights.gate.contiguous()
    mx = x.new_empty((n, 4), dtype=torch.float32)
    tot = torch.empty_like(mx)
    softmax_stats[(triton.cdiv(n * 4, 128),)](
        scores,
        static_logits,
        mx,
        tot,
        n * 4,
        NUM_SOURCES=S,
        XBLOCK=128,
        num_warps=4,
        enable_fp_fusion=True,
    )
    shared = S == 3 and all(
        streams[0].data_ptr() == v.data_ptr() and streams[0].stride() == v.stride()
        for v in streams[1:]
    )
    st0 = streams[0].contiguous()
    cross_source_mix[(n,)](
        ss,
        scores,
        static_logits,
        mx,
        tot,
        gate,
        pw,
        temp,
        out,
        banks[0],
        banks[1],
        banks[2],
        banks[3] if S == 5 else None,
        banks[4] if S == 5 else None,
        st0,
        None if shared else streams[1].contiguous(),
        None if shared else streams[2].contiguous(),
        None if shared else streams[3].contiguous(),
        n,
        NUM_SOURCES=S,
        SHARED_STREAM=shared,
        XBLOCK=1,
        R0_BLOCK=(512 if (shared and spec.materialize_projection) else 1024),
        num_warps=8,
        enable_fp_fusion=True,
        source_rows=(source_rows.contiguous() if (S == 5 and source_rows is not None) else None),
    )
    return tuple(z.view_as(current) for z in out.unbind())
