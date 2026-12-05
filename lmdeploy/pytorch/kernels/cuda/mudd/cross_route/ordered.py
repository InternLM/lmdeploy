# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-MUDD with the ordered fusion and reduction boundaries."""

import torch
import triton
from torch.nn import functional as F

from ...packed_linear import packed_linear
from ..router import project_concept_router, router_gelu
from ..source_reductions import stats3, stats5
from .reductions import (
    cross_mix_3,
    cross_mix_5,
    cross_norm,
    gelu_pad3,
    gelu_pad5,
)
from .shared import cross_mix_shared


def cross_scores(current, reciprocal, weights, materialize_projection, *, padded_router_w1=None):
    x = current.reshape(-1, 4096).contiguous()
    n = len(x)
    sources = weights.static_logits.shape[-1]
    width = sources * 4
    norm = torch.empty_like(x)
    cross_norm[(triton.cdiv(n * 4096, 1024),)](
        x,
        reciprocal.contiguous(),
        (weights.router_gain if weights.router_gain is not None else weights.router_norm + 1.0),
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
        {3: gelu_pad3, 5: gelu_pad5}[sources][
            (triton.cdiv(h.numel(), 512),)
        ](raw, h, h.numel(), XBLOCK=512, num_warps=8, enable_fp_fusion=True)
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
    ss = (weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0)
    pw = (weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0)
    mx = x.new_empty((n, 4), dtype=torch.float32)
    tot = torch.empty_like(mx)
    {3: stats3, 5: stats5}[S][(triton.cdiv(n * 4, 128),)](
        scores,
        weights.static_logits,
        mx,
        tot,
        n * 4,
        XBLOCK=128,
        num_warps=4,
        enable_fp_fusion=True,
    )
    front = (
        [banks[0], banks[2], banks[1], ss, scores, weights.static_logits, mx, tot, ss, ss]
        if S == 3
        else [
            banks[0],
            banks[2],
            banks[4],
            banks[3],
            banks[1],
            ss,
            scores,
            weights.static_logits,
            mx,
            tot,
            ss,
            ss,
            ss,
            ss,
        ]
    )
    tail = [
        streams[0].contiguous(),
        weights.gate,
        pw[0],
        streams[1].contiguous(),
        pw[1],
        streams[2].contiguous(),
        pw[2],
        streams[3].contiguous(),
        pw[3],
    ]
    kernel = cross_mix_3 if S == 3 else cross_mix_5
    if S == 3 and all(
        streams[0].data_ptr() == v.data_ptr() and streams[0].stride() == v.stride()
        for v in streams[1:]
    ):
        cross_mix_shared[(n,)](
            *front,
            streams[0].contiguous(),
            weights.gate,
            *pw.unbind(),
            *temp.unbind(),
            *out.unbind(),
            n,
            4096,
            XBLOCK=1,
            R0_BLOCK=(512 if spec.materialize_projection else 1024),
            num_warps=8,
            enable_fp_fusion=True,
        )
    else:
        kernel[(n,)](
            *front,
            *tail,
            *temp.unbind(),
            *out.unbind(),
            n,
            4096,
            XBLOCK=1,
            R0_BLOCK=1024,
            num_warps=8,
            enable_fp_fusion=True,
            **({'source_rows': source_rows} if S == 5 else {}),
        )
    return tuple(z.view_as(current) for z in out.unbind())
