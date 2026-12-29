# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2024, The vLLM team.
# SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Qwen4 Hopper routing arithmetic, adapted from vLLM's topkGating."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language import static_range
from triton.language.extra import libdevice
from triton.language.math import div_rn


@gluon.jit
def _warp_softmax_sum(values, SLOT_LAYOUT: gl.constexpr):
    """Fold eight consecutive experts per lane, then sum across the warp."""
    even, odd = gl.split(gl.reshape(values, (4, 32, 2, 2, 2)))
    even0, even2 = gl.split(even)
    odd1, odd3 = gl.split(odd)
    v0, v4 = gl.split(even0)
    v1, v5 = gl.split(odd1)
    v2, v6 = gl.split(even2)
    v3, v7 = gl.split(odd3)
    lane_sum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7
    lane_sum = gl.convert_layout(lane_sum, gl.SliceLayout(2, SLOT_LAYOUT))
    for step in static_range(5):
        peer = gl.inline_asm_elementwise(
            'shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;',
            constraints='=r,r,r',
            args=[lane_sum.to(gl.uint32, bitcast=True), 16 >> step],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        ).to(gl.float32, bitcast=True)
        lane_sum += peer
    return lane_sum


@gluon.jit
def _qwen4_topk_softmax(logits_ptr, scores_ptr, weights_ptr, ids_ptr, num_rows, row_stride,
                        STORE_SCORES: gl.constexpr = True):
    # One warp per row, four rows per CTA, eight contiguous columns per lane.
    LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    SLOT_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 32, 1], [4, 1, 1], [2, 1, 0])
    rows = gl.program_id(0).to(gl.int64) * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, LAYOUT))
    experts = gl.arange(0, 256, layout=gl.SliceLayout(0, LAYOUT))
    active = rows[:, None] < num_rows
    logits = gl.load(logits_ptr + rows[:, None] * row_stride + experts[None, :], active,
                     gl.full((4, 256), 0, gl.bfloat16, LAYOUT)).to(gl.float32)
    exponentials = libdevice.exp(logits - gl.max(logits, axis=1)[:, None])
    row_sum = _warp_softmax_sum(exponentials, SLOT_LAYOUT)
    lane_values = gl.convert_layout(gl.reshape(exponentials, (4, 32, 8)), SLOT_LAYOUT)
    lane_scores = lane_values * div_rn(1.0, row_sum)[:, :, None]
    scores = gl.convert_layout(gl.reshape(lane_scores, (4, 256)), LAYOUT)
    # Graph padding can supply nonfinite logits. A degenerate score row routes
    # to distinct low-ID experts with zero weights, as in topkGating.
    scores = gl.where((scores >= 0.0) & (scores <= 1.0), scores, 0.0)
    if STORE_SCORES:
        gl.store(scores_ptr + rows[:, None] * 256 + experts[None, :], scores, active)

    ranks = gl.arange(0, 8, layout=gl.SliceLayout(0, LAYOUT))
    selected_ids = gl.full((4, 8), 0, gl.int32, LAYOUT)
    selected_scores = gl.full((4, 8), 0.0, gl.float32, LAYOUT)
    selected_sum = gl.full((4,), 0.0, gl.float32, gl.SliceLayout(1, LAYOUT))
    for rank in static_range(8):
        best = gl.max(scores, axis=1)
        expert = gl.min(gl.where(scores == best[:, None], experts[None, :], 256), axis=1)
        selected_ids = gl.where(ranks[None, :] == rank, expert[:, None], selected_ids)
        selected_scores = gl.where(ranks[None, :] == rank, best[:, None], selected_scores)
        selected_sum += best
        scores = gl.where(experts[None, :] == expert[:, None], -float('inf'), scores)
    scale = div_rn(1.0, gl.where(selected_sum > 0.0, selected_sum, 1.0))
    output_offsets = rows[:, None] * 8 + ranks[None, :]
    gl.store(weights_ptr + output_offsets, selected_scores * scale[:, None], active)
    gl.store(ids_ptr + output_offsets, selected_ids, active)


def qwen4_topk_softmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 scores, FP32 normalized weights and int64 expert IDs."""
    rows = logits.shape[0]
    scores = logits.new_empty((rows, 256), dtype=torch.float32)
    weights = logits.new_empty((rows, 8), dtype=torch.float32)
    ids = logits.new_empty((rows, 8), dtype=torch.int64)
    if rows:
        _qwen4_topk_softmax[(triton.cdiv(rows, 4),)](
            logits, scores, weights, ids, rows, logits.stride(0), STORE_SCORES=True, num_warps=4,
            enable_reflect_ftz=False)
    return scores, weights, ids


def qwen4_topk_softmax_ids32(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 normalized weights and int32 expert IDs without
    materializing scores."""
    rows = logits.shape[0]
    weights = logits.new_empty((rows, 8), dtype=torch.float32)
    ids = logits.new_empty((rows, 8), dtype=torch.int32)
    if rows:
        _qwen4_topk_softmax[(triton.cdiv(rows, 4),)](
            logits, weights, weights, ids, rows, logits.stride(0), STORE_SCORES=False, num_warps=4,
            enable_reflect_ftz=False)
    return weights, ids
