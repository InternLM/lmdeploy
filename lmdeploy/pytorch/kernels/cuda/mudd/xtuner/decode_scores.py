# Copyright (c) OpenMMLab. All rights reserved.
"""Small-row Cross-MUDD controller for BF16 decode."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .cross_reductions import cross_norm


@triton.jit
def _norm_project(x, reciprocal, gain, weight, output, rows: tl.constexpr, width: tl.constexpr,
                  groups: tl.constexpr, columns: tl.constexpr, tile: tl.constexpr):
    row = 16 * tl.program_id(0) + tl.arange(0, 16)
    col = tl.arange(0, columns)
    group = tl.program_id(1)
    k = group * (4096 // groups) + tl.arange(0, tile)
    inv = tl.load(reciprocal + row, row < rows, 0.).to(tl.float32)
    acc = tl.full((16, columns), 0, tl.float32)
    for block in range(4096 // (groups * tile)):
        inner = k + block * tile
        raw = tl.load(x + row[:, None] * 4096 + inner[None, :], row[:, None] < rows, 0.).to(tl.float32)
        scale = tl.load(gain + inner).to(tl.float32)
        normalized = ((raw * inv[:, None]) * scale[None, :]).to(tl.bfloat16)
        w = tl.load(weight + col[None, :] * 4096 + inner[:, None], col[None, :] < width, 0.)
        acc = tl.dot(normalized, w, acc)
    tl.store(output + (group * rows + row[:, None]) * width + col[None, :], acc,
             (row[:, None] < rows) & (col[None, :] < width))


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


def decode_scores(current, reciprocal, gain, w1, w2, materialize_projection):
    """Preserve the stored BF16 W1/GELU and per-clock FP32 accumulation
    order."""
    rows, width = current.size(0), w1.size(0)
    columns = triton.next_power_of_2(width)
    scores = current.new_empty((rows, 4, width // 4))
    if not rows:
        return scores
    grid = triton.cdiv(rows, 16)
    current, reciprocal = current.contiguous(), reciprocal.contiguous()
    if materialize_projection:
        # The decoder reduces the entire contraction in one tensor-core accumulator.
        norm = torch.empty_like(current)
        cross_norm[(triton.cdiv(rows * 4096, 1024),)](
            current, reciprocal, gain, norm, rows * 4096, XBLOCK=1024, num_warps=4)
        _project_router_scores[(grid,)](norm, w1, w2, scores, rows, width, columns, 512 if width == 12 else 256,
                                 num_warps=8, enable_fp_fusion=False)
    else:
        # The predictor adds eight ordered FP32 partials before the W1 output cast.
        groups = 8
        partials = torch.empty((groups, rows, width), dtype=torch.float32, device=current.device)
        _norm_project[(grid, groups)](current, reciprocal, gain, w1, partials, rows, width, groups,
                                      32, 64, num_warps=4)
        _activate_project[(grid,)](partials, w2, scores, rows, width, groups, columns, num_warps=4)
    return scores
