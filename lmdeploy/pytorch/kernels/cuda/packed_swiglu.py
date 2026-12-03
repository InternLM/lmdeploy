# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute SwiGLU with one rounding step after gate and up are multiplied."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _swiglu(
    packed,
    output,
    elements,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // width
    column = index % width
    mask = index < elements
    gate = tl.load(packed + row * (2 * width) + column, mask, 0).to(tl.float32)
    up = tl.load(packed + row * (2 * width) + width + column, mask, 0).to(tl.float32)
    # Eager SiLU uses a different sigmoid approximation at BF16 rounding ties.
    value = (gate * tl.sigmoid(gate)) * up
    tl.store(output + index, value, mask)


def swiglu(packed: torch.Tensor) -> torch.Tensor:
    """Consume contiguous [gate, up] projections and round once to their
    dtype."""
    packed = packed.contiguous()
    width = packed.shape[-1] // 2
    output = torch.empty(
        (*packed.shape[:-1], width), device=packed.device, dtype=packed.dtype
    )
    _swiglu[(triton.cdiv(output.numel(), 1024),)](
        packed,
        output,
        output.numel(),
        width,
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return output


@triton.jit(do_not_specialize=['rows'])
def _gate_up_swiglu(x, weight, output, rows, features: tl.constexpr, width: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    tile = tl.program_id(1) * BN
    lane = tl.arange(0, 2 * BN)
    # The checkpoint stores all gate channels followed by all up channels.
    column = tile + lane % BN + (lane // BN) * width
    inner = tl.arange(0, BK)
    acc = tl.full((BM, 2 * BN), 0, tl.float32)
    for block in range(features // BK):
        k = block * BK + inner
        value = tl.load(x + row[:, None] * features + k[None, :], row[:, None] < rows, 0)
        coeff = tl.load(weight + column[None, :] * features + k[:, None])
        acc = tl.dot(value, coeff, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, (BM, 2, BN)), (0, 2, 1)))
    # Match the two BF16 FC1 results that the separate SwiGLU kernel reads.
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    result = (gate * tl.sigmoid(gate)) * up
    tl.store(output + row[:, None] * width + tile + tl.arange(0, BN)[None, :], result, row[:, None] < rows)


def gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor, *, concept_clock: bool = False) -> torch.Tensor:
    """Project and activate packed FFN rows using the checkpoint's gate/up
    layout."""
    from .packed_linear import packed_linear

    rows, features = x.shape
    if (rows == 0 or (rows > 64 and not concept_clock) or features != 4096 or weight.shape != (24576, features)
            or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not x.is_contiguous() or not weight.is_contiguous()
            or torch.cuda.get_device_capability(x.device) != (9, 0)):
        return swiglu(packed_linear(x, weight))
    if rows > 64:
        # Dense gate/up is faster for medium Hopper batches; keep SwiGLU rounding.
        return swiglu(F.linear(x, weight))

    width = weight.size(0) // 2
    block_m = 16 if rows <= 16 else 32
    block_n, block_k = (32, 128) if rows <= 32 else (64, 64)
    output = x.new_empty((rows, width))
    _gate_up_swiglu[(triton.cdiv(rows, block_m), width // block_n)](
        x, weight, output, rows, features, width, block_m, block_n, block_k,
        num_warps=4, num_stages=3, enable_fp_fusion=False)
    return output
