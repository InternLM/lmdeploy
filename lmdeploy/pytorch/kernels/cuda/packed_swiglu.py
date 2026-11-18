# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Match the fused SwiGLU arithmetic in the compiled XTuner reference."""

import torch
import triton
import triton.language as tl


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
