# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Inference specialization of layer_norm_gated_fwd_kernel from vLLM-Ascend
# 24487f4f4, vllm_ascend/ops/triton/kda/kda.py.

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['rows', 'eps', 'gate_token_stride'])
def _gated_rms_norm(x, gate, weight, out, rows, eps, gate_token_stride,
                    heads: tl.constexpr, tile_rows: tl.constexpr, width: tl.constexpr,
                    packed_gate: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    col = tl.arange(0, width)
    offsets = row[:, None] * width + col[None, :]
    mask = row[:, None] < rows
    values = tl.load(x + offsets, mask, other=0).to(tl.float32)
    square_mean = tl.sum(values * values, 1) / width
    inverse_rms = 1 / tl.sqrt(square_mean + eps)
    norm_weight = tl.load(weight + col).to(tl.float32)
    normalized = values * inverse_rms[:, None] * norm_weight[None, :]
    if packed_gate:
        gate_rows = row // heads * gate_token_stride + (row % heads) * width
        gate_offsets = gate_rows[:, None] + col[None, :]
    else:
        gate_offsets = offsets
    gate_values = tl.load(gate + gate_offsets, mask, other=0).to(tl.float32)
    tl.store(out + offsets, normalized * tl.sigmoid(gate_values), mask)


def gated_rms_norm_prefill(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                           eps: float) -> torch.Tensor | None:
    """Try the vLLM-Ascend BF16 KDA kernel, including packed gate views."""
    if (x.device.type != 'npu' or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or gate.shape != x.shape or gate.dtype != x.dtype or gate.stride(-1) != 1
            or weight.shape != (128, ) or weight.dtype != x.dtype or not weight.is_contiguous()
            or x.ndim not in (3, 4) or x.shape[-1] != 128 or (x.ndim == 4 and x.size(0) != 1)):
        return None
    rows = x.numel() // x.size(-1)
    if rows < 1024 or gate.stride(-2) != x.size(-1):
        return None

    output = torch.empty_like(x)
    tile_rows = 32
    _gated_rms_norm[(triton.cdiv(rows, tile_rows), )](
        x, gate, weight, output, rows, eps, gate.stride(-3), x.size(-2),
        tile_rows, x.size(-1), not gate.is_contiguous(), num_warps=4)
    return output
