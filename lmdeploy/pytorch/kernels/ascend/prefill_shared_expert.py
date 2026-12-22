# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend W8A8 shared-expert epilogue from vLLM-Ascend's A8 INT path."""

import os
from functools import lru_cache

import torch
import torch_npu

from .moe import ensure_fused_moe_op


@lru_cache(maxsize=1)
def dequant_swiglu_op():
    op = getattr(torch.ops._C_ascend, 'npu_dequant_swiglu_quant', None)
    if op is None and ensure_fused_moe_op():
        op = getattr(torch.ops._C_ascend, 'npu_dequant_swiglu_quant', None)
    return op


def shared_expert_w8a8(x, gate_weight, gate_scale, down_weight, down_scale, clamp_limit):
    """Keep INT32 Gate-Up results for fused dequantization and
    requantization."""
    op = dequant_swiglu_op()
    if op is None:
        return None
    flat = x.reshape(-1, x.shape[-1])
    q, x_scale = torch_npu.npu_dynamic_quant(flat, dst_type=torch.int8)
    gate_scale = gate_scale.reshape(-1)
    down_scale = down_scale.reshape(-1)
    gate_up = torch_npu.npu_quant_matmul(q, gate_weight, gate_scale, output_dtype=torch.int32)
    activation, activation_scale = op(
        x=gate_up, weight_scale=gate_scale.float(), activation_scale=x_scale.reshape(-1),
        bias=None, quant_scale=None, quant_offset=None, group_index=None,
        activate_left=True, quant_mode=1, swiglu_mode=1, clamp_limit=clamp_limit,
    )
    out = torch_npu.npu_quant_matmul(
        activation, down_weight, down_scale, pertoken_scale=activation_scale, output_dtype=x.dtype)
    return out.reshape(*x.shape[:-1], out.shape[-1])


def try_shared_expert_w8a8(x, gate, down, clamp_limit):
    """Select the replicated, bias-free W8A8 GLM shared expert."""
    if (x.device.type != 'npu' or x.dtype != torch.bfloat16
            or getattr(gate, 'quant_dtype', None) != torch.int8
            or getattr(down, 'quant_dtype', None) != torch.int8
            or gate.bias is not None or down.bias is not None
            or gate.lora_adapters or down.lora_adapters or gate.tp != 1 or down.tp != 1
            or hasattr(gate, 'input_scale') or hasattr(down, 'input_scale')):
        return None
    if os.getenv('DLINFER_LINEAR_USE_NN_LAYOUT', '0') == '1':
        gate_weight, down_weight = gate.weight, down.weight
    else:
        gate_weight, down_weight = gate.weight.t(), down.weight.t()
    if gate_weight.shape != (x.shape[-1], down_weight.shape[0] * 2):
        return None
    return shared_expert_w8a8(x, gate_weight, gate.scale, down_weight, down.scale, clamp_limit)
