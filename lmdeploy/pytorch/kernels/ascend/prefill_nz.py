# Copyright (c) OpenMMLab. All rights reserved.
"""Weight-NZ W8A8 matmul for Ascend Prefill."""

import torch
import torch_npu


FRACTAL_NZ = 29


def pack_nz_weight(weight: torch.Tensor) -> torch.Tensor | None:
    """Pack a checkpoint-order INT8 matrix into the matmul weight layout."""
    if (weight.device.type != 'npu' or weight.dtype != torch.int8 or weight.ndim != 2
            or min(weight.shape) < 128 or any(d % 32 for d in weight.shape)):
        return None
    weight_io = weight.detach().t().contiguous()
    config = torch_npu.npu.config
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        config.allow_internal_format = True
        packed = torch_npu.npu_format_cast(weight_io, FRACTAL_NZ)
    finally:
        config.allow_internal_format = previous
    return packed if torch_npu.get_npu_format(packed) == FRACTAL_NZ else None


def quant_matmul_nz(x, weight, input_scale, weight_scale, out_dtype, bias):
    """Use the prepared weight without converting per-channel scales."""
    x_flat = x.reshape(-1, x.shape[-1])
    out = torch_npu.npu_quant_matmul(
        x_flat, weight, weight_scale.reshape(-1), pertoken_scale=input_scale.reshape(-1),
        bias=bias, output_dtype=torch.bfloat16 if out_dtype == torch.float16 else out_dtype)
    return out.reshape(*x.shape[:-1], weight.shape[-1])
