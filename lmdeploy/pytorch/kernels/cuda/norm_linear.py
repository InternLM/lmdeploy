# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded zero-centered normalization and matrix projection."""
import torch
import torch.nn.functional as F


def zero_centered_rms_norm(x, weight, eps):
    """Invoke the source TE RMS operator; weight+1 is not rounded in BF16."""
    import transformer_engine  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import TE_DType
    matrix = x.contiguous().view(-1, x.shape[-1])
    result = tex.rmsnorm_fwd(matrix, weight.contiguous().view(-1), float(eps),
                            None, None, TE_DType[matrix.dtype], 0, True)
    output = result[0] if isinstance(result, (tuple, list)) else result
    return output.view(x.shape)


def norm_linear(x, weight, rows, norm_weight=None, eps=1e-6):
    """Use bounded GEMM shapes; normalize the padded latent before GEMM."""
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
    outputs = []
    for part in x.reshape(-1, x.shape[-1]).split(rows):
        padded = F.pad(part, (0, 0, 0, rows - len(part))).contiguous()
        if norm_weight is not None:
            padded = zero_centered_rms_norm(padded, norm_weight, eps)
        result = general_gemm(weight, padded, out_dtype=x.dtype)[0]
        outputs.append(result[:len(part)].clone() if len(part) < rows else result)
    return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


def padded_linear(x, weight, rows):
    """Apply BF16 linear to fixed row tiles and return only the valid rows."""
    parts = []
    for part in x.reshape(-1, x.shape[-1]).split(rows):
        padded = F.pad(part, (0, 0, 0, rows - len(part)))
        result = F.linear(padded, weight)
        parts.append(result if len(part) == rows else result[:len(part)].clone())
    return torch.cat(parts) if len(parts) > 1 else parts[0]
