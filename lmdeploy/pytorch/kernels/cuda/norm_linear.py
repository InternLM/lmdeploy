# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-centered normalization and matrix projection."""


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


def norm_linear(x, weight, norm_weight, eps=1e-6):
    """Project packed rows after zero-centered RMS normalization."""
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm

    matrix = x.reshape(-1, x.shape[-1])
    if not matrix.shape[0]:
        return x.new_empty((0, weight.shape[0]))
    normalized = zero_centered_rms_norm(matrix, norm_weight, eps)
    return general_gemm(weight, normalized, out_dtype=x.dtype)[0]
