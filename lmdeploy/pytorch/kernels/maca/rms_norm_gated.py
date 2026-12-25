# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024, Tri Dao.
# Copyright (c) OpenMMLab. All rights reserved.
#
# Gated RMSNorm Triton kernel for MACA supporting both SiLU/Swish and Sigmoid.
# Adapted from lmdeploy/pytorch/kernels/ascend/triton_ops/rms_norm_gated.py
# (originally from vllm-ascend / flash-linear-attention).

import torch
import triton
import triton.language as tl

MAX_GRID_ROWS = 65535


@triton.heuristics({
    'HAS_WEIGHT': lambda args: args['W'] is not None,
    'HAS_BIAS': lambda args: args['B'] is not None,
    'HAS_Z': lambda args: args['Z'] is not None,
})
@triton.jit
def _rms_norm_gated_fwd_kernel(
    X,
    Y,
    W,
    B,
    Z,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    N_CORES: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    block_rows = M if M < N_CORES else N_CORES
    n_iters = M // block_rows
    remain = M % block_rows
    if row < remain:
        n_iters = n_iters + 1

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    if HAS_WEIGHT:
        w = tl.load(W + group * N + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        w = 1.0
    if HAS_BIAS:
        b = tl.load(B + group * N + cols, mask=mask, other=0.0).to(tl.float32)

    for i in tl.range(n_iters):
        cur_row = i * block_rows + row
        x_base = X + cur_row.to(tl.int64) * stride_x_row + group * N
        y_base = Y + cur_row.to(tl.int64) * stride_y_row + group * N
        if HAS_Z:
            z_base = Z + cur_row.to(tl.int64) * stride_z_row + group * N

        x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(z_base + cols, mask=mask, other=0.0).to(tl.float32)
            if ACTIVATION == 'sigmoid':
                x = x * tl.sigmoid(z)
            else:
                x = x * (z * tl.sigmoid(z))

        xbar = tl.where(mask, x, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = tl.math.rsqrt(var + eps)

        y = x * rstd * w + b if HAS_BIAS else x * rstd * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(z_base + cols, mask=mask, other=0.0).to(tl.float32)
            if ACTIVATION == 'sigmoid':
                y = y * tl.sigmoid(z)
            else:
                y = y * (z * tl.sigmoid(z))
        tl.store(y_base + cols, y.to(Y.dtype.element_ty), mask=mask)


def rms_norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    eps: float = 1e-6,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    activation: str = 'silu',
) -> torch.Tensor:
    """Run fused gated RMSNorm on MACA with FP32 internal math."""
    if activation not in ('silu', 'swish', 'sigmoid'):
        raise ValueError(f'Unsupported gated RMSNorm activation: {activation}')

    x_shape_og = x.shape
    if x.numel() == 0:
        return torch.empty_like(x)

    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if z is not None:
        assert z.shape == x_shape_og
        z_2d = z.reshape(-1, z.shape[-1])
        if z_2d.stride(-1) != 1:
            z_2d = z_2d.contiguous()
    else:
        z_2d = None
    if weight is not None and not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    m_rows, n_cols = x_2d.shape
    if group_size is None:
        group_size = n_cols
    assert n_cols % group_size == 0
    ngroups = n_cols // group_size

    out = torch.empty_like(x_2d)

    max_fused_size = 65536 // x_2d.element_size()
    block_n = min(max_fused_size, triton.next_power_of_2(group_size))
    if group_size > block_n:
        raise RuntimeError("This gated RMSNorm doesn't support feature dim >= 64KB.")
    num_warps = min(max(block_n // 256, 1), 4)
    grid = (m_rows if m_rows < MAX_GRID_ROWS else MAX_GRID_ROWS, ngroups)

    with torch.cuda.device(x_2d.device):
        _rms_norm_gated_fwd_kernel[grid](
            x_2d,
            out,
            weight,
            bias,
            z_2d,
            x_2d.stride(0),
            out.stride(0),
            z_2d.stride(0) if z_2d is not None else 0,
            m_rows,
            group_size,
            eps,
            BLOCK_N=block_n,
            NORM_BEFORE_GATE=norm_before_gate,
            ACTIVATION=activation,
            N_CORES=MAX_GRID_ROWS,
            num_warps=num_warps,
            num_stages=1,
        )
    return out.reshape(x_shape_og)
