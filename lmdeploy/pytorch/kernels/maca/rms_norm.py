# Copyright (c) OpenMMLab. All rights reserved.
"""Triton RMSNorm kernel for MACA preserving FP32 zero-centered weights."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from .utils import get_maca_device_props


@triton.jit
def _compute_rms_norm_fp32(x, w_fp32, eps: tl.constexpr, N_COLS: tl.constexpr):
    """Compute RMSNorm in FP32 and preserve FP32 scale precision."""
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) * float(1.0 / N_COLS)
    out = xf * tl.math.rsqrt(var + eps)
    return w_fp32 * out


@triton.jit
def _add_rms_norm_kernel(
    input_ptr,
    weight_ptr,
    residual_ptr,
    output_ptr,
    out_residual_ptr,
    num_feats,
    num_groups,
    stride_ib,
    stride_ih,
    stride_id: tl.constexpr,
    stride_rb,
    stride_rh,
    stride_rd: tl.constexpr,
    stride_ob,
    stride_oh,
    stride_od: tl.constexpr,
    stride_rob,
    stride_roh,
    stride_rod: tl.constexpr,
    has_residual: tl.constexpr,
    eps: tl.constexpr,
    N_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Fused residual-add + RMSNorm kernel."""
    prog_id = tl.program_id(0)
    prog_stride = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_N)
    mask = offsets < N_COLS

    w = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    x_ptrs = input_ptr + offsets * stride_id
    res_ptrs = residual_ptr + offsets * stride_rd
    out_res_ptrs = out_residual_ptr + offsets * stride_rod
    out_ptrs = output_ptr + offsets * stride_od

    for idx in tl.range(prog_id, num_feats, prog_stride, num_stages=NUM_STAGES):
        batch_id = (idx // num_groups).to(tl.int64)
        head_id = (idx % num_groups).to(tl.int64)
        cur_x_ptrs = x_ptrs + batch_id * stride_ib + head_id * stride_ih
        cur_res_ptrs = res_ptrs + batch_id * stride_rb + head_id * stride_rh
        cur_out_ptrs = out_ptrs + batch_id * stride_ob + head_id * stride_oh
        cur_out_res_ptrs = out_res_ptrs + batch_id * stride_rob + head_id * stride_roh

        x = tl.load(cur_x_ptrs, mask=mask, other=0.0)
        if has_residual:
            res = tl.load(cur_res_ptrs, mask=mask, other=0.0)
            x = x + res
            tl.store(cur_out_res_ptrs, x, mask=mask)
        out = _compute_rms_norm_fp32(x, w, eps, N_COLS)
        tl.store(cur_out_ptrs, out.to(output_ptr.dtype.element_ty), mask=mask)


def _unsqueeze_to_3d(tensor: Tensor) -> Tensor:
    if tensor.dim() == 3:
        return tensor
    if tensor.dim() == 2:
        return tensor.unsqueeze(0)
    if tensor.dim() == 1:
        return tensor.unsqueeze(0).unsqueeze(0)
    raise ValueError(f'Unsupported tensor dim {tensor.dim()}')


def _squeeze_to_origin_dim(tensor: Tensor, origin_dim: int) -> Tensor:
    if origin_dim == 3:
        return tensor
    if origin_dim == 2:
        return tensor.squeeze(0)
    if origin_dim == 1:
        return tensor.squeeze(0).squeeze(0)
    raise ValueError(f'Unsupported origin dim {origin_dim}')


def rms_norm(
    hidden_states: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    residual: Tensor | None = None,
    out: Tensor | None = None,
    out_residual: Tensor | None = None,
):
    """Apply RMSNorm (and optional fused residual add) on MACA.

    Supports both matching activation/weight dtypes (BF16/FP16) and mixed-dtype FP32 weights (used by Qwen3.5 and
    Intern-Decision zero-centered norms).
    """
    assert hidden_states.dim() <= 3
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    feat_size = weight.shape[0]
    assert hidden_states.size(-1) == feat_size

    origin_dim = hidden_states.dim()
    if out is None:
        out = torch.empty_like(hidden_states)
    has_residual = residual is not None
    if has_residual:
        if out_residual is None:
            out_residual = torch.empty_like(residual)
    else:
        residual = hidden_states
        out_residual = out

    shape = hidden_states.shape
    assert residual.shape == shape
    assert out.shape == shape
    assert out_residual.shape == shape

    if hidden_states.numel() == 0:
        return (out, out_residual) if has_residual else out

    hidden_states_3d = _unsqueeze_to_3d(hidden_states)
    residual_3d = _unsqueeze_to_3d(residual)
    out_3d = _unsqueeze_to_3d(out)
    out_residual_3d = _unsqueeze_to_3d(out_residual)

    num_feats = hidden_states_3d.numel() // hidden_states_3d.size(-1)
    block_n = triton.next_power_of_2(feat_size)

    props = get_maca_device_props(hidden_states.device.index)
    num_sm = props['multi_processor_count']
    warps_per_sm = props['warps_per_sm']
    blocks_per_sm = props['blocks_per_sm']
    num_warps = max(1, min(triton.cdiv(block_n, 2048), 4))
    cta_per_sm = min(blocks_per_sm, max(1, warps_per_sm // num_warps))
    grid_size = min(num_feats, num_sm * cta_per_sm)
    num_stages = 1

    with torch.cuda.device(hidden_states.device):
        _add_rms_norm_kernel[(grid_size, )](
            hidden_states_3d,
            weight,
            residual_3d,
            out_3d,
            out_residual_3d,
            num_feats=num_feats,
            num_groups=hidden_states_3d.size(1),
            stride_ib=hidden_states_3d.stride(0),
            stride_ih=hidden_states_3d.stride(1),
            stride_id=hidden_states_3d.stride(2),
            stride_rb=residual_3d.stride(0),
            stride_rh=residual_3d.stride(1),
            stride_rd=residual_3d.stride(2),
            stride_ob=out_3d.stride(0),
            stride_oh=out_3d.stride(1),
            stride_od=out_3d.stride(2),
            stride_rob=out_residual_3d.stride(0),
            stride_roh=out_residual_3d.stride(1),
            stride_rod=out_residual_3d.stride(2),
            has_residual=has_residual,
            eps=eps,
            N_COLS=feat_size,
            BLOCK_N=block_n,
            NUM_STAGES=num_stages,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    out_res = _squeeze_to_origin_dim(out_3d, origin_dim)
    if has_residual:
        return out_res, _squeeze_to_origin_dim(out_residual_3d, origin_dim)
    return out_res
