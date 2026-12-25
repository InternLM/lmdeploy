# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware precision tests for MACA RMSNorm and RMSNormGated kernels."""

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.maca.norm import MacaRMSNormGatedImpl, MacaRMSNormImpl
from lmdeploy.pytorch.kernels.maca.rms_norm import rms_norm
from lmdeploy.pytorch.kernels.maca.rms_norm_gated import rms_norm_gated


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    if residual is not None:
        res_out = x + residual
        x_in = res_out
    else:
        res_out = None
        x_in = x
    xf = x_in.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = (xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)
    return (y, res_out) if residual is not None else y


@pytest.mark.parametrize('shape', [(16, 4096), (2, 19, 256), (1, 7, 2048)])
@pytest.mark.parametrize('act_dtype,weight_dtype', [
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.float32),  # Qwen3.5 / Intern-Decision zero-centered FP32 weight
])
@pytest.mark.parametrize('with_residual', [False, True])
def test_rms_norm_precision(shape, act_dtype, weight_dtype, with_residual):
    torch.manual_seed(42)
    x = torch.randn(shape, device='cuda', dtype=act_dtype)
    # Zero-centered style weight around 1.0 (e.g., 1 + offset)
    w = (1.0 + 0.05 * torch.randn(shape[-1], device='cuda', dtype=weight_dtype)).to(weight_dtype)
    residual = torch.randn_like(x) if with_residual else None
    eps = 1e-6

    impl = MacaRMSNormImpl(shape[-1], eps)
    if with_residual:
        out, out_res = impl.forward(x, w, residual=residual)
        ref_out, ref_res = _ref_rms_norm(x, w, eps, residual=residual)
        torch.testing.assert_close(out_res, ref_res, atol=0.0, rtol=0.0)
    else:
        out = impl.forward(x, w)
        ref_out = _ref_rms_norm(x, w, eps)

    max_diff = (out.float() - ref_out.float()).abs().max().item()
    tol = 2e-2 if act_dtype == torch.bfloat16 else 5e-3
    assert max_diff < tol, f'rms_norm max_diff={max_diff} >= {tol}'
    # Also verify direct kernel call preserves FP32 scale sensitivity
    if weight_dtype == torch.float32:
        w_bf16 = w.to(torch.bfloat16)
        out_fp32 = rms_norm(x, w, eps)
        out_ref_fp32 = _ref_rms_norm(x, w, eps)
        assert (out_fp32.float() - out_ref_fp32.float()).abs().max().item() <= (
            (out_fp32.float() - _ref_rms_norm(x, w_bf16, eps).float()).abs().max().item() + 1e-2
        )


@pytest.mark.parametrize('activation', ['silu', 'sigmoid'])
@pytest.mark.parametrize('prenorm', [False, True])
@pytest.mark.parametrize('with_residual', [False, True])
def test_rms_norm_gated_precision(activation, prenorm, with_residual):
    torch.manual_seed(123)
    x = torch.randn((32, 128), device='cuda', dtype=torch.bfloat16)
    z = torch.randn((32, 128), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((128, ), device='cuda', dtype=torch.float32)
    residual = torch.randn_like(x) if with_residual else None
    eps = 1e-6

    impl = MacaRMSNormGatedImpl(128, eps=eps, activation=activation)
    res = impl.forward(x, w, z, residual=residual, prenorm=prenorm)
    if prenorm:
        out, out_res = res
    else:
        out = res

    x_in = x.float() if residual is None else (x.float() + residual.float())
    var = x_in.pow(2).mean(dim=-1, keepdim=True)
    y = x_in * torch.rsqrt(var + eps) * w.float()
    gate = torch.sigmoid(z.float()) if activation == 'sigmoid' else F.silu(z.float())
    ref = (y * gate).to(x.dtype)

    max_diff = (out.float() - ref.float()).abs().max().item()
    assert max_diff < 3e-2, f'rms_norm_gated({activation}) max_diff={max_diff}'
    if prenorm:
        torch.testing.assert_close(out_res, x_in.to(x.dtype), atol=1e-2, rtol=1e-2)

    # Direct kernel test without residual
    out_direct = rms_norm_gated(x, w, None, z=z, eps=eps, norm_before_gate=True, activation=activation)
    if not with_residual:
        torch.testing.assert_close(out_direct, out, atol=0.0, rtol=0.0)
