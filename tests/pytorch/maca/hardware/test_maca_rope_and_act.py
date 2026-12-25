# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware precision tests for MACA RoPE (full, partial, interleaved) and
SiLU-and-Mul."""

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.maca.activation import MacaSiluAndMulImpl
from lmdeploy.pytorch.backends.maca.apply_rotary_emb import MacaApplyRotaryEmbImpl


def _ref_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, complex_mode: bool = False):
    if complex_mode:
        rope_dim = cos.size(-1) * 2
        x_rot = x[..., :rope_dim].float()
        x_pass = x[..., rope_dim:]
        x0 = x_rot[..., 0::2]
        x1 = x_rot[..., 1::2]
        c = cos.float().unsqueeze(-2)
        s = sin.float().unsqueeze(-2)
        out = torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).flatten(-2)
        return torch.cat([out.to(x.dtype), x_pass], dim=-1)

    rope_dim = cos.size(-1)
    half = rope_dim // 2
    x_rot = x[..., :rope_dim].float()
    x_pass = x[..., rope_dim:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = cos.float().unsqueeze(-2)
    s = sin.float().unsqueeze(-2)
    c1, c2 = c[..., :half], c[..., half:]
    s1, s2 = s[..., :half], s[..., half:]
    out = torch.cat([x1 * c1 - x2 * s1, x2 * c2 + x1 * s2], dim=-1)
    return torch.cat([out.to(x.dtype), x_pass], dim=-1)


@pytest.mark.parametrize('head_dim,rope_dim,complex_mode', [
    (128, 128, False),  # Full RoPE (Qwen3)
    (256, 64, False),   # Partial RoPE (Qwen3.5 / Intern-Decision-1.5)
    (128, 128, True),   # Interleaved / complex RoPE
])
@pytest.mark.parametrize('inplace', [True, False])
@pytest.mark.parametrize('fp32_compute', [False, True])
def test_apply_rotary_emb_precision(head_dim, rope_dim, complex_mode, inplace, fp32_compute):
    torch.manual_seed(7)
    seq_len, h_q, h_k = 37, 16, 4
    q = torch.randn((seq_len, h_q, head_dim), device='cuda', dtype=torch.bfloat16)
    k = torch.randn((seq_len, h_k, head_dim), device='cuda', dtype=torch.bfloat16)
    angles = torch.randn((seq_len, rope_dim // 2), device='cuda', dtype=torch.float32)
    if complex_mode:
        cos = torch.cos(angles).to(torch.bfloat16)
        sin = torch.sin(angles).to(torch.bfloat16)
    else:
        cos = torch.cos(angles).repeat(1, 2).to(torch.bfloat16)
        sin = torch.sin(angles).repeat(1, 2).to(torch.bfloat16)

    ref_q = _ref_rotary(q, cos, sin, complex_mode=complex_mode)
    ref_k = _ref_rotary(k, cos, sin, complex_mode=complex_mode)

    impl = MacaApplyRotaryEmbImpl(enable_fp32_compute=fp32_compute)
    q_in = q.clone()
    k_in = k.clone()
    out_q, out_k = impl.forward(q_in, k_in, cos, sin, inplace=inplace, complex_mode=complex_mode)

    if rope_dim < head_dim:
        # Tail unrotated dimensions must be bit-exact (especially out-of-place).
        torch.testing.assert_close(out_q[..., rope_dim:], q[..., rope_dim:], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_k[..., rope_dim:], k[..., rope_dim:], atol=0.0, rtol=0.0)

    if fp32_compute:
        torch.testing.assert_close(out_q.float(), ref_q.float(), atol=1.6e-2, rtol=1.6e-2)
        torch.testing.assert_close(out_k.float(), ref_k.float(), atol=1.6e-2, rtol=1.6e-2)
    else:
        # BF16 non-FMA arithmetic can differ by 1-2 BF16 ULPs (~1.6% relative) from FP32 oracle.
        torch.testing.assert_close(out_q.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_k.float(), ref_k.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('shape', [(17, 1024), (2, 13, 3072)])
def test_silu_and_mul_precision(inplace, shape):
    torch.manual_seed(99)
    x = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    ref = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)

    impl = MacaSiluAndMulImpl(inplace=inplace)
    out = impl.forward(x.clone())
    assert out.shape == ref.shape
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert max_diff < 5e-2, f'silu_and_mul(inplace={inplace}) max_diff={max_diff}'
