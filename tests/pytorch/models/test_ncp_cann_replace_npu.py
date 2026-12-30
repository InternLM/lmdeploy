# Copyright (c) OpenMMLab. All rights reserved.
"""NPU op-level gate for the stage-1 CANN replacements (card-restricted).

Compares the torch_npu-accelerated Default*Impl NPU branches against the
unchanged eager fp32 reference chains (the M0 Default*Impl reference).
Run: ASCEND_RT_VISIBLE_DEVICES=<card> pytest tests/pytorch/models/test_ncp_cann_replace_npu.py
"""
import pytest
import torch

from lmdeploy.pytorch.backends.default.concept_injection import DefaultConceptInjectionImpl
from lmdeploy.pytorch.backends.default.residual_mlp import DefaultResidualMLPImpl
from lmdeploy.pytorch.models.ncp.layers import NCPNorm

pytest.importorskip('torch_npu')

DEV = torch.device('npu')
BF = torch.bfloat16
EPS_MLP = 1e-6


def _rms(x, weight, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()


@pytest.mark.parametrize('kind', ['standard', 'zero_centered'])
@pytest.mark.parametrize('rows', [1, 4, 16, 128])
def test_ncp_norm_npu_matches_fp32_reference(kind, rows):
    norm = NCPNorm(512, 1e-6, kind, BF, DEV)
    norm.weight.data.uniform_(-0.2, 0.2)
    hidden = torch.randn(rows, 512, dtype=BF, device=DEV)
    gain = norm.effective_gain() if kind == 'zero_centered' else norm.weight
    expected = _rms(hidden, gain, 1e-6).to(BF)
    assert torch.equal(norm(hidden), expected)


def test_ncp_norm_npu_large_rows_within_one_ulp():
    torch.manual_seed(3)
    norm = NCPNorm(4096, 1e-6, 'zero_centered', BF, DEV)
    hidden = torch.randn(1024, 4096, dtype=BF, device=DEV)
    expected = _rms(hidden, norm.effective_gain(), 1e-6).to(BF)
    got = norm(hidden)
    if not torch.equal(got, expected):
        n_diff = int((got != expected).sum())
        # aclnnRmsNorm's fp32 mean reduction order differs from the eager
        # chain for wide rows; every differing element stays within 1 bf16
        # ulp (probe: <=8 of 4.2M elements at rows=1024).
        assert n_diff / expected.numel() < 1e-5, n_diff
        torch.testing.assert_close(got, expected, rtol=2**-7, atol=2**-9)


def test_concept_injection_npu_matches_reference():
    op = DefaultConceptInjectionImpl()
    g = torch.Generator().manual_seed(1)
    weight = (torch.randn(4096, generator=g) * 0.1).bfloat16().to(DEV)
    diag = (torch.randn(4096, generator=g) * 0.2).bfloat16().to(DEV)
    hidden = torch.randn(16, 4096, generator=g).bfloat16().to(DEV)
    streams = tuple(torch.randn(16, 4096, generator=g).bfloat16().to(DEV) for _ in range(4))
    for prepared in (False, True):
        scale = weight if prepared else weight + 1.0
        expected = (((_rms(hidden, scale, 1e-5)) * diag.float())).bfloat16()
        got = op.forward(hidden, scale if prepared else weight, diag, prepared_scale=prepared)
        assert torch.equal(got, expected)
        added = op.forward_add(streams, hidden, scale if prepared else weight, diag, prepared_scale=prepared)
        assert all(torch.equal(a, s + got) for a, s in zip(added, streams))
    empty = hidden[:0]
    assert op.forward(empty, weight, diag).shape == (0, 4096)


def test_residual_mlp_npu_matches_eager_fp32_reference():
    torch.manual_seed(42)
    op = DefaultResidualMLPImpl()
    rows, width, hidden = 16, 4096, 512

    def tensor(*shape):
        return (torch.randn(*shape) * 0.02).bfloat16().to(DEV)

    attention, residual = tensor(rows, width), tensor(rows, width)
    scales = tuple(tensor(width) for _ in range(3))
    fc1, fc2 = tensor(2 * hidden, width), tensor(width, hidden)
    got = op.forward(attention, residual, *scales, fc1, fc2, 2048)

    # eager fp32 reference (the unchanged M0 Default*Impl chain, incl. the
    # original fp32 silu instead of the fused aclnnSwiglu). The scales go
    # through the same bf16 `+1.0` the impl applies before its fp32 cast.
    att_scale = (scales[0] + 1.0).float()
    post_scale = (scales[1] + 1.0).float()
    mlp_scale = (scales[2] + 1.0).float()
    att_f = attention.float()
    att_norm = _rms(att_f, torch.ones(width, device=DEV), EPS_MLP)
    combined = residual.float() + att_norm * att_scale
    combined_inv = torch.rsqrt(combined.square().mean(-1, keepdim=True) + EPS_MLP)
    normalized = ((combined * combined_inv) * post_scale).bfloat16()
    packed = torch.nn.functional.linear(normalized, fc1)
    gate, up = packed[:, :hidden], packed[:, hidden:]
    activated = ((gate.float() * torch.sigmoid(gate.float())) * up.float()).bfloat16()
    projected = torch.nn.functional.linear(activated, fc2)
    proj_inv = torch.rsqrt(projected.float().square().mean(-1, keepdim=True) + EPS_MLP)
    expected = (combined + projected.float() * proj_inv * mlp_scale).bfloat16()
    assert torch.equal(got, expected)
