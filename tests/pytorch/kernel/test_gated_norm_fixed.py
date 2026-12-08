# Copyright (c) OpenMMLab. All rights reserved.
"""Fixed-config gated norm numerical, interface and CUDA Graph contracts."""
import pytest
import torch

from lmdeploy.pytorch.backends.cuda import batch_invariant
from lmdeploy.pytorch.nn.gated_delta import build_rmsnorm_gated

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def norm(monkeypatch, width, dtype, activation='sigmoid', **kwargs):
    from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1
    for kernel in (layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1):
        monkeypatch.setattr(kernel.fn, 'configs', kernel.fn.configs)
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    return build_rmsnorm_gated(width, eps=1e-5, activation=activation, device='cuda', dtype=dtype, **kwargs)


@pytest.mark.parametrize('width', [64, 128, 256, 512, 1024, 4096])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('activation', ['sigmoid', 'silu'])
@torch.inference_mode()
def test_fixed_norm_batch_positions(monkeypatch, width, dtype, activation):
    layer = norm(monkeypatch, width, dtype, activation)
    torch.manual_seed(103)
    layer.weight.copy_(torch.randn_like(layer.weight))
    x = torch.randn(257, width, device='cuda', dtype=dtype)
    g = torch.randn_like(x)
    reference = layer(x[:1], g[:1])
    for rows in [1, 2, 8, 17, 32, 64, 257]:
        for position in sorted({0, rows // 2, rows - 1}):
            xx, gg = x[:rows].clone(), g[:rows].clone()
            xx[position] = x[0]
            gg[position] = g[0]
            actual = layer(xx, gg)
            assert torch.equal(actual[position:position + 1], reference)
    fp = x.float()
    ref = fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-5) * layer.weight.float()
    ref *= torch.sigmoid(g.float()) * (g.float() if activation == 'silu' else 1)
    tol = 2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 2e-5)
    torch.testing.assert_close(layer(x, g).float(), ref, atol=tol, rtol=tol)


@pytest.mark.parametrize('width', [128, 1024])
@pytest.mark.parametrize('residual_in_fp32', [False, True])
@torch.inference_mode()
def test_residual_prenorm_strides(monkeypatch, width, residual_in_fp32):
    layer = norm(monkeypatch, width, torch.bfloat16)
    x = torch.randn(width, 17, device='cuda', dtype=torch.bfloat16).t()
    g = torch.randn_like(x)
    residual = torch.randn_like(x, dtype=torch.float32 if residual_in_fp32 else x.dtype)
    actual, saved = layer(x, g, residual=residual, prenorm=True, residual_in_fp32=residual_in_fp32)
    total = x.float() + residual.float()
    expected = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-5) * torch.sigmoid(g.float())
    assert saved.dtype == residual.dtype
    torch.testing.assert_close(saved, total.to(residual.dtype), atol=0, rtol=0)
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    output, saved_no_residual = layer(x, g, prenorm=True, residual_in_fp32=residual_in_fp32)
    assert saved_no_residual.dtype == (torch.float32 if residual_in_fp32 else x.dtype)
    assert torch.equal(saved_no_residual, x.to(saved_no_residual.dtype))
    assert torch.equal(output, layer(x.contiguous(), g.contiguous()))


@pytest.mark.parametrize('width', [128, 1024])
@torch.inference_mode()
def test_single_config_ignores_timing_cache_and_graph(monkeypatch, width):
    from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel, layer_norm_gated_fwd_kernel1
    layer = norm(monkeypatch, width, torch.bfloat16, elementwise_affine=False)
    tuner = (layer_norm_gated_fwd_kernel if width <= 512 else layer_norm_gated_fwd_kernel1).fn
    def no_tuning(*args, **kwargs):
        raise AssertionError('Fixed BI config must not load/benchmark tuning winners')
    monkeypatch.setattr(tuner, '_bench', no_tuning)
    monkeypatch.setattr(tuner, 'check_disk_cache', no_tuning)
    x = torch.randn(17, width, device='cuda', dtype=torch.bfloat16)
    g = torch.randn_like(x)
    ref = layer(x, g)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = layer(x, g)
    for _ in range(8):
        graph.replay()
        assert torch.equal(output, ref)
