# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None,
                                reason='NVIDIA CUDA required')


@pytest.mark.parametrize('rows', [1, 32, 263, 1025])
@torch.inference_mode()
def test_qwen4_gated_norm(rows):
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm

    # Preserve the row stride of the packed QKVZ projection on the reference path.
    generator = torch.Generator(device='cuda').manual_seed(17)
    options = dict(device='cuda', dtype=torch.bfloat16)
    x = torch.randn((rows, 128), generator=generator, **options)
    gate = torch.randn((rows, 256), generator=generator, **options)[:, :128]
    weight = torch.randn(128, generator=generator, **options)
    norm = sigmoid_rms_norm(x, weight, gate, 1e-6)
    inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    expected = ((x.float() * inv_rms) * weight.float() * gate.float().sigmoid()).bfloat16()
    torch.testing.assert_close(norm, expected, rtol=0.008, atol=1e-6)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sigmoid_rms_norm(x, weight, gate, 1e-6)
    x.neg_()
    graph.replay()
    torch.testing.assert_close(out, -norm, rtol=0, atol=0)


@pytest.mark.parametrize('case', ['width', 'weight_stride', 'activation', 'residual', 'prenorm', 'fp8', 'other_arch'])
@torch.inference_mode()
def test_qwen4_gated_norm_fallback(case, monkeypatch):
    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.models.qwen4 import Qwen4GatedRMSNorm

    width = 64 if case == 'width' else 128
    activation = 'silu' if case == 'activation' else 'sigmoid'
    with get_device_manager().context(DeviceContext('cuda')):
        layer = Qwen4GatedRMSNorm(width, activation=activation, dtype=torch.bfloat16, device='cuda')
    x = torch.zeros((2, width), device='cuda', dtype=torch.bfloat16)
    gate = torch.ones_like(x)
    if case == 'weight_stride':
        layer.weight = torch.nn.Parameter(torch.ones(width * 2, device='cuda', dtype=x.dtype)[::2])
    if case == 'fp8':
        x = x.to(torch.float8_e4m3fn)
    if case == 'other_arch':
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 0))

    residual = x if case == 'residual' else None
    prenorm = case == 'prenorm'
    expected = object()

    def fallback(value, weight, z, residual_arg, prenorm_arg, residual_in_fp32):
        assert value is x and weight is layer.weight and z is gate
        assert residual_arg is residual and prenorm_arg == prenorm and not residual_in_fp32
        return expected

    monkeypatch.setattr(layer.impl, 'forward', fallback)
    assert layer(x, gate, residual=residual, prenorm=prenorm) is expected


def test_qwen35_gated_norm_default():
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from lmdeploy.pytorch.nn import RMSNormGated

    assert Qwen3_5GatedDeltaNet.norm_cls is RMSNormGated


@torch.inference_mode()
def test_qwen4_gated_norm_batch_invariance():
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm

    generator = torch.Generator(device='cuda').manual_seed(601)
    options = dict(generator=generator, device='cuda', dtype=torch.bfloat16)
    x, gate = (torch.randn((8192, 128), **options) for _ in range(2))
    weight = torch.randn(128, **options)
    combined = sigmoid_rms_norm(x, weight, gate, 1e-6)
    separate = torch.cat([sigmoid_rms_norm(a, weight, b, 1e-6)
                          for a, b in zip(x.split(128), gate.split(128))])
    torch.testing.assert_close(combined, separate, atol=0, rtol=0)
