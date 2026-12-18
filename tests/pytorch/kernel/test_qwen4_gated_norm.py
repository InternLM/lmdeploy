# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None,
                                reason='NVIDIA CUDA required')
requires_hopper = pytest.mark.skipif(
    torch.cuda.is_available() and torch.version.cuda is not None and torch.cuda.get_device_capability() != (9, 0),
    reason='Hopper CUDA required')


@requires_hopper
@pytest.mark.parametrize('rows', [1, 32, 263, 1025])
@torch.inference_mode()
def test_qwen4_gated_norm(rows):
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm

    # Use independent padded row strides and storage offsets for the two inputs.
    generator = torch.Generator(device='cuda').manual_seed(17)
    options = dict(device='cuda', dtype=torch.bfloat16)
    x = torch.randn((rows, 160), generator=generator, **options)[:, 8:136]
    gate = torch.randn((rows, 256), generator=generator, **options)[:, 16:144]
    weight = torch.randn(128, generator=generator, **options)
    norm = sigmoid_rms_norm(x, weight, gate, 1e-6)
    assert norm.is_contiguous()
    assert all(norm.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr() for tensor in (x, gate, weight))
    inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    expected = ((x.float() * inv_rms) * weight.float() * gate.float().sigmoid()).bfloat16()
    torch.testing.assert_close(norm, expected, rtol=0.008, atol=1e-6)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sigmoid_rms_norm(x, weight, gate, 1e-6)
    x.neg_()
    graph.replay()
    torch.testing.assert_close(out, -norm, rtol=0, atol=0)


@pytest.mark.parametrize(('case', 'message'), [
    ('rank', r'shape \(rows, 128\)'),
    ('empty', 'at least one row'),
    ('width', r'shape \(rows, 128\)'),
    ('gate_shape', 'gate must have the same shape as x'),
    ('x_inner_stride', 'unit inner stride'),
    ('gate_inner_stride', 'unit inner stride'),
    ('weight_shape', 'weight must be a contiguous tensor of shape'),
    ('weight_stride', 'weight must be a contiguous tensor of shape'),
    ('weight_dtype', r'must have dtype torch\.bfloat16'),
    ('weight_device', 'same NVIDIA CUDA device'),
    ('cpu', 'same NVIDIA CUDA device'),
    ('inactive_device', 'current CUDA device'),
    ('other_arch', r'CUDA compute capability 9\.0'),
    ('sparse_gate', 'must be strided tensors'),
    ('negative_view', 'lazy negative views'),
    ('none_gate', 'must be torch.Tensor instances'),
    ('non_tensor_gate', 'must be torch.Tensor instances'),
    ('requires_grad', 'has no autograd support'),
])
def test_qwen4_gated_norm_rejects_unsupported_inputs(case, message, monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm, try_sigmoid_rms_norm

    rows = 0 if case == 'empty' else 2
    width = 96 if case == 'width' else 128
    options = dict(device='cpu' if case == 'cpu' else 'cuda', dtype=torch.bfloat16)
    x = torch.empty((rows, width), **options)
    gate = torch.empty_like(x)
    weight = torch.empty(width, **options)
    if case == 'rank':
        x = x.unsqueeze(0)
    elif case == 'gate_shape':
        gate = gate[:1]
    elif case == 'x_inner_stride':
        x = torch.empty((width, rows), **options).t()
    elif case == 'gate_inner_stride':
        gate = torch.empty((rows, width * 2), **options)[:, ::2]
    elif case == 'weight_shape':
        weight = weight[:-1]
    elif case == 'weight_stride':
        weight = torch.empty(width * 2, **options)[::2]
    elif case == 'weight_dtype':
        weight = torch.empty_like(weight, dtype=torch.float32)
    elif case == 'weight_device':
        weight = torch.empty_like(weight, device='cpu')
    elif case == 'inactive_device':
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: x.device.index + 1)
    elif case == 'other_arch':
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 0))
    elif case == 'sparse_gate':
        gate = torch.zeros_like(gate).to_sparse()
    elif case == 'negative_view':
        gate = torch._neg_view(gate)
    elif case == 'none_gate':
        gate = None
    elif case == 'non_tensor_gate':
        gate = []
    elif case == 'requires_grad':
        weight.requires_grad_()

    with pytest.raises(ValueError, match=message):
        sigmoid_rms_norm(x, weight, gate, 1e-6)
    assert try_sigmoid_rms_norm(x, weight, gate, 1e-6) is None


@pytest.mark.parametrize('case', [
    'width', 'weight_stride', 'activation', 'residual', 'prenorm', 'fp8', 'other_arch',
    'gate_inner_stride', 'weight_shape', 'none_gate',
])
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
    if case == 'weight_shape':
        layer.weight = torch.nn.Parameter(layer.weight[:-1])
    if case == 'gate_inner_stride':
        gate = torch.ones((2, width * 2), device=x.device, dtype=x.dtype)[:, ::2]
    if case == 'none_gate':
        gate = None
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
    # Dispatch validates the same inputs before considering prefill metadata.
    assert layer(x, gate, residual=residual, prenorm=prenorm, prefill_layout=()) is expected


def test_qwen35_gated_norm_default():
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from lmdeploy.pytorch.nn import RMSNormGated

    assert Qwen3_5GatedDeltaNet.norm_cls is RMSNormGated


@requires_hopper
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
