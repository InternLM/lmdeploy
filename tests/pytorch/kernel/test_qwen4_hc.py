# Copyright (c) OpenMMLab. All rights reserved.
import math
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda import gated_residual as cuda_gated_residual
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.models import qwen4_hc

pytestmark = pytest.mark.skipif(torch.version.cuda is None or not torch.cuda.is_available(),
                                reason='NVIDIA CUDA required')


@pytest.mark.parametrize('leading_shape, hidden_size, rank, block_dtype', [
    ((1, 1), 2048, 256, torch.bfloat16),  # single-token decode
    ((17, ), 2048, 256, torch.float32),  # packed prefill, FP32 shared-expert sum
    ((2, 3), 513, 37, torch.bfloat16),  # tail masks in the hidden and low-rank tiles
    ((1, 33), 2048, 256, None),  # final mixer has no injection projection
])
@torch.inference_mode()
def test_qwen4_hc_cuda_matches_eager(monkeypatch, leading_shape, hidden_size, rank, block_dtype):
    count = 4
    config = SimpleNamespace(hidden_size=hidden_size, hc_count=count, hc_lowrank=rank, rms_norm_eps=1e-6)
    with get_device_manager().context(DeviceContext('cuda')):
        hc = qwen4_hc.Qwen4GatedResidual(config, torch.bfloat16, 'cuda', use_combine=block_dtype is not None)
    rng = torch.Generator(device='cuda').manual_seed(51)
    hc.hc_norm.weight.uniform_(-0.5, 0.5, generator=rng)
    for projection in (hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight):
        if projection is not None:
            bound = projection.in_features**-0.5
            projection.weight.uniform_(-bound, bound, generator=rng)

    # Use pitch larger than the row width and retain LMDeploy's leading axes.
    rows = math.prod(leading_shape)
    width = count * hidden_size
    x = torch.randn(2 * rows, width, device='cuda', dtype=torch.bfloat16, generator=rng)[::2]
    if rows > 1:
        x[0].zero_()
    hyper_input = x.view(*leading_shape, width)

    assert cuda_gated_residual._use_triton(hyper_input)
    mixed, injection = hc.mix(hyper_input)
    with monkeypatch.context() as eager:
        eager.setattr(cuda_gated_residual, '_use_triton', lambda _: False)
        expected_mix, expected_injection = hc.mix(hyper_input)

    # Composing BF16 GEMMs with FP32 reductions can move values near zero.
    torch.testing.assert_close(mixed, expected_mix, atol=2e-3, rtol=1.6e-2)
    if block_dtype is None:
        assert injection is expected_injection is None
        return

    torch.testing.assert_close(injection, expected_injection, atol=2e-3, rtol=1.6e-2)
    block = torch.randn(2 * rows, hidden_size, device='cuda', dtype=block_dtype, generator=rng)[::2]
    block = block.view(*leading_shape, hidden_size)
    combined = hc.combine(hyper_input, block, injection)
    with monkeypatch.context() as eager:
        eager.setattr(cuda_gated_residual, '_use_triton', lambda _: False)
        expected_combined = hc.combine(hyper_input, block, injection)
    torch.testing.assert_close(combined, expected_combined)


@pytest.mark.parametrize('rows', [1, 9])
@torch.inference_mode()
def test_qwen4_hc_small_m_preserves_hopper_arithmetic(rows):
    from lmdeploy.pytorch.kernels.cuda.qwen4_hc import try_hc_up_gate_mix_small_m

    kwargs = dict(device='cuda', dtype=torch.bfloat16)
    low = torch.zeros(1, rows, 256, **kwargs)
    weight = torch.zeros(8192, 256, **kwargs)
    xn = torch.zeros(1, rows, 8192, **kwargs)
    xn[..., :2] = 1

    # The native first K half adds 4 to 2**30 before the second half cancels
    # the large term. Contiguous K halves cancel first and leave a logit of 4.
    low[..., [0, 4, 16]] = 1
    weight[0, 0] = 2**30
    weight[0, 4] = -(2**30)
    weight[0, 16] = 4
    # Rounding this second logit to BF16 before sigmoid changes the BF16 mix.
    low[..., 32] = 1.0078125
    weight[1, 32] = -1.140625

    mixed = try_hc_up_gate_mix_small_m(low, xn, weight, 4)
    if mixed is None:
        pytest.skip('The optional SM90 CuTe DSL kernel is unavailable')
    expected = torch.zeros(1, rows, 2048, **kwargs)
    expected[..., 0] = 0.125
    expected[..., 1] = 0.06005859375
    torch.testing.assert_close(mixed, expected, atol=0, rtol=0)


@pytest.mark.parametrize('fallback', ['rows', 'dependency'])
@torch.inference_mode()
def test_qwen4_hc_small_m_fallback_matches_previous_cuda_path(monkeypatch, fallback):
    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as ops

    config = SimpleNamespace(hidden_size=2048, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
    with get_device_manager().context(DeviceContext('cuda')):
        hc = qwen4_hc.Qwen4GatedResidual(config, torch.bfloat16, 'cuda', use_combine=False)
    rng = torch.Generator(device='cuda').manual_seed(97)
    hc.hc_norm.weight.uniform_(-0.5, 0.5, generator=rng)
    for projection in (hc.input_mix_weight_down, hc.input_mix_weight_up):
        bound = projection.in_features**-0.5
        projection.weight.uniform_(-bound, bound, generator=rng)
    rows = 17 if fallback == 'rows' else 1
    x = torch.randn(1, rows, 8192, device='cuda', dtype=torch.bfloat16, generator=rng)
    xn = ops.grouped_gemma_rmsnorm(x, hc.hc_norm.weight, config.rms_norm_eps, config.hc_count)
    low = ops.hc_silu(hc.input_mix_weight_down(xn), config.hc_count, xn.dtype)
    expected = ops.hc_gate_mix(xn, hc.input_mix_weight_up(low), config.hc_count)

    if fallback == 'dependency':
        monkeypatch.setattr(ops, '_get_hc_up_gate_mix_small_m', lambda _: None)
    mixed, injection = hc.mix(x)
    assert injection is None
    torch.testing.assert_close(mixed, expected, atol=0, rtol=0)


@pytest.mark.parametrize('rows, block_dtype', [
    (1, torch.bfloat16), (2, torch.float32), (4032, torch.bfloat16), (4096, torch.float32),
])
@torch.inference_mode()
def test_qwen4_hc_combine_norm_preserves_residual_rounding(rows, block_dtype):
    from lmdeploy.pytorch.kernels.cuda.qwen4_hc import grouped_gemma_rmsnorm

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Qwen4 fused combine and norm requires SM90')
    config = SimpleNamespace(hidden_size=2048,
                             hc_count=4,
                             hc_lowrank=256,
                             rms_norm_eps=1e-6)
    writer = qwen4_hc.Qwen4GatedResidual(config,
                                         torch.bfloat16,
                                         'cuda',
                                         tiled_norm=True)
    reader = qwen4_hc.Qwen4GatedResidual(config,
                                         torch.bfloat16,
                                         'cuda',
                                         tiled_norm=True,
                                         use_combine=False)
    rng = torch.Generator(device='cuda').manual_seed(17)
    bf16 = dict(device='cuda', dtype=torch.bfloat16, generator=rng)
    residual = torch.randn(1, rows, 8192, **bf16)
    block = torch.randn(1,
                        rows,
                        2048,
                        dtype=block_dtype,
                        device='cuda',
                        generator=rng)
    if rows <= 16:
        injection = torch.randn(1, rows, 272, **bf16)[..., 256:260]
    else:
        injection = torch.randn(1, rows, 4, **bf16)
    reader.hc_norm.weight.uniform_(-0.5, 0.5, generator=rng)
    combined = writer.combine(residual, block, injection)
    normalized = grouped_gemma_rmsnorm(combined,
                                       reader.hc_norm.weight,
                                       config.rms_norm_eps,
                                       4,
                                       tiled=True)

    fused_residual, fused_norm = writer.combine_and_normalize(
        residual, block, injection, reader)
    assert fused_norm is not None
    assert torch.equal(fused_residual.view(torch.int16),
                       combined.view(torch.int16))
    assert torch.equal(fused_norm.view(torch.int16),
                       normalized.view(torch.int16))

    if rows <= 16:
        # The model falls back to the existing combine for a pitched block.
        pitched_block = torch.empty(1, 2, 2049, device='cuda', dtype=block_dtype)[..., :2048]
        pitched_block.copy_(block.expand_as(pitched_block))
        pitched_residual = residual.expand(1, 2, 8192).contiguous()
        pitched_injection = injection.expand(1, 2, 4)
        fallback, fallback_norm = writer.combine_and_normalize(pitched_residual, pitched_block, pitched_injection,
                                                               reader)
        assert fallback_norm is None
        assert torch.equal(fallback.view(torch.int16),
                           writer.combine(pitched_residual, pitched_block, pitched_injection).view(torch.int16))

    reader.tiled_norm = False
    fallback_residual, fallback_norm = writer.combine_and_normalize(
        residual, block, injection, reader)
    assert fallback_norm is None
    assert torch.equal(fallback_residual.view(torch.int16),
                       combined.view(torch.int16))


@pytest.mark.parametrize('leading_shape', [(), (3, ), (2, 1), (2, 1, 3), (2, 0, 3)])
@torch.inference_mode()
def test_qwen4_hc_combine_norm_direct_layouts(monkeypatch, leading_shape):
    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as ops

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Qwen4 fused combine and norm requires SM90')
    bf16 = dict(device='cuda', dtype=torch.bfloat16, generator=torch.Generator(device='cuda').manual_seed(61))
    residual = torch.randn(*leading_shape, 8192, **bf16)
    block = torch.randn(*leading_shape, 2048, **{**bf16, 'dtype': torch.float32})
    injection = torch.randn(*leading_shape, 272, **bf16)[..., 256:260]
    weight = torch.randn(8192, **bf16)
    if leading_shape == (2, 1):
        # The singleton axis's stride need not describe the distance between rows.
        injection = injection.as_strided(injection.shape, (272, 4, 1))
    if residual.numel() == 0:
        monkeypatch.setattr(ops, '_hc_combine_norm_sm90', None)

    combined, normalized = ops.hc_combine_norm_sm90(residual, block, injection, weight, 1e-6)
    for output in (combined, normalized):
        assert output.shape == residual.shape
        assert output.device == residual.device and output.dtype == torch.bfloat16
        assert output.is_contiguous()
    if residual.numel():
        ref = ops.hc_combine(residual, block, injection, 4)
        ref_norm = ops.grouped_gemma_rmsnorm(ref, weight, 1e-6, 4, tiled=True)
        assert torch.equal(combined.view(torch.int16), ref.view(torch.int16))
        assert torch.equal(normalized.view(torch.int16), ref_norm.view(torch.int16))


@pytest.mark.parametrize('argument, invalid', [
    ('residual', lambda x: x[..., :-1]),
    ('residual', lambda x: x.half()),
    ('residual', lambda x: x.transpose(0, 1)),
    ('block', lambda x: x[:, :1]),
    ('block', lambda x: x.half()),
    ('block', lambda x: x.transpose(0, 1)),
    ('injection', lambda x: x[..., :3]),
    ('injection', lambda x: x[:, :1]),
    ('injection', lambda x: x.float()),
    ('injection', lambda x: x.repeat_interleave(2, dim=-1)[..., ::2]),
    ('injection', lambda x: x.transpose(0, 1)),
    ('weight', lambda x: x[:-1]),
    ('weight', lambda x: x.float()),
    ('weight', lambda x: x.repeat_interleave(2)[::2]),
    ('block', lambda x: x.cpu()),
    ('residual', lambda x: x.cpu()),
])
@torch.inference_mode()
def test_qwen4_hc_combine_norm_rejects_invalid_direct_inputs(monkeypatch, argument, invalid):
    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as ops

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Qwen4 fused combine and norm requires SM90')
    bf16 = dict(device='cuda', dtype=torch.bfloat16)
    operands = dict(residual=torch.zeros(2, 2, 8192, **bf16), block=torch.zeros(2, 2, 2048, **bf16),
                    injection=torch.zeros(2, 2, 4, **bf16), weight=torch.zeros(8192, **bf16))
    operands[argument] = invalid(operands[argument])
    monkeypatch.setattr(ops, '_hc_combine_norm_sm90', None)
    with pytest.raises(ValueError, match='HC combine and norm requires'):
        ops.hc_combine_norm_sm90(**operands, eps=1e-6)


@torch.inference_mode()
def test_qwen4_hc_combine_norm_preserves_fma_and_rounds_before_norm():
    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as ops

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Qwen4 fused combine and norm requires SM90')
    bf16 = dict(device='cuda', dtype=torch.bfloat16)
    fp32 = dict(device='cuda', dtype=torch.float32)
    injection = torch.full((1, 4), 0.5, **bf16)

    def original_fp32(residual, block):
        out = torch.empty(1, 8192, **fp32)
        ops._hc_combine_kernel[(1, 4)](
            residual, block, injection, out, 8192, 2048, 4, 2048, 4, 4, 512)
        return out

    gate = original_fp32(torch.zeros(1, 8192, **bf16), torch.ones(1, 2048, **fp32))[0, 0]
    rng = torch.Generator(device='cuda').manual_seed(83)
    residual = torch.randn(1, 8192, **bf16, generator=rng)
    block = torch.randn(1, 2048, **fp32, generator=rng)
    weight = torch.randn(8192, **bf16, generator=rng)
    residual[0, 0] = -1
    block[0, 0] = gate.reciprocal()

    wide = original_fp32(residual, block)
    # Separate multiply/add would cancel to zero at this feature.
    assert block[0, 0] * gate + residual[0, 0] == 0
    assert wide[0, 0] != 0
    ref = ops.hc_combine(residual, block, injection, 4)
    assert torch.equal(ref.view(torch.int16), wide.to(torch.bfloat16).view(torch.int16))
    ref_norm = ops.grouped_gemma_rmsnorm(ref, weight, 1e-6, 4, tiled=True)
    unrounded_norm = ops.grouped_gemma_rmsnorm(wide, weight, 1e-6, 4, tiled=True).to(torch.bfloat16)
    assert not torch.equal(ref_norm.view(torch.int16), unrounded_norm.view(torch.int16))

    fused, fused_norm = ops.hc_combine_norm_sm90(residual, block, injection, weight, 1e-6)
    assert torch.equal(fused.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(fused_norm.view(torch.int16), ref_norm.view(torch.int16))
