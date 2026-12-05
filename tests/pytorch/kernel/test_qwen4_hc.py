# Copyright (c) OpenMMLab. All rights reserved.
import math
from types import SimpleNamespace

import pytest
import torch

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

    assert qwen4_hc._use_triton(hyper_input)
    mixed, injection = hc.mix(hyper_input)
    with monkeypatch.context() as eager:
        eager.setattr(qwen4_hc, '_use_triton', lambda _: False)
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
        eager.setattr(qwen4_hc, '_use_triton', lambda _: False)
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


@pytest.mark.parametrize('fallback', ['rows', 'hook', 'global_hook', 'dependency'])
@torch.inference_mode()
def test_qwen4_hc_small_m_fallback_matches_previous_cuda_path(monkeypatch, fallback):
    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as ops

    config = SimpleNamespace(hidden_size=2048, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
    hc = qwen4_hc.Qwen4GatedResidual(config, torch.bfloat16, 'cuda', use_combine=False)
    rows = 17 if fallback == 'rows' else 1
    x = torch.randn(1, rows, 8192, device='cuda', dtype=torch.bfloat16)
    xn = ops.grouped_gemma_rmsnorm(x, hc.hc_norm.weight, config.rms_norm_eps, config.hc_count)
    low = ops.hc_silu(hc.input_mix_weight_down(xn), config.hc_count, xn.dtype)
    expected = ops.hc_gate_mix(xn, hc.input_mix_weight_up(low), config.hc_count)

    if fallback in ('hook', 'global_hook'):
        calls = []

        def hook(module, *_):
            if module is hc.input_mix_weight_up:
                calls.append(True)

        register = (hc.input_mix_weight_up.register_forward_hook if fallback == 'hook'
                    else torch.nn.modules.module.register_module_forward_hook)
        with register(hook):
            mixed, injection = hc.mix(x)
        assert calls == [True]
    else:
        if fallback == 'dependency':
            monkeypatch.setattr(ops, '_get_hc_up_gate_mix_small_m', lambda _: None)
        mixed, injection = hc.mix(x)
    assert injection is None
    torch.testing.assert_close(mixed, expected, atol=0, rtol=0)
