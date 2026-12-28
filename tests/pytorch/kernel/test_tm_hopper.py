# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Hopper routing must work without loading the TurboMind extension."""

import sys
from types import SimpleNamespace

import pytest
import torch

import lmdeploy
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda.awq_modules import AwqLinearW4A16Impl
from lmdeploy.pytorch.backends.cuda.tm_moe_modules import (
    tm_moe_route,
    tm_mxfp4_route,
    turbomind_moe_support_reason,
    turbomind_mxfp4_support_reason,
)
from lmdeploy.pytorch.backends.cuda.tm_probe import turbomind_support_reason
from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.linear import AwqLinear, TmGemmLinear, build_linear
from lmdeploy.pytorch.nn.moe import build_fused_moe
from tests.pytorch.tm_4bit_utils import IS_HOPPER


def _mock_cuda(monkeypatch, capability):
    def get_capability(device):
        assert device == 3
        return capability

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 3)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', get_capability)


@pytest.fixture(params=['mock', 'live'] if IS_HOPPER else ['mock'])
def hopper(monkeypatch, request):
    # Block both import forms even if another test already loaded the package.
    monkeypatch.delattr(lmdeploy, 'turbomind', raising=False)
    monkeypatch.setitem(sys.modules, 'lmdeploy.turbomind', None)
    monkeypatch.setenv('LMDEPLOY_TM_KERNELS', 'auto')
    monkeypatch.setattr(envs, 'w4a16_gemm_backend', 'auto')
    if request.param == 'mock':
        _mock_cuda(monkeypatch, (9, 0))
        return torch.device('cpu')
    return torch.device('cuda')


def _reasons():
    return (
        turbomind_support_reason(512, 256, 4, 128),
        turbomind_moe_support_reason(512, 256, 4, 128),
        turbomind_mxfp4_support_reason(512, 256),
    )


def test_probe_preconditions_precede_device_query(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: pytest.fail('unexpected device query'))
    assert _reasons() == ('CUDA is unavailable',) * 3
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert 'w_bit' in turbomind_support_reason(512, 256, 8, 128)
    assert 'fusion_type' in turbomind_support_reason(512, 256, 4, 128, fusion_type='gelu')
    assert 'group_size' in turbomind_moe_support_reason(512, 256, 4, 0)


def test_hopper_rejected_before_import(hopper):
    for reason in _reasons():
        assert 'Hopper (SM90)' in reason


@pytest.mark.parametrize('method', ['awq', 'gptq', 'compressed-tensors'])
def test_hopper_dense_auto_uses_triton(hopper, method):
    config = QuantizationConfig(quant_method=method, bits=4, group_size=128)
    with build_model_context(BuildModelContext(quant_config=config)):
        layer = build_linear(512, 256, bias=False, device=hopper, quant_config={})
    assert isinstance(layer, TmGemmLinear)
    assert isinstance(layer.impl, AwqLinearW4A16Impl)
    assert layer.cpu_resident is False
    assert layer.qweight.device.type == hopper.type
    if hopper.type == 'cuda':
        # Each packed INT4 code is one, so every output is the sum of the input.
        layer.qweight.fill_(0x11111111)
        layer.qzeros.zero_()
        layer.scales.fill_(1)
        layer.update_weights()
        out = layer(torch.ones(1, 1, 512, dtype=torch.float16, device=hopper))
        torch.testing.assert_close(out, torch.full((1, 1, 256), 512, dtype=torch.float16, device=hopper))


@pytest.mark.parametrize('linear', [TmGemmLinear, AwqLinear])
def test_hopper_dense_forced_raises(hopper, monkeypatch, linear):
    monkeypatch.setattr(envs, 'w4a16_gemm_backend', 'turbomind')
    with pytest.raises(RuntimeError, match='Hopper.*SM90'):
        linear(512, 256, w_bit=4, group_size=128, bias=False, device=hopper)


def test_hopper_grouped_w4a16_route(hopper, monkeypatch):
    assert 'Hopper (SM90)' in tm_moe_route(128, 4, torch.float16, 512, 256)
    monkeypatch.setenv('LMDEPLOY_TM_KERNELS', 'moe_grouped=on')
    with pytest.raises(RuntimeError, match='Hopper.*SM90'):
        tm_moe_route(128, 4, torch.float16, 512, 256)


@pytest.mark.parametrize('state', ['auto', 'on'])
def test_hopper_mxfp4_route(hopper, monkeypatch, state):
    monkeypatch.setenv('LMDEPLOY_TM_KERNELS', f'mxfp4={state}')
    with pytest.raises(RuntimeError, match='Hopper.*SM90'):
        tm_mxfp4_route(torch.bfloat16, 512, 256)


@pytest.mark.parametrize('method', ['awq', 'gptq', 'compressed-tensors', 'mxfp4'])
def test_hopper_grouped_auto_fails_at_build(hopper, method):
    config = QuantizationConfig(quant_method=method, bits=4, group_size=32 if method == 'mxfp4' else 128)
    with build_model_context(BuildModelContext(quant_config=config)):
        with pytest.raises(RuntimeError, match='Hopper.*SM90'):
            build_fused_moe(512, 256, 4, 2, device=hopper, quant_config={})


@pytest.mark.parametrize('capability', [(7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (10, 0), (12, 0), None])
def test_other_devices_reach_native_availability_check(monkeypatch, capability):
    _mock_cuda(monkeypatch, capability)
    error = ImportError('missing native extension')
    tm = SimpleNamespace(is_available=lambda: False, _import_error=error)
    monkeypatch.setattr(lmdeploy, 'turbomind', tm, raising=False)
    monkeypatch.setitem(sys.modules, 'lmdeploy.turbomind', tm)
    assert _reasons() == ('TurboMind native modules are not built',) * 3

    monkeypatch.setattr(envs, 'w4a16_gemm_backend', 'turbomind')
    with pytest.raises(RuntimeError) as exc:
        TmGemmLinear(512, 256, 4, 128, bias=False, device=torch.device('cpu'))
    assert exc.value.__cause__ is error
