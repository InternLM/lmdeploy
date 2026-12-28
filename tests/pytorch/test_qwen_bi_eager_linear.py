# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import small_m_bf16_linear as mod


def tensor(shape, *, offset=0, grad=False, contiguous=True):
    return NS(shape=shape, ndim=len(shape), dtype=torch.bfloat16, device=torch.device('cuda:0'),
              is_cuda=True, requires_grad=grad, storage_offset=lambda: offset,
              is_contiguous=lambda: contiguous, numel=lambda: __import__('math').prod(shape))


@pytest.fixture
def env(monkeypatch):
    import lmdeploy.pytorch.backends.cuda.batch_invariant as policy
    import lmdeploy.pytorch.model_inputs as inputs
    state=NS(enabled=True, compiling=False, capture=False, model='qwen3_5_moe', major=9,
             manager=True, context=True, max_q_seqlen=None)
    monkeypatch.setattr(policy, 'is_batch_invariant_policy_enabled', lambda: state.enabled)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: state.compiling)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: state.capture)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (state.major,0))
    def manager():
        ctx = NS(max_q_seqlen=state.max_q_seqlen,
                 model_config=NS(hf_config=NS(model_type=state.model))) if state.context else None
        return NS(current_context=lambda:ctx) if state.manager else None
    monkeypatch.setattr(inputs,'get_step_ctx_manager',manager)
    legacy = Mock()
    runtime = Mock()
    output = object()
    monkeypatch.setattr(mod,'_fixed_bf16_linear_kernel',NS(__getitem__=None))
    class Kernel:
        def __init__(self, call):self.call=call
        def __getitem__(self, grid):return self.call
    monkeypatch.setattr(mod,'_fixed_bf16_linear_kernel',Kernel(legacy))
    monkeypatch.setattr(mod,'_fixed_bf16_runtime_m_kernel',Kernel(runtime))
    monkeypatch.setattr(torch,'empty',lambda *a,**kw:output)
    return state,legacy,runtime,output


@pytest.mark.parametrize('m',[1,2,16,17,129,512])
@pytest.mark.parametrize('k,n',sorted(mod._QWEN_BF16_SHAPES))
def test_actual_shapes(env,m,k,n):
    state,legacy,runtime,out=env
    assert mod.try_small_m_bf16_linear(tensor((1,m,k)),tensor((n,k))) is out
    runtime.assert_called_once()
    legacy.assert_not_called()


@pytest.mark.parametrize('change', ['off','compile','graph','other_model','no_manager',
                                  'no_context','other_arch','m_zero','m_large','offset_x',
                                  'offset_w','grad_x','grad_w','noncontiguous','dtype','shape'])
def test_fallback(env,change):
    state, legacy, runtime, _ = env
    x = tensor((1, 129, 2048))
    w = tensor((2048, 2048))
    kw = {}
    if change == 'off':
        state.enabled = False
    elif change == 'compile':
        state.compiling = True
    elif change == 'graph':
        state.capture = True
    elif change == 'other_model':
        state.model = 'glm4_moe_lite'
    elif change == 'no_manager':
        state.manager = False
    elif change == 'no_context':
        state.context = False
    elif change == 'other_arch':
        state.major = 10
    elif change == 'm_zero':
        x = tensor((1, 0, 2048))
    elif change == 'm_large':
        x = tensor((1, 513, 2048))
    elif change == 'offset_x':
        x = tensor((1, 129, 2048), offset=1)
    elif change == 'offset_w':
        w = tensor((2048, 2048), offset=1)
    elif change == 'grad_x':
        x.requires_grad = True
    elif change == 'grad_w':
        w.requires_grad = True
    elif change == 'noncontiguous':
        x = tensor((1, 129, 2048), contiguous=False)
    elif change == 'dtype':
        kw['out_dtype'] = torch.float32
    elif change == 'shape':
        w = tensor((2047, 2048))
    with torch.enable_grad():
        assert mod.try_small_m_bf16_linear(x, w, **kw) is None
    runtime.assert_not_called()
    legacy.assert_not_called()


@pytest.mark.parametrize('k,n', sorted(mod._BF16_SHAPES))
def test_legacy_glm_unchanged(env,k,n):
    state, legacy, runtime, out = env
    state.model = 'glm4_moe_lite'
    assert mod.try_small_m_bf16_linear(tensor((1,32,k)),tensor((n,k))) is out
    legacy.assert_called_once()
    runtime.assert_not_called()
    assert mod.try_small_m_bf16_linear(tensor((1,33,k)),tensor((n,k))) is None


@pytest.mark.parametrize('m', [2048, 4135, 8192])
@pytest.mark.parametrize('n', [8, 64, 256])
def test_qwen_prefill(env, m, n):
    state, legacy, runtime, out = env
    x, w = tensor((1, m, 2048)), tensor((n, 2048))
    state.max_q_seqlen = 231
    assert mod.try_small_m_bf16_linear(x, w) is None
    state.max_q_seqlen = m
    assert mod.try_small_m_bf16_linear(x, w) is out
    state.model = 'glm5_next'
    assert mod.try_small_m_bf16_linear(x, w) is None
    runtime.assert_called_once()
    legacy.assert_not_called()


@pytest.mark.parametrize('m,n', [(2047, 8), (8193, 256), (4135, 128), (4135, 2048)])
def test_qwen_prefill_fallback(env, m, n):
    env[0].max_q_seqlen = m
    assert mod.try_small_m_bf16_linear(tensor((m, 2048)), tensor((n, 2048))) is None
