# Copyright (c) OpenMMLab. All rights reserved.
"""CPU regressions at main76ae's newly introduced optional dispatch seams."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('bi', [False, True])
@pytest.mark.parametrize('deterministic', [False, True])
@pytest.mark.parametrize('opt_in', [False, True])
def test_fused_mhc_decode_preserves_off_and_bi_fallback(monkeypatch, bi, deterministic, opt_in):
    cuda_initialized = torch.cuda.is_initialized()
    from lmdeploy.pytorch.nn import hc_prepost as mod

    impl = SimpleNamespace(supports_fused_decode=lambda *args: True)
    seen = []
    def build(spec, **kwargs):
        seen.append(kwargs)
        return impl
    monkeypatch.setattr(mod, 'get_build_model_context', lambda: SimpleNamespace(
        enable_deterministic=deterministic, enable_batch_invariant=bi))
    monkeypatch.setattr(mod, 'get_backend', lambda: SimpleNamespace(build_op=build))
    monkeypatch.setattr(mod.envs, 'fused_mhc_decode', opt_in)
    layer = mod.HcPrePost(4)
    expected = opt_in and not (deterministic or bi)
    assert layer.fused_decode is expected
    assert layer.can_fuse_decode(None, None, True) is expected
    assert not layer.can_fuse_decode(None, None, False)
    assert seen == [dict(enable_deterministic=deterministic)]
    assert torch.cuda.is_initialized() == cuda_initialized


@pytest.mark.parametrize('bi', [False, True])
@pytest.mark.parametrize('provider', ['none', 'direct', 'fla'])
def test_flashkda_opt_in_does_not_bypass_bi_policy(monkeypatch, bi, provider):
    cuda_initialized = torch.cuda.is_initialized()
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda import flashkda, kda

    configured = []
    loaded = []
    marker = object()
    monkeypatch.setattr(policy, 'is_batch_invariant_policy_enabled', lambda: bi)
    monkeypatch.setattr(kda, '_configure_invariant_kda_kernels', lambda: configured.append(True))
    monkeypatch.setattr(kda.envs, 'flash_kda_lib', provider == 'direct')
    monkeypatch.setattr(kda.envs, 'fla_flash_kda', provider == 'fla')
    monkeypatch.setattr(kda.envs, 'flash_kda_lib_path', '/not-loaded-in-BI.so')
    def capability(*args):
        assert not bi, 'BI must not even probe an unverified optional provider'
        return (9, 0)
    def load(*args):
        loaded.append(provider)
        return marker
    monkeypatch.setattr(torch.cuda, 'get_device_capability', capability)
    monkeypatch.setattr(flashkda, 'load_flashkda_prefill', load)
    monkeypatch.setattr(flashkda, 'load_fla_flashkda_prefill', load)
    impl = kda.CudaKdaImpl(indexed_state=True)
    enabled = not bi and provider != 'none'
    assert impl.flashkda_prefill is (marker if enabled else None)
    assert impl.flashkda_supports_checkpoints is (enabled and provider == 'direct')
    assert configured == ([True] if bi else [])
    assert loaded == ([provider] if enabled else [])
    assert torch.cuda.is_initialized() == cuda_initialized
