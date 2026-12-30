# Copyright (c) OpenMMLab. All rights reserved.
"""CPU policy ownership tests; GPU numerical coverage is in
test_gated_norm_fixed.py."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from lmdeploy.pytorch.backends.cuda import batch_invariant
from lmdeploy.pytorch.backends.cuda.norm import CudaRMSNormGatedImpl


@pytest.fixture
def fake_fla(monkeypatch):
    parent = ModuleType('fla')
    modules = ModuleType('fla.modules')
    kernels = ModuleType('fla.modules.fused_norm_gate')
    original = object()
    small = SimpleNamespace(fn=SimpleNamespace(configs=[original], keys=['D', 'NB'], cache={'old': original}))
    large = SimpleNamespace(fn=SimpleNamespace(configs=[original], keys=['D'], cache={'old': original}))
    kernels.layer_norm_gated_fwd_kernel = small
    kernels.layer_norm_gated_fwd_kernel1 = large
    kernels.rms_norm_gated = lambda x, z, weight, bias, activation, **kwargs: dict(
        x=x, z=z, weight=weight, bias=bias, activation=activation, **kwargs
    )
    for name, module in [('fla', parent), ('fla.modules', modules), ('fla.modules.fused_norm_gate', kernels)]:
        monkeypatch.setitem(sys.modules, name, module)
    return small, large, original, kernels


def test_off_preserves_autotuning(monkeypatch, fake_fla):
    small, large, original, _ = fake_fla
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', False)
    impl = CudaRMSNormGatedImpl(128, eps=1e-5, activation='sigmoid')
    assert impl._fla_forward is None and small.fn.configs == [original]
    result = impl.forward('x', None, 'z')
    assert result['x'] == 'x' and result['z'] == 'z' and result['weight'] is None
    assert result['activation'] == 'sigmoid' and result['eps'] == 1e-5
    assert small.fn.configs == large.fn.configs == [original]
    assert small.fn.keys == ['D']  # Existing NB adaptation is retained.


def test_bi_pins_configs_and_is_idempotent(monkeypatch, fake_fla):
    small, large, original, _ = fake_fla
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    for _ in range(2):
        impl = CudaRMSNormGatedImpl(128, eps=1e-5, activation='sigmoid')
        result = impl.forward('x', None, 'z')
        assert result['weight'] is None and result['activation'] == 'sigmoid'
        assert result['eps'] == 1e-5
        assert len(small.fn.configs) == len(large.fn.configs) == 1
        assert small.fn.configs[0].kwargs == {'BT': 16}
        assert large.fn.configs[0].kwargs == {}
        for kernel in (small, large):
            config = kernel.fn.configs[0]
            assert config.num_warps == 8 and config.num_stages == 3
            assert kernel.fn.cache['old'] is original  # Ignored by the single-config launch branch.


def test_bi_does_not_silently_drop_required_config(monkeypatch, fake_fla):
    _, _, _, kernels = fake_fla
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    del kernels.layer_norm_gated_fwd_kernel1
    with pytest.raises(ImportError):
        CudaRMSNormGatedImpl(128).forward('x', None, 'z')
