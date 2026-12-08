# Copyright (c) OpenMMLab. All rights reserved.
"""New optional MoE runners must not silently bypass batch-invariant math."""
import pytest

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


@pytest.mark.parametrize('bi,env_bi,requested,expected', [
    (False, False, 'default', 'default'),
    (False, False, 'deepgemm_mega_moe', 'deepgemm_mega_moe'),
    (True, False, 'default', 'default'),
    (True, False, 'deepgemm_mega_moe', 'default'),
    (False, True, 'deepgemm_mega_moe', 'default'),
])
def test_batch_invariant_selects_effective_canonical_moe_backend(
        monkeypatch, bi, env_bi, requested, expected):
    from lmdeploy.pytorch.engine import config_builder

    monkeypatch.setattr(config_builder._envs, 'enable_batch_invariant', env_bi)
    # Configuration selection must not install process-global CUDA policy.
    monkeypatch.setattr(config_builder, 'apply_backend_policy', lambda device, cfg: None)
    monkeypatch.setattr(ConfigBuilder, 'prepare_cuda_mode', lambda config, *, claim: None)
    config = PytorchEngineConfig(tp=1, dp=8, ep=8, max_batch_size=8,
                                enable_batch_invariant=bi,
                                moe_backend=requested)
    effective = ConfigBuilder.update_engine_config(config)
    assert config.moe_backend == requested  # Do not mutate the caller's request.
    assert effective.moe_backend == expected
    assert effective.enable_batch_invariant == (bi or env_bi)
    backend = ConfigBuilder.build_backend_config(effective)
    assert backend.moe_backend == expected
    assert backend.enable_batch_invariant == (bi or env_bi)
