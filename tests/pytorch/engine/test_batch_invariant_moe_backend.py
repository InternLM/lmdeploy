# Copyright (c) OpenMMLab. All rights reserved.
"""New optional MoE runners must not silently bypass batch-invariant math."""
import pytest

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


@pytest.mark.parametrize('bi,env_bi', [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize('requested', ['default', 'deepgemm_mega_moe'])
@pytest.mark.parametrize('size', [4, 8])
def test_batch_invariant_preserves_requested_moe_backend(monkeypatch, size, bi, env_bi, requested):
    from lmdeploy.pytorch.engine import config_builder

    monkeypatch.setenv('LMDEPLOY_ENABLE_BATCH_INVARIANT', str(int(env_bi)))
    # Configuration selection must not install process-global CUDA policy.
    monkeypatch.setattr(config_builder, 'apply_backend_policy', lambda device, cfg: None)
    monkeypatch.setattr(ConfigBuilder, 'prepare_cuda_mode', lambda config, *, claim: None)
    config = PytorchEngineConfig(tp=1, dp=size, ep=size, max_batch_size=8,
                                enable_batch_invariant=bi,
                                moe_backend=requested)
    effective = ConfigBuilder.update_engine_config(config)
    assert config.moe_backend == requested  # Do not mutate the caller's request.
    assert effective.moe_backend == requested
    assert effective.enable_batch_invariant == bi
    backend = ConfigBuilder.build_backend_config(effective)
    assert backend.moe_backend == requested
    assert backend.enable_batch_invariant == bi
