# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.spec_decode.dflash_utils import validate_dflash2_dist_config, validate_packed_dflash2_target


def pair():
    target = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next'), is_gated_delta=True,
                             state_cache_is_indexed=True, enable_replayssm=False, dtype=torch.bfloat16,
                             quant_config=SimpleNamespace(quant_method='fp8'))
    draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel']),
                            states_shapes=[], dtype=torch.bfloat16)
    return target, draft


@pytest.mark.parametrize('dp,ep,tp', [(2, 4, 2), (4, 4, 1), (4, 8, 2), (8, 8, 1)])
def test_flash_distributed_admission(dp, ep, tp):
    target, draft = pair()
    dist = DistConfig(dp=dp, ep=ep, tp=tp, mlp_tp=tp)
    assert dist.world_size == ep == dp * dist.attn_tp
    validate_dflash2_dist_config(target, draft, dist)


def test_packed_av_rejects_stateless_target_but_fixed_width_is_allowed():
    target, draft = pair()
    spec = SimpleNamespace(method='dflash', model_config=draft, enable_adaptive_verification=True)
    validate_packed_dflash2_target(target, spec)

    target.hf_config.model_type = 'glm_moe_dsa'
    target.is_gated_delta = target.state_cache_is_indexed = False
    validate_dflash2_dist_config(target, draft, DistConfig(tp=4))
    with pytest.raises(ValueError, match='standalone adaptive verification requires an indexed'):
        validate_packed_dflash2_target(target, spec)

    spec.enable_adaptive_verification = False
    validate_packed_dflash2_target(target, spec)


@pytest.mark.parametrize('object_name,field,value', [
    ('target.hf_config', 'model_type', 'glm_moe_dsa'),
    ('draft.hf_config', 'architectures', ['DFlashDraftModel']),
    ('target', 'is_gated_delta', False),
    ('target', 'state_cache_is_indexed', False),
    ('target', 'enable_replayssm', True),
    ('draft', 'states_shapes', [(1, 2)]),
    ('target', 'dtype', torch.float16),
    ('draft', 'dtype', torch.float16),
    ('target.quant_config', 'quant_method', None),
])
def test_flash_distributed_rejects_unqualified_pair(object_name, field, value):
    target, draft = pair()
    obj = {'target': target, 'draft': draft}[object_name.split('.')[0]]
    for name in object_name.split('.')[1:]:
        obj = getattr(obj, name)
    setattr(obj, field, value)
    with pytest.raises(ValueError, match='DFlash2 DP/EP requires'):
        validate_dflash2_dist_config(target, draft, DistConfig(dp=2, ep=4, tp=2))
    # This gate does not change existing single-replica pair/precision support.
    validate_dflash2_dist_config(target, draft, DistConfig(tp=2))


@pytest.mark.parametrize('dist,message', [
    (DistConfig(dp=2, ep=4, tp=2, mlp_tp=4), 'dense MLP'),
    (DistConfig(dp=4, ep=4, tp=1, mlp_tp=4), 'dense MLP'),
    (DistConfig(dp=4, ep=8, tp=2, mlp_tp=8), 'dense MLP'),
    (DistConfig(dp=8, ep=8, tp=1, mlp_tp=2), 'dense MLP'),
    (DistConfig(dp=2, ep=2, tp=1), 'currently supports'),
    (DistConfig(dp=1, ep=4, tp=4), 'currently supports'),
])
def test_flash_distributed_rejects_cross_replica_dense_collectives(dist, message):
    with pytest.raises(ValueError, match=message):
        validate_dflash2_dist_config(*pair(), dist)


@pytest.mark.parametrize('dp,ep,tp', [(2, 4, 2), (4, 4, 1), (4, 8, 2), (8, 8, 1)])
def test_standalone_av_uses_replica_local_sharding(monkeypatch, tmp_path, dp, ep, tp):
    from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.spec_decode import config as module

    def load(**kwargs):
        target, draft = pair()
        validate_dflash2_dist_config(target, draft, kwargs['dist_config'])
        draft.hf_config.head_dim = 128
        return SimpleNamespace(model_config=draft, cache_config=CacheConfig(32, 64, 0, 8))

    monkeypatch.setattr(module.SpecDecodeConfig, 'from_config', load)
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    spec = SpeculativeConfig(method='dflash', model=str(tmp_path), num_speculative_tokens=7,
                             enable_adaptive_verification=True)
    engine = PytorchEngineConfig(dp=dp, ep=ep, tp=tp, distributed_executor_backend='ray')
    cache = CacheConfig(32, 64, 0, 8)
    result = module.build_specdecode_config('target', spec, engine, cache,
                                           DistConfig(dp=dp, ep=ep, tp=tp, mlp_tp=tp))
    assert result.enable_adaptive_verification
    assert not hasattr(result.model_config.hf_config, 'adaptive_verification')
    assert cache.cudagraph_capture_batch_sizes is None
    assert result.cache_config.cudagraph_capture_batch_sizes == cache.cudagraph_capture_batch_sizes

    # Explicit capture sizes, eager execution and fixed K keep the caller's configuration.
    dist = DistConfig(dp=dp, ep=ep, tp=tp, mlp_tp=tp)
    cache.cudagraph_capture_batch_sizes = [1, 8, 32]
    module.build_specdecode_config('target', spec, engine, cache, dist)
    assert cache.cudagraph_capture_batch_sizes == [1, 8, 32]
    cache.cudagraph_capture_batch_sizes = None
    engine.eager_mode = True
    module.build_specdecode_config('target', spec, engine, cache, dist)
    assert cache.cudagraph_capture_batch_sizes is None
    engine.eager_mode = False
    fixed = SpeculativeConfig(method='dflash', model=str(tmp_path), num_speculative_tokens=7)
    module.build_specdecode_config('target', fixed, engine, cache, dist)
    assert cache.cudagraph_capture_batch_sizes is None

    crossing = DistConfig(dp=dp, ep=ep, tp=tp, mlp_tp=ep)
    with pytest.raises(ValueError, match='dense MLP TP'):
        module.build_specdecode_config('target', spec, engine, cache, crossing)


@pytest.mark.parametrize('architecture', ['DFlashDraftModel', 'DFlash2DraftModel'])
@pytest.mark.parametrize('empty_init', [False, True])
def test_empty_init_dflash2_rejected_before_worker_allocation(monkeypatch, tmp_path, architecture, empty_init):
    from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.spec_decode import config as module

    draft = SimpleNamespace(model_config=SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture], head_dim=128)))
    monkeypatch.setattr(module.SpecDecodeConfig, 'from_config', lambda **kwargs: draft)
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    kwargs = dict(target_model='target',
                  speculative_config=SpeculativeConfig(method='dflash', model=str(tmp_path), num_speculative_tokens=2),
                  engine_config=PytorchEngineConfig(empty_init=empty_init, distributed_executor_backend='ray'),
                  cache_config=CacheConfig(1, 64, 0, 8), dist_config=DistConfig())
    if empty_init and architecture == 'DFlash2DraftModel':
        with pytest.raises(ValueError, match='DFlash2.*empty_init'):
            module.build_specdecode_config(**kwargs)
    else:
        assert module.build_specdecode_config(**kwargs) is draft


@pytest.mark.parametrize('kv_config', [None, {}, {'kv_connector': 'test', 'kv_role': 'kv_both'}])
def test_av_rejects_only_active_kv_transfer(monkeypatch, tmp_path, kv_config):
    from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.spec_decode import config as module

    engine = PytorchEngineConfig(kv_transfer_config=kv_config)
    cache = CacheConfig(32, 64, 0, 8, kv_transfer_config=engine.kv_transfer_config)
    spec = SpeculativeConfig(method='dflash', model=str(tmp_path), dflash_block_size=8,
                             enable_adaptive_verification=True)
    _, draft = pair()
    draft.hf_config.head_dim = 128
    monkeypatch.setattr(module.SpecDecodeConfig, 'from_config', lambda **kwargs: SimpleNamespace(
        model_config=draft, cache_config=CacheConfig(32, 64, 0, 8)))
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    if kv_config:
        with pytest.raises(ValueError, match='KV transfer'):
            module.build_specdecode_config('target', spec, engine, cache, DistConfig())
    else:
        assert module.build_specdecode_config('target', spec, engine, cache, DistConfig()).enable_adaptive_verification
