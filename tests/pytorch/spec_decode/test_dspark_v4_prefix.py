# Copyright (c) OpenMMLab. All rights reserved.
"""Coupled target/draft checkpoint admission and ordering."""
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.config import CacheConfig, DistConfig


def _v4_prefix_configs(monkeypatch, budget=2, slots=None):
    from copy import deepcopy

    from lmdeploy.pytorch.config import ModelConfig, SpecDecodeConfig
    from tests.pytorch.config.test_model_config import _make_deepseek_v4_hf_config

    hf = _make_deepseek_v4_hf_config([0, 4, 128])
    hf.dspark_block_size, hf.dspark_noise_token_id = 5, 17
    hf.dspark_target_layer_ids, hf.dspark_markov_rank = [1, 2], 4
    dist = DistConfig(tp=4)

    def build(_path, **kwargs):
        from lmdeploy.pytorch.spec_decode.dspark_utils import prepare_dspark_hf_config
        config = deepcopy(hf)
        if kwargs.get('is_draft_model', False):
            prepare_dspark_hf_config(config)
        return ModelConfig.from_hf_config(
            config, dtype=kwargs.get('dtype', 'auto'), dist_config=dist,
            is_draft_model=kwargs.get('is_draft_model', False), spec_method='dspark',
            num_spec_tokens=3, device_type='cpu')

    monkeypatch.setattr(ModelConfig, 'from_pretrained', build)
    model = build('', spec_method='dspark', num_spec_tokens=3, device_type='cpu', dist_config=dist)
    cache = CacheConfig(
        max_batches=2, block_size=256, num_cpu_blocks=0, num_gpu_blocks=32,
        enable_prefix_caching=True, prefix_cache_state_budget=budget, num_state_caches=slots)
    spec = SpecDecodeConfig.from_config('dspark', 3, '', cache, target_model='target', dist_config=dist)
    return model, cache, spec, dist


@pytest.mark.parametrize('budget,slots', [(0, None), (2, None), (2, 9)])
def test_v4_prefix_uses_target_checkpoint_slot_namespace(monkeypatch, budget, slots):
    from lmdeploy.pytorch.config import BackendConfig, MiscConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    model, cache, spec, dist = _v4_prefix_configs(monkeypatch, budget, slots)
    executor = ExecutorBase('', model, cache, BackendConfig(), dist, MiscConfig(), specdecode_config=spec)
    cache.states_shapes, spec.cache_config.states_shapes = model.states_shapes, spec.model_config.states_shapes
    executor._get_state_cache_mem()
    executor._get_state_cache_mem(spec.cache_config.states_shapes, spec.cache_config, spec.model_config)
    assert cache.num_state_caches == spec.cache_config.num_state_caches == (slots or 4 + budget)
    assert spec.cache_config.prefix_cache_state_budget == budget
    assert not spec.cache_config.enable_prefix_caching
    assert cache.prefix_cache_token_lookahead == 0


@pytest.mark.parametrize('case', ['draft', 'cpu_paging', 'pd', 'transfer'])
def test_v4_prefix_rejects_unqualified_cache_pairs(monkeypatch, case):
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config

    model, cache, spec, dist = _v4_prefix_configs(monkeypatch)
    if case == 'draft':
        spec.model_config.state_cache_specs = []
    elif case == 'cpu_paging':
        cache.num_cpu_blocks = 1
    elif case == 'pd':
        cache.role = EngineRole.Prefill
    else:
        cache.kv_transfer_config = object()
    with pytest.raises(ValueError, match='DeepSeek-V4'):
        validate_dspark_prefix_config(model, cache, spec, dist)


@pytest.mark.parametrize('dummy', [False, True])
@pytest.mark.parametrize('chunk', [False, True])
def test_draft_checkpoint_state_surrounds_materialization_and_query(monkeypatch, dummy, chunk):
    import asyncio

    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from tests.pytorch.engine.test_noncompact_lifecycle_scope import _agent

    agent, inputs = _agent(monkeypatch, compact=False)
    inputs.is_dummy, inputs.is_chunk = dummy, chunk
    agent.cache_config.role = EngineRole.Hybrid
    events = []
    agent.spec_agent = SimpleNamespace(
        packed_verification=None,
        cache_engine=SimpleNamespace(copy_logical_blocks=lambda _: events.append('draft_kv')),
        state_cache_engine=SimpleNamespace(copy_slots=lambda src, dst, **kw: events.append(
            'draft_restore' if src == (5,) else 'draft_save')),
        is_enabled=lambda: True)
    agent.step_inputs = SimpleNamespace(merge_prefill=lambda *args: None)
    agent._push_output = lambda _: events.append('ready')
    forward = agent._async_model_forward

    async def target(*args, **kwargs):
        events.append('target')
        return await forward(*args, **kwargs)

    async def propose(*args, **kwargs):
        events.extend(['materialize', 'query_rollback'])
        return inputs, None, None, None, None, SimpleNamespace()

    agent._async_model_forward = target
    agent._step_postprocess_with_output = propose
    packet = CacheCheckpointInputs(state_restore_plan=((5,), (1,)), state_save_plan=((1,), (6,)))
    asyncio.run(agent._async_step(inputs, cache_inputs=packet,
                                 sampling_inputs=SimpleNamespace(get_delta=lambda: None)))
    assert events == (['target', 'materialize', 'query_rollback'] if dummy else
                      ['draft_restore', 'target', 'materialize', 'query_rollback', 'draft_save', 'ready'])


@pytest.mark.parametrize('prefix', [False, True])
@pytest.mark.parametrize('matching_replicas', [False, True])
def test_v4_mooncake_store_admission(monkeypatch, prefix, matching_replicas):
    from lmdeploy.pytorch.config import BackendConfig, KVTransferConfig, MiscConfig, SpecDecodeConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    model, cache, _, dist = _v4_prefix_configs(monkeypatch)
    cache.enable_prefix_caching = prefix
    cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    spec = SpecDecodeConfig.from_config('dspark', 3, '', cache, target_model='target', dist_config=dist)
    if not matching_replicas:
        spec.model_config.num_replicate_key_value_heads = model.num_replicate_key_value_heads + 1
        with pytest.raises(ValueError, match='matching target/draft KV replica counts'):
            ExecutorBase('', model, cache, BackendConfig(), dist, MiscConfig(), specdecode_config=spec)
        return
    ExecutorBase('', model, cache, BackendConfig(), dist, MiscConfig(), specdecode_config=spec)
    assert spec.cache_config.num_state_caches == (
        cache.max_batches + 2 + cache.prefix_cache_state_budget + cache.mooncake_state_save_slots)


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('first,interval', [(True, 0), (False, 256)])
def test_v4_store_rejects_decode_checkpoints(monkeypatch, local, first, interval):
    from lmdeploy.pytorch.config import KVTransferConfig
    from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config

    model, cache, spec, dist = _v4_prefix_configs(monkeypatch)
    cache.enable_prefix_caching = local
    cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    cache.prefix_cache_decode_save_first = first
    cache.prefix_cache_decode_state_interval = interval
    with pytest.raises(ValueError, match='not decode checkpoints'):
        validate_dspark_prefix_config(model, cache, spec, dist)
