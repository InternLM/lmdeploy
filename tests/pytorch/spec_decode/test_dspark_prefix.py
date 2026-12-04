# Copyright (c) OpenMMLab. All rights reserved.
"""DSpark aligned checkpoint admission and request-private suffixes."""
from types import SimpleNamespace

import numpy as np
import pytest

from lmdeploy.pytorch.config import DistConfig, SSMStateCapacity
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
from tests.pytorch.engine.test_compact_allocation_selection import _configs, _executor
from tests.pytorch.paging.test_block_trie.test_compact_checkpoint import _environment, _sequence, _submit


def _prefix_configs(budget=2):
    model, cache, spec = _configs(4)
    cache.enable_prefix_caching = True
    cache.prefix_cache_state_budget = budget
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4)
    spec.method = 'dspark'
    spec.model_config.num_replicate_key_value_heads = 1
    spec.model_config.hf_config = SimpleNamespace(architectures=['Qwen3DSparkModel'])
    return model, cache, spec


@pytest.mark.parametrize('budget', [0, 2])
def test_dspark_prefix_admission(budget):
    model, cache, spec = _prefix_configs(budget)
    capacity = cache.compact_state_capacity
    executor = _executor(model, cache, spec)
    assert executor.cache_config.enable_prefix_caching
    assert cache.compact_state_capacity is capacity
    assert cache.prefix_cache_token_lookahead == 0
    assert not spec.cache_config.enable_prefix_caching


@pytest.mark.parametrize('family,width', [('qwen3_5', 4), ('glm5_next', 9)])
@pytest.mark.parametrize('local_prefix', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_dspark_compact_store_admission(local_prefix, enabled, family, width):
    from lmdeploy.messages import KVTransferConfig

    model, cache, spec = _prefix_configs()
    model.hf_config.model_type = family
    spec.num_speculative_tokens = width - 1
    spec.model_config.num_layers = 5  # External DSpark, not a single-layer MTP head.
    cache.enable_prefix_caching = local_prefix
    cache.kv_transfer_config = (KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
                                if enabled else KVTransferConfig())
    cache.num_state_caches = None  # Recompute the default with the selected connector.
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, width)
    executor = _executor(model, cache, spec)
    assert executor.cache_config.use_mooncake_store == enabled
    assert executor.cache_config.enable_prefix_caching == local_prefix
    assert executor.cache_config.prefix_cache_token_lookahead == 0


@pytest.mark.parametrize('option,value', [('prefix_cache_decode_save_first', True),
                                         ('prefix_cache_decode_state_interval', 64)])
@pytest.mark.parametrize('role,local_prefix,can_save', [
    ('kv_producer', False, True), ('kv_both', True, True),
    ('kv_consumer', False, False), ('kv_consumer', True, True),
    (None, True, False),
])
def test_dspark_store_decode_checkpoint_admission(option, value, role, local_prefix, can_save):
    from lmdeploy.messages import KVTransferConfig

    model, cache, spec = _prefix_configs()
    cache.enable_prefix_caching = local_prefix
    if role is not None:
        cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role=role)
    cache.num_state_caches = None
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4)
    assert not cache.enable_decode_checkpoints
    setattr(cache, option, value)
    if role is None:
        with pytest.raises(ValueError, match='Hybrid Store and decode checkpoints require'):
            _executor(model, cache, spec)
    else:
        assert _executor(model, cache, spec).cache_config.enable_decode_checkpoints is can_save


@pytest.mark.parametrize('local_prefix,store', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('option,value', [('prefix_cache_decode_save_first', True),
                                         ('prefix_cache_decode_state_interval', 64)])
def test_glm_dspark_decode_options_require_active_cache(local_prefix, store, option, value):
    from lmdeploy.messages import KVTransferConfig

    model, cache, spec = _prefix_configs()
    model.hf_config.model_type = 'glm5_next'
    cache.enable_prefix_caching = local_prefix
    if store:
        cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    cache.num_state_caches = None
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4)
    setattr(cache, option, value)
    if local_prefix or store:
        with pytest.raises(ValueError, match='not decode checkpoints'):
            _executor(model, cache, spec)
    else:
        assert not _executor(model, cache, spec).cache_config.enable_decode_checkpoints


def test_glm_dspark_microbatch_rejected_without_caches():
    from lmdeploy.pytorch.config import BackendConfig, MiscConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    model, cache, spec = _prefix_configs()
    model.hf_config.model_type = 'glm5_next'
    cache.enable_prefix_caching = False
    with pytest.raises(ValueError, match='microbatch overlap'):
        ExecutorBase('', model, cache, BackendConfig(), DistConfig(enable_microbatch=True), MiscConfig(),
                     specdecode_config=spec)


@pytest.mark.parametrize('case', ['family', 'compact', 'indexed', 'gdn', 'replay'])
def test_dspark_prefix_rejects_unqualified_pairs(case):
    model, cache, spec = _prefix_configs()
    if case == 'family':
        model.hf_config.model_type = 'other'
    elif case == 'compact':
        cache.compact_state_capacity = None
    elif case == 'indexed':
        model.state_cache_is_indexed = False
    elif case == 'gdn':
        model.is_gated_delta = False
    elif case == 'replay':
        model.enable_replayssm = True
        cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4, runtime_is_auxiliary=True)
    with pytest.raises((ValueError, NotImplementedError)):
        _executor(model, cache, spec)


@pytest.mark.parametrize('family', ['qwen3_5', 'glm5_next'])
@pytest.mark.parametrize('tp,local_prefix,store,target_replicas,draft_replicas,rejected', [
    (2, True, False, 1, 1, False),
    (2, False, True, 1, 1, False),
    (2, True, True, 1, 1, False),
    (4, True, False, 4, 1, False),
    (4, False, True, 2, 2, False),
    (4, False, True, 4, 1, True),
    (4, True, True, 4, 1, True),
    (8, True, False, 8, 1, False),
    (8, False, True, 8, 1, True),
    (8, True, True, 8, 1, True),
])
def test_dspark_prefix_attention_tp_topology(family, tp, local_prefix, store, target_replicas, draft_replicas,
                                            rejected):
    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.config import BackendConfig, MiscConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    model, cache, spec = _prefix_configs()
    model.hf_config.model_type = family
    cache.enable_prefix_caching = local_prefix
    if store:
        cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    cache.num_state_caches = None
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4)
    model.num_replicate_key_value_heads = target_replicas
    spec.model_config.num_replicate_key_value_heads = draft_replicas
    if rejected:
        with pytest.raises(ValueError, match=f'target={target_replicas}, draft={draft_replicas}'):
            ExecutorBase('', model, cache, BackendConfig(), DistConfig(tp=tp), MiscConfig(), specdecode_config=spec)
    else:
        executor = ExecutorBase('', model, cache, BackendConfig(), DistConfig(tp=tp), MiscConfig(),
                                specdecode_config=spec)
        assert executor.dist_config.attn_tp == tp
        assert executor.cache_config.enable_prefix_caching == local_prefix


@pytest.mark.parametrize('method,shift,recompute', [
    ('dspark', 0, 0), ('dflash', 0, 1), ('qwen3_5_mtp', 1, 1)])
def test_dspark_prefix_strategy_contract(method, shift, recompute):
    factory = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), SimpleNamespace(
        method=method, num_speculative_tokens=3, dspark=SimpleNamespace(draft_query_len=3)))
    strategy = factory.build_sequence_strategy()
    assert strategy.prefill_input_shift == shift
    assert strategy.recompute_blocks == recompute
    engine = factory.build_engine_strategy(None, SimpleNamespace(prefill_interval=1))
    assert engine.get_num_required_tokens() == 8


@pytest.mark.parametrize('length,diverge,private_end', [(1160, 1024, 1024), (1200, 1152, 1152),
                                                     (1088, None, 1088), (1160, None, 1152)])
def test_dspark_checkpoint_hit_keeps_recomputed_suffix_private(length, diverge, private_end):
    scheduler, owner, trie = _environment()
    scheduler.seq_meta.strategy = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0),
                                                        SimpleNamespace(method='dspark')).build_sequence_strategy()
    scheduler.seq_meta.prefill_save_alignment = 1024
    tokens = list(range(1200))
    producer = _sequence(scheduler, owner, trie, tokens)
    slot = trie.state_checkpoints.reserve_save(producer, step=1024)
    node = producer.prefix_cache.pending_save.node
    _, access = _submit(owner, producer)
    assert trie.state_checkpoints.publish_save(producer)
    owner.acknowledge(access.access_id)
    canonical = producer.logical_blocks.get_real_blocks().copy()
    readers = []
    for _ in range(2):
        prompt = tokens[:length]
        if diverge is not None:
            prompt[diverge:] = [9999 + len(readers)] * (length - diverge)
        reader = scheduler.add_session(len(scheduler.sessions)).add_sequence(prompt)
        trie.match(reader)
        assert reader.num_history_ids == 1024
        fresh = reader.prefix_cache.recompute_overlap.fresh_block_range
        assert list(fresh or []) == list(range(16, private_end // 64))
        owner.allocate(reader)
        scheduler.block_manager.allocate(reader)
        trie.allocate(reader)
        assert trie.state_checkpoints.bind_restore(reader) == slot
        ids = reader.logical_blocks.get_real_blocks()
        np.testing.assert_array_equal(ids[:16], canonical[:16])
        assert set(ids[16:]).isdisjoint(canonical)
        for previous in readers:
            assert set(ids[16:]).isdisjoint(previous.logical_blocks.get_real_blocks()[16:])
        for idx in range(16, private_end // 64):
            assert reader.prefix_cache.recompute_overlap.trie_block_map[idx] == canonical[idx]
        readers.append(reader)
    assert node.state_checkpoint.pin_count == 2


@pytest.mark.parametrize('budget', [0, 2])
@pytest.mark.parametrize('n', [3, 8])
def test_dspark_prefix_real_input_packet(budget, n):
    from tests.pytorch.engine.test_compact_inputs_maker import _maker

    maker = _maker(n + 1, budget=2048, requests=1, prefix=True, block_size=64,
                   checkpoint_budget=budget, save_alignment=1024)
    factory = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), SimpleNamespace(
        method='dspark', num_speculative_tokens=n, dspark=SimpleNamespace(draft_query_len=n)))
    scheduler = maker.scheduler
    scheduler.seq_meta.strategy = factory.build_sequence_strategy()
    maker.engine_strategy = factory.build_engine_strategy(scheduler.cache_config, scheduler.scheduler_config)
    producer = scheduler.add_session(0).add_sequence(list(range(1100)))
    packet = maker._make_forward_inputs(True)
    assert packet['inputs'].history_lengths.tolist() == [0]
    assert packet['inputs'].seq_length.tolist() == [1100]
    assert producer.prefix_cache.pending_save.is_pending == bool(budget)
    assert maker.state_checkpoints.publish_save(producer) == bool(budget)
    ticket = packet['cache_inputs'].ssm_state_access_id
    maker.compact_state_manager.acknowledge(ticket)
    maker.state_checkpoints.complete_forward(ticket)
    scheduler.end_session(0)
    reader = scheduler.add_session(1).add_sequence(list(range(1024)) + [9000] * 64)
    packet = maker._make_forward_inputs(True)
    expected = 1024 if budget else 0
    assert reader.num_history_ids == expected
    assert packet['inputs'].history_lengths.tolist() == [expected]
    assert packet['inputs'].seq_length.tolist() == [1088 - expected]
    assert reader.prefix_cache.recompute_overlap.recompute_blocks == 0
    assert maker.engine_strategy.get_prealloc_size(True) >= 2 * (n + 1)
    assert producer.session_id not in scheduler.sessions
