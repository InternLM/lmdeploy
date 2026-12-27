# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, MigrationRequest, PDControlRequest, PDHandoff
from lmdeploy.pytorch.disagg.messages import PDTransferResult
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.multimodal.data_type import MultiModalData, get_image_mrope_pos_ids
from lmdeploy.pytorch.paging.pd_coordinator import prompt_digest
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy


def make_export(cached_tokens=0):
    cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=4, num_cpu_blocks=0)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    seq = scheduler.add_session(1).add_sequence(np.arange(8), preserve_cache=True)
    seq.pd_prompt_tokens = np.arange(8)
    seq.cached_tokens = cached_tokens
    scheduler.block_manager.allocate(seq)
    seq.sampling_param.random_seed = 42
    seq.update_token_ids(np.array([8]), mode=UpdateTokenMode.PREFILL)
    handoff = scheduler.pd_coordinator.publish(seq, 'schema', [])
    return scheduler, seq, handoff


@pytest.mark.parametrize('role', [EngineRole.Prefill, EngineRole.Decode, EngineRole.Hybrid])
def test_sliding_window_pd_is_rejected_before_request_admission(role):
    cache = CacheConfig(max_batches=2, block_size=64, num_gpu_blocks=32, num_cpu_blocks=0,
                        window_size=128, role=role)
    config = SchedulerConfig(max_batches=2, max_session_len=2048)
    if role != EngineRole.Hybrid:
        with pytest.raises(ValueError, match='PD disaggregation.*sliding-window'):
            Scheduler(config, cache, SequenceMeta(64, strategy=ARSequenceStrategy()))
    else:
        scheduler = Scheduler(config, cache, SequenceMeta(64, strategy=ARSequenceStrategy()))
        seq = scheduler.add_session(1).add_sequence(np.arange(1024))
        for start in range(0, 1024, 128):
            seq.set_step(start)
            seq.kv_token_limit = start + 128
            scheduler.block_manager.allocate(seq)
        assert seq.num_blocks == 4
        assert seq.num_ignored_history == 768


@pytest.mark.parametrize('claim_first', [False, True])
def test_conditional_revoke_serializes_with_claim(claim_first):
    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    claim = PDControlRequest(action='claim', transfer_id=handoff.transfer_id, engine_epoch=owner.epoch,
                             receiver_epoch='decode-A', receiver_seq_id=0)
    cleanup = PDControlRequest(action='revoke_unclaimed', transfer_id=handoff.transfer_id, engine_epoch=owner.epoch)
    if claim_first:
        owner.control(claim)
        assert owner.control(cleanup) is None
        assert not owner.exports[handoff.transfer_id].revoked
        assert not owner.notifications
        assert owner.control(claim.model_copy(update=dict(action='release'))) is seq
    else:
        assert owner.control(cleanup) is seq
        with pytest.raises(ValueError, match='no longer available'):
            owner.control(claim)
    assert owner.control(cleanup) is None
    scheduler.end_session(seq.session_id)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4


@pytest.mark.parametrize('prefix_cache', [False, True])
@pytest.mark.parametrize('spans', [[(0, 4)], [(6, 10)], [(12, 16)], [(2, 6), (12, 16)]])
def test_multimodal_handoff_checks_content_and_resumes_positions(prefix_cache, spans):
    def make_scheduler():
        cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=32, num_cpu_blocks=0,
                            enable_prefix_caching=prefix_cache)
        return Scheduler(SchedulerConfig(max_batches=2, max_session_len=64), cache,
                         SequenceMeta(4, strategy=ARSpecSequenceStrategy(), use_mrope=True))

    def images(value=1):
        grid = torch.tensor([1, 4, 4])
        return dict(image=[MultiModalData(torch.full((4, 2), value + i), start, end,
                                         meta=dict(grid_thw=grid), mrope_pos_ids=get_image_mrope_pos_ids(grid))
                           for i, (start, end) in enumerate(spans)])

    tokens = np.arange(16)
    for start, end in spans:
        tokens[start:end] = 1000
    prefill, decode = make_scheduler(), make_scheduler()
    source = prefill.add_session(1).add_sequence(tokens, multimodals=images(), preserve_cache=True)
    source.prepare_pd_prefill()
    prefill.block_manager.allocate(source)
    source.sampling_param.random_seed = 42
    source.update_token_ids(np.array([101]), draft_token_ids=np.array([102, 103]),
                            model_meta=dict(rope_delta=-2), mode=UpdateTokenMode.PREFILL)
    handoff = prefill.pd_coordinator.publish(source, 'schema', [], draft_token_ids=[102, 103])
    handoff = PDHandoff.model_validate_json(handoff.model_dump_json())
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill',
                                 remote_session_id=1, handoff=handoff)
    assert handoff.multimodal_spans == source.prefix_cache.multimodal_spans
    assert handoff.mrope_position_delta < 0
    for corrupted in ['tokens', 'hash', 'position']:
        wrong_migration = migration.model_copy(deep=True)
        wrong_tokens = tokens.copy()
        if corrupted == 'tokens':
            wrong_tokens[0] += 1
        elif corrupted == 'hash':
            span = wrong_migration.handoff.multimodal_spans[0]
            wrong_migration.handoff.multimodal_spans[0] = span._replace(content_hash='different-image')
        else:
            wrong_migration.handoff.mrope_position_delta += 1
        wrong = decode.add_session(2).add_sequence(wrong_tokens, migration_request=wrong_migration)
        with pytest.raises(ValueError, match='does not match'):
            decode.pd_coordinator.validate_receive(wrong, 'schema')
        decode.end_session(2)

    target = decode.add_session(3).add_sequence(tokens, migration_request=migration)
    assert target.history_multimodals.empty() and target.pd_metadata_only
    assert target.get_prefix_cache_multimodal_identity(0, 16) == source.get_prefix_cache_multimodal_identity(0, 16)
    decode.pd_coordinator.validate_receive(target, 'schema')
    decode.pd_coordinator.enqueue_receive(target)
    decode.pd_coordinator.receives[target.seq_id].lease_deadline = monotonic() + 300
    assert decode.schedule_migration() == [target]
    result = PDTransferResult(transfer_id=handoff.transfer_id, status='completed')
    assert decode.pd_coordinator.finish_receive(target, result) == 'ready'
    assert target.num_history_ids == len(tokens)
    assert target.generated_ids.tolist() == [101]
    assert target.token_ids.tolist() == [101, 102, 103]
    assert target.get_input_multimodals() == {}
    assert target.model_meta == source.model_meta
    np.testing.assert_array_equal(target.mrope_pos_ids, source.mrope_pos_ids)
    # Hydration happens after accepted output exists; prompt offsets must remain absolute.
    before = target.generated_ids.copy()
    seed = target.sampling_param.random_seed
    target.set_step(0)
    with pytest.raises(ValueError, match='image content'):
        target.restore_pd_multimodals(tokens, images(value=99))
    with pytest.raises(ValueError, match='original prompt'):
        target.restore_pd_multimodals(tokens + 1, images())
    target.restore_pd_multimodals(tokens, images())
    assert not target.pd_metadata_only
    np.testing.assert_array_equal(target.generated_ids, before)
    assert target.sampling_param.random_seed == seed
    np.testing.assert_array_equal(target.history_mrope_pos_ids[:target.num_valid_ids],
                                  source.history_mrope_pos_ids[:target.num_valid_ids])
    assert len(target.get_input_multimodals()['image']) == len(spans)
    target.set_step(len(tokens))
    assert target.get_input_multimodals() == {}
    for seq in [source, target]:
        seq.update_token_ids(np.array([104, 105]), draft_token_ids=np.array([106, 107]), mode=UpdateTokenMode.DECODE)
    np.testing.assert_array_equal(target.mrope_pos_ids, source.mrope_pos_ids)


@pytest.mark.parametrize('cached_tokens', [0, 4])
def test_handoff_preserves_prefill_cache_hits_separately_from_imported_history(cached_tokens):
    _, _, handoff = make_export(cached_tokens)
    assert handoff.prefill_cached_tokens == cached_tokens
    cache = CacheConfig(max_batches=1, block_size=4, num_gpu_blocks=4, num_cpu_blocks=0)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill',
                                 remote_session_id=1, handoff=handoff)
    seq = scheduler.add_session(2).add_sequence(np.arange(8), migration_request=migration)
    scheduler.pd_coordinator.enqueue_receive(seq)
    scheduler.pd_coordinator.receives[seq.seq_id].lease_deadline = monotonic() + 300
    assert scheduler.schedule_migration() == [seq]
    result = PDTransferResult(transfer_id=handoff.transfer_id, status='completed')
    assert scheduler.pd_coordinator.finish_receive(seq, result) == 'ready'
    assert seq.num_history_ids == 8
    assert seq.remote_prefill_cached_tokens == cached_tokens
    assert seq.cached_tokens == 0
    seq.update_token_ids(np.arange(2))
    assert seq.remote_prefill_cached_tokens is None


@pytest.mark.parametrize(('prompt_tokens', 'stored_tokens', 'local_tokens'), [
    (10, 0, 0), (10, 4, 4), (10, 8, 8), (8, 8, 4),
])
@pytest.mark.parametrize('status', ['completed', 'failed_drained'])
def test_external_cache_metrics_count_only_received_nonlocal_tokens(prompt_tokens, stored_tokens, local_tokens, status):
    cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=16, num_cpu_blocks=0,
                        enable_prefix_caching=True)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    if stored_tokens:
        source = scheduler.add_session(1).add_sequence(np.arange(stored_tokens + 1))
        scheduler.block_manager.allocate(source)
        scheduler.block_trie.allocate(source, token_limit=stored_tokens)
        scheduler.end_session(1)
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill', remote_session_id=3)
    seq = scheduler.add_session(2).add_sequence(np.arange(prompt_tokens), migration_request=migration)
    migration.handoff = PDHandoff(
        transfer_id='metrics', engine_epoch='prefill', cache_schema='schema',
        prompt_digest=prompt_digest(seq, seq.valid_ids), prompt_token_count=prompt_tokens,
        valid_token_count=prompt_tokens, prefill_cached_tokens=4, first_token_id=10,
        random_seed=42, random_offset=prompt_tokens + 1, block_size=4,
        block_ids=list(range((prompt_tokens + 3) // 4)))
    scheduler.pd_coordinator.enqueue_receive(seq)
    scheduler.pd_coordinator.receives[seq.seq_id].lease_deadline = monotonic() + 300
    assert scheduler.schedule_migration() == [seq]
    queries = prompt_tokens - local_tokens
    assert seq.num_history_ids == local_tokens
    pairs = scheduler.pd_coordinator.receives[seq.seq_id].request.block_pairs
    if stored_tokens >= prompt_tokens:
        # Even a cached complete prompt keeps its last block private and imports it from P.
        assert len(pairs) == 1
        assert pairs[0][0] == migration.handoff.block_ids[-1]
    metrics = scheduler.schedule_metrics
    assert metrics.external_prefix_cache_queries == queries
    assert metrics.external_prefix_cache_hits == 0
    assert metrics.prefix_cache_hit_rate == local_tokens / prompt_tokens
    result = PDTransferResult(transfer_id='metrics', status=status)
    owner = scheduler.pd_coordinator
    assert owner.finish_receive(seq, result) == ('ready' if status == 'completed' else 'error')
    assert owner.finish_receive(seq, result) == 'stale'
    hits = queries if status == 'completed' else 0
    metrics = scheduler.schedule_metrics
    assert metrics.external_prefix_cache_queries == queries
    assert metrics.external_prefix_cache_hits == hits
    assert metrics.external_prefix_cache_hit_rate == (hits / queries if queries else None)
    assert metrics.prefix_cache_hit_rate == local_tokens / prompt_tokens
    if status == 'completed':
        assert seq.remote_prefill_cached_tokens == 4
    store = scheduler.kv_load_coordinator.prefix_cache_stats
    store.num_query_tokens, store.num_hit_tokens = 13, 5
    for _ in range(2):
        metrics = scheduler.schedule_metrics
        assert metrics.external_prefix_cache_queries == queries + 13
        assert metrics.external_prefix_cache_hits == hits + 5
        assert metrics.external_prefix_cache_hit_rate == (hits + 5) / (queries + 13)


def test_granted_export_survives_real_session_end_and_rejects_wrong_receiver():
    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    request = dict(transfer_id=handoff.transfer_id, engine_epoch=handoff.engine_epoch, receiver_epoch='decode',
                   receiver_seq_id=0)
    owner.control(PDControlRequest(action='claim', **request))
    free = scheduler.block_manager.get_num_free_gpu_blocks()
    scheduler.end_session(seq.session_id)
    assert scheduler.get_session(1) is not None
    assert scheduler.block_manager.get_num_free_gpu_blocks() == free
    for reset in (scheduler.shutdown, scheduler.reset_cache_after_worker_drain):
        with pytest.raises(RuntimeError, match='PD cache is still owned'):
            reset()
    assert owner.expire_exports(owner.exports[handoff.transfer_id].renewed_at + 299) == []
    with pytest.raises(ValueError, match='granted receiver'):
        owner.control(PDControlRequest(action='release', **(request | dict(receiver_epoch='other'))))
    assert owner.control(PDControlRequest(action='release', **request)) is seq
    scheduler.end_session(1)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
    assert owner.control(PDControlRequest(action='release', **request)) is None
    scheduler.reset_cache_after_worker_drain()
    assert owner.epoch != handoff.engine_epoch


def test_revoke_before_grant_prevents_late_reader():
    scheduler, seq, handoff = make_export()
    assert scheduler.pd_coordinator.expire_exports(float('inf')) == [seq]
    scheduler.end_session(seq.session_id)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
    with pytest.raises(ValueError, match='no longer available'):
        scheduler.pd_coordinator.control(PDControlRequest(
            action='claim', transfer_id=handoff.transfer_id, engine_epoch=handoff.engine_epoch,
            receiver_epoch='late'))


def test_renewal_after_revoke_keeps_only_the_original_reader_until_expiry(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr('lmdeploy.pytorch.paging.pd_coordinator.monotonic', lambda: clock[0])
    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    claim = PDControlRequest(action='claim', transfer_id=handoff.transfer_id,
                             engine_epoch=owner.epoch, receiver_epoch='decode', receiver_seq_id=0)
    renew = claim.model_copy(update=dict(action='renew'))
    with pytest.raises(ValueError, match='granted receiver'):
        owner.control(renew)
    owner.control(claim)
    for action in ('claim', 'renew', 'revoke', 'release'):
        with pytest.raises(ValueError):
            owner.control(claim.model_copy(update=dict(action=action, receiver_seq_id=1)))
    owner.control(claim.model_copy(update=dict(action='revoke')))
    with pytest.raises(ValueError, match='cancelled'):
        owner.control(claim)
    for _ in range(4):
        clock[0] += 200
        owner.control(renew)
        assert owner.expire_exports(clock[0]) == []
    assert owner.exports[handoff.transfer_id].revoked
    clock[0] += 300
    with pytest.raises(ValueError, match='expired'):
        owner.control(renew)
    assert owner.expire_exports(clock[0]) == [seq]
    scheduler.end_session(seq.session_id)
    assert owner.forced_releases == 1
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
    with pytest.raises(ValueError, match='no longer available'):
        owner.control(renew)


@pytest.mark.parametrize('status', ['failed_drained', 'completion_unknown'])
def test_receive_reuses_prefix_and_cancellation_retains_private_destination(status):
    cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0,
                        enable_prefix_caching=True)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    original = scheduler.add_session(1).add_sequence(np.arange(10))
    scheduler.block_manager.allocate(original)
    scheduler.block_trie.allocate(original, token_limit=8)
    prefix = scheduler.block_manager.get_block_table(original)[:2].copy()
    scheduler.end_session(1)
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill', remote_session_id=2)
    seq = scheduler.add_session(2).add_sequence(np.arange(10), migration_request=migration)
    migration.handoff = PDHandoff(transfer_id='read', engine_epoch='prefill-epoch', cache_schema='model',
                                   prompt_digest=prompt_digest(seq, seq.valid_ids), prompt_token_count=10,
                                   valid_token_count=10, first_token_id=10, random_seed=42, random_offset=11,
                                   block_size=4, block_ids=[0, 1, 2])
    scheduler.pd_coordinator.enqueue_receive(seq)
    scheduler.pd_coordinator.receives[seq.seq_id].lease_deadline = monotonic() + 300
    assert scheduler.schedule_migration() == [seq]
    owner = scheduler.pd_coordinator
    receive = owner.receives[seq.seq_id]
    assert seq.num_history_ids == 8
    assert np.array_equal(scheduler.block_manager.get_block_table(seq)[:2], prefix)
    assert len(receive.request.block_pairs) == 1
    assert owner.external_prefix_cache_queries == 2
    assert owner.external_prefix_cache_hits == 0
    free = scheduler.block_manager.get_num_free_gpu_blocks()
    scheduler.end_session(2)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == free
    action = owner.finish_receive(seq, PDTransferResult(transfer_id='read', status=status))
    if status == 'completion_unknown':
        scheduler.end_session(2)
        assert action == 'quarantined' and owner.snapshot()['quarantined'] == 1
        assert scheduler.block_manager.get_num_free_gpu_blocks() == free
        assert owner.holds(seq)
        with pytest.raises(RuntimeError, match='PD cache is still owned'):
            owner.require_drained()
        assert owner.finish_receive(seq, PDTransferResult(transfer_id='read', status='failed_drained')) == 'end'
        scheduler.end_session(2)
        assert scheduler.block_manager.get_num_free_gpu_blocks() == free + 1
        assert owner.finish_receive(seq, PDTransferResult(transfer_id='read', status='completed')) == 'stale'
    else:
        assert action == 'end'
        scheduler.end_session(2)
        assert scheduler.block_manager.get_num_free_gpu_blocks() == free + 1
    assert owner.external_prefix_cache_hits == 0


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('late_drain', [False, True])
def test_receive_state_lifetime_through_direct_decode_or_late_drain(compact, late_drain, monkeypatch):
    cache = CacheConfig(max_batches=1, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0,
                        states_shapes=[((2,), torch.float32)], num_state_caches=2,
                        enable_prefix_caching=True,
                        compact_state_capacity=SSMStateCapacity(2, 4, 0) if compact else None)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill', remote_session_id=2)
    seq = scheduler.add_session(2).add_sequence(np.arange(10), migration_request=migration)
    migration.handoff = PDHandoff(transfer_id='read', engine_epoch='source', cache_schema='model',
                                   prompt_digest=prompt_digest(seq, seq.valid_ids), prompt_token_count=10,
                                   valid_token_count=10, first_token_id=10, random_seed=42, random_offset=11,
                                   block_size=4, block_ids=[0, 1, 2], state_ids=[17],
                                   auxiliary_id=4, legacy_state_id=None if compact else 4)
    scheduler.pd_coordinator.enqueue_receive(seq)
    scheduler.pd_coordinator.receives[seq.seq_id].lease_deadline = monotonic() + 300
    assert scheduler.schedule_migration() == [seq]
    seq.state.activate()
    state_id = seq.logical_state
    if compact:
        bank = scheduler.state_manager.bank_for(seq)
        assert bank.pending_load is not None and bank.loaded_input is None
    result = PDTransferResult(transfer_id='read', status='completed')
    if late_drain:
        owner = scheduler.pd_coordinator
        assert owner.finish_receive(seq, result.model_copy(update={'status': 'completion_unknown'})) == 'quarantined'
        with pytest.raises(RuntimeError, match='PD cache is still owned'):
            owner.require_drained()
        assert owner.finish_receive(seq, result) == 'error'
        scheduler.end_session(2)
        replacement = scheduler.add_session(3).add_sequence(np.arange(10))
        scheduler.block_manager.allocate(replacement)
        scheduler.state_manager.allocate(replacement)
        assert replacement.logical_state == state_id
        assert owner.finish_receive(seq, result) == 'stale'
        assert replacement.logical_state == state_id
        return
    assert scheduler.pd_coordinator.finish_receive(seq, result) == 'ready'
    scheduler.block_trie.allocate(seq, token_limit=10)
    seq.state.deactivate()
    scheduler.resume_completed_migrations()

    def unexpected_match(seq):
        pytest.fail('PD replay must retain its imported state without another prefix match.')

    monkeypatch.setattr(scheduler.block_trie, 'match', unexpected_match)
    assert scheduler.schedule_pd_decode() == [seq]
    assert seq.logical_state == state_id
    if compact:
        assert bank.loaded_input == (bank.unit_ids[0], 10)
    assert seq.num_history_ids == 10 and seq.token_ids.tolist() == [10]
    assert seq.num_new_tokens == 1


def test_grant_renewal_abort_and_expiry_preserve_other_owners(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr('lmdeploy.pytorch.paging.pd_coordinator.monotonic', lambda: clock[0])
    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    control = dict(transfer_id=handoff.transfer_id, engine_epoch=owner.epoch,
                   receiver_epoch='decode', receiver_engine_id='decode-endpoint', receiver_seq_id=0)
    owner.control(PDControlRequest(action='claim', **control))
    clock[0] = 390
    owner.control(PDControlRequest(action='claim', **control))
    assert owner.expire_exports(400) == []

    # A concurrent Store save owns its own reference to the same allocation.
    blocks = seq.logical_blocks.get_real_blocks().copy()
    scheduler.block_manager.pin_logical_blocks(blocks)
    scheduler.end_session(seq.session_id)
    peer, notification = owner.notifications.pop()
    assert peer == 'decode-endpoint' and notification.action == 'abort'
    assert notification.reason == 'Prefill request was cancelled.'
    clock[0] = 500
    owner.control(PDControlRequest(action='revoke', **control))
    assert owner.expire_exports(689) == []
    assert owner.expire_exports(690) == [seq]
    scheduler.end_session(seq.session_id)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2
    scheduler.block_manager.release_logical_blocks(blocks)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
    assert owner.control(PDControlRequest(action='release', **control)) is None
    assert owner.snapshot()['forced_releases'] == 1


@pytest.mark.parametrize('reason', [
    'unclaimed_timeout', 'receiver_lease_expired', 'receiver_release', 'unclaimed_revoke',
])
def test_export_removal_logs_identify_the_transfer_and_reason(reason, monkeypatch):
    from unittest.mock import Mock

    from lmdeploy.pytorch.paging import pd_coordinator

    log = Mock()
    monkeypatch.setattr(pd_coordinator, 'logger', log)
    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    control = dict(transfer_id=handoff.transfer_id, engine_epoch=handoff.engine_epoch, receiver_epoch='decode',
                   receiver_seq_id=0)
    if reason.startswith('receiver_'):
        owner.control(PDControlRequest(action='claim', **control))
    if reason.endswith(('timeout', 'expired')):
        # Use an exact timestamp so subtraction at the deadline cannot round below the timeout.
        owner.exports[handoff.transfer_id].renewed_at = 100.0
        assert owner.expire_exports(owner.exports[handoff.transfer_id].renewed_at + owner.release_timeout) == [seq]
    else:
        action = 'release' if reason == 'receiver_release' else 'revoke'
        assert owner.control(PDControlRequest(action=action, **control)) is seq
    method = log.warning if reason.endswith(('timeout', 'expired')) else log.info
    args = method.call_args.args
    message = args[0] % args[1:]
    assert f'transfer_id={handoff.transfer_id}' in message
    assert f'reason={reason}' in message
    assert not owner.exports
    assert owner.exports_released.is_set()
    with pytest.raises(ValueError, match='no longer available'):
        owner.control(PDControlRequest(action='claim', **control))
    args = log.error.call_args.args
    assert f'transfer_id={handoff.transfer_id}' in args[0] % args[1:]
    assert 'reason=export_not_found' in args[0]


@pytest.mark.parametrize('release_before_wait', [False, True])
def test_export_release_wakes_pressure_wait_without_losing_early_release(release_before_wait, monkeypatch):
    from lmdeploy.pytorch.engine import engine_loop

    monkeypatch.setattr(engine_loop.logger, 'isEnabledFor', lambda level: False)

    async def run():
        scheduler, seq, handoff = make_export()
        owner = scheduler.pd_coordinator
        loop = engine_loop.EngineLoop.__new__(engine_loop.EngineLoop)
        loop.scheduler = scheduler
        loop._prefill_stall = None
        loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: True)

        def release():
            request = PDControlRequest(action='revoke', transfer_id=handoff.transfer_id,
                                       engine_epoch=handoff.engine_epoch)
            assert owner.control(request) is seq
            scheduler.end_session(seq.session_id)

        if release_before_wait:
            release()
        waiter = asyncio.create_task(loop._wait_for_schedulable_prefill())
        await asyncio.sleep(0)
        if not release_before_wait:
            assert not waiter.done()
            release()
        # The old unconditional 100 ms sleep fails this bound in both orders.
        await asyncio.wait_for(waiter, timeout=0.05)
        assert not owner.exports_released.is_set()
        assert not owner.exports
        assert scheduler.get_session(seq.session_id) is None

    asyncio.run(run())


def _spec_scheduler(blocks, role=EngineRole.Decode):
    cache = CacheConfig(max_batches=2, block_size=64, num_gpu_blocks=blocks, num_cpu_blocks=0,
                        role=role, enable_prefix_caching=True, prefix_cache_token_lookahead=1)
    return Scheduler(SchedulerConfig(max_batches=2, max_session_len=4096, prefill_interval=16), cache,
                     SequenceMeta(64, strategy=ARSpecSequenceStrategy()))


def _enqueue_spec_receive(scheduler, key, length=1024):
    tokens = np.arange(length) + key
    prefill = _spec_scheduler(32, EngineRole.Prefill)
    source = prefill.add_session(key).add_sequence(tokens, preserve_cache=True)
    source.prepare_pd_prefill()
    prefill.block_manager.allocate(source)
    source.sampling_param.random_seed = 42
    drafts = list(range(20, 25))
    source.update_token_ids(np.array([8]), draft_token_ids=np.array(drafts), mode=UpdateTokenMode.PREFILL)
    handoff = prefill.pd_coordinator.publish(source, 'schema', [], draft_token_ids=drafts)
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill',
                                 remote_session_id=key, handoff=handoff)
    incoming = scheduler.add_session(key).add_sequence(tokens, migration_request=migration)
    owner = scheduler.pd_coordinator
    owner.enqueue_receive(incoming)
    owner.receives[incoming.seq_id].lease_deadline = monotonic() + 300
    return incoming


@pytest.mark.parametrize('blocks', [32, 33, 35, 36])
def test_spec_receive_leaves_room_for_decode_growth(blocks):
    scheduler = _spec_scheduler(blocks)
    active = scheduler.add_session(1).add_sequence(np.arange(15 * 64 - 6))
    scheduler.block_manager.allocate(active)
    active.state.activate()
    active.state.activate()
    incoming = _enqueue_spec_receive(scheduler, 2)

    # 15 active + 17 for the receive. The next allocation can require
    # two 64-token pages per row (16 steps with 6 positions each).
    if blocks < 36:
        for _ in range(2):
            assert scheduler.schedule_migration() == []
            assert incoming.num_blocks == 0
            assert scheduler.block_manager.get_num_free_gpu_blocks() == blocks - 15
            assert not scheduler.pd_coordinator.receives[incoming.seq_id].changed.is_set()
    else:
        assert scheduler.schedule_migration() == [incoming]
        assert incoming.num_blocks == 17
        assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
    assert scheduler.schedule_running([active], num_required_tokens=12, prealloc_size=96) == [True]
    assert active.num_blocks == 17
    if blocks < 36:
        scheduler.end_session(1)
        assert scheduler.schedule_migration() == [incoming]
        assert incoming.num_blocks == 17


@pytest.mark.parametrize('blocks, expected', [(17, 1), (34, 1), (37, 1), (38, 2)])
def test_receive_checks_growth_for_rows_admitted_in_the_same_pass(blocks, expected):
    scheduler = _spec_scheduler(blocks)
    requests = [_enqueue_spec_receive(scheduler, i) for i in [1, 2]]
    # An idle worker can accept a request that just fits.
    assert scheduler.schedule_migration() == requests[:expected]
    assert scheduler.block_manager.get_num_free_gpu_blocks() == blocks - 17 * expected


def test_deferred_receive_releases_and_rematches_cached_prefix():
    scheduler = _spec_scheduler(32)
    original = scheduler.add_session(0).add_sequence(np.arange(1024) + 2)
    scheduler.block_manager.allocate(original)
    scheduler.block_trie.allocate(original, token_limit=960)
    prefix = scheduler.block_manager.get_block_table(original)[:15].copy()
    scheduler.end_session(0)

    active = scheduler.add_session(1).add_sequence(np.arange(15 * 64 - 6))
    scheduler.block_manager.allocate(active)
    active.state.activate()
    active.state.activate()
    incoming = _enqueue_spec_receive(scheduler, 2)
    for _ in range(2):
        assert scheduler.schedule_migration() == []
        assert incoming.num_history_ids == incoming.num_blocks == 0
        assert scheduler.block_manager.get_num_free_gpu_blocks() == 2
        assert not scheduler.pd_coordinator.external_prefix_cache_queries

    scheduler.end_session(1)
    assert scheduler.schedule_migration() == [incoming]
    assert incoming.num_history_ids == 960
    np.testing.assert_array_equal(scheduler.block_manager.get_block_table(incoming)[:15], prefix)
    assert scheduler.pd_coordinator.external_prefix_cache_queries == 64


def _busy_decode_with_cached_prefix(blocks):
    scheduler = _spec_scheduler(blocks)
    cache = scheduler.add_session(0).add_sequence(np.arange(129) + 3000)
    scheduler.block_manager.allocate(cache)
    scheduler.block_trie.allocate(cache, token_limit=128)
    scheduler.end_session(0)
    active = scheduler.add_session(1).add_sequence(np.arange(15 * 64 - 6))
    scheduler.block_manager.allocate(active)
    active.state.activate()
    active.state.activate()
    assert scheduler.block_manager.get_num_free_gpu_blocks() == blocks - 17
    return scheduler


@pytest.mark.parametrize('blocks,evictions', [(37, None), (38, 2), (39, 1)])
def test_receive_only_evicts_if_growth_fits(blocks, evictions):
    scheduler = _busy_decode_with_cached_prefix(blocks)
    incoming = _enqueue_spec_receive(scheduler, 2, length=18 * 64)
    trie = scheduler.block_trie
    leaf, = trie.leaves
    parent = leaf.parent
    stats = trie.stats.snapshot()
    # Need 19 destination blocks and four growth blocks. With 37 blocks
    # even evicting both the leaf and its parent can only supply 22.
    if evictions is None:
        for _ in range(2):
            assert scheduler.schedule_migration() == []
            assert trie.num_evicted_blocks == 0
            assert trie.leaves == {leaf} and leaf.is_attached() and parent.is_attached()
            assert trie.stats.snapshot() == stats
            assert incoming.num_history_ids == incoming.num_blocks == 0
            assert scheduler.block_manager.get_num_free_gpu_blocks() == 20
        scheduler.end_session(1)
        assert scheduler.schedule_migration() == [incoming]
        assert trie.leaves == {leaf}
    else:
        assert scheduler.schedule_migration() == [incoming]
        assert incoming.num_blocks == 19
        assert scheduler.block_manager.get_num_free_gpu_blocks() == 4
        assert trie.num_evicted_blocks == evictions
        assert trie.leaves == ({parent} if evictions == 1 else set())


@pytest.mark.parametrize('hold', ['forward', 'shared', 'remote'])
def test_receive_does_not_count_unavailable_hanging_blocks(hold, monkeypatch):
    scheduler = _busy_decode_with_cached_prefix(38)
    stopped = scheduler.add_session(3).add_sequence([5])
    scheduler.block_manager.allocate(stopped)
    stopped.state.stop()
    blocks = stopped.logical_blocks.get_real_blocks().copy()
    lifecycle = scheduler.sequence_lifecycle
    if hold == 'forward':
        forward = lifecycle.submit_pd_forward([stopped])
    elif hold == 'shared':
        scheduler.block_trie.allocator.add_ref_count(blocks, 1)
    else:
        monkeypatch.setattr(scheduler.kv_load_coordinator, 'is_remote_ready', lambda seq: seq is stopped)
    incoming = _enqueue_spec_receive(scheduler, 2, length=18 * 64)
    assert scheduler.schedule_migration() == []
    assert scheduler.block_trie.num_evicted_blocks == 0
    assert stopped.num_blocks == 1
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 20
    if hold == 'forward':
        assert not lifecycle.complete_pd_forward(forward)
    elif hold == 'shared':
        scheduler.block_trie.allocator.free(blocks)
    else:
        monkeypatch.undo()
    assert scheduler.schedule_migration() == [incoming]
    assert stopped.num_blocks == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 4


@pytest.mark.parametrize('adaptive', [True, False])
def test_dflash2_pd_first_verification(adaptive):
    from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector
    from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs, ARSpecModelAgentStrategy

    def scheduler():
        cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=32, num_cpu_blocks=0)
        return Scheduler(SchedulerConfig(max_batches=2, max_session_len=64), cache,
                         SequenceMeta(4, strategy=ARSpecSequenceStrategy(prefill_input_shift=0)))

    prefill, decode = scheduler(), scheduler()
    # Export actual conditional distributions for one greedy and one sampled row.
    config = SimpleNamespace(vocab_size=16, hidden_size=8, dflash_config=dict(selector_rank=3, selector_top_k=2))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        selector = CandidateSelector(config, dtype=torch.float32)
        for param in selector.parameters():
            param.normal_(std=0.2)
        selected = selector.select(torch.randn(2, 7, 8), torch.randn(2, 7, 16),
                                   torch.tensor([8, 9]), torch.tensor([1., .8]), torch.tensor([True, False]),
                                   adaptive=adaptive)
    outputs = ARSpecExtraOutputs(draft_token_ids=selected[0], pd_candidate_ids=selected[1],
                                 pd_candidate_probs=selected[2], pd_features=selected[3] if adaptive else None)
    rows = []
    for i in range(2):
        tokens = np.arange(8 + i)
        source = prefill.add_session(i).add_sequence(tokens, preserve_cache=True)
        source.prepare_pd_prefill()
        prefill.block_manager.allocate(source)
        source.sampling_param.random_seed = 42
        drafts = outputs.draft_token_ids[i].tolist()
        source.update_token_ids(np.array([8 + i]), draft_token_ids=np.array(drafts),
                                mode=UpdateTokenMode.PREFILL, stop_pos=0)
        handoff = prefill.pd_coordinator.publish(source, 'schema', [], draft_token_ids=drafts,
                                                 proposal=outputs.to_numpy().to_tensor().pd_proposal(i))
        handoff = PDHandoff.model_validate_json(handoff.model_dump_json())
        handoff.proposal.validate_for(drafts, 2, 16, adaptive)
        request = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='p',
                                   remote_session_id=i, handoff=handoff)
        seq = decode.add_session(100 + i).add_sequence(tokens, migration_request=request)
        seq.sampling_param.max_new_tokens = (17, 4)[i]
        owner = decode.pd_coordinator
        owner.enqueue_receive(seq)
        owner.receives[seq.seq_id].lease_deadline = monotonic() + 300
        assert decode.schedule_migration() == [seq]
        seq.state.activate()
        result = PDTransferResult(transfer_id=handoff.transfer_id, status='completed')
        assert owner.finish_receive(seq, result) == 'ready'
        seq.state.deactivate()
        assert seq.num_new_tokens == 1
        rows.append(seq)

    rows.reverse()
    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.tensor(np.concatenate([s.token_ids for s in rows])),
                             history_lengths=torch.tensor([9, 8]))
    strategy = ARSpecModelAgentStrategy(7)
    extra = strategy.make_extra_inputs(rows, inputs).to_device('cpu')
    policy = SimpleNamespace(estimator=AcceptanceEstimator(7, 'cpu'), step=5) if adaptive else None
    ids = torch.tensor([s.seq_id for s in rows])
    stopping = strategy.make_stopping_criteria(rows)
    assert stopping.num_appendable_ids.tolist() == [3, 16]
    extra.restore_pd(inputs, ids, policy)
    extra.proposal.validate(outputs.draft_token_ids.flip(0), inputs.input_ids.view(2, 8), inputs.history_lengths, ids)
    expected_q = torch.zeros(2, 7, 16).scatter_(-1, selected[1], selected[2])
    torch.testing.assert_close(extra.proposal.dense(16), expected_q.flip(0), rtol=0, atol=0)
    if adaptive:
        prior, available = extra.draft_confidence.budget_inputs(5)
        np.testing.assert_array_equal(prior, np.ones((2, 7)))
        assert available.tolist() == [2, 7]
        expected = policy.estimator.predict(outputs.pd_features.flip(0))
        torch.testing.assert_close(extra.draft_confidence.current, expected)
    else:
        assert extra.draft_confidence is None
    assert extra.pd_remaining is None


def test_dflash2_pd_budget_never_reads_back_device_tensors():
    """Meta tensors cannot be read back, even by an implicit
    synchronization."""
    from lmdeploy.pytorch.disagg.conn.protocol import PDProposal
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy

    proposal = PDProposal(candidate_ids=[[1]] * 7, candidate_probs=[[1.]] * 7, features=[0.] * 7)
    seq = SimpleNamespace(pd_proposal=proposal, pd_prompt_tokens=None, num_new_tokens=1,
                          sampling_param=SimpleNamespace(max_new_tokens=2))
    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.ones(1, 8, dtype=torch.long))
    extra = ARSpecModelAgentStrategy(7).make_extra_inputs([seq], inputs).to_device('meta')
    inputs.input_ids = inputs.input_ids.to('meta')
    inputs.history_lengths = torch.empty(1, device='meta', dtype=torch.long)
    policy = SimpleNamespace(step=4, estimator=SimpleNamespace(predict=torch.sigmoid))
    extra.restore_pd(inputs, torch.empty_like(inputs.history_lengths), policy)
    assert extra.draft_confidence.current.device.type == 'meta'
    assert extra.draft_confidence.budget_inputs(4)[1].tolist() == [0]


@pytest.mark.parametrize('reverse', [False, True])
def test_dflash2_pd_rejects_inconsistent_batches(reverse):
    from lmdeploy.pytorch.disagg.conn.protocol import PDProposal
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy

    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.ones(2, 8, dtype=torch.long))
    fixed = PDProposal(candidate_ids=[[1]] * 7, candidate_probs=[[1.]] * 7)
    adaptive = fixed.model_copy(update=dict(features=[0.] * 7))
    for other in (None, adaptive):
        rows = [SimpleNamespace(pd_proposal=fixed), SimpleNamespace(pd_proposal=other)]
        if reverse:
            rows.reverse()
        with pytest.raises(ValueError, match='PD'):
            ARSpecModelAgentStrategy(7).make_extra_inputs(rows, inputs)


@pytest.mark.parametrize('prompt_len,p_pages,d_pages,finish', [
    (48, 1, 1, None), (49, 1, 2, None), (56, 1, 2, None), (57, 2, 2, None), (64, 2, 2, None),
    (64, 2, 1, 'length'), (64, 2, 1, 'stop'),
])
def test_dflash2_pd_reserves_anchor_pages(prompt_len, p_pages, d_pages, finish):
    """Exercise exact fits and one-row spills on both sides of a 64-token
    page."""
    from lmdeploy.pytorch.disagg.conn.protocol import PDProposal
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory

    factory = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0),
                                    SimpleNamespace(method='dflash', num_speculative_tokens=7))
    config = SchedulerConfig(max_batches=1, max_session_len=128)

    def make_scheduler(role, pages):
        cache = CacheConfig(max_batches=1, block_size=64, num_gpu_blocks=pages, num_cpu_blocks=0, role=role)
        return Scheduler(config, cache, SequenceMeta(64, strategy=factory.build_sequence_strategy()))

    tokens = np.arange(prompt_len)
    prefill = make_scheduler(EngineRole.Prefill, 2)
    source = prefill.add_session(1).add_sequence(tokens, preserve_cache=True)
    source.prepare_pd_prefill()
    strategy = factory.build_engine_strategy(prefill.cache_config, config)
    prefill.block_manager.allocate(source, strategy.get_prealloc_size(False))
    assert source.num_blocks == p_pages
    source.sampling_param.random_seed = 42
    drafts = [66] * 7
    source.update_token_ids(np.array([65]), draft_token_ids=np.array(drafts), mode=UpdateTokenMode.PREFILL, stop_pos=0)
    proposal = PDProposal(candidate_ids=[[66]] * 7, candidate_probs=[[1.]] * 7)
    handoff = prefill.pd_coordinator.publish(source, 'schema', [], draft_token_ids=drafts, proposal=proposal)
    assert len(handoff.block_ids) == 1

    for capacity in (1, 2):
        decode = make_scheduler(EngineRole.Decode, capacity)
        request = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='p',
                                   remote_session_id=1, handoff=handoff)
        seq = decode.add_session(2).add_sequence(tokens, migration_request=request)
        if finish == 'length':
            seq.sampling_param.max_new_tokens = 1
        elif finish == 'stop':
            seq.sampling_param.stop_words = [65]
        decode.pd_coordinator.enqueue_receive(seq)
        receive = decode.pd_coordinator.receives[seq.seq_id]
        receive.lease_deadline = monotonic() + 300
        if capacity < d_pages:
            assert not decode.schedule_migration()
            assert receive.logical_blocks is None
            assert decode.block_manager.get_num_free_gpu_blocks() == capacity
        else:
            assert decode.schedule_migration() == [seq]
            assert seq.num_blocks == d_pages
            assert len(receive.request.block_pairs) == 1
