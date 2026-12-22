# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from lmdeploy.messages import EventType, KVTransferConfig
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.kv_connector import KVConnectorOutput, KVConnectorStepInput
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutputAggregator
from lmdeploy.pytorch.kv_connector.mooncake.store.scheduler import MooncakeStoreScheduler
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.paging.kv_load_coordinator import KVLoadAdmission
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy


@pytest.fixture
def make_scheduler():
    schedulers = []

    def create(*, apc=True, role='kv_both', state_budget=1, remote_hit=16, num_gpu_blocks=16,
               max_batches=1, max_prefill_token_num=4, mtp=False, no_drop=True):
        save_slots = 2 if role in ('kv_producer', 'kv_both') else 0
        config = CacheConfig(
            max_batches=max_batches, block_size=4, num_cpu_blocks=0, num_gpu_blocks=num_gpu_blocks,
            max_prefill_token_num=max_prefill_token_num, enable_prefix_caching=apc,
            states_shapes=[((2,), torch.float32)],
            num_state_caches=1 + max_batches + state_budget + save_slots,
            prefix_cache_state_budget=state_budget, mooncake_state_save_slots=2,
            prefill_save_alignment=8,
            kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role=role))
        connector = MooncakeStoreScheduler(config)
        if connector.client is not None:
            connector.client.lookup = Mock(return_value=remote_hit)
        strategy = ARSequenceStrategy()
        if mtp:
            strategy = ARSpecSequenceStrategy(recompute_blocks=0 if no_drop else 1)
        scheduler = Scheduler(
            SchedulerConfig(max_batches=max_batches, max_session_len=64, max_request_output_len=16), config,
            SequenceMeta(4, strategy=strategy), kv_connector=connector)
        schedulers.append(scheduler)
        return scheduler, connector

    yield create
    for scheduler in schedulers:
        scheduler.shutdown()


def _publish_local_checkpoint(scheduler, step):
    """Seed exact local states to test load arbitration, not save policy."""
    seq = scheduler.add_session(0).add_sequence(torch.arange(step))
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    with patch.object(scheduler.seq_meta, 'prefill_save_alignment', 0):
        assert scheduler.block_trie.state_checkpoints.reserve_save(seq) > 0
    assert scheduler.block_trie.state_checkpoints.publish_save(seq)
    checkpoint = seq.prefix_cache.trie_cursor.state_checkpoint
    scheduler.end_session(0)
    return checkpoint


@pytest.mark.parametrize('apc', [False, True])
def test_metadata_only_pd_replay_defers_store_lookup_until_media_is_restored(make_scheduler, apc):
    scheduler, connector = make_scheduler(remote_hit=16, apc=apc)
    images = {'image': [MultiModalData(torch.tensor([1]), start=4, end=8)]}
    seq = scheduler.add_session(1).add_sequence(range(21))
    seq.prefix_cache.multimodal_spans = seq._make_multimodal_spans(images)
    seq.pd_metadata_only = True

    scheduler.prefetch_kv_lookups()
    assert not connector.client.queries
    assert scheduler.schedule(is_prefill=True).running == []
    connector.client.lookup.assert_not_called()
    assert scheduler.take_multimodal_requests() == [seq]
    assert seq.num_blocks == seq.num_history_ids == 0

    seq.restore_pd_multimodals(range(21), images)
    seq.state.activate()
    assert scheduler.schedule(is_prefill=True).running == []
    connector.client.lookup.assert_called_once()
    assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS


def test_lookup_prefetch_bounds_waiting_window_without_acquiring_paging_resources(make_scheduler):
    scheduler, connector = make_scheduler(max_batches=2, remote_hit=0)
    del connector.client.lookup  # Use the real submit/consume lifecycle.
    connector.client._lookup = Mock(return_value=0)
    seqs = [scheduler.add_session(i).add_sequence(torch.arange(21)) for i in range(5)]
    free_blocks = scheduler.block_manager.get_num_free_gpu_blocks()
    free_states = scheduler.state_manager.get_num_free()

    scheduler.prefetch_kv_lookups()
    for query in connector.client.queries.values():
        query.future.result(timeout=2)
    scheduler.prefetch_kv_lookups()

    assert set(connector.client.queries) == {s.seq_id for s in seqs[:2]}
    assert connector.client._lookup.call_count == 2
    assert scheduler.block_manager.get_num_free_gpu_blocks() == free_blocks
    assert scheduler.state_manager.get_num_free() == free_states
    assert scheduler.block_trie.stats.num_query_tokens == 0
    assert all(s.status == MessageStatus.WAITING and s.num_blocks == 0
               and s.num_history_ids == 0 and not s.prefix_cache.restore.is_selected for s in seqs)
    # Consuming the first result admits work without another query; refill
    # advances the window even though the current token budget held its sibling.
    assert scheduler.schedule(is_prefill=True).running == [seqs[0]]
    scheduler.prefetch_kv_lookups()
    assert set(connector.client.queries) == {s.seq_id for s in seqs[1:3]}


def test_local_full_hit_cancels_prefetch_without_waiting_or_double_counting(make_scheduler):
    scheduler, connector = make_scheduler()
    checkpoint = _publish_local_checkpoint(scheduler, 16)
    del connector.client.lookup
    started, release = Event(), Event()

    def lookup(*args):
        started.set()
        assert release.wait(timeout=2)
        return 16

    connector.client._lookup = lookup
    seq = scheduler.add_session(1).add_sequence(torch.arange(17))
    try:
        scheduler.prefetch_kv_lookups()
        assert started.wait(timeout=2)
        assert not connector.client.queries[seq.seq_id].future.done()
        assert not connector.is_lookup_pending(seq.seq_id)
        assert scheduler.schedule(is_prefill=True).running == [seq]
        assert seq.num_history_ids == seq.cached_tokens == 16
        assert seq.prefix_cache.restore.slot == checkpoint.slot
        assert connector.client.queries == {}
        assert not connector._pending_loads
    finally:
        release.set()


@pytest.mark.parametrize('local_step', [0, 8, 16])
def test_prefetched_hit_rebases_against_local_checkpoint_at_admission(make_scheduler, local_step):
    scheduler, connector = make_scheduler()
    del connector.client.lookup
    connector.client._lookup = Mock(return_value=16)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    scheduler.prefetch_kv_lookups()
    assert connector.client.queries[seq.seq_id].future.result(timeout=2) == 16
    if local_step:
        _publish_local_checkpoint(scheduler, local_step)

    output = scheduler.schedule(is_prefill=True)

    assert connector.client._lookup.call_count == 1
    assert connector.client.queries == {}
    if local_step == 16:
        assert output.running == [seq]
        assert seq.cached_tokens == 16
        assert not connector._pending_loads
    else:
        assert output.running == []
        assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
        load = connector.build_connector_meta(output).load_requests[0]
        assert len(load.block_ids) == (16 - local_step) // 4
        scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
        assert scheduler.schedule(is_prefill=True).running == [seq]
        assert seq.num_history_ids == seq.cached_tokens == 16


@pytest.mark.parametrize('terminal', ['stop_session', 'end_session'])
def test_lookup_prefetch_is_cancelled_when_waiting_request_leaves(make_scheduler, terminal):
    scheduler, connector = make_scheduler()
    connector.client._lookup = Mock(return_value=16)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    scheduler.prefetch_kv_lookups()
    assert seq.seq_id in connector.client.queries
    getattr(scheduler, terminal)(1)
    scheduler.prefetch_kv_lookups()
    assert connector.client.queries == {}
    assert not connector._pending_loads


def test_mooncake_producer_reports_zero_external_hit_rate_without_lookup(make_scheduler):
    scheduler, connector = make_scheduler(apc=False, role='kv_producer')
    assert scheduler.schedule_metrics.external_prefix_cache_hit_rate == 0
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert connector.client is None
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 0
    assert scheduler.schedule_metrics.external_prefix_cache_hit_rate == 0


@pytest.mark.parametrize('mtp', [False, True])
@pytest.mark.parametrize('local_step', [4, 6, 10])
@pytest.mark.parametrize('remote_hit', [0, 16])
def test_hybrid_load_preserves_exact_local_hit_or_restores_exact_remote_boundary(
        make_scheduler, local_step, remote_hit, mtp, monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.messages.TRACE_ENABLED', True)
    scheduler, connector = make_scheduler(remote_hit=remote_hit, mtp=mtp)
    checkpoint = _publish_local_checkpoint(scheduler, local_step)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    output = scheduler.schedule(is_prefill=True)
    if remote_hit == 0:
        assert output.running == [seq]
        assert seq.num_history_ids == local_step
        assert seq.prefix_cache.restore.slot == checkpoint.slot
        assert connector.build_connector_meta(output) is None
        assert scheduler.schedule_metrics.prefix_cache_hit_rate == pytest.approx(local_step / 21)
        assert scheduler.schedule_metrics.external_prefix_cache_queries == 21 - local_step
        assert scheduler.schedule_metrics.external_prefix_cache_hits == 0
        trace = seq.prefill_trace
        record = trace.dispatch(seq, seq.num_history_ids, seq.num_token_ids, 1)
        trace.complete(*record[1:], now=2)
        trace.accept()
        assert trace.summary.local_cached_tokens == local_step
        assert trace.summary.external_cached_tokens == 0
        return

    assert output.running == []
    assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
    assert seq.num_history_ids == local_step
    load = connector.build_connector_meta(output).load_requests[0]
    assert load.state_slot == seq.logical_state > 0
    assert load.remote_block_count == 4
    assert len(load.block_ids) == (16 - local_step // 4 * 4) // 4
    if checkpoint.frozen_block_id >= 0:
        frozen_block = scheduler.block_manager.allocator.get_physical_blocks([checkpoint.frozen_block_id])[0]
        assert frozen_block not in load.block_ids
    assert checkpoint.pin_count == 0
    assert not seq.prefix_cache.restore.is_selected
    assert scheduler.state_manager.get_num_free_runtime() == 0
    # Remote loading replaces the partial local block, as in vLLM's adopted
    # prefix accounting. Count the lookup now, before any worker completes.
    local_tokens = local_step // 4 * 4
    metrics = scheduler.schedule_metrics
    assert scheduler.block_trie.stats.num_query_tokens == 21
    assert scheduler.block_trie.stats.num_hit_tokens == local_tokens
    assert metrics.external_prefix_cache_queries == 21 - local_tokens
    assert metrics.external_prefix_cache_hits == 16 - local_tokens
    assert metrics.external_prefix_cache_hit_rate == pytest.approx((16 - local_tokens) / (21 - local_tokens))
    assert metrics.external_prefix_cache_loaded_tokens == 0

    aggregator = KVConnectorOutputAggregator(world_size=2)
    finished = KVConnectorOutput(finished_receiving={seq.seq_id})
    scheduler.update_connector_output(aggregator.aggregate([finished, None]))
    assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
    assert seq.prefill_trace.external_end == 0
    assert scheduler.schedule_metrics.external_prefix_cache_loaded_tokens == 0
    scheduler.update_connector_output(aggregator.aggregate([None, finished]))
    assert (seq.prefill_trace.external_start, seq.prefill_trace.external_end) == (local_tokens, 16)
    assert scheduler.schedule_metrics.external_prefix_cache_loaded_tokens == 16 - local_tokens
    # Repeated terminal progress must neither publish nor count a second load.
    scheduler.update_connector_output(finished)
    assert (seq.prefill_trace.external_start, seq.prefill_trace.external_end) == (local_tokens, 16)
    assert scheduler.schedule_metrics.external_prefix_cache_loaded_tokens == 16 - local_tokens
    assert seq.num_history_ids == seq.cached_tokens == 16
    assert scheduler.schedule_metrics.prefix_cache_hit_rate == pytest.approx(local_tokens / 21)
    assert seq.logical_state == load.state_slot
    assert seq.prefix_cache.recompute_overlap.fresh_block_range is None
    assert not seq.prefix_cache.restore.is_selected
    # There is no spare runtime capacity. Remote-ready admission must reuse D.
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.num_history_ids == 16
    trace = seq.prefill_trace
    record = trace.dispatch(seq, seq.num_history_ids, seq.num_token_ids, 1)
    trace.complete(*record[1:], now=2)
    trace.accept()
    assert trace.summary.local_cached_tokens == local_tokens
    assert trace.summary.external_cached_tokens == 16 - local_tokens
    assert trace.summary.computed_input_tokens == 5
    assert scheduler.block_trie.stats.num_query_tokens == 21
    assert scheduler.block_trie.stats.num_hit_tokens == local_tokens
    assert scheduler.schedule_metrics.external_prefix_cache_queries == metrics.external_prefix_cache_queries
    assert scheduler.schedule_metrics.external_prefix_cache_hits == metrics.external_prefix_cache_hits
    connector.client.lookup.assert_called_once()
    # Build the next forward's real copy plans: the earlier local checkpoint
    # must not overwrite the state that was just loaded at H.
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True)
    maker.spec_decoding = mtp
    maker.state_checkpoints = scheduler.state_checkpoints
    maker.scheduler = scheduler
    cache_inputs = maker._prepare_prefill_cache_inputs([seq], save_steps=(20,))
    assert cache_inputs is None or cache_inputs.state_restore_plan is None
    assert cache_inputs is None or cache_inputs.kv_restore_plan is None


@pytest.mark.parametrize(('no_drop', 'remote_hit'), [(False, 8), (True, 16)])
def test_hybrid_mtp_load_preserves_the_workers_reusable_state_boundary(make_scheduler, no_drop, remote_hit):
    scheduler, connector = make_scheduler(apc=False, mtp=True, no_drop=no_drop, remote_hit=remote_hit)
    seq = scheduler.add_session(1).add_sequence(torch.arange(25))
    output = scheduler.schedule(is_prefill=True)
    assert output.running == []
    load = connector.build_connector_meta(output).load_requests[0]
    assert load.remote_block_count == remote_hit // 4
    assert load.state_slot == seq.logical_state > 0
    assert connector.client.lookup.call_args.args[1] == (24 if no_drop else 20)
    assert connector.client.lookup.call_args.kwargs['recompute_blocks'] == (0 if no_drop else 1)

    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
    assert seq.num_history_ids == seq.cached_tokens == remote_hit
    assert scheduler.schedule_metrics.external_prefix_cache_hits == remote_hit
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.num_history_ids == remote_hit
    assert seq.logical_state == load.state_slot
    connector.client.lookup.assert_called_once()


@pytest.mark.parametrize('apc', [False, True])
@pytest.mark.parametrize('role', ['kv_consumer', 'kv_both'])
def test_hybrid_load_needs_no_checkpoint_or_save_slot(make_scheduler, apc, role):
    scheduler, connector = make_scheduler(apc=apc, role=role, state_budget=0)
    if apc:
        # The only runtime slot is borrowed by an unpinned checkpoint. Load
        # admission may evict it instead of retaining a fallback snapshot.
        _publish_local_checkpoint(scheduler, 6)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    output = scheduler.schedule(is_prefill=True)
    load = connector.build_connector_meta(output).load_requests[0]
    assert load.state_slot == 1
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.num_history_ids == seq.cached_tokens == 16
    local_tokens = 4 if apc else 0
    assert scheduler.block_trie.stats.num_query_tokens == (21 if apc else 0)
    assert scheduler.block_trie.stats.num_hit_tokens == local_tokens
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21 - local_tokens
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 16 - local_tokens


@pytest.mark.parametrize('fail_binding', [False, True])
def test_hybrid_load_reuses_existing_runtime_and_private_partial_block(make_scheduler, fail_binding):
    scheduler, connector = make_scheduler(state_budget=0)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    seq.kv_token_limit = 6
    scheduler.block_manager.allocate(seq)
    scheduler.state_manager.allocate(seq)
    seq.set_step(6)
    original_slot = seq.logical_state
    original_blocks = tuple(scheduler.block_manager.get_block_table(seq))
    if fail_binding:
        connector.update_state_after_alloc = Mock(side_effect=ValueError('invalid metadata'))
        with pytest.raises(ValueError, match='invalid metadata'):
            scheduler.schedule(is_prefill=True)
        assert tuple(scheduler.block_manager.get_block_table(seq)) == original_blocks
        assert seq.kv_token_limit == seq.num_history_ids == 6
    else:
        load = connector.build_connector_meta(scheduler.schedule(is_prefill=True)).load_requests[0]
        assert load.state_slot == original_slot
        assert load.block_ids[0] == original_blocks[1]
        assert len(load.block_ids) == 3
        scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
        assert scheduler.schedule(is_prefill=True).running == [seq]
        assert seq.num_history_ids == 16
        assert seq.cached_tokens == 10
        assert scheduler.block_trie.stats.num_query_tokens == 0
        assert scheduler.block_trie.stats.num_hit_tokens == 0
        assert scheduler.schedule_metrics.external_prefix_cache_queries == 17
        assert scheduler.schedule_metrics.external_prefix_cache_hits == 12
    assert seq.logical_state == original_slot
    assert scheduler.state_manager.get_num_runtime_states() == 1


@pytest.mark.parametrize('retain_checkpoint', [False, True])
def test_failed_hybrid_load_waits_for_all_ranks_then_rematches(make_scheduler, retain_checkpoint, monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.messages.TRACE_ENABLED', True)
    scheduler, connector = make_scheduler()
    checkpoint = _publish_local_checkpoint(scheduler, 6)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    load = connector.build_connector_meta(scheduler.schedule(is_prefill=True)).load_requests[0]
    original_blocks = seq.logical_blocks.get_real_blocks().copy()
    aggregator = KVConnectorOutputAggregator(world_size=2)
    first_rank = KVConnectorOutput(finished_receiving={seq.seq_id}, failed_receiving={seq.seq_id})
    scheduler.update_connector_output(aggregator.aggregate([first_rank, None]))
    assert scheduler.schedule_metrics.external_prefix_cache_load_failures == 0
    assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
    assert seq.logical_state == load.state_slot
    assert list(seq.logical_blocks.get_real_blocks()) == list(original_blocks)
    assert scheduler.schedule(is_prefill=True).running == []
    assert scheduler.state_manager.get_num_runtime_states() == 1
    if not retain_checkpoint:
        scheduler.block_trie.state_checkpoints.release_checkpoint(seq.prefix_cache.trie_cursor)
    assert checkpoint.pin_count == 0

    # A later successful rank must not erase the earlier failure.
    scheduler.update_connector_output(aggregator.aggregate([
        None, KVConnectorOutput(finished_receiving={seq.seq_id})]))
    assert scheduler.schedule_metrics.external_prefix_cache_load_failures == 1
    assert scheduler.schedule_metrics.external_prefix_cache_loaded_tokens == 0
    assert seq.status == MessageStatus.WAITING
    assert seq.num_history_ids == seq.cached_tokens == seq.num_blocks == 0
    assert seq.logical_state == -1
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.kv_load_coordinator.soft_reserved_blocks() == 0
    assert connector._next_save_block[seq.seq_id] == 0

    output = scheduler.schedule(is_prefill=True)
    assert output.running == [seq]
    assert seq.num_history_ids == (6 if retain_checkpoint else 0)
    assert seq.prefix_cache.restore.is_selected == retain_checkpoint
    trace = seq.prefill_trace
    record = trace.dispatch(seq, seq.num_history_ids, seq.num_token_ids, 1)
    trace.complete(*record[1:], now=2)
    trace.accept()
    assert trace.summary.external_cached_tokens == 0
    assert trace.summary.local_cached_tokens == (6 if retain_checkpoint else 0)
    assert connector.build_connector_meta(output) is None
    connector.client.lookup.assert_called_once()
    # Failed I/O does not undo an admitted lookup hit. The rematch is a new
    # admitted query, after hybrid rollback released the entire request state.
    assert scheduler.block_trie.stats.num_query_tokens == 42
    assert scheduler.block_trie.stats.num_hit_tokens == 4 + (6 if retain_checkpoint else 0)
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 17 + (15 if retain_checkpoint else 21)
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 12


@pytest.mark.parametrize('apc', [False, True])
def test_concurrent_hybrid_loads_isolate_mixed_rank_results_at_runtime_capacity(make_scheduler, apc):
    scheduler, connector = make_scheduler(
        apc=apc, role='kv_consumer', state_budget=0, max_batches=2, max_prefill_token_num=32)
    failed, successful = [scheduler.add_session(i + 1).add_sequence(torch.arange(21) + 100 * i)
                          for i in range(2)]
    output = scheduler.schedule(is_prefill=True)
    assert output.running == []
    loads = {load.request_id: load for load in connector.build_connector_meta(output).load_requests}
    failed_load, successful_load = loads[failed.seq_id], loads[successful.seq_id]
    assert failed_load.state_slot != successful_load.state_slot
    assert set(failed_load.block_ids).isdisjoint(successful_load.block_ids)
    assert scheduler.state_manager.get_num_runtime_states() == 2
    assert scheduler.state_manager.get_num_free_runtime() == 0
    successful_blocks = tuple(scheduler.block_manager.get_block_table(successful))

    aggregator = KVConnectorOutputAggregator(world_size=2)
    scheduler.update_connector_output(aggregator.aggregate([
        KVConnectorOutput(finished_receiving={failed.seq_id}, failed_receiving={failed.seq_id}), None]))
    assert failed.status == successful.status == MessageStatus.WAITING_FOR_REMOTE_KVS
    assert failed.logical_state == failed_load.state_slot
    assert successful.logical_state == successful_load.state_slot
    assert scheduler.state_manager.get_num_runtime_states() == 2

    scheduler.update_connector_output(aggregator.aggregate([
        KVConnectorOutput(finished_receiving={successful.seq_id}),
        KVConnectorOutput(finished_receiving={failed.seq_id, successful.seq_id})]))
    assert failed.logical_state == -1
    assert failed.num_history_ids == failed.cached_tokens == failed.num_blocks == 0
    assert successful.logical_state == successful_load.state_slot
    assert successful.num_history_ids == successful.cached_tokens == 16
    assert tuple(scheduler.block_manager.get_block_table(successful)) == successful_blocks
    assert scheduler.state_manager.get_num_runtime_states() == 1

    output = scheduler.schedule(is_prefill=True)
    assert successful in output.running
    if apc:
        # The failed load recomputes a non-final state-checkpoint chunk on its own.
        assert output.running == [successful]
        scheduler.activate_seqs(output.running)
        output = scheduler.schedule(is_prefill=True)
    assert failed in output.running
    assert failed.logical_state != successful.logical_state
    assert successful.logical_state == successful_load.state_slot
    assert successful.num_history_ids == 16
    assert tuple(scheduler.block_manager.get_block_table(successful))[:4] == successful_blocks
    assert connector.client.lookup.call_count == 2
    assert scheduler.block_trie.stats.num_query_tokens == (63 if apc else 0)
    assert scheduler.block_trie.stats.num_hit_tokens == 0
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 63
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 32


@pytest.mark.parametrize('apc', [False, True])
def test_hybrid_hit_rate_counts_admitted_lookups_without_recounting_load_completion(make_scheduler, apc):
    scheduler, connector = make_scheduler(apc=apc, remote_hit=0)
    missed = scheduler.add_session(1).add_sequence(torch.arange(21))
    assert scheduler.schedule(is_prefill=True).running == [missed]
    scheduler.end_session(1)
    assert scheduler.block_trie.stats.num_query_tokens == (21 if apc else 0)
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21

    seq = scheduler.add_session(2).add_sequence(torch.arange(21) + 100)
    connector.client.lookup.side_effect = [None, 16]
    # A pending lookup does not count; accepted hits count before load completion.
    assert scheduler.schedule(is_prefill=True).running == []
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21
    assert scheduler.schedule(is_prefill=True).running == []
    connector.build_connector_meta(KVConnectorStepInput())
    assert scheduler.block_trie.stats.num_query_tokens == (42 if apc else 0)
    assert scheduler.block_trie.stats.num_hit_tokens == 0
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 42
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 16

    completed = KVConnectorOutput(finished_receiving={seq.seq_id})
    scheduler.update_connector_output(completed)
    scheduler.update_connector_output(completed)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.cached_tokens == 16
    assert scheduler.block_trie.stats.num_query_tokens == (42 if apc else 0)
    assert scheduler.block_trie.stats.num_hit_tokens == 0
    assert scheduler.schedule_metrics.prefix_cache_hit_rate == 0
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 42
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 16
    assert scheduler.schedule_metrics.external_prefix_cache_hit_rate == pytest.approx(16 / 42)


@pytest.mark.parametrize('apc', [False, True])
@pytest.mark.parametrize('mtp', [False, True])
@pytest.mark.parametrize('initial_hit', [0, 16])
@pytest.mark.parametrize(('remote_hit', 'load_success'), [(0, True), (8, True), (16, True), (16, False)])
def test_hybrid_recompute_preserves_usage_without_recounting_hits(
        make_scheduler, apc, mtp, initial_hit, remote_hit, load_success):
    scheduler, connector = make_scheduler(
        apc=apc, mtp=mtp, remote_hit=initial_hit, num_gpu_blocks=6, state_budget=0)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    output = scheduler.schedule(is_prefill=True)
    if initial_hit:
        assert output.running == []
        connector.build_connector_meta(output)
        scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
        output = scheduler.schedule(is_prefill=True)
    assert output.running == [seq]
    assert seq.cached_tokens == initial_hit
    seq.set_step(min(seq.num_history_ids + 4, seq.input_end_pos))
    seq.state.evict()
    # Exercise real eviction with local caching disabled as well: the flag
    # must be set by paging, not supplied by the test.
    pressure = scheduler.add_session(2).add_sequence(torch.arange(24) + 100)
    assert scheduler.eviction_helper.try_make_capacity_for(pressure, [seq], 0)
    assert seq.prefix_cache.suppress_match_stats
    assert seq.cached_tokens == initial_hit
    scheduler.end_session(2)

    connector.client.lookup.return_value = remote_hit
    output = scheduler.schedule(is_prefill=True)
    if remote_hit:
        assert output.running == []
        connector.build_connector_meta(output)
        scheduler.update_connector_output(KVConnectorOutput(
            finished_receiving={seq.seq_id}, failed_receiving=set() if load_success else {seq.seq_id}))
        assert seq.num_history_ids == (remote_hit if load_success else 0)
        assert seq.cached_tokens == initial_hit
        assert scheduler.schedule(is_prefill=True).running == [seq]
    else:
        assert output.running == [seq]
    assert seq.cached_tokens == initial_hit
    assert not seq.prefix_cache.suppress_match_stats
    assert scheduler.block_trie.stats.num_query_tokens == (21 if apc else 0)
    assert scheduler.block_trie.stats.num_hit_tokens == 0
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21
    assert scheduler.schedule_metrics.external_prefix_cache_hits == initial_hit

    seq.state.stop()
    seq.update_token_ids(torch.tensor([22]))
    assert seq.cached_tokens == 0
    assert not seq.prefix_cache.suppress_match_stats


def test_hybrid_load_waits_for_pinned_local_restore_before_reusing_checkpoint_slot(make_scheduler):
    scheduler, connector = make_scheduler(
        role='kv_consumer', state_budget=0, max_batches=2, max_prefill_token_num=32)
    checkpoint = _publish_local_checkpoint(scheduler, 6)
    checkpoint_slot = checkpoint.slot
    local = scheduler.add_session(1).add_sequence(torch.arange(9))
    remote = scheduler.add_session(2).add_sequence(torch.arange(21) + 100)
    connector.client.lookup.side_effect = lambda request_id, *args, **kwargs: 0 if request_id == local.seq_id else 16

    output = scheduler.schedule(is_prefill=True)
    assert output.running == [local]
    assert local.num_history_ids == 6
    local_slot = local.logical_state
    assert local_slot != checkpoint_slot
    assert checkpoint.pin_count == 1
    assert scheduler.state_manager.get_num_free_runtime() == 0
    assert remote.status == MessageStatus.WAITING
    assert remote.logical_state == -1
    assert connector.build_connector_meta(output) is None
    copy_plan = scheduler.state_checkpoints.prepare_restore_batch([local])
    assert copy_plan.state_pairs == ((checkpoint_slot, local_slot),)
    assert copy_plan.kv_block_pairs == ((checkpoint.frozen_block_id, local.logical_blocks[1]),)

    # Dispatch releases the source pin. It does not prove GPU copy completion;
    # the worker's ready event fences reuse of this slot by the subsequent GET.
    scheduler.state_checkpoints.finish_forward_dispatch([local], has_save_plan=False)
    assert checkpoint.pin_count == 0
    output = scheduler.schedule(is_prefill=True)
    load = connector.build_connector_meta(output).load_requests[0]
    assert load.request_id == remote.seq_id
    assert load.state_slot == checkpoint_slot
    assert local.logical_state == local_slot
    assert scheduler.state_manager.get_num_runtime_states() == 2
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0

    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={remote.seq_id}))
    assert remote.num_history_ids == 16
    assert remote.logical_state == checkpoint_slot
    assert local.num_history_ids == 6
    assert local.logical_state == local_slot


@pytest.mark.parametrize('invalid_boundary', ['upper_bound', 'multimodal'])
def test_hybrid_coordinator_rejects_invalid_exact_boundary_without_allocating(make_scheduler, invalid_boundary):
    scheduler, connector = make_scheduler()
    multimodals = None
    if invalid_boundary == 'multimodal':
        multimodals = {'image': [MultiModalData(torch.tensor([1]), start=12, end=18)]}
    seq = scheduler.add_session(1).add_sequence(torch.arange(21), multimodals=multimodals)
    seq.kv_token_limit = 6
    scheduler.block_manager.allocate(seq)
    scheduler.state_manager.allocate(seq)
    seq.set_step(6)
    original_slot = seq.logical_state
    original_blocks = tuple(scheduler.block_manager.get_block_table(seq))
    free_blocks = scheduler.block_manager.get_num_free_gpu_blocks()
    remote_step = 24 if invalid_boundary == 'upper_bound' else 16
    # Bypass connector validation to exercise the coordinator's own guard.
    # Clipping H to 20 or 12 would mismatch the checkpoint state returned by GET.
    connector.get_num_new_matched_tokens = Mock(return_value=(remote_step - 6, True))
    connector.update_state_after_alloc = Mock()
    eviction_helper = Mock()
    admission = scheduler.kv_load_coordinator.try_load(
        seq, prealloc_size=0, evictable_seqs=[], eviction_helper=eviction_helper)
    assert admission is KVLoadAdmission.NO_LOAD
    eviction_helper.try_make_capacity_for.assert_not_called()
    connector.update_state_after_alloc.assert_not_called()
    assert seq.status == MessageStatus.WAITING
    assert seq.kv_token_limit == seq.num_history_ids == 6
    assert seq.logical_state == original_slot
    assert tuple(scheduler.block_manager.get_block_table(seq)) == original_blocks
    assert scheduler.block_manager.get_num_free_gpu_blocks() == free_blocks
    assert scheduler.state_manager.get_num_runtime_states() == 1
    assert scheduler.kv_load_coordinator.soft_reserved_blocks() == 0
    assert connector.build_connector_meta(KVConnectorStepInput()) is None


@pytest.mark.parametrize('cleanup', ['stop', 'end', 'drain'])
def test_cancelled_hybrid_load_retains_destinations_until_terminal(make_scheduler, cleanup):
    scheduler, connector = make_scheduler(state_budget=0)
    seq = scheduler.add_session(1).add_sequence(torch.arange(21))
    load = connector.build_connector_meta(scheduler.schedule(is_prefill=True)).load_requests[0]
    if cleanup == 'stop':
        scheduler.stop_session(1)
    else:
        scheduler.end_session(1)
    assert seq.logical_state == load.state_slot
    assert seq.num_blocks == 4
    if cleanup == 'drain':
        scheduler.finish_kv_transfers_after_worker_drain()
    else:
        scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
    assert seq.logical_state == -1
    assert seq.num_blocks == seq.num_history_ids == 0
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.kv_load_coordinator.soft_reserved_blocks() == 0
    assert (1 in scheduler.sessions) == (cleanup == 'stop')
    assert scheduler.block_trie.stats.num_query_tokens == 21
    assert scheduler.block_trie.stats.num_hit_tokens == 0
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 21
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 16
    assert scheduler.schedule_metrics.external_prefix_cache_loaded_tokens == 0
    assert scheduler.schedule_metrics.external_prefix_cache_load_failures == 0


@pytest.mark.parametrize('rejection', ['pending_lookup', 'capacity', 'metadata_binding'])
def test_rejected_hybrid_admission_releases_tentative_local_restore(make_scheduler, rejection):
    scheduler, connector = make_scheduler(num_gpu_blocks=5 if rejection == 'capacity' else 16)
    checkpoint = _publish_local_checkpoint(scheduler, 6)
    seq = scheduler.add_session(1).add_sequence(torch.arange(25))
    if rejection == 'pending_lookup':
        connector.client.lookup.return_value = None
    elif rejection == 'metadata_binding':
        connector.update_state_after_alloc = Mock(side_effect=ValueError('invalid metadata'))
    if rejection == 'metadata_binding':
        with pytest.raises(ValueError, match='invalid metadata'):
            scheduler.schedule(is_prefill=True)
    else:
        assert scheduler.schedule(is_prefill=True).running == []
    assert seq.status == MessageStatus.WAITING
    assert seq.num_history_ids == seq.num_blocks == seq.cached_tokens == 0
    assert seq.logical_state == -1
    assert checkpoint.pin_count == 0
    assert not seq.prefix_cache.restore.is_selected
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert connector.build_connector_meta(KVConnectorStepInput()) is None
    assert scheduler.schedule_metrics.external_prefix_cache_queries == 0
    assert scheduler.schedule_metrics.external_prefix_cache_hits == 0


@pytest.mark.parametrize('outcome', ['success', 'worker-failure', 'cancel', 'missing-r3'])
@pytest.mark.parametrize('routed_experts_start_len', [0, 8, 16, 21])
def test_remote_r3_publishes_only_after_all_ranks_and_returns_full_history(
        make_scheduler, outcome, routed_experts_start_len):
    import numpy as np

    from lmdeploy.pytorch.engine.engine_instance import EngineInstance
    from lmdeploy.pytorch.engine.request import ResponseType
    from lmdeploy.pytorch.messages import SamplingParam

    scheduler, connector = make_scheduler()
    connector._store_routes = True
    routes = np.arange(16 * 2 * 3, dtype=np.uint16).reshape(16, 2, 3)
    seq = scheduler.add_session(1).add_sequence(
        torch.arange(21), sampling_param=SamplingParam(return_routed_experts=True))
    output = scheduler.schedule(is_prefill=True)
    assert output.running == []
    connector.build_connector_meta(output)
    aggregator = KVConnectorOutputAggregator(world_size=2)
    first = KVConnectorOutput(finished_receiving={seq.seq_id},
                              routed_experts={} if outcome == 'missing-r3' else {seq.seq_id: routes},
                              failed_receiving={seq.seq_id} if outcome == 'worker-failure' else set())
    scheduler.update_connector_output(aggregator.aggregate([first, None]))
    assert len(seq.all_routed_experts) == 0
    if outcome == 'cancel':
        scheduler.end_session(1)
    scheduler.update_connector_output(aggregator.aggregate([
        None, KVConnectorOutput(finished_receiving={seq.seq_id})]))
    if outcome != 'success':
        assert len(seq.all_routed_experts) == 0
        assert seq.cached_tokens == 0
        if outcome != 'cancel':
            assert scheduler.schedule(is_prefill=True).running == [seq]
        return
    np.testing.assert_array_equal(seq.all_routed_experts.get_real(), routes)
    assert seq.num_history_ids == 16
    # Existing terminal EngineInstance path sees restored prefix + new forward.
    suffix = np.full((5, 2, 3), 7, dtype=np.uint16)
    seq.append_routed_experts(suffix)
    complete = np.concatenate((routes, suffix), axis=0)
    response = SimpleNamespace(type=ResponseType.FINISH, data={'routed_experts': seq.all_routed_experts.get_real()})
    result = asyncio.run(EngineInstance._get_extra_outputs(
        SimpleNamespace(_enable_transfer_obj_ref=False), response, 22, routed_experts_start_len))
    np.testing.assert_array_equal(result['routed_experts'], complete[routed_experts_start_len:])
    # Response cropping must not truncate the restored prefix used by later cache operations.
    np.testing.assert_array_equal(seq.all_routed_experts.get_real(), complete)


@pytest.fixture
def fa_r3_scheduler():
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.prefix_cache_state import MultimodalSpan
    config = CacheConfig(max_batches=1, block_size=4, num_cpu_blocks=0, num_gpu_blocks=16,
                         max_prefill_token_num=4, enable_prefix_caching=True,
                         kv_transfer_config=KVTransferConfig(
                             kv_connector='MooncakeStoreConnector', kv_role='kv_both',
                             kv_connector_extra_config={'store_routed_experts': True}))
    connector = MooncakeStoreScheduler(config)
    connector.client.lookup = Mock(return_value=16)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=64, max_request_output_len=16),
                          config, SequenceMeta(4, strategy=ARSequenceStrategy()), kv_connector=connector)
    seq = scheduler.add_session(1).add_sequence(
        torch.arange(25), sampling_param=SamplingParam(return_routed_experts=True))
    seq.prefix_cache.multimodal_spans = (
        MultimodalSpan(modality='image', content_hash='img', start=8, end=20),)
    try:
        yield scheduler, connector, seq
    finally:
        scheduler.end_session(1)
        scheduler.shutdown()


@pytest.mark.parametrize('local_step', [0, 6])
def test_r3_fa_multimodal_clamp_restores_exact_safe_prefix_and_advances(fa_r3_scheduler, local_step):
    import numpy as np
    scheduler, connector, seq = fa_r3_scheduler
    routes = np.arange(16 * 2 * 3, dtype=np.uint16).reshape(16, 2, 3)
    if local_step:
        seq.append_routed_experts(routes[:local_step])
        seq.kv_token_limit = local_step
        scheduler.block_manager.allocate(seq)
        scheduler.block_trie.allocate(seq)
        seq.set_step(local_step)
        seq.kv_token_limit = None
    assert scheduler.schedule(is_prefill=True).running == []
    metadata = connector.build_connector_meta(KVConnectorStepInput())
    assert metadata.load_requests[0].remote_block_count == 2
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id},
                                                        routed_experts={seq.seq_id: routes[local_step // 4 * 4:8]}))
    assert seq.num_history_ids == 8
    np.testing.assert_array_equal(seq.all_routed_experts.get_real(), routes[:8])
    assert scheduler.schedule(is_prefill=True).running == [seq]


@pytest.mark.parametrize('route_shape', [None, (8, 2), (7, 2, 3)], ids=['missing', 'wrong-rank', 'short'])
def test_r3_paging_rejection_marks_load_failed_and_recomputes(fa_r3_scheduler, monkeypatch, route_shape):
    import numpy as np

    monkeypatch.setattr('lmdeploy.pytorch.paging.kv_load_coordinator.TRACE_ENABLED', True)
    scheduler, connector, seq = fa_r3_scheduler
    assert scheduler.schedule(is_prefill=True).running == []
    connector.build_connector_meta(KVConnectorStepInput())
    # Simulate a corrupt/missing result after a valid plan and successful worker I/O.
    routes = {} if route_shape is None else {seq.seq_id: np.zeros(route_shape, dtype=np.uint16)}
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}, routed_experts=routes))
    assert seq.num_history_ids == len(seq.all_routed_experts) == 0
    assert connector._next_save_block.get(seq.seq_id, 0) == 0
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert connector.build_connector_meta(KVConnectorStepInput()) is None
    assert connector.client.lookup.call_count == 1
    load_events = [event.type for event in seq.engine_events if event.type.name.startswith('KV_LOAD_')]
    assert load_events == [EventType.KV_LOAD_STARTED, EventType.KV_LOAD_FAILED]
