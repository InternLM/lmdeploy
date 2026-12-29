# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.engine_loop import EngineLoop, EngineLoopConfig
from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
from lmdeploy.pytorch.kv_connector import KVConnectorOutput
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutputAggregator
from lmdeploy.pytorch.kv_connector.mooncake.store.scheduler import MooncakeStoreScheduler
from lmdeploy.pytorch.long_context import get_decode_save_step
from lmdeploy.pytorch.messages import InputEmbeddings, MessageStatus, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy


def _scheduler(local=True, store=False, *, speculative=True, alignment=128, interval=64,
               save_first=True, last_only=True, compact=False, num_gpu_blocks=32,
               state_budget=8, num_state_caches=16, store_last_only=False):
    cache = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=num_gpu_blocks,
                        num_state_caches=num_state_caches, states_shapes=[((2,), torch.float32)],
                        enable_prefix_caching=local, prefix_cache_state_budget=state_budget,
                        prefix_cache_token_lookahead=int(speculative), prefix_cache_block_aligned=True,
                        prefill_save_alignment=alignment, prefill_save_last_only=last_only,
                        prefix_cache_decode_save_first=save_first, prefix_cache_decode_state_interval=interval,
                        prefix_cache_decode_store_last_only=store_last_only, mooncake_state_save_slots=2,
                        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                           kv_role='kv_producer') if store else None)
    if compact:
        cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4 if speculative else 1)
    strategy = ARSpecSequenceStrategy() if speculative else ARSequenceStrategy()
    return Scheduler(SchedulerConfig(max_batches=2, max_session_len=4096), cache,
                     seq_meta=SequenceMeta(64, strategy=strategy),
                     kv_connector=MooncakeStoreScheduler(cache) if store else None)


def _full_compact_checkpoint_pool(store=False, *, complete=True):
    scheduler = _scheduler(store=store, compact=True, alignment=64, interval=1024,
                           last_only=False, num_gpu_blocks=128)
    owner = scheduler.state_manager
    count = owner.capacity.num_units - 1 - owner.capacity.bank_width
    seq = scheduler.add_session(0).add_sequence(list(range((count + 1) * 64 - 2)))
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    nodes = []
    for step in range(64, (count + 1) * 64, 64):
        assert scheduler.state_checkpoints.reserve_save(seq, step=step) > 0
        node = seq.prefix_cache.pending_save.node
        reference = node.state_checkpoint.state_reference
        access = owner.submit_prefill((bank,), checkpoints=(reference,))
        assert scheduler.state_checkpoints.publish_save(seq)
        if complete:
            owner.acknowledge(access.access_id)
        nodes.append(node)
    assert owner.get_num_free_optional() == 0
    seq._seq_meta.prefill_save_last_only = True
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    return scheduler, seq, nodes


@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('retained_reader', [False, True])
def test_compact_decode_reclaims_full_pool_and_next_request_hits(store, retained_reader):
    scheduler, seq, nodes = _full_compact_checkpoint_pool(store)
    owner = scheduler.state_manager
    reader = owner.retain(nodes[0].state_checkpoint.state_reference, 'request') if retained_reader else None
    access = owner.submit_decode((owner.bank_for(seq),))
    reserved = scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
    assert reserved is not None
    batch_id, plan = reserved
    step = seq.input_end_pos + 2
    assert plan[1].tolist() == [step]
    assert nodes[0].state_checkpoint is None
    if reader is not None:
        # Dropping the first trie reference cannot recycle a reader's unit.
        assert reader.unit_id in owner._units and reader.unit_id != plan[3].item()
        assert nodes[1].state_checkpoint is None
    owner.acknowledge(access.access_id)
    seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
    scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
    assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == step
    if store:
        saved = scheduler.build_connector_meta([]).save_requests[0]
        assert saved.state.boundary_tokens == step
        assert saved.state.unit_id == plan[3].item()
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={saved.save_id}))
        assert owner._store_refs == 0 and not scheduler.kv_save_coordinator.has_pending()
    repeat = scheduler.add_session(1).add_sequence(seq.history_cache[:seq.num_valid_ids].tolist() + [99])
    scheduler.block_trie.match(repeat)
    assert repeat.num_history_ids == step
    if reader is not None:
        owner.release_reference(reader)
        assert reader.unit_id not in owner._units


def test_compact_decode_pressure_preserves_previous_checkpoint_until_accepted():
    scheduler, seq, _ = _full_compact_checkpoint_pool()
    owner = scheduler.state_manager
    checkpoints = scheduler.state_checkpoints
    # Establish an accepted decode checkpoint before applying replacement pressure.
    assert checkpoints.evict(1) == 1
    access = owner.submit_decode((owner.bank_for(seq),))
    batch_id, _ = scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
    owner.acknowledge(access.access_id)
    seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
    scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
    old_node = seq.prefix_cache.decode_checkpoint_node
    old = old_node.state_checkpoint
    old.last_access_time = 0  # The previous checkpoint would otherwise be the LRU victim.
    others = [node for node in scheduler.block_trie._checkpoint_index.unique_nodes() if node is not old_node]
    for node in others:
        node.state_checkpoint.pin_count += 1
    seq.update_token_ids([51] * 1022, draft_token_ids=[52, 53, 54], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    access = owner.submit_decode((owner.bank_for(seq),))
    assert scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id) is None
    assert old_node.state_checkpoint is old and old.state_reference.active
    assert owner.get_num_free_optional() == 0 and not scheduler.decode_checkpoints._batches
    # One unrelated checkpoint becomes evictable; the previous decode value must survive a rejected copy.
    others[0].state_checkpoint.pin_count -= 1
    reserved = scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
    assert reserved is not None
    batch_id, plan = reserved
    assert plan[1].tolist() == [old.step + 1024]
    assert others[0].state_checkpoint is None and old_node.state_checkpoint is old
    owner.acknowledge(access.access_id)
    scheduler.decode_checkpoints.finish(batch_id, torch.tensor([False]))
    assert old_node.state_checkpoint is old and old.state_reference.active
    assert seq.prefix_cache.last_decode_save_step == old.step
    assert plan[3].item() not in owner._units and owner.get_num_free_optional() == 1
    for node in others[1:]:
        node.state_checkpoint.pin_count -= 1


def test_compact_decode_pressure_waits_for_checkpoint_producer_completion():
    scheduler, seq, nodes = _full_compact_checkpoint_pool(complete=False)
    owner = scheduler.state_manager
    access = owner.submit_decode((owner.bank_for(seq),))
    assert scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id) is None
    assert all(node.state_checkpoint is not None for node in nodes)
    owner.acknowledge(nodes[0].state_checkpoint.state_reference.pending_producer.access_id)
    reserved = scheduler.decode_checkpoints.prepare(
        [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
    assert reserved is not None
    batch_id, plan = reserved
    assert nodes[0].state_checkpoint is None
    assert all(node.state_checkpoint.state_reference.producing for node in nodes[1:])
    owner.acknowledge(access.access_id)
    scheduler.decode_checkpoints.finish(batch_id, torch.tensor([False]))
    assert plan[3].item() not in owner._units
    for node in nodes[1:]:
        owner.acknowledge(node.state_checkpoint.state_reference.pending_producer.access_id)


@pytest.mark.parametrize(('local', 'store'), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('last_only', [False, True])
def test_compact_mtp_prefetch_saves_first_then_relative_interval(local, store, last_only):
    scheduler = _scheduler(local, store, compact=True, alignment=64, interval=1024, last_only=last_only)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    for step in (192, 1216):
        seq.update_token_ids([51] * (step - 2 - seq.num_history_ids),
                             draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        pending = []
        for _ in range(2):
            access = owner.submit_decode((bank,))
            batch_id, plan = scheduler.decode_checkpoints.prepare(
                [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
            assert plan[1].tolist() == [step]  # Local and Store share one frozen compact unit.
            assert plan[3].item() not in bank.unit_ids
            pending.append((access, batch_id, plan))
        assert pending[0][2][3].item() != pending[1][2][3].item()
        for (access, batch_id, plan), copied, tokens in zip(pending, (False, True), ([51], [52, 53])):
            owner.acknowledge(access.access_id)
            seq.update_token_ids(tokens, draft_token_ids=[54, 55, 56], mode=UpdateTokenMode.DECODE)
            scheduler.decode_checkpoints.finish(batch_id, torch.tensor([copied]))
        if local:
            assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == step
        if store:
            saved = scheduler.build_connector_meta([]).save_requests[0]
            assert saved.state.boundary_tokens == step
            assert saved.state.unit_id == plan[3].item()
            assert seq.prefix_cache.last_decode_save_step == (step if local else step - 1024 if step > 192 else -1)
            scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={saved.save_id}))
        assert seq.prefix_cache.last_decode_save_step == step
        assert get_decode_save_step(seq, step + 1, step + 1023) is None
    for changed in (False, True):
        tokens = seq.history_cache[:seq.num_valid_ids].tolist()
        tokens[1216] += int(changed)
        repeat = scheduler.add_session(1 + int(changed)).add_sequence(tokens + [99])
        if local:
            scheduler.block_trie.match(repeat)
            assert repeat.num_history_ids == (0 if changed else 1216)
        if store:
            hashes = scheduler.kv_connector._get_request_block_hashes(repeat, repeat.seq_id, 1216, 64)
            assert (hashes[-1] == saved.block_hashes[-1]) is not changed


@pytest.mark.parametrize('store_last_only', [False, True])
@pytest.mark.parametrize('stopped', [False, True])
def test_deferred_decode_prefers_evicting_finished_turns_without_blocking_admission(store_last_only, stopped):
    scheduler = _scheduler(store=True, compact=True, alignment=64, store_last_only=store_last_only)
    nodes = []
    for idx in (0, 1):
        seq = scheduler.add_session(idx).add_sequence([idx] * 190)
        nodes.append(_publish_decode_snapshot(scheduler, seq))
        seq.activate()
        scheduler.activate_seqs([seq])
        if not store_last_only:
            (save,) = scheduler.build_connector_meta([]).save_requests
            scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        if idx == 1 or stopped:
            seq.finish()
    assert scheduler.state_checkpoints.evict(1) == 1
    assert (nodes[0].state_checkpoint is not None) == (store_last_only and not stopped)
    assert scheduler.state_checkpoints.evict(1) == 1
    scheduler.shutdown()


@pytest.mark.parametrize('evicted', [False, True])
def test_decode_store_last_only_ends_at_checkpoint(evicted):
    scheduler = _scheduler(store=True, compact=True, alignment=64, interval=1024,
                           store_last_only=True, num_gpu_blocks=96)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    owner = scheduler.state_manager
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    coordinator = scheduler.decode_checkpoints
    for step in (192, 1216, 2240):
        seq.update_token_ids([51] * (step - 2 - seq.num_history_ids),
                             draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        access = owner.submit_decode((bank,))
        batch_id, plan = coordinator.prepare([seq], None, SimpleNamespace(max_q_seqlen=4),
                                              access_id=access.access_id)
        assert plan[1].tolist() == [step]
        owner.acknowledge(access.access_id)
        seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
        coordinator.finish(batch_id, torch.tensor([True]))
        checkpoint = seq.prefix_cache.decode_checkpoint_node.state_checkpoint
        assert checkpoint.step == step
        assert scheduler.build_connector_meta([]) is None
        assert not scheduler.kv_save_coordinator.has_pending()

    if evicted:
        assert scheduler.state_checkpoints.evict(1) == 1
    # Stop within the last speculative batch. Exclude the uncomputed sampled
    # token and rejected drafts even if they would round up to another block.
    seq.update_token_ids([51] * 258, draft_token_ids=[53, 54, 55], stop_pos=254, mode=UpdateTokenMode.DECODE)
    assert seq.num_history_ids == 2495
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    coordinator.save_last(seq)
    coordinator.save_last(seq)
    assert scheduler.kv_save_coordinator.has_pending() == (not evicted)
    scheduler.end_session(0)
    metadata = scheduler.build_connector_meta([])
    if evicted:
        assert metadata is None
        return
    (save,) = metadata.save_requests
    # This test never submitted a prefill save. Include both prompt blocks.
    assert len(save.block_ids) == len(save.logical_block_ids) == len(save.block_hashes) == 35
    assert save.start_block == 0
    assert metadata.get_state_save_copies() == ()
    assert save.state.boundary_tokens == 2240
    assert save.state.unit_id == checkpoint.slot
    assert save.state.boundary_hash == save.block_hashes[-1]
    assert owner._store_refs == 1
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert not scheduler.kv_save_coordinator.has_pending()
    assert owner._store_refs == 0


def test_decode_store_last_only_short_output_without_state():
    scheduler = _scheduler(store=True, compact=True, alignment=1024, interval=0, store_last_only=True)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq)
    scheduler.decode_checkpoints.save_last(seq)
    assert scheduler.build_connector_meta([]) is None
    assert not seq.prefix_cache.decode_store_save_pending and seq.prefix_cache.last_decode_save_step == -1


@pytest.mark.parametrize('cancel', ['new_turn', 'end', 'drain'])
def test_compact_decode_snapshot_survives_cancel_until_forward_completion(cancel):
    scheduler = _scheduler(store=True, compact=True, alignment=64)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    owner.allocate(seq)
    scheduler.block_manager.allocate(seq)
    access = owner.submit_prefill((owner.bank_for(seq),))
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None, access_id=access.access_id)
    unit = int(plan[3].item())
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    if cancel == 'new_turn':
        seq.update_token_ids([99], mode=UpdateTokenMode.INPUTS)
    else:
        scheduler.end_session(0)
    assert unit in owner._units
    if cancel == 'drain':
        scheduler.finish_kv_transfers_after_worker_drain()
    else:
        owner.acknowledge(access.access_id)
        scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
    assert unit not in owner._units
    assert seq.prefix_cache.last_decode_save_step == -1
    assert not scheduler.kv_save_coordinator.has_pending()


def test_compact_store_failure_retries_discoverable_boundary_after_all_ranks():
    scheduler = _scheduler(local=False, store=True, compact=True, alignment=256, interval=1024)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(254)))
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    ranks = KVConnectorOutputAggregator(2)
    for step, failed in ((256, True), (512, False)):
        seq.update_token_ids([51] * (step - 2 - seq.num_history_ids),
                             draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        access = owner.submit_decode((bank,))
        batch_id, plan = scheduler.decode_checkpoints.prepare(
            [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
        assert plan[1].item() == step
        owner.acknowledge(access.access_id)
        seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
        scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
        saved = scheduler.build_connector_meta([]).save_requests[0]
        assert saved.start_block == 0
        scheduler.update_connector_output(ranks.aggregate([
            KVConnectorOutput(completed_save_ids={saved.save_id}, failed_save_ids={saved.save_id} if failed else set()),
            None]))
        assert owner._store_refs == 1 and seq.prefix_cache.last_decode_save_step == -1
        scheduler.update_connector_output(ranks.aggregate([
            None, KVConnectorOutput(completed_save_ids={saved.save_id})]))
        assert owner._store_refs == 0
        assert seq.prefix_cache.last_decode_save_step == (-1 if failed else 512)
    assert get_decode_save_step(seq, 1534, 1538) == 1536


def _store_save(scheduler, seq, step):
    scheduler.block_manager.allocate(seq)
    metadata = scheduler.build_connector_meta(
        [seq], connector_token_lens=(step,), connector_state_ids=(int(seq.logical_state),),
        is_decode_checkpoint=True)
    return metadata.save_requests[0]


@pytest.mark.parametrize(('save_first', 'interval', 'first', 'second'), [
    (False, 0, None, None),
    (True, 0, 256, None),
    (True, 64, 256, 320),
    (False, 64, 192, 256),
])
def test_decode_policy_modes(save_first, interval, first, second):
    scheduler = _scheduler(save_first=save_first, interval=interval)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    assert get_decode_save_step(seq, 190, 258) == first
    assert seq.prefix_cache.last_decode_save_step == -1
    if first is not None:
        assert get_decode_save_step(seq, first - 2, first - 1) is None
        assert get_decode_save_step(seq, first - 2, first + 2) == first
        seq.prefix_cache.last_decode_save_step = first
    start = first if first is not None else 256
    assert get_decode_save_step(seq, start + 1, start + 64) == second


def test_decode_retry_boundaries_remain_discoverable_by_store():
    scheduler = _scheduler(alignment=256, interval=1024)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    assert get_decode_save_step(seq, 254, 258) == 256
    assert seq.prefix_cache.last_decode_save_step == -1
    # The first copy failed and its state has since been overwritten.
    assert get_decode_save_step(seq, 318, 322) is None
    first_retry = get_decode_save_step(seq, 510, 514)
    assert first_retry == 512
    seq.prefix_cache.last_decode_save_step = first_retry
    assert get_decode_save_step(seq, 1534, 1538) == 1536
    # A later failed copy must not retry at 1600: Store probes multiples of 256.
    assert get_decode_save_step(seq, 1598, 1602) is None
    retry = get_decode_save_step(seq, 1790, 1794)
    assert retry == 1792
    assert retry % scheduler.cache_config.state_lookup_alignment == 0
    seq.prefix_cache.last_decode_save_step = retry
    assert get_decode_save_step(seq, 2814, 2818) == 2816


@pytest.mark.parametrize('speculative', [False, True])
def test_decode_save_position_resets_only_for_new_input_turn(speculative):
    scheduler = _scheduler(speculative=speculative, alignment=256, interval=1024)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    # An aligned prompt can supply the first checkpoint after acceptance.
    assert get_decode_save_step(seq, 256, 256) == 256
    seq.update_token_ids([7], draft_token_ids=[8, 9], mode=UpdateTokenMode.PREFILL)
    seq.prefix_cache.last_decode_save_step = 256
    seq.update_token_ids([8], draft_token_ids=[], stop_pos=0, mode=UpdateTokenMode.DECODE)
    seq.set_step(128)  # Recompute within this turn preserves the successful save.
    assert seq.input_end_pos == seq.prefix_cache.last_decode_save_step == 256
    seq.update_token_ids([11] * 100, mode=UpdateTokenMode.INPUTS)
    assert seq.input_end_pos == 358
    assert seq.prefix_cache.last_decode_save_step == -1
    assert get_decode_save_step(seq, 510, 514) == 512


@pytest.mark.parametrize(('local', 'store'), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('last_only', [False, True])
def test_prefetched_mtp_checkpoints_use_accepted_tokens_and_frozen_slots(local, store, last_only):
    scheduler = _scheduler(local, store, last_only=last_only)
    seq = scheduler.add_session(0).add_sequence(list(range(254)))
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    coordinator = scheduler.decode_checkpoints
    # Both dispatches see the same stale CPU progress. The worker decides
    # independently, using each forward's actual history and accepted output.
    first_id, first_plan = coordinator.prepare([seq], None, SimpleNamespace(max_q_seqlen=4))
    second_id, second_plan = coordinator.prepare([seq], None, SimpleNamespace(max_q_seqlen=4))
    assert first_plan[1].tolist() == second_plan[1].tolist() == [256] * (int(local) + int(store))
    assert set(first_plan[3].tolist()).isdisjoint(second_plan[3].tolist())
    for batch_id, plan, copied, tokens in (
        (first_id, first_plan, False, [51, -1, -1, -1]),
        (second_id, second_plan, True, [52, 53, -1, -1]),
    ):
        # Worker acceptance is an input to scheduler publication. The actual
        # device predicate is covered by the CUDA operator tests.
        mask = torch.full((plan.size(1),), copied, dtype=torch.bool)
        seq.update_token_ids(tokens, draft_token_ids=[54, 55, 56], mode=UpdateTokenMode.DECODE)
        coordinator.finish(batch_id, mask)
    assert seq.num_history_ids == 257
    if local:
        assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == 256
    if store:
        # Accepted token identity is attached now; the frozen slot is sent on
        # the next normal/polling step without recopying the live runtime state.
        metadata = scheduler.build_connector_meta([])
        saved = metadata.save_requests[0]
        assert saved.state.boundary_tokens == 256
        assert saved.state.source_slot == saved.state.snapshot_slot
        assert metadata.get_state_save_copies() == ()
        assert scheduler.cache_config.state_lookup_alignment == 64
        assert seq.prefix_cache.last_decode_save_step == (256 if local else -1)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={saved.save_id}))
        assert not scheduler.kv_save_coordinator.has_pending()
    assert seq.prefix_cache.last_decode_save_step == 256

    for changed in (False, True):
        tokens = seq.history_cache[:seq.num_valid_ids].tolist()
        tokens[256] += int(changed)
        repeat = scheduler.add_session(1 + int(changed)).add_sequence(tokens + [99])
        if local:
            scheduler.block_trie.match(repeat)
            assert repeat.num_history_ids == (0 if changed else 256)
        if store:
            hashes = scheduler.kv_connector._get_request_block_hashes(repeat, repeat.seq_id, 256, 64)
            assert (hashes[-1] == saved.block_hashes[-1]) is not changed


def test_mtp_decode_saves_first_64_boundary_then_every_1024_tokens():
    scheduler = _scheduler(store=True, alignment=64, interval=1024)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    for step in (192, 1216):
        # Fast-forward accepted progress to the next verification window.
        seq.update_token_ids([51] * (step - 2 - seq.num_history_ids),
                             draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        batch_id, plan = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=4))
        assert plan[1].tolist() == [step, step]
        mask = torch.ones(plan.size(1), dtype=torch.bool)
        seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
        scheduler.decode_checkpoints.finish(batch_id, mask)
        assert seq.prefix_cache.last_decode_save_step == step
        save = scheduler.build_connector_meta([]).save_requests[0]
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        assert get_decode_save_step(seq, step + 1, step + 1023) is None
        assert get_decode_save_step(seq, step + 1024, step + 1024) == step + 1024
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 1
    assert scheduler.kv_connector._state_slots.get_num_free() == 2


@pytest.mark.parametrize('interval', [0, 1024])
def test_store_decode_save_waits_for_all_ranks_and_retries_failure(interval):
    scheduler = _scheduler(local=False, store=True, alignment=256, interval=interval)
    store = scheduler.kv_connector
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    first = _store_save(scheduler, seq, 256)
    assert seq.prefix_cache.last_decode_save_step == -1
    assert get_decode_save_step(seq, 510, 514) is None  # No extra copies while Store is pending.

    ranks = KVConnectorOutputAggregator(2)
    scheduler.update_connector_output(ranks.aggregate([
        KVConnectorOutput(completed_save_ids={first.save_id}, failed_save_ids={first.save_id}), None]))
    assert store._state_slots.get_num_free() == 1
    assert scheduler.kv_save_coordinator.has_pending()
    scheduler.update_connector_output(ranks.aggregate([
        None, KVConnectorOutput(completed_save_ids={first.save_id})]))
    assert store._state_slots.get_num_free() == 2
    assert not scheduler.kv_save_coordinator.has_pending()
    assert not seq.prefix_cache.decode_store_save_pending
    assert seq.prefix_cache.last_decode_save_step == -1
    assert get_decode_save_step(seq, 510, 514) == 512

    seq.update_token_ids([51] * 256, draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    retry = _store_save(scheduler, seq, 512)
    assert retry.start_block == 0  # Repair the failed FA prefix as well as saving the new state.
    scheduler.update_connector_output(ranks.aggregate([
        KVConnectorOutput(completed_save_ids={retry.save_id}),
        KVConnectorOutput(completed_save_ids={retry.save_id})]))
    assert seq.prefix_cache.last_decode_save_step == 512
    assert get_decode_save_step(seq, 1534, 1538) == (1536 if interval else None)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={retry.save_id}))
    assert store._state_slots.get_num_free() == 2
    assert not scheduler.kv_save_coordinator.has_pending()


@pytest.mark.parametrize('status', ['pending', 'confirmed', 'failed'])
def test_final_decode_save_never_retags_prefill(status):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, prefill_last_only=True)
    scheduler = maker.scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=status == 'confirmed')
    assert not seq.prefix_cache.decode_store_save_pending
    _advance_to_checkpoint(scheduler, seq, 192)
    if status == 'failed':
        scheduler.update_connector_output(KVConnectorOutput(
            completed_save_ids={prefill.save_id}, failed_save_ids={prefill.save_id}))
    (save,) = _finish_decode(scheduler, seq)
    assert save.start_block == (0 if status == 'failed' else 2)
    assert save.start_block + len(save.block_ids) == 3 and save.state.boundary_tokens == 192
    if status == 'pending':
        scheduler.update_connector_output(KVConnectorOutput(
            completed_save_ids={prefill.save_id}, failed_save_ids={prefill.save_id}))
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert not scheduler.kv_save_coordinator.has_pending()
    assert not seq.prefix_cache.decode_store_save_pending
    _finish_store_maker(maker)


def test_decode_store_save_covers_unconfirmed_prefill_waves():
    scheduler = _scheduler(local=False, store=True, alignment=256, interval=1024)
    seq = scheduler.add_session(0).add_sequence(list(range(512)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    prefill = scheduler.build_connector_meta(
        [seq], connector_token_lens=(256,), connector_state_ids=(int(seq.logical_state),)).save_requests[0]
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    decode = _store_save(scheduler, seq, 512)
    assert decode.start_block == prefill.start_block == 0
    assert len(decode.block_ids) == 8
    scheduler.update_connector_output(KVConnectorOutput(
        completed_save_ids={prefill.save_id}, failed_save_ids={prefill.save_id}))
    assert seq.prefix_cache.last_decode_save_step == -1
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={decode.save_id}))
    assert seq.prefix_cache.last_decode_save_step == 512
    assert get_decode_save_step(seq, 1534, 1538) == 1536
    assert not scheduler.kv_save_coordinator.has_pending()


@pytest.mark.parametrize('local', [False, True])
def test_aligned_prefill_publication_counts_as_the_first_checkpoint(local):
    scheduler = _scheduler(local=local, store=True, speculative=False, alignment=256,
                           interval=1024, last_only=False)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    scheduler.state_checkpoints.reserve_prefill_save_batch([seq], (256,))
    save = scheduler.build_connector_meta(
        [seq], connector_token_lens=(256,), connector_state_ids=(int(seq.logical_state),)).save_requests[0]
    scheduler.state_checkpoints.publish_saves([seq])
    assert seq.prefix_cache.last_decode_save_step == (256 if local else -1)
    assert get_decode_save_step(seq, 256, 256) is None
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert seq.prefix_cache.last_decode_save_step == 256
    assert get_decode_save_step(seq, 1278, 1282) == 1280


def test_late_store_completion_preserves_new_turn_and_newer_local_checkpoint():
    scheduler = _scheduler(store=True)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    first = _store_save(scheduler, seq, 256)
    # Local saves can continue while Store is pending.
    seq.prefix_cache.last_decode_save_step = 256
    assert get_decode_save_step(seq, 318, 322) == 320
    seq.update_token_ids([99], mode=UpdateTokenMode.INPUTS)
    seq.set_step(seq.num_history_ids)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([51] * 254, draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    second = _store_save(scheduler, seq, 512)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={first.save_id}))
    assert seq.prefix_cache.decode_store_save_pending
    assert seq.prefix_cache.last_decode_save_step == -1
    seq.prefix_cache.last_decode_save_step = 640  # A later local publication won the race.
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={second.save_id}))
    assert not seq.prefix_cache.decode_store_save_pending
    assert seq.prefix_cache.last_decode_save_step == 640


@pytest.mark.parametrize('drain', [False, True])
def test_ended_decode_store_save_releases_leases_without_recreating_progress(drain):
    scheduler = _scheduler(local=False, store=True)
    store = scheduler.kv_connector
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    save = _store_save(scheduler, seq, 256)
    scheduler.end_session(0)
    assert scheduler.kv_save_coordinator.has_pending()
    assert store._state_slots.get_num_free() == 1
    if drain:
        scheduler.finish_kv_transfers_after_worker_drain()
    else:
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert store._state_slots.get_num_free() == 2
    assert not scheduler.kv_save_coordinator.has_pending()
    assert seq.seq_id not in store._next_save_block
    assert seq.prefix_cache.last_decode_save_step == -1
    assert not seq.prefix_cache.decode_store_save_pending


@pytest.mark.parametrize('speculative', [False, True])
def test_first_checkpoint_can_use_final_prefill_but_not_an_intermediate_chunk(speculative):
    scheduler = _scheduler(speculative=speculative)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.block_manager.allocate(seq, prealloc_size=4)
    scheduler.state_manager.allocate(seq)
    coordinator = scheduler.decode_checkpoints
    inputs = SimpleNamespace(is_dummy=False, is_chunk=True, is_last_chunk=False, is_decoding=False)
    assert coordinator.prepare([seq], inputs, None) is None
    inputs.is_last_chunk = True
    batch_id, plan = coordinator.prepare([seq], inputs, None)
    mask = torch.ones(plan.size(1), dtype=torch.bool)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    coordinator.finish(batch_id, mask)
    assert seq.prefix_cache.last_decode_save_step == 256
    inputs.is_dummy = True
    assert coordinator.prepare([seq], inputs, None) is None


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize(('local', 'store'), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('end', [270, 320])
def test_recomputed_prefill_saves_only_its_retained_final_state(compact, speculative, local, store, end):
    scheduler = _scheduler(local, store, compact=compact, speculative=speculative, alignment=64)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    # The first save was missed. Preemption later replays accepted generated
    # tokens as well as the prompt, but must preserve the original turn end.
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([51] * (end - 257), draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    seq.set_step(128)
    assert seq.input_end_pos == 256 and seq.num_all_ids == end
    owner = scheduler.state_manager
    owner.allocate(seq)
    scheduler.block_manager.allocate(seq)
    access = owner.submit_prefill((owner.bank_for(seq),)) if compact else None
    reserved = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None,
        access_id=access.access_id if access is not None else None)
    if access is not None:
        owner.acknowledge(access.access_id)
    seq.update_token_ids([52], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    if end == 270:
        assert reserved is None
        assert seq.prefix_cache.last_decode_save_step == -1
        assert seq.prefix_cache.decode_checkpoint_node is None
        assert not scheduler.kv_save_coordinator.has_pending()
    else:
        batch_id, plan = reserved
        assert plan[1].tolist() == [end] * plan.size(1)
        scheduler.decode_checkpoints.finish(batch_id, torch.ones(plan.size(1), dtype=torch.bool))
        if local:
            assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == end
        if store:
            saved = scheduler.build_connector_meta([]).save_requests[0]
            assert saved.state.boundary_tokens == end
            scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={saved.save_id}))
        assert seq.prefix_cache.last_decode_save_step == end
    scheduler.shutdown()


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('prefill', [False, True])
def test_embedding_inputs_skip_store_decode_snapshot(compact, local, prefill):
    scheduler = _scheduler(local, store=True, compact=compact, alignment=64)
    seq = scheduler.add_session(0).add_sequence(
        list(range(256 if prefill else 254)),
        input_embeddings=[InputEmbeddings(torch.zeros(1, 1).numpy(), 0, 1)])
    owner = scheduler.state_manager
    owner.allocate(seq)
    if prefill:
        inputs, delta = SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None
        access = owner.submit_prefill((owner.bank_for(seq),)) if compact else None
    else:
        seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
        inputs, delta = None, SimpleNamespace(max_q_seqlen=4)
        if compact:
            assert owner.promote_to_decode(owner.bank_for(seq))
        access = owner.submit_decode((owner.bank_for(seq),)) if compact else None
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    reserved = scheduler.decode_checkpoints.prepare(
        [seq], inputs, delta, access_id=access.access_id if access is not None else None)
    if access is not None:
        owner.acknowledge(access.access_id)
    seq.update_token_ids([51] if prefill else [51, 52], draft_token_ids=[53, 54, 55],
                         mode=UpdateTokenMode.PREFILL if prefill else UpdateTokenMode.DECODE)
    if local:
        batch_id, plan = reserved
        assert plan.size(1) == 1
        scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
        assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == 256
    else:
        assert reserved is None
    assert not scheduler.kv_connector._ready_decode_saves
    assert not scheduler.kv_save_coordinator.has_pending()
    assert not seq.prefix_cache.decode_store_save_pending
    if compact:
        assert owner._store_refs == 0
    else:
        assert scheduler.kv_connector._state_slots.get_num_free() == 2
    scheduler.shutdown()


@pytest.mark.parametrize(('speculative', 'save_first'), [(False, True), (True, True), (True, False)])
def test_compact_decode_borrows_idle_capacity_with_default_budget(speculative, save_first):
    scheduler = _scheduler(compact=True, speculative=speculative, save_first=save_first,
                           alignment=64, interval=64, state_budget=0, num_state_caches=None)
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    owner = scheduler.state_manager
    assert owner.capacity.checkpoint_budget == 0
    assert owner.capacity.request_slots == scheduler.cache_config.max_batches + 2
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    draft = [51, 52, 53] if speculative else []
    seq.update_token_ids([50], draft_token_ids=draft, mode=UpdateTokenMode.PREFILL)
    for step in (192, 256):
        seq.update_token_ids([51] * (step - 1 - seq.num_history_ids), draft_token_ids=draft,
                             mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        assert owner.get_num_free_optional() > 0
        access = owner.submit_decode((bank,))
        batch_id, plan = scheduler.decode_checkpoints.prepare(
            [seq], None, SimpleNamespace(max_q_seqlen=1 + len(draft)), access_id=access.access_id)
        assert plan[1].tolist() == [step]
        owner.acknowledge(access.access_id)
        seq.update_token_ids([52], draft_token_ids=draft, mode=UpdateTokenMode.DECODE)
        scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
        assert seq.prefix_cache.last_decode_save_step == step
        assert seq.prefix_cache.decode_checkpoint_node.state_checkpoint.step == step
    repeat = scheduler.add_session(1).add_sequence(seq.history_cache[:seq.num_valid_ids].tolist() + [99])
    scheduler.block_trie.match(repeat)
    assert repeat.num_history_ids == 256
    scheduler.shutdown()


def test_first_checkpoint_retries_after_state_capacity_recovers():
    scheduler = _scheduler(alignment=64, interval=1024)
    states = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    states.allocate(seq)
    scheduler.block_manager.allocate(seq)
    held = [states.allocate_checkpoint_state() for _ in range(states.get_num_free_checkpoint())]
    assert scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None) is None
    assert seq.prefix_cache.last_decode_save_step == -1
    states.free_checkpoint_state(held.pop())
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([51] * 62, draft_token_ids=[52, 53, 54], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=4)
    batch_id, plan = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=4))
    assert plan[1].tolist() == [320]
    seq.update_token_ids([52, 53], draft_token_ids=[54, 55, 56], mode=UpdateTokenMode.DECODE)
    scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
    assert seq.prefix_cache.last_decode_save_step == 320
    assert get_decode_save_step(seq, 1343, 1345) == 1344
    for slot in held:
        states.free_checkpoint_state(slot)
    assert states.get_num_allocated_checkpoint_states() == 1


def test_queued_checkpoint_does_not_advance_a_new_input_turn():
    scheduler = _scheduler(store=True)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([99], mode=UpdateTokenMode.INPUTS)
    scheduler.decode_checkpoints.finish(batch_id, torch.ones(plan.size(1), dtype=torch.bool))
    assert seq.prefix_cache.decode_checkpoint_node is None
    assert seq.prefix_cache.last_decode_save_step == -1
    assert get_decode_save_step(seq, 382, 386) == 384
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0
    assert scheduler.kv_connector._state_slots.get_num_free() == 2


@pytest.mark.parametrize('stop_pos', [0, 2])
def test_terminal_checkpoint_respects_the_truncated_accepted_prefix(stop_pos):
    scheduler = _scheduler()
    seq = scheduler.add_session(0).add_sequence(list(range(254)))
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    scheduler.state_manager.allocate(seq)
    seq.activate()
    scheduler.activate_seqs([seq])
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    batch_id, plan = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=4))
    tokens = [51, 52, 53, 54]
    # CPU publication independently checks the stop-truncated sequence even
    # if a worker reports that its candidate was copied.
    mask = torch.ones(plan.size(1), dtype=torch.bool)
    seq.update_token_ids(tokens, draft_token_ids=[], stop_pos=stop_pos, mode=UpdateTokenMode.DECODE)
    seq.finish()
    scheduler.decode_checkpoints.finish(batch_id, mask)
    assert seq.prefix_cache.last_decode_save_step == (256 if stop_pos == 2 else -1)


@pytest.mark.parametrize('copied', [None, False, True])
@pytest.mark.parametrize('defer', [False, True])
def test_engine_always_prefetches_before_checkpoint_confirmation(copied, defer):
    events = []
    response = {1: SimpleNamespace(finish=True), 2: SimpleNamespace(finish=False), 4: SimpleNamespace(finish=True)}
    mask = None if copied is None else torch.tensor([copied])
    model_output = BatchedOutputs(next_token_ids=torch.tensor([2]), stopped=torch.tensor([True]),
                                  decode_checkpoint_mask=mask)

    async def get_output():
        events.append('output')
        return model_output

    async def prefetch():
        events.append('prefetch')
        return None, None

    def finish(*args):
        events.append('acceptance')
        return response

    def confirm(batch_id, actual, *, finishing_ids):
        assert finishing_ids == ({11} if defer else set())
        assert batch_id == 7 and actual is mask
        events.append('confirm')

    loop = EngineLoop.__new__(EngineLoop)
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid, defer_decode_store_save=defer)
    loop._sleep_requested = False
    loop.inputs_maker = SimpleNamespace(update_running_seqs=lambda *args: None, prefetch_next_inputs=prefetch)
    loop.state_checkpoints = SimpleNamespace(
        finish_forward_dispatch=lambda *args, **kwargs: None,
        unpin_saves=lambda *args: events.append('unpin'))
    loop.executor = SimpleNamespace(get_output_async=get_output)
    checkpoints = SimpleNamespace(finish=confirm, save_last=lambda seq: events.append(('save', seq.session_id)))
    loop.scheduler = SimpleNamespace(decode_checkpoints=checkpoints,
                                     cache_config=SimpleNamespace(enable_batch_invariant=False),
                                     prefetch_kv_lookups=lambda: events.append('lookup'))
    loop.resp_queue = SimpleNamespace(put_nowait=lambda output: events.append('response'))
    loop._finish_forward_output = finish
    cache_inputs = None if copied is None else CacheCheckpointInputs(decode_save_id=7)
    delta = SimpleNamespace(ssm_checkpoint_state_ids=None)
    running = [SimpleNamespace(session_id=i, seq_id=10 + i, status=MessageStatus.STOPPED) for i in (1, 2, 3)]
    running.append(SimpleNamespace(session_id=4, status=MessageStatus.TO_BE_MIGRATED))
    asyncio.run(loop._main_loop_get_outputs(running, dict(inputs=None, delta=delta, cache_inputs=cache_inputs)))
    assert events == (['prefetch', 'lookup', 'output', 'unpin', 'acceptance']
                      + ([] if copied is None else ['confirm']) + ([('save', 1)] if defer else []) + ['response'])


@pytest.mark.parametrize('drain', [False, True])
def test_provisional_decode_copy_owns_slots_across_session_end(drain):
    scheduler = _scheduler(store=True)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    source_slot = seq.logical_state
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None)
    scheduler.end_session(0)
    assert seq.logical_state == -1
    assert scheduler.state_manager.get_num_runtime_states() == 1
    assert scheduler.state_checkpoints.evict(1) == 0
    other_slot = scheduler.state_manager.allocate_state()
    assert other_slot != source_slot
    scheduler.state_manager.free_state(other_slot)
    if drain:
        scheduler.finish_kv_transfers_after_worker_drain()
    else:
        scheduler.decode_checkpoints.finish(batch_id, torch.ones(plan.size(1), dtype=torch.bool))
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0
    assert scheduler.kv_connector._state_slots.get_num_free() == 2
    assert seq.prefix_cache.last_decode_save_step == -1


@pytest.mark.parametrize('compact', [False, True])
def test_decode_publication_failure_releases_provisional_resources(monkeypatch, compact):
    scheduler = _scheduler(store=True, compact=compact)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    owner = scheduler.state_manager
    access = owner.submit_prefill((owner.bank_for(seq),)) if compact else None
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None,
        access_id=access.access_id if compact else None)
    if compact:
        owner.acknowledge(access.access_id)
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    index = scheduler.state_checkpoints._index
    add = index.add

    def fail_after_index(node):
        add(node)
        raise RuntimeError('injected index failure')

    monkeypatch.setattr(index, 'add', fail_after_index)
    with pytest.raises(RuntimeError, match='injected index failure'):
        scheduler.decode_checkpoints.finish(batch_id, torch.ones(plan.size(1), dtype=torch.bool))
    assert seq.prefix_cache.trie_cursor.state_checkpoint is None
    assert not index._buckets
    assert seq.prefix_cache.last_decode_save_step == -1
    if compact:
        assert plan[3].item() not in owner._units and owner._store_refs == 0
    else:
        assert owner.get_num_allocated_checkpoint_states() == 0
        assert scheduler.kv_connector._state_slots.get_num_free() == 2
    scheduler.end_session(0)
    if compact:
        assert not owner._units
    else:
        assert owner.get_num_runtime_states() == 0


def test_decode_publication_preserves_blocks_used_by_prefetched_forward():
    scheduler = _scheduler(store=True)
    sequences = [scheduler.add_session(i).add_sequence(list(range(254))) for i in range(2)]
    for seq in sequences:
        scheduler.state_manager.allocate(seq)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    batch_id, plan = scheduler.decode_checkpoints.prepare(sequences, None, SimpleNamespace(max_q_seqlen=4))
    # Both next forwards have already received these private block tables.
    prefetched_blocks = [seq.logical_blocks.get_real_blocks().copy() for seq in sequences]
    for seq in sequences:
        seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
    scheduler.decode_checkpoints.finish(batch_id, torch.ones(plan.size(1), dtype=torch.bool))
    assert sequences[0].prefix_cache.trie_cursor is sequences[1].prefix_cache.trie_cursor
    metadata = scheduler.build_connector_meta([])
    for seq, blocks, save in zip(sequences, prefetched_blocks, metadata.save_requests):
        assert seq.logical_blocks.get_real_blocks().tolist() == blocks.tolist()
        assert list(save.logical_block_ids) == blocks[:4].tolist()
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id
                                                                          for save in metadata.save_requests}))
    assert not scheduler.kv_save_coordinator.has_pending()
    # Sequence ownership keeps the second forward's private prefix allocated
    # after both temporary copy pins and Store leases have been released.
    refs = scheduler.block_manager.allocator.get_ref_count(prefetched_blocks[1])
    assert (refs > 0).all()


def _resume_stored_prefix(scheduler, seq, step):
    """Set both cursors when a synthetic replay starts from a Store hit."""
    seq.set_step(step)
    connector = scheduler.kv_connector
    store = getattr(connector, 'connector_scheduler', connector)
    store._next_save_block[seq.seq_id] = step // scheduler.block_trie.block_size


def _prompt_pages(scheduler, seq, save):
    """Seed the prompt keys in tests that simulate an already computed
    prefix."""
    n = save.start_block
    connector = scheduler.kv_connector
    store = getattr(connector, 'connector_scheduler', connector)
    hashes = store._get_request_block_hashes(seq, seq.seq_id, n * 64, 64)
    return replace(save, start_block=0, block_ids=tuple(range(n)), logical_block_ids=tuple(range(n)),
                   block_hashes=hashes, state=None, publication_id=b'p' * 16)


def _check_final_readback(monkeypatch, save, *, pages, units, expected, mixed, prefill=None, later=None):
    """Read the actual scheduled sources through the tagged worker protocol."""
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.kv_connector.mooncake.store.data import MooncakeStoreLoadRequest
    from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import (
        KVCacheStoreRecvingThread,
        KVCacheStoreSendingThread,
        _SaveTask,
    )
    from tests.pytorch.kv_connector.test_mooncake_store_publication import CompactWire, Fence

    wire = CompactWire(tp=1)
    wire.lookup._cache_config.state_lookup_alignment = 64
    src, kwargs = wire.buffers(0, 0, state_slots=16)
    for block, marker in pages.items():
        src[0][block] = marker
    for unit, marker in units.items():
        src[2][unit] = marker
    sender = KVCacheStoreSendingThread(**kwargs, publication_buffer=src[-1][0], replicate_config=object())
    hashes = ()
    if prefill is not None:
        assert sender._save(_SaveTask(prefill, Fence(), time.perf_counter()))
        hashes = prefill.block_hashes[:save.start_block]
    assert sender._save(_SaveTask(save, Fence(), time.perf_counter()))
    if later is not None:
        assert sender._save(_SaveTask(later, Fence(), time.perf_counter()))
    hashes += save.block_hashes
    step = save.state.boundary_tokens
    assert len(hashes) == step // 64
    assert wire.lookup.lookup(step + 1, hashes) == step
    blocks = step // 64
    load = MooncakeStoreLoadRequest(17, tuple(range(blocks)), hashes[:blocks], blocks, state_unit_id=2)
    for strict in (False, True):
        monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', strict)
        dst, kwargs = wire.buffers(0, 0)
        reader = KVCacheStoreRecvingThread(**kwargs, publication_buffer=dst[-1])
        assert reader._load(load) == (not strict or not mixed)
        assert reader.state_publication_mismatch == (strict and mixed)
        assert (int(dst[0][blocks - 1]), int(dst[2][2])) == expected


@pytest.mark.parametrize('finish_first', ['a', 'b', 'cancel_a'])
def test_last_only_shared_state_preserves_producer_tags(monkeypatch, finish_first):
    scheduler = _scheduler(store=True, compact=True, speculative=False, alignment=64, store_last_only=True)
    owner = scheduler.state_manager
    coordinator = scheduler.decode_checkpoints
    a, b = [scheduler.add_session(i).add_sequence(list(range(n))) for i, n in enumerate((191, 190))]
    pages, units = {}, {}
    for seq, marker in ((a, 11), (b, 22)):
        owner.allocate(seq)
        assert owner.promote_to_decode(owner.bank_for(seq))
        seq.update_token_ids([seq.input_end_pos], mode=UpdateTokenMode.PREFILL)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        seq.activate()
        seq.activate()
        if seq is b:
            seq.update_token_ids([191], mode=UpdateTokenMode.DECODE)
        # Separate forwards produce different buffers for the same 192 tokens.
        access = owner.submit_decode((owner.bank_for(seq),))
        batch, plan = coordinator.prepare([seq], None, SimpleNamespace(max_q_seqlen=1), access_id=access.access_id)
        pages[int(scheduler.block_manager.get_block_table(seq)[2])] = marker
        units[plan[3, 0].item()] = marker
        seq.update_token_ids([192], mode=UpdateTokenMode.DECODE)
        owner.acknowledge(access.access_id)
        coordinator.finish(batch, torch.tensor([True]))
    assert len(pages) == len(units) == 2
    assert a.prefix_cache.decode_checkpoint_node is b.prefix_cache.decode_checkpoint_node
    if finish_first == 'cancel_a':
        scheduler.end_session(a.session_id)
    order = {'a': (a, b), 'b': (b, a), 'cancel_a': (b,)}[finish_first]
    (save,) = _finish_decode(scheduler, order[0])
    assert save.state.boundary_tokens == 192 and save.start_block == 0 and len(save.block_ids) == 3
    _check_final_readback(monkeypatch, save, pages=pages, units=units, expected=(11, 11), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    if len(order) == 2:
        assert not _finish_decode(scheduler, order[1])
    scheduler.shutdown()


def _decode_store_maker(*, speculative=True, save_first=True, last_only=True, interval=64, prefill_last_only=False,
                        requests=1, checkpoint_budget=8, store_credits=4, budget=4096):
    from tests.pytorch.engine.test_compact_inputs_maker import _maker

    maker = _maker(width=4 if speculative else 1, requests=requests, prefix=True, block_size=64,
                   checkpoint_budget=checkpoint_budget, store_role='kv_producer', store_credits=store_credits,
                   budget=budget, save_alignment=interval)
    scheduler = maker.scheduler
    if speculative:
        scheduler.seq_meta.strategy = ARSpecSequenceStrategy()
    for cfg in (scheduler.cache_config, scheduler.seq_meta):
        cfg.prefix_cache_token_lookahead = int(speculative)
        cfg.prefix_cache_decode_save_first = save_first
        cfg.prefix_cache_decode_state_interval = interval
        cfg.prefill_save_last_only = prefill_last_only
    scheduler.cache_config.prefix_cache_decode_store_last_only = last_only
    scheduler.decode_checkpoints.store_last_only = last_only
    return maker


def _complete_store_prefill(maker, seq, token=90, *, ack=True):
    scheduler = maker.scheduler
    packet = maker._make_forward_inputs(True)
    meta = packet['kv_connector_metadata']
    saves = meta.save_requests if meta else ()
    ticket = packet['cache_inputs'].ssm_state_access_id
    candidate = scheduler.decode_checkpoints.prepare([seq], packet['inputs'], None, access_id=ticket)
    scheduler.activate_seqs([seq])
    maker.update_running_seqs([seq], packet['inputs'])
    scheduler.state_checkpoints.publish_forward(ticket)
    maker.compact_state_manager.acknowledge(ticket)
    scheduler.state_checkpoints.complete_forward(ticket)
    if not packet['inputs'].is_chunk or packet['inputs'].is_last_chunk:
        seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    if saves and ack:
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id for save in saves}))
    if candidate:
        batch, plan = candidate
        copied = torch.ones(plan.size(1), dtype=torch.bool) if plan is not None else None
        scheduler.decode_checkpoints.finish(batch, copied)
    return saves


def _advance_to_checkpoint(scheduler, seq, step, *, published=True):
    # Continue the same token sequence through the accepted MTP successor.
    for token in range(seq.num_valid_ids, step):
        seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    owner = scheduler.state_manager
    access = owner.submit_decode((owner.bank_for(seq),))
    batch, plan = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=1),
                                                       access_id=access.access_id)
    seq.update_token_ids([step], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    owner.acknowledge(access.access_id)
    scheduler.decode_checkpoints.finish(batch, torch.ones(plan.size(1), dtype=torch.bool))
    assert (seq.prefix_cache.last_decode_save_step == step) == published


@pytest.mark.parametrize('failed', [False, True])
def test_state_only_decode_save_counts_as_first_checkpoint(failed):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _maker

    maker = _maker(width=1, requests=1, prefix=False, block_size=64, budget=4096, save_alignment=1024,
                   store_role='kv_producer', store_credits=2)
    scheduler = maker.scheduler
    for config in (scheduler.cache_config, scheduler.seq_meta):
        config.prefill_save_last_only = True
        config.prefix_cache_decode_save_first = True
        config.prefix_cache_decode_state_interval = 0

    # Prefill already published all FA blocks. Only the state at 2048 is missing.
    seq, (prefill,) = _start_decode(maker, 0, 2048)
    assert prefill.state.boundary_tokens == 1024 and len(prefill.block_ids) == 32
    (save,) = scheduler.build_connector_meta([]).save_requests
    assert not save.block_ids and save.state.boundary_tokens == 2048

    ranks = KVConnectorOutputAggregator(2)
    result = KVConnectorOutput(completed_save_ids={save.save_id})
    scheduler.update_connector_output(ranks.aggregate([result, None]))
    assert seq.prefix_cache.decode_store_save_pending and seq.prefix_cache.last_decode_save_step == -1
    scheduler.update_connector_output(ranks.aggregate([
        None, KVConnectorOutput(completed_save_ids={save.save_id}, failed_save_ids={save.save_id} if failed else set())
    ]))
    assert not seq.prefix_cache.decode_store_save_pending
    assert seq.prefix_cache.last_decode_save_step == (-1 if failed else 2048)
    assert get_decode_save_step(seq, 2049, 3072) == (3072 if failed else None)
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative, num_new', [(False, 2), (False, 65), (True, 1)])
@pytest.mark.parametrize('last_only', [False, True])
@pytest.mark.parametrize('ack', [False, True])
@pytest.mark.parametrize('interval', [0, 4096])
def test_aligned_prompt_strict_readback(monkeypatch, speculative, num_new, last_only, ack, interval):
    from lmdeploy.pytorch import envs
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    monkeypatch.setattr(envs, 'store_checkpoint_interval', interval)
    maker = _decode_store_maker(speculative=speculative, last_only=last_only, interval=1024, prefill_last_only=True)
    scheduler = maker.scheduler
    seq = scheduler.add_session(0).add_sequence(list(range(2048)))
    (prefill,) = _complete_store_prefill(maker, seq, ack=ack)
    assert prefill.state.boundary_tokens == 1024 and len(prefill.block_ids) == 32 - int(last_only or speculative)
    for _ in range(num_new - 1):
        seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=4)
    (save,) = _finish_decode(scheduler, seq)
    assert save.state.boundary_tokens == 2048
    if last_only:
        assert save.start_block == 31 and len(save.block_ids) == 1
    page = save.block_ids[-1] if save.block_ids else prefill.block_ids[-1]
    _check_final_readback(monkeypatch, save, prefill=prefill, pages={page: 41},
                          units={save.state.unit_id: 42}, expected=(41, 42), mixed=False)
    ids = {save.save_id} if ack else {prefill.save_id, save.save_id}
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('prompt, private', [(190, False), (192, False), (190, True)])
def test_restored_decode_checkpoint_checks_original_kv_pair(monkeypatch, speculative, prompt, private):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True)
    scheduler = maker.scheduler
    owner = scheduler.state_manager
    if private:
        # Leave a trie page with no state. The next producer will freeze
        # its own private KV and state against this existing token path.
        other = scheduler.add_session(1).add_sequence(list(range(200)))
        _complete_store_prefill(maker, other)
        scheduler.state_checkpoints.release_checkpoint(other.prefix_cache.trie_cursor)
        other.finish()
        scheduler.end_session(1)
        maker.running_seqs = []
    seq = scheduler.add_session(0).add_sequence(list(range(prompt)))
    (prefill,) = _complete_store_prefill(maker, seq, token=prompt)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    if prompt < 192:
        _advance_to_checkpoint(scheduler, seq, 192)
    node = seq.prefix_cache.decode_checkpoint_node
    checkpoint = node.state_checkpoint
    page = scheduler.block_manager.get_block_table(seq)[2]
    for token in range(seq.num_valid_ids, 208):
        seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    scheduler.preempt_seqs([seq])
    assert scheduler.eviction_helper._reclaim_candidate(seq)
    maker.running_seqs = []
    assert not _complete_store_prefill(maker, seq, token=208)
    assert owner.bank_for(seq) is not bank
    assert seq.prefix_cache.decode_checkpoint_node is node and node.state_checkpoint is checkpoint
    restored = scheduler.block_manager.get_block_table(seq)[2]
    assert (restored != page) == private
    seq.finish()
    scheduler.decode_checkpoints.save_last(seq)
    meta = scheduler.build_connector_meta([])
    if private:
        assert meta is None  # A different trie page cannot stand in for the producer.
    else:
        (save,) = meta.save_requests
        assert save.state.unit_id == checkpoint.slot and save.block_ids == (restored,)
        _check_final_readback(monkeypatch, save, prefill=prefill, pages={restored: 31}, units={checkpoint.slot: 32},
                              expected=(31, 32), mixed=False)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('owner_first', [False, True])
def test_shared_decode_releases_without_tracking_dependents(speculative, owner_first):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    # Four spare units allow a prefill, a shared decode and two tentative snapshots.
    maker = _decode_store_maker(speculative=speculative, requests=2, checkpoint_budget=3, store_credits=1)
    scheduler = maker.scheduler
    owner = scheduler.state_manager
    rows = []
    for i in range(2):
        seq = scheduler.add_session(i).add_sequence(list(range(190)))
        _complete_store_prefill(maker, seq, token=190)
        assert owner.promote_to_decode(owner.bank_for(seq))
        rows.append(seq)
    previous = None
    for step in (192, 256, 320):
        first, second = rows
        _advance_to_checkpoint(scheduler, first, step)
        _advance_to_checkpoint(scheduler, second, step)
        if previous is not None:
            assert previous.state_checkpoint is None
        previous = first.prefix_cache.decode_checkpoint_node
        assert previous is second.prefix_cache.decode_checkpoint_node
        if not owner_first:
            rows.reverse()
    probe = scheduler.add_session(2).add_sequence(list(range(161)))
    scheduler.block_trie.match(probe)
    assert probe.num_history_ids == 128
    _finish_store_maker(maker)


def _start_decode(maker, session_id, prompt, *, ack=True):
    scheduler = maker.scheduler
    seq = scheduler.add_session(session_id).add_sequence(list(range(prompt)))
    saves = _complete_store_prefill(maker, seq, token=prompt, ack=ack)
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(seq))
    return seq, saves


def _finish_decode(scheduler, seq):
    seq.finish()
    scheduler.decode_checkpoints.save_last(seq)
    meta = scheduler.build_connector_meta([])
    return meta.save_requests if meta else ()


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('preempt', [False, True])
def test_lagging_cursor_keeps_private_pages_out_of_sparse_checkpoint(speculative, preempt):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _store_maker

    maker, store = _store_maker(apc=True, role='kv_producer' if preempt else 'kv_both',
                                requests=2, width=6 if speculative else 1)
    scheduler = maker.scheduler
    if speculative:
        scheduler.seq_meta.strategy = ARSpecSequenceStrategy(recompute_blocks=0)
    for config in (scheduler.seq_meta, scheduler.cache_config):
        config.prefix_cache_token_lookahead = int(speculative)
        config.prefill_save_last_only = True
        config.prefix_cache_decode_save_first = True
        config.prefix_cache_decode_state_interval = 64
    scheduler.cache_config.prefix_cache_decode_store_last_only = True
    scheduler.decode_checkpoints.store_last_only = True

    # Only the longer prompt publishes a checkpoint. Decode fills the
    # second private page without extending the shorter request's cursor.
    other, _ = _start_decode(maker, 0, 130 if preempt else 194)
    seq, _ = _start_decode(maker, 1, 110)
    blocks = scheduler.block_manager
    for token in range(seq.num_valid_ids, 129):
        seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    assert seq.num_history_ids == 128 and seq.num_blocks == 2
    assert seq.prefix_cache.trie_cursor.prefix_len == 64
    private = seq.logical_blocks[1]
    shared = other.logical_blocks[1]
    assert private != shared
    if preempt:
        # The running peer holds the shared path and all remaining KV.
        blocks.allocate(other, prealloc_size=blocks.get_num_free_gpu_blocks() * 64)
        assert scheduler.schedule_running([seq]) == [False]
        assert seq.status == MessageStatus.WAITING and seq.num_blocks == 2
    else:
        seq.finish()
        seq.update_token_ids(list(range(seq.num_valid_ids, 258)), mode=UpdateTokenMode.INPUTS)
        seq.activate()
    scheduler.end_session(0)
    maker.running_seqs = []
    if preempt:
        _complete_store_prefill(maker, seq, token=129)
        _advance_to_checkpoint(scheduler, seq, 192)
        node = seq.prefix_cache.decode_checkpoint_node
        step = 192
    else:
        store.client.lookup.return_value = 256
        assert not scheduler.schedule(is_prefill=True).running
        load, = scheduler.build_connector_meta([]).load_requests
        scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
        node = seq.prefix_cache.trie_cursor
        step = 256

    cached = node.state_checkpoint.exact_match_data.block_ids
    scheduler.end_session(1)
    assert blocks.allocator.get_ref_count(cached).tolist() == [1] * (step // 64)
    assert blocks.allocator.get_ref_count(private) == 0
    assert cached[1] == shared
    if not preempt:
        assert len(load.block_ids) == 2
    probe = scheduler.add_session(2).add_sequence(list(range(step + 2)))
    scheduler.block_trie.match(probe)
    assert probe.num_history_ids == step
    assert probe.logical_blocks.get_real_blocks().tolist() == cached.tolist()
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('evict_history', [False, True])
def test_store_load_extending_private_history_keeps_trie_blocks(speculative, evict_history):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _store_maker

    maker, store = _store_maker(apc=True, role='kv_both', width=6 if speculative else 1)
    scheduler = maker.scheduler
    if speculative:
        scheduler.seq_meta.strategy = ARSpecSequenceStrategy(recompute_blocks=0)
    for config in (scheduler.seq_meta, scheduler.cache_config):
        config.prefix_cache_token_lookahead = int(speculative)
        config.prefill_save_last_only = True
    _start_decode(maker, 0, 130)
    scheduler.end_session(0)
    maker.running_seqs = []

    # The first page exists without a checkpoint at 64. Recomputing it
    # leaves a writable private page while the trie retains its own copy.
    seq, _ = _start_decode(maker, 1, 70)
    private = seq.logical_blocks[0]
    shared = seq.prefix_cache.trie_cursor.block_id
    assert private != shared
    seq.finish()
    maker.running_seqs = []
    # Diverge on the second page so the existing checkpoint cannot satisfy the load.
    tokens = list(range(130))
    tokens[100] += 1
    seq.update_token_ids(tokens[seq.num_valid_ids:], mode=UpdateTokenMode.INPUTS)
    seq.activate()

    # Only the second page comes from the Store.
    store.client.lookup.return_value = 128
    assert not scheduler.schedule(is_prefill=True).running
    load, = scheduler.build_connector_meta([]).load_requests
    assert len(load.block_ids) == 1
    if evict_history:
        # A detached cursor forces allocation to rebuild the path from the root.
        assert scheduler.block_trie.evict(2) == 2
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
    node = seq.prefix_cache.trie_cursor
    blocks = node.state_checkpoint.exact_match_data.block_ids
    assert blocks.tolist() == [private if evict_history else shared, node.block_id]
    scheduler.end_session(1)
    allocator = scheduler.block_manager.allocator
    assert allocator.get_ref_count(blocks).tolist() == [1, 1]
    if not evict_history:
        assert allocator.get_ref_count(private) == 0

    repeat = scheduler.add_session(2).add_sequence(tokens)
    scheduler.block_trie.match(repeat)
    assert repeat.num_history_ids == 128
    assert repeat.logical_blocks.get_real_blocks().tolist() == blocks.tolist()
    _finish_store_maker(maker)


def test_store_load_after_local_hit_on_rebuilt_trie_path():
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _store_maker

    maker, store = _store_maker(apc=True, role='kv_both', requests=3)
    scheduler = maker.scheduler
    for config in (scheduler.seq_meta, scheduler.cache_config):
        config.prefill_save_last_only = True
    _start_decode(maker, 0, 130)
    scheduler.end_session(0)
    maker.running_seqs = []
    seq, _ = _start_decode(maker, 1, 64)
    old = seq.prefix_cache.trie_cursor.block_id
    assert seq.logical_blocks[0] != old
    seq.finish()
    maker.running_seqs = []
    assert scheduler.block_trie.evict(2) == 2

    # Reuse the evicted pages for unrelated tokens, then rebuild the prefix.
    other = scheduler.add_session(2).add_sequence([999] * 130)
    _complete_store_prefill(maker, other, token=999)
    scheduler.end_session(2)
    maker.running_seqs = []
    rebuilt, _ = _start_decode(maker, 3, 130)
    shared = rebuilt.logical_blocks[0]
    assert shared != old
    scheduler.end_session(3)
    maker.running_seqs = []

    # Local matching jumps from the detached 64-token cursor to the new
    # 128-token checkpoint. Only the third page is loaded from the Store.
    seq.update_token_ids(list(range(seq.num_valid_ids, 200)), mode=UpdateTokenMode.INPUTS)
    seq.activate()
    store.client.lookup.return_value = 192
    assert not scheduler.schedule(is_prefill=True).running
    load, = scheduler.build_connector_meta([]).load_requests
    assert seq.num_history_ids == 128 and len(load.block_ids) == 1
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={seq.seq_id}))
    node = seq.prefix_cache.trie_cursor
    blocks = node.state_checkpoint.exact_match_data.block_ids
    assert blocks.tolist() == [shared, node.parent.block_id, node.block_id]
    _finish_store_maker(maker)


@pytest.mark.parametrize('last_only, queued', [(True, False), (True, True), (False, True)])
def test_prefill_cannot_overwrite_a_decode_publication(monkeypatch, last_only, queued):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, requests=2, prefill_last_only=True, last_only=last_only)
    scheduler = maker.scheduler
    assert not scheduler.cache_config.prefix_cache_block_aligned
    a, prefill = _start_decode(maker, 0, 62)
    assert not prefill
    _advance_to_checkpoint(scheduler, a, 64)
    page = int(scheduler.block_manager.get_block_table(a)[0])
    pages = {page: 11}
    if queued:
        # End the session while the sender still holds the pages.
        (save,) = _finish_decode(scheduler, a)
        scheduler.end_session(a.session_id)
        maker.running_seqs = []

    # B must compute all 64 rows, even though A's trie path matches.
    scheduler.add_session(1).add_sequence(list(range(64)))
    packet = maker._make_forward_inputs(True)
    inputs = packet['inputs']
    assert inputs.history_lengths.tolist() == [0] and inputs.seq_length.tolist() == [64]
    pages[int(inputs.block_offsets[0, 0])] = 22
    if not queued:
        (save,) = _finish_decode(scheduler, a)
    assert save.block_ids == (page,)
    _check_final_readback(monkeypatch, save, pages=pages, units={save.state.unit_id: 11},
                          expected=(11, 11), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('prompt', [190, 1024])
def test_final_save_covers_cold_prompt_without_prefill_save(monkeypatch, speculative, prompt):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True, interval=1024)
    scheduler = maker.scheduler
    seq, prefill = _start_decode(maker, 0, prompt)
    assert not prefill
    if prompt < 1024:
        _advance_to_checkpoint(scheduler, seq, 1024)
    (save,) = _finish_decode(scheduler, seq)
    assert save.start_block == 0 and len(save.block_ids) == 16
    assert save.state.boundary_tokens == 1024
    _check_final_readback(monkeypatch, save, pages={save.block_ids[-1]: 11},
                          units={save.state.unit_id: 12}, expected=(11, 12), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_final_save_uses_coverage_established_by_later_chunk(monkeypatch, speculative):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True, budget=256)
    scheduler = maker.scheduler
    a, _ = _start_decode(maker, 0, 190)
    _advance_to_checkpoint(scheduler, a, 192)
    b = scheduler.add_session(1).add_sequence(list(range(700)))
    # A's local 192 checkpoint is still unpublished during B's first chunk.
    assert not _complete_store_prefill(maker, b)
    assert b.cached_tokens == 192
    (prefill,) = _complete_store_prefill(maker, b, token=700)
    assert prefill.start_block == 0 and len(prefill.block_ids) == 10
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(b))
    _advance_to_checkpoint(scheduler, b, 704)
    (save,) = _finish_decode(scheduler, b)
    assert save.start_block == 10 and len(save.block_ids) == 1
    _check_final_readback(monkeypatch, save, prefill=prefill, pages={save.block_ids[0]: 21},
                          units={save.state.unit_id: 22}, expected=(21, 22), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('local_prefix', [False, True])
def test_local_hit_inherits_loaded_store_prefix(speculative, local_prefix):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _store_maker

    maker, store = _store_maker(apc=True, role='kv_both', width=6 if speculative else 1)
    scheduler = maker.scheduler
    if speculative:
        scheduler.seq_meta.strategy = ARSpecSequenceStrategy(recompute_blocks=0)
    for config in (scheduler.cache_config, scheduler.seq_meta):
        config.prefix_cache_token_lookahead = int(speculative)
        config.prefix_cache_decode_save_first = True
        config.prefix_cache_decode_state_interval = 1024
        config.prefill_save_last_only = True
    scheduler.cache_config.prefix_cache_decode_store_last_only = True
    scheduler.decode_checkpoints.store_last_only = True
    if local_prefix:
        _start_decode(maker, 0, 70)
        scheduler.end_session(0)
        maker.running_seqs = []

    source = scheduler.add_session(1).add_sequence(list(range(130)))
    store.client.lookup.return_value = 128
    assert not scheduler.schedule(is_prefill=True).running
    load, = scheduler.build_connector_meta([]).load_requests
    assert len(load.block_ids) == (1 if local_prefix else 2)
    scheduler.update_connector_output(KVConnectorOutput(finished_receiving={source.seq_id}))
    assert store.get_store_prefix(source).covered_blocks() == 2
    scheduler.end_session(1)

    # The local hit produces no new full prefill page. Its decode may send
    # just the next page because the loaded state covered the first two.
    store.client.lookup.return_value = 0
    seq, prefill = _start_decode(maker, 2, 130)
    assert seq.cached_tokens == 128 and not prefill
    assert seq.prefix_cache.restored_store_prefix.covered_blocks() == 2
    _advance_to_checkpoint(scheduler, seq, 192)
    save, = _finish_decode(scheduler, seq)
    assert (save.start_block, len(save.block_ids), save.state.boundary_tokens) == (2, 1, 192)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_covered_prefix_stops_at_the_borrowed_state(speculative):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True, interval=1024)
    scheduler = maker.scheduler
    _, (prefill,) = _start_decode(maker, 0, 2048)
    assert prefill.state.boundary_tokens == 1024 and len(prefill.block_ids) == 31
    # Keep the MTP successor, then diverge. A's blocks 16..30 cannot cover B.
    b = scheduler.add_session(1).add_sequence(list(range(1025)) + [33] * 60)
    assert not _complete_store_prefill(maker, b, token=1085)
    assert b.cached_tokens == 1024
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(b))
    _advance_to_checkpoint(scheduler, b, 2048)
    (save,) = _finish_decode(scheduler, b)
    assert save.start_block == 16 and len(save.block_ids) == 16
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('chunked', [False, True])
@pytest.mark.parametrize('failed', [False, True])
def test_late_prefill_result_with_recomputed_pages(speculative, chunked, failed):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=3, prefill_last_only=True, budget=256)
    scheduler = maker.scheduler
    if chunked:
        a, _ = _start_decode(maker, 0, 190)
        _advance_to_checkpoint(scheduler, a, 192)
    # The branch leaves a matching trie page but no reusable state there.
    common, branch_len, prompt, step = (270, 340, 700, 704) if chunked else (145, 210, 190, 192)
    branch = scheduler.add_session(1).add_sequence(list(range(common)) + [313] * (branch_len - common))
    _complete_store_prefill(maker, branch, token=314)
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(branch))
    seq = scheduler.add_session(2).add_sequence(list(range(prompt)))
    if chunked:
        assert not _complete_store_prefill(maker, seq)
    (prefill,) = _complete_store_prefill(maker, seq, token=prompt, ack=False)
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(seq))
    _advance_to_checkpoint(scheduler, seq, step)
    checkpoint = seq.prefix_cache.decode_checkpoint_node.state_checkpoint
    assert checkpoint.deferred_start_block == common // 64
    ids = {prefill.save_id}
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids,
                                                        failed_save_ids=ids if failed else set()))
    saves = _finish_decode(scheduler, seq)
    if failed:
        assert not saves  # Repair would require a different producer's page.
    else:
        (save,) = saves
        assert save.start_block == step // 64 - 1 and len(save.block_ids) == 1
        assert save.publication_id != prefill.publication_id
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('before_snapshot', [False, True])
def test_failed_prefill_repairs_own_pages(monkeypatch, speculative, before_snapshot):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True)
    scheduler = maker.scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    if not before_snapshot:
        _advance_to_checkpoint(scheduler, seq, 192)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={prefill.save_id},
                                                        failed_save_ids={prefill.save_id}))
    if before_snapshot:
        _advance_to_checkpoint(scheduler, seq, 192)
    (save,) = _finish_decode(scheduler, seq)
    assert save.start_block == 0 and save.block_ids[:2] == prefill.block_ids
    assert save.publication_id == prefill.publication_id
    _check_final_readback(monkeypatch, save, pages={save.block_ids[-1]: 11},
                          units={save.state.unit_id: 12}, expected=(11, 12), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('before_snapshot', [False, True])
def test_prefill_retry_is_reserved_for_the_original_producer(speculative, before_snapshot):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True)
    scheduler = maker.scheduler
    a, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    ids = {prefill.save_id}
    failure = KVConnectorOutput(completed_save_ids=ids, failed_save_ids=ids)
    if before_snapshot:
        scheduler.update_connector_output(failure)
    _advance_to_checkpoint(scheduler, a, 192)
    b, _ = _start_decode(maker, 1, 190)
    _advance_to_checkpoint(scheduler, b, 192)
    assert a.prefix_cache.decode_checkpoint_node is b.prefix_cache.decode_checkpoint_node
    if not before_snapshot:
        scheduler.update_connector_output(failure)
    assert not _finish_decode(scheduler, b)
    (repair,) = _finish_decode(scheduler, a)
    assert repair.publication_id == prefill.publication_id and repair.start_block == 0
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={repair.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('changed', ['logical_block_ids', 'block_ids', 'block_hashes'])
def test_prefill_retry_requires_identical_sources(changed):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(prefill_last_only=True)
    scheduler = maker.scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    _advance_to_checkpoint(scheduler, seq, 192)
    # A retry cannot reuse a tag merely because the request ID still matches.
    operation = scheduler.kv_connector.connector_scheduler._inflight_saves[prefill.save_id]
    operation.save = replace(prefill, **{changed: getattr(prefill, changed)[::-1]})
    ids = {prefill.save_id}
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids, failed_save_ids=ids))
    assert not _finish_decode(scheduler, seq)
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_partial_prefill_tp_repair_loads_across_ranks(monkeypatch, speculative):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.kv_connector.mooncake.store.data import MooncakeStoreLoadRequest
    from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import (
        KVCacheStoreRecvingThread,
        KVCacheStoreSendingThread,
        _SaveTask,
    )
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker
    from tests.pytorch.kv_connector.test_mooncake_store_publication import CompactWire, Fence, output

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True)
    scheduler = maker.scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    _advance_to_checkpoint(scheduler, seq, 192)
    ids = {prefill.save_id}
    aggregate = KVConnectorOutputAggregator(2)
    scheduler.update_connector_output(aggregate.aggregate([
        KVConnectorOutput(completed_save_ids=ids, failed_save_ids=ids), KVConnectorOutput(completed_save_ids=ids)
    ]))
    (repair,) = _finish_decode(scheduler, seq)
    wire = CompactWire(tp=2)
    wire.lookup._cache_config.state_lookup_alignment = 64
    for rank in range(2):
        src, kwargs = wire.buffers(rank, 11, state_slots=16)
        sender = KVCacheStoreSendingThread(**kwargs, publication_buffer=src[-1][0], replicate_config=object())
        if rank == 1:  # Only rank 1 already has the first two shards.
            assert sender._save(_SaveTask(prefill, Fence(), time.perf_counter()))
        assert sender._save(_SaveTask(repair, Fence(), time.perf_counter()))
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={repair.save_id}))
    assert wire.lookup.lookup(193, repair.block_hashes) == 192
    load = MooncakeStoreLoadRequest(17, (0, 1, 2), repair.block_hashes, 3, state_unit_id=2)
    for strict in (False, True):
        monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', strict)
        outputs = []
        for rank in range(2):
            dst, kwargs = wire.buffers(rank, 0)
            reader = KVCacheStoreRecvingThread(**kwargs, publication_buffer=dst[-1])
            assert reader._load(load)
            assert dst[0][:3].tolist() == [11 + rank] * 3 and dst[2][2] == 18 + rank
            outputs.append(output(True, reader.publication_digest))
        assert not aggregate.aggregate(outputs).failed_receiving
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('new_prefix', [None, 0, 64, 192])
def test_unsent_final_save_respects_current_store_prefix(speculative, new_prefix):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True)
    scheduler = maker.scheduler
    store = scheduler.kv_connector.connector_scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    _advance_to_checkpoint(scheduler, seq, 192)
    seq.finish()
    scheduler.decode_checkpoints.save_last(seq)
    final, = store._ready_decode_saves
    assert final.start_block == 2 and len(final.block_ids) == 1
    assert store._next_save_block[seq.seq_id] == 3

    if new_prefix is None:
        # An earlier failure has already rewound the cursor past this suffix.
        ids = {prefill.save_id}
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids, failed_save_ids=ids))
        expected = 0
    else:
        # The same sequence has an independent lookup result for a new turn.
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={prefill.save_id}))
        seq.update_token_ids(list(range(seq.num_valid_ids, 275)), mode=UpdateTokenMode.INPUTS)
        _resume_stored_prefix(scheduler, seq, new_prefix)
        expected = new_prefix // 64
    assert store._next_save_block[seq.seq_id] == expected
    metadata = scheduler.build_connector_meta([])
    assert metadata.save_requests == (final,)
    scheduler.rollback_compact_connector_meta(metadata)
    assert store.get_store_prefix(seq).covered_blocks() == expected
    assert store._next_save_block[seq.seq_id] == expected
    assert not seq.prefix_cache.decode_store_save_pending
    assert not scheduler.kv_save_coordinator.has_pending()
    assert not store._inflight_saves
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('completion', ['before', 'queued', 'late', 'ended'])
def test_unsent_repair_rolls_back_failed_prefill(monkeypatch, speculative, completion):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True, store_credits=3)
    scheduler = maker.scheduler
    store = scheduler.kv_connector.connector_scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    _advance_to_checkpoint(scheduler, seq, 192)
    ack = KVConnectorOutput(completed_save_ids={prefill.save_id})
    scheduler.update_connector_output(KVConnectorOutput(failed_save_ids={prefill.save_id}))
    if completion == 'before':
        scheduler.update_connector_output(ack)

    seq.finish()
    scheduler.decode_checkpoints.save_last(seq)
    repair, = store._ready_decode_saves
    assert repair.publication_id == prefill.publication_id
    assert not store._compact_publications[seq.seq_id].failed_prefills
    if completion == 'queued':
        scheduler.update_connector_output(ack)
    elif completion == 'ended':
        scheduler.end_session(0)

    # A later forward carries the queued repair but fails before dispatch.
    maker.running_seqs = []
    scheduler.add_session(1).add_sequence(list(range(1000, 1100)))

    def fail(*args, **kwargs):
        raise RuntimeError('cancel CPU packet')

    monkeypatch.setattr(scheduler.state_checkpoints, 'attach_forward', fail)
    with pytest.raises(RuntimeError, match='cancel CPU packet'):
        maker._make_forward_inputs(True)
    assert repair.save_id not in store._inflight_saves
    assert not seq.prefix_cache.decode_store_save_pending
    if completion == 'ended':
        assert seq.seq_id not in store._compact_publications
        assert seq.seq_id not in store._next_save_block
    else:
        assert store._compact_publications[seq.seq_id].failed_prefills == {prefill.save_id: prefill}
        assert store.get_store_prefix(seq).covered_blocks() == 0
    if completion == 'late':
        assert not store._inflight_saves[prefill.save_id].superseded
    if completion in ('late', 'ended'):
        scheduler.update_connector_output(ack)
    assert store.get_store_prefix(seq).covered_blocks() == 0
    assert not scheduler.kv_save_coordinator.has_pending()
    assert scheduler.state_manager.get_num_free_store_saves() == 3
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('repair_failed', [False, True])
@pytest.mark.parametrize('old_finishes_last', [False, True])
def test_final_repair_replaces_failed_prefill_dependency(speculative, repair_failed, old_finishes_last):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True, store_credits=2)
    scheduler = maker.scheduler
    store = scheduler.kv_connector.connector_scheduler
    a, (prefill,) = _start_decode(maker, 0, 190, ack=False)
    _advance_to_checkpoint(scheduler, a, 192)
    checkpoint = a.prefix_cache.decode_checkpoint_node.state_checkpoint
    # Rank 0 fails early. Rank 1 still owns its prefill I/O hold.
    scheduler.update_connector_output(KVConnectorOutput(failed_save_ids={prefill.save_id}))
    (repair,) = _finish_decode(scheduler, a)
    assert repair.start_block == 0 and len(repair.block_ids) == 3
    assert scheduler.state_manager.get_num_free_store_saves() == 0
    assert checkpoint.store_prefix.covered_blocks() == 0
    order = (repair, prefill) if old_finishes_last else (prefill, repair)
    for i, save in enumerate(order):
        ids = {save.save_id}
        failed = save is repair and repair_failed
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids,
                                                            failed_save_ids=ids if failed else set()))
        assert scheduler.state_manager.get_num_free_store_saves() == i + 1
        repaired = not repair_failed and (save is repair or old_finishes_last)
        assert checkpoint.store_prefix.covered_blocks() == (3 if repaired else 0)
    assert store.get_store_prefix(a).covered_blocks() == (0 if repair_failed else 3)
    scheduler.end_session(a.session_id)
    maker.running_seqs = []
    b, saves = _start_decode(maker, 1, 210)
    assert b.cached_tokens == 192 and not saves
    _advance_to_checkpoint(scheduler, b, 256)
    final = _finish_decode(scheduler, b)
    if repair_failed:
        assert not final
    else:
        (save,) = final
        assert save.start_block == 3 and len(save.block_ids) == 1
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('ack_at', ['before_restore', 'after_restore', 'after_snapshot'])
def test_borrowed_prefix_requires_successful_save(speculative, failed, ack_at):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True, store_credits=1)
    scheduler = maker.scheduler
    a, _ = _start_decode(maker, 0, 190)
    _advance_to_checkpoint(scheduler, a, 192)
    (original,) = _finish_decode(scheduler, a)
    scheduler.end_session(a.session_id)
    maker.running_seqs = []

    def complete(phase):
        if phase == ack_at:
            ids = {original.save_id}
            scheduler.update_connector_output(KVConnectorOutput(completed_save_ids=ids,
                                                                failed_save_ids=ids if failed else set()))

    complete('before_restore')
    b, saves = _start_decode(maker, 1, 210)
    assert b.cached_tokens == 192 and not saves
    complete('after_restore')
    _advance_to_checkpoint(scheduler, b, 256)
    complete('after_snapshot')
    final = _finish_decode(scheduler, b)
    if failed:
        assert not final
    else:
        (save,) = final
        assert save.start_block == 3 and len(save.block_ids) == 1
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert scheduler.state_manager.get_num_free_store_saves() == 1
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('replay', [False, True])
@pytest.mark.parametrize('published', [False, True])
def test_private_suffix_requires_store_coverage_of_borrowed_page(speculative, replay, published):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True)
    scheduler = maker.scheduler
    a, _ = _start_decode(maker, 0, 192)
    if published:
        (original,) = _finish_decode(scheduler, a)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={original.save_id}))
        maker.running_seqs = []
    if replay:
        b, _ = _start_decode(maker, 1, 190)
        _advance_to_checkpoint(scheduler, b, 192)
        _replay(maker, b, 208, [] if published else [a])
        assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(b))
    else:
        b, _ = _start_decode(maker, 1, 210)
        assert b.cached_tokens == 192
    assert b.logical_blocks[2] == a.logical_blocks[2]
    _advance_to_checkpoint(scheduler, b, 256)
    # B can neither relabel A's third page nor leave a hole before its own.
    final = _finish_decode(scheduler, b)
    if published:
        (save,) = final
        assert save.start_block == 3 and len(save.block_ids) == 1
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    else:
        assert not final
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_final_save_covers_unpublished_pages_after_local_replay(monkeypatch, speculative):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, prefill_last_only=True)
    scheduler = maker.scheduler
    seq, (prefill,) = _start_decode(maker, 0, 190)
    assert len(prefill.block_ids) == 2
    _advance_to_checkpoint(scheduler, seq, 192)
    page = int(scheduler.block_manager.get_block_table(seq)[2])
    _replay(maker, seq, 208)
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(seq))
    assert scheduler.block_manager.get_block_table(seq)[2] == page
    _advance_to_checkpoint(scheduler, seq, 256)
    (save,) = _finish_decode(scheduler, seq)
    assert save.start_block == 2 and len(save.block_ids) == 2
    assert save.block_ids[0] == page and save.state.boundary_tokens == 256
    _check_final_readback(monkeypatch, save, prefill=prefill, pages={page: 11, save.block_ids[1]: 21},
                          units={save.state.unit_id: 22}, expected=(21, 22), mixed=False)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('preempt', [False, True])
@pytest.mark.parametrize('cancel_writer', [False, True])
def test_borrowed_state_keeps_original_publication(monkeypatch, preempt, cancel_writer):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, requests=2, prefill_last_only=True)
    scheduler = maker.scheduler
    a, (prefill,) = _start_decode(maker, 0, 192)
    b, _ = _start_decode(maker, 1, 190)
    _advance_to_checkpoint(scheduler, b, 192)
    node = a.prefix_cache.decode_checkpoint_node
    assert node is b.prefix_cache.decode_checkpoint_node
    assert prefill.state.boundary_tokens == 128 and len(prefill.block_ids) == 2
    page = scheduler.block_manager.get_block_table(a)[2]
    if preempt:
        # B restores A's original trie page instead of keeping its private page.
        for token in range(b.num_valid_ids, 208):
            b.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(b, prealloc_size=8)
        scheduler.preempt_seqs([b])
        assert scheduler.eviction_helper._reclaim_candidate(b)
        maker.running_seqs = [a]
        assert not _complete_store_prefill(maker, b, token=208)
    if cancel_writer:
        scheduler.end_session(a.session_id)

    (borrowed,) = _finish_decode(scheduler, b)
    assert borrowed.state.unit_id == node.state_checkpoint.slot
    assert borrowed.block_ids == (page,)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={borrowed.save_id}))
    if not cancel_writer:
        assert not _finish_decode(scheduler, a)
    _check_final_readback(monkeypatch, borrowed, prefill=prefill, pages={page: 11},
                          units={borrowed.state.unit_id: 12}, expected=(11, 12), mixed=False)
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('finish_first', ['producer', 'borrower', 'evict'])
def test_advancing_borrower_preserves_pending_decode_pair(speculative, finish_first):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True)
    scheduler = maker.scheduler
    producer, _ = _start_decode(maker, 0, 190)
    borrower, _ = _start_decode(maker, 1, 190)
    for seq in (producer, borrower):
        _advance_to_checkpoint(scheduler, seq, 192)
    shared = producer.prefix_cache.decode_checkpoint_node
    assert shared is borrower.prefix_cache.decode_checkpoint_node
    original = shared.state_checkpoint
    assert original.decode_producer() is producer
    assert producer.logical_blocks[2] != borrower.logical_blocks[2]

    # The borrower's private page cannot extend the shared pair in the Store.
    _advance_to_checkpoint(scheduler, borrower, 256)
    assert borrower.prefix_cache.decode_checkpoint_node.state_checkpoint.deferred_start_block is None
    assert producer.prefix_cache.decode_checkpoint_node is shared
    assert shared.state_checkpoint is original
    if finish_first == 'evict':
        # Preserving a pending save must not pin the checkpoint under pressure.
        scheduler.state_checkpoints.evict(8)
        assert shared.state_checkpoint is None
        assert not _finish_decode(scheduler, producer)
    else:
        if finish_first == 'borrower':
            assert not _finish_decode(scheduler, borrower)
        save, = _finish_decode(scheduler, producer)
        assert save.state.boundary_tokens == 192 and save.state.unit_id == original.slot
        assert save.logical_block_ids == (producer.logical_blocks[2],)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    if finish_first != 'borrower':
        assert not _finish_decode(scheduler, borrower)
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('producer_first', [False, True])
@pytest.mark.parametrize('cancelled', [False, True])
def test_producer_stops_in_same_forward_as_borrower_advances(speculative, producer_first, cancelled):
    from unittest.mock import AsyncMock

    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, prefill_last_only=True)
    scheduler = maker.scheduler
    owner = scheduler.state_manager
    producer, _ = _start_decode(maker, 0, 190)
    borrower, _ = _start_decode(maker, 1, 190)
    running = [producer, borrower] if producer_first else [borrower, producer]
    for seq in (producer, borrower):
        _advance_to_checkpoint(scheduler, seq, 192)
        seq.resp = SimpleNamespace(data=None, _input_logprobs=None, first_token_timestamp=0)
    shared = producer.prefix_cache.decode_checkpoint_node
    assert shared is borrower.prefix_cache.decode_checkpoint_node
    pair = shared.state_checkpoint
    assert pair.decode_producer() is producer and pair.deferred_start_block == 2
    assert producer.logical_blocks[2] != borrower.logical_blocks[2]

    # Only the borrower crosses a boundary in this batch. The producer
    # reaches STOPPED before the worker's copy is confirmed on the host.
    for token in range(borrower.num_valid_ids, 256):
        borrower.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(borrower, prealloc_size=8)
    access = owner.submit_decode(tuple(owner.bank_for(seq) for seq in running))
    delta = SimpleNamespace(is_decoding=True, max_q_seqlen=1, seq_length=torch.ones(2), ssm_checkpoint_state_ids=None)
    batch, plan = scheduler.decode_checkpoints.prepare(running, None, delta, access_id=access.access_id)
    assert plan[1].tolist() == [256] and pair.pin_count == 0
    if cancelled:
        # A cancelled producer is already STOPPED when the batch returns.
        scheduler.stop_session(producer.session_id)
    stopped = torch.tensor([seq is producer for seq in running])
    output = BatchedOutputs(next_token_ids=torch.tensor([seq.num_valid_ids for seq in running]),
                            stopped=stopped, stop_pos=stopped.long() - 1, ssm_state_access_id=access.access_id,
                            extra_outputs=SimpleNamespace(draft_token_ids=torch.empty((2, 0), dtype=torch.long)),
                            decode_checkpoint_mask=torch.tensor([True]))
    maker.prefetch_next_inputs = AsyncMock(return_value=(None, None))
    executor = SimpleNamespace(get_output_async=AsyncMock(return_value=output))
    config = EngineLoopConfig(role=EngineRole.Hybrid, defer_decode_store_save=True)
    loop = EngineLoop(None, scheduler, scheduler.state_checkpoints, executor, scheduler.seq_meta.strategy, maker,
                      config, compact_state_manager=owner)
    cache = CacheCheckpointInputs(ssm_state_access_id=access.access_id, decode_save_id=batch)
    asyncio.run(loop._main_loop_get_outputs(running, dict(inputs=None, delta=delta, cache_inputs=cache)))

    assert producer.status == MessageStatus.STOPPED and borrower.status == MessageStatus.RUNNING
    assert borrower.prefix_cache.last_decode_save_step == 256
    if cancelled:
        assert shared.state_checkpoint is None
    else:
        assert shared.state_checkpoint is pair
        save, = scheduler.build_connector_meta([]).save_requests
        assert save.request_id == producer.seq_id and save.state.boundary_tokens == 192
        assert save.state.unit_id == pair.slot and save.logical_block_ids == (producer.logical_blocks[2],)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert not _finish_decode(scheduler, borrower)
    assert not scheduler.kv_save_coordinator.has_pending()
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('cancelled', [0, 1])
def test_cancelled_deferred_owner_does_not_evict_prefill(speculative, cancelled):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, checkpoint_budget=2, store_credits=1)
    scheduler = maker.scheduler
    rows = [_start_decode(maker, i, 190)[0] for i in range(2)]
    for seq in rows:
        _advance_to_checkpoint(scheduler, seq, 192)
    shared = rows[0].prefix_cache.decode_checkpoint_node
    assert shared is rows[1].prefix_cache.decode_checkpoint_node

    # Keep the cancelled Python object alive and reuse its runtime capacity.
    scheduler.end_session(cancelled)
    survivor = rows[1 - cancelled]
    maker.running_seqs = [survivor]
    _advance_to_checkpoint(scheduler, survivor, 256)
    _start_decode(maker, 2, 10)
    _advance_to_checkpoint(scheduler, survivor, 320)
    probe = scheduler.add_session(3).add_sequence(list(range(161)))
    scheduler.block_trie.match(probe)
    assert probe.num_history_ids == 128
    assert shared.state_checkpoint is None
    assert rows[cancelled].prefix_cache.decode_checkpoint_node is None
    _finish_store_maker(maker)


@pytest.mark.parametrize('action', ['finish', 'end', 'stop'])
def test_finished_turn_releases_snapshot_but_keeps_save_lease(action):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, requests=2, store_credits=1)
    scheduler = maker.scheduler
    a, _ = _start_decode(maker, 0, 190)
    b, _ = _start_decode(maker, 1, 190)
    for seq in (a, b):
        _advance_to_checkpoint(scheduler, seq, 192)
    node = a.prefix_cache.decode_checkpoint_node
    (save,) = _finish_decode(scheduler, a)
    if action == 'end':
        scheduler.end_session(a.session_id)
    elif action == 'stop':
        scheduler.stop_session(a.session_id)
    _advance_to_checkpoint(scheduler, b, 256)
    assert node.state_checkpoint is None
    assert save.state.unit_id in scheduler.state_manager._units
    assert scheduler.state_manager.get_num_free_store_saves() == 0
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    assert scheduler.state_manager.get_num_free_store_saves() == 1
    assert save.state.unit_id not in scheduler.state_manager._units
    _finish_store_maker(maker)


def test_aligned_prefill_owner_survives_borrower_advancing():
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, requests=2, store_credits=1)
    scheduler = maker.scheduler
    # B occupies the only credit when A publishes its aligned first state locally.
    b, (pending,) = _start_decode(maker, 1, 190, ack=False)
    a, saves = _start_decode(maker, 0, 192)
    assert not saves
    node = a.prefix_cache.decode_checkpoint_node
    original = node.state_checkpoint
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={pending.save_id}))
    _advance_to_checkpoint(scheduler, b, 192, published=False)
    assert b.prefix_cache.decode_checkpoint_node is None
    _advance_to_checkpoint(scheduler, b, 256)
    assert node.state_checkpoint is original
    (final,) = _finish_decode(scheduler, a)
    assert final.state.unit_id == original.slot and final.state.boundary_tokens == 192
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={final.save_id}))
    _finish_store_maker(maker)


def test_acknowledged_state_leaves_credit_for_another_turn():
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, requests=2, store_credits=1)
    scheduler = maker.scheduler
    a, (prefill,) = _start_decode(maker, 0, 64)
    assert prefill.state.boundary_tokens == 64
    b, _ = _start_decode(maker, 1, 190)
    _advance_to_checkpoint(scheduler, b, 192)
    first = _finish_decode(scheduler, a)
    (second,) = _finish_decode(scheduler, b)
    assert not first
    assert len(second.block_ids) == 1 and second.state.boundary_tokens == 192
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={second.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_confirmed_prefill_has_no_pending_decode_priority(speculative):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, checkpoint_budget=1, store_credits=1)
    scheduler = maker.scheduler
    a, _ = _start_decode(maker, 0, 190)
    _advance_to_checkpoint(scheduler, a, 192)
    # The 64 checkpoint is the ordinary prompt state for AR. Use a prompt
    # with its successor available to produce the same state with MTP.
    b, (saved,) = _start_decode(maker, 1, 64 + int(speculative))
    assert saved.state.boundary_tokens == 64
    unsaved = a.prefix_cache.decode_checkpoint_node
    cached = b.prefix_cache.trie_cursor
    assert scheduler.state_checkpoints._evict_checkpoints([unsaved, cached], 1) == 1
    assert cached.state_checkpoint is None
    (final,) = _finish_decode(scheduler, a)
    assert final.state.boundary_tokens == 192
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={final.save_id}))
    _finish_store_maker(maker)


@pytest.mark.parametrize('prefill_last_only', [False, True])
def test_mtp_replay_only_publishes_prompt_dependencies(prefill_last_only):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(prefill_last_only=prefill_last_only)
    scheduler = maker.scheduler
    seq = scheduler.add_session(0).add_sequence(list(range(192)))
    seq.update_token_ids([192], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids(list(range(193, 208)), draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    if prefill_last_only:
        seq.set_step(64)  # Replay will publish the first 128 prompt tokens.
    else:
        _resume_stored_prefix(scheduler, seq, 128)
    replay = _complete_store_prefill(maker, seq, token=208)
    # The third FA block and state 192 depend on the first generated token.
    assert [(len(s.block_ids), s.state.boundary_tokens) for s in replay] == ([(2, 128)] if prefill_last_only else [])
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(seq))
    _advance_to_checkpoint(scheduler, seq, 256)
    seq.finish()
    scheduler.decode_checkpoints.save_last(seq)
    (save,) = scheduler.build_connector_meta([]).save_requests
    assert save.start_block == 2
    assert save.start_block + len(save.block_ids) == 4 and save.state.boundary_tokens == 256
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    _finish_store_maker(maker)


def test_advancing_decode_preserves_borrowed_prefill_checkpoint():
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker()
    scheduler = maker.scheduler
    a = scheduler.add_session(0).add_sequence(list(range(200)))
    _complete_store_prefill(maker, a)
    node = a.prefix_cache.trie_cursor
    original = node.state_checkpoint
    assert original.step == 192
    a.finish()
    scheduler.end_session(0)
    maker.running_seqs = []

    b = scheduler.add_session(1).add_sequence(list(range(190)))
    _complete_store_prefill(maker, b, token=190)
    assert scheduler.state_manager.promote_to_decode(scheduler.state_manager.bank_for(b))
    _advance_to_checkpoint(scheduler, b, 192, published=False)
    assert b.prefix_cache.decode_checkpoint_node is None
    _advance_to_checkpoint(scheduler, b, 256)
    owned = b.prefix_cache.decode_checkpoint_node
    _advance_to_checkpoint(scheduler, b, 320)
    assert owned.state_checkpoint is None
    assert node.state_checkpoint is original
    b.finish()
    scheduler.end_session(1)
    c = scheduler.add_session(2).add_sequence(list(range(201)))
    scheduler.block_trie.match(c)
    assert c.num_history_ids == 192
    _finish_store_maker(maker)


@pytest.mark.parametrize('compact, previous, replay_end, final_step', [
    (False, 256, 320, None),
    (True, 256, 320, None),
    (True, 256, 320, 320),
    (True, 256, 320, 384),
    # With ten KV blocks the old 320 checkpoint can be evicted, while
    # last_decode_save_step survives. Recompute exports 320 inside 321.
    (True, 320, 321, 320),
])
def test_replayed_prefill_cannot_publish_generated_suffix_early(monkeypatch, compact, previous, replay_end, final_step):
    from tests.pytorch.engine.test_compact_inputs_maker import _maker

    maker = _maker(width=1, requests=1, prefix=True, block_size=64, checkpoint_budget=4,
                   store_role='kv_producer', store_credits=4, budget=4096, compact=compact)
    scheduler = maker.scheduler
    defer = final_step is not None
    for cfg in (scheduler.cache_config, scheduler.seq_meta):
        cfg.prefix_cache_decode_save_first = True
        cfg.prefix_cache_decode_state_interval = 64
        cfg.prefill_save_last_only = False
    scheduler.cache_config.prefix_cache_decode_store_last_only = defer
    coordinator = scheduler.decode_checkpoints
    coordinator.store_last_only = defer
    seq = scheduler.add_session(1).add_sequence(list(range(190)))
    seq.update_token_ids([55], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([56] * (replay_end - 191), mode=UpdateTokenMode.DECODE)
    seq.prefix_cache.last_decode_save_step = previous
    _resume_stored_prefix(scheduler, seq, 128)
    packet = maker._make_forward_inputs(True)
    assert seq.input_end_pos == 190 and packet['inputs'].seq_length.item() == replay_end - 128
    meta = packet['kv_connector_metadata']
    states = [save.state.boundary_tokens for save in meta.save_requests] if meta else []
    assert states == ([] if defer else [320])
    if defer:
        owner = scheduler.state_manager
        ticket = packet['cache_inputs'].ssm_state_access_id
        replay = seq.prefix_cache.pending_save.node
        batch, plan = coordinator.prepare([seq], packet['inputs'], None, access_id=ticket)
        assert plan is None  # prefill already owns the copy
        scheduler.activate_seqs([seq])
        maker.update_running_seqs([seq], packet['inputs'])
        scheduler.state_checkpoints.publish_forward(ticket)
        owner.acknowledge(ticket)
        scheduler.state_checkpoints.complete_forward(ticket)
        assert owner.promote_to_decode(owner.bank_for(seq))
        assert seq.prefix_cache.last_decode_save_step == previous
        seq.update_token_ids([57], mode=UpdateTokenMode.PREFILL)
        coordinator.finish(batch, None)
        assert seq.prefix_cache.decode_checkpoint_node is replay and seq.prefix_cache.last_decode_save_step == 320
        assert not scheduler.kv_save_coordinator.has_pending()
        if final_step == 384:
            _advance_to_checkpoint(scheduler, seq, final_step)
        seq.update_token_ids([60] * (final_step + 16 - seq.num_all_ids), mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        seq.finish()
        coordinator.save_last(seq)
        (save,) = scheduler.build_connector_meta([]).save_requests
        states.append(save.state.boundary_tokens)
        assert states == [final_step] and save.start_block == 2
        if final_step == 320:
            assert save.state.unit_id == replay.state_checkpoint.slot
            _check_final_readback(monkeypatch, save, prefill=_prompt_pages(scheduler, seq, save),
                                  pages={save.block_ids[-1]: 31},
                                  units={replay.state_checkpoint.slot: 32}, expected=(31, 32), mixed=False)
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    scheduler.end_session(1)
    scheduler.reset_cache_after_worker_drain()
    scheduler.shutdown()


@pytest.mark.parametrize('case', ['evicted', 'replaced', 'new_turn', 'cancelled', 'off_interval'])
def test_replay_confirmation_requires_the_original_eligible_checkpoint(case):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False)
    scheduler = maker.scheduler
    if case == 'off_interval':
        for config in (scheduler.cache_config, scheduler.seq_meta):
            config.prefix_cache_decode_state_interval = 128
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    seq.update_token_ids([55] * 130, mode=UpdateTokenMode.PREFILL)
    seq.prefix_cache.last_decode_save_step = 256
    _resume_stored_prefix(scheduler, seq, 128)
    packet = maker._make_forward_inputs(True)
    ticket = packet['cache_inputs'].ssm_state_access_id
    node = seq.prefix_cache.pending_save.node
    candidate = scheduler.decode_checkpoints.prepare([seq], packet['inputs'], None, access_id=ticket)
    scheduler.activate_seqs([seq])
    maker.update_running_seqs([seq], packet['inputs'])
    checkpoints = scheduler.state_checkpoints
    checkpoints.publish_forward(ticket)
    scheduler.state_manager.acknowledge(ticket)
    checkpoints.complete_forward(ticket)
    seq.update_token_ids([57], mode=UpdateTokenMode.PREFILL)
    if case == 'off_interval':
        assert candidate is None
    else:
        batch, plan = candidate
        assert plan is None
        if case == 'evicted':
            checkpoints.release_checkpoint(node)
        elif case == 'replaced':
            # Reuse the same node and unit with a new publication generation.
            node.state_checkpoint = replace(node.state_checkpoint)
        elif case == 'new_turn':
            seq.update_token_ids([77], mode=UpdateTokenMode.INPUTS)
        else:
            scheduler.end_session(seq.session_id)
        scheduler.decode_checkpoints.finish(batch, None)
    assert seq.prefix_cache.decode_checkpoint_node is None
    assert not scheduler.kv_save_coordinator.has_pending()
    _finish_store_maker(maker)


def test_last_only_alone_does_not_enable_decode_publication():
    scheduler = _scheduler(store=True, compact=True, alignment=64, store_last_only=True, save_first=False, interval=0)
    assert not scheduler.cache_config.enable_decode_checkpoints
    assert not scheduler.cache_config.defer_decode_store_save
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    seq.update_token_ids([50], draft_token_ids=[], mode=UpdateTokenMode.PREFILL)
    seq.update_token_ids([51, 52], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq)
    scheduler.decode_checkpoints.save_last(seq)
    assert scheduler.build_connector_meta([]) is None
    scheduler.shutdown()
    with pytest.raises(ValueError, match='requires --enable-prefix-caching'):
        _scheduler(store=True, local=False, compact=True, store_last_only=True)


def _publish_decode_snapshot(scheduler, seq):
    owner = scheduler.state_manager
    owner.allocate(seq)
    assert owner.promote_to_decode(owner.bank_for(seq))
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    access = owner.submit_decode((owner.bank_for(seq),))
    batch, plan = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=4),
                                                       access_id=access.access_id)
    seq.update_token_ids([51, 52], draft_token_ids=[53, 54, 55], mode=UpdateTokenMode.DECODE)
    owner.acknowledge(access.access_id)
    scheduler.decode_checkpoints.finish(batch, torch.ones(plan.size(1), dtype=torch.bool))
    return seq.prefix_cache.decode_checkpoint_node


def test_final_save_rejects_replacement_on_same_trie_node():
    scheduler = _scheduler(store=True, compact=True, alignment=64, store_last_only=True)
    a, b = [scheduler.add_session(i).add_sequence(list(range(190))) for i in range(2)]
    node = _publish_decode_snapshot(scheduler, a)
    assert scheduler.state_checkpoints.evict(1) == 1
    assert _publish_decode_snapshot(scheduler, b) is node
    assert a.prefix_cache.decode_checkpoint_node is None
    assert b.prefix_cache.decode_checkpoint_node.state_checkpoint.step == 192
    scheduler.decode_checkpoints.save_last(a)
    assert scheduler.build_connector_meta([]) is None
    # B kept its private KV. The trie still holds A's page at this boundary.
    assert node.block_id != b.logical_blocks[2]
    scheduler.decode_checkpoints.save_last(b)
    assert scheduler.build_connector_meta([]) is None
    scheduler.shutdown()


def test_legacy_store_rejects_last_only():
    with pytest.raises(ValueError, match='--prefix-cache-decode-store-last-only requires the compact state layout'):
        _scheduler(store=True, compact=False, store_last_only=True)


def _replay(maker, seq, end, other=()):
    scheduler = maker.scheduler
    for token in range(seq.num_valid_ids, end):
        seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    scheduler.preempt_seqs([seq])
    assert scheduler.eviction_helper._reclaim_candidate(seq)
    maker.running_seqs = list(other)
    assert not _complete_store_prefill(maker, seq, token=end)


@pytest.mark.parametrize('speculative', [False, True])
@pytest.mark.parametrize('budget', [1, 2])
def test_shared_pair_never_includes_another_producers_private_suffix(monkeypatch, speculative, budget):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=2, store_credits=1,
                                checkpoint_budget=budget, prefill_last_only=True)
    scheduler = maker.scheduler
    owner = scheduler.state_manager
    a, (prefill,) = _start_decode(maker, 0, 192)
    b, _ = _start_decode(maker, 1, 190)
    _advance_to_checkpoint(scheduler, b, 192)
    _replay(maker, b, 208, [a])
    assert owner.promote_to_decode(owner.bank_for(b))
    for seq in (a, b):
        for token in range(seq.num_valid_ids, 256):
            seq.update_token_ids([token], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
    pages = [int(scheduler.block_manager.get_block_table(seq)[3]) for seq in (a, b)]
    assert pages[0] != pages[1]
    access = owner.submit_decode((owner.bank_for(a), owner.bank_for(b)))
    batch, plan = scheduler.decode_checkpoints.prepare([a, b], None, SimpleNamespace(max_q_seqlen=1),
                                                       access_id=access.access_id)
    # One free unit means only A has state at 256. With two, both can
    # confirm the same pair, but B still cannot relabel its own page.
    assert plan[0].tolist() == list(range(budget))
    for seq in (a, b):
        seq.update_token_ids([256], draft_token_ids=[], mode=UpdateTokenMode.DECODE)
    owner.acknowledge(access.access_id)
    scheduler.decode_checkpoints.finish(batch, torch.ones(budget, dtype=torch.bool))
    saves = _finish_decode(scheduler, b)
    assert len(saves) == budget - 1
    for save in saves:
        scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
    later = _finish_decode(scheduler, a)
    (save,) = saves + later
    assert save.state.boundary_tokens == 256 and save.block_ids[-1] == pages[0]
    assert save.publication_id != prefill.publication_id
    _check_final_readback(monkeypatch, save, prefill=prefill, pages=dict(zip(pages, (11, 22))),
                          units={int(plan[3, 0]): 12}, expected=(11, 12), mixed=False)
    _finish_store_maker(maker)


@pytest.mark.parametrize('speculative', [False, True])
def test_exhausted_credit_skips_the_pair_without_retagging_fa(monkeypatch, speculative):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=speculative, requests=3, store_credits=1, prefill_last_only=True)
    scheduler = maker.scheduler
    a, (prefill,) = _start_decode(maker, 0, 190)
    _advance_to_checkpoint(scheduler, a, 192)
    b, _ = _start_decode(maker, 1, 190)
    _advance_to_checkpoint(scheduler, b, 192)
    _replay(maker, b, 208, [a])
    c = scheduler.add_session(2).add_sequence(list(range(1000, 1140)))
    (pending,) = _complete_store_prefill(maker, c, ack=False)
    assert not _finish_decode(scheduler, b)
    scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={pending.save_id}))
    (final,) = _finish_decode(scheduler, a)
    assert final.state.boundary_tokens == 192 and final.block_ids == (scheduler.block_manager.get_block_table(a)[2],)
    _check_final_readback(monkeypatch, final, prefill=prefill, pages={final.block_ids[-1]: 11},
                          units={final.state.unit_id: 12}, expected=(11, 12), mixed=False)
    _finish_store_maker(maker)


@pytest.mark.parametrize('end', [80, 143])
def test_prefill_confirmation_survives_replay(end):
    from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker

    maker = _decode_store_maker(speculative=False, store_credits=1)
    scheduler = maker.scheduler
    for cfg in (scheduler.cache_config, scheduler.seq_meta):
        cfg.prefix_cache_decode_state_interval = 1024
    seq, (prefill,) = _start_decode(maker, 0, 64)
    assert prefill.state.boundary_tokens == 64
    _replay(maker, seq, end)
    assert not _finish_decode(scheduler, seq)
    assert scheduler.state_manager.get_num_free_store_saves() == 1
    _finish_store_maker(maker)
