# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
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
from lmdeploy.pytorch.kv_connector.factory import prepare_kv_connector_config
from lmdeploy.pytorch.kv_connector.mooncake.store.scheduler import MooncakeStoreScheduler
from lmdeploy.pytorch.long_context import get_decode_save_step
from lmdeploy.pytorch.messages import InputEmbeddings, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy


def _scheduler(local=True, store=False, *, speculative=True, alignment=128, interval=64,
               save_first=True, last_only=True, compact=False, num_gpu_blocks=32,
               state_budget=8, num_state_caches=16, store_role='kv_producer'):
    cache = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=num_gpu_blocks,
                        num_state_caches=num_state_caches, states_shapes=[((2,), torch.float32)],
                        enable_prefix_caching=local, prefix_cache_state_budget=state_budget,
                        prefix_cache_token_lookahead=int(speculative), prefix_cache_block_aligned=True,
                        prefill_save_alignment=alignment, prefill_save_last_only=last_only,
                        prefix_cache_decode_save_first=save_first, prefix_cache_decode_state_interval=interval,
                        mooncake_state_save_slots=2,
                        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                           kv_role=store_role) if store else None)
    if compact:
        cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4 if speculative else 1)
    prepare_kv_connector_config(cache)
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


@pytest.mark.parametrize('cancel', ['new_turn', 'end', 'drain'])
def test_compact_decode_snapshot_survives_cancel_until_forward_completion(cancel):
    scheduler = _scheduler(store=True, compact=True, alignment=64)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    owner.allocate(seq)
    scheduler.block_manager.allocate(seq)
    access = owner.submit_prefill((owner.bank_for(seq),))
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None, access_id=access.access_id)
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
    inputs = SimpleNamespace(is_dummy=False, is_chunk=True, is_last_chunk=False)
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
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None,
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
        inputs, delta = SimpleNamespace(is_dummy=False, is_chunk=False), None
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
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None) is None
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
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None)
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


@pytest.mark.parametrize(('output_length', 'expected_saves'), [
    pytest.param(25, [], id='missing-successor'),
    pytest.param(26, [(26, 384)], id='terminal-boundary'),
    pytest.param(27, [(26, 384)], id='nonterminal-boundary'),
])
def test_store_grid_queues_last_accepted_decode_checkpoint(monkeypatch, output_length, expected_saves):
    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'store_checkpoint_interval', 128)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    scheduler = _scheduler(store=True, store_role='kv_both', compact=True, alignment=64, interval=0, save_first=False)
    seq = scheduler.add_session(0).add_sequence(list(range(359)))
    owner = scheduler.state_manager
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    scheduler.block_manager.allocate(seq, prealloc_size=8)
    seq.activate()
    scheduler.activate_seqs([seq])
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)
    copied = []
    queued = []
    try:
        for output_count in range(2, output_length + 1):
            previous = seq.num_history_ids
            scheduler.block_manager.allocate(seq, prealloc_size=8)
            access = owner.submit_decode((bank,))
            reserved = scheduler.decode_checkpoints.prepare(
                [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
            owner.acknowledge(access.access_id)
            last = output_count == output_length
            seq.update_token_ids([51], draft_token_ids=[] if last else [51, 52, 53],
                                 stop_pos=0 if last else -1, mode=UpdateTokenMode.DECODE)
            # EngineLoop handles the stop token before confirming the worker's checkpoint copy.
            if last:
                seq.finish()
            if reserved is not None:
                batch_id, plan = reserved
                steps = plan[1]
                mask = (previous < steps) & (steps <= seq.num_history_ids)
                copied.extend((output_count, step) for step in steps[mask].tolist())
                scheduler.decode_checkpoints.finish(batch_id, mask)
            metadata = scheduler.build_connector_meta([])
            if metadata and metadata.save_requests:
                queued.extend((output_count, save.state.boundary_tokens) for save in metadata.save_requests)
                scheduler.update_connector_output(KVConnectorOutput(
                    completed_save_ids={save.save_id for save in metadata.save_requests}))
        assert seq.num_new_tokens == output_length
        assert copied == expected_saves
        assert queued == expected_saves
    finally:
        scheduler.end_session(0)
        scheduler.kv_connector.shutdown()


@pytest.mark.parametrize('copied', [None, False, True])
def test_engine_always_prefetches_before_checkpoint_confirmation(copied):
    events = []
    response = {'finished': True}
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

    def confirm(batch_id, actual):
        assert batch_id == 7 and actual is mask
        events.append('confirm')

    loop = EngineLoop.__new__(EngineLoop)
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid)
    loop._sleep_requested = False
    loop.inputs_maker = SimpleNamespace(update_running_seqs=lambda *args: None, prefetch_next_inputs=prefetch)
    loop.state_checkpoints = SimpleNamespace(
        finish_forward_dispatch=lambda *args, **kwargs: None,
        unpin_saves=lambda *args: events.append('unpin'))
    loop.executor = SimpleNamespace(get_output_async=get_output)
    loop.scheduler = SimpleNamespace(decode_checkpoints=SimpleNamespace(finish=confirm),
                                     prefetch_kv_lookups=lambda: events.append('lookup'))
    loop.resp_queue = SimpleNamespace(put_nowait=lambda output: events.append('response'))
    loop._finish_forward_output = finish
    cache_inputs = None if copied is None else CacheCheckpointInputs(decode_save_id=7)
    delta = SimpleNamespace(ssm_checkpoint_state_ids=None)
    asyncio.run(loop._main_loop_get_outputs([object()], dict(inputs=None, delta=delta, cache_inputs=cache_inputs)))
    assert events == (['prefetch', 'lookup', 'output', 'unpin', 'acceptance']
                      + ([] if copied is None else ['confirm']) + ['response'])


@pytest.mark.parametrize('drain', [False, True])
def test_provisional_decode_copy_owns_slots_across_session_end(drain):
    scheduler = _scheduler(store=True)
    seq = scheduler.add_session(0).add_sequence(list(range(256)))
    scheduler.state_manager.allocate(seq)
    scheduler.block_manager.allocate(seq)
    source_slot = seq.logical_state
    batch_id, plan = scheduler.decode_checkpoints.prepare(
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None)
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
        [seq], SimpleNamespace(is_dummy=False, is_chunk=False), None,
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


@pytest.mark.parametrize('save_first', [False, True])
@pytest.mark.parametrize('keep', [-1, 0, 1, 2])
def test_store_grid_and_local_decode_have_independent_boundaries(monkeypatch, save_first, keep):
    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', keep)
    scheduler = _scheduler(local=True, store=True, compact=True, alignment=64,
                           interval=0, save_first=save_first)
    assert scheduler.cache_config.enable_decode_checkpoints == (save_first or keep != 0)
    owner = scheduler.state_manager
    seq = scheduler.add_session(0).add_sequence(list(range(190)))
    owner.allocate(seq)
    bank = owner.bank_for(seq)
    assert owner.promote_to_decode(bank)
    seq.update_token_ids([50], draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.PREFILL)

    for step, want_local, want_store in [(192, save_first, False), (256, False, keep != 0)]:
        seq.update_token_ids([51] * (step - 2 - seq.num_history_ids),
                             draft_token_ids=[51, 52, 53], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq, prealloc_size=8)
        access = owner.submit_decode((bank,))
        reserved = scheduler.decode_checkpoints.prepare(
            [seq], None, SimpleNamespace(max_q_seqlen=4), access_id=access.access_id)
        owner.acknowledge(access.access_id)
        seq.update_token_ids([51, 52, 53], draft_token_ids=[54, 55, 56], mode=UpdateTokenMode.DECODE)
        if want_local or want_store:
            batch_id, plan = reserved
            assert plan[1].tolist() == [step]
            scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
        else:
            assert reserved is None
        metadata = scheduler.build_connector_meta([])
        if want_store:
            save, = metadata.save_requests
            assert save.state.boundary_tokens == step and save.block_ids
            scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        else:
            assert metadata is None or not metadata.save_requests
        assert seq.prefix_cache.last_decode_save_step == (192 if save_first else -1)
