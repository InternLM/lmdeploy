# Copyright (c) OpenMMLab. All rights reserved.
"""Prefill interval exports, admission and publication through the engine."""
import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutput, KVConnectorOutputAggregator
from lmdeploy.pytorch.long_context import get_store_interval_checkpoint
from lmdeploy.pytorch.messages import InputEmbeddings
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from tests.pytorch.compact_state_reference import checkpoint_ready
from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _maker


def _interval_maker(**kwargs):
    maker = _maker(block_size=64, store_role='kv_producer', **kwargs)
    paging = maker.scheduler
    paging.cache_config.prefill_save_last_only = paging.seq_meta.prefill_save_last_only = True
    return maker, paging.kv_connector.connector_scheduler


def _advance(maker, seq):
    """Complete one model forward, leaving its Store I/O outstanding."""
    packet = maker._make_forward_inputs(True)
    inputs = packet['inputs']
    assert inputs.history_lengths.tolist() == [seq.num_history_ids]
    metadata = packet['kv_connector_metadata']
    saves = metadata.save_requests if metadata else ()
    maker.scheduler.activate_seqs([seq])
    maker.update_running_seqs([seq], inputs)
    ticket = packet['cache_inputs'].ssm_state_access_id
    maker.state_checkpoints.publish_forward(ticket)
    maker.compact_state_manager.acknowledge(ticket)
    maker.state_checkpoints.complete_forward(ticket)
    return saves


@pytest.mark.parametrize(('budget', 'interval', 'credits', 'max_batches', 'extra_steps'), [
    (128, 256, 3, 2, (256, 512)),
    (128, 256, 3, 1, (256,)),  # Two pending slots, one reserved for the ordinary checkpoint.
    (192, 256, 3, 2, (256, 512)),
    (128, 0, 3, 1, ()),
    (128, 256, 1, 1, ()),
])
def test_interval_snapshots_do_not_advance_kv_watermark(
        monkeypatch, budget, interval, credits, max_batches, extra_steps):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -1)
    monkeypatch.setattr(envs, 'store_checkpoint_interval', interval)
    maker, store = _interval_maker(width=4, budget=budget, requests=max_batches, prefix=True,
                                   checkpoint_budget=2, store_credits=credits)
    paging = maker.scheduler
    seq = paging.add_session(0).add_sequence(list(range(705)))
    depths = []
    try:
        for _ in range((705 + budget - 1) // budget):
            for save in _advance(maker, seq):
                depths.append(save.state.boundary_tokens)
                if depths[-1] < 704:
                    assert not save.block_ids and not save.logical_block_ids and not save.block_hashes
                    assert seq.seq_id not in store._next_save_block
                    assert not seq.prefix_cache.pending_save.is_pending
                else:
                    assert save.start_block == 0 and len(save.block_ids) == 11
        assert depths == [*extra_steps, 704]
        assert store._next_save_block[seq.seq_id] == 11
    finally:
        _finish_store_maker(maker)


def test_interval_leaves_last_optional_unit_for_ordinary_save(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -1)
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 128)
    maker, store = _interval_maker(width=1, budget=128, requests=2, store_credits=3)
    paging, owner = maker.scheduler, maker.compact_state_manager
    donor = owner.allocate_bank(prefill=True)
    held = [checkpoint_ready(owner, donor, depth) for depth in (64, 128)]
    io_ref = owner.retain(held[0], 'store')
    lease = owner.submit_save(io_ref, stream=-1)
    skips = []
    monkeypatch.setattr(store, 'record_compact_save_skips', skips.extend)
    seq = paging.add_session(0).add_sequence(list(range(193)))
    try:
        assert _advance(maker, seq) == ()
        assert owner.get_num_free_store_saves() == 2 and owner.get_num_free_optional() == 1
        assert skips == [(seq.seq_id, 128, 'interval_unit')]
        regular, = _advance(maker, seq)
        assert regular.state.boundary_tokens == 192 and len(regular.block_ids) == 3
    finally:
        owner.complete(lease)
        owner.release_reference(io_ref)
        for ref in held:
            owner.release_reference(ref)
        owner.release_bank(donor)
        _finish_store_maker(maker)


@pytest.mark.parametrize('regular_fails', [False, True])
def test_delayed_interval_completion_survives_cancel(monkeypatch, regular_fails):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -1)
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 128)
    maker, store = _interval_maker(width=1, budget=128, requests=2, store_credits=4)
    paging, owner = maker.scheduler, maker.compact_state_manager
    seq = paging.add_session(0).add_sequence([7] * 449)
    try:
        first, = _advance(maker, seq)
        second, = _advance(maker, seq)
        assert _advance(maker, seq) == ()  # Both interval leases still held despite two free credits.
        regular, = _advance(maker, seq)
        assert store._next_save_block[seq.seq_id] == 7
        assert len(paging.kv_save_coordinator._leases[regular.save_id]) == 7
        aggregator = KVConnectorOutputAggregator(2)
        rank0 = KVConnectorOutput(completed_save_ids={first.save_id}, failed_save_ids={first.save_id})
        paging.update_connector_output(aggregator.aggregate([rank0, None]))
        assert owner.get_num_free_store_saves() == 1
        paging.update_connector_output(KVConnectorOutput(completed_save_ids={regular.save_id},
                                                         failed_save_ids={regular.save_id} if regular_fails else set()))
        assert store._next_save_block[seq.seq_id] == (0 if regular_fails else 7)
        assert regular.save_id not in paging.kv_save_coordinator._leases
        paging.end_session(0)
        assert first.state.unit_id in owner._units and second.state.unit_id in owner._units
        other = paging.add_session(1).add_sequence([8] * 385)
        assert _advance(maker, other) == ()
        assert first.state.unit_id not in owner.bank_for(other).unit_ids
        completed = aggregator.aggregate([None, KVConnectorOutput(completed_save_ids={first.save_id})])
        paging.update_connector_output(completed)
        paging.update_connector_output(completed)
        assert first.state.unit_id not in owner._units
        assert owner.get_num_free_store_saves() == 3 and seq.seq_id not in store._next_save_block
        later, = _advance(maker, other)
        assert later.state.boundary_tokens == 256 and not later.block_ids
        assert other.seq_id not in store._next_save_block
        assert set(store._inflight_saves) == {second.save_id, later.save_id}
    finally:
        _finish_store_maker(maker)  # Draining retires the remaining I/O leases.


def test_interval_checks_only_the_deepest_grid_point(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -1)
    maker, _ = _interval_maker(width=1, budget=640, requests=2, store_credits=3)
    paging = maker.scheduler
    try:
        media = MultiModalData(torch.tensor([1]), start=496, end=560)
        seq = paging.add_session(0).add_sequence(list(range(1025)), multimodals={'image': [media]})
        assert get_store_interval_checkpoint(seq, 0, 256, 256) == 256
        assert get_store_interval_checkpoint(seq, 0, 640, 256) == 0
        embedded = paging.add_session(1).add_sequence(list(range(1025)),
                                                      input_embeddings=[InputEmbeddings(torch.ones(1, 2), 0, 1)])
        assert get_store_interval_checkpoint(embedded, 0, 256, 256) == 0
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize(('keep', 'expected'), [
    (-1, [256, 512, 768, 1024]), (0, [1024]), (1, [768, 1024]),
    (2, [512, 768, 1024]), (3, [256, 512, 768, 1024]),
])
def test_rolling_interval_producers(monkeypatch, keep, expected):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', keep)
    maker, _ = _interval_maker(width=1, budget=128, requests=2, store_credits=4)
    seq = maker.scheduler.add_session(0).add_sequence(list(range(1025)))
    try:
        depths = []
        for _ in range(9):
            for save in _advance(maker, seq):
                depths.append(save.state.boundary_tokens)
                maker.scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        assert depths == expected
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize(('budget', 'expected_grid'), [(4096, [4096]), (8192, [])])
def test_5000_token_prompt_has_at_most_one_4k_grid_save(monkeypatch, budget, expected_grid):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 4096)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=1, budget=budget, requests=1, store_credits=4)
    seq = maker.scheduler.add_session(0).add_sequence([7] * 5000)
    try:
        grid_saves = []
        for _ in range((5000 + budget - 1) // budget):
            for save in _advance(maker, seq):
                if not save.block_ids:
                    grid_saves.append(save.state.boundary_tokens)
                maker.scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        assert grid_saves == expected_grid
    finally:
        _finish_store_maker(maker)
