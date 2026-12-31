# Copyright (c) OpenMMLab. All rights reserved.
"""Prefill interval exports, admission and publication through the engine."""
import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutput, KVConnectorOutputAggregator
from lmdeploy.pytorch.long_context import get_store_interval_checkpoint, store_grid_points
from lmdeploy.pytorch.messages import InputEmbeddings, UpdateTokenMode
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from tests.pytorch.compact_state_reference import checkpoint_ready
from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _maker


def _interval_maker(**kwargs):
    maker = _maker(block_size=64, store_role='kv_producer', **kwargs)
    paging = maker.scheduler
    paging.cache_config.prefill_save_last_only = paging.seq_meta.prefill_save_last_only = True
    paging.seq_meta.store_checkpoint_interval = paging.cache_config.store_checkpoint_interval
    return maker, paging.kv_connector.connector_scheduler


def _advance(maker, seq, *, chunk_lengths=None):
    """Complete one model forward, leaving its Store I/O outstanding."""
    packet = maker._make_forward_inputs(True)
    inputs = packet['inputs']
    assert inputs.history_lengths.tolist() == [seq.num_history_ids]
    if chunk_lengths is not None:
        chunk_lengths.extend(inputs.seq_length.tolist())
    metadata = packet['kv_connector_metadata']
    saves = metadata.save_requests if metadata else ()
    maker.scheduler.activate_seqs([seq])
    maker.update_running_seqs([seq], inputs)
    ticket = packet['cache_inputs'].ssm_state_access_id
    maker.state_checkpoints.publish_forward(ticket)
    maker.compact_state_manager.acknowledge(ticket)
    maker.state_checkpoints.complete_forward(ticket)
    return saves


@pytest.mark.parametrize('release_before_prefill', [False, True])
def test_split_prefill_only_when_interval_save_has_credit(monkeypatch, release_before_prefill):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 4096)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=6, budget=8192, requests=8, store_credits=8)
    paging = maker.scheduler
    try:
        # Two real state-only PUTs remain in flight after their requests end.
        for session_id in (0, 1):
            donor = paging.add_session(session_id).add_sequence([session_id] * 4161)
            save, = _advance(maker, donor)
            assert not save.block_ids and save.state.boundary_tokens == 64
            paging.end_session(session_id)
        if release_before_prefill:
            paging.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))

        seq = paging.add_session(2).add_sequence([2] * 7169)
        chunks = []
        expected = [3072, 4097] if release_before_prefill else [7169]
        saved = []
        for _ in expected:
            ops = _advance(maker, seq, chunk_lengths=chunks)
            saved.extend(op.state.boundary_tokens for op in ops)
        assert chunks == expected
        assert saved == ([3072, 7168] if release_before_prefill else [7168])
    finally:
        _finish_store_maker(maker)


def test_final_only_backend_splits_for_optional_store_boundary(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 1)
    maker, _ = _interval_maker(width=4, budget=512, requests=2, store_credits=8)
    maker.scheduler.seq_meta.compact_prefill_checkpoint_stride = 0
    try:
        seq = maker.scheduler.add_session(0).add_sequence([1] * 321)
        chunks = []
        internal, = _advance(maker, seq, chunk_lengths=chunks)
        endpoint, = _advance(maker, seq, chunk_lengths=chunks)
        assert chunks == [64, 256]
        assert internal.state.boundary_tokens == 64 and not internal.block_ids
        assert endpoint.state.boundary_tokens == 320 and endpoint.block_ids
    finally:
        _finish_store_maker(maker)


def test_interval_split_rechecks_capacity_on_continuation(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=1, budget=768, requests=3, store_credits=8)
    paging = maker.scheduler
    try:
        donor = paging.add_session(0).add_sequence([0] * 321)
        first, = _advance(maker, donor)
        assert first.state.boundary_tokens == 64
        paging.end_session(0)

        seq = paging.add_session(1).add_sequence([1] * 705)
        chunks = []
        internal, = _advance(maker, seq, chunk_lengths=chunks)
        assert internal.state.boundary_tokens == 192
        # Both writes are now in flight. Bypass 448 on the next chunk.
        endpoint, = _advance(maker, seq, chunk_lengths=chunks)
        assert endpoint.state.boundary_tokens == 704
        assert chunks == [192, 513]
    finally:
        _finish_store_maker(maker)


def test_interval_split_leaves_room_for_new_bank_and_ordinary_save(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 128)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=4, budget=256, requests=2, store_credits=3)
    paging, owner = maker.scheduler, maker.compact_state_manager
    donor = owner.allocate_bank(prefill=True)
    held = [checkpoint_ready(owner, donor, depth) for depth in (64, 128)]
    try:
        assert owner.get_num_free_optional() == owner.capacity.bank_width + 1
        seq = paging.add_session(0).add_sequence([0] * 193)
        chunks = []
        endpoint, = _advance(maker, seq, chunk_lengths=chunks)
        assert chunks == [193]
        assert endpoint.state.boundary_tokens == 192
    finally:
        for ref in held:
            owner.release_reference(ref)
        owner.release_bank(donor)
        _finish_store_maker(maker)


@pytest.mark.parametrize('keep', [-1, 2, 0])
@pytest.mark.parametrize(('alignment', 'interval'), [(128, 192), (32, 96)])
def test_store_interval_alignment_with_count_limit(monkeypatch, keep, alignment, interval):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', keep)
    monkeypatch.setattr(envs, 'store_checkpoint_interval', interval)
    maker = _maker(block_size=32, save_alignment=alignment, store_role='kv_producer')
    try:
        config = maker.scheduler.cache_config
        config.prefill_save_last_only = True
        if keep == 0:
            assert config.store_checkpoint_interval == 0
        else:
            with pytest.raises(ValueError, match='align'):
                _ = config.store_checkpoint_interval
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize(('budget', 'interval', 'credits', 'max_batches', 'extra_steps'), [
    (128, 256, 3, 2, (192, 448)),
    (128, 256, 3, 1, (192,)),  # Two pending slots, one reserved for the ordinary checkpoint.
    (192, 256, 3, 2, (192, 448)),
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


def test_internal_prefill_checkpoints_are_store_only(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=1, budget=128, requests=3, prefix=True, checkpoint_budget=4, store_credits=4)
    paging = maker.scheduler
    tokens = list(range(705))
    seq = paging.add_session(0).add_sequence(tokens)
    try:
        assert not paging.cache_config.enable_decode_checkpoints
        saved = []
        for _ in range(6):
            for save in _advance(maker, seq):
                saved.append(save.state.boundary_tokens)
                paging.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
        assert saved == [192, 448, 704]
        for session_id, (prefix, expected_hit) in enumerate(((450, 0), (705, 704)), start=1):
            reader = paging.add_session(session_id).add_sequence(tokens[:prefix] + [999])
            paging.block_trie.match(reader)
            assert reader.num_history_ids == expected_hit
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
        assert skips == [(seq.seq_id, 64, 'interval_unit')]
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


def test_interval_skips_unsafe_media_boundaries(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -1)
    maker, _ = _interval_maker(width=1, budget=640, requests=2, store_credits=3)
    paging = maker.scheduler
    try:
        media = MultiModalData(torch.tensor([1]), start=496, end=560)
        seq = paging.add_session(0).add_sequence(list(range(1025)), multimodals={'image': [media]})
        assert get_store_interval_checkpoint(seq, 0, 256, 256) == 256
        assert get_store_interval_checkpoint(seq, 256, 640, 256) == 0
        embedded = paging.add_session(1).add_sequence(list(range(1025)),
                                                      input_embeddings=[InputEmbeddings(torch.ones(1, 2), 0, 1)])
        assert get_store_interval_checkpoint(embedded, 0, 256, 256) == 0
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize(('keep', 'expected'), [
    (-1, [256, 512, 768, 1024]), (0, [1024]), (1, [768, 1024]),
    (2, [512, 768, 1024]), (3, [256, 512, 768, 1024]),
])
def test_request_local_interval_producers(monkeypatch, keep, expected):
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


@pytest.mark.parametrize(('budget', 'expected_grid'), [(4096, [896]), (8192, [896])])
def test_5000_token_prompt_has_at_most_one_4k_grid_save(monkeypatch, budget, expected_grid):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 4096)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker, _ = _interval_maker(width=1, budget=budget, requests=1, store_credits=4)
    seq = maker.scheduler.add_session(0).add_sequence([7] * 5000)
    try:
        grid_saves = []
        saw_endpoint = False
        for _ in range(4):
            for save in _advance(maker, seq):
                if not save.block_ids:
                    grid_saves.append(save.state.boundary_tokens)
                saw_endpoint |= save.state.boundary_tokens == 4992
                maker.scheduler.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
            if saw_endpoint:
                break
        assert saw_endpoint and grid_saves == expected_grid
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize(('end', 'keep', 'expected'), [
    (4992, 2, (896,)),
    (4032, 2, ()),
    (103040, 0, ()),
    (20480, -1, (4096, 8192, 12288, 16384)),
    (103040, 2, (94848, 98944)),
    (16384, 2, (8192, 12288)),
    (8192, 1, (4096,)),
    (None, 2, ()),
])
def test_prefill_grid_candidates(end, keep, expected):
    assert tuple(store_grid_points(end, 4096, keep)) == expected

@pytest.mark.parametrize(('predecessor', 'expected'), [
    (0, (8128, 12224)), (12032, ()), (12224, ()), (8128, (12224,)), (4032, (8128, 12224)),
])
def test_tail_coverage_strict_distance_and_stop(predecessor, expected):
    assert tuple(store_grid_points(16320, 4096, 2, predecessor)) == expected


@pytest.mark.parametrize(('predecessor', 'expected'), [(0, [192, 448, 704]), (320, [704]), (192, [448, 704])])
def test_remote_coverage_reaches_the_prefill_binder(monkeypatch, predecessor, expected):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker = _maker(width=1, budget=1024, requests=1, block_size=64, store_role='kv_both', store_credits=4)
    paging = maker.scheduler
    store = paging.kv_connector.connector_scheduler
    paging.cache_config.prefill_save_last_only = paging.seq_meta.prefill_save_last_only = True
    paging.seq_meta.store_checkpoint_interval = paging.cache_config.store_checkpoint_interval
    seq = paging.add_session(0).add_sequence(list(range(705)))

    def lookup(req_id, token_len, hashes, *, non_block, recompute_blocks, coverage_limit):
        assert coverage_limit == 448
        return predecessor, predecessor

    monkeypatch.setattr(store.client, 'lookup', lookup)
    monkeypatch.setattr(store.client, 'submit', lambda *a, **k: None)
    try:
        # A local prefix can cover the same tokens without a remote GET. The
        # verified remote S must still affect the state-only publication plan.
        assert store.get_num_new_matched_tokens(seq, predecessor) == (0, False)
        assert seq.prefix_cache.store_prefill_predecessor == predecessor
        seq.set_step(predecessor)
        monkeypatch.setattr(store, 'get_num_new_matched_tokens', lambda *args: (0, False))
        depths = []
        for _ in range(4):
            for save in _advance(maker, seq):
                depths.append(save.state.boundary_tokens)
                assert bool(save.block_ids) == (save.state.boundary_tokens == 704)
                paging.update_connector_output(KVConnectorOutput(completed_save_ids={save.save_id}))
            if depths and depths[-1] == 704:
                break
        assert depths == expected
        store.on_new_request(seq)
        assert seq.prefix_cache.store_prefill_predecessor == 0
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize('defer', [False, True])
@pytest.mark.parametrize('reset', ['recompute', 'new_turn', 'reuse_session', 'finish', 'reject_load'])
def test_split_publication_tracks_producer_lifetime(monkeypatch, reset, defer):
    """Recycled slots and request IDs cannot authenticate a new computation."""
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 0 if defer else 256)
    maker, store = _interval_maker(width=4, requests=1, prefix=True, checkpoint_budget=4)
    paging = maker.scheduler
    paging.cache_config.prefix_cache_decode_save_first = defer
    paging.cache_config.prefix_cache_decode_store_last_only = defer
    owner = maker.compact_state_manager
    try:
        seq = paging.add_session(0).add_sequence(list(range(705)))
        owner.allocate(seq)
        bank = owner.bank_for(seq)
        first = store._compact_publication_id(seq)
        assert store._compact_publication_id(seq) == first
        if reset == 'recompute':
            owner.free(seq)
            owner.allocate(seq)
            assert owner.bank_for(seq) is not bank
            assert owner.bank_for(seq).auxiliary_id == bank.auxiliary_id
        elif reset == 'new_turn':
            store.on_new_request(seq)
        elif reset == 'reuse_session':
            seq.update_token_ids([42], mode=UpdateTokenMode.INPUTS)
        elif reset == 'finish':
            store.request_finished(seq)
        else:
            store.reject_load_result(seq.seq_id)
        second = store._compact_publication_id(seq)
        assert second != first
        assert store._compact_publication_id(seq) == second
    finally:
        _finish_store_maker(maker)


def test_noninterval_saves_keep_independent_publications(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 0)
    maker, store = _interval_maker(width=4, requests=1)
    try:
        seq = maker.scheduler.add_session(0).add_sequence(list(range(705)))
        maker.compact_state_manager.allocate(seq)
        assert store._compact_publication_id(seq) != store._compact_publication_id(seq)
        assert not store._compact_publications
    finally:
        _finish_store_maker(maker)


@pytest.mark.parametrize('local_cache', [False, True])
@pytest.mark.parametrize('defer', [False, True])
def test_failed_store_restore_cannot_replace_an_active_prefill(monkeypatch, local_cache, defer):
    from lmdeploy.pytorch.engine.inputs_maker import EngineRole

    monkeypatch.setattr(envs, 'store_checkpoint_interval', 256)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    maker = _maker(width=1, budget=512, requests=8, block_size=64, store_role='kv_both',
                   store_credits=8, checkpoint_budget=6 if local_cache else 0, prefix=local_cache)
    maker.config.role = EngineRole.Prefill
    paging = maker.scheduler
    store = paging.kv_connector.connector_scheduler
    paging.cache_config.prefill_save_last_only = paging.seq_meta.prefill_save_last_only = True
    paging.seq_meta.store_checkpoint_interval = paging.cache_config.store_checkpoint_interval

    def lookup(request_id, *args, **kwargs):
        return (64, 64) if request_id == short.seq_id else 0

    monkeypatch.setattr(store.client, 'lookup', lookup)
    monkeypatch.setattr(store.client, 'submit', lambda *a, **k: None)

    def advance(seq, parts):
        saves = _advance(maker, seq, chunk_lengths=parts)
        if saves:
            paging.update_connector_output(KVConnectorOutput(completed_save_ids={s.save_id for s in saves}))

    try:
        short = paging.add_session(1).add_sequence([7] * 335)
        chunks = []
        if defer:
            # A deferred lookup remains reusable until a real load fails.
            long = paging.add_session(0).add_sequence([5] * 1201)
            with monkeypatch.context() as ctx:
                ctx.setattr(paging.block_trie.state_checkpoints, 'make_load_state_available', lambda seq: False)
                advance(long, chunks)
            assert paging.num_remote_loading() == 0
            assert short.prefix_cache.store_prefill_predecessor == 64
        else:
            maker._make_forward_inputs(True)
            long = paging.add_session(0).add_sequence([5] * 1201)

        advance(long, chunks)
        assert maker.long_context_chunker.seq is long
        assert paging.num_remote_loading() == 1
        assert short.prefix_cache.store_prefill_predecessor == 64
        # With the remote checkpoint at 64, all remaining tokens fit in
        # one forward. Without it, replay needs an internal save at 64.
        paging.update_connector_output(KVConnectorOutput(finished_receiving={short.seq_id},
                                                         failed_receiving={short.seq_id}))
        assert short.prefix_cache.store_prefill_predecessor == 0
        for _ in range(4 - len(chunks)):
            advance(long, chunks)
        assert chunks == [512, 128, 256, 305]
        assert not maker.long_context_chunker.enabled()
        paging.end_session(0)

        chunks = []
        advance(short, chunks)
        advance(short, chunks)
        assert chunks == [64, 271]
        assert not maker.long_context_chunker.enabled()
    finally:
        _finish_store_maker(maker)
