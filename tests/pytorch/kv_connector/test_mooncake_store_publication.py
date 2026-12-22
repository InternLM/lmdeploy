# Copyright (c) OpenMMLab. All rights reserved.
"""Byte-accurate compact Store protocol tests (no CUDA or native Store
required)."""
import ctypes
import pickle
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutput, KVConnectorOutputAggregator
from lmdeploy.pytorch.kv_connector.mooncake.store.data import (
    MooncakeStoreCompactStateSave,
    MooncakeStoreKeyMetadata,
    MooncakeStoreLoadRequest,
    MooncakeStoreRegistration,
    MooncakeStoreSaveRequest,
    MooncakeStoreStateRegistration,
    build_prefix_block_hashes,
    build_store_key,
)
from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker
from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    _SaveTask,
)


class ByteStore:
    def __init__(self):
        self.data = {}

    def batch_is_exist(self, keys):
        return [int(key in self.data) for key in keys]

    def batch_probe_key(self, keys, *, policy, candidate_size):
        assert policy == 'LastHitOnly' and len(keys) % candidate_size == 0
        return self.batch_is_exist(keys)

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            self.data.setdefault(key, b''.join(ctypes.string_at(p, n) for p, n in zip(ptrs, lengths, strict=True)))
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        results = []
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            value = self.data.get(key)
            if value is None:
                results.append(-1)
                continue
            offset = 0
            for ptr, length in zip(ptrs, lengths, strict=True):
                part = value[offset:offset + length]
                ctypes.memmove(ptr, part, len(part))
                offset += length
            results.append(min(len(value), sum(lengths)))
        return results

    def remove(self, key):
        del self.data[key]


class Fence:
    def synchronize(self):
        pass


class CompactWire:
    """TP2, target+draft group0 and separate state group1, matching DFlash2."""
    def __init__(self, store=None, tp=2):
        self.store = store if store is not None else ByteStore()
        self.metadata = MooncakeStoreKeyMetadata('test', 'publications', tp, 64,
                                                state_schema='compact-state-v1:' + 'a' * 64, tagged_shards=True)
        self.hashes = build_prefix_block_hashes(range(2112), 64)
        self.lookup = object.__new__(MooncakeStoreWorker)
        self.lookup.global_rank = self.lookup.tp_rank = 0
        self.lookup.tp_size = tp
        self.lookup.key_metadata = self.metadata
        self.lookup.store = self.store
        self.lookup._store_routes = False
        self.lookup._cache_config = SimpleNamespace(compact_state_capacity=object(), states_shapes=[True],
                                                   state_lookup_alignment=1024)

    def key(self, rank, block=31, group=1):
        return build_store_key(self.metadata, rank, self.hashes[block], group_id=group)

    def hit(self):
        return self.lookup.lookup(2112, self.hashes, recompute_blocks=1)

    def buffers(self, rank, generation, *, state_slots=4):
        kv = np.full((34,), generation + rank, dtype=np.uint8)
        draft = np.full((34,), generation + rank + 3, dtype=np.uint8)
        state = np.full((state_slots,), generation + rank + 7, dtype=np.uint8)
        tags = np.zeros((35, 16), dtype=np.uint8)
        buffers = (kv, draft, state, tags)
        register = getattr(self.store, 'register_array', None)
        if register:
            for buf in buffers:
                register(buf)
        kwargs = dict(store=self.store, registrations=(
            MooncakeStoreRegistration('target', kv.ctypes.data, kv.nbytes),
            MooncakeStoreRegistration('draft', draft.ctypes.data, draft.nbytes)),
            row_block_sizes=(1, 1), num_gpu_blocks=34, key_metadata=self.metadata,
            global_rank=rank, tp_rank=rank, tp_size=self.metadata.tp_size,
            state_registrations=(MooncakeStoreStateRegistration('state', state.ctypes.data, state.nbytes,
                                                                state_slots, 1),),
            completion_callback=lambda *args, **kwargs: None)
        return buffers, kwargs

    def save(self, rank, generation, start=0, stop=33, boundary=32, *, state_publication_id=None):
        buffers, kwargs = self.buffers(rank, generation)
        sender = KVCacheStoreSendingThread(**kwargs, publication_buffer=buffers[-1][:2], replicate_config=object())
        request = MooncakeStoreSaveRequest(1, 7, start, tuple(range(start, stop)), tuple(range(start, stop)),
                                           self.hashes[start:stop],
                                           state=MooncakeStoreCompactStateSave(1, boundary * 64, stop * 64,
                                                                              self.hashes[boundary - 1]),
                                           publication_id=bytes([generation]) * 16,
                                           state_publication_id=state_publication_id)
        return sender._save(_SaveTask(request, Fence(), time.perf_counter()))

    def load(self, rank):
        buffers, kwargs = self.buffers(rank, 0)
        reader = KVCacheStoreRecvingThread(**kwargs, publication_buffer=buffers[-1])
        success = reader._load(MooncakeStoreLoadRequest(17, tuple(range(32)), self.hashes[:32], 32, state_unit_id=2))
        return success, reader.publication_digest, [int(buffers[i][31 if i < 2 else 2]) for i in range(3)]

    def seed(self):
        for rank in range(self.metadata.tp_size):
            assert self.save(rank, 20, 0, 16, 16)
            assert self.save(rank, 30, 16, 33, 32)


def output(success, digest, **kwargs):
    return KVConnectorOutput(finished_receiving={17}, failed_receiving=set() if success else {17},
                             publication_digests={17: digest} if digest is not None else {}, **kwargs)


def test_compact_publication_normal_multigeneration_blocks():
    wire = CompactWire()
    wire.seed()
    assert wire.hit() == 2048
    loaded = [wire.load(rank) for rank in range(2)]
    assert [row[2] for row in loaded] == [[30, 33, 37], [31, 34, 38]]
    assert all(row[0] for row in loaded) and loaded[0][1] == loaded[1][1]
    result = KVConnectorOutputAggregator(2).aggregate([output(ok, digest) for ok, digest, _ in loaded])
    assert result.finished_receiving == {17} and not result.failed_receiving


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('all_ranks', [False, True])
@pytest.mark.parametrize('strict', [False, True])
def test_state_only_refill_checks_publication_policy_and_tp_consistency(monkeypatch, tp, all_ranks, strict):
    monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', strict)
    wire = CompactWire(tp=tp)
    wire.seed()
    ranks = range(tp) if all_ranks else [tp - 1]
    for rank in ranks:
        wire.store.remove(wire.key(rank))
    assert wire.hit() == 1024
    for rank in ranks:
        assert wire.save(rank, 80, 16, 33, 32)
    assert wire.hit() == 2048  # Lookup is existence-only, the real GET validates publication.
    loaded = [wire.load(rank) for rank in range(tp)]
    for rank in ranks:
        ok, digest, values = loaded[rank]
        assert ok == (not strict)
        assert (digest is None) == strict
        assert values == [30 + rank, 33 + rank, 87 + rank]
    result = KVConnectorOutputAggregator(tp).aggregate([output(ok, digest) for ok, digest, _ in loaded])
    assert result.finished_receiving == {17}
    # Even in relaxed mode, refilling just one TP shard must fail at aggregation.
    assert result.failed_receiving == ({17} if strict or len(ranks) < tp else set())


@pytest.mark.parametrize('block', [0, 17, 31])
def test_cross_rank_refill_rejected_with_skewed_completion(block):
    wire = CompactWire()
    wire.seed()
    wire.store.remove(wire.key(1, block, 0))
    # Refill the state too for the terminal case, so each rank is locally coherent.
    if block == 31:
        wire.store.remove(wire.key(1))
    assert wire.save(1, 80)
    loaded = [wire.load(rank) for rank in range(2)]
    assert all(row[0] for row in loaded)
    assert loaded[0][1] != loaded[1][1]
    agg = KVConnectorOutputAggregator(2)
    assert not agg.aggregate([output(*loaded[0][:2]), None]).finished_receiving
    final = agg.aggregate([None, output(*loaded[1][:2])])
    assert final.finished_receiving == {17} and final.failed_receiving == {17}
    assert not agg._publication_digests


@pytest.mark.parametrize('group', [0, 1])
@pytest.mark.parametrize('damage', ['missing', 'short'])
def test_missing_or_short_publication_cannot_reuse_previous_digest(group, damage):
    wire = CompactWire()
    wire.seed()
    buffers, kwargs = wire.buffers(0, 0)
    reader = KVCacheStoreRecvingThread(**kwargs, publication_buffer=buffers[-1])
    req = MooncakeStoreLoadRequest(17, tuple(range(32)), wire.hashes[:32], 32, state_unit_id=2)
    assert reader._load(req) and reader.publication_digest is not None
    key = wire.key(0, group=group)
    if damage == 'missing':
        wire.store.remove(key)
    else:
        wire.store.data[key] = wire.store.data[key][:-1]
    assert not reader._load(req) and reader.publication_digest is None


def test_publications_unique_across_producers_but_survive_fanout():
    args = dict(save_id=1, request_id=7, start_block=0, block_ids=(1,),
                logical_block_ids=(0,), block_hashes=(b'a' * 32,))
    a, b = MooncakeStoreSaveRequest(**args), MooncakeStoreSaveRequest(**args)
    assert len(a.publication_id) == 16 and a.publication_id != b.publication_id
    assert pickle.loads(pickle.dumps(a)).publication_id == a.publication_id
    meta = CompactWire().metadata
    assert build_store_key(meta, 0, b'a' * 32) != build_store_key(replace(meta, tagged_shards=False), 0, b'a' * 32)


@pytest.mark.parametrize('digests', [(b'a', None), (None, b'a'), (b'a', b'b')])
def test_missing_or_mixed_digest_fails_before_all_ranks_drain(digests):
    agg = KVConnectorOutputAggregator(3)
    assert not agg.aggregate([output(True, digests[0]), None, None]).finished_receiving
    partial = agg.aggregate([None, output(True, digests[1]), None])
    assert partial.failed_receiving == {17} and not partial.finished_receiving
    agg.aggregate([None, None, output(True, digests[0])])
    assert not agg._publication_digests
    agg.clear()
    final = agg.aggregate([output(True, None)] * 3)
    assert not final.failed_receiving  # Legacy connectors still have no publication metadata.


class RoutedCompactWire(CompactWire):
    """Only rank zero has R3 objects; both ranks retain the common digest."""

    def __init__(self, store=None, tp=2):
        super().__init__(store, tp)
        self.metadata = replace(self.metadata, store_routed_experts=True, routed_experts_shape=(1, 1))
        self.lookup.key_metadata = self.metadata
        self.lookup._store_routes = True

    def buffers(self, rank, generation):
        import torch

        buffers, kwargs = super().buffers(rank, generation)
        kwargs['key_metadata'] = replace(self.metadata, routed_experts_shape=(1, 1) if rank == 0 else None)
        if rank == 0:
            kwargs['routed_experts_cache'] = torch.full((34, 64, 1, 1), generation, dtype=torch.uint16)
            buffers = (*buffers[:-1], np.zeros((70, 16), dtype=np.uint8))
        return buffers, kwargs


def test_shared_checkpoint_tag_applies_only_to_state_on_all_ranks(monkeypatch):
    wire = RoutedCompactWire()
    state_id = bytes([91]) * 16
    for rank in range(2):
        assert wire.save(rank, 31, state_publication_id=state_id)
        assert wire.store.data[wire.key(rank, group=1)][-16:] == state_id
        assert wire.store.data[wire.key(rank, group=0)][-16:] == bytes([31]) * 16
    assert wire.store.data[wire.key(0, group=2)][-16:] == bytes([31]) * 16
    monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', False)
    results = [wire.load(rank) for rank in range(2)]
    assert all(row[0] for row in results) and results[0][1] == results[1][1]
    monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', True)
    assert all(not wire.load(rank)[0] for rank in range(2))


def test_compact_publication_output_rank_only_r3_digest():
    wire = RoutedCompactWire()
    wire.seed()
    loaded = [wire.load(rank) for rank in range(2)]
    assert all(row[0] for row in loaded)
    assert loaded[0][1] == loaded[1][1]
    routes = np.array([[[3]]], dtype=np.uint16)
    agg = KVConnectorOutputAggregator(2)
    first = agg.aggregate([output(*loaded[0][:2], routed_experts={17: routes}), None])
    assert not first.finished_receiving and not first.routed_experts
    terminal = agg.aggregate([None, output(*loaded[1][:2])])
    assert not terminal.failed_receiving and terminal.finished_receiving == {17}
    np.testing.assert_array_equal(terminal.routed_experts[17], routes)


def test_compact_publication_mixed_r3_rejected_locally():
    wire = RoutedCompactWire()
    wire.seed()
    metadata = replace(wire.metadata, routed_experts_shape=(1, 1))
    key = build_store_key(metadata, 0, wire.hashes[17], group_id=2)
    del wire.store.data[key]
    assert wire.save(0, 80)
    ok, digest, _ = wire.load(0)
    assert not ok and digest is None


@pytest.mark.parametrize('r3_first', [False, True])
def test_compact_publication_r3_toggle_preserves_both_namespaces(r3_first):
    store = ByteStore()
    wires = [CompactWire(store), RoutedCompactWire(store)]
    first, second = wires[::(-1 if r3_first else 1)]
    first.seed()
    original = dict(store.data)
    assert first.hit() == 2048 and second.hit() == 0
    for generation in (80, 100):
        for rank in range(2):
            assert second.save(rank, generation)
        assert all(store.data[key] == value for key, value in original.items())
        for wire in wires:
            assert wire.hit() == 2048
            loaded = [wire.load(rank) for rank in range(2)]
            result = KVConnectorOutputAggregator(2).aggregate([output(*row[:2]) for row in loaded])
            assert result.finished_receiving == {17} and not result.failed_receiving


@pytest.mark.parametrize('group', [0, 1, 2])
def test_tagged_r3_mode_isolates_all_groups_but_preserves_legacy(group):
    bare = replace(CompactWire().metadata, routed_experts_shape=(1, 1))
    routed = replace(bare, store_routed_experts=True)
    digest = bytes(32)
    for rank in range(2):
        off = build_store_key(bare, rank, digest, group_id=group)
        on = build_store_key(routed, rank, digest, group_id=group)
        assert off != on
        assert '@publication-v2:r3:0@' in off
        assert '@publication-v2:r3:1@' in on
        assert build_store_key(replace(bare, tagged_shards=False), rank, digest, group_id=group) == build_store_key(
            replace(routed, tagged_shards=False), rank, digest, group_id=group)
    if group != 2:
        # Non-output ranks have no R3 tensor, but must use the same mode namespace.
        assert build_store_key(replace(routed, routed_experts_shape=None), 1, digest,
                               group_id=group) == build_store_key(routed, 1, digest, group_id=group)
