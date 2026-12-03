# Copyright (c) OpenMMLab. All rights reserved.
import copy

import pytest

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.kv_connector.mooncake.store.rolling import RollingRegistry, prepare_registry
from lmdeploy.pytorch.long_context import rolling_prefill_positions


class Store:
    def __init__(self):
        self.keys = set()
        self.leased = set()

    def batch_remove(self, keys, force):
        assert not force
        result = []
        for key in keys:
            if key in self.keys and key not in self.leased:
                self.keys.remove(key)
                result.append(0)
            else:
                result.append(-706 if key in self.keys else -704)
        return result

    def batch_is_exist(self, keys):
        return [int(key in self.keys) for key in keys]


@pytest.fixture
def registries(monkeypatch):
    monkeypatch.setattr(envs, 'store_checkpoint_interval', 4096)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    prepare_registry(config)
    other = copy.deepcopy(config)
    prepare_registry(other)
    assert other._rolling_store_db == config._rolling_store_db
    return RollingRegistry(config._rolling_store_db), RollingRegistry(other._rolling_store_db)


@pytest.mark.parametrize(('end', 'keep', 'expected'), [
    (4992, 2, (4096, 4992)),
    (4032, 2, (4032,)),
    (103040, 0, (103040,)),
    (20480, -1, (4096, 8192, 12288, 16384, 20480)),
    (103040, 2, (98304, 102400, 103040)),
    (16384, 2, (8192, 12288, 16384)),
    (4097, 4, (4096, 4097)),
    (8192, 1, (4096, 8192)),
    (16385, 3, (8192, 12288, 16384, 16385)),
    (64, 2, (64,)),
    (None, 2, ()),
])
def test_positions(end, keep, expected):
    assert rolling_prefill_positions(end, 4096, keep) == expected


def test_disabled_and_isolated(monkeypatch):
    config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    for interval, keep in [(0, 2), (4096, -1), (4096, 0)]:
        monkeypatch.setattr(envs, 'store_checkpoint_interval', interval)
        monkeypatch.setattr(envs, 'store_checkpoint_keep', keep)
        prepare_registry(config)
        assert config._rolling_store_db is None
    monkeypatch.setattr(envs, 'store_checkpoint_keep', 2)
    other = copy.deepcopy(config)
    prepare_registry(config)
    prepare_registry(other)
    assert RollingRegistry(config._rolling_store_db).namespace != RollingRegistry(other._rolling_store_db).namespace
    with pytest.raises(ValueError, match='single-node'):
        prepare_registry(config, num_nodes=2)
    monkeypatch.setattr(envs, 'store_checkpoint_keep', -2)
    with pytest.raises(ValueError, match='must be -1 or a nonnegative'):
        prepare_registry(config)


def test_success_cancel_and_late_completion(registries):
    a, b = registries
    store = Store()
    def put(h):
        key = h.hex()
        def send():
            store.keys.add(key)
            return True
        a.transfer(h, key, send)
    old = a.begin('session', {64: b'shared', 128: b'old'})
    sibling = b.begin('sibling', {64: b'shared'})
    b.finish(sibling, True)
    a.finish(old, True)
    cancelled = b.begin('session', {64: b'cancelled'})
    pending = a.begin('session', {64: b'late'})
    for digest in (b'shared', b'old', b'cancelled', b'late', b'new'):
        put(digest)
    b.finish(cancelled, False)
    newest = b.begin('session', {64: b'new'})
    b.finish(newest, True)
    b.sweep(store)
    assert store.keys == {h.hex() for h in (b'shared', b'late', b'new')}
    a.finish(pending, True)
    a.sweep(store)
    assert store.keys == {h.hex() for h in (b'shared', b'new')}


def test_shards_readers_transfers_and_native_lease(registries, monkeypatch):
    from lmdeploy.pytorch.kv_connector.mooncake.store import rolling
    a, b = registries
    store = Store()
    clock = [1000.]
    monkeypatch.setattr(rolling.time, 'monotonic', lambda: clock[0])
    def put(k):
        store.keys.add(k)
        return True
    for key in ('tp0', 'tp1'):
        a.transfer(b'h', key, lambda: put(key))
    assert b.reserve_lookup(['tp0', 'tp1'])
    b.sweep(store)
    reader = b.begin(None, {})
    b.bind_read(reader, b'h')
    clock[0] += 61
    b.sweep(store)
    assert store.keys == {'tp0', 'tp1'}
    b.finish(reader, True)
    store.leased.add('tp1')
    def send():
        b.sweep(store)
        assert store.keys == {'tp0', 'tp1'}
        return True
    a.transfer(b'h', 'tp0', send)
    assert store.keys == {'tp0', 'tp1'}
    store.leased = {'tp0'}
    clock[0] += 4
    b.sweep(store)
    assert store.keys == {'tp0'}
    assert not b.reserve_lookup(['tp0', 'tp1'])
    store.leased.clear()
    clock[0] += 61
    a.sweep(store)
    assert not a.reserve_lookup(['tp0'])


def test_failed_transfer_rolls_back_io_hold(registries):
    a, b = registries

    def fail():
        raise RuntimeError('failed copy')

    with pytest.raises(RuntimeError, match='failed copy'):
        a.transfer(b'h', 'key', fail)
    assert not b.reserve_lookup(['key'])
    assert a.transfer(b'h', 'key', lambda: True)
    assert b.reserve_lookup(['key'])


def test_only_state_keys_are_scoped_to_the_registry(registries):
    from dataclasses import replace

    from lmdeploy.pytorch.kv_connector.mooncake.store.data import MooncakeStoreKeyMetadata, build_store_key
    a, _ = registries
    normal = MooncakeStoreKeyMetadata(model_name='model', cache_prefix='prefix', tp_size=1, block_size=64,
                                      routed_experts_shape=(2, 3))
    rolling = replace(normal, rolling_namespace=a.namespace)
    digest = bytes(32)
    assert build_store_key(normal, 0, digest) == build_store_key(rolling, 0, digest)
    assert build_store_key(normal, 0, digest, group_id=2) == build_store_key(rolling, 0, digest, group_id=2)
    assert build_store_key(normal, 0, digest, group_id=1) != build_store_key(rolling, 0, digest, group_id=1)


def test_prefill_and_accepted_decode_share_one_window(registries):
    a, b = registries
    store = Store()

    def write_key(digest):
        def put():
            store.keys.add(digest)
            return True
        a.transfer(digest.encode(), digest, put)

    turn = a.begin('A', {256: b'p', 512: b'q', 640: b'end'}, endpoint=640)
    sibling = b.begin('B', {256: b'p'})
    b.finish(sibling, True)
    for key in ('p', 'q', 'end'):
        write_key(key)
    a.stage_saves([(turn, 1, 768, b'd1', True)])
    write_key('d1')
    b.sweep(store)
    assert store.keys == {'p', 'q', 'end', 'd1'}
    a.finish_save(turn, 1, False, 256, 2)
    b.sweep(store)
    assert store.keys == {'p', 'q', 'end'}

    a.stage_saves([(turn, 2, 768, b'd1', True), (turn, 3, 1024, b'd2', True)])
    write_key('d1')
    write_key('d2')
    a.finish(turn, True)
    # Completion order cannot restore an older grid after a newer one.
    a.finish_save(turn, 3, True, 256, 2)
    a.finish_save(turn, 2, True, 256, 2)
    a.finish_save(turn, 2, True, 256, 2)
    b.sweep(store)
    assert store.keys == {'p', 'end', 'd1', 'd2'}
    other = b.begin('A', {})
    b.finish(other, True)
    b.sweep(store)
    assert store.keys == {'p'}


def test_late_decode_after_new_turn_and_anonymous_completion(registries):
    a, b = registries
    store = Store()
    turn = a.begin('A', {})
    a.stage_saves([(turn, 1, 256, b'late', True)])
    a.finish(turn, True)
    next_turn = b.begin('A', {})
    b.finish(next_turn, True)
    a.transfer(b'late', 'old-key', lambda: True)
    store.keys.add('old-key')
    a.finish_save(turn, 1, True, 256, 1)
    b.sweep(store)
    assert not store.keys

    anon = a.begin(None, {128: b'end', 256: b'old'}, endpoint=128)
    a.stage_saves([(anon, 2, 512, b'new', True)])
    for key in ('end', 'old', 'new'):
        a.transfer(key.encode(), key, lambda: True)
        store.keys.add(key)
    a.finish(anon, True)
    a.finish_save(anon, 2, True, 256, 1)
    b.sweep(store)
    assert store.keys == {'end', 'new'}


def test_reclamation_does_not_renew_native_leases(registries, monkeypatch):
    from lmdeploy.pytorch.kv_connector.mooncake.store import rolling
    a, _ = registries
    clock = [100.]
    monkeypatch.setattr(rolling.time, 'monotonic', lambda: clock[0])
    store = Store()
    store.keys.add('state')
    store.leased.add('state')
    monkeypatch.setattr(store, 'batch_is_exist', lambda keys: pytest.fail('existence probe would renew the lease'))
    a.transfer(b'key', 'state', lambda: True)
    a.transfer(b'missing', 'already-evicted', lambda: True)
    a.sweep(store)
    assert not a.reserve_lookup(['already-evicted'])
    store.leased.clear()
    clock[0] += 4
    a.sweep(store)
    assert not store.keys and not a.reserve_lookup(['state'])
