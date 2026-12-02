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
                result.append(-1)
        return result

    def batch_is_exist(self, keys):
        return [int(key in self.keys) for key in keys]


@pytest.fixture
def registries(monkeypatch):
    monkeypatch.setattr(envs, 'store_prefill_checkpoint_interval', 4096)
    monkeypatch.setattr(envs, 'store_prefill_checkpoint_keep', 2)
    config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    prepare_registry(config)
    other = copy.deepcopy(config)
    prepare_registry(other)
    assert other._rolling_store_db == config._rolling_store_db
    return RollingRegistry(config._rolling_store_db), RollingRegistry(other._rolling_store_db)


@pytest.mark.parametrize(('end', 'keep', 'expected'), [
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
    for interval, keep in [(0, 2), (4096, 0)]:
        monkeypatch.setattr(envs, 'store_prefill_checkpoint_interval', interval)
        monkeypatch.setattr(envs, 'store_prefill_checkpoint_keep', keep)
        prepare_registry(config)
        assert config._rolling_store_db is None
    monkeypatch.setattr(envs, 'store_prefill_checkpoint_keep', 2)
    other = copy.deepcopy(config)
    prepare_registry(config)
    prepare_registry(other)
    assert RollingRegistry(config._rolling_store_db).namespace != RollingRegistry(other._rolling_store_db).namespace
    with pytest.raises(ValueError, match='single-node'):
        prepare_registry(config, num_nodes=2)


def test_success_cancel_and_late_completion(registries):
    a, b = registries
    store = Store()
    def put(h):
        key = h.hex()
        def send():
            store.keys.add(key)
            return True
        a.transfer(h, key, send)
    old = a.begin('session', [b'shared', b'old'])
    sibling = b.begin('sibling', [b'shared'])
    b.finish(sibling, True)
    a.finish(old, True)
    cancelled = b.begin('session', [b'cancelled'])
    pending = a.begin('session', [b'late'])
    for digest in (b'shared', b'old', b'cancelled', b'late', b'new'):
        put(digest)
    b.finish(cancelled, False)
    newest = b.begin('session', [b'new'])
    b.finish(newest, True)
    b.sweep(store)
    assert store.keys == {h.hex() for h in (b'shared', b'late', b'new')}
    a.finish(pending, True)
    a.sweep(store)
    assert store.keys == {h.hex() for h in (b'shared', b'new')}


def test_shards_readers_transfers_and_decode_alias(registries, monkeypatch):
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
    reader = b.begin(None, [])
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
    a.transfer(b'h', 'tp0', send, protect=True)
    store.leased.clear()
    clock[0] += 4
    b.sweep(store)
    assert store.keys == {'tp0'}
    assert not b.reserve_lookup(['tp0', 'tp1'])
    store.keys.clear()
    clock[0] += 61
    a.forget_evicted(store)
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
    normal = MooncakeStoreKeyMetadata(model_name='model', cache_prefix='prefix', tp_size=1, block_size=64)
    rolling = replace(normal, rolling_namespace=a.namespace)
    digest = bytes(32)
    assert build_store_key(normal, 0, digest) == build_store_key(rolling, 0, digest)
    assert build_store_key(normal, 0, digest, group_id=1) != build_store_key(rolling, 0, digest, group_id=1)
