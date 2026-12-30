# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import ctypes
import gc
import json
import sys
import threading
import weakref
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, _save_cache_checkpoint
from lmdeploy.pytorch.kv_connector import KVCachePool, KVConnectorOutput
from lmdeploy.pytorch.kv_connector.base import KVConnectorRole
from lmdeploy.pytorch.kv_connector.mooncake.store import worker as worker_module
from lmdeploy.pytorch.kv_connector.mooncake.store import worker_threads as worker_threads_module
from lmdeploy.pytorch.kv_connector.mooncake.store.connector import MooncakeStoreConnector
from lmdeploy.pytorch.kv_connector.mooncake.store.data import (
    DEFAULT_GLOBAL_SEGMENT_SIZE,
    DEFAULT_LOCAL_BUFFER_SIZE,
    MooncakeStoreConfig,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreKeyMetadata,
    MooncakeStoreLoadRequest,
    MooncakeStoreRegistration,
    MooncakeStoreSaveRequest,
    MooncakeStoreStateRegistration,
    MooncakeStoreStateSave,
    build_prefix_block_hashes,
    build_rl_store_cache_prefix,
    build_store_key,
)
from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker


class FakeStore:

    def __init__(
        self,
        *,
        setup_ret=0,
        register_failure_at=None,
        register_error_at=None,
        close_error=None,
        close_ret=0,
        lookup_results=None,
        lookup_error=None,
        existing_keys=None,
        get_results=None,
        get_error=None,
        put_results=None,
        put_error=None,
        put_callback=None,
    ):
        self.setup_ret = setup_ret
        self.register_failure_at = register_failure_at
        self.register_error_at = register_error_at
        self.close_error = close_error
        self.close_ret = close_ret
        self.lookup_results = lookup_results
        self.lookup_error = lookup_error
        self.existing_keys = existing_keys
        self.get_results = get_results
        self.get_error = get_error
        self.put_results = put_results
        self.put_error = put_error
        self.put_callback = put_callback
        self.setup_calls = []
        self.register_calls = []
        self.lookup_calls = []
        self.probe_calls = []
        self.get_calls = []
        self.put_calls = []
        self.close_calls = 0

    def setup(self, *args):
        self.setup_calls.append(args)
        return self.setup_ret

    def register_buffer(self, address, size):
        self.register_calls.append((address, size))
        if len(self.register_calls) == self.register_error_at:
            raise RuntimeError('register failed')
        if len(self.register_calls) == self.register_failure_at:
            return -1
        return 0

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error
        return self.close_ret

    def batch_is_exist(self, keys):
        self.lookup_calls.append(list(keys))
        return self._lookup(keys)

    def batch_probe_key(self, keys, *, policy, candidate_size):
        self.probe_calls.append((list(keys), policy, candidate_size))
        return self._lookup(keys)

    def _lookup(self, keys):
        if self.lookup_error is not None:
            raise self.lookup_error
        if self.existing_keys is not None:
            return [int(key in self.existing_keys) for key in keys]
        if self.lookup_results is None:
            return [0] * len(keys)
        return self.lookup_results

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        self.get_calls.append((list(keys), addresses, sizes))
        if self.get_error is not None:
            raise self.get_error
        if self.get_results is None:
            return [sum(parts) for parts in sizes]
        return self.get_results

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
        self.put_calls.append((list(keys), addresses, sizes, replicate_config))
        if self.put_callback is not None:
            self.put_callback()
        if self.put_error is not None:
            raise self.put_error
        if self.put_results is None:
            return [0] * len(keys)
        return self.put_results


class FakeTensor:

    def __init__(
        self,
        address,
        size=4096,
        *,
        is_cuda=True,
        contiguous=True,
        dtype='torch.uint8',
        device='cuda:0',
        storage_address=None,
        storage_size=None,
    ):
        self._address = address
        self._size = size
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self.dtype = dtype
        self.device = device
        self.shape = (size, )
        self._storage_address = address if storage_address is None else storage_address
        self._storage_size = size if storage_size is None else storage_size

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        return self._size

    def dim(self):
        return len(self.shape)

    def element_size(self):
        return 1

    def data_ptr(self):
        return self._address

    def stride(self, dim=None):
        strides = (1, )
        return strides if dim is None else strides[dim]

    def untyped_storage(self):
        return FakeStorage(self._storage_address, self._storage_size)


class FakeStorage:

    def __init__(self, address, size):
        self._address = address
        self._size = size

    def data_ptr(self):
        return self._address

    def nbytes(self):
        return self._size


class RecordingLogger:

    def __init__(self):
        self.messages = []

    def _record(self, level, message, *args, **kwargs):
        del kwargs
        self.messages.append((level, message % args))

    def debug(self, message, *args, **kwargs):
        self._record('debug', message, *args, **kwargs)

    def info(self, message, *args, **kwargs):
        self._record('info', message, *args, **kwargs)

    def error(self, message, *args, **kwargs):
        self._record('error', message, *args, **kwargs)

    def warning(self, message, *args, **kwargs):
        self._record('warning', message, *args, **kwargs)

    def exception(self, message, *args, **kwargs):
        self._record('exception', message, *args, **kwargs)


class FakeCudaEvent:

    def __init__(self):
        self.record_calls = 0
        self.synchronize_calls = 0

    def record(self):
        self.record_calls += 1

    def synchronize(self):
        self.synchronize_calls += 1


@pytest.fixture(autouse=True)
def fake_worker_cuda_event(monkeypatch):
    # Module-local: compact wire tests import patch_worker_runtime and exercise real GPU fences.
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', FakeCudaEvent)


@pytest.fixture(autouse=True)
def patch_worker_runtime(monkeypatch):
    original_is_tensor = torch.is_tensor
    recording_logger = RecordingLogger()
    monkeypatch.setattr(worker_module, '_get_local_hostname', lambda: '10.0.0.8')
    monkeypatch.setattr(
        worker_module.torch,
        'is_tensor',
        lambda value: isinstance(value, FakeTensor) or original_is_tensor(value),
    )
    monkeypatch.setattr(worker_module, 'logger', recording_logger)
    monkeypatch.setattr(worker_threads_module, 'logger', recording_logger)
    return recording_logger


def write_store_config(tmp_path, name='mooncake.json', **overrides):
    config = {
        'metadata_server': 'P2PHANDSHAKE',
        'master_server_address': '127.0.0.1:50051',
        'protocol': 'rdma',
        'device_name': 'mlx5_0,mlx5_1',
        'mode': 'embedded',
        'global_segment_size': '8GB',
        'local_buffer_size': '512MB',
        'enable_offload': False,
    }
    config.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding='utf-8')
    return path


def make_cache_config(
    config_path=None,
    *,
    block_size=64,
    num_gpu_blocks=1,
    role='kv_both',
    device_type='cuda',
):
    extra_config = {}
    if config_path is not None:
        extra_config['mooncake_config_path'] = str(config_path)
    return CacheConfig(
        max_batches=1,
        block_size=block_size,
        num_cpu_blocks=0,
        num_gpu_blocks=num_gpu_blocks,
        device_type=device_type,
        kv_transfer_config=KVTransferConfig(
            kv_connector='MooncakeStoreConnector',
            kv_role=role,
            kv_connector_extra_config=extra_config,
        ),
    )


def make_worker(tmp_path, store=None, *, role='kv_both', **worker_kwargs):
    path = write_store_config(tmp_path)
    store = store or FakeStore()
    worker = MooncakeStoreWorker(
        make_cache_config(path, role=role),
        store_factory=lambda: store,
        **worker_kwargs,
    )
    return worker, store


@pytest.mark.parametrize('role', ['kv_consumer', 'kv_both', 'kv_producer'])
def test_strict_publication_requires_tags_only_for_state_readers(tmp_path, monkeypatch, role):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_strict_state_publication', True)
    store = FakeStore()
    config = make_cache_config(write_store_config(tmp_path), role=role)
    hybrid = replace(config, states_shapes=[((2,), torch.float32)])
    if role != 'kv_producer':
        with pytest.raises(ValueError, match='requires tagged compact'):
            MooncakeStoreWorker(hybrid, store_factory=lambda: store)
        assert not store.setup_calls
    else:
        MooncakeStoreWorker(hybrid, store_factory=lambda: store).shutdown()
    MooncakeStoreWorker(config, store_factory=FakeStore).shutdown()


def test_selective_lookup_requires_probe_only_for_hybrid_consumers(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', True)
    monkeypatch.delattr(FakeStore, 'batch_probe_key')
    store = FakeStore()
    path = write_store_config(tmp_path)
    config = replace(make_cache_config(path), states_shapes=[((2,), torch.float32)])
    with pytest.raises(RuntimeError, match='batch_probe_key.*LMDEPLOY_MOONCAKE_STORE_SELECTIVE_LEASE=0'):
        MooncakeStoreWorker(config, store_factory=lambda: store)
    assert not store.setup_calls
    config.kv_transfer_config.kv_role = 'kv_producer'
    MooncakeStoreWorker(config, store_factory=lambda: store).shutdown()
    fa_store = FakeStore(lookup_results=[1])
    worker, _ = make_worker(tmp_path, store=fa_store)
    assert worker.lookup(64, build_prefix_block_hashes(range(64), 64)) == 64
    worker.shutdown()


def test_disabled_selective_lease_works_without_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', False)
    monkeypatch.delattr(FakeStore, 'batch_probe_key')
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=64)
    store = FakeStore(lookup_results=[1, 1, 1, 1])
    worker = MooncakeStoreWorker(config, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(128), 64)
    assert worker.lookup(128, hashes) == 128
    assert store.lookup_calls == [[build_store_key(worker.key_metadata, 0, h, group_id=group)
                                   for group in (0, 1) for h in hashes]]
    worker.shutdown()


@pytest.mark.parametrize(('hole', 'recompute', 'expected', 'candidates'), [
    (None, 0, 384, 3), (None, 1, 256, 2), (4, 0, 256, 2), (2, 1, 0, 0), (0, 0, 0, 0),
])
def test_selective_lookup_leases_all_fa_then_reachable_state_groups(
        tmp_path, monkeypatch, hole, recompute, expected, candidates):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', True)
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=128)
    store = FakeStore(existing_keys=set())
    worker = MooncakeStoreWorker(config, tp_size=8, kv_head_replica_num=4, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(384), 64)
    fa = [build_store_key(worker.key_metadata, rank, h) for h in hashes for rank in range(2)]
    states = [build_store_key(worker.key_metadata, rank, h, group_id=1) for h in hashes[1::2] for rank in range(8)]
    store.existing_keys.update(fa + states)
    if hole is not None:
        store.existing_keys.remove(fa[hole * 2 + 1])
    assert worker.lookup(384, hashes, recompute_blocks=recompute, coverage_limit=128) == (expected, min(128, expected))
    assert store.lookup_calls == [fa[:10 if recompute else 12]]
    if candidates:
        assert store.probe_calls == [(states[:8 * candidates], 'LastHitOnly', 8)]
        store.existing_keys.remove(states[8 * candidates - 1])
        assert worker.lookup(384, hashes, recompute_blocks=recompute) == expected - 128
    else:
        assert not store.probe_calls
    worker.shutdown()


@pytest.mark.parametrize('result', [[], [-1], RuntimeError('probe failed')])
def test_selective_lookup_fails_closed_on_state_error(tmp_path, monkeypatch, result):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', True)
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=64)
    store = FakeStore(lookup_results=[1])
    store.batch_probe_key = Mock(side_effect=[result])
    worker = MooncakeStoreWorker(config, store_factory=lambda: store)
    assert worker.lookup(64, build_prefix_block_hashes(range(64), 64), coverage_limit=64) == (0, 0)
    worker.shutdown()


def test_store_config_parses_sizes_and_defaults(tmp_path):
    path = write_store_config(
        tmp_path,
        global_segment_size='1.5GB',
        local_buffer_size='256 kb',
    )
    config = MooncakeStoreConfig.from_file(path)

    assert config.global_segment_size == int(1.5 * 1024**3)
    assert config.local_buffer_size == 256 * 1024

    client_only = MooncakeStoreConfig.from_file(write_store_config(tmp_path, global_segment_size=0))
    assert client_only.global_segment_size == 0

    default_path = tmp_path / 'defaults.json'
    default_path.write_text(
        json.dumps({
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': '127.0.0.1:50051',
        }),
        encoding='utf-8',
    )
    defaults = MooncakeStoreConfig.from_file(default_path)
    assert defaults.global_segment_size == DEFAULT_GLOBAL_SEGMENT_SIZE
    assert defaults.local_buffer_size == DEFAULT_LOCAL_BUFFER_SIZE
    assert defaults.mode == 'embedded'
    assert defaults.enable_offload is False


@pytest.mark.parametrize(
    ('overrides', 'match'),
    [
        ({'mode': 'standalone-store', 'global_segment_size': 0}, 'only embedded'),
        ({'enable_offload': True}, 'does not support SSD'),
        ({'enable_ssd_offload': True}, 'does not support SSD'),
        ({'ssd_offload_path': '/mnt/ssd'}, 'does not support SSD'),
        ({'global_segment_size': -1}, 'global_segment_size'),
        ({'local_buffer_size': 0}, 'local_buffer_size'),
        ({'enable_offload': 'false'}, 'must be a boolean'),
        ({'enable_ssd_offload': 'false'}, 'must be a boolean'),
        ({'ssd_offload_path': []}, 'must be a string'),
        ({'metadata_server': ''}, 'metadata_server'),
        ({'master_server_address': ''}, 'master_server_address'),
        ({'protocol': 'nvmeof'}, 'protocol'),
        ({'device_name': []}, 'device_name'),
    ],
)
def test_store_config_rejects_unsupported_or_invalid_values(tmp_path, overrides, match):
    path = write_store_config(tmp_path, **overrides)

    with pytest.raises((TypeError, ValueError), match=match):
        MooncakeStoreConfig.from_file(path)


@pytest.mark.parametrize(
    ('contents', 'error_type', 'match'),
    [
        ('not-json', json.JSONDecodeError, None),
        ('[]', TypeError, 'JSON object'),
        ('{"metadata_server":"P2PHANDSHAKE","master_server_address":"master","local_buffer_size":1.5}',
         TypeError, 'size type'),
        ('{"metadata_server":"P2PHANDSHAKE","master_server_address":"master",'
         '"global_segment_size":"12XB"}', ValueError, 'invalid Mooncake size'),
    ],
)
def test_store_config_rejects_malformed_json(contents, error_type, match, tmp_path):
    path = tmp_path / 'invalid.json'
    path.write_text(contents, encoding='utf-8')

    with pytest.raises(error_type, match=match):
        MooncakeStoreConfig.from_file(path)


def test_explicit_config_path_precedes_environment(tmp_path, monkeypatch):
    explicit_path = write_store_config(tmp_path, name='explicit.json', metadata_server='explicit')
    env_path = write_store_config(tmp_path, name='env.json', metadata_server='environment')
    monkeypatch.setenv('MOONCAKE_CONFIG_PATH', str(env_path))
    store = FakeStore()

    worker = MooncakeStoreWorker(make_cache_config(explicit_path), store_factory=lambda: store)

    assert worker.store_config.metadata_server == 'explicit'
    assert store.setup_calls[0][1] == 'explicit'
    worker.shutdown()


def test_environment_config_path_is_fallback(tmp_path, monkeypatch):
    env_path = write_store_config(tmp_path, metadata_server='environment')
    monkeypatch.setenv('MOONCAKE_CONFIG_PATH', str(env_path))
    store = FakeStore()

    worker = MooncakeStoreWorker(make_cache_config(), store_factory=lambda: store)

    assert worker.store_config.metadata_server == 'environment'
    worker.shutdown()


def test_missing_config_path_fails_before_store_creation(monkeypatch):
    monkeypatch.delenv('MOONCAKE_CONFIG_PATH', raising=False)
    created = False

    def create_store():
        nonlocal created
        created = True
        return FakeStore()

    with pytest.raises(ValueError, match='Mooncake config path is required'):
        MooncakeStoreWorker(make_cache_config(), store_factory=create_store)
    assert created is False


def test_explicit_device_backend_must_match_engine_device(tmp_path):
    path = write_store_config(tmp_path)
    config = make_cache_config(path, device_type='ascend')
    config.kv_transfer_config.kv_connector_extra_config['device_backend'] = 'cuda'
    created = False

    def create_store():
        nonlocal created
        created = True
        return FakeStore()

    with pytest.raises(ValueError, match="device_backend='cuda'.*engine device 'ascend'"):
        MooncakeStoreWorker(config, store_factory=create_store)
    assert created is False


def test_mooncake_import_is_lazy_and_has_actionable_error(tmp_path, monkeypatch):
    path = write_store_config(tmp_path)
    monkeypatch.setitem(sys.modules, 'mooncake', None)

    with pytest.raises(ImportError, match='mooncake-transfer-engine'):
        MooncakeStoreWorker(make_cache_config(path))


def test_store_create_setup_and_close_are_logged_with_ranks(tmp_path, patch_worker_runtime):
    path = write_store_config(tmp_path)
    store = FakeStore()

    worker = MooncakeStoreWorker(
        make_cache_config(path),
        global_rank=9,
        tp_rank=3,
        tp_size=8,
        store_factory=lambda: store,
    )

    assert store.setup_calls == [(
        '10.0.0.8',
        'P2PHANDSHAKE',
        8 * 1024**3,
        512 * 1024**2,
        'rdma',
        'mlx5_0,mlx5_1',
        '127.0.0.1:50051',
    )]
    worker.shutdown()
    assert {level for level, _ in patch_worker_runtime.messages} == {'info'}
    messages = [message for _, message in patch_worker_runtime.messages]
    for operation in ('create', 'setup', 'close'):
        assert any(f'interaction before: operation={operation}' in message for message in messages)
        assert any(f'interaction after: operation={operation}' in message for message in messages)
    assert all('global_rank=9 tp_rank=3 tp_size=8' in message for message in messages)


@pytest.mark.parametrize('setup_result', [-1, None])
def test_setup_failure_propagates_without_cleanup(tmp_path, setup_result):
    path = write_store_config(tmp_path)
    store = FakeStore(setup_ret=setup_result)

    with pytest.raises(RuntimeError, match='setup failed'):
        MooncakeStoreWorker(make_cache_config(path), store_factory=lambda: store)

    assert store.close_calls == 0


def test_registers_99_logical_glm_cache_rows(tmp_path, patch_worker_runtime):
    worker, store = make_worker(tmp_path, global_rank=7, tp_rank=2, tp_size=8)
    rows = {
        **{
            f'mla.layer.{index}': FakeTensor(
                0x100000 + index * 0x1000,
                storage_address=0x100000,
                storage_size=78 * 0x1000,
            )
            for index in range(78)
        },
        **{
            f'dsa.layer.{index}': FakeTensor(
                0x200000 + index * 0x1000,
                storage_address=0x200000,
                storage_size=21 * 0x1000,
            )
            for index in range(21)
        },
    }
    worker.register_kv_caches(rows)

    assert len(store.register_calls) == 99
    assert store.register_calls[0] == (0x100000, 4096)
    assert store.register_calls[-1] == (0x200000 + 20 * 0x1000, 4096)
    messages = [message for _, message in patch_worker_runtime.messages]
    before = [message for message in messages if 'interaction before: operation=register_buffer' in message]
    after = [message for message in messages if 'interaction after: operation=register_buffer' in message]
    assert len(before) == 99
    assert len(after) == 99
    assert 'global_rank=7 tp_rank=2 tp_size=8 index=99/99' in before[-1]
    assert any('registration complete: global_rank=7 tp_rank=2 tp_size=8 '
               'backing_storages=2 registered_regions=99' in message
               for message in messages)
    worker.shutdown()


def test_sequence_values_are_flattened_to_rows(tmp_path):
    worker, store = make_worker(tmp_path)
    rows = [FakeTensor(0x1000), FakeTensor(0x2000)]

    worker.register_kv_caches({'main': rows})

    assert store.register_calls == [(0x1000, 4096), (0x2000, 4096)]
    worker.shutdown()


def test_lookup_server_starts_after_registration_only_on_local_tp_rank_zero(tmp_path):
    rank_zero_worker, _ = make_worker(tmp_path, global_rank=2, tp_rank=0, tp_size=2)
    rank_one_worker, _ = make_worker(tmp_path, global_rank=3, tp_rank=1, tp_size=2)

    assert rank_zero_worker.lookup_server is None
    assert rank_one_worker.lookup_server is None

    rank_zero_worker.register_kv_caches({'row': FakeTensor(0x1000)})
    rank_one_worker.register_kv_caches({'row': FakeTensor(0x2000)})

    assert rank_zero_worker.lookup_server is not None
    assert rank_zero_worker.lookup_server.thread.is_alive()
    assert rank_one_worker.lookup_server is None

    rank_zero_worker.shutdown()
    rank_one_worker.shutdown()


def test_producer_worker_does_not_start_lookup_server(tmp_path):
    worker, _ = make_worker(tmp_path, role='kv_producer')

    worker.register_kv_caches({'row': FakeTensor(0x1000)})

    assert worker.lookup_server is None
    assert worker.kv_recv_thread is None
    assert worker.kv_send_thread is not None
    worker.shutdown()


@pytest.mark.parametrize(
    ('replica_num', 'unique_ranks'),
    [(1, 8), (4, 2), (8, 1)],
)
@pytest.mark.parametrize('recompute_blocks', [0, 1])
def test_lookup_expands_unique_kv_namespaces_block_major(
    tmp_path,
    replica_num,
    unique_ranks,
    recompute_blocks,
):
    store = FakeStore(lookup_results=[1] * (3 * unique_ranks))
    worker, _ = make_worker(
        tmp_path,
        store=store,
        tp_size=8,
        kv_head_replica_num=replica_num,
    )
    block_hashes = build_prefix_block_hashes(range(192), 64)

    assert worker.lookup(192, block_hashes, recompute_blocks=recompute_blocks) == 192 - recompute_blocks * 64
    assert store.lookup_calls == [[
        build_store_key(worker.key_metadata, rank, block_hashes[block_index])
        for block_index in range(3)
        for rank in range(unique_ranks)
    ]]
    worker.shutdown()


@pytest.mark.parametrize('recompute_blocks', [0, 1])
def test_lookup_requires_all_namespaces_and_a_contiguous_prefix(tmp_path, recompute_blocks):
    store = FakeStore(lookup_results=[1, 1, 1, 0, 1, 1])
    worker, _ = make_worker(
        tmp_path,
        store=store,
        tp_size=8,
        kv_head_replica_num=4,
    )

    assert worker.lookup(192, build_prefix_block_hashes(range(192), 64),
                         recompute_blocks=recompute_blocks) == 64 - recompute_blocks * 64
    worker.shutdown()


@pytest.mark.parametrize('selective', [False, True])
@pytest.mark.parametrize(('state_boundaries', 'missing_key', 'expected'), [
    pytest.param((128, 256), None, 256, id='full-hit'),
    pytest.param((256,), None, 256, id='only-last-state'),
    pytest.param((128,), None, 128, id='earlier-state'),
    pytest.param((), None, 0, id='fa-only'),
    pytest.param((64, 192), None, 0, id='states-outside-save-alignment'),
    pytest.param((128, 256), (1, 7, 256), 128, id='last-state-missing-one-tp-rank'),
    pytest.param((128, 256), (0, 1, 192), 128, id='fa-interior-hole'),
    pytest.param((128, 256), (0, 1, 64), 0, id='fa-first-interval-hole'),
])
def test_hybrid_lookup_finds_joint_boundary(tmp_path, state_boundaries, missing_key, expected, selective, monkeypatch):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', selective)
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=128)
    store = FakeStore(existing_keys=set())
    worker = MooncakeStoreWorker(config, tp_size=8, kv_head_replica_num=4, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(320), 64)
    fa_keys = [build_store_key(worker.key_metadata, rank, h) for h in hashes for rank in range(2)]
    store.existing_keys.update(fa_keys)
    store.existing_keys.update(
        build_store_key(worker.key_metadata, rank, hashes[end // 64 - 1], group_id=1)
        for end in state_boundaries for rank in range(8))
    if missing_key is not None:
        group, rank, end = missing_key
        store.existing_keys.remove(build_store_key(worker.key_metadata, rank, hashes[end // 64 - 1], group_id=group))

    assert worker.lookup(320, hashes) == expected
    # The 320-token tail is outside the last possible checkpoint at 256.
    state_keys = [build_store_key(worker.key_metadata, rank, hashes[index], group_id=1)
                  for index in (1, 3) for rank in range(8)]
    if selective:
        assert store.lookup_calls == [fa_keys[:8]]
        # A missing FA shard cuts off all state candidates at and beyond its block.
        if missing_key is not None and missing_key[0] == 0:
            state_keys = state_keys[:(missing_key[2] - 1) // 128 * 8]
        assert store.probe_calls == ([(state_keys, 'LastHitOnly', 8)] if state_keys else [])
    else:
        assert store.lookup_calls == [fa_keys[:8] + state_keys]
        assert not store.probe_calls
    predecessor = 128 if expected and 128 in state_boundaries else 0
    assert worker.lookup(320, hashes, coverage_limit=192) == (expected, predecessor)
    if predecessor:
        store.existing_keys.remove(build_store_key(worker.key_metadata, 6, hashes[1], group_id=1))
        assert worker.lookup(320, hashes, coverage_limit=192) == (expected if expected > 128 else 0, 0)
    worker.shutdown()


@pytest.mark.parametrize(('interval', 'boundary'), [(0, 256), (192, 448), (192, 512), (1024, 1280)])
def test_hybrid_lookup_finds_relative_and_retry_boundaries(tmp_path, interval, boundary):
    config = replace(make_cache_config(write_store_config(tmp_path)), states_shapes=[((2,), torch.float32)],
                     prefill_save_alignment=256, prefix_cache_decode_state_interval=interval,
                     prefix_cache_decode_save_first=True)
    store = FakeStore(existing_keys=set())
    worker = MooncakeStoreWorker(config, tp_size=2, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(boundary + 64), 64)
    store.existing_keys.update(build_store_key(worker.key_metadata, rank, h) for h in hashes for rank in range(2))
    store.existing_keys.update(
        build_store_key(worker.key_metadata, rank, hashes[end // 64 - 1], group_id=1)
        for end in (256, boundary) for rank in range(2))
    assert worker.lookup(boundary + 64, hashes) == boundary
    # Save policy changes timing, not the payload identity or lookup namespace.
    worker._cache_config = replace(config, prefix_cache_decode_save_first=False, prefill_save_last_only=True)
    assert worker.lookup(boundary + 64, hashes) == boundary
    assert store.lookup_calls[0] == store.lookup_calls[1]
    if worker_module._envs.mooncake_store_selective_lease:
        assert store.probe_calls[0] == store.probe_calls[1]
    worker.shutdown()


@pytest.mark.parametrize(('token_len', 'hash_count', 'expected'), [
    (127, 5, 0),
    (320, 1, 0),
    (320, 3, 128),
    (192, 5, 128),
])
def test_hybrid_lookup_limits_candidates_by_tokens_and_hashes(tmp_path, token_len, hash_count, expected):
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=128)
    store = FakeStore(existing_keys=set())
    worker = MooncakeStoreWorker(config, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(320), 64)
    store.existing_keys.update(build_store_key(worker.key_metadata, 0, h) for h in hashes[:2])
    store.existing_keys.add(build_store_key(worker.key_metadata, 0, hashes[1], group_id=1))

    assert worker.lookup(token_len, hashes[:hash_count]) == expected
    assert len(store.lookup_calls) == int(expected > 0)
    worker.shutdown()


@pytest.mark.parametrize(('fa_tokens', 'state_boundaries', 'expected_hits'), [
    (256, (128, 256), (256, 128)),
    (320, (128, 256), (256, 256)),
    (256, (256,), (256, 0)),
    (192, (128, 256), (128, 128)),
    (128, (128,), (128, 0)),
    (384, (128, 384), (384, 128)),
])
@pytest.mark.parametrize('save_alignment', [64, 128])
def test_hybrid_lookup_rewinds_fa_before_selecting_an_existing_state(
        tmp_path, fa_tokens, state_boundaries, expected_hits, save_alignment):
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=save_alignment)
    store = FakeStore(existing_keys=set())
    worker = MooncakeStoreWorker(config, tp_size=8, kv_head_replica_num=4, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(384), 64)
    store.existing_keys.update(build_store_key(worker.key_metadata, rank, h)
                               for h in hashes[:fa_tokens // 64] for rank in range(2))
    store.existing_keys.update(
        build_store_key(worker.key_metadata, rank, hashes[end // 64 - 1], group_id=1)
        for end in state_boundaries for rank in range(8))

    for recompute_blocks, expected in enumerate(expected_hits):
        assert worker.lookup(384, hashes, recompute_blocks=recompute_blocks) == expected
    # Each lookup checks all FA blocks in a single batch.
    assert len(store.lookup_calls) == 2
    worker.shutdown()


@pytest.mark.parametrize(
    'store',
    [
        FakeStore(lookup_results=[1]),
        FakeStore(lookup_error=RuntimeError('lookup failed')),
    ],
)
@pytest.mark.parametrize('hybrid', [False, True])
def test_lookup_external_errors_fail_closed(tmp_path, store, hybrid):
    worker, _ = make_worker(
        tmp_path,
        store=store,
        tp_size=8,
        kv_head_replica_num=4,
    )
    if hybrid:
        worker._cache_config.states_shapes = [((2,), torch.float32)]
        worker._cache_config.prefill_save_alignment = 128

    assert worker.lookup(128, build_prefix_block_hashes(range(128), 64)) == 0
    worker.shutdown()


def test_store_key_uses_lmdeploy_namespace_without_unsupported_geometry():
    metadata = MooncakeStoreKeyMetadata(
        model_name='test-model',
        cache_prefix='tenant-a',
        tp_size=8,
        block_size=4,
        kv_head_replica_num=4,
    )
    block_hash = build_prefix_block_hashes(range(4), 4)[0]

    assert build_store_key(metadata, 1, block_hash) == (
        f'tenant-a@test-model@tp_rank:1@group:0@{block_hash.hex()}')


def test_lookup_server_start_failure_propagates_without_cleanup(tmp_path, monkeypatch):
    worker, store = make_worker(tmp_path)

    def fail_to_start(*args, **kwargs):
        raise RuntimeError('lookup bind failed')

    monkeypatch.setattr(worker_module, 'LookupKeyServer', fail_to_start)
    with pytest.raises(RuntimeError, match='lookup bind failed'):
        worker.register_kv_caches({'row': FakeTensor(0x1000)})

    assert store.register_calls == [(0x1000, 4096)]
    assert store.close_calls == 0
    assert worker.store is store
    assert worker.lookup_server is None


def test_empty_registration_mapping_fails_fast(tmp_path):
    worker, store = make_worker(tmp_path)

    with pytest.raises(ValueError, match='No KV cache rows'):
        worker.register_kv_caches({})

    assert store.register_calls == []
    worker.shutdown()


def test_register_failure_propagates_without_cleanup(tmp_path):
    store = FakeStore(register_failure_at=3)
    worker, _ = make_worker(tmp_path, store=store)
    rows = {f'row.{index}': FakeTensor(0x1000 + index * 0x1000) for index in range(5)}

    with pytest.raises(RuntimeError, match="'row.2'.*return code -1"):
        worker.register_kv_caches(rows)

    assert len(store.register_calls) == 3
    assert store.close_calls == 0
    assert worker.store is store


def test_registers_state_pools_as_whole_storages_without_block_alignment(tmp_path):
    path = write_store_config(tmp_path)
    store = FakeStore()
    worker = MooncakeStoreWorker(
        make_cache_config(path, num_gpu_blocks=4, role='kv_producer'),
        global_rank=0,
        tp_rank=0,
        tp_size=1,
        store_factory=lambda: store,
    )
    state_pool = KVCachePool(
        FakeTensor(0x2000, size=7, storage_address=0x3000, storage_size=11),
        entry_axis=0,
        transfer_ranges=((0, 1),),
    )
    duplicate_state_pool = KVCachePool(
        FakeTensor(0x2100, size=5, storage_address=0x3000, storage_size=11),
        entry_axis=0,
    )

    worker.register_kv_caches(
        {'row': FakeTensor(0x1000, size=8)},
        state_cache_pools=(state_pool, duplicate_state_pool,
                           KVCachePool(FakeTensor(0x4000), entry_axis=0, transfer_ranges=())),
    )

    assert store.register_calls == [(0x1000, 8), (0x3000, 11)]
    assert worker._registered_state_regions == (
        MooncakeStoreStateRegistration(
            name='state_pool.0',
            address=0x3000,
            size=11,
            slot_count=7,
            slot_size=1,
            transfer_ranges=((0, 1),),
        ), )
    worker.shutdown()


def test_register_exception_propagates_without_cleanup(tmp_path):
    store = FakeStore(register_error_at=2)
    worker, _ = make_worker(tmp_path, store=store)
    rows = {f'row.{index}': FakeTensor(0x1000 + index * 0x1000) for index in range(3)}

    with pytest.raises(RuntimeError, match='register failed'):
        worker.register_kv_caches(rows)

    assert len(store.register_calls) == 2
    assert store.close_calls == 0
    assert worker.store is store


def test_registration_rejects_non_cuda_noncontiguous_and_empty_rows(tmp_path):
    worker, store = make_worker(tmp_path)

    with pytest.raises(ValueError, match='CUDA tensor'):
        worker.register_kv_caches({'cpu': torch.empty(4)})
    with pytest.raises(ValueError, match='contiguous'):
        worker.register_kv_caches({'strided': FakeTensor(0x1000, contiguous=False)})

    assert store.register_calls == []
    assert worker.store is store
    worker.shutdown()


def test_async_load_writes_allocated_blocks_and_reports_partial_failure(tmp_path):
    path = write_store_config(tmp_path)
    store = FakeStore(get_results=[0, -1])
    worker = MooncakeStoreWorker(
        make_cache_config(path, num_gpu_blocks=4),
        global_rank=1,
        tp_rank=5,
        tp_size=8,
        kv_head_replica_num=4,
        store_factory=lambda: store,
    )
    worker.register_kv_caches({
        'row.0': FakeTensor(0x1000, size=400),
        'row.1': FakeTensor(0x2000, size=800),
    })
    block_hashes = build_prefix_block_hashes(range(128), 64)
    request = MooncakeStoreLoadRequest(
        request_id=19,
        block_ids=(3, 1),
        block_hashes=block_hashes,
    )

    worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request, )))
    worker.kv_recv_thread.request_queue.join()

    assert worker.get_finished() == KVConnectorOutput(
        finished_receiving={19},
        failed_receiving={19},
    )
    assert worker.get_finished() == KVConnectorOutput()
    assert store.get_calls == [(
        [
            build_store_key(worker.key_metadata, 1, block_hash)
            for block_hash in block_hashes
        ],
        [
            [0x1000 + 3 * 100, 0x2000 + 3 * 200],
            [0x1000 + 1 * 100, 0x2000 + 1 * 200],
        ],
        [[100, 200], [100, 200]],
    )]
    worker.shutdown()


def test_async_load_writes_target_and_mtp_cache_rows(tmp_path, monkeypatch):
    path = write_store_config(tmp_path)
    store = FakeStore()
    worker = MooncakeStoreWorker(
        make_cache_config(path, num_gpu_blocks=4, role='kv_consumer'),
        global_rank=1,
        tp_rank=0,
        tp_size=1,
        store_factory=lambda: store,
    )
    # This test exercises the receiver without depending on the optional
    # lookup RPC endpoint. Registration order is the payload contract: target
    # rows are followed by MTP rows in the same multi-buffer value.
    monkeypatch.setattr(worker, '_start_lookup_server', lambda: None)
    worker.register_kv_caches({
        'target.k': FakeTensor(0x1000, size=400),
        'target.v': FakeTensor(0x2000, size=800),
        'mtp.k': FakeTensor(0x3000, size=600),
        'mtp.v': FakeTensor(0x4000, size=1000),
    })
    block_hashes = build_prefix_block_hashes(range(128), 64)
    request = MooncakeStoreLoadRequest(
        request_id=27,
        block_ids=(3, 1),
        block_hashes=block_hashes,
    )

    worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request, )))
    assert worker.kv_recv_thread is not None
    worker.kv_recv_thread.request_queue.join()

    assert worker.get_finished() == KVConnectorOutput(finished_receiving={27})
    assert store.get_calls == [(
        [
            build_store_key(worker.key_metadata, 0, block_hash)
            for block_hash in block_hashes
        ],
        [
            [0x1000 + 3 * 100, 0x2000 + 3 * 200, 0x3000 + 3 * 150, 0x4000 + 3 * 250],
            [0x1000 + 1 * 100, 0x2000 + 1 * 200, 0x3000 + 1 * 150, 0x4000 + 1 * 250],
        ],
        [[100, 200, 150, 250], [100, 200, 150, 250]],
    )]
    worker.shutdown()


@pytest.mark.parametrize('replicas', [1, 2])
def test_paired_flash_draft_shards_roundtrip_bytes_and_missing_rank(tmp_path, monkeypatch, replicas,
                                                                 patch_worker_runtime):
    """CPU transfer oracle, not a real Mooncake/GPU integration test.

    Replica=2 is the old MLA-only negative control: it loses draft shard B. Replica=1 keeps both joint objects even
    though target bytes are identical.
    """
    class ByteStore(FakeStore):
        def __init__(self):
            super().__init__(existing_keys=set())
            self.values = {}

        def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
            for key, ptrs, lengths in zip(keys, addresses, sizes):
                self.values[key] = [ctypes.string_at(p, n) for p, n in zip(ptrs, lengths)]
                self.existing_keys.add(key)
            return [0] * len(keys)

        def batch_get_into_multi_buffers(self, keys, addresses, sizes):
            for key, ptrs, lengths in zip(keys, addresses, sizes):
                for ptr, n, value in zip(ptrs, lengths, self.values[key]):
                    assert len(value) == n
                    ctypes.memmove(ptr, value, n)
            return [0] * len(keys)

    store = ByteStore()
    path = write_store_config(tmp_path)
    monkeypatch.setattr(MooncakeStoreWorker, '_start_lookup_server', lambda _: None)
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', FakeCudaEvent)
    workers, buffers = [], []
    hashes = build_prefix_block_hashes(range(64), 64)
    try:
        for rank in range(2):
            target = ctypes.create_string_buffer(b'T' * 256, 256)
            draft = ctypes.create_string_buffer(bytes([65 + rank]) * 256, 256)
            buffers.append((target, draft))
            worker = MooncakeStoreWorker(make_cache_config(path, num_gpu_blocks=4),
                global_rank=rank, tp_rank=rank, tp_size=2, kv_head_replica_num=replicas,
                store_factory=lambda: store, replicate_config=object())
            workers.append(worker)
            worker.register_kv_caches({'target': FakeTensor(ctypes.addressof(target), size=256),
                                       'mtp.draft': FakeTensor(ctypes.addressof(draft), size=256)})
            request = MooncakeStoreSaveRequest(save_id=rank, request_id=rank, start_block=0,
                block_ids=(1,), logical_block_ids=(1,), block_hashes=hashes)
            worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(request,)))
            worker.kv_send_thread.request_queue.join()
        assert workers[0].lookup(64, hashes) == 64, '\n'.join(
            message for level, message in patch_worker_runtime.messages if level in ('error', 'exception'))
        if replicas == 1:
            key = build_store_key(workers[1].key_metadata, 1, hashes[0])
            store.existing_keys.remove(key)
            assert workers[0].lookup(64, hashes) == 0  # An entire draft shard is missing.
            store.existing_keys.add(key)
        for rank, worker in enumerate(workers):
            target, draft = buffers[rank]
            ctypes.memset(ctypes.addressof(target), 0, 256)
            ctypes.memset(ctypes.addressof(draft), 0, 256)
            request = MooncakeStoreLoadRequest(request_id=rank + 10, block_ids=(2,), block_hashes=hashes)
            worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request,)))
            worker.kv_recv_thread.request_queue.join()
            assert target.raw[128:192] == b'T' * 64
            expected = bytes([65 + (rank if replicas == 1 else 0)]) * 64
            assert draft.raw[128:192] == expected
            assert target.raw[:128] == draft.raw[:128] == bytes(128)
    finally:
        for worker in workers:
            worker.shutdown()


@pytest.mark.parametrize('fa_exists', [False, True])
@pytest.mark.parametrize('boundary', [320, 512])
def test_hybrid_save_keeps_group_zero_format_and_writes_every_state_rank(tmp_path, monkeypatch, fa_exists, boundary):
    metadata = MooncakeStoreKeyMetadata('model', 'prefix', 8, 64, kv_head_replica_num=4)
    hashes = build_prefix_block_hashes(range(512), 64)
    request = MooncakeStoreSaveRequest(1, 2, 0, tuple(range(8)), tuple(range(8)), hashes,
                                      state=MooncakeStoreStateSave(1, 3, boundary))
    written = []
    for rank in range(8):
        store = FakeStore()
        completed = []
        sender = worker_threads_module.KVCacheStoreSendingThread(
            store=store, registrations=(MooncakeStoreRegistration('fa', 0x1000, 512),),
            row_block_sizes=(64,), num_gpu_blocks=8, key_metadata=metadata, global_rank=rank, tp_rank=rank,
            tp_size=8, completion_callback=lambda save_id, success: completed.append((save_id, success)),
            replicate_config=object(),
            state_registrations=(MooncakeStoreStateRegistration('state', 0x2000, 64, 4, 16),))
        state_key = f'prefix@model@tp_rank:{rank}@group:1@{hashes[boundary // 64 - 1].hex()}'
        entries = sender._owned_entries(request)
        # Exercise both orders: a state entry need not follow the FA entries.
        if rank % 2:
            entries.reverse()
        monkeypatch.setattr(sender, '_owned_entries', lambda request, entries=entries: entries)
        store.lookup_results = [0 if entry.key == state_key else int(fa_exists) for entry in entries]
        sender.start()
        sender.add_request(request, FakeCudaEvent())
        sender.close()
        assert completed == [(1, True)]
        keys, addresses, sizes, _ = store.put_calls[0]
        state_index = keys.index(state_key)
        assert addresses[state_index] == [0x2000 + 3 * 16]
        assert sizes[state_index] == [16]
        written.extend(keys)
    expected_states = {build_store_key(metadata, rank, hashes[boundary // 64 - 1], group_id=1) for rank in range(8)}
    expected_fa = set() if fa_exists else {
        f'prefix@model@tp_rank:{rank}@group:0@{block_hash.hex()}' for rank in range(2) for block_hash in hashes}
    assert len(written) == len(expected_states | expected_fa)
    assert set(written) == expected_states | expected_fa

    # Query the actual save keys, including FA already present before this save.
    existing_keys = set(written) | {
        build_store_key(metadata, rank, h) for h in hashes for rank in range(2)}
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=64)
    config.kv_transfer_config.kv_connector_extra_config.update(model_name='model', cache_prefix='prefix')
    worker = MooncakeStoreWorker(config, tp_size=8, kv_head_replica_num=4,
                                store_factory=lambda: FakeStore(existing_keys=existing_keys))
    assert worker.lookup(512, hashes) == boundary
    worker.shutdown()


@pytest.mark.parametrize('put_result', [0, -1])
def test_hybrid_sender_reads_frozen_snapshot_across_all_pool_rows(put_result):
    conv = torch.zeros((4, 6), dtype=torch.uint8)
    recurrent = torch.zeros((2, 4, 5), dtype=torch.uint8)
    conv[1] = torch.arange(6)
    recurrent[:, 1] = torch.arange(10).reshape(2, 5) + 10
    expected = bytes(conv[1].tolist()) + bytes(recurrent[:, 1].flatten().tolist())
    engine = object.__new__(StateCacheEngine)
    engine.compact_plan = None
    engine.cache_config = SimpleNamespace(num_state_caches=4)
    engine._cache_tensors = [conv, recurrent]
    engine._slot_tensors = ((conv, 0), (recurrent, 1))
    engine._checkpoint_slot_tensors = engine._slot_tensors
    _save_cache_checkpoint(SimpleNamespace(is_dummy=False),
                           CacheCheckpointInputs(state_save_plan=((1,), (3,))), None, engine)
    conv[1].fill_(99)
    recurrent[:, 1].fill_(99)
    event = FakeCudaEvent()
    store = FakeStore(lookup_results=[1, 0], put_results=[put_result])
    observed = []
    completed = []
    sender = worker_threads_module.KVCacheStoreSendingThread(
        store=store, registrations=(MooncakeStoreRegistration('fa', 0x1000, 64),), row_block_sizes=(64,),
        num_gpu_blocks=1, key_metadata=MooncakeStoreKeyMetadata('model', '', 1, 64),
        global_rank=0, tp_rank=0, tp_size=1,
        completion_callback=lambda save_id, success: completed.append((save_id, success)), replicate_config=object(),
        state_registrations=(
            MooncakeStoreStateRegistration('conv', conv.data_ptr(), conv.numel(), 4, 6),
            MooncakeStoreStateRegistration('recurrent', recurrent.data_ptr(), recurrent.numel(), 4, 5)))

    def read_snapshot():
        _, addresses, sizes, _ = store.put_calls[-1]
        actual = b''.join(ctypes.string_at(address, size) for address, size in zip(addresses[0], sizes[0]))
        observed.append((event.synchronize_calls, actual))

    store.put_callback = read_snapshot
    sender.start()
    request = MooncakeStoreSaveRequest(0, 0, 0, (0,), (0,), (bytes(32),),
                                      state=MooncakeStoreStateSave(1, 3, 64))
    sender.add_request(request, event)
    sender.close()
    assert completed == [(0, put_result >= 0)]
    assert observed == [(1, expected)]
    assert store.put_calls[0][2] == [[6, 5, 5]]


def test_async_save_waits_for_forward_and_writes_only_owned_missing_blocks(
    tmp_path,
    monkeypatch,
):
    path = write_store_config(tmp_path)
    event = FakeCudaEvent()
    replicate_config = object()

    def assert_forward_is_ready():
        assert event.synchronize_calls == 1

    store = FakeStore(
        lookup_results=[0, 1],
        put_results=[0],
        put_callback=assert_forward_is_ready,
    )
    worker = MooncakeStoreWorker(
        make_cache_config(path, num_gpu_blocks=4),
        global_rank=1,
        tp_rank=3,
        tp_size=4,
        kv_head_replica_num=2,
        store_factory=lambda: store,
        replicate_config=replicate_config,
    )
    worker.register_kv_caches({
        'row.0': FakeTensor(0x1000, size=400),
        'row.1': FakeTensor(0x2000, size=800),
    })
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', lambda: event)
    block_hashes = build_prefix_block_hashes(range(320), 64)
    request = MooncakeStoreSaveRequest(
        save_id=23,
        request_id=19,
        start_block=1,
        block_ids=(3, 2, 1, 0),
        logical_block_ids=(13, 12, 11, 10),
        block_hashes=block_hashes[1:5],
    )

    worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(request, )))
    worker.kv_send_thread.request_queue.join()

    # tp_rank=3 owns KV-head shard 1 and replica phase 1, so absolute
    # blocks 1 and 3 are queried. The second key already exists.
    expected_keys = [
        build_store_key(worker.key_metadata, 1, block_hashes[index])
        for index in (1, 3)
    ]
    assert store.lookup_calls == [expected_keys]
    assert store.put_calls == [(
        [expected_keys[0]],
        [[0x1000 + 3 * 100, 0x2000 + 3 * 200]],
        [[100, 200]],
        replicate_config,
    )]
    assert event.record_calls == 1
    assert event.synchronize_calls == 1
    assert worker.get_finished() == KVConnectorOutput(completed_save_ids={23})
    assert worker.get_finished() == KVConnectorOutput()
    worker.shutdown()


@pytest.mark.parametrize('failure_stage', ['lookup', 'put', 'partial_put'])
def test_async_save_failure_is_a_terminal_completion(
    tmp_path,
    monkeypatch,
    failure_stage,
):
    path = write_store_config(tmp_path)
    event = FakeCudaEvent()
    store = FakeStore(
        lookup_results=[0],
        lookup_error=(RuntimeError('lookup failed')
                      if failure_stage == 'lookup' else None),
        put_results=([-1] if failure_stage == 'partial_put' else None),
        put_error=(RuntimeError('put failed')
                   if failure_stage == 'put' else None),
    )
    worker = MooncakeStoreWorker(
        make_cache_config(path, num_gpu_blocks=2),
        global_rank=1,
        store_factory=lambda: store,
        replicate_config=object(),
    )
    worker.register_kv_caches({'row': FakeTensor(0x1000, size=200)})
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', lambda: event)
    request = MooncakeStoreSaveRequest(
        save_id=29,
        request_id=7,
        start_block=0,
        block_ids=(1, ),
        logical_block_ids=(9, ),
        block_hashes=build_prefix_block_hashes(range(64), 64),
    )

    worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(request, )))
    worker.kv_send_thread.request_queue.join()

    assert event.record_calls == 1
    assert event.synchronize_calls == 1
    assert len(store.put_calls) == (0 if failure_stage == 'lookup' else 1)
    assert worker.get_finished() == KVConnectorOutput(completed_save_ids={29}, failed_save_ids={29})
    worker.shutdown()


def test_shutdown_is_idempotent_and_propagates_close_error(tmp_path):
    store = FakeStore(close_error=RuntimeError('close failed'))
    worker, _ = make_worker(tmp_path, store=store)

    with pytest.raises(RuntimeError, match='close failed'):
        worker.shutdown()
    worker.shutdown()

    assert store.close_calls == 1
    assert worker.store is None


def test_agent_drains_and_closes_fabric_store(tmp_path, monkeypatch, patch_worker_runtime):
    finalized = []
    shutdown_order = []
    put_started = threading.Event()
    allow_put = threading.Event()
    shutdown_started = threading.Event()

    def put():
        put_started.set()
        assert allow_put.wait(timeout=10)
        shutdown_order.append('put')

    def close_lookup():
        shutdown_order.append('lookup')
        shutdown_started.set()

    class Cyclic:

        def __init__(self):
            self.self_ref = self

        def __del__(self):
            finalized.append('cyclic')

    class FabricStore(FakeStore):

        def setup(self, **kwargs):
            self.setup_calls.append(kwargs)
            return 0

        def close(self):
            shutdown_order.append('store')
            return super().close()

    # Created before shutdown: gc.freeze() used to make it uncollectable forever.
    cycle = Cyclic()
    del cycle

    monkeypatch.setenv('ASCEND_ENABLE_USE_FABRIC_MEM', '1')
    monkeypatch.setitem(sys.modules, 'torch_npu', ModuleType('torch_npu'))
    npu = SimpleNamespace(current_device=lambda: 0, device=lambda _: nullcontext(), Event=FakeCudaEvent)
    monkeypatch.setattr(torch, 'npu', npu, raising=False)
    monkeypatch.setattr(worker_module, '_load_mooncake_store_factory', lambda: lambda: FabricStore(put_callback=put))
    monkeypatch.setattr(worker_threads_module, '_new_replicate_config', lambda: object())
    path = write_store_config(tmp_path, protocol='ascend', global_segment_size='8GB')
    config = make_cache_config(path, role='kv_producer', device_type='ascend')
    config.kv_transfer_config.kv_connector_extra_config['device_backend'] = 'ascend'
    owner = SimpleNamespace(kv_connector=MooncakeStoreConnector(KVConnectorRole.WORKER, config))
    worker = owner.kv_connector.connector_worker
    store_ref = weakref.ref(worker.store)
    worker.register_kv_caches({'kv': FakeTensor(0x1000, size=64)})
    worker.lookup_server = SimpleNamespace(close=close_lookup)
    sender = worker.kv_send_thread
    request = MooncakeStoreSaveRequest(save_id=1, request_id=2, start_block=0, block_ids=(0,),
                                       logical_block_ids=(1,), block_hashes=build_prefix_block_hashes(range(64), 64))
    worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(request,)))

    shutdown = threading.Thread(target=BaseModelAgent._shutdown_kv_connector, args=(owner,), daemon=True)
    shutdown.start()
    try:
        assert put_started.wait(timeout=10)
        assert shutdown_started.wait(timeout=10)
        assert shutdown_order == ['lookup']
    finally:
        allow_put.set()
        shutdown.join(timeout=10)

    assert not shutdown.is_alive()
    assert not sender.is_alive()
    assert owner.kv_connector is None
    assert shutdown_order == ['lookup', 'put', 'store']
    assert worker.get_finished() == KVConnectorOutput(completed_save_ids={1})
    messages = [message for _, message in patch_worker_runtime.messages]
    assert any('interaction after: operation=close' in message for message in messages)

    del worker, sender
    gc.collect()
    assert store_ref() is None
    assert finalized == ['cyclic'], 'unrelated cycles must stay collectable'


class BytesStore(FakeStore):

    def __init__(self):
        super().__init__()
        self.values = {}

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
        for key, parts, lengths in zip(keys, addresses, sizes):
            self.values[key] = [ctypes.string_at(p, n) for p, n in zip(parts, lengths)]
        return super().batch_put_from_multi_buffers(keys, addresses, sizes, replicate_config)

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        for key, parts, lengths in zip(keys, addresses, sizes):
            values = self.values[key]
            assert list(map(len, values)) == lengths
            for address, value in zip(parts, values):
                ctypes.memmove(address, value, len(value))
        return super().batch_get_into_multi_buffers(keys, addresses, sizes)


@pytest.mark.parametrize('layout', ['packed', 'layer_major', 'projected'])
def test_hybrid_save_load_roundtrip_restores_all_rank_local_bytes(layout):
    store = BytesStore()
    metadata = MooncakeStoreKeyMetadata('model', 'prefix', 4, 4, kv_head_replica_num=2)
    hashes = build_prefix_block_hashes(range(16), 4)
    rank_caches = []
    for rank in range(4):
        # Group 0 includes target rows and MTP rows. Group 1 retains every
        # speculative conv/recurrent ring entry (num_spec_tokens=3).
        fa = [torch.arange(6 * width, dtype=torch.uint8).reshape(6, width) + rank // 2
              for width in (5, 7, 3)]
        if layout in ('packed', 'projected'):
            recurrent_offset = 48 if layout == 'projected' else 28
            pool = torch.zeros((4, recurrent_offset + 64), dtype=torch.uint8)
            conv = pool[:, :28].view(torch.float16).reshape(4, 2, 7)
            recurrent = pool[:, recurrent_offset:].view(torch.float32).reshape(4, 4, 2, 2)
            ranges = ((0, 28), (recurrent_offset, 64)) if layout == 'projected' else None
            state_pools = [(pool, recurrent_offset + 64, ranges)]
        else:
            conv_pool = torch.zeros((2, 4, 2, 7), dtype=torch.float16)
            recurrent_pool = torch.zeros((2, 4, 4, 2, 2), dtype=torch.float32)
            conv, recurrent = conv_pool.transpose(0, 1), recurrent_pool.transpose(0, 1)
            state_pools = [(conv_pool, 28, None), (recurrent_pool, 64, None)]
        for state in (conv, recurrent):
            state[3].copy_(torch.arange(state[3].numel()).reshape(state[3].shape) + rank * 100)
        registrations = tuple(MooncakeStoreRegistration(name, t.data_ptr(), t.numel())
                              for name, t in zip(('target.k', 'target.v', 'mtp.kv'), fa))
        state_registrations = tuple(
            MooncakeStoreStateRegistration(str(i), t.data_ptr(), t.numel() * t.element_size(), 4, size, ranges)
            for i, (t, size, ranges) in enumerate(state_pools))
        kwargs = dict(store=store, registrations=registrations, row_block_sizes=(5, 7, 3), num_gpu_blocks=6,
                      key_metadata=metadata, global_rank=rank, tp_rank=rank, tp_size=4,
                      state_registrations=state_registrations)
        completed = []
        sender = worker_threads_module.KVCacheStoreSendingThread(
            **kwargs, completion_callback=lambda save_id, success: completed.append((save_id, success)),
            replicate_config=object())
        sender.start()
        sender.add_request(MooncakeStoreSaveRequest(
            rank, rank, 0, (0, 1, 2, 3), (0, 1, 2, 3), hashes,
            state=MooncakeStoreStateSave(1, 3, 16)), FakeCudaEvent())
        sender.close()
        assert completed == [(rank, True)]
        rank_caches.append((fa, conv, recurrent, state_pools, kwargs))

    for rank, (fa, conv, recurrent, state_pools, kwargs) in enumerate(rank_caches):
        if layout == 'projected':
            # Omitted bytes differ from the saved pool. Loading must leave
            # them intact while restoring conv/recurrent into another slot.
            state_pools[0][0][:, 28:48].fill_(255)
        expected_fa = [t[:4].clone() for t in fa]
        for t in fa:
            t.fill_(255)
        conv[1].fill_(99)
        recurrent[1].fill_(99)
        untouched = [t.clone() for t in (conv, recurrent)]
        completed = []
        receiver = worker_threads_module.KVCacheStoreRecvingThread(
            **kwargs, completion_callback=lambda request_id, success: completed.append((request_id, success)))
        receiver.start()
        receiver.add_request(MooncakeStoreLoadRequest(rank, (5, 3, 1, 4), hashes, 4, state_slot=2))
        receiver.close()
        assert completed == [(rank, True)]
        for actual, expected in zip(fa, expected_fa):
            torch.testing.assert_close(actual[[5, 3, 1, 4]], expected)
            assert (actual[[0, 2]] == 255).all()
        for actual, before in zip((conv, recurrent), untouched):
            torch.testing.assert_close(actual[2], before[3])
            torch.testing.assert_close(actual[[0, 1, 3]], before[[0, 1, 3]])
        if layout == 'projected':
            assert (state_pools[0][0][:, 28:48] == 255).all()
            assert store.get_calls[-1][2][-1] == [28, 64]
        assert store.get_calls[-1][0] == [build_store_key(metadata, rank // 2, h) for h in hashes] + [
            build_store_key(metadata, rank, hashes[-1], group_id=1)]
    assert len(store.get_calls) == 4


@pytest.mark.parametrize('replay_len', [None, 8, 16, 32])
@pytest.mark.parametrize('cache_dtype', [torch.float8_e4m3fn, torch.bfloat16])
def test_glm_mtp_store_roundtrip_restores_joint_cache_without_raw_tails(tmp_path, monkeypatch, replay_len, cache_dtype):
    import lmdeploy.pytorch.engine.cache_engine.state as state_module
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.backends.default.cache import DefaultCacheBackend
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder
    from lmdeploy.pytorch.engine.cache_engine import CacheEngine
    from lmdeploy.pytorch.engine.cache_engine.layout import PackedStateCacheLayout
    from lmdeploy.pytorch.engine.cache_engine.schema import (
        BlockCacheGeometry,
        BlockCacheRequestContext,
        build_model_block_cache_tensor_specs,
    )
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMTPAttention
    from lmdeploy.pytorch.nn.kpool import KPoolIndexer

    class HostCacheTensor(torch.Tensor):
        # BytesStore copies host memory; keep the real tensor layout while
        # exposing it through the worker's CUDA-only registration interface.
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr('lmdeploy.pytorch.configurations.deepseek_v2.flash_mla_available', lambda: True)
    monkeypatch.setattr(state_module, '_allocate_state_caches',
                        lambda specs, num_caches, device: PackedStateCacheLayout(tuple(specs)).allocate(
                            num_caches, device='cpu'))
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', FakeCudaEvent)
    monkeypatch.setattr(MooncakeStoreWorker, '_start_lookup_server', lambda self: None)
    hf_config = Glm5NextConfig(text_config=dict(
        num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'],
        linear_num_heads=2, linear_head_dim=8, index_head_dim=8))
    model_config = Glm5NextModelConfigBuilder.build(
        hf_config, num_spec_tokens=3, enable_replayssm=replay_len is not None,
        replayssm_buffer_len=replay_len or 16)
    config = replace(make_cache_config(write_store_config(tmp_path), num_gpu_blocks=3),
                     states_shapes=model_config.states_shapes, num_state_caches=4,
                     mooncake_state_save_slots=1, prefill_save_alignment=64,
                     enable_replayssm=replay_len is not None, replayssm_buffer_len=replay_len or 16)
    states = StateCacheEngine(config, model_config)
    indexer = SimpleNamespace(index_kpool=4, head_dim=8, cache_dtype=cache_dtype, paged_bf16_cache=False)
    draft = SimpleNamespace(_TOKEN_CACHE=Glm5NextMTPAttention._TOKEN_CACHE, indexer=indexer)
    context = BlockCacheRequestContext(BlockCacheGeometry(64, 64))
    requests = (KPoolIndexer.get_block_cache_requests(indexer, context) * 2
                + Glm5NextMTPAttention.get_block_cache_requests(draft, context))
    specs = build_model_block_cache_tensor_specs(model_config, config, world_size=1, block_requests=requests)
    # One target DSA layer and one MTP layer share the allocator's block IDs.
    cache = CacheEngine.__new__(CacheEngine)
    cache.gpu_allocation = DefaultCacheBackend.build_block_layout(specs, num_layers=2).allocate(3, device='cpu')
    raw_tokens = cache.gpu_allocation.tensor_views[-1]
    for index, tensor in enumerate(cache.gpu_allocation.tensor_views):
        tensor.copy_((torch.arange(tensor.numel()).reshape(tensor.shape) % 97 + index).to(tensor.dtype))
    state_slots = [tensor.movedim(1, 0) if spec.layer_ids is not None else tensor
                   for tensor, spec in zip(states.state_caches, model_config.state_cache_specs)]
    for index, tensor in enumerate(state_slots):
        tensor[1].copy_(torch.arange(tensor[1].numel()).reshape(tensor[1].shape) + index)
    states.copy_slots(1, 3, checkpoint_only=True)
    expected_kv = [tensor[:, :2].clone() for tensor in cache.gpu_allocation.tensor_views[:-1]]
    state_indices = [i for i, spec in enumerate(model_config.state_cache_specs) if spec.store_cacheable]
    expected_state = [state_slots[i][1].clone() for i in state_indices]
    # Decode may reuse the source runtime slot while Store reads its frozen snapshot.
    for tensor in state_slots:
        tensor[1].zero_()
    store = BytesStore()
    store.existing_keys = store.values
    worker = MooncakeStoreWorker(config, store_factory=lambda: store, replicate_config=object())
    worker.register_kv_caches(
        {name: tensor.as_subclass(HostCacheTensor) for name, tensor in cache.connector_kv_caches.items()},
        state_cache_pools=tuple(replace(pool, tensor=pool.tensor.as_subclass(HostCacheTensor))
                               for pool in states.connector_state_cache_pools))
    hashes = build_prefix_block_hashes(range(128), 64)
    save = MooncakeStoreSaveRequest(1, 0, 0, (0, 1), (0, 1), hashes,
                                    state=MooncakeStoreStateSave(1, 3, 128))
    worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(save,)))
    worker.kv_send_thread.request_queue.join()
    assert worker.get_finished() == KVConnectorOutput(completed_save_ids={1})
    assert worker.lookup(128, hashes) == 128
    state_key = build_store_key(worker.key_metadata, 0, hashes[-1], group_id=1)
    state_value = store.values.pop(state_key)
    assert worker.lookup(128, hashes) == 0
    store.values[state_key] = state_value

    for tensor in cache.gpu_allocation.tensor_views:
        tensor.zero_()
    raw_tokens.fill_(float('nan'))
    for i, tensor in enumerate(state_slots):
        tensor[2].fill_(-1 if i in state_indices or not tensor.is_floating_point() else float('nan'))
    load = MooncakeStoreLoadRequest(2, (2, 0), hashes, 2, state_slot=2)
    worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(load,)))
    worker.kv_recv_thread.request_queue.join()
    assert worker.get_finished() == KVConnectorOutput(finished_receiving={2})
    for tensor, expected in zip(cache.gpu_allocation.tensor_views[:-1], expected_kv):
        torch.testing.assert_close(tensor[:, [2, 0]], expected)
        assert (tensor[:, 1] == 0).all()
    for i, expected in zip(state_indices, expected_state):
        torch.testing.assert_close(state_slots[i][2], expected)
    assert torch.isnan(raw_tokens).all()
    assert all((torch.isnan(tensor[2]).all() if tensor.is_floating_point() else (tensor[2] == -1).all())
               for i, tensor in enumerate(state_slots) if i not in state_indices)
    worker.shutdown()


@pytest.mark.parametrize('results', [
    [4096, 1], [0, 0], [-1, 1], [4096, -1], [0], [0, True], RuntimeError('get failed')])
def test_hybrid_load_prepares_before_fence_and_reports_request_failure(tmp_path, monkeypatch, results):
    ready = threading.Event()
    waiting = threading.Event()

    class BlockingEvent(FakeCudaEvent):

        def synchronize(self):
            super().synchronize()
            waiting.set()
            assert ready.wait(timeout=5)

    event = BlockingEvent()
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', lambda: event)
    scatter = Mock(wraps=worker_threads_module._scatter_block)
    scatter_state = Mock(wraps=worker_threads_module._scatter_state)
    make_key = Mock(wraps=worker_threads_module.build_store_key)
    monkeypatch.setattr(worker_threads_module, '_scatter_block', scatter)
    monkeypatch.setattr(worker_threads_module, '_scatter_state', scatter_state)
    monkeypatch.setattr(worker_threads_module, 'build_store_key', make_key)
    store = FakeStore(get_error=results) if isinstance(results, Exception) else FakeStore(get_results=results)
    worker, _ = make_worker(tmp_path, store=store)
    monkeypatch.setattr(worker, '_start_lookup_server', lambda: None)
    worker.register_kv_caches({'fa': FakeTensor(0x1000)},
                              state_cache_pools=(KVCachePool(FakeTensor(0x2000, size=4), entry_axis=0),))
    request = MooncakeStoreLoadRequest(7, (0,), (bytes(32),), 1, state_slot=1)
    try:
        worker.start_load_kv(MooncakeStoreConnectorMetadata(
            load_requests=(request, replace(request, request_id=8, state_slot=2))))
        assert waiting.wait(timeout=5)
        assert event.record_calls == 1
        # Both FA and state descriptors are ready while the GPU fence is
        # still pending, but no destination bytes may be written yet.
        assert scatter.call_count == scatter_state.call_count == 1
        assert make_key.call_count == 2
        assert store.get_calls == []
        assert worker.get_finished() == KVConnectorOutput()
    finally:
        ready.set()
        worker.kv_recv_thread.request_queue.join()
        worker.shutdown()
    assert event.synchronize_calls == 2
    assert len(store.get_calls) == 2
    assert worker.get_finished() == KVConnectorOutput(
        finished_receiving={7, 8}, failed_receiving=set() if results == [4096, 1] else {7, 8})


@pytest.mark.parametrize('failure_stage', [
    'reserved_state_slot', 'state_slot_out_of_range', 'fa_block_out_of_range'])
def test_hybrid_load_failure_before_get_completes_once_and_receiver_continues(
        tmp_path, monkeypatch, failure_stage):
    event = FakeCudaEvent()
    monkeypatch.setattr(worker_module.torch.cuda, 'Event', lambda: event)
    worker, store = make_worker(tmp_path)
    monkeypatch.setattr(worker, '_start_lookup_server', lambda: None)
    worker.register_kv_caches({'fa': FakeTensor(0x1000)},
                              state_cache_pools=(KVCachePool(FakeTensor(0x2000, size=4), entry_axis=0),))
    receiver = worker.kv_recv_thread
    completed = Mock(wraps=receiver.completion_callback)
    monkeypatch.setattr(receiver, 'completion_callback', completed)
    state_slot = {'reserved_state_slot': 0, 'state_slot_out_of_range': 4}.get(failure_stage, 1)
    block_id = 1 if failure_stage == 'fa_block_out_of_range' else 0
    request = MooncakeStoreLoadRequest(7, (block_id,), (bytes(32),), 1, state_slot=state_slot)
    try:
        worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request,)))
        receiver.request_queue.join()
        assert store.get_calls == []
        assert event.synchronize_calls == 1
        assert worker.get_finished() == KVConnectorOutput(finished_receiving={7}, failed_receiving={7})
        assert worker.get_finished() == KVConnectorOutput()

        monkeypatch.setattr(worker_module.torch.cuda, 'Event', FakeCudaEvent)
        valid_request = replace(request, request_id=8, block_ids=(0,), state_slot=1)
        worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(valid_request,)))
        receiver.request_queue.join()
        assert len(store.get_calls) == 1
        assert worker.get_finished() == KVConnectorOutput(finished_receiving={8})
        assert worker.get_finished() == KVConnectorOutput()
        assert [entry.args for entry in completed.call_args_list] == [(7, False), (8, True)]
    finally:
        worker.shutdown()


@pytest.mark.parametrize(('reader_prefix', 'expected'), [('run-A', 64), ('run-B', 0)])
def test_explicit_rl_version_uses_caller_namespace(tmp_path, reader_prefix, expected):
    path = write_store_config(tmp_path)
    keys = set()

    def open_worker(prefix):
        cfg = make_cache_config(path)
        cfg.kv_transfer_config.kv_connector_extra_config.update(
            rl_weight_versioning=True, rl_share_across_engines=False, cache_prefix=prefix, weight_version='step-8')
        return MooncakeStoreWorker(cfg, store_factory=lambda: FakeStore(existing_keys=keys))

    hashes = build_prefix_block_hashes(range(64), 64)
    writer = open_worker('run-A')
    keys.add(build_store_key(writer.key_metadata, 0, hashes[0]))
    writer.shutdown()
    reader = open_worker(reader_prefix)
    try:
        assert reader.lookup(64, hashes) == expected
    finally:
        reader.shutdown()


def test_rl_weight_version_changes_both_kv_and_state_keys(tmp_path):
    cfg = make_cache_config(write_store_config(tmp_path))
    extra = cfg.kv_transfer_config.kv_connector_extra_config
    extra.update(rl_weight_versioning=True, cache_prefix='run', weight_version='old')
    old = MooncakeStoreWorker(cfg, store_factory=FakeStore)
    extra['weight_version'] = 'new'
    new = MooncakeStoreWorker(cfg, store_factory=FakeStore)
    digest = build_prefix_block_hashes(list(range(64)), 64)[0]
    for group in (0, 1):
        assert build_store_key(old.key_metadata, 0, digest, group_id=group) != build_store_key(
            new.key_metadata, 0, digest, group_id=group)
    assert old.key_metadata.cache_prefix == build_rl_store_cache_prefix('run', 'old')
    assert new.key_metadata.cache_prefix == build_rl_store_cache_prefix('run', 'new')
    old.shutdown()
    new.shutdown()


@pytest.mark.parametrize('operation', ['save', 'load'])
def test_delayed_io_stays_with_submitting_version(tmp_path, monkeypatch, operation):
    # Two replicas can cross a commit boundary at different times.
    entered, resume = threading.Event(), threading.Event()

    class Gate(FakeCudaEvent):

        def synchronize(self):
            entered.set()
            assert resume.wait(timeout=10)

    monkeypatch.setattr(worker_module.torch.cuda, 'Event', Gate)
    monkeypatch.setattr(MooncakeStoreWorker, '_start_lookup_server', lambda self: None)
    cfg = make_cache_config(write_store_config(tmp_path))
    extra = cfg.kv_transfer_config.kv_connector_extra_config
    extra.update(rl_weight_versioning=True, weight_version='old')
    remote_keys = set()
    store = FakeStore(existing_keys=remote_keys)
    old = MooncakeStoreWorker(cfg, store_factory=lambda: store, replicate_config=object())
    old.register_kv_caches({'kv': FakeTensor(4096)})
    hashes = build_prefix_block_hashes(range(64), 64)
    try:
        if operation == 'save':
            req = MooncakeStoreSaveRequest(7, 7, 0, (0,), (0,), hashes)
            old.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(req,)))
        else:
            req = MooncakeStoreLoadRequest(7, (0,), hashes)
            old.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(req,)))
        assert entered.wait(timeout=5)
        extra['weight_version'] = 'new'
        new = MooncakeStoreWorker(cfg, store_factory=lambda: FakeStore(existing_keys=remote_keys))
    finally:
        resume.set()
        old.shutdown()
    try:
        calls = store.put_calls if operation == 'save' else store.get_calls
        assert [c[0] for c in calls] == [[build_store_key(old.key_metadata, 0, hashes[0])]]
        remote_keys.update(calls[0][0])
        assert new.lookup(64, hashes) == 0
        assert new.get_finished() == KVConnectorOutput()
        expected = (KVConnectorOutput(completed_save_ids={7}) if operation == 'save'
                    else KVConnectorOutput(finished_receiving={7}))
        assert old.get_finished() == expected
    finally:
        new.shutdown()


@pytest.mark.parametrize('version', [None, '', 1])
def test_rl_store_requires_explicit_bootstrap_version(tmp_path, version):
    cfg = make_cache_config(write_store_config(tmp_path))
    cfg.kv_transfer_config.kv_connector_extra_config.update(rl_weight_versioning=True, weight_version=version)
    with pytest.raises(ValueError, match='weight_version'):
        MooncakeStoreWorker(cfg, store_factory=FakeStore)


def test_rl_namespace_encoding_is_versioned_and_deterministic():
    import hashlib

    assert build_rl_store_cache_prefix('run', 'step-17') == (
        'rl-store-v2:' + hashlib.sha256(b'["run","step-17"]').hexdigest())
    scopes = [(prefix, version) for prefix in ('', 'run', '@weights:', '租户"\\')
              for version in ('step-17', 'alpha@weights:beta', '["", ""]', '版本\nβ')]
    keys = [build_rl_store_cache_prefix(*scope) for scope in scopes]
    assert len(set(keys)) == len(scopes)
    assert all('@weights:' not in key for key in keys)


def test_non_rl_namespace_keeps_existing_prefix(tmp_path):
    cfg = make_cache_config(write_store_config(tmp_path))
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        rl_weight_versioning=False, cache_prefix='run@weights:alpha', weight_version='beta')
    worker = MooncakeStoreWorker(cfg, store_factory=FakeStore)
    try:
        assert worker.key_metadata.cache_prefix == 'run@weights:alpha'
    finally:
        worker.shutdown()


@pytest.mark.parametrize(('missing_group', 'missing_block', 'expected'), [
    (None, 0, 16), (2, 3, 8), (2, 0, 0), (1, 1, 16), (0, 2, 8),
])
@pytest.mark.parametrize('selective', [False, True])
def test_r3_lookup_requires_contiguous_routes_and_exact_state(missing_group, missing_block, expected,
                                                              selective, monkeypatch):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', selective)
    worker = MooncakeStoreWorker.__new__(MooncakeStoreWorker)
    worker.global_rank = worker.tp_rank = 0
    worker.tp_size = 1
    worker._store_routes = True
    worker._cache_config = CacheConfig(max_batches=1, block_size=4, num_cpu_blocks=0, num_gpu_blocks=8,
                                       states_shapes=[((2,), torch.float32)], prefill_save_alignment=8)
    worker.key_metadata = MooncakeStoreKeyMetadata('model', 'v1', 1, 4, routed_experts_shape=(2, 3))
    hashes = build_prefix_block_hashes(range(16), 4)
    keys = {build_store_key(worker.key_metadata, 0, digest, group_id=group)
            for group in (0, 1, 2) for digest in (hashes[1::2] if group == 1 else hashes)}
    if missing_group is not None:
        keys.remove(build_store_key(worker.key_metadata, 0, hashes[missing_block], group_id=missing_group))
    worker.store = FakeStore(existing_keys=keys)
    assert worker.lookup(16, hashes) == expected
    assert len(worker.store.lookup_calls) == 1
    if selective:
        assert len(worker.store.lookup_calls[0]) == 8
        assert len(worker.store.probe_calls) == int(expected > 0)
        if expected:
            assert len(worker.store.probe_calls[0][0]) == expected // 8
    assert worker.store.get_calls == []

    # The coverage predecessor must also have a complete route/KV prefix and exact state.
    prior = 8 if expected >= 8 and missing_group != 1 else 0
    assert worker.lookup(16, hashes, coverage_limit=8) == (expected, prior)


def test_r3_shares_save_and_load_with_kv_without_replica_striping():
    store = BytesStore()
    metadata = MooncakeStoreKeyMetadata('model', '', 2, 4, kv_head_replica_num=2, routed_experts_shape=(2, 3))
    hashes = build_prefix_block_hashes(range(8), 4)
    kv = torch.arange(16, dtype=torch.uint8).view(4, 4)
    routes = torch.arange(4 * 4 * 2 * 3).to(torch.uint16).view(4, 4, 2, 3)
    expected = routes[:2].clone()
    common = dict(store=store, registrations=(MooncakeStoreRegistration('kv', kv.data_ptr(), kv.numel()),),
                  row_block_sizes=(4,), num_gpu_blocks=4, key_metadata=metadata, global_rank=0, tp_size=2)
    save = MooncakeStoreSaveRequest(0, 7, 0, (0, 1), (0, 1), hashes)
    for rank in (0, 1):
        sender = worker_threads_module.KVCacheStoreSendingThread(
            **common, tp_rank=rank, completion_callback=Mock(), replicate_config=object(),
            routed_experts_cache=routes if rank == 0 else None)
        assert sender._save(worker_threads_module._SaveTask(save, FakeCudaEvent(), 0))
    route_keys = [build_store_key(metadata, 0, digest, group_id=2) for digest in hashes]
    assert all(key in store.put_calls[0][0] for key in route_keys)
    assert not any(key in store.put_calls[1][0] for key in route_keys)
    routes.zero_()
    receiver = worker_threads_module.KVCacheStoreRecvingThread(
        **common, tp_rank=0, completion_callback=Mock(), routed_experts_cache=routes)
    assert receiver._load(MooncakeStoreLoadRequest(7, (3, 2), hashes))
    torch.testing.assert_close(routes[3], expected[0])
    torch.testing.assert_close(routes[2], expected[1])
    # A short R3 object cannot publish an otherwise complete KV load.
    store.get_results = [4, 4, 48, 47]
    assert not receiver._load(MooncakeStoreLoadRequest(7, (3, 2), hashes))
    assert store.register_calls == []  # Transfers never register temporary buffers.


@pytest.mark.parametrize('phase', ['save', 'load'])
def test_transfer_preparation_failure_fences_before_completion_and_gpu_failure_retains_lease(phase):
    callback = Mock()
    common = dict(store=FakeStore(), registrations=(MooncakeStoreRegistration('kv', 4096, 16),),
                  row_block_sizes=(16,), num_gpu_blocks=1, key_metadata=MooncakeStoreKeyMetadata('m', '', 1, 4),
                  global_rank=0, tp_rank=0, tp_size=1, completion_callback=callback)
    if phase == 'save':
        thread = worker_threads_module.KVCacheStoreSendingThread(**common)
        request = MooncakeStoreSaveRequest(3, 7, 0, (0,), (), (bytes(32),))
    else:
        thread = worker_threads_module.KVCacheStoreRecvingThread(**common)
        request = MooncakeStoreLoadRequest(7, (2,), (bytes(32),))
    event = Mock()
    thread.start()
    thread.add_request(request, event)
    thread.request_queue.join()
    event.synchronize.assert_called_once()
    callback.assert_called_once_with(3 if phase == 'save' else 7, False)
    callback.reset_mock()
    event.synchronize.side_effect = RuntimeError('CUDA fence failed')
    thread.add_request(request, event)
    thread.request_queue.join()
    callback.assert_not_called()
    with pytest.raises(RuntimeError, match='GPU fence failed'):
        thread.close()


def test_r3_schema_and_rl_namespace_isolate_incompatible_blocks():
    digest = bytes(32)
    metadata = MooncakeStoreKeyMetadata('model', build_rl_store_cache_prefix('run', 'step1'), 2, 4,
                                        routed_experts_shape=(2, 3))
    key = build_store_key(metadata, 0, digest, group_id=2)
    for options in ({'routed_experts_shape': (3, 2)}, {'tp_size': 4}, {'block_size': 8},
                    {'cache_prefix': build_rl_store_cache_prefix('run', 'step2')}):
        assert build_store_key(replace(metadata, **options), 0, digest, group_id=2) != key
    for group in (0, 1, 2):
        a = replace(metadata, cache_prefix=build_rl_store_cache_prefix('run', 'a@weights:b'))
        b = replace(metadata, cache_prefix=build_rl_store_cache_prefix('run@weights:a', 'b'))
        assert build_store_key(a, 0, digest, group_id=group) != build_store_key(b, 0, digest, group_id=group)


def test_r3_registered_pool_lives_through_delayed_history_copy(tmp_path, monkeypatch):
    import numpy as np

    config = make_cache_config(write_store_config(tmp_path), num_gpu_blocks=4)
    config.kv_transfer_config.kv_connector_extra_config['store_routed_experts'] = True
    routes = torch.arange(4 * 64 * 2 * 3).to(torch.uint16).view(4, 64, 2, 3)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    store = FakeStore()
    worker = MooncakeStoreWorker(config, store_factory=lambda: store)
    monkeypatch.setattr(worker, '_start_lookup_server', lambda: None)
    worker.register_kv_caches({'kv': FakeTensor(0x1000)}, routed_experts_cache=routes)
    assert store.register_calls == [(0x1000, 4096), (routes.data_ptr(), routes.numel() * 2)]
    copying, release = threading.Event(), threading.Event()
    expected = routes[2].numpy().copy()

    def copy_routes(request):
        copying.set()
        assert release.wait(5)
        return routes[request.block_ids[0]].numpy().copy()

    monkeypatch.setattr(worker.kv_recv_thread, '_copy_routes', copy_routes)
    try:
        request = MooncakeStoreLoadRequest(7, (2,), (bytes(32),), return_routed_experts=True)
        worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request,)))
        assert copying.wait(5)
        assert worker.get_finished() == KVConnectorOutput()
        release.set()
        worker.kv_recv_thread.request_queue.join()
        output = worker.get_finished()
        assert output.finished_receiving == {7}
        routes.zero_()
        np.testing.assert_array_equal(output.routed_experts[7], expected)
        assert worker.get_finished() == KVConnectorOutput()
        assert len(store.register_calls) == 2
    finally:
        release.set()
        worker.shutdown()
    assert store.close_calls == 1 and worker._routed_experts_cache is None


@pytest.mark.parametrize('group_id', [0, 1])
def test_layout_identity_isolates_replay_and_wire_formats(tmp_path, monkeypatch, group_id):
    from dataclasses import replace
    monkeypatch.setattr(torch, 'is_tensor', lambda x: isinstance(x, FakeTensor))
    worker, _ = make_worker(tmp_path)
    config = worker._cache_config
    rows = {'target': FakeTensor(1024)}
    state = (MooncakeStoreStateRegistration('state', 4096, 8192, 8, 1024, None),)
    def fingerprint(schema='bf16'):
        return worker._layout_fingerprint(rows, state, (4096,) * len(rows), schema)

    native = fingerprint()
    config.enable_replayssm = True
    fingerprints = {native}
    for length in (8, 16, 32):
        config.replayssm_buffer_len = length
        fingerprints.add(fingerprint())
    assert len(fingerprints) == 4
    replay = fingerprint()
    assert fingerprint('fp16') != replay  # same physical byte size, different logical dtype
    config.prefix_cache_token_lookahead = 1
    assert fingerprint() != replay
    config.prefix_cache_token_lookahead = 0
    rows['mtp'] = FakeTensor(8192)
    assert fingerprint() != replay
    del rows['mtp']
    # Capacity, role, local prefix policy, and addresses are not part of the wire format.
    config.num_gpu_blocks = 16
    config.enable_prefix_caching = True
    config.prefix_cache_state_budget = 32
    rows['target'] = FakeTensor(16384, size=65536)
    state = (MooncakeStoreStateRegistration('state', 32768, 16384, 16, 1024, None),)
    assert fingerprint() == replay
    state = (replace(state[0], transfer_ranges=((0, 512),)),)
    assert fingerprint() != replay
    block_hash = b'x' * 32
    assert len({build_store_key(replace(worker.key_metadata, layout_fingerprint=f),
                                0, block_hash, group_id=group_id) for f in fingerprints}) == 4
    worker.shutdown()


def test_registration_publishes_one_identity_to_lookup_and_transfers(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, 'is_tensor', lambda x: isinstance(x, FakeTensor))
    worker, _ = make_worker(tmp_path)
    identities = []
    monkeypatch.setattr(worker, '_start_receiver', lambda: identities.append(worker.key_metadata))
    monkeypatch.setattr(worker, '_start_sender', lambda: identities.append(worker.key_metadata))
    monkeypatch.setattr(worker, '_start_lookup_server', lambda: identities.append(worker.key_metadata))
    worker.register_kv_caches({'target': FakeTensor(4096)}, cache_schema='bf16')
    assert worker.key_metadata.layout_fingerprint
    assert identities == [worker.key_metadata] * 3
    worker.shutdown()


def test_lookup_never_reuses_an_incompatible_replay_object(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, 'is_tensor', lambda x: isinstance(x, FakeTensor))
    for method in ('_start_receiver', '_start_sender', '_start_lookup_server'):
        monkeypatch.setattr(MooncakeStoreWorker, method, lambda self: None)
    worker, store = make_worker(tmp_path)
    worker._cache_config.enable_replayssm = True
    worker.register_kv_caches({'target': FakeTensor(4096)}, cache_schema='bf16')
    block_hash = b'x' * 32
    store.existing_keys = {build_store_key(worker.key_metadata, 0, block_hash)}
    assert worker.lookup(64, (block_hash,)) == 64
    other, _ = make_worker(tmp_path, store=store)
    other._cache_config.enable_replayssm = True
    other._cache_config.replayssm_buffer_len = 32
    other.register_kv_caches({'target': FakeTensor(8192)}, cache_schema='bf16')
    assert other.lookup(64, (block_hash,)) == 0
    other.shutdown()
    worker.shutdown()


def _ipc_bucket_producer(pipe):
    from torch.multiprocessing.reductions import reduce_tensor

    buffers = []
    with pipe:
        while (values := pipe.recv()) is not None:
            buf = torch.tensor(values, device='cuda')
            buffers.append(buf)  # CUDA IPC mappings must not outlive their producer allocations.
            torch.cuda.synchronize()
            pipe.send(reduce_tensor(buf))


@pytest.fixture(params=['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA IPC'))])
def ipc_bucket_handle(request):
    if request.param == 'cpu':
        yield None
        return

    ctx = torch.multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    producer = ctx.Process(target=_ipc_bucket_producer, args=(child,))
    producer.start()
    child.close()

    def handle(tensor):
        parent.send(tensor.tolist())
        assert parent.poll(60), 'CUDA IPC producer timed out'
        return parent.recv()

    try:
        yield handle
    finally:
        try:
            if producer.is_alive():
                parent.send(None)
        finally:
            parent.close()
            producer.join(timeout=10)
            if producer.is_alive():
                producer.terminate()
                producer.join()
        assert producer.exitcode == 0


def test_rl_failed_commit_then_full_refresh_restores_only_new_routes(tmp_path, monkeypatch, ipc_bucket_handle):
    import asyncio
    import base64
    import pickle
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent import agent as module
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest
    from lmdeploy.utils import FlattenedTensorBucket

    # Keep the remote bytes alive across connector shutdown/rebuild.
    store = BytesStore()
    store.existing_keys = store.values
    cfg = make_cache_config(write_store_config(tmp_path), block_size=4, num_gpu_blocks=2)
    extra = cfg.kv_transfer_config.kv_connector_extra_config
    extra.update(rl_weight_versioning=True, rl_share_across_engines=True, weight_version='old',
                 store_routed_experts=True)
    monkeypatch.setattr(worker_module, '_get_local_hostname', lambda: 'localhost')
    agent = module.BaseModelAgent.__new__(module.BaseModelAgent)
    agent.cache_config = cfg
    agent.state = module.SleepWakeupState(is_sleeping=False)
    agent.dist_config = SimpleNamespace(world_size=2, dp=1)
    agent.dist_ctx = SimpleNamespace(rank=0, cpu_group=object())
    agent.memdecode_agent = None
    agent.pd_runtime = None
    model = torch.nn.Linear(1, 1)
    model.load_weights = lambda weights: model.load_state_dict(dict(weights), strict=False)
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None, split_updated_weights=lambda w: (w, []))
    agent.all_context = nullcontext
    for name in ('_drain_queues', '_release_completed_h2d_transfers', 'reset_graph_runner', 'reset_runtime_state',
                 'warmup'):
        monkeypatch.setattr(agent, name, Mock())
    if ipc_bucket_handle is None:
        monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
        monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(module.dist, 'broadcast_object_list', Mock())
    peer = 'different'

    def gather(out, local, group):
        out[:] = [local, (peer, None) if local is not None else None]

    monkeypatch.setattr(module.dist, 'all_gather_object', gather)

    kv = torch.zeros(2, 4, dtype=torch.uint8)
    routes = torch.zeros(2, 4, 1, 2, dtype=torch.uint16)
    hashes = build_prefix_block_hashes(range(4), 4)

    def open_worker():
        worker = MooncakeStoreWorker(cfg, store_factory=lambda: store)
        worker.key_metadata = replace(worker.key_metadata, routed_experts_shape=(1, 2))
        agent.kv_connector = worker

    agent.build_cache_engine = open_worker

    def buffers():
        return dict(store=store, registrations=(MooncakeStoreRegistration('kv', kv.data_ptr(), kv.numel()),),
                    row_block_sizes=(4,), num_gpu_blocks=2, key_metadata=agent.kv_connector.key_metadata,
                    global_rank=0, tp_rank=0, tp_size=1, completion_callback=Mock(), routed_experts_cache=routes)

    def save(value):
        kv[0].fill_(value)
        routes[0].copy_(torch.arange(8).reshape(4, 1, 2) + value)
        sender = worker_threads_module.KVCacheStoreSendingThread(**buffers(), replicate_config=object())
        req = MooncakeStoreSaveRequest(0, 7, 0, (0,), (0,), hashes)
        assert sender._save(worker_threads_module._SaveTask(req, FakeCudaEvent(), 0))

    def update(weights, finished=False, version=None):
        bucket = FlattenedTensorBucket(named_tensors=weights)
        wire = dict(metadata=bucket.get_metadata())
        if weights:
            if ipc_bucket_handle is None:
                agent._update_params_ipc_tensor = bucket.get_flattened_tensor()
            else:
                wire['flattened_tensor'] = ipc_bucket_handle(bucket.get_flattened_tensor())
        payload = base64.b64encode(pickle.dumps(wire)).decode()
        agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload, load_format='flattened_bucket',
                                                finished=finished, weight_version=version))

    open_worker()
    save(1)
    old_keys = set(store.values)
    assert len(old_keys) == 2 and agent.kv_connector.lookup(4, hashes) == 4
    asyncio.run(agent.sleep())
    private_version = extra['weight_version']
    agent.wakeup(['weights'])
    update([('weight', torch.tensor([[7.]]))])
    assert model.weight.item() == 7
    with pytest.raises(ValueError, match='disagree'):
        update([], finished=True, version='rejected')
    with pytest.raises(RuntimeError, match='successful full weight commit'):
        agent.wakeup(['kv_cache'])
    assert agent.state.is_sleeping and agent.kv_connector is None
    assert extra['weight_version'] == private_version != 'old'

    peer = 'fresh'
    update([('weight', torch.tensor([[3.]])), ('bias', torch.tensor([5.]))], finished=True, version=peer)
    assert (model.weight.item(), model.bias.item()) == (3, 5)
    agent.wakeup(['kv_cache'])
    assert not agent.state.is_sleeping and extra['weight_version'] == peer
    assert agent.kv_connector.lookup(4, hashes) == 0
    probes = set(store.lookup_calls[-1])
    assert len(probes) == 2 and probes.isdisjoint(old_keys) and old_keys == set(store.values)
    save(8)
    assert agent.kv_connector.lookup(4, hashes) == 4
    receiver = worker_threads_module.KVCacheStoreRecvingThread(**buffers())
    assert receiver._load(MooncakeStoreLoadRequest(7, (1,), hashes))
    torch.testing.assert_close(kv[1], kv[0])
    torch.testing.assert_close(routes[1], routes[0])
    agent.kv_connector.shutdown()


@pytest.mark.parametrize('replicas', [1, 2])
def test_replayssm_tp2_r3_lookup_uses_common_kv_state_schema(tmp_path, monkeypatch, replicas):
    from contextlib import ExitStack

    from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    monkeypatch.setattr(MooncakeStoreWorker, '_start_lookup_server', lambda self: None)
    cfg = replace(make_cache_config(write_store_config(tmp_path)), enable_replayssm=True,
                  states_shapes=[((4,), torch.uint8)], prefill_save_alignment=64)
    cfg.kv_transfer_config.kv_connector_extra_config['store_routed_experts'] = True
    store = FakeStore(existing_keys=set())
    hashes = build_prefix_block_hashes(range(64), 64)
    req = MooncakeStoreSaveRequest(1, 1, 0, (0,), (0,), hashes, state=MooncakeStoreStateSave(1, 1, 64))
    workers = []
    with ExitStack() as stack:
        for rank in range(2):
            worker = MooncakeStoreWorker(cfg, store_factory=lambda: store, tp_rank=rank, tp_size=2,
                                         kv_head_replica_num=replicas, replicate_config=object())
            stack.callback(worker.shutdown)
            specs = [CacheTensorSpec('kv', CacheDesc([64, 8], torch.uint8))]
            routes = None
            if rank == 0:
                specs.append(CacheTensorSpec('routed_experts', CacheDesc([64, 2, 3], torch.uint16),
                                             per_row_contiguous=True, store_cacheable=False))
                routes = torch.zeros(1, 64, 2, 3, dtype=torch.uint16)
            engine = SimpleNamespace(block_cache_plan=SimpleNamespace(tensor_specs=specs))
            agent = SimpleNamespace(cache_engine=engine, spec_agent=SimpleNamespace(cache_engine=None),
                                    model_config=SimpleNamespace(state_cache_specs=[]))
            worker.register_kv_caches({'kv': FakeTensor(4096)}, state_cache_pools=(
                KVCachePool(torch.zeros(3, 4, dtype=torch.uint8), entry_axis=0),),
                cache_schema=BaseModelAgent._get_connector_cache_schema(agent), routed_experts_cache=routes)
            worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(req,)))
            worker.kv_send_thread.request_queue.join()
            assert worker.get_finished() == KVConnectorOutput(completed_save_ids={1})
            store.existing_keys.update(store.put_calls[-1][0])
            workers.append(worker)
        assert workers[0].lookup(64, hashes) == 64
        store.existing_keys.remove(build_store_key(workers[1].key_metadata, 1, hashes[0], group_id=1))
        assert workers[0].lookup(64, hashes) == 0


def test_legacy_probe_signature_degrades_to_all_leases_once(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module._envs, 'mooncake_store_selective_lease', True)
    config = replace(make_cache_config(write_store_config(tmp_path)),
                     states_shapes=[((2,), torch.float32)], prefill_save_alignment=64)
    store = FakeStore(existing_keys=set())
    store.batch_probe_key = Mock(side_effect=lambda keys: [1] * len(keys))
    worker = MooncakeStoreWorker(config, store_factory=lambda: store)
    hashes = build_prefix_block_hashes(range(64), 64)
    fa, state = [build_store_key(worker.key_metadata, 0, hashes[0], group_id=i) for i in range(2)]
    store.existing_keys.update([fa, state])
    for _ in range(2):
        assert worker.lookup(64, hashes) == 64
    assert store.batch_probe_key.call_count == 1
    assert store.lookup_calls == [[fa], [state], [fa, state]]
    worker.shutdown()


def _make_committed_agent(tmp_path, monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import agent as module

    store = FakeStore()
    store.unregister_buffer = Mock(return_value=0)
    monkeypatch.setattr(worker_module, '_load_mooncake_store_factory', lambda: lambda: store)
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: torch.device('cpu'))
    ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(rank=0))
    monkeypatch.setattr(module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    rows = {'kv': FakeTensor(0x1000), 'mtp': FakeTensor(0x2000)}
    monkeypatch.setattr(module, 'CacheEngine', Mock(side_effect=lambda *args, **kwargs: SimpleNamespace(
        connector_kv_caches=rows.copy(), routed_experts_cache=None)))
    monkeypatch.setattr(module, 'StateCacheEngine', Mock(return_value=SimpleNamespace(
        compact_plan=None, connector_state_cache_pools=())))

    path = write_store_config(tmp_path)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = make_cache_config(path)
    extra = agent.cache_config.kv_transfer_config.kv_connector_extra_config
    extra.update(rl_weight_versioning=True, weight_version='v1')
    agent.rank = 0
    agent.dist_config = SimpleNamespace(dp=1, attn_tp=1, world_size=1)
    agent.model_config = SimpleNamespace(enable_replayssm=False, num_replicate_key_value_heads=1)
    agent.state = module.SleepWakeupState()
    agent.kv_connector = agent.pd_runtime = agent.memdecode_agent = agent._checkpoint_engine_zmq_ctx = None
    agent.cache_stream = agent.compact_state_plan = agent.block_cache_plan = None
    agent.spec_agent = SimpleNamespace(cache_engine=None, specdecode_config=None, build_cache_engine=Mock(),
                                       get_model=lambda: None)
    agent.patched_model = SimpleNamespace(get_model=Mock(return_value=torch.nn.Linear(1, 1)))
    agent.all_context = nullcontext
    for name in ('_drain_queues', '_release_completed_h2d_transfers', 'reset_graph_runner',
                 'reset_runtime_state', 'warmup'):
        monkeypatch.setattr(agent, name, Mock())

    return agent, store, rows


@pytest.fixture
def committed_agent(tmp_path, monkeypatch):
    agent, store, rows = _make_committed_agent(tmp_path, monkeypatch)
    yield agent, store, rows
    agent.release()
    agent.release()
    assert store.close_calls == 1


def test_committed_sleep_rebinds_store_and_releases_while_asleep(committed_agent):
    agent, store, rows = committed_agent
    agent.build_cache_engine()
    for address in (0x3000, 0x4000):
        old = agent.kv_connector.connector_worker
        asyncio.run(agent.sleep(1, 'v1'))
        assert agent.kv_connector is None and agent.cache_engine is None
        assert old.lookup_server is old.kv_send_thread is old.kv_recv_thread is None
        assert [c.args[0] for c in store.unregister_buffer.call_args_list] == [p for p, _ in store.register_calls]
        agent.wakeup(['weights'])
        assert store.close_calls == 0 and store.unregister_buffer.call_count == len(store.register_calls)
        rows['kv'] = FakeTensor(address)
        agent.wakeup(['kv_cache'])
        new = agent.kv_connector.connector_worker
        assert new.store is store and len(store.setup_calls) == 1
        assert new.lookup_server and new.kv_send_thread.is_alive() and new.kv_recv_thread.is_alive()
        assert store.register_calls[-2:] == [(address, 4096), (0x2000, 4096)]
    asyncio.run(agent.sleep(1, 'v1'))
    assert store.close_calls == 0


def test_committed_sleep_without_local_segment_closes_store(committed_agent, tmp_path):
    agent, store, _ = committed_agent
    write_store_config(tmp_path, global_segment_size=0)
    agent.build_cache_engine()
    asyncio.run(agent.sleep(1, 'v1'))
    store.unregister_buffer.assert_not_called()
    assert store.close_calls == 1


def test_committed_sleep_unregister_failure_closes_store(committed_agent):
    agent, store, _ = committed_agent
    store.unregister_buffer.side_effect = [0, -1]
    agent.build_cache_engine()
    with pytest.raises(RuntimeError, match='unregister_buffer'):
        asyncio.run(agent.sleep(1, 'v1'))
    assert agent._store_session is None and store.close_calls == 1


@pytest.mark.parametrize('change', ['register', 'rank', 'config', 'layout', 'version'])
def test_committed_store_rebind_failure_closes_store(committed_agent, tmp_path, change):
    agent, store, rows = committed_agent
    agent.build_cache_engine()
    asyncio.run(agent.sleep(1, 'v1'))
    if change == 'register':
        store.register_failure_at = 4
    elif change == 'rank':
        agent.rank = 1
    elif change == 'config':
        write_store_config(tmp_path, global_segment_size='4GB')
    elif change == 'layout':
        rows['kv'] = FakeTensor(0x3000, size=8192)
    elif change == 'version':
        agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] = 'v2'
    with pytest.raises(RuntimeError, match='Mooncake'):
        agent.wakeup(['kv_cache'])
    assert agent.state.is_sleeping and agent.kv_connector is None and store.close_calls == 1
    assert len(store.register_calls) == (4 if change == 'register' else 2)


def test_new_commit_discards_sleeping_segment(committed_agent):
    agent, store, _ = committed_agent
    agent.build_cache_engine()
    asyncio.run(agent.sleep(1, 'v1'))
    agent._advance_rl_store_weight_version(version='v2')
    assert agent.can_reuse_weight_version('v2') and agent._store_session is None and store.close_calls == 1


def test_committed_cache_allocation_failure_closes_session(committed_agent, monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import agent as module

    agent, store, _ = committed_agent
    agent.build_cache_engine()
    asyncio.run(agent.sleep(1, 'v1'))
    monkeypatch.setattr(module, 'StateCacheEngine', Mock(side_effect=MemoryError('state allocation')))
    with pytest.raises(MemoryError, match='state allocation'):
        agent.wakeup(['kv_cache'])
    assert store.close_calls == 1 and agent._store_session is None
    assert agent.cache_engine is agent.state_cache_engine is None
    agent.warmup.assert_not_called()


def _exercise_rebuild_failure(rank, tmp_path, failure):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=(tmp_path / 'gloo').as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(worker_module, '_get_local_hostname', lambda: 'localhost')
            patch.setattr(torch, 'is_tensor', lambda x: isinstance(x, (torch.Tensor, FakeTensor)))
            path = tmp_path / str(rank)
            path.mkdir()
            agent, store, _ = _make_committed_agent(path, patch)
            agent.rank = rank
            agent.dist_config.dp = agent.dist_config.world_size = 2
            agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD)
            agent.state.to_sleep.set()
            agent.warmup.side_effect = dist.barrier

            def build_draft(stream):
                agent.spec_agent.cache_engine = SimpleNamespace(connector_kv_caches={})

            agent.spec_agent.build_cache_engine.side_effect = build_draft
            try:
                agent.build_cache_engine()
                asyncio.run(agent.sleep(1, 'v1'))
                with patch.context() as inject:
                    if rank == 1:
                        if failure == 'register_buffer':
                            store.register_failure_at = 4
                        else:
                            inject.setattr(agent.spec_agent.build_cache_engine, 'side_effect', MemoryError(failure))
                    with pytest.raises(RuntimeError, match=f'rank 1.*{failure}'):
                        agent.wakeup(['kv_cache'])
                agent.warmup.assert_not_called()
                assert agent.state.is_sleeping and not agent.state.to_wakeup.is_set()
                assert agent._store_session is agent.kv_connector is None and store.close_calls == 1
                assert agent.cache_engine is agent.state_cache_engine is agent.spec_agent.cache_engine is None

                agent.wakeup(['kv_cache'])
                agent.warmup.assert_called_once()
                assert not agent.state.is_sleeping and agent.state.to_wakeup.is_set()
            finally:
                agent.release()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='requires Gloo')
@pytest.mark.parametrize('failure', ['register_buffer', 'draft allocation'])
def test_committed_rebuild_failure_rolls_back_all_ranks_before_warmup(tmp_path, failure):
    torch.multiprocessing.spawn(_exercise_rebuild_failure, args=(tmp_path, failure), nprocs=2)
