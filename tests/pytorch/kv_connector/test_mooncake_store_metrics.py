# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import pytest

from lmdeploy.messages import KVTransferConfig
from lmdeploy.metrics.engine import EngineMetrics
from lmdeploy.pytorch.kv_connector.mooncake.store.metrics import StoreMetrics, StoreWorkerMetrics, call_store


@pytest.fixture()
def config():
    return KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')


def samples(metrics):
    _, rows, _ = metrics.snapshot()
    return {(name.removeprefix('mooncake_store_'), *dict(labels).values()): values[0] for name, labels, values in rows}


def test_producer_only_seeds_applicable_counters():
    config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer')
    physical = samples(StoreWorkerMetrics(config))
    logical = samples(StoreMetrics(config))
    assert physical['call_errors_total', 'save_put', 'exception'] == 0
    assert physical['existing_keys_total', 'save_exists'] == 0
    assert ('operation_total', 'lookup_exists', 'ok') not in physical
    assert logical['save_skipped_total', 'credit'] == 0
    assert ('fallback_total', 'invalid_routes') not in logical
    assert ('submitted_total', 'load') not in logical
    assert ('operation_time_seconds', 'load_get') not in physical
    assert ('query_seconds',) not in logical
    assert physical['operation_time_seconds', 'save_put'] == 0
    assert logical['transfer_seconds', 'save'] == 0


def test_partial_batch_with_negative_codes_and_short_reads(config):
    metrics = StoreWorkerMetrics(config)
    sizes = [[2, 6]] * 8
    results = [8] * 6 + [-704, 3]
    assert call_store(metrics, 'load_get', lambda *args: results, range(8), [], sizes) == results
    data = samples(metrics)
    assert data['operation_total', 'load_get', 'partial_failure'] == 1
    assert data['operation_bytes_total', 'load_get'] == 48
    assert data['operation_successful_keys_total', 'load_get'] == 6
    assert data['operation_failed_keys_total', 'load_get'] == 2
    assert data['key_errors_total', 'load_get', '-704'] == 1
    assert data['key_errors_total', 'load_get', 'short_read'] == 1
    assert data['call_errors_total', 'load_get', 'mixed'] == 1


def test_misses_and_malformed_responses_are_distinct(config):
    m = StoreWorkerMetrics(config)
    m.record('lookup_exists', 2, .01, [0, 1])
    m.record('lookup_exists', 2, .01, [0, -900])
    m.record('lookup_exists', 2, .01, [0])
    m.record('save_put', 2, .01, [0, -98765], [[16], [32]])
    m.record('save_exists', 2, .01, [-1, -1])

    def timeout(keys):
        raise TimeoutError('must not become a label')

    with pytest.raises(TimeoutError):
        call_store(m, 'lookup_exists', timeout, [1, 2])
    data = samples(m)
    for status in ('ok', 'partial_failure', 'error', 'timeout'):
        assert data['operation_total', 'lookup_exists', status] == 1
    assert data['operation_failed_keys_total', 'lookup_exists'] == 1
    # Neither a batch exception nor a truncated reply establishes any per-key success.
    assert data['operation_successful_keys_total', 'lookup_exists'] == 3
    assert data['operation_failed_keys_total', 'save_exists'] == 2
    assert data['operation_bytes_total', 'save_put'] == 16
    assert data['key_errors_total', 'save_put', 'other_negative'] == 1
    assert ('operation_bytes_total', 'lookup_exists') not in data
    assert 'must not' not in str(data)


def test_logical_terminal_latch(config):
    m = StoreMetrics(config)
    for action in m.pending:
        op = m.begin(action)
        op.finish('cancel')
        op.finish('success')
        assert m.pending[action] == 0
    op = m.begin('load')
    op.finish('error', fallback='invalid_routes')
    op.finish('error', fallback='invalid_routes')
    assert samples(m)['fallback_total', 'invalid_routes'] == 1


def test_idle_worker_snapshot_and_recovery(config, monkeypatch):
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop

    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = SimpleNamespace(metrics=EngineMetrics())
    loop.stop_event = asyncio.Event()
    worker = StoreWorkerMetrics(config)
    worker.record('lookup_exists', 2, .002, [0, 0])
    snapshot = worker.snapshot()
    calls = 0

    async def poll():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError
        loop.stop_event.set()
        return [(snapshot, 2), (None, 1)]

    async def pause(seconds):
        pass

    loop.executor = SimpleNamespace(get_transfer_metrics=poll)
    monkeypatch.setattr(asyncio, 'sleep', pause)
    asyncio.run(loop._transfer_metrics_loop())
    assert loop.scheduler.worker_metrics == {0: snapshot}
    _, counters, gauges = loop.scheduler.metrics.snapshot()
    assert ('transfer_metrics_poll_failures_total', (), (1,)) in counters
    assert ('mooncake_pd_pending_tickets', (), 3) in gauges
