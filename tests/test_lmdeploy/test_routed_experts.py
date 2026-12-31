# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lmdeploy import discard_routed_experts, resolve_routed_experts


def test_inline_without_ray(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ray', None)
    routes = np.array([[[0, 65535]]], dtype=np.uint16)
    assert asyncio.run(resolve_routed_experts(None)) is None
    assert asyncio.run(resolve_routed_experts(routes)) is routes
    np.testing.assert_array_equal(asyncio.run(resolve_routed_experts(routes.tolist())), routes)
    assert asyncio.run(resolve_routed_experts([])).size == 0
    for value in (None, routes, routes.tolist()):
        asyncio.run(discard_routed_experts(value))
    with pytest.raises(TypeError):
        asyncio.run(resolve_routed_experts(1))


@pytest.fixture
def directory(monkeypatch):
    import ray

    ctx = SimpleNamespace(gcs_address='test', get_job_id=MagicMock(return_value='job'))
    lookup = MagicMock()
    monkeypatch.setattr('lmdeploy.routed_experts._store', None)
    monkeypatch.setattr(ray, 'is_initialized', lambda: True)
    monkeypatch.setattr(ray, 'get_runtime_context', lambda: ctx)
    monkeypatch.setattr(ray, 'get_actor', lookup)
    return lookup


@pytest.mark.parametrize('rows', [0, 2, -1, 4, True])
def test_claim_valid_rows_once(directory, rows):
    routes = np.arange(12, dtype=np.uint16).reshape(3, 2, 2)
    claim = AsyncMock(return_value=(AsyncMock(return_value=routes)(), rows))
    directory.return_value.take_ref.remote = claim
    if type(rows) is int and 0 <= rows <= len(routes):
        actual = asyncio.run(resolve_routed_experts('key'))
        np.testing.assert_array_equal(actual, routes[:rows])
        assert actual.dtype == routes.dtype
    else:
        with pytest.raises(ValueError, match='row count'):
            asyncio.run(resolve_routed_experts('key'))
    claim.assert_awaited_once_with('key')
    directory.return_value.get.remote.assert_not_called()


def test_legacy_store(directory):
    get = AsyncMock(return_value=[[[42]]])
    directory.return_value = SimpleNamespace(get=SimpleNamespace(remote=get))
    np.testing.assert_array_equal(asyncio.run(resolve_routed_experts('old')), [[[42]]])
    asyncio.run(discard_routed_experts('unused'))
    assert get.await_count == 2
    directory.assert_called_once()


@pytest.mark.parametrize('failure', ['store', 'producer', 'missing'])
def test_failed_claim_is_not_retried(directory, failure):
    from ray.exceptions import ActorDiedError

    store = directory.return_value
    claim = store.take_ref.remote = AsyncMock()
    if failure == 'producer':
        claim.return_value = AsyncMock(side_effect=ActorDiedError())(), 1
    else:
        claim.side_effect = KeyError('key') if failure == 'missing' else ActorDiedError()
    with pytest.raises(KeyError if failure == 'missing' else ActorDiedError):
        asyncio.run(resolve_routed_experts('key'))
    claim.assert_awaited_once_with('key')
    store.get.remote.assert_not_called()
    store.discard.remote = AsyncMock()
    asyncio.run(discard_routed_experts('next'))
    store.discard.remote.assert_awaited_once_with('next')
    assert directory.call_count == (2 if failure == 'store' else 1)


def test_cancel_during_lookup(directory):
    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        released = asyncio.Event()
        store = directory.return_value
        store.discard.remote.side_effect = lambda key: released.set()

        def lookup(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            return store

        directory.side_effect = lookup
        task = asyncio.create_task(resolve_routed_experts('key'))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(released.wait(), 2)
        store.discard.remote.assert_called_once_with('key')
        store.take_ref.remote.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize('rows', [0, 3])
def test_base64_round_trip_without_ray(monkeypatch, rows):
    import base64

    from lmdeploy.routed_experts import encode_routed_experts

    monkeypatch.setitem(sys.modules, 'ray', None)
    routes = np.arange(48, dtype='>u2').reshape(6, 2, 4)[::2, :, ::2][:rows]
    routes[:, 0] = 65535
    value = encode_routed_experts(routes)
    assert value == dict(format='base64', dtype='uint16', shape=[rows, 2, 2],
                         data=base64.b64encode(routes.astype('<u2').tobytes()).decode('ascii'))
    actual = asyncio.run(resolve_routed_experts(value))
    assert actual.dtype == np.dtype('<u2')
    np.testing.assert_array_equal(actual, routes)
    asyncio.run(discard_routed_experts(value))


@pytest.mark.parametrize('bad', [
    dict(format='unknown'), dict(dtype='object'), dict(data=123), dict(data='!!!AAA='),
    dict(shape=[True, 1, 1]), dict(shape=[-1, 1, 1]), dict(shape=[2, 1, 1]), dict(shape=[1, 1]),
])
def test_invalid_base64(bad):
    value = dict(format='base64', dtype='uint16', shape=[1, 1, 1], data='AAA=')
    with pytest.raises(ValueError):
        asyncio.run(resolve_routed_experts({**value, **bad}))
