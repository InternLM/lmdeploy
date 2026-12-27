"""Distributed weight completion must unblock empty-init inference after KV
wakeup."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import APIRouter

from lmdeploy.serve.core.async_engine import AsyncEngine
from lmdeploy.serve.openai.endpoints.management import register
from lmdeploy.serve.openai.protocol import UpdateWeightsFromDistributedRequest


def make_endpoint(*, success=True, tags=('weights', 'kv_cache')):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.backend = 'pytorch'
    engine.sleeping_tags = set(tags)
    engine.is_sleeping = bool(tags)
    engine.engine = SimpleNamespace(
        update_weights_from_distributed=AsyncMock(return_value=(success, 'done')),
        complete_weights_update=Mock(),
        wakeup=Mock(),
    )
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    endpoint = next(route.endpoint for route in router.routes if route.path == '/update_weights_from_distributed')
    return engine, endpoint


@pytest.mark.parametrize('finished,success', [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize('tags', [('weights', 'kv_cache'), ('kv_cache',)])
def test_only_successful_final_bucket_completes_weights(finished, success, tags):
    engine, endpoint = make_endpoint(success=success, tags=tags)
    request = UpdateWeightsFromDistributedRequest(names=[], dtypes=[], shapes=[], group_name='train', finished=finished)
    response = asyncio.run(endpoint(request))
    assert response.status_code == (200 if success else 400)
    engine.engine.update_weights_from_distributed.assert_awaited_once_with(request)
    if success and finished:
        engine.engine.complete_weights_update.assert_called_once_with()
        assert engine.sleeping_tags == {'kv_cache'}
    else:
        engine.engine.complete_weights_update.assert_not_called()
        assert engine.sleeping_tags == set(tags)
    assert engine.is_sleeping  # Finalization never runs inference/warmup on its own.
    engine.engine.wakeup.assert_not_called()


def test_empty_init_ready_after_finalization_and_kv_wakeup():
    engine, endpoint = make_endpoint()
    request = UpdateWeightsFromDistributedRequest(names=[], dtypes=[], shapes=[], group_name='train', finished=True)
    asyncio.run(endpoint(request))
    engine.wakeup(['kv_cache'])
    assert not engine.is_sleeping
    assert not engine.sleeping_tags
    engine.engine.wakeup.assert_called_once_with(['kv_cache'])


def test_transfer_exception_does_not_complete_weights():
    engine, endpoint = make_endpoint()
    engine.engine.update_weights_from_distributed.side_effect = RuntimeError('transfer failed')
    request = UpdateWeightsFromDistributedRequest(names=[], dtypes=[], shapes=[], group_name='train', finished=True)
    with pytest.raises(RuntimeError, match='transfer failed'):
        asyncio.run(endpoint(request))
    engine.engine.complete_weights_update.assert_not_called()
    assert engine.sleeping_tags == {'weights', 'kv_cache'}
    assert engine.is_sleeping


@pytest.mark.parametrize('level,version,status', [(1, 'stale', 409), (1, '', 400), (2, 'v1', 400)])
def test_rejected_versioned_sleep_preserves_serving_state(level, version, status):
    engine, _ = make_endpoint(tags=())
    engine.stop_all_session = AsyncMock()
    engine.engine.sleep = AsyncMock()
    engine.engine.can_reuse_weight_version = AsyncMock(return_value=False)
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    sleep = next(route.endpoint for route in router.routes if route.path == '/sleep')

    request = SimpleNamespace(query_params={'level': str(level), 'weight_version': version})
    response = asyncio.run(sleep(request))

    assert response.status_code == status
    assert not engine.is_sleeping and not engine.sleeping_tags
    engine.stop_all_session.assert_not_awaited()
    engine.engine.sleep.assert_not_awaited()
    if status == 409:
        engine.engine.can_reuse_weight_version.assert_awaited_once_with(version)
    else:
        engine.engine.can_reuse_weight_version.assert_not_awaited()


def test_queued_versioned_sleep_does_not_abort_sessions_after_refresh_and_wakeup():
    """A stale sleep queued behind refresh and wakeup must see the new
    epoch."""
    from starlette.datastructures import QueryParams

    async def exercise():
        frontend, _ = make_endpoint()
        frontend.stop_all_session = AsyncMock()
        frontend.engine.sleep = AsyncMock()
        entered, release = asyncio.Event(), asyncio.Event()
        version = 'v1'

        async def refresh(_request):
            nonlocal version
            entered.set()
            await release.wait()
            version = 'v2'
            return True, 'updated'

        frontend.engine.update_weights_from_distributed = refresh
        frontend.engine.can_reuse_weight_version = AsyncMock(side_effect=lambda v: v == version)
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        routes = {route.path: route.endpoint for route in router.routes}
        req = UpdateWeightsFromDistributedRequest(names=[], dtypes=[], shapes=[], group_name='g', finished=True,
                                                  weight_version='v2')
        update = asyncio.create_task(routes['/update_weights_from_distributed'](req))
        await entered.wait()
        wake = asyncio.create_task(routes['/wakeup'](SimpleNamespace(query_params=QueryParams('tags=kv_cache'))))
        sleep = asyncio.create_task(routes['/sleep'](SimpleNamespace(query_params=QueryParams('weight_version=v1'))))
        await asyncio.sleep(0)
        frontend.engine.wakeup.assert_not_called()
        frontend.engine.can_reuse_weight_version.assert_not_awaited()
        release.set()
        results = await asyncio.wait_for(asyncio.gather(update, wake, sleep), 3)
        assert [item.status_code for item in results] == [200, 200, 409]
        frontend.stop_all_session.assert_not_awaited()
        frontend.engine.sleep.assert_not_awaited()
        assert not frontend.is_sleeping and not frontend.sleeping_tags

    asyncio.run(exercise())


def test_cancelled_http_waiter_does_not_abandon_inflight_weight_update():
    """Request cancellation must not release admission or skip completion."""
    import threading

    import anyio
    import httpx
    from fastapi import FastAPI

    async def exercise():
        frontend, _ = make_endpoint()
        backend = frontend.engine
        backend_tags = set(frontend.sleeping_tags)
        backend.complete_weights_update.side_effect = lambda: backend_tags.remove('weights')
        backend.wakeup.side_effect = backend_tags.difference_update
        release = threading.Event()
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        version = 'v1'

        def worker():
            nonlocal version
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            version = 'v2'
            return True, 'updated'

        backend.update_weights_from_distributed = lambda _: asyncio.to_thread(worker)

        async def check_version(expected):
            # This check must happen after both the RPC and bookkeeping.
            backend.complete_weights_update.assert_called_once_with()
            assert version == 'v2' and frontend.sleeping_tags == backend_tags == {'kv_cache'}
            return expected == version

        backend.can_reuse_weight_version = check_version
        app = FastAPI()
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        app.include_router(router)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            async def refresh():
                with anyio.CancelScope() as scope:
                    scope_ready.set_result(scope)
                    await client.post('/update_weights_from_distributed', json=dict(
                        names=[], dtypes=[], shapes=[], group_name='g', finished=True, weight_version='v2'))

            scope_ready = loop.create_future()
            update = asyncio.create_task(refresh())
            try:
                await asyncio.wait_for(entered.wait(), 3)
                sleep = asyncio.create_task(client.post('/sleep?weight_version=v1', json={}))
                (await scope_ready).cancel()
                await asyncio.wait_for(update, 3)
                backend.complete_weights_update.assert_not_called()
                assert not sleep.done()
            finally:
                release.set()
            assert (await asyncio.wait_for(sleep, 3)).status_code == 409
            assert (await client.post('/wakeup?tags=kv_cache', json={})).status_code == 200
            assert not frontend.is_sleeping and frontend.sleeping_tags == backend_tags == set()

    asyncio.run(exercise())


@pytest.mark.parametrize('query', ['', '?weight_version=v1'])
def test_sleep_retry_does_not_wait_for_another_dp_round(query):
    """A sleeping DP worker cannot acknowledge another sleep until wakeup."""
    import httpx
    from fastapi import FastAPI

    async def exercise():
        frontend, _ = make_endpoint(tags=())
        frontend.stop_all_session = AsyncMock()
        backend = frontend.engine
        backend.get_sleep_error = AsyncMock(return_value=None)
        backend.can_reuse_weight_version = AsyncMock(side_effect=lambda v: v == 'v1')
        frontend.backend_config = SimpleNamespace(dp=2)
        sleeping = asyncio.Event()
        sleeping.set()

        async def sleep(level, weight_version=None):
            await sleeping.wait()
            sleeping.clear()

        backend.sleep = AsyncMock(side_effect=sleep)
        backend.wakeup.side_effect = lambda tags: sleeping.set() if 'kv_cache' in tags else None
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        app = FastAPI()
        app.include_router(router)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            for suffix, status in [(query, 200), (query, 200), ('?weight_version=stale', 409), ('?level=2', 409)]:
                response = await client.post('/sleep' + suffix, json={})
                assert response.status_code == status
            other = '' if query else '?weight_version=v1'
            assert (await client.post('/sleep' + other, json={})).status_code == 409
            assert (await client.post('/wakeup?tags=weights', json={})).status_code == 200
            assert (await client.post('/sleep' + query, json={})).status_code == 409
            assert frontend.sleeping_tags == {'kv_cache'} and not sleeping.is_set()
            assert (await client.post('/wakeup?tags=kv_cache', json={})).status_code == 200
        backend.sleep.assert_awaited_once()
        frontend.stop_all_session.assert_awaited_once()
        assert backend.wakeup.call_count == 2
        assert sleeping.is_set() and not frontend.is_sleeping

    asyncio.run(asyncio.wait_for(exercise(), 5))


@pytest.mark.parametrize('fail_offload', [False, True])
def test_empty_init_offloads_once_before_retry(fail_offload):
    """Initial tags do not prove that the model was offloaded successfully."""
    import httpx
    from fastapi import FastAPI

    async def exercise():
        frontend, _ = make_endpoint()
        frontend._initial_offload_pending = True
        frontend._sleep_request = None
        frontend.stop_all_session = AsyncMock()
        backend = frontend.engine
        backend.get_sleep_error = AsyncMock(return_value=None)
        backend.get_health_status = AsyncMock(return_value={'alive': True, 'sleeping_tags': ['weights', 'kv_cache']})
        backend.sleep = AsyncMock(side_effect=RuntimeError('offload failed') if fail_offload else None)
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        app = FastAPI()
        app.include_router(router)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            first = await client.post('/sleep?level=2', json={})
            retry = await client.post('/sleep?level=2', json={})
            assert (first.status_code, retry.status_code) == ((500, 409) if fail_offload else (200, 200))
            backend.sleep.assert_awaited_once_with(2)
            frontend.stop_all_session.assert_awaited_once()
            if not fail_offload:
                assert (await client.post('/wakeup?tags=weights', json={})).status_code == 200
                backend.wakeup.assert_called_once_with(['weights'])
                assert frontend.sleeping_tags == {'kv_cache'}

    asyncio.run(exercise())
