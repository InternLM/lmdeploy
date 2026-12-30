# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 lifecycle admission through frontend, coordinator and MP
forwarding."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.responses import StreamingResponse

from lmdeploy.pytorch.engine.engine import Engine
from lmdeploy.pytorch.engine.mp_engine.base import MPEngine
from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase
from lmdeploy.pytorch.engine.request import RequestManager
from lmdeploy.serve.core.async_engine import AsyncEngine
from lmdeploy.serve.core.exceptions import RequestError
from lmdeploy.serve.managers import SessionManager
from lmdeploy.serve.openai.endpoints.management import register
from lmdeploy.serve.utils.server_utils import EngineSleepingMiddleware


class _LocalMPEngine(MPEngine):
    """Exercise production forwarding methods without allocating workers."""

    def __init__(self, engine):
        self.worker = EngineWorkerBase.__new__(EngineWorkerBase)
        self.worker.engine = engine

    async def _collective_rpc_async(self, func, *args, **kwargs):
        return await getattr(self.worker, func)(*args, **kwargs)

    def _collective_rpc(self, func, *args, **kwargs):
        return getattr(self.worker, func)(*args, **kwargs)


def _frontend(architecture='DFlash2DraftModel', through_mp=False):
    coordinator = Engine.__new__(Engine)
    coordinator.specdecode_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture])))
    coordinator.backend_config = SimpleNamespace(moe_backend='default')
    coordinator._sleeping_tags = set()
    coordinator._engine_loop = None
    coordinator.req_manager = RequestManager()
    coordinator.engine_conn = SimpleNamespace(reset=Mock())
    coordinator._block_new_inputs = Mock()
    coordinator._unblock_new_inputs = Mock()
    coordinator._cancel_and_end_all_sessions = Mock()
    coordinator.scheduler = SimpleNamespace(
        reset_cache_after_worker_drain=Mock(), pd_coordinator=SimpleNamespace(require_drained=Mock()))
    coordinator.executor = SimpleNamespace(
        sleep=AsyncMock(), wakeup=Mock(), update_weights_from_ipc=Mock(),
        get_checkpoint_engine_status=Mock(return_value=[
            dict(ready=True, message='ready', checkpoint_engine_version='0.4.2', device_uuid='GPU-test', rank=0)]))
    frontend = AsyncEngine.__new__(AsyncEngine)
    frontend.backend = 'pytorch'
    frontend.backend_config = SimpleNamespace(device_type='cuda')
    frontend.engine = _LocalMPEngine(coordinator) if through_mp else coordinator
    frontend.is_sleeping = False
    frontend.sleeping_tags = set()
    frontend.epoch = 0
    frontend.session_mgr = SessionManager()
    frontend.session_mgr.async_abort_all = AsyncMock(wraps=frontend.session_mgr.async_abort_all)
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=frontend))
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(EngineSleepingMiddleware, is_sleeping=lambda: frontend.is_sleeping)
    return frontend, coordinator, app


@pytest.mark.parametrize('through_mp', [False, True])
def test_rejected_sleep_preserves_active_stream_and_new_request(through_mp):
    async def run():
        frontend, coordinator, app = _frontend(through_mp=through_mp)
        started, release = asyncio.Event(), asyncio.Event()

        class Handle:
            cancelled = False

            async def async_cancel(self, session_id):
                self.cancelled = True
                release.set()

            async def async_stream_infer(self):
                yield 'first\n'
                started.set()
                await release.wait()
                if not self.cancelled:
                    yield 'last\n'

        handle = Handle()
        frontend.session_mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 1)

        @app.post('/generate')
        async def generate():
            session = frontend.session_mgr.get()

            async def stream():
                async with session.request_handle() as request_handle:
                    async for chunk in request_handle.async_stream_infer():
                        yield chunk
            return StreamingResponse(stream())

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url='http://test') as client:
            active = asyncio.create_task(client.post('/generate'))
            await asyncio.wait_for(started.wait(), 5)
            try:
                rejected = await client.post('/sleep?level=2', json={})
                assert not frontend.is_sleeping
                assert frontend.sleeping_tags == set()
                assert frontend.epoch == 0
                frontend.session_mgr.async_abort_all.assert_not_awaited()
                coordinator._block_new_inputs.assert_not_called()
                coordinator._cancel_and_end_all_sessions.assert_not_called()
                coordinator.executor.sleep.assert_not_awaited()
                coordinator.scheduler.pd_coordinator.require_drained.assert_not_called()
                coordinator.engine_conn.reset.assert_not_called()
                assert rejected.status_code == 400
                assert 'DFlash2' in rejected.text
                assert not active.done()
            finally:
                release.set()
                result = await asyncio.wait_for(active, 5)
            assert result.text == 'first\nlast\n'
            assert not handle.cancelled
            subsequent = await client.post('/generate')
            assert subsequent.status_code == 200
            assert subsequent.text == 'first\nlast\n'

    asyncio.run(run())


@pytest.mark.parametrize('through_mp', [False, True])
@pytest.mark.parametrize('architecture', ['DFlash2DraftModel', 'DFlashDraftModel'])
def test_ipc_readiness_after_level1_sleep_and_weights_wakeup(through_mp, architecture):
    async def run():
        frontend, coordinator, app = _frontend(architecture, through_mp)
        await frontend.sleep(1)
        frontend.wakeup(['weights'])
        assert frontend.sleeping_tags == {'kv_cache'}
        assert coordinator._sleeping_tags == {'kv_cache'}
        frontend.session_mgr.async_abort_all.assert_awaited_once()
        coordinator.executor.sleep.assert_awaited_once_with(1)
        coordinator.scheduler.pd_coordinator.require_drained.assert_called_once_with()
        coordinator.engine_conn.reset.assert_called_once_with()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url='http://test') as client:
            response = await client.get('/update_weights_from_ipc')
        assert response.status_code == 200
        status = response.json()
        assert status['ready'] == (architecture != 'DFlash2DraftModel')
        if architecture == 'DFlash2DraftModel':
            assert 'DFlash2' in status['message']
            with pytest.raises(ValueError, match='DFlash2'):
                await frontend.engine.update_weights_from_ipc(object())
        coordinator.executor.update_weights_from_ipc.assert_not_called()
        frontend.wakeup(['kv_cache'])
        assert not frontend.is_sleeping
        assert not coordinator._sleeping_tags

    asyncio.run(run())


@pytest.mark.parametrize('through_mp', [False, True])
def test_fp4_mega_level2_sleep_rejected_before_teardown(through_mp):
    async def run():
        frontend, coordinator, _ = _frontend('DFlashDraftModel', through_mp)
        coordinator.backend_config.moe_backend = 'deepgemm_mega_moe'
        coordinator.executor.model_config = SimpleNamespace(hf_config=SimpleNamespace(expert_dtype='fp4'))
        with pytest.raises(RequestError, match='Packed FP4 MegaMoE'):
            await frontend.sleep(2)
        frontend.session_mgr.async_abort_all.assert_not_awaited()
        coordinator.executor.sleep.assert_not_awaited()
        assert not frontend.is_sleeping
        await frontend.sleep(1)
        coordinator.executor.sleep.assert_awaited_once_with(1)
    asyncio.run(run())


@pytest.mark.parametrize('through_mp', [False, True])
def test_non_dflash2_level2_sleep_keeps_existing_behavior(through_mp):
    async def run():
        frontend, coordinator, _ = _frontend('DFlashDraftModel', through_mp)
        await frontend.sleep(2)
        frontend.session_mgr.async_abort_all.assert_awaited_once()
        coordinator.executor.sleep.assert_awaited_once_with(2)
        coordinator.scheduler.pd_coordinator.require_drained.assert_called_once_with()
        coordinator.engine_conn.reset.assert_called_once_with()
        assert frontend.is_sleeping
        assert frontend.sleeping_tags == {'weights', 'kv_cache'}
    asyncio.run(run())


def test_turbomind_sleep_does_not_require_pytorch_admission():
    frontend = AsyncEngine.__new__(AsyncEngine)
    frontend.backend = 'turbomind'
    frontend.is_sleeping = False
    frontend.sleeping_tags = set()
    frontend.stop_all_session = AsyncMock()
    frontend.engine = SimpleNamespace(sleep=AsyncMock())
    asyncio.run(frontend.sleep(2))
    frontend.stop_all_session.assert_awaited_once()
    frontend.engine.sleep.assert_awaited_once_with(2)


@pytest.mark.parametrize('through_mp', [False, True])
def test_failed_sleep_capability_query_does_not_abort_sessions(through_mp):
    async def run():
        frontend, coordinator, _ = _frontend(through_mp=through_mp)
        coordinator.get_sleep_error = AsyncMock(side_effect=RuntimeError('admission unavailable'))
        with pytest.raises(RuntimeError, match='admission unavailable'):
            await frontend.sleep(2)
        assert not frontend.is_sleeping
        assert not frontend.sleeping_tags
        assert frontend.epoch == 0
        frontend.session_mgr.async_abort_all.assert_not_awaited()
        coordinator.executor.sleep.assert_not_awaited()
    asyncio.run(run())


def test_execution_failure_is_not_misreported_as_admission_rejection():
    async def run():
        frontend, coordinator, app = _frontend()
        coordinator.executor.sleep.side_effect = ValueError('worker failed after drain')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url='http://test') as client:
            response = await client.post('/sleep?level=1', json={})
        assert response.status_code == 500
        assert frontend.is_sleeping
        # Once work has begun, do not blindly roll back the frontend flags.
        frontend.session_mgr.async_abort_all.assert_awaited_once()
        coordinator.executor.sleep.assert_awaited_once_with(1)
        coordinator.scheduler.reset_cache_after_worker_drain.assert_not_called()
        coordinator.engine_conn.reset.assert_not_called()
    asyncio.run(run())
