# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from lmdeploy.pytorch.disagg.messages import PDTransferResult
from lmdeploy.pytorch.engine.engine import Engine
from tests.pytorch.engine.test_pd_failure_recovery import make_transfer
from tests.pytorch.paging.test_pd_coordinator import make_export, make_stateful_pd_scheduler


@pytest.mark.parametrize('terminal', ['completed', 'failed_drained'])
def test_shutdown_keeps_renewing_cancelled_receive_until_drain(monkeypatch, terminal):
    from lmdeploy.pytorch.engine import engine_loop
    monkeypatch.setattr(engine_loop, 'PD_RENEW_INTERVAL', .01)

    async def run():
        entered, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            entered.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status=terminal)]

        loop, prefill, seq, _ = make_transfer(migrate)
        control = loop.engine_conn.control
        actions = []

        async def record(peer, request):
            actions.append(request.action)
            return await control(peer, request)

        loop.engine_conn.control = record
        task = asyncio.create_task(loop._receive_handoff(seq))
        loop._pd_receive_tasks.add(task)
        task.add_done_callback(loop._pd_receive_tasks.discard)
        await entered.wait()
        loop.scheduler.end_session(seq.session_id)
        drain = asyncio.create_task(loop.drain_pd_transfers(timeout=2))
        # Receive polling wakes once a second even when native I/O makes no progress.
        await asyncio.sleep(1.1)
        assert 'renew' in actions and not drain.done()
        assert loop.scheduler.pd_coordinator.snapshot()['pinned_blocks'] > 0
        complete.set()
        await drain
        await loop.engine_conn.flush_controls()
        assert not loop._pd_native_jobs and not loop.scheduler.pd_coordinator.has_pending()
        assert not prefill.pd_coordinator.has_pending()

    asyncio.run(run())


def test_shutdown_timeout_preserves_native_job_and_cache_holds():
    async def run():
        entered, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            entered.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='failed_drained')]

        loop, prefill, seq, _ = make_transfer(migrate)
        task = asyncio.create_task(loop._receive_handoff(seq))
        loop._pd_receive_tasks.add(task)
        task.add_done_callback(loop._pd_receive_tasks.discard)
        await entered.wait()
        loop.scheduler.end_session(seq.session_id)
        before = monotonic()
        try:
            with pytest.raises(RuntimeError, match='worker process termination'):
                await loop.drain_pd_transfers(timeout=.03)
            assert monotonic() - before < .5
            assert not task.done() and all(not job.done() for job in loop._pd_native_jobs)
            assert loop.scheduler.pd_coordinator.snapshot()['pinned_blocks'] > 0
            assert prefill.pd_coordinator.snapshot()['pinned_blocks'] > 0
        finally:
            complete.set()
            await task
            await loop.engine_conn.flush_controls()

    asyncio.run(run())


@pytest.mark.parametrize('drains', [False, True])
def test_engine_drains_pd_before_stop_and_terminates_on_failure(monkeypatch, drains):
    from lmdeploy.pytorch.disagg.conn.protocol import PDControlRequest
    from lmdeploy.pytorch.engine import engine_loop

    scheduler, seq, handoff = make_export()
    owner = scheduler.pd_coordinator
    fields = dict(transfer_id=handoff.transfer_id, engine_epoch=owner.epoch, receiver_epoch='decode')
    owner.control(PDControlRequest(action='claim', **fields))
    engine = Engine.__new__(Engine)
    engine.scheduler, engine.cache_config = scheduler, scheduler.cache_config
    engine.end_session = scheduler.end_session
    engine._block_new_inputs = Mock()
    engine.req_manager = Mock()
    engine.executor = Mock(drain_for_shutdown=AsyncMock())
    loop = SimpleNamespace(migration_event=None, start=Mock(), stop=Mock(), wait_tasks=AsyncMock())

    async def drain():
        loop.stop.assert_not_called()
        engine._block_new_inputs.assert_called_once()
        assert owner.exports[handoff.transfer_id].revoked
        if not drains:
            raise RuntimeError('PD shutdown timed out')
        released = owner.control(PDControlRequest(action='release', **fields))
        scheduler.end_session(released.session_id)

    loop.drain_pd_transfers = AsyncMock(side_effect=drain)
    monkeypatch.setattr(engine_loop, 'build_engine_loop', lambda _: loop)
    if drains:
        asyncio.run(engine.async_loop())
        engine.executor.release.assert_called_once()
        engine.executor.terminate.assert_not_called()
        assert not owner.has_pending()
    else:
        with pytest.raises(RuntimeError, match='PD shutdown timed out'):
            asyncio.run(engine.async_loop())
        engine.executor.terminate.assert_called_once()
        engine.executor.release.assert_not_called()
        assert owner.has_pending()
    loop.stop.assert_called_once()


def test_uni_timeout_requires_host_exit_without_releasing_buffers():
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    executor = UniExecutor.__new__(UniExecutor)
    executor.model_agent = Mock()
    with pytest.raises(RuntimeError, match='stop the host process'):
        executor.terminate()
    executor.model_agent.release.assert_not_called()


def test_ray_pd_timeout_kills_workers_without_running_cache_cleanup(monkeypatch):
    ray = pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
    executor = RayExecutor.__new__(RayExecutor)
    executor.workers = [object(), object()]
    executor.ray_ctx = Mock()
    executor.collective_rpc = Mock()
    kill = Mock()
    monkeypatch.setattr(ray, 'kill', kill)
    executor.terminate()
    assert kill.call_args_list == [call(worker, no_restart=True) for worker in executor.workers]
    executor.collective_rpc.assert_not_called()
    executor.ray_ctx.shutdown.assert_called_once()


def test_mp_pd_timeout_uses_process_termination_and_join():
    from lmdeploy.pytorch.engine.executor.mp_executor import MPExecutor
    executor = MPExecutor.__new__(MPExecutor)
    executor.release = Mock()
    executor.terminate()
    executor.release.assert_called_once()



@pytest.mark.parametrize('state_only', [False, True])
def test_engine_shutdown_drains_pending_pd_forward_without_transfers(monkeypatch, state_only):
    from lmdeploy.pytorch.engine import engine_loop

    scheduler = make_stateful_pd_scheduler()
    lifecycle, states = scheduler.sequence_lifecycle, scheduler.state_manager
    seq = scheduler.add_session(1).add_sequence([1])
    if state_only:
        states.allocate(seq)
    forward = lifecycle.submit_pd_forward([seq])
    slot = seq.logical_state
    scheduler.end_session(seq.session_id)
    assert not scheduler.sessions and not scheduler.pd_coordinator.has_pending()
    assert not scheduler.cache_config.use_mooncake_store and scheduler.hot_swa is None

    engine = Engine.__new__(Engine)
    engine.scheduler, engine.cache_config = scheduler, scheduler.cache_config
    engine._block_new_inputs = Mock()
    loop = SimpleNamespace(migration_event=None, start=Mock(), stop=Mock(), wait_tasks=AsyncMock(),
                           drain_pd_transfers=AsyncMock())
    monkeypatch.setattr(engine_loop, 'build_engine_loop', lambda _: loop)
    events = []

    async def drain():
        loop.stop.assert_called_once()
        assert lifecycle._pd_completed < forward
        if state_only:
            assert states._runtime_state_refs == {slot: 1}
        events.append('worker drain')

    finish = scheduler.finish_kv_transfers_after_worker_drain

    def finish_after_drain():
        assert events == ['worker drain']
        finish()
        assert lifecycle._pd_completed == forward
        assert not states._runtime_state_refs
        events.append('retire paging')

    monkeypatch.setattr(scheduler, 'finish_kv_transfers_after_worker_drain', finish_after_drain)
    engine.executor = Mock(drain_for_shutdown=AsyncMock(side_effect=drain),
                           release=lambda: events.append('release'))
    asyncio.run(engine.async_loop())
    assert events == ['worker drain', 'retire paging', 'release']
    engine.executor.drain_for_shutdown.assert_awaited_once()
    loop.drain_pd_transfers.assert_not_awaited()
