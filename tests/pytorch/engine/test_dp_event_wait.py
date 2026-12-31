# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.engine.model_agent.dp_utils import DistGatherScalar, wait_dist_work
from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
from lmdeploy.utils import get_logger


class _FakeTorchFuture:

    def __init__(self, *, done=False, error=None):
        self._done = done
        self._error = error
        self._callbacks = []

    def done(self):
        return self._done

    def add_done_callback(self, cb):
        if self._done:
            cb(self)
        else:
            self._callbacks.append(cb)

    def value(self):
        if self._error is not None:
            raise self._error
        return None

    def set_done(self, error=None):
        self._error = error
        self._done = True
        for cb in self._callbacks:
            cb(self)
        self._callbacks.clear()


class _FakeWork:

    def __init__(self, *, completed=False, future=None, fail_get_future=False):
        self._completed = completed
        self._future = future
        self._fail_get_future = fail_get_future
        self.wait_calls = 0

    def is_completed(self):
        return self._completed

    def get_future(self):
        if self._fail_get_future:
            raise NotImplementedError('no future')
        return self._future

    def wait(self):
        self.wait_calls += 1


class _BlockingCudaEvent:

    def __init__(self, *, error=None):
        self._ready = threading.Event()
        self._error = error
        self.sync_calls = 0
        self.wait_calls = 0
        self.entered = threading.Event()

    def query(self):
        return self._ready.is_set()

    def synchronize(self):
        self.sync_calls += 1
        self.entered.set()
        self._ready.wait(2.0)
        if self._error is not None:
            raise self._error

    def wait(self):
        self.wait_calls += 1

    def trigger(self):
        self._ready.set()


def test_wait_dist_work_fast_path_already_completed():
    work = _FakeWork(completed=True)
    asyncio.run(wait_dist_work(work))
    assert work.wait_calls == 1


def test_wait_dist_work_wakes_immediately_on_future_callback():
    fut = _FakeTorchFuture()
    work = _FakeWork(completed=False, future=fut)

    def _complete():
        work._completed = True
        fut.set_done()

    async def _run():
        t0 = time.monotonic()
        task = asyncio.create_task(wait_dist_work(work, timeout=1.0))
        await asyncio.sleep(0.01)
        assert not task.done()
        threading.Thread(target=_complete, daemon=True).start()
        await asyncio.wait_for(task, timeout=0.5)
        assert time.monotonic() - t0 < 0.5

    asyncio.run(_run())
    assert work.wait_calls == 1


def test_wait_dist_work_nccl_early_done_future_polls_is_completed():
    fut = _FakeTorchFuture(done=True)
    work = _FakeWork(completed=False, future=fut)

    async def _run():
        task = asyncio.create_task(wait_dist_work(work, timeout=0.005))
        await asyncio.sleep(0.015)
        assert not task.done()
        work._completed = True
        await asyncio.wait_for(task, timeout=0.5)

    asyncio.run(_run())
    assert work.wait_calls == 1


def test_wait_dist_work_without_future_or_is_completed_calls_wait():
    work = SimpleNamespace(wait=Mock())
    asyncio.run(wait_dist_work(work))
    work.wait.assert_called_once_with()


def test_wait_dist_work_propagates_future_error():
    fut = _FakeTorchFuture()
    work = _FakeWork(completed=False, future=fut)

    async def _run():
        task = asyncio.create_task(wait_dist_work(work, timeout=1.0))
        await asyncio.sleep(0)
        fut.set_done(RuntimeError('gloo failed'))
        with pytest.raises(RuntimeError, match='gloo failed'):
            await asyncio.wait_for(task, timeout=0.5)

    asyncio.run(_run())
    assert work.wait_calls == 0


def test_wait_dist_work_handles_cancellation_and_fallback_poll():
    fut = _FakeTorchFuture()
    work = _FakeWork(completed=False, future=fut)

    async def _cancel():
        task = asyncio.create_task(wait_dist_work(work, timeout=1.0))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Completing after cancellation must not raise.
        fut.set_done()

    asyncio.run(_cancel())

    poll_work = _FakeWork(completed=False, fail_get_future=True)

    async def _poll():
        async def _finish():
            await asyncio.sleep(0.01)
            poll_work._completed = True

        t = asyncio.create_task(_finish())
        await asyncio.wait_for(wait_dist_work(poll_work, timeout=0.002), timeout=0.5)
        await t

    asyncio.run(_poll())
    assert poll_work.wait_calls == 1


def test_dist_gather_scalar_uses_wait_dist_work(monkeypatch):
    fut = _FakeTorchFuture()
    work = _FakeWork(completed=False, future=fut)

    def _fake_ag(out, inp, group=None, async_op=True):
        out.copy_(torch.tensor([1, 2]))
        return work

    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', _fake_ag)
    gather = DistGatherScalar(1, size=2)

    async def _run():
        task = asyncio.create_task(gather.async_wait(timeout=1.0))
        await asyncio.sleep(0)
        work._completed = True
        fut.set_done()
        return await asyncio.wait_for(task, timeout=0.5)

    vals = asyncio.run(_run())
    assert vals.tolist() == [1, 2]
    assert work.wait_calls == 1


def _make_dp_maker(ready_event, dummy=None):
    wake_event = asyncio.Event()
    agent = SimpleNamespace(
        dist_ctx=SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, enable_microbatch=False), attn_tp_group=None),
        model_config=SimpleNamespace(vocab_size=16),
        cache_config=SimpleNamespace(max_batches=4, role=None),
        inputs_strategy=SimpleNamespace(),
        device='cpu',
        _pre_in_que=asyncio.Queue(),
        _in_que=asyncio.Queue(),
        _input_wake_event=wake_event,
        state=SimpleNamespace(is_sleeping=False),
    )
    maker = DPForwardInputsMaker.__new__(DPForwardInputsMaker)
    maker.model_agent = agent
    maker.dist_ctx = agent.dist_ctx
    maker._pre_in_que = agent._pre_in_que
    maker._in_que = agent._in_que
    maker._ready_event = ready_event
    maker._ready_event_executor = None
    maker._ready_event_future = None
    maker._use_ready_event_executor = True
    maker._make_dummy_forward_inputs = lambda: dummy if dummy is not None else {'inputs': 'dummy'}
    return maker, agent, wake_event


def test_dp_maker_wakes_on_real_input_without_polling(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_PREPROCESS_POLL_INTERVAL', 5.0)
    ev = _BlockingCudaEvent()

    async def _run():
        maker, agent, wake = _make_dp_maker(ev)
        try:
            task = asyncio.create_task(maker.get())
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: ev.entered.wait(1.0))
            assert not task.done()
            # Re-entering wait should reuse the single synchronize call.
            real = {'inputs': 'real'}
            agent._pre_in_que.put_nowait(real)
            wake.set()
            await asyncio.sleep(0.01)
            assert not task.done()  # still waiting for preprocess -> _in_que
            agent._pre_in_que.get_nowait()
            agent._in_que.put_nowait(real)
            wake.set()
            res = await asyncio.wait_for(task, timeout=0.5)
            assert res is real
            assert ev.sync_calls == 1
        finally:
            ev.trigger()
            maker.close()

    asyncio.run(_run())


def test_dp_maker_wakes_on_ready_event_and_returns_dummy(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_PREPROCESS_POLL_INTERVAL', 5.0)
    ev = _BlockingCudaEvent()
    dummy = {'inputs': 'dummy'}

    async def _run():
        maker, _, _ = _make_dp_maker(ev, dummy=dummy)
        try:
            task = asyncio.create_task(maker.get())
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: ev.entered.wait(1.0))
            assert not task.done()
            ev.trigger()
            res = await asyncio.wait_for(task, timeout=0.5)
            assert res is dummy
            assert ev.sync_calls == 1
        finally:
            ev.trigger()
            maker.close()

    asyncio.run(_run())


def test_dp_maker_wakes_on_sleep_immediately(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_PREPROCESS_POLL_INTERVAL', 5.0)
    ev = _BlockingCudaEvent()
    dummy = {'inputs': 'sleep_dummy'}

    async def _run():
        maker, agent, wake = _make_dp_maker(ev, dummy=dummy)
        try:
            task = asyncio.create_task(maker.get())
            await asyncio.sleep(0.01)
            agent.state.is_sleeping = True
            wake.set()
            res = await asyncio.wait_for(task, timeout=0.5)
            assert res is dummy
        finally:
            ev.trigger()
            maker.close()

    asyncio.run(_run())


def test_dp_maker_propagates_ready_event_error_and_cancellation(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_PREPROCESS_POLL_INTERVAL', 5.0)
    ev_err = _BlockingCudaEvent(error=RuntimeError('cuda error'))

    async def _err():
        maker, _, _ = _make_dp_maker(ev_err)
        try:
            task = asyncio.create_task(maker.get())
            await asyncio.sleep(0.01)
            ev_err.trigger()
            with pytest.raises(RuntimeError, match='cuda error'):
                await asyncio.wait_for(task, timeout=0.5)
        finally:
            maker.close()

    asyncio.run(_err())

    ev_cancel = _BlockingCudaEvent()

    async def _cancel():
        maker, _, _ = _make_dp_maker(ev_cancel)
        try:
            task = asyncio.create_task(maker.get())
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            ev_cancel.trigger()
            maker.close()

    asyncio.run(_cancel())


def test_dp_maker_wait_for_inputs_propagates_parent_cancellation(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_PREPROCESS_POLL_INTERVAL', 5.0)

    ev_wait = _BlockingCudaEvent()

    async def _cancel_while_waiting():
        maker, _, _ = _make_dp_maker(ev_wait)
        try:
            task = asyncio.create_task(maker._wait_for_inputs_or_ready_event())
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: ev_wait.entered.wait(1.0))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            ev_wait.trigger()
            maker.close()

    asyncio.run(_cancel_while_waiting())

    ev_cleanup = _BlockingCudaEvent()

    class _CancelParentOnWakeCleanupEvent(asyncio.Event):

        def __init__(self):
            super().__init__()
            self.parent_task = None

        async def wait(self):
            try:
                return await super().wait()
            except asyncio.CancelledError:
                if self.parent_task is not None:
                    self.parent_task.cancel()
                raise

    async def _cancel_during_cleanup():
        maker, agent, _ = _make_dp_maker(ev_cleanup)
        wake_event = _CancelParentOnWakeCleanupEvent()
        agent._input_wake_event = wake_event
        try:
            task = asyncio.create_task(maker._wait_for_inputs_or_ready_event())
            wake_event.parent_task = task
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: ev_cleanup.entered.wait(1.0))
            ev_cleanup.trigger()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=0.5)
        finally:
            ev_cleanup.trigger()
            maker.close()

    asyncio.run(_cancel_during_cleanup())


def test_dp_maker_step_clears_cached_future_and_calls_wait(monkeypatch):
    ev1 = _BlockingCudaEvent()
    ev2 = Mock()
    monkeypatch.setattr(torch.cuda, 'Event', Mock(return_value=ev2))

    async def _run():
        maker, agent, wake = _make_dp_maker(ev1)
        try:
            task = asyncio.create_task(maker.get())
            await asyncio.sleep(0.01)
            agent._in_que.put_nowait({'inputs': 'real'})
            wake.set()
            await asyncio.wait_for(task, timeout=0.5)
            assert maker._ready_event_future is not None
            maker.step()
            assert maker._ready_event_future is None
            assert ev1.wait_calls == 1
            assert maker._ready_event is ev2
            ev2.record.assert_called_once_with()
        finally:
            ev1.trigger()
            maker.close()

    asyncio.run(_run())


def test_dp_maker_ignores_non_event_wake_and_exits_after_sync():
    from unittest.mock import MagicMock

    class _StickyEvent:
        def query(self):
            return False

        def synchronize(self):
            return None

    async def _run():
        maker, agent, _ = _make_dp_maker(_StickyEvent())
        try:
            # synchronize() returning succeeds even if a mock's query() stays False.
            res = await asyncio.wait_for(maker.get(), timeout=0.5)
            assert res == {'inputs': 'dummy'}
            # MagicMock on _input_wake_event is ignored instead of raising TypeError.
            agent._input_wake_event = MagicMock()
            assert maker._get_input_wake_event() is None
        finally:
            maker.close()

    asyncio.run(_run())


def test_create_ready_event_falls_back_when_blocking_unsupported(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.inputs_maker import _create_ready_event

    sentinel = object()
    calls = []

    def _fake_event(*args, **kwargs):
        calls.append((args, kwargs))
        if 'blocking' in kwargs:
            raise TypeError('blocking not supported')
        return sentinel

    monkeypatch.setattr(torch.cuda, 'Event', _fake_event)
    assert _create_ready_event() is sentinel
    assert calls == [((), {'blocking': True}), ((), {})]


def test_notify_input_ready_suppresses_closed_loop_race():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    class _ClosingLoop:

        def is_closed(self):
            return False

        def call_soon_threadsafe(self, _cb):
            raise RuntimeError('Event loop is closed')

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent._input_wake_event = asyncio.Event()
    agent._input_wake_loop = _ClosingLoop()
    # Must not raise when the loop closes between is_closed() and call_soon_threadsafe().
    agent._notify_input_ready()


def test_dp_maker_followup_real_input_grace_catches_late_input(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import inputs_maker as mod

    monkeypatch.setattr(mod, '_FOLLOWUP_INPUT_GRACE_INTERVAL', 0.2)

    async def _run():
        ev1 = _BlockingCudaEvent()
        ev1.trigger()
        maker, agent, wake = _make_dp_maker(ev1)
        try:
            # Step 1: real input sets _prev_step_real = True.
            real1 = {'inputs': 'real1'}
            agent._in_que.put_nowait(real1)
            assert await asyncio.wait_for(maker.get(), timeout=0.5) is real1
            assert maker._prev_step_real is True

            # Step 2: _ready_event is already done, follow-up arrives 10 ms later.
            real2 = {'inputs': 'real2'}

            async def _deliver_late():
                await asyncio.sleep(0.01)
                agent._in_que.put_nowait(real2)
                wake.set()

            sender = asyncio.create_task(_deliver_late())
            res2 = await asyncio.wait_for(maker.get(), timeout=0.5)
            await sender
            assert res2 is real2
            assert maker._prev_step_real is True

            # Step 3: no follow-up arrives -> falls back to dummy after grace and resets _prev_step_real.
            monkeypatch.setattr(mod, '_FOLLOWUP_INPUT_GRACE_INTERVAL', 0.015)
            res3 = await asyncio.wait_for(maker.get(), timeout=0.5)
            assert res3 == {'inputs': 'dummy'}
            assert maker._prev_step_real is False

            # Step 4: after dummy step, grace is skipped immediately even with a huge grace interval.
            monkeypatch.setattr(mod, '_FOLLOWUP_INPUT_GRACE_INTERVAL', 5.0)
            t0 = time.monotonic()
            res4 = await asyncio.wait_for(maker.get(), timeout=0.5)
            assert res4 == {'inputs': 'dummy'}
            assert time.monotonic() - t0 < 0.2
        finally:
            maker.close()

    asyncio.run(_run())


def test_wait_dist_work_watchdog_recovers_missed_future_callback(monkeypatch, caplog):
    from lmdeploy.pytorch.engine.model_agent import dp_utils as mod

    monkeypatch.setattr(get_logger('lmdeploy'), 'propagate', True)
    monkeypatch.setattr(mod.logger, 'propagate', True)
    monkeypatch.setattr(mod, '_FUTURE_CALLBACK_CHECK_INTERVAL', 0.005)
    monkeypatch.setattr(mod, '_FUTURE_STALL_WARN_INTERVAL', 5.0)

    class _DroppedCallbackFuture(_FakeTorchFuture):

        def add_done_callback(self, _cb):
            # Simulate a lost C++ Future callback.
            pass

    # Case 1: future completes cleanly without firing callback.
    fut = _DroppedCallbackFuture()
    work = _FakeWork(completed=False, future=fut)

    async def _run_ok():
        task = asyncio.create_task(wait_dist_work(work, timeout=1.0))
        await asyncio.sleep(0.01)
        assert not task.done()
        work._completed = True
        fut._done = True
        await asyncio.wait_for(task, timeout=0.5)

    with caplog.at_level('WARNING', logger='lmdeploy'):
        asyncio.run(_run_ok())
    assert work.wait_calls == 1
    assert 'completed without invoking callback' in caplog.text

    # Case 2: future completes with error without firing callback -> exception still propagates.
    err_fut = _DroppedCallbackFuture()
    err_work = _FakeWork(completed=False, future=err_fut)

    async def _run_err():
        task = asyncio.create_task(wait_dist_work(err_work, timeout=1.0))
        await asyncio.sleep(0.01)
        err_fut._error = RuntimeError('dropped error')
        err_fut._done = True
        with pytest.raises(RuntimeError, match='dropped error'):
            await asyncio.wait_for(task, timeout=0.5)

    asyncio.run(_run_err())
    assert err_work.wait_calls == 0


def test_wait_dist_work_watchdog_recovers_work_completed_and_warns_on_stall(monkeypatch, caplog):
    from lmdeploy.pytorch.engine.model_agent import dp_utils as mod

    monkeypatch.setattr(get_logger('lmdeploy'), 'propagate', True)
    monkeypatch.setattr(mod.logger, 'propagate', True)
    monkeypatch.setattr(mod, '_FUTURE_CALLBACK_CHECK_INTERVAL', 0.005)
    monkeypatch.setattr(mod, '_FUTURE_STALL_WARN_INTERVAL', 0.015)

    fut = _FakeTorchFuture()
    work = _FakeWork(completed=False, future=fut)

    async def _run():
        task = asyncio.create_task(wait_dist_work(work, timeout=1.0))
        await asyncio.sleep(0.03)
        assert not task.done()
        # Complete work without ever marking torch_fut done.
        work._completed = True
        await asyncio.wait_for(task, timeout=0.5)

    with caplog.at_level('WARNING', logger='lmdeploy'):
        asyncio.run(_run())
    assert work.wait_calls == 1
    assert 'still waiting on dist work' in caplog.text
    assert 'is_completed() became True' in caplog.text


def test_wait_dist_work_watchdog_suppresses_benign_callback_race_warning(monkeypatch, caplog):
    from lmdeploy.pytorch.engine.model_agent import dp_utils as mod

    monkeypatch.setattr(get_logger('lmdeploy'), 'propagate', True)
    monkeypatch.setattr(mod.logger, 'propagate', True)
    monkeypatch.setattr(mod, '_FUTURE_CALLBACK_CHECK_INTERVAL', 0.005)
    monkeypatch.setattr(mod, '_FUTURE_CALLBACK_CONFIRM_INTERVAL', 0.02)
    monkeypatch.setattr(mod, '_FUTURE_STALL_WARN_INTERVAL', 5.0)

    # Case 1: _on_done ran right before _watchdog popped from loop._ready -> no warning.
    fut1 = _FakeTorchFuture()
    work1 = _FakeWork(completed=False, future=fut1)

    async def _run_queued_race():
        loop = asyncio.get_running_loop()
        orig_call_later = loop.call_later
        captured = []

        def _capture_call_later(delay, cb, *args):
            handle = orig_call_later(delay, cb, *args)
            captured.append(cb)
            return handle

        monkeypatch.setattr(loop, 'call_later', _capture_call_later)
        task = asyncio.create_task(wait_dist_work(work1, timeout=1.0))
        await asyncio.sleep(0)
        assert captured
        work1._completed = True
        fut1.set_done()
        # Simulate _watchdog executing before the queued call_soon_threadsafe(_resolve).
        captured[0]()
        await asyncio.wait_for(task, timeout=0.5)

    with caplog.at_level('WARNING', logger='lmdeploy'):
        asyncio.run(_run_queued_race())
    assert work1.wait_calls == 1
    assert 'wait_dist_work:' not in caplog.text

    # Case 2: done() flips just before _watchdog checks, then _on_done fires within confirm window -> no warning.
    fut2 = _FakeTorchFuture()
    work2 = _FakeWork(completed=False, future=fut2)

    async def _run_gil_handoff_race():
        task = asyncio.create_task(wait_dist_work(work2, timeout=1.0))
        await asyncio.sleep(0.001)
        # Flip _done without invoking callbacks yet, mimicking C++ before GIL acquire.
        work2._completed = True
        fut2._done = True
        await asyncio.sleep(0.008)
        # Now _on_done acquires the GIL and fires within the 20 ms confirm window.
        for cb in list(fut2._callbacks):
            cb(fut2)
        fut2._callbacks.clear()
        await asyncio.wait_for(task, timeout=0.5)

    caplog.clear()
    with caplog.at_level('WARNING', logger='lmdeploy'):
        asyncio.run(_run_gil_handoff_race())
    assert work2.wait_calls == 1
    assert 'wait_dist_work:' not in caplog.text


def test_dp_maker_connector_only_and_local_flush_steps():
    """Verify connector-only, pure-local flush, and invalid empty steps in
    DPForwardInputsMaker.get()."""
    async def _run():
        ev = _BlockingCudaEvent()
        ev.trigger()
        maker, agent, _ = _make_dp_maker(ev)
        dummy_fn = Mock(return_value={'inputs': 'dummy'})
        maker._make_dummy_forward_inputs = dummy_fn
        try:
            # 1. Connector-only step attaches dummy forward inputs and clears _prev_step_real.
            meta = object()
            maker._prev_step_real = True
            agent._in_que.put_nowait({'inputs': None, 'delta': None, 'kv_connector_metadata': meta})
            res = await asyncio.wait_for(maker.get(), timeout=0.5)
            assert res['inputs'] == 'dummy'
            assert res['delta'] is None
            assert res['kv_connector_metadata'] is meta
            assert maker._prev_step_real is False
            dummy_fn.assert_called_once_with()

            # 2. Pure-local flush step passes through untouched without building dummy inputs.
            dummy_fn.reset_mock()
            maker._prev_step_real = True
            flush_step = {
                'inputs': None,
                'delta': None,
                'kv_connector_metadata': None,
                'cache_inputs': SimpleNamespace(hot_swa_flush_plan=((0, 1), )),
            }
            agent._in_que.put_nowait(flush_step)
            res_flush = await asyncio.wait_for(maker.get(), timeout=0.5)
            assert res_flush is flush_step
            assert res_flush['inputs'] is None
            assert res_flush['delta'] is None
            assert maker._prev_step_real is False
            dummy_fn.assert_not_called()

            # 3. Empty step without connector metadata or flush plan raises AssertionError.
            dummy_fn.reset_mock()
            maker._prev_step_real = True
            agent._in_que.put_nowait({
                'inputs': None,
                'delta': None,
                'kv_connector_metadata': None,
                'cache_inputs': None,
            })
            with pytest.raises(AssertionError):
                await asyncio.wait_for(maker.get(), timeout=0.5)
            assert maker._prev_step_real is False
            dummy_fn.assert_not_called()

            # Empty hot_swa_flush_plan also raises AssertionError.
            agent._in_que.put_nowait({
                'inputs': None,
                'delta': None,
                'kv_connector_metadata': None,
                'cache_inputs': SimpleNamespace(hot_swa_flush_plan=()),
            })
            with pytest.raises(AssertionError):
                await asyncio.wait_for(maker.get(), timeout=0.5)
            dummy_fn.assert_not_called()
        finally:
            maker.close()

    asyncio.run(_run())
