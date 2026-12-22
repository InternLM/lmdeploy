import asyncio
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray

from lmdeploy.messages import EngineOutput, ResponseType
from lmdeploy.pytorch.engine.engine_instance import SharedStore
from lmdeploy.pytorch.engine.mp_engine.base_worker import (
    EngineOutputGather,
    StreamMailbox,
    StreamPollResult,
)
from lmdeploy.pytorch.engine.mp_engine.ray_engine import RayEngineWorker, RayMPEngine


@pytest.mark.parametrize('settings,expected', [
    ({}, 1),
    (dict(tp=4), 4),
    (dict(tp=8, dp=2), 4),
    (dict(tp=8, dp=2, mlp_tp_size=4), 2),
    (dict(tp=4, dp=4, ep=8), 2),
    (dict(tp=1, dp=2, ep=8), 4),
])
@pytest.mark.parametrize('external', [False, True])
def test_ray_mp_allocates_attention_workers(monkeypatch, settings, expected, external):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch import ray as ray_utils

    external_pg = SimpleNamespace(bundle_specs=[{'GPU': 1.0}] * 8) if external else None
    monkeypatch.setattr(ray, 'is_initialized', lambda: True)
    monkeypatch.setattr(ray, 'cluster_resources', lambda: {'GPU': 8})
    monkeypatch.setattr(ray.util, 'get_current_placement_group', lambda: external_pg)
    monkeypatch.setattr(ray.util, 'get_node_ip_address', lambda: '127.0.0.1')
    placement_group = Mock(side_effect=lambda specs, **kwargs: SimpleNamespace(bundle_specs=specs))
    monkeypatch.setattr(ray.util, 'placement_group', placement_group)
    monkeypatch.setattr(ray_utils, '_wait_until_pg_ready', Mock())
    config = PytorchEngineConfig(**settings) if settings else None
    ctx = RayMPEngine._init_ray(None, config)
    if external:
        assert ctx.get_placement_group() is external_pg
        placement_group.assert_not_called()
    else:
        assert len(ctx.get_placement_group().bundle_specs) == expected


@pytest.mark.parametrize('direct', [False, True])
def test_shared_store_claims_once_and_only_truncates_metadata(monkeypatch, direct):
    import numpy as np

    data = np.arange(3, dtype=np.uint16)
    ref = ray.ObjectRef.from_random()
    put = Mock(return_value=ref)
    monkeypatch.setattr(ray, 'put', put)
    store = SharedStore()
    key = store.put_ref((ref, len(data)), nbytes=data.nbytes) if direct else store.put(data)
    assert store.truncate(key, 2) == store.truncate(key, 3) == key
    assert store.stats()['pending_bytes'] == data.nbytes
    assert store.take_ref(key) == (ref, 2)
    assert put.call_count == int(not direct)
    with pytest.raises(KeyError):
        store.take_ref(key)


def test_trimming_does_not_lease_an_engine_instance(monkeypatch):
    from unittest.mock import AsyncMock

    from lmdeploy.pytorch.engine import engine_instance
    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase

    truncate = AsyncMock(return_value='key')
    store = SimpleNamespace(truncate=SimpleNamespace(remote=truncate))
    monkeypatch.setattr(engine_instance, '_SHARED_STORE', store)
    worker = EngineWorkerBase.__new__(EngineWorkerBase)
    assert asyncio.run(worker.trim_routed_experts('key', 2)) == 'key'
    truncate.assert_awaited_once_with('key', 2)


def test_multimodal_resume_does_not_wait_for_a_free_streaming_instance():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase

    resume = AsyncMock()
    worker = EngineWorkerBase.__new__(EngineWorkerBase)
    worker.engine = SimpleNamespace(create_instance=lambda: SimpleNamespace(async_resume_multimodal=resume))
    inputs = dict(input_ids=[1], multimodal=['pixels'])
    asyncio.run(worker.instance_resume_multimodal(7, 13, inputs))
    resume.assert_awaited_once_with(7, 13, inputs)


def _make_worker(stream=None):
    worker = RayEngineWorker.__new__(RayEngineWorker)
    worker._stream_id = 0
    worker._stream_aiter = {}
    worker._stream_task = {}
    worker._engine_output_gather = EngineOutputGather()
    if stream is not None:
        worker.instance_async_stream_infer = stream
    return worker


class _FakeRayMPEngine(RayMPEngine):

    def __init__(self):
        self.create_started = asyncio.Event()
        self.allow_create = asyncio.Event()
        self.get_started = asyncio.Event()
        self.allow_get = asyncio.Event()
        self.drop_called = asyncio.Event()
        self.drop_stream_ids = []
        self.stream_id = 260606
        self.wait_for_create = True
        self.poll_result = StreamPollResult(
            output=EngineOutput(ResponseType.FINISH, [1]),
            has_output=True,
            done=True,
        )

    async def _collective_rpc_async(self, func, *args, **kwargs):
        if func == 'create_stream_task':
            self.create_started.set()
            if self.wait_for_create:
                await self.allow_create.wait()
            return self.stream_id
        if func == 'get_stream_task_result':
            self.get_started.set()
            await self.allow_get.wait()
            return self.poll_result
        if func == 'drop_stream_task':
            self.drop_stream_ids.append(args[0])
            self.drop_called.set()
            return None
        raise AssertionError(f'Unexpected fake Ray RPC: {func}')


class _LocalRayMPEngine(RayMPEngine):

    def __init__(self, worker):
        self.worker = worker

    async def _collective_rpc_async(self, func, *args, **kwargs):
        return await getattr(self.worker, func)(*args, **kwargs)


async def _async_test_ray_stream_startup_cancel_drops_remote_stream():
    engine = _FakeRayMPEngine()
    init_done = asyncio.Event()
    stream = engine._collective_rpc_streaming_async('instance_async_stream_infer', init_done)
    stream_task = asyncio.create_task(stream.__anext__())

    await asyncio.wait_for(engine.create_started.wait(), timeout=1)
    stream_task.cancel()
    with suppress(asyncio.CancelledError):
        await stream_task

    assert not init_done.is_set()
    engine.allow_create.set()
    await asyncio.wait_for(init_done.wait(), timeout=1)
    await asyncio.wait_for(engine.drop_called.wait(), timeout=1)
    assert engine.drop_stream_ids == [engine.stream_id]


def test_ray_stream_startup_cancel_drops_remote_stream():
    asyncio.run(_async_test_ray_stream_startup_cancel_drops_remote_stream())


async def _async_test_ray_stream_cancel_after_start_drops_remote_stream():
    engine = _FakeRayMPEngine()
    engine.wait_for_create = False
    init_done = asyncio.Event()
    stream = engine._collective_rpc_streaming_async('instance_async_stream_infer', init_done)
    stream_task = asyncio.create_task(stream.__anext__())

    await asyncio.wait_for(init_done.wait(), timeout=1)
    await asyncio.wait_for(engine.get_started.wait(), timeout=1)
    stream_task.cancel()
    with suppress(asyncio.CancelledError):
        await stream_task

    await asyncio.wait_for(engine.drop_called.wait(), timeout=1)
    assert engine.drop_stream_ids == [engine.stream_id]


def test_ray_stream_cancel_after_start_drops_remote_stream():
    asyncio.run(_async_test_ray_stream_cancel_after_start_drops_remote_stream())


async def _async_test_ray_get_stream_task_result_after_drop_is_idempotent():
    worker = _make_worker()

    poll_result = await worker.get_stream_task_result(404)
    assert poll_result == StreamPollResult(done=True)

    stream_id = 123
    stream_out = StreamMailbox()
    worker._stream_aiter[stream_id] = stream_out

    get_task = asyncio.create_task(worker.get_stream_task_result(stream_id))
    await asyncio.sleep(0)
    worker._stream_aiter.pop(stream_id)

    stream_out.publish(None)
    stream_out.finish()
    poll_result = await asyncio.wait_for(get_task, timeout=1)

    assert poll_result == StreamPollResult(output=None, has_output=True, done=True)


def test_ray_get_stream_task_result_after_drop_is_idempotent():
    asyncio.run(_async_test_ray_get_stream_task_result_after_drop_is_idempotent())


async def _async_test_ray_stream_does_not_repeat_final_output():
    allow_close = asyncio.Event()

    async def fake_stream(notify_add_msg_func=None):
        notify_add_msg_func()
        yield EngineOutput(ResponseType.FINISH, [3, 4, 5])
        # Keep the generator alive after its final yield, matching async
        # session cleanup in EngineInstance.async_stream_infer.
        await allow_close.wait()

    engine = _LocalRayMPEngine(_make_worker(fake_stream))
    stream = engine._collective_rpc_streaming_async('instance_async_stream_infer', asyncio.Event())
    outputs_task = asyncio.create_task(anext(stream))
    output = await asyncio.wait_for(outputs_task, timeout=1)
    assert output.token_ids == [3, 4, 5]

    allow_close.set()
    with suppress(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=1)
        raise AssertionError('final output was repeated')


def test_ray_stream_does_not_repeat_final_output():
    asyncio.run(_async_test_ray_stream_does_not_repeat_final_output())


async def _async_test_ray_stream_error_before_first_output():

    async def failing_stream(notify_add_msg_func=None):
        notify_add_msg_func()
        raise RuntimeError('injected stream failure')
        yield

    engine = _LocalRayMPEngine(_make_worker(failing_stream))
    outputs = [
        output async for output in engine._collective_rpc_streaming_async(
            'instance_async_stream_infer', asyncio.Event())
    ]
    assert [output.status for output in outputs] == [ResponseType.INTERNAL_ENGINE_ERROR]
    assert outputs[0].error_msg == 'builtins.RuntimeError: injected stream failure'


def test_ray_stream_error_before_first_output():
    asyncio.run(_async_test_ray_stream_error_before_first_output())


def test_engine_output_gather_preserves_logprob_carrier_states():
    for carrier in [None, [], [{2: -0.5}]]:
        gather = EngineOutputGather()
        final = EngineOutput(ResponseType.FINISH, [], logprobs=carrier)
        gather.add(1, final)
        assert gather.pop(1, final).logprobs == carrier
        assert 1 not in gather._output


def test_pd_stream_bypasses_exhausted_mp_instances_and_releases_its_slot(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.messages import GenerationConfig
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineInstancePool

    monkeypatch.setattr(envs, 'pd_max_pending_receives', 1)

    class Instance:
        async def async_stream_infer(self, session_id, input_ids, gen_config):
            yield EngineOutput(ResponseType.SUCCESS, [1])
            yield EngineOutput(ResponseType.FINISH, [2])

    async def run():
        pool = EngineInstancePool(SimpleNamespace(engine_config=SimpleNamespace(max_batch_size=1),
                                                  create_instance=Instance))
        config = GenerationConfig()
        config.migration_request = SimpleNamespace(handoff=object())
        async with pool.instance(), pool.instance():
            stream = pool.async_stream_infer(1, [0], gen_config=config)
            assert (await asyncio.wait_for(anext(stream), 1)).status == ResponseType.SUCCESS
            with pytest.raises(RuntimeError, match='PD engine instance limit'):
                await anext(pool.async_stream_infer(2, [0], gen_config=config))
            await stream.aclose()
            assert not pool.pd_instances
            assert pool.pool.empty()
        assert pool.pool.qsize() == 2

    asyncio.run(run())


@pytest.mark.parametrize('flag', [None, '0', '1'])
def test_r3_direct_transfer_flag(monkeypatch, flag):
    import runpy

    from lmdeploy.pytorch import envs

    name = 'LMDEPLOY_R3_DIRECT_TRANSFER'
    if flag is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, flag)
    assert runpy.run_path(envs.__file__)['r3_direct_transfer'] is (flag == '1')


def test_shared_store_reregistration(monkeypatch):
    import numpy as np

    from lmdeploy.pytorch.engine import engine_instance

    clock = Mock(return_value=0.)
    monkeypatch.setattr(engine_instance, 'monotonic', clock)
    store = SharedStore()
    ref = ray.ObjectRef.from_random()
    a = store.put_ref((ref, 5), nbytes=5)
    clock.return_value = 1.
    other = ray.ObjectRef.from_random()
    monkeypatch.setattr(ray, 'put', lambda _: other)
    store.put(np.zeros(6, dtype=np.uint8))
    clock.return_value = 2.
    assert store.put_ref((ref, 7), nbytes=7) == a
    assert store.stats()['pending_bytes'] == 13
    clock.return_value = 1. + store._TTL
    assert store.stats()['expired'] == 1
    assert store.stats()['pending_bytes'] == 7
    assert store.take_ref(a) == (ref, 7)
    assert store.stats()['pending_keys'] == 0


def test_pending_bytes_and_expiry(monkeypatch):
    import numpy as np

    from lmdeploy.pytorch.engine import engine_instance

    clock = Mock(return_value=10.)
    monkeypatch.setattr(engine_instance, 'monotonic', clock)
    store = SharedStore()
    ref = ray.ObjectRef.from_random()
    key = store.put_ref((ref, 10), nbytes=400)
    clock.return_value += 0.5
    assert store.truncate(key, 2) == key
    assert store.stats()['pending_bytes'] == 400
    clock.return_value += 1
    monkeypatch.setattr(ray, 'put', lambda x: ray.ObjectRef.from_random())
    other = store.put(np.zeros(20, dtype=np.uint16))
    assert store.stats()['pending_bytes'] == 440
    assert store.truncate(other, 2) == other
    clock.return_value = 10 + 6 * 3600 - 1
    assert store.stats()['pending_bytes'] == 440
    clock.return_value += 1
    with pytest.raises(KeyError):
        store.take_ref(key)
    assert store.stats()['expired'] == 1
    assert store.stats()['pending_bytes'] == 40
    assert store.take_ref(other)[1] == 2
    assert store.stats()['pending_keys'] == 0
    store.put_ref((ref, 10), nbytes=400)
    store.clear()
    assert store.stats()['pending_bytes'] == 0
    assert store.stats()['peak_pending_bytes'] == 440


def test_store_death_does_not_invalidate_new_handle(monkeypatch):
    from lmdeploy.pytorch.engine import engine_instance as module

    old, current = Mock(), Mock()
    monkeypatch.setattr(module, '_SHARED_STORE', old)
    with pytest.raises(ray.exceptions.ActorDiedError):
        with module._shared_store():
            module._SHARED_STORE = current
            raise ray.exceptions.ActorDiedError()
    assert module._SHARED_STORE is current
    with pytest.raises(ray.exceptions.ActorDiedError):
        with module._shared_store():
            raise ray.exceptions.ActorDiedError()
    assert module._SHARED_STORE is None


def test_shared_store_reaps_without_reads(monkeypatch):
    from threading import Event

    store = SharedStore()
    store._TTL = 0
    store._SWEEP_INTERVAL = 0.01
    finished = Event()
    sweep = store._sweep

    def run():
        sweep()
        finished.set()

    monkeypatch.setattr(store, '_sweep', run)
    key = store.put_ref((ray.ObjectRef.from_random(), 8), nbytes=80)
    assert finished.wait(timeout=3)
    # stats() would itself expire the key.
    with store._lock:
        assert key not in store._pending
        assert store._expired == 1
        assert store._pending_bytes == 0


@pytest.mark.parametrize('polled', [False, True])
def test_drop_discards_only_undelivered_routes(monkeypatch, polled):
    from lmdeploy.pytorch.engine import engine_instance

    store = Mock()
    monkeypatch.setattr(engine_instance, '_SHARED_STORE', store)
    worker = _make_worker()
    mailbox = worker._stream_aiter[1] = StreamMailbox()
    mailbox.publish(EngineOutput(ResponseType.CANCEL, [], routed_experts='key'))
    mailbox.finish()

    async def run():
        if polled:
            result = await worker.get_stream_task_result(1)
            assert result.output.routed_experts == 'key'
        await worker.drop_stream_task(1)

    asyncio.run(run())
    if polled:
        store.discard.remote.assert_not_called()
    else:
        store.discard.remote.assert_called_once_with('key')


@pytest.mark.parametrize('cancel', [False, True])
def test_ray_poll_delivery_owns_routes(monkeypatch, cancel):
    store = Mock()
    monkeypatch.setattr(ray, 'get_actor', Mock(return_value=store))

    async def run():
        drained = asyncio.Event()
        reply = asyncio.get_running_loop().create_future()
        discarded = asyncio.Event()
        store.discard.remote.side_effect = lambda key: discarded.set()

        class PollRef:
            def __await__(self):
                # Like a Ray ObjectRef, cancellation affects only this waiter.
                drained.set()
                return asyncio.shield(reply).__await__()

        worker = Mock()
        worker.get_stream_task_result.remote.return_value = PollRef()
        client = SimpleNamespace(worker=worker)
        recv = asyncio.create_task(RayMPEngine._collective_rpc_async(client, 'get_stream_task_result', 1))
        await asyncio.wait_for(drained.wait(), timeout=1)
        if cancel:
            recv.cancel()
            with pytest.raises(asyncio.CancelledError):
                await recv
        output = EngineOutput(ResponseType.FINISH, [], routed_experts='key')
        reply.set_result(StreamPollResult(output=output, has_output=True, done=True))
        if cancel:
            await asyncio.wait_for(discarded.wait(), timeout=2)
            store.discard.remote.assert_called_once_with('key')
        else:
            assert (await recv).output is output
            store.discard.remote.assert_not_called()
        worker.get_stream_task_result.remote.assert_called_once_with(1)

    asyncio.run(run())
