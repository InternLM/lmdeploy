# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from lmdeploy.messages import GenerationConfig, ResponseType
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.pytorch.engine.request import RequestManager, RequestType, Response


class Sender:
    sender_id = 0

    def __init__(self):
        self.sessions = set()
        self.batches = []
        self.gate = None
        self.registration_gate = None
        self.fail = False

    def is_loop_alive(self):
        return True

    def batched_send_async(self, kinds, data):
        self.batches.append((list(kinds), data))
        out = []
        for kind, item in zip(kinds, data):
            sid = item['session_id']
            status = ResponseType.SUCCESS
            if kind == RequestType.ADD_SESSION:
                if sid in self.sessions:
                    status = ResponseType.SESSION_REPEAT
                else:
                    self.sessions.add(sid)
            elif kind == RequestType.END_SESSION:
                self.sessions.discard(sid)
            out.append(SimpleNamespace(kind=kind, sid=sid, type=status, data=item, step=0))
        return out

    async def async_recv(self, resp, **kwargs):
        if resp.kind == RequestType.ADD_SESSION and self.registration_gate is not None:
            await self.registration_gate.wait()
        if resp.kind == RequestType.ADD_MESSAGE:
            if self.gate is not None:
                await self.gate.wait()
            if self.fail:
                raise RuntimeError('receiver failed')
            await asyncio.sleep(0)
            resp.step += 1
            resp.type = ResponseType.SUCCESS if resp.step == 1 else ResponseType.FINISH
            resp.data = dict(token_ids=np.array([resp.sid] * resp.step))
        return resp


def instance():
    sender = Sender()
    obj = EngineInstance.__new__(EngineInstance)
    obj.req_sender = sender
    obj.max_input_len = 32
    obj._enable_transfer_obj_ref = False
    manager = RequestManager()
    manager.senders[0] = sender
    obj.engine = SimpleNamespace(vocab_size=100, req_manager=manager)
    return obj, sender


@pytest.mark.parametrize('terminal', [ResponseType.FINISH, ResponseType.CANCEL])
def test_stream_receives_updates_while_sender_is_paused(monkeypatch, terminal):
    async def run():
        obj, _ = instance()
        manager = obj.engine.req_manager
        obj.req_sender = manager.build_sender()
        sender_paused = asyncio.Event()
        monkeypatch.setattr(manager, 'prepare_send', sender_paused.wait)
        resp = Response(ResponseType.SUCCESS, obj.req_sender.sender_id, asyncio.Event())
        stream = obj._async_stream_response(resp, 1, 0, 0)

        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert not pending.done()
        resp.data = dict(token_ids=np.array([7, 8]))
        resp.event.set()
        first = await asyncio.wait_for(pending, 1)
        assert first.status == ResponseType.SUCCESS
        assert first.token_ids == [7, 8]

        resp.type = terminal
        resp.data = dict(token_ids=np.array([7, 8, 9]))
        resp.event.set()
        last = await asyncio.wait_for(anext(stream), 1)
        assert last.status == terminal
        assert last.token_ids == [9]
        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    asyncio.run(run())


def test_batch_routed_experts_start_len():
    obj, sender = instance()
    configs = [GenerationConfig(routed_experts_start_len=start) for start in (0, 2)]
    with pytest.raises(ValueError, match='prompt length'):
        asyncio.run(obj.async_batch_infer([1, 2], [[1], [2]], configs))
    assert not sender.batches

    receive = sender.async_recv
    routes = np.arange(3)

    async def with_routes(resp, **kwargs):
        response = await receive(resp, **kwargs)
        if response.type == ResponseType.FINISH:
            response.data['routed_experts'] = routes
        return response

    sender.async_recv = with_routes
    outputs = asyncio.run(obj.async_batch_infer([1, 2], [[1, 1], [2, 2]], configs))
    assert [out.routed_experts.tolist() for out in outputs] == [[0, 1, 2], [2]]
    assert not sender.sessions


def test_complete_batch_queued_and_results_ordered():
    async def run():
        obj, sender = instance()
        configs = [GenerationConfig(max_new_tokens=n) for n in [2, 3, 4]]
        out = await obj.async_batch_infer([9, 3, 7], [[1], [2], [3]], configs)
        assert [x.token_ids for x in out] == [[9, 9], [3, 3], [7, 7]]
        assert all(x.status == ResponseType.FINISH for x in out)
        assert not sender.sessions
        assert [b[0][0] for b in sender.batches] == [
            RequestType.ADD_SESSION, RequestType.ADD_MESSAGE, RequestType.END_SESSION]
        assert [x['sampling_param'].max_new_tokens for x in sender.batches[1][1]] == [2, 3, 4]
        assert len(sender.batches[1][0]) == 3
    asyncio.run(run())


@pytest.mark.parametrize('phase', ['registration', 'generation'])
def test_cancel_releases_owned_sessions(phase):
    async def run():
        obj, sender = instance()
        sender.gate = asyncio.Event()
        if phase == 'registration':
            sender.registration_gate = asyncio.Event()
        task = asyncio.create_task(obj.async_batch_infer([1, 2], [[3], [4]]))
        for _ in range(10):
            await asyncio.sleep(0)
        task.cancel()
        if sender.registration_gate:
            sender.registration_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not sender.sessions
        sender.gate.set()
        await obj.async_batch_infer([1, 2], [[3], [4]])
        assert not sender.sessions
    asyncio.run(run())


def test_exception_cleans_batch_and_preserves_existing_sessions():
    async def run():
        obj, sender = instance()
        sender.fail = True
        with pytest.raises(RuntimeError, match='receiver failed'):
            await obj.async_batch_infer([1, 2], [[3], [4]])
        assert not sender.sessions
        sender.sessions.add(8)
        with pytest.raises(RuntimeError, match='registration failed'):
            await obj.async_batch_infer([8, 9], [[3], [4]])
        assert sender.sessions == {8}
    asyncio.run(run())


@pytest.mark.parametrize(('ids', 'tokens'), [([1, 1], [[2], [3]]), ([1], [[]]), ([1], [[100]]), ([1, 2], [[1]])])
def test_invalid_batch_does_not_enqueue(ids, tokens):
    obj, sender = instance()
    with pytest.raises(ValueError):
        asyncio.run(obj.async_batch_infer(ids, tokens))
    assert sender.batches == []


def test_repeated_cancellation_waits_for_cleanup():
    async def run():
        obj, sender = instance()
        sender.gate = asyncio.Event()
        end_started = asyncio.Event()
        end_finish = asyncio.Event()
        receive = sender.async_recv

        async def delayed(resp, **kwargs):
            if resp.kind == RequestType.END_SESSION:
                end_started.set()
                await end_finish.wait()
            return await receive(resp, **kwargs)

        sender.async_recv = delayed
        task = asyncio.create_task(obj.async_batch_infer([1], [[2]]))
        for _ in range(10):
            await asyncio.sleep(0)
        task.cancel()
        await end_started.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        end_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not sender.sessions
    asyncio.run(run())


def test_engine_shutdown_releases_only_batch_owned_sessions():
    async def run():
        obj, sender = instance()
        sender.sessions.add(99)
        sender.is_loop_alive = lambda: False
        obj.engine.end_session = sender.sessions.discard
        await obj.async_batch_infer([1, 2], [[3], [4]])
        assert sender.sessions == {99}
        assert all(RequestType.END_SESSION not in kinds for kinds, _ in sender.batches)
    asyncio.run(run())


def test_batch_keeps_scoring_and_generation_separate():
    obj, sender = instance()
    cfg = GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=0)
    with pytest.raises(ValueError, match='separate batches'):
        asyncio.run(obj.async_batch_infer([1, 2], [[1], [2]], [cfg, GenerationConfig()]))
    assert not sender.batches


def test_batch_rejects_scoring_start_outside_prompt():
    obj, sender = instance()
    cfg = GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=2)
    with pytest.raises(ValueError, match='source position'):
        asyncio.run(obj.async_batch_infer([1], [[2, 3]], [cfg]))
    assert not sender.batches


@pytest.mark.parametrize('mode', ['stop', 'error', 'cancel', 'bad_return'])
def test_public_output_processor_releases_all_owned_sessions(mode):
    async def run():
        obj, sender = instance()
        cancelled = []
        async def cancel(sid):
            cancelled.append(sid)
        obj.async_cancel = cancel
        async def process(sid, output):
            if mode == 'error':
                raise RuntimeError('processor failed')
            if mode == 'cancel':
                raise asyncio.CancelledError
            if mode == 'bad_return':
                return None
            output.status = ResponseType.FINISH
            return output
        if mode == 'stop':
            output = await obj.async_batch_infer([9, 3], [[1], [2]], output_processor=process)
            assert [item.token_ids for item in output] == [[9], [3]]
            assert sorted(cancelled) == [3, 9]
        else:
            expected = {'error': RuntimeError, 'cancel': asyncio.CancelledError, 'bad_return': TypeError}[mode]
            with pytest.raises(expected):
                await obj.async_batch_infer([9, 3], [[1], [2]], output_processor=process)
        assert not sender.sessions
        # A following batch reuses the same IDs without inheriting cleanup state.
        await obj.async_batch_infer([9, 3], [[1], [2]])
    asyncio.run(run())


@pytest.mark.parametrize('scoring_first', [False, True])
def test_overlapping_batch_modes_share_engine_admission(scoring_first):
    async def run():
        first, sender = instance()
        second, _ = instance()
        second.engine = first.engine
        second.req_sender = sender
        sender.gate = asyncio.Event()
        score = GenerationConfig(max_new_tokens=0, logprob_start_len=0, logprobs=0)
        generate = GenerationConfig(max_new_tokens=1)
        current, other = (score, generate) if scoring_first else (generate, score)

        def submit(obj, sid, cfg):
            return obj.async_batch_infer([sid], [[1, 2]], [cfg])

        one = asyncio.create_task(submit(first, 1, current))
        two = asyncio.create_task(submit(second, 2, current))
        while sender.sessions != {1, 2}:
            await asyncio.sleep(0)
        before = len(sender.batches)
        with pytest.raises(ValueError, match='before switching modes'):
            await submit(second, 3, other)
        assert len(sender.batches) == before

        one.cancel()
        with pytest.raises(asyncio.CancelledError):
            await one
        with pytest.raises(ValueError, match='before switching modes'):
            await submit(first, 3, other)
        sender.gate.set()
        await two
        await submit(first, 3, other)
        assert not sender.sessions

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_generation_config_positional_response_format():
    # The first 20 fields precede response_format in the public constructor.
    prefix = [1, 0, False, 1., 0, 0., 1., 1., False, None, None, None, None, None, None, True, True, 0, 0, None]
    fmt = {'type': 'json_object'}
    cfg = GenerationConfig(*prefix, fmt, None, 'generation', return_token_ranks=True)
    assert cfg.response_format == fmt
    assert cfg.output_logits == 'generation'
    assert cfg.return_token_ranks


@pytest.mark.parametrize(('cache', 'preserve', 'owned'), [(False, False, True), (True, False, False),
                                                       (False, True, False)])
def test_stream_marks_disposable_session(cache, preserve, owned):
    from unittest.mock import AsyncMock

    obj, sender = instance()

    def send(kind, data):
        response = sender.batched_send_async([kind], [data])[0]
        response.is_done = False
        return response

    sender.send_async = send
    obj.async_end = AsyncMock()

    async def collect():
        cfg = GenerationConfig(max_new_tokens=2, with_cache=cache, preserve_cache=preserve)
        return [out async for out in obj.async_stream_infer(13, [1, 2], cfg)]

    outputs = asyncio.run(collect())
    assert [t for output in outputs for t in output.token_ids] == [13, 13]
    assert sender.batches[1][1][0]['ends_with_request'] is owned
    obj.async_end.assert_awaited_once_with(13)
