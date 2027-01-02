# Copyright (c) OpenMMLab. All rights reserved.
"""CPU-only coverage for the colocate mid-request suspend frame."""

import asyncio
import inspect
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import torch
from fastapi import APIRouter, FastAPI
from httpx import ASGITransport, AsyncClient
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from lmdeploy.messages import EngineOutput, GenerationConfig, ResponseType
from lmdeploy.metrics.metrics_processor import metrics_processor
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.engine.engine import Engine, InferOutput, response_reqs
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.guided_process import GuidedDecodingManager
from lmdeploy.pytorch.engine.mp_engine.base import MPEngine
from lmdeploy.pytorch.engine.request import Request, RequestManager, RequestType, Response
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy, _gather_generated_ids
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.serve.anthropic.endpoints import messages as anthropic_messages
from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest
from lmdeploy.serve.core.chat_runner import ChatRunner
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.core.generation_config import build_generation_config
from lmdeploy.serve.openai.chat_completions import register as register_chat
from lmdeploy.serve.openai.endpoints.management import register as register_management
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage
from lmdeploy.serve.utils.server_utils import EngineSleepingMiddleware


class _Tokenizer:

    def __init__(self):
        self.model = SimpleNamespace(model='fake-tokenizer')

    def indexes_containing_token(self, word):
        return [9] if word == '</s>' else []

    def decode(self, ids, **kwargs):
        return ''.join(str(int(i)) for i in ids)

    def detokenize_incrementally(self, ids, state, **kwargs):
        text = self.decode(ids[state.ids_offset:])
        state.ids_offset = len(ids)
        return text, state


class _Handle:

    def __init__(self, *, block_trim=None):
        self.trimmed, self.discarded, self.cancelled = [], [], []
        self.block_trim, self.trim_started = block_trim, asyncio.Event()

    async def async_cancel(self, session_id):
        self.cancelled.append(session_id)

    async def trim_routed_experts(self, key, num_rows):
        self.trim_started.set()
        if self.block_trim is not None:
            await self.block_trim.wait()
        self.trimmed.append((key, num_rows))
        return f'{key}-{num_rows}'

    async def discard_routed_experts_keys(self, keys):
        self.discarded.extend(keys)


class _Parser:
    tool_parser_cls = None
    supports_required_tool_choice = False

    def __init__(self, request):
        self.request, self.tool_parser, self.reasoning_tokens = request, None, 0

    def stream_chunk(self, text, token_ids, **kwargs):
        return [(DeltaMessage(content=text), False)] if text else []

    def parse_complete(self, text, token_ids=None, **kwargs):
        return text, None, None


def _make_engine(handle, safe_run_impl, *, policy_version=None):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.session_mgr = SimpleNamespace(remove=lambda session: None)
    engine.tokenizer = _Tokenizer()
    engine.num_spec_token = 0
    engine.safe_run = safe_run_impl
    engine.request_logger = SimpleNamespace(log_response=lambda *args: None)
    engine.policy_version = policy_version
    engine._resume_event = asyncio.Event()
    engine._resume_event.set()
    engine.epoch = 0
    engine.backend = 'pytorch'
    engine.backend_config = SimpleNamespace(dp=1, max_batch_size=1, adapters=[])
    engine.is_sleeping = False
    engine.sleeping_tags = set()
    engine._initial_offload_pending = False
    engine._sleep_mode = None
    engine.engine = SimpleNamespace(discard_routed_experts_keys=handle.discard_routed_experts_keys)
    return engine


def _make_session(handle, session_id=5):
    @asynccontextmanager
    async def request_handle(pd_receive=False):
        yield handle

    session = SimpleNamespace(
        session_id=session_id, epoch=None, request_handle=request_handle,
        abort_event=asyncio.Event(), _is_disconnected=None)

    async def async_abort():
        session.abort_event.set()

    session.async_abort = async_abort
    return session


def _prep(session, config, inputs=None):
    inputs = inputs or {'input_ids': [10]}
    return PreprocessedRequest(
        session=session, inputs=inputs, input_token_len=len(inputs['input_ids']),
        gen_config=config, adapter_name=None)


async def _collect(engine, prep):
    return [out async for out in engine.generate(prep)]


async def _async_value(value):
    return value


def _suspend_then(*outputs, new_version=None, event=None):
    async def gen(engine, kwargs):
        engine._resume_event.clear()
        for output in outputs:
            yield output
        if new_version is not None:
            engine.policy_version = new_version
            engine._resume_event.set()
        if event is not None:
            event.set()

    return gen


def _scripted_engine(handle, segments, *, policy_version=0):
    calls = []
    engine = None

    @asynccontextmanager
    async def safe_run(*args, **kwargs):
        calls.append(kwargs)
        segment = segments[len(calls) - 1]
        if callable(segment):
            gen = segment(engine, kwargs)
        else:
            async def gen():
                for output in segment:
                    yield output

            gen = gen()

        yield gen

    engine = _make_engine(handle, safe_run, policy_version=policy_version)
    return engine, calls


# ---------------------------------------------------------------------------
# Continuation sampling, grammar seeding and config fields.
# ---------------------------------------------------------------------------

def test_sampling_prefix_xgrammar_and_generation_config():
    scheduler = Scheduler(
        SchedulerConfig(max_batches=2, max_session_len=32),
        CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0),
        SequenceMeta(4, strategy=ARSequenceStrategy()))

    def add_session(session_id, length):
        seq = scheduler.add_session(session_id).add_sequence(np.arange(length))
        seq.sampling_param.repetition_penalty = 1.2
        return seq

    seq = add_session(1, 4)
    inputs = ARSamplingStrategy(0).make_sampling_inputs([seq])
    assert inputs.generated_ids_cpu.shape == (1, 0) and inputs.generated_ids_cpu.dtype == np.int64
    from lmdeploy.pytorch.engine.logits_process import _process_repetition_penalty_
    moved = inputs.to_device('cpu')
    assert _process_repetition_penalty_(torch.zeros((1, 16)), moved.generated_ids, moved.repetition_penalty).shape
    seq2 = add_session(2, 6)
    seq2.sampling_param.internal_output_prefix_len = 2
    assert _gather_generated_ids(
        [seq2], ARSamplingStrategy(0).make_sampling_inputs([seq2])).tolist() == [[4, 5]]

    vocab = {'<unk>': 0, '<eos>': 1, '<user>': 2, '<observation>': 3, 'ok': 4, 'bad': 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=HFTokenizer(WordLevel(vocab, unk_token='<unk>')),
        unk_token='<unk>', eos_token='<eos>', additional_special_tokens=['<user>', '<observation>'])
    seq3 = scheduler.add_session(3).add_sequence(np.array([4, 4]))
    seq3.sampling_param.repetition_penalty = 1.2
    seq3.sampling_param.response_format = {'type': 'regex_schema', 'regex_schema': 'okok'}
    seq3.sampling_param.internal_output_prefix_len = 2
    inputs3 = ARSamplingStrategy(0).make_sampling_inputs([seq3])
    assert inputs3.session_ctx[0]['initial_token_ids'] == (4, 4)
    manager = GuidedDecodingManager(tokenizer, len(tokenizer))
    matcher = manager.get_processors(inputs3.session_ctx, inputs3.response_formats)[0]
    mask = manager.allocate_batched_bitmap(1)
    manager.fill_bitmap(matcher, mask, 0)
    assert bool(int(mask[0, 1 // 32]) & (1 << (1 % 32)))

    with pytest.raises(ValueError):
        GenerationConfig(internal_output_prefix_len=-1)
    assert 'return_token_ids' not in GenerationConfig.__dataclass_fields__
    config = build_generation_config(
        ChatCompletionRequest(model='m', messages=[], input_ids=[1, 2], return_token_ids=True), {},
        max_new_tokens=2)
    assert config.internal_output_prefix_len == 0


# ---------------------------------------------------------------------------
# PERF-1: no per-token poll; disconnect binding and sleep-time polling.
# ---------------------------------------------------------------------------

def test_perf1_no_iter_results_binds_disconnect_and_polls_only_while_sleeping():
    async def run():
        assert not hasattr(ChatRunner, '_iter_results')
        session = SimpleNamespace(async_abort=AsyncMock(), _is_disconnected='previous')

        def output():
            return SimpleNamespace(
                response='ok', token_ids=[1], logprobs=None, input_token_len=3, generate_token_len=1,
                finish_reason='stop', cached_tokens=0, cache_block_ids=None, pd_handoff=None,
                routed_experts=None, stop_sequence=None, weight_version_spans=None)

        for mode in ('collect', 'stream'):
            raw = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
            seen = []

            async def generator():
                seen.append(session._is_disconnected is raw.is_disconnected)
                yield output()

            runner = ChatRunner(
                request=ChatCompletionRequest(model='m', messages=[]), response_parser=_Parser(None),
                gen_config=GenerationConfig(max_new_tokens=4), session=session,
                result_generator=generator(), session_manager=SimpleNamespace(remove=lambda s: None))
            if mode == 'collect':
                assert (await runner.collect(raw)).text == 'ok'
            else:
                assert len([chunk async for chunk in runner.stream(raw_request=raw)]) == 1
            assert seen == [True] and session._is_disconnected == 'previous'

        handle = _Handle()
        engine, _ = _scripted_engine(handle, [[EngineOutput(ResponseType.FINISH, [5])]], policy_version=0)
        engine._wait_for_resume = AsyncMock()
        outputs = await _collect(engine, _prep(_make_session(handle), GenerationConfig(max_new_tokens=4)))
        assert outputs[-1].finish_reason == 'length'
        engine._wait_for_resume.assert_not_awaited()

    asyncio.run(run())


def test_perf1_sleep_disconnect_polls_in_wait_for_resume_and_reclaims_keys():
    async def run():
        handle = _Handle()
        session = _make_session(handle)
        session._is_disconnected = lambda: _async_value(session.__dict__.get('disconnected', False))
        suspended = asyncio.Event()
        engine, calls = _scripted_engine(handle, [_suspend_then(
            EngineOutput(ResponseType.SUCCESS, [1]),
            EngineOutput(ResponseType.SUSPENDED, [2], routed_experts='k1'), event=suspended)],
            policy_version=0)
        task = asyncio.create_task(_collect(engine, _prep(
            session, GenerationConfig(max_new_tokens=8, return_routed_experts=True))))
        await asyncio.wait_for(suspended.wait(), timeout=1)
        started = time.monotonic()
        asyncio.get_running_loop().call_later(0.05, lambda: session.__setattr__('disconnected', True))
        outputs = await asyncio.wait_for(task, timeout=2)
        assert 0.4 <= time.monotonic() - started < 1.5
        assert outputs[-1].finish_reason == 'abort' and len(calls) == 1
        assert handle.discarded == ['k1']

    asyncio.run(run())


# ---------------------------------------------------------------------------
# RequestManager / Engine suspend state and BUG-1 / BUG-5 rollback.
# ---------------------------------------------------------------------------

class _FakeEngineLoop:

    def __init__(self, resp_queue=None, fail_drain=False):
        self.resp_queue = resp_queue if resp_queue is not None else asyncio.Queue()
        self.fail_drain, self.events = fail_drain, []

    async def drain_for_sleep(self):
        if self.fail_drain:
            raise RuntimeError('drain failed')
        self.events.append('drain')

    def resume_from_sleep(self):
        self.events.append('resume')

    def reset_runtime_state(self):
        self.events.append('reset_engine_loop')


class _FakeScheduler:

    def __init__(self, sessions=(), events=None):
        self.sessions = {session.session_id: session for session in sessions}
        self.ended, self.events = [], events if events is not None else []
        self.pd_coordinator = SimpleNamespace(require_drained=lambda: None)

    def get_sessions(self):
        return list(self.sessions.values())

    def get_session(self, session_id):
        return self.sessions.get(session_id)

    def end_session(self, session_id):
        self.events.append('end')
        self.ended.append(session_id)
        self.sessions.pop(session_id, None)

    def reset_cache_after_worker_drain(self):
        pass


class _FakeExecutor:

    def __init__(self, fail=False):
        self.sleep_calls, self.wakeup_calls, self.fail = [], [], fail

    async def sleep(self, level=1, **kwargs):
        if self.fail:
            raise RuntimeError('executor sleep failed')
        self.sleep_calls.append(level)

    def wakeup(self, tags=None):
        self.wakeup_calls.append(tags)


def _response(resp_type=ResponseType.SUCCESS):
    return Response(type=resp_type, sender_id=0, event=asyncio.Event())


def _new_engine(*, sessions=(), fail_drain=False, resp_queue=None):
    engine = Engine.__new__(Engine)
    engine.req_manager = RequestManager()
    engine._engine_loop = _FakeEngineLoop(resp_queue, fail_drain=fail_drain)
    engine.engine_conn = SimpleNamespace(reset=lambda: None)
    engine.specdecode_config = None
    engine._sleeping_tags = set()
    engine.scheduler = _FakeScheduler(sessions)
    engine.executor = _FakeExecutor()
    return engine


def test_bug1_blocked_reject_type_and_sleep_rollback_never_leaks():
    async def run():
        manager = RequestManager()
        sender = manager.build_sender()
        types = {RequestType.ADD_SESSION, RequestType.ADD_MESSAGE}
        manager.block_request_types(types, suspend=False)
        manager.block_request_types(types, suspend=True)
        assert manager._blocked_reject_type is ResponseType.SUSPENDED
        manager.block_request_types(types, suspend=False)
        assert manager._blocked_reject_type is ResponseType.CANCEL
        manager.block_request_types(types, suspend=True)
        resps, reqs = sender._gather_request([RequestType.ADD_SESSION, RequestType.ADD_MESSAGE], [None, None])
        assert reqs == [] and resps[0].type is ResponseType.CANCEL and resps[1].type is ResponseType.SUSPENDED
        queue_resp = Response(type=ResponseType.INTERNAL_ENGINE_ERROR, sender_id=0, event=asyncio.Event())
        manager.process_request(RequestType.ADD_MESSAGE, [Request(
            type=RequestType.ADD_MESSAGE, sender_id=0, data=None, resp=queue_resp)])
        assert queue_resp.type is ResponseType.SUSPENDED and queue_resp.is_done
        manager.unblock_request_types(types)
        assert manager._blocked_reject_type is ResponseType.CANCEL
        rejected = Response(type=ResponseType.INTERNAL_ENGINE_ERROR, sender_id=0, event=asyncio.Event())
        manager.reject_request(rejected, RequestType.ADD_MESSAGE)
        assert rejected.type is ResponseType.CANCEL

        # Failed suspend sleep from an already-blocked CANCEL state restores CANCEL, not SUSPENDED.
        engine = _new_engine(fail_drain=True)
        engine.req_manager.block_request_types(types, suspend=False)
        with pytest.raises(RuntimeError, match='drain failed'):
            await engine.sleep(level=2, mode='suspend')
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine.req_manager._blocked_reject_type is ResponseType.CANCEL
        blocked = engine.req_manager.build_sender().send_async(RequestType.ADD_MESSAGE, None)
        assert blocked.type is ResponseType.CANCEL and engine.executor.sleep_calls == []

        awake = _new_engine(fail_drain=True)
        with pytest.raises(RuntimeError, match='drain failed'):
            await awake.sleep(level=2, mode='suspend')
        assert not awake.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert awake.req_manager._blocked_reject_type is ResponseType.CANCEL
        assert awake._engine_loop.events == ['resume']

    asyncio.run(run())


def test_engine_suspend_sleep_drains_queue_freezes_and_validates():
    async def run():
        events = []
        engine = _new_engine()
        queue = engine._engine_loop.resp_queue
        resp = _response()
        seq = SimpleNamespace(resp=resp, generated_ids=np.array([1, 3]), routed_experts=None)
        engine.scheduler = _FakeScheduler([SimpleNamespace(session_id=1, sequences={0: seq})], events=events)
        loop = EngineLoop.__new__(EngineLoop)
        loop.resp_queue, loop.req_manager = queue, engine.req_manager
        queue.put_nowait({1: InferOutput(
            session_id=1, resp=resp, token_ids=np.array([2]),
            logprobs=[(np.array([-0.2]), np.array([2]))])})

        async def consume():
            while True:
                if not queue.empty():
                    outputs = []
                    while not queue.empty():
                        outputs += list(queue.get_nowait().values())
                    loop._send_resps(outputs)
                    events.append('sent')
                await asyncio.sleep(0)

        consumer = asyncio.create_task(consume())
        try:
            await engine.sleep(level=2, mode='suspend')
        finally:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        assert events.index('sent') < events.index('end')
        assert resp.type is ResponseType.SUSPENDED and resp.is_done and resp.event.is_set()
        assert list(resp.data['token_ids']) == [2] and resp.data['logprobs'] == [{2: -0.2}]
        assert engine.req_manager._blocked_reject_type is ResponseType.SUSPENDED
        frozen = dict(resp.data)
        response_reqs(engine.req_manager, resp, ResponseType.SUCCESS, data={'token_ids': [99]})
        assert resp.type is ResponseType.SUSPENDED and resp.data == frozen
        engine._sleeping_tags = {'weights', 'kv_cache'}
        engine.wakeup()
        assert engine.req_manager._blocked_reject_type is ResponseType.CANCEL
        assert engine._sleeping_tags == set()
        with pytest.raises(ValueError, match='Unsupported sleep mode'):
            await engine.sleep(level=2, mode='explode')
        with pytest.raises(ValueError, match='does not accept a committed weight_version'):
            await engine.sleep(level=2, weight_version='v1', mode='suspend')

    asyncio.run(run())


def test_bug5_suspend_sleep_non_empty_resp_queue_rolls_back():
    async def run():
        engine = _new_engine()
        resp = _response()
        seq = SimpleNamespace(resp=resp, generated_ids=np.array([1]), routed_experts=None)
        engine.scheduler = _FakeScheduler([SimpleNamespace(session_id=1, sequences={0: seq})])
        engine._engine_loop.resp_queue.put_nowait({1: SimpleNamespace()})
        with pytest.raises(RuntimeError, match='resp_queue did not drain'):
            await engine.sleep(level=2, mode='suspend')
        assert engine.executor.sleep_calls == [] and engine.scheduler.ended == []
        assert resp.type is ResponseType.SUCCESS and not resp.is_done
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine.req_manager._blocked_reject_type is ResponseType.CANCEL
        assert engine._engine_loop.events == ['drain', 'resume']

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Sleep control plane: HTTP, middleware, frontend idempotency and rollback.
# ---------------------------------------------------------------------------

class _MgmtEngine:

    def __init__(self):
        self.sleep_calls, self.wakeup_calls = [], []

    async def sleep(self, level, weight_version=None, mode='cancel'):
        if mode not in ('cancel', 'suspend'):
            raise RequestError(ErrorCode.INVALID_REQUEST, f'bad mode {mode}')
        self.sleep_calls.append((level, weight_version, mode))

    def wakeup(self, tags=None, policy_version=None):
        if policy_version is not None and (type(policy_version) is not int or policy_version < 0):
            raise RequestError(ErrorCode.INVALID_REQUEST, 'bad policy_version')
        self.wakeup_calls.append((tags, policy_version))


def _frontend(backend, *, initial_policy=None):
    frontend = AsyncEngine.__new__(AsyncEngine)
    frontend.backend = 'pytorch'
    frontend.backend_config = SimpleNamespace(dp=1, max_batch_size=1)
    frontend.engine = backend
    frontend.is_sleeping, frontend.sleeping_tags = False, set()
    frontend.epoch = 0
    frontend.session_mgr = SimpleNamespace(async_abort_all=AsyncMock(), build_request_handle_pool=Mock())
    frontend.stop_all_session = AsyncMock()
    frontend._initial_offload_pending = False
    frontend.policy_version, frontend._sleep_mode = initial_policy, None
    frontend._resume_event = asyncio.Event()
    frontend._resume_event.set()
    return frontend


def _backend(**overrides):
    backend = SimpleNamespace(
        sleep=AsyncMock(), wakeup=Mock(), get_sleep_error=AsyncMock(return_value=None),
        can_reuse_weight_version=AsyncMock(return_value=True),
        get_health_status=AsyncMock(return_value={'alive': True, 'sleeping_tags': []}),
        discard_routed_experts_keys=AsyncMock())
    for key, value in overrides.items():
        setattr(backend, key, value)
    return backend


async def _call_middleware(middleware, path):
    messages = []

    async def receive():
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message):
        messages.append(message)

    await middleware({
        'type': 'http', 'http_version': '1.1', 'method': 'POST', 'scheme': 'http', 'path': path,
        'raw_path': path.encode(), 'query_string': b'', 'root_path': '', 'headers': [],
        'server': ('testserver', 80), 'client': ('127.0.0.1', 1234)}, receive, send)
    start = next(m for m in messages if m['type'] == 'http.response.start')
    body = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    return start['status'], body


def test_sleep_control_plane_http_middleware_idempotency_and_rollback():
    async def run():
        engine = _MgmtEngine()
        router = APIRouter()
        register_management(router, SimpleNamespace(async_engine=engine))
        app = FastAPI()
        app.include_router(router)
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            assert (await client.post('/sleep?level=2&mode=suspend', json={})).status_code == 200
            assert engine.sleep_calls == [(2, None, 'suspend')]
            assert (await client.post('/sleep?level=2&mode=invalid', json={})).status_code == 400
            assert len(engine.sleep_calls) == 1
            assert (await client.post('/wakeup?tags=kv_cache&policy_version=3', json={})).status_code == 200
            assert engine.wakeup_calls == [(['kv_cache'], 3)]
            assert (await client.post('/wakeup?tags=kv_cache&policy_version=-1', json={})).status_code == 400
            assert (await client.post('/wakeup?policy_version=abc', json={})).status_code == 400
            assert len(engine.wakeup_calls) == 1

        backend = _backend()
        frontend = _frontend(backend)

        async def ok_app(scope, receive, send):
            await send({'type': 'http.response.start', 'status': 200, 'headers': []})
            await send({'type': 'http.response.body', 'body': b'ok'})

        middleware = EngineSleepingMiddleware(
            ok_app,
            is_sleeping=lambda: frontend.is_sleeping and getattr(frontend, '_sleep_mode', None) != 'suspend')
        await frontend.sleep(level=2, mode='suspend')
        assert (frontend.policy_version, frontend._sleep_mode, frontend._resume_event.is_set()) == (
            0, 'suspend', False)
        assert frontend._sleep_request == (2, None, 'suspend')
        backend.sleep.assert_awaited_once_with(2, mode='suspend')
        await frontend.sleep(level=2, mode='suspend')
        assert backend.sleep.await_count == 1
        with pytest.raises(RequestError, match='Wake up before changing'):
            await frontend.sleep(level=2, mode='cancel')
        assert (await _call_middleware(middleware, '/v1/chat/completions'))[0] == 200
        frontend.wakeup(tags=['weights'])
        assert frontend._sleep_mode == 'suspend' and not frontend._resume_event.is_set()
        assert (await _call_middleware(middleware, '/v1/chat/completions'))[0] == 200
        frontend.wakeup(tags=['kv_cache'], policy_version=2)
        assert (frontend.policy_version, frontend._sleep_mode, frontend._resume_event.is_set()) == (
            2, None, True)
        with pytest.raises(RequestError):
            frontend.wakeup(tags=['kv_cache'], policy_version=-1)
        with pytest.raises(RequestError):
            await frontend.sleep(level=2, mode='suspend', weight_version='v1')
        frontend.backend, frontend.is_sleeping, frontend.sleeping_tags = (
            'turbomind', True, {'weights', 'kv_cache'})
        with pytest.raises(RequestError):
            await frontend.sleep(level=2, mode='suspend')

        cancel = _frontend(_backend())
        await cancel.sleep(level=2, mode='cancel')
        status, body = await _call_middleware(
            EngineSleepingMiddleware(ok_app, is_sleeping=lambda: cancel.is_sleeping), '/v1/chat/completions')
        assert status == 503 and 'sleeping' in json.dumps(json.loads(body))
        cancel.wakeup()
        assert cancel._sleep_mode is None

        for health_tags, initial, expected in ((['kv_cache', 'weights'], None, 0), ([], None, None), ([], 7, 7)):
            b = _backend(
                sleep=AsyncMock(side_effect=RuntimeError('worker sleep failed')),
                get_health_status=AsyncMock(return_value={'alive': True, 'sleeping_tags': health_tags}))
            failed = _frontend(b, initial_policy=initial)
            with pytest.raises(RuntimeError, match='worker sleep failed'):
                await failed.sleep(level=2, mode='suspend')
            assert failed.policy_version == expected
            if health_tags:
                assert failed.is_sleeping and failed._sleep_mode == 'suspend'
                assert not failed._resume_event.is_set()
            else:
                assert not failed.is_sleeping and failed._sleep_mode is None and failed._resume_event.is_set()

    asyncio.run(run())


def test_generate_suspend_segments_spans_inputs_multimodal_and_r3():
    async def run():
        handle = _Handle()
        session = _make_session(handle)
        multimodal = {'image': [1]}
        first = _suspend_then(
            EngineOutput(ResponseType.SUCCESS, [1]),
            EngineOutput(ResponseType.SUSPENDED, [2], routed_experts='k1'), new_version=1)
        engine, calls = _scripted_engine(
            handle, [first, [EngineOutput(ResponseType.FINISH, [3], routed_experts='k2')]], policy_version=0)
        config = GenerationConfig(max_new_tokens=8, return_routed_experts=True, routed_experts_start_len=0)
        config.migration_request, config.pd_prefill = SimpleNamespace(handoff=None), True
        prep = _prep(session, config, {'input_ids': [10], 'multimodal': multimodal})
        outputs = await _collect(engine, prep)
        assert len(calls) == 2
        assert calls[0]['multimodal'] is multimodal and calls[0]['gen_config'].pd_prefill is True
        continuation = calls[1]
        assert continuation['input_ids'] == [10, 1, 2] and continuation['multimodal'] is multimodal
        seg_cfg = continuation['gen_config']
        assert seg_cfg.internal_output_prefix_len == 2 and seg_cfg.routed_experts_start_len == 2
        assert seg_cfg.migration_request is None and seg_cfg.pd_prefill is False
        final = outputs[-1]
        assert final.finish_reason == 'length'
        assert final.weight_version_spans == [[0, 2], [1, 1]]
        assert final.routed_experts == ['k1', 'k2']
        assert handle.trimmed == [] and handle.discarded == []
        assert [tok for out in outputs for tok in (out.token_ids or [])] == [1, 2, 3]
        assert 'multimodal' not in prep.inputs

    asyncio.run(run())


def test_generate_two_weight_swaps_and_zero_token_suspend():
    async def run():
        handle = _Handle()
        engine, calls = _scripted_engine(handle, [
            _suspend_then(EngineOutput(ResponseType.SUCCESS, [1]),
                          EngineOutput(ResponseType.SUSPENDED, [2], routed_experts='k0'), new_version=1),
            _suspend_then(EngineOutput(ResponseType.SUCCESS, [3]),
                          EngineOutput(ResponseType.SUSPENDED, [4], routed_experts='k1'), new_version=2),
            [EngineOutput(ResponseType.FINISH, [5], routed_experts='k2')]], policy_version=0)
        outputs = await _collect(engine, _prep(
            _make_session(handle), GenerationConfig(max_new_tokens=16, return_routed_experts=True)))
        assert len(calls) == 3
        assert outputs[-1].weight_version_spans == [[0, 2], [1, 2], [2, 1]]
        assert outputs[-1].routed_experts == ['k0', 'k1', 'k2']
        assert handle.trimmed == [] and handle.discarded == []

        handle2 = _Handle()
        engine2, calls2 = _scripted_engine(handle2, [
            _suspend_then(EngineOutput(ResponseType.SUSPENDED, [], routed_experts='empty-key'), new_version=2),
            [EngineOutput(ResponseType.FINISH, [5], routed_experts='k2')]], policy_version=0)
        outputs2 = await _collect(engine2, _prep(
            _make_session(handle2), GenerationConfig(max_new_tokens=8, return_routed_experts=True)))
        assert len(calls2) == 2 and calls2[1]['input_ids'] == [10]
        assert calls2[1]['gen_config'].internal_output_prefix_len == 0
        assert calls2[1]['gen_config'].routed_experts_start_len == 0
        assert handle2.discarded == ['empty-key'] and handle2.trimmed == []
        assert outputs2[-1].weight_version_spans == [[2, 1]] and outputs2[-1].routed_experts == 'k2'

    asyncio.run(run())


def test_generate_include_stop_str_and_bug3_empty_tail_packet():
    async def run():
        handle = _Handle()
        engine, _ = _scripted_engine(handle, [
            _suspend_then(EngineOutput(ResponseType.SUCCESS, [1]),
                          EngineOutput(ResponseType.SUSPENDED, [2], routed_experts='k0'), new_version=1),
            [EngineOutput(ResponseType.FINISH, [7, 9], routed_experts='k1')]], policy_version=0)
        config = GenerationConfig(
            max_new_tokens=8, return_routed_experts=True, include_stop_str_in_output=True, stop_token_ids=[9])
        final = (await _collect(engine, _prep(_make_session(handle), config)))[-1]
        assert final.finish_reason == 'stop' and final.response == '9'
        assert final.weight_version_spans == [[0, 2], [1, 2]]
        assert sum(count for _, count in final.weight_version_spans) == final.generate_token_len == 4

        # BUG-3: empty terminal packet with include-stop must not add a phantom stop token.
        handle2 = _Handle()
        engine2, _ = _scripted_engine(handle2, [[
            EngineOutput(ResponseType.SUCCESS, [5, 9]),
            EngineOutput(ResponseType.FINISH, [], routed_experts='k2')]], policy_version=0)
        config2 = GenerationConfig(
            max_new_tokens=8, return_routed_experts=True, include_stop_str_in_output=True, stop_token_ids=[9])
        outputs2 = await _collect(engine2, _prep(
            _make_session(handle2), config2, {'input_ids': [10, 11, 12]}))
        final2 = outputs2[-1]
        emitted = [tok for out in outputs2 for tok in (out.token_ids or [])]
        assert final2.finish_reason == 'stop' and emitted == [5]
        assert final2.generate_token_len == 1 and final2.weight_version_spans == [[0, 1]]
        assert sum(count for _, count in final2.weight_version_spans) == len(emitted)
        # needs_trim=True: prompt_len(3) + emitted_len(1) - 1 = 3 rows.
        assert handle2.trimmed == [('k2', 3)]
        assert final2.routed_experts == 'k2-3'

    asyncio.run(run())


def test_generate_abort_error_cancel_and_close_paths():
    async def run():
        # SUSPENDED response + abort signal settles as abort, not length.
        handle = _Handle()
        session = _make_session(handle)

        async def abort_segment(engine, kwargs):
            yield EngineOutput(ResponseType.SUCCESS, [1])
            session.abort_event.set()
            yield EngineOutput(ResponseType.SUSPENDED, [2], routed_experts='k1')

        engine, _ = _scripted_engine(handle, [abort_segment], policy_version=0)
        with (
            patch.object(metrics_processor, 'increase_failed_requests') as failed,
            patch.object(metrics_processor, 'increase_succeeded_requests') as succeeded,
        ):
            outputs = await _collect(engine, _prep(
                session, GenerationConfig(max_new_tokens=8, return_routed_experts=True)))
        assert outputs[-1].finish_reason == 'abort'
        failed.assert_called_with('abort') and succeeded.assert_not_called()
        assert handle.discarded == ['k1'] and handle.trimmed == []

        # Error after suspend raises and discards undelivered keys.
        handle = _Handle()
        engine, _ = _scripted_engine(handle, [
            _suspend_then(EngineOutput(ResponseType.SUCCESS, [1]),
                          EngineOutput(ResponseType.SUSPENDED, [], routed_experts='k1'), new_version=1),
            [EngineOutput(ResponseType.INTERNAL_ENGINE_ERROR, [])]], policy_version=0)
        with pytest.raises(RequestError):
            await _collect(engine, _prep(
                _make_session(handle), GenerationConfig(max_new_tokens=8, return_routed_experts=True)))
        assert handle.discarded == ['k1']

        # Cancellation while parked discards keys and never resubmits.
        handle = _Handle()
        suspended = asyncio.Event()
        engine, calls = _scripted_engine(handle, [
            _suspend_then(EngineOutput(ResponseType.SUCCESS, [1]),
                          EngineOutput(ResponseType.SUSPENDED, [], routed_experts='k1'), event=suspended)],
            policy_version=0)
        task = asyncio.create_task(_collect(engine, _prep(
            _make_session(handle), GenerationConfig(max_new_tokens=8, return_routed_experts=True))))
        await asyncio.wait_for(suspended.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) == 1 and handle.discarded == ['k1']

        # Closing while yielding a token discards the terminal key.
        handle = _Handle()
        engine, calls = _scripted_engine(handle, [[EngineOutput(ResponseType.FINISH, [1], routed_experts='k0')]])
        agen = engine.generate(_prep(
            _make_session(handle), GenerationConfig(max_new_tokens=8, return_routed_experts=True)))
        assert (await agen.__anext__()).token_ids == [1]
        await agen.aclose()
        assert len(calls) == 1 and handle.discarded == ['k0']

    asyncio.run(run())


def test_trim_cancellation_during_hidden_eos_never_resubmits_or_asserts():
    async def run():
        block = asyncio.Event()
        handle = _Handle(block_trim=block)
        engine, calls = _scripted_engine(handle, [[
            EngineOutput(ResponseType.SUCCESS, [1]),
            EngineOutput(ResponseType.FINISH, [7, 9], routed_experts='k1')]])
        config = GenerationConfig(
            max_new_tokens=8, return_routed_experts=True, include_stop_str_in_output=False, stop_token_ids=[9])
        task = asyncio.create_task(_collect(engine, _prep(_make_session(handle), config)))
        await asyncio.wait_for(handle.trim_started.wait(), timeout=1)
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)
        assert len(calls) == 1 and handle.discarded == ['k1'] and handle.trimmed == []

    asyncio.run(run())


# ---------------------------------------------------------------------------
# BUG-2: real MP discard path via worker SharedStore (front-end Store is None).
# ---------------------------------------------------------------------------

def test_bug2_mp_engine_discard_clears_real_shared_store_and_chat_runner_errors():
    from lmdeploy.pytorch.engine import engine_instance as ei
    from lmdeploy.pytorch.engine.engine_instance import SharedStore

    async def run():
        store = SharedStore()
        for key in ('k0', 'k1', 'k2'):
            store._pending[key] = (time.monotonic(), 4, (object(), 1))
            store._pending_bytes += 4
        calls = []
        proxy = SimpleNamespace(discard=SimpleNamespace(remote=lambda key: store.discard(key)))

        class _MPEngine(MPEngine):

            async def _collective_rpc_async(self, func, *args, **kwargs):
                calls.append((func, args, kwargs))
                if func == 'discard_routed_experts_keys':
                    old = ei._SHARED_STORE
                    ei._SHARED_STORE = proxy  # simulate worker-side directory
                    try:
                        await EngineInstance.discard_routed_experts_keys(*args)
                    finally:
                        ei._SHARED_STORE = old

        mp_engine = _MPEngine.__new__(_MPEngine)
        old_store = ei._SHARED_STORE
        ei._SHARED_STORE = None  # front-end process has no local directory
        try:
            handle = _Handle()
            engine, _ = _scripted_engine(
                handle, [[EngineOutput(ResponseType.FINISH, [1], routed_experts='k0')]])
            engine.engine = mp_engine
            agen = engine.generate(_prep(
                _make_session(handle), GenerationConfig(max_new_tokens=8, return_routed_experts=True)))
            assert (await agen.__anext__()).token_ids == [1]
            await agen.aclose()
            assert store.stats()['pending_keys'] == 2
            assert calls[-1][0] == 'discard_routed_experts_keys'

            class _FailingParser(_Parser):
                def parse_complete(self, text, token_ids=None, **kwargs):
                    raise ValueError('bad serialization')

            def make_generator(key):
                async def generator():
                    yield SimpleNamespace(
                        response='ok', token_ids=[1], logprobs=None, input_token_len=3, generate_token_len=1,
                        finish_reason='stop', cached_tokens=0, cache_block_ids=None, pd_handoff=None,
                        routed_experts=[key], stop_sequence=None, weight_version_spans=None)

                return generator()

            runner = ChatRunner(
                request=ChatCompletionRequest(model='m', messages=[]), response_parser=_FailingParser(None),
                gen_config=GenerationConfig(max_new_tokens=4),
                session=SimpleNamespace(async_abort=AsyncMock()),
                result_generator=make_generator('k1'), session_manager=SimpleNamespace(remove=lambda s: None),
                engine=engine)
            with pytest.raises(RequestError, match='Failed to parse output'):
                await runner.collect()
            assert store.stats()['pending_keys'] == 1
            assert calls[-1] == ('discard_routed_experts_keys', (['k1'],), {})

            # _collect_content_stream parse failure path also cleans via the engine facade.
            from lmdeploy.serve.parsers.tool_parser.tool_parser import ToolParser

            class _ContentStop:
                matched = None

                def filter_deltas(self, deltas, **kwargs):
                    return deltas

            runner2 = ChatRunner(
                request=ChatCompletionRequest(model='m', messages=[]), response_parser=_Parser(None),
                gen_config=GenerationConfig(max_new_tokens=4),
                session=SimpleNamespace(async_abort=AsyncMock()),
                result_generator=make_generator('k2'), session_manager=SimpleNamespace(remove=lambda s: None),
                engine=engine, content_stop=_ContentStop())
            with patch.object(ToolParser, 'build_tool_calls', side_effect=ValueError('bad tools')):
                with pytest.raises(ValueError, match='bad tools'):
                    await runner2.collect()
            assert store.stats()['pending_keys'] == 0
            assert calls[-1] == ('discard_routed_experts_keys', (['k2'],), {})
            assert inspect.iscoroutinefunction(Engine.discard_routed_experts_keys)
            await Engine.__new__(Engine).discard_routed_experts_keys([])
        finally:
            ei._SHARED_STORE = old_store

    asyncio.run(run())


def test_collect_cancel_during_close_still_discards_r3_keys():
    async def run():
        from lmdeploy.serve.core.chat_runner import ChatRunner as Runner

        close_started, close_release = asyncio.Event(), asyncio.Event()
        discarded = []

        def discard(keys):
            discarded.append(list(keys))

            async def noop():
                return None

            return noop()

        class _BlockingCloseGenerator:

            def __init__(self):
                self.done = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.done:
                    raise StopAsyncIteration
                self.done = True
                return SimpleNamespace(
                    response='ok', token_ids=[1], logprobs=None, input_token_len=3, generate_token_len=1,
                    finish_reason='stop', cached_tokens=0, cache_block_ids=None, pd_handoff=None,
                    routed_experts=['k1', 'k2'], stop_sequence=None, weight_version_spans=None)

            async def aclose(self):
                close_started.set()
                await close_release.wait()

        runner = Runner(
            request=ChatCompletionRequest(model='m', messages=[]), response_parser=_Parser(None),
            gen_config=GenerationConfig(max_new_tokens=4),
            session=SimpleNamespace(async_abort=AsyncMock()),
            result_generator=_BlockingCloseGenerator(), session_manager=SimpleNamespace(remove=lambda s: None),
            engine=SimpleNamespace(discard_routed_experts_keys=discard))
        task = asyncio.create_task(runner.collect())
        await asyncio.wait_for(close_started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert discarded == [['k1', 'k2']]
        close_release.set()
        await asyncio.sleep(0)

        # Normal exhaustion + close must not discard delivered R3 keys.
        async def generator():
            yield SimpleNamespace(
                response='ok', token_ids=[1], logprobs=None, input_token_len=3, generate_token_len=1,
                finish_reason='stop', cached_tokens=0, cache_block_ids=None, pd_handoff=None,
                routed_experts=['k1', 'k2'], stop_sequence=None, weight_version_spans=None)

        runner2 = Runner(
            request=ChatCompletionRequest(model='m', messages=[]), response_parser=_Parser(None),
            gen_config=GenerationConfig(max_new_tokens=4),
            session=SimpleNamespace(async_abort=AsyncMock()),
            result_generator=generator(), session_manager=SimpleNamespace(remove=lambda s: None),
            engine=SimpleNamespace(discard_routed_experts_keys=discard))
        result = await runner2.collect()
        assert result.routed_experts == ['k1', 'k2']
        assert discarded == [['k1', 'k2']]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Protocol extensions and endpoint return_token_ids filtering.
# ---------------------------------------------------------------------------

def _api_engine(safe_run, manager, *, policy_version=None):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.model_name, engine.arch, engine._has_configured_model_name = 'fake-model', None, True
    engine.tokenizer, engine.num_spec_token = _Tokenizer(), 0
    engine.safe_run = safe_run
    engine.request_logger = SimpleNamespace(log_response=lambda *args: None)
    engine.epoch, engine.session_mgr, engine.backend = 0, manager, 'pytorch'
    engine.backend_config = SimpleNamespace(
        dp=1, max_batch_size=2, adapters=[], logprobs_mode=None, enable_return_routed_experts=False)
    engine.is_sleeping, engine.sleeping_tags, engine._initial_offload_pending = False, set(), False
    engine.policy_version, engine._sleep_mode = policy_version, None
    engine._resume_event = asyncio.Event()
    engine._resume_event.set()
    engine.engine = SimpleNamespace(discard_routed_experts_keys=AsyncMock())

    async def preprocess(messages, session, **kwargs):
        gen_config = kwargs['gen_config']
        gen_config.stop_token_ids = [9]
        return PreprocessedRequest(
            session=session, inputs={'input_ids': [10]}, input_token_len=1, gen_config=gen_config,
            adapter_name=kwargs.get('adapter_name'), recompute_prompt={'marker': True})

    engine.preprocess = preprocess
    return engine


class _DualSessionManager:

    def __init__(self, semaphore):
        self.semaphore, self.sessions, self.removed = semaphore, [], []

    def has(self, session_id):
        return False

    def create_session(self, user_session_id=None):
        session = SimpleNamespace(
            session_id=len(self.sessions), epoch=None, abort_event=asyncio.Event(),
            _is_disconnected=None, _remove_on_request_exit=False)

        @asynccontextmanager
        async def request_handle(pd_receive=False):
            await self.semaphore.acquire()
            try:
                yield _Handle()
            finally:
                self.semaphore.release()

        session.request_handle = request_handle
        session.async_abort = AsyncMock()
        self.sessions.append(session)
        return session

    def remove(self, session):
        self.removed.append(session)


class _ServerContext:
    response_parser_cls = _Parser

    def __init__(self, engine, session_mgr):
        self.async_engine, self._session_mgr, self.default_gen_config = engine, session_mgr, {}

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self._session_mgr

    def create_session(self, user_session_id=None):
        return self._session_mgr.create_session(user_session_id)


def test_protocol_extensions_and_endpoint_return_token_ids_filtering():
    from lmdeploy.serve.anthropic.protocol import (
        MessageDelta,
        MessageDeltaEvent,
        MessageDeltaUsage,
        MessagesResponse,
        MessageTextBlock,
        MessageUsage,
    )
    from lmdeploy.serve.anthropic.streaming import _format_sse
    from lmdeploy.serve.openai.protocol import ChatCompletionResponseChoice, ChatCompletionResponseStreamChoice

    routes = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
    out = asyncio.run(EngineInstance._get_extra_outputs(
        SimpleNamespace(_enable_transfer_obj_ref=False),
        SimpleNamespace(type=ResponseType.SUSPENDED, data={'routed_experts': routes}), 3, 0))
    np.testing.assert_array_equal(out['routed_experts'], routes)
    choice = ChatCompletionResponseChoice(
        index=0, message={'role': 'assistant', 'content': 'ok'}, routed_experts=['k1', 'k2'],
        weight_version_spans=[[0, 1], [1, 1]])
    assert choice.routed_experts == ['k1', 'k2'] and choice.weight_version_spans == [[0, 1], [1, 1]]
    assert 'weight_version_spans' not in ChatCompletionResponseStreamChoice.model_fields
    response = MessagesResponse(
        model='m', content=[MessageTextBlock(text='ok')], usage=MessageUsage(),
        routed_experts=['k1', 'k2'], weight_version_spans=[[0, 1], [1, 1]])
    assert response.weight_version_spans == [[0, 1], [1, 1]]
    delta = MessageDeltaEvent(
        delta=MessageDelta(stop_reason='end_turn'), usage=MessageDeltaUsage(), routed_experts=['k1', 'k2'])
    assert 'weight_version_spans' not in MessageDeltaEvent.model_fields
    assert 'weight_version_spans' not in _format_sse(delta)

    async def run_endpoints():
        manager = _DualSessionManager(asyncio.Semaphore(2))

        @asynccontextmanager
        async def safe_run(handle, session=None, **kwargs):
            async def gen():
                yield EngineOutput(ResponseType.SUCCESS, [7])
                yield EngineOutput(ResponseType.FINISH, [9])

            yield gen()

        engine = _api_engine(safe_run, manager, policy_version=3)
        app = FastAPI()
        router = APIRouter()
        context = _ServerContext(engine, manager)
        register_chat(router, context)
        anthropic_messages.register(router, context)
        app.include_router(router)
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            body = {'model': 'fake-model', 'messages': [{'role': 'user', 'content': 'hi'}],
                    'max_tokens': 8, 'stop': ['</s>'], 'stream': False}
            resp = await client.post('/v1/chat/completions', json={**body, 'return_token_ids': True})
            assert resp.status_code == 200 and resp.json()['choices'][0]['weight_version_spans'] == [[3, 1]]
            resp = await client.post('/v1/chat/completions', json={**body, 'return_token_ids': False})
            assert resp.status_code == 200 and 'weight_version_spans' not in resp.json()['choices'][0]
            anth_body = {'model': 'fake-model', 'messages': [{'role': 'user', 'content': 'hi'}],
                         'max_tokens': 8, 'stop_sequences': ['</s>'], 'stream': False}
            headers = {'anthropic-version': '2023-06-01'}
            resp = await client.post('/v1/messages', headers=headers, json={**anth_body, 'return_token_ids': True})
            assert resp.status_code == 200 and resp.json()['weight_version_spans'] == [[3, 1]]
            resp = await client.post('/v1/messages', headers=headers, json={**anth_body, 'return_token_ids': False})
            assert resp.status_code == 200 and 'weight_version_spans' not in resp.json()

    asyncio.run(run_endpoints())


# ---------------------------------------------------------------------------
# L2 real-hardware race: sleep() waits for in-flight prefetch steps.
# ---------------------------------------------------------------------------

def test_ray_executor_sleep_waits_in_flight_forward_and_frees_inputs(monkeypatch):
    pytest.importorskip('ray')
    from collections import deque

    from lmdeploy.pytorch.engine.executor import ray_executor as ray_executor_module

    async def run():
        events, release = [], asyncio.Event()

        async def pending_forward():
            events.append('forward_start')
            await release.wait()
            events.append('forward_done')

        forward_task = asyncio.create_task(pending_forward())
        executor = ray_executor_module.RayExecutor.__new__(ray_executor_module.RayExecutor)
        executor._prev_out, executor._prev_inputs = [forward_task], 'prev-inputs'
        executor._output_steps = deque([(False, None)])
        executor._kv_output_aggregator = SimpleNamespace(clear=lambda: events.append('clear_agg'))

        async def collective_rpc_async(method, args):
            events.append(('rpc', method, args))

        executor.collective_rpc_async = collective_rpc_async
        monkeypatch.setattr(
            ray_executor_module.ray.internal, 'free', lambda refs, local_only=False: events.append(('free', refs)))
        sleep_task = asyncio.create_task(executor.sleep())
        await asyncio.sleep(0.01)
        assert not sleep_task.done() and events == ['forward_start']
        release.set()
        await asyncio.wait_for(sleep_task, timeout=1)
        assert events.index('forward_done') < events.index(('free', 'prev-inputs'))
        assert events.index(('free', 'prev-inputs')) < events.index(('rpc', 'sleep', (1, )))
        assert executor._prev_out is None and executor._prev_inputs is None
        assert not executor._output_steps and 'clear_agg' in events

    asyncio.run(run())


def test_ray_executor_sleep_continues_after_prev_out_exception_and_frees_inputs(monkeypatch):
    pytest.importorskip('ray')
    from collections import deque

    from lmdeploy.pytorch.engine.executor import ray_executor as ray_executor_module

    async def run():
        events = []
        failed = asyncio.get_running_loop().create_future()
        failed.set_exception(RuntimeError('forward dispatch failed'))
        slow_release = asyncio.Event()

        async def slow_rank():
            await slow_release.wait()
            events.append('slow_done')

        slow_task = asyncio.create_task(slow_rank())
        executor = ray_executor_module.RayExecutor.__new__(ray_executor_module.RayExecutor)
        executor._prev_out, executor._prev_inputs = [failed, slow_task], 'prev-inputs'
        executor._output_steps = deque([(False, None)])
        executor._kv_output_aggregator = SimpleNamespace(clear=lambda: events.append('clear_agg'))
        calls = []

        async def collective_rpc_async(method, args):
            calls.append((method, args))
            events.append(('rpc', method, args))

        executor.collective_rpc_async = collective_rpc_async
        monkeypatch.setattr(
            ray_executor_module.ray.internal, 'free', lambda refs, local_only=False: events.append(('free', refs)))
        sleep_task = asyncio.create_task(executor.sleep())
        await asyncio.sleep(0.01)
        assert not sleep_task.done() and events == []
        slow_release.set()
        await asyncio.wait_for(sleep_task, timeout=1)
        assert events.index('slow_done') < events.index(('free', 'prev-inputs'))
        assert events.index(('free', 'prev-inputs')) < events.index(('rpc', 'sleep', (1, )))
        assert executor._prev_out is None and executor._prev_inputs is None
        assert calls == [('sleep', (1, ))]
        assert not executor._output_steps and 'clear_agg' in events

    asyncio.run(run())


def test_model_agent_sleep_aligns_dispatched_steps_across_tp_ranks(monkeypatch):
    from collections import deque
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState

    async def run():
        events, barrier_passed = [], []
        barrier = asyncio.Barrier(2)
        rank1_step1_entered = asyncio.Event()
        release_rank1_step1 = asyncio.Event()
        rank0_step2_entered = asyncio.Event()

        class _FakeCudaEvent:

            def record(self):
                pass

            def query(self):
                return True

        monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(torch.cuda, 'Event', _FakeCudaEvent)
        monkeypatch.setattr(agent_module, '_record_forward_input_stream', lambda inputs, stream: None)

        def make_agent(rank):
            agent = BaseModelAgent.__new__(BaseModelAgent)
            agent.rank = rank
            agent.state = SleepWakeupState()
            agent.dist_config = SimpleNamespace(dp=1, attn_tp=2)
            agent.dist_ctx = SimpleNamespace(rank=rank, dist_config=SimpleNamespace(dp=1))
            agent.cache_config = SimpleNamespace(kv_transfer_config=None)
            agent.memdecode_agent = agent.kv_connector = agent.pd_runtime = None
            agent.cache_engine = agent.state_cache_engine = object()
            agent.spec_agent = SimpleNamespace(
                get_model=lambda: None, reset_runtime_state=lambda: None, reset_graph_runner=lambda: None)
            agent.strategy_factory = SimpleNamespace(build_step_inputs=lambda: object())
            agent.ssm_state_cursor = object()
            agent._prev_chunk_output = agent._prev_chunk_last_logit = None
            agent.all_context = lambda: nullcontext()
            agent._update_params_ipc_tensor = agent._update_params_ipc_event = object()
            agent.stream = SimpleNamespace(wait_event=lambda event: None)
            agent.out_stream = object()
            agent.patched_model = SimpleNamespace(
                get_model=lambda: SimpleNamespace(to=lambda **kwargs: None))
            agent._in_que, agent._out_que, agent._pre_in_que = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
            agent._pending_h2d_transfers, agent._pending_steps = deque(), 0
            agent._idle_event = asyncio.Event()
            agent._idle_event.set()
            agent._background_task = agent._preprocess_task = None

            async def async_step(step):
                events.append((rank, step))
                if rank == 1 and step == 1:
                    rank1_step1_entered.set()
                    await release_rank1_step1.wait()
                if step == 2:
                    if rank == 0:
                        rank0_step2_entered.set()
                    await barrier.wait()
                    barrier_passed.append(rank)

            agent._async_step = async_step
            agent._background_task = asyncio.create_task(agent._async_loop_background())
            agent._preprocess_task = asyncio.create_task(agent._async_loop_inputs_preprocess())
            return agent

        agents = [make_agent(0), make_agent(1)]
        try:
            for agent in agents:
                agent.set_forward_inputs({'step': 1})
                agent.set_forward_inputs({'step': 2})
            await asyncio.wait_for(rank1_step1_entered.wait(), timeout=1)
            await asyncio.wait_for(rank0_step2_entered.wait(), timeout=1)
            sleep_tasks = [asyncio.create_task(agent.sleep(level=2)) for agent in agents]
            await asyncio.sleep(0.02)
            assert not any(task.done() for task in sleep_tasks)
            release_rank1_step1.set()
            await asyncio.wait_for(asyncio.gather(*sleep_tasks), timeout=2)
            assert sorted(events) == [(0, 1), (0, 2), (1, 1), (1, 2)]
            assert sorted(barrier_passed) == [0, 1]
            assert all(agent.state.is_sleeping and agent._pending_steps == 0 for agent in agents)
            assert all(agent._in_que.empty() and agent._pre_in_que.empty() for agent in agents)
        finally:
            release_rank1_step1.set()
            # Unwind agents in LIFO order so nested thread-local torch.inference_mode()
            # guards on the shared test event loop exit in stack order.
            for agent in reversed(agents):
                for task in (agent._background_task, agent._preprocess_task):
                    if task is not None and not task.done():
                        task.cancel()
                await asyncio.gather(
                    *(task for task in (agent._background_task, agent._preprocess_task) if task is not None),
                    return_exceptions=True)

    asyncio.run(run())
    assert not torch.is_inference_mode_enabled()


def test_mp_executor_rejects_suspend_sleep_and_mp_engine_forwards_mode():
    from lmdeploy.pytorch.engine.executor.mp_executor import MPExecutor
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase

    async def run():
        assert MPExecutor.supports_suspend_sleep is False
        assert RayExecutor.supports_suspend_sleep is True
        assert UniExecutor.supports_suspend_sleep is True

        req_mgr = RequestManager()
        engine = Engine.__new__(Engine)
        engine.req_manager = req_mgr
        engine.executor = MPExecutor.__new__(MPExecutor)
        engine.scheduler = SimpleNamespace(reset_cache_after_worker_drain=Mock())
        engine._sleeping_tags = set()
        engine._engine_loop = None
        engine.specdecode_config = None
        engine.end_session = Mock()

        assert await engine.get_sleep_error(1) is None
        assert await engine.get_sleep_error(1, mode='cancel') is None
        err = await engine.get_sleep_error(1, mode='suspend')
        assert err is not None and 'MP executor' in err

        with pytest.raises(ValueError, match='MP executor'):
            await engine.sleep(1, mode='suspend')
        assert engine._sleeping_tags == set()
        assert req_mgr._blocked_reject_type == ResponseType.CANCEL

        # Verify MPEngine -> EngineWorkerBase -> Engine forwards mode='suspend' cleanly.
        worker = EngineWorkerBase.__new__(EngineWorkerBase)
        worker.engine = engine
        mp_engine = MPEngine.__new__(MPEngine)

        async def rpc_async(method, *args, **kwargs):
            return await getattr(worker, method)(*args, **kwargs)

        mp_engine._collective_rpc_async = rpc_async
        assert await mp_engine.get_sleep_error(1) is None
        mp_err = await mp_engine.get_sleep_error(1, mode='suspend')
        assert mp_err == err

        # Verify AsyncEngine rejects before mutating any sleep state or active requests.
        ae = _make_engine(_Handle(), None)
        ae.engine = mp_engine
        ae.stop_all_session = AsyncMock()
        with pytest.raises(RequestError) as exc_info:
            await ae.sleep(1, mode='suspend')
        assert exc_info.value.code == ErrorCode.UNSUPPORTED_FEATURE
        assert ae.is_sleeping is False
        assert ae.sleeping_tags == set()
        assert ae._sleep_mode is None
        assert ae._get_resume_event().is_set()
        assert ae.policy_version is None
        ae.stop_all_session.assert_not_awaited()

    asyncio.run(run())


def test_supported_executor_drains_delayed_prefetched_step_before_suspend_resume(monkeypatch):
    """Supported executors (UniExecutor/BaseModelAgent) drain delayed N+1
    outputs on sleep."""
    from collections import deque
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState

    async def run():
        step2_started = asyncio.Event()
        release_step2 = asyncio.Event()

        class _FakeCudaEvent:
            def record(self):
                pass

            def query(self):
                return True

            def wait(self):
                pass

        monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(torch.cuda, 'Event', _FakeCudaEvent)
        monkeypatch.setattr(agent_module, '_record_forward_input_stream', lambda inputs, stream: None)

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank = 0
        agent.state = SleepWakeupState()
        agent.dist_config = SimpleNamespace(dp=1, attn_tp=1)
        agent.dist_ctx = SimpleNamespace(rank=0, dist_config=SimpleNamespace(dp=1))
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.memdecode_agent = agent.kv_connector = agent.pd_runtime = None
        agent.cache_engine = agent.state_cache_engine = object()
        agent.spec_agent = SimpleNamespace(
            get_model=lambda: None, reset_runtime_state=lambda: None, reset_graph_runner=lambda: None)
        agent.strategy_factory = SimpleNamespace(build_step_inputs=lambda: object())
        agent.ssm_state_cursor = object()
        agent._prev_chunk_output = agent._prev_chunk_last_logit = None
        agent.all_context = lambda: nullcontext()
        agent._update_params_ipc_tensor = agent._update_params_ipc_event = object()
        agent.stream = SimpleNamespace(wait_event=lambda event: None)
        agent.out_stream = object()
        agent.patched_model = SimpleNamespace(get_model=lambda: SimpleNamespace(to=lambda **kwargs: None))
        agent._in_que, agent._out_que, agent._pre_in_que = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
        agent._pending_h2d_transfers, agent._pending_steps = deque(), 0
        agent._idle_event = asyncio.Event()
        agent._idle_event.set()

        async def async_step(step, token):
            if step == 2:
                step2_started.set()
                await release_step2.wait()
            payload = SimpleNamespace(token=token, to_cpu=lambda tok=token: SimpleNamespace(token=tok))
            agent._out_que.put_nowait((payload, _FakeCudaEvent()))

        agent._async_step = async_step
        agent._background_task = asyncio.create_task(agent._async_loop_background())
        agent._preprocess_task = asyncio.create_task(agent._async_loop_inputs_preprocess())

        executor = UniExecutor.__new__(UniExecutor)
        executor.model_agent = agent
        try:
            # Submit step 1 (v0 token 41) and prefetched step 2 (stale v0 token 42).
            await executor.forward_async({'step': 1, 'token': 41})
            await executor.forward_async({'step': 2, 'token': 42})
            assert (await asyncio.wait_for(executor.get_output_async(), timeout=2)).token == 41
            await asyncio.wait_for(step2_started.wait(), timeout=2)

            sleep_task = asyncio.create_task(executor.sleep(level=1))
            await asyncio.sleep(0.02)
            assert not sleep_task.done()
            # Release delayed step 2; BaseModelAgent.sleep() waits for it then drains _out_que.
            release_step2.set()
            await asyncio.wait_for(sleep_task, timeout=2)
            assert agent._out_que.empty()

            # Resumed step under v1 returns token 81 (never stale token 42).
            agent.state.is_sleeping = False
            await executor.forward_async({'step': 3, 'token': 81})
            assert (await asyncio.wait_for(executor.get_output_async(), timeout=2)).token == 81
        finally:
            release_step2.set()
            for task in (agent._background_task, agent._preprocess_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(agent._background_task, agent._preprocess_task, return_exceptions=True)

    asyncio.run(run())


def test_sdk_session_reuse_after_abort_and_suspended_abort_conflict():
    from lmdeploy.serve.managers.session_manager import SessionManager

    async def run():
        handle = _Handle()
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 2)
        dispatches = []
        turn_mode = {'step': 'turn1_abort'}
        turn1_yielded = asyncio.Event()
        turn1_release = asyncio.Event()
        prep_entered = asyncio.Event()
        prep_release = asyncio.Event()
        suspended_entered = asyncio.Event()

        @asynccontextmanager
        async def safe_run(*args, **kwargs):
            dispatches.append(list(kwargs['input_ids']))
            mode = turn_mode['step']

            async def gen():
                if mode == 'turn1_abort':
                    yield EngineOutput(ResponseType.SUCCESS, [1])
                    turn1_yielded.set()
                    await turn1_release.wait()
                    yield EngineOutput(ResponseType.CANCEL, [])
                elif mode == 'turn2_ok':
                    yield EngineOutput(ResponseType.FINISH, [2, 3])
                elif mode == 'suspend_then_abort':
                    ae._resume_event.clear()
                    yield EngineOutput(ResponseType.SUSPENDED, [4], routed_experts='k-susp')
                    suspended_entered.set()

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.backend_config = SimpleNamespace(dp=1, max_batch_size=2, adapters=[], enable_prefix_caching=False)
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)
        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config or GenerationConfig(max_new_tokens=4)
        ae.prompt_processor = SimpleNamespace(get_prompt_input=AsyncMock(return_value={'input_ids': [10]}))

        session = mgr.get(101)

        # 1) Turn 1 aborts via session.async_abort(); Turn 2 on the SAME Session must succeed.
        prep1 = await ae.preprocess(messages=None, input_ids=[10], session_id=session,
                                    gen_config=GenerationConfig(max_new_tokens=4))
        t1 = asyncio.create_task(_collect(ae, prep1))
        await asyncio.wait_for(turn1_yielded.wait(), timeout=1)
        await session.async_abort()
        turn1_release.set()
        outs1 = await asyncio.wait_for(t1, timeout=1)
        assert outs1[-1].finish_reason == 'abort'

        turn_mode['step'] = 'turn2_ok'
        session.update(prompt='second turn', response=None)
        prep2 = await ae.preprocess(messages=None, input_ids=[20], session_id=session,
                                    gen_config=GenerationConfig(max_new_tokens=4))
        outs2 = await _collect(ae, prep2)
        assert outs2[-1].finish_reason != 'abort'
        assert ''.join(o.response for o in outs2) == '23'
        assert dispatches == [[10], [20]]

        # 2) While suspended, concurrent preprocess() raises REQUEST_CONFLICT without breaking
        #    abort of the parked request; after abort + wakeup, Turn 3 on the same Session succeeds.
        turn_mode['step'] = 'suspend_then_abort'
        prep3 = await ae.preprocess(messages=None, input_ids=[30], session_id=session,
                                    gen_config=GenerationConfig(max_new_tokens=4))
        t3 = asyncio.create_task(_collect(ae, prep3))
        await asyncio.wait_for(suspended_entered.wait(), timeout=1)
        with pytest.raises(RequestError) as exc_info:
            await ae.preprocess(messages=None, input_ids=[31], session_id=session,
                                gen_config=GenerationConfig(max_new_tokens=4))
        assert exc_info.value.code == ErrorCode.REQUEST_CONFLICT
        await session.async_abort()
        outs3 = await asyncio.wait_for(t3, timeout=1)
        assert outs3[-1].finish_reason == 'abort'
        assert 'k-susp' in handle.discarded

        ae._resume_event.set()
        turn_mode['step'] = 'turn2_ok'
        prep4 = await ae.preprocess(messages=None, input_ids=[40], session_id=session,
                                    gen_config=GenerationConfig(max_new_tokens=4))
        outs4 = await _collect(ae, prep4)
        assert ''.join(o.response for o in outs4) == '23'

        # 3) Abort arriving during async preprocess() is preserved into generate().
        async def slow_prompt_input(**kw):
            prep_entered.set()
            await prep_release.wait()
            return {'input_ids': [50]}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=slow_prompt_input)
        prep_task = asyncio.create_task(
            ae.preprocess(messages='hello', session_id=session, gen_config=GenerationConfig(max_new_tokens=4)))
        await asyncio.wait_for(prep_entered.wait(), timeout=1)
        await session.async_abort()
        prep_release.set()
        prep5 = await asyncio.wait_for(prep_task, timeout=1)
        before_dispatches = len(dispatches)
        outs5 = await _collect(ae, prep5)
        assert outs5[-1].finish_reason == 'abort'
        assert len(dispatches) == before_dispatches

    asyncio.run(run())


def test_suspended_input_scoring_replays_after_wakeup():
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.serve.managers.session_manager import SessionManager
    from lmdeploy.serve.openai.endpoints.generate import register as register_generate

    async def run():
        handle = _Handle()
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 2)
        calls = []
        suspended_once = asyncio.Event()

        @asynccontextmanager
        async def safe_run(*args, **kwargs):
            calls.append(kwargs)
            idx = len(calls)

            async def gen():
                if idx == 1:
                    ae._resume_event.clear()
                    yield EngineOutput(ResponseType.SUSPENDED, [], logprobs=None, routed_experts='k-score-0')
                    suspended_once.set()
                else:
                    yield EngineOutput(
                        ResponseType.FINISH,
                        [],
                        logprobs=[{12: -0.25}, {13: -0.5}],
                        routed_experts='k-score-1',
                    )

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.backend_config = PytorchEngineConfig(logprobs_mode='raw_logprobs', enable_return_routed_experts=True)
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)
        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config
        ae.engine = SimpleNamespace(
            sleep=AsyncMock(),
            wakeup=Mock(),
            get_sleep_error=AsyncMock(return_value=None),
            discard_routed_experts_keys=handle.discard_routed_experts_keys,
        )
        ae.stop_all_session = AsyncMock()
        ae.get_health_status = AsyncMock(return_value={'alive': True})
        ae.get_schedule_metrics = Mock()

        app = FastAPI()
        app.add_middleware(
            EngineSleepingMiddleware,
            is_sleeping=lambda: ae.is_sleeping and getattr(ae, '_sleep_mode', None) != 'suspend',
        )
        ctx = SimpleNamespace(
            async_engine=ae,
            engine_config=ae.backend_config,
            default_gen_config={},
            session_manager=mgr,
            create_session=lambda sid=None: mgr.get(sid if sid is not None else 77),
            model_names=['demo'],
            tokenizer=ae.tokenizer,
            api_keys=None,
            is_speculative_decoding=False,
            enable_abort_handling=True,
        )
        router = APIRouter()
        register_generate(router, ctx)
        register_management(router, ctx)
        app.include_router(router)

        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            req_task = asyncio.create_task(client.post('/generate', json={
                'input_ids': [11, 12, 13],
                'max_tokens': 0,
                'return_logprob': True,
                'logprob_start_len': 0,
                'return_routed_experts': True,
            }))
            await asyncio.wait_for(suspended_once.wait(), timeout=1)
            await asyncio.sleep(0.05)
            # Must NOT return HTTP 200 with null scores while still sleeping.
            assert not req_task.done()
            assert 'k-score-0' in handle.discarded

            # Wakeup replays the unfinished scoring pass and returns both input logprobs.
            ae.is_sleeping = True
            ae.sleeping_tags = {'weights', 'kv_cache'}
            ae._sleep_mode = 'suspend'
            wake_resp = await client.post('/wakeup', params={'policy_version': 1}, json={})
            assert wake_resp.status_code == 200
            resp = await asyncio.wait_for(req_task, timeout=2)
            assert resp.status_code == 200
            body = resp.json()
            assert body['meta_info']['finish_reason'] == {'type': 'length'}
            assert body['meta_info']['input_token_logprobs'] == [[-0.25, 12], [-0.5, 13]]
            assert body['meta_info']['routed_experts'] == 'k-score-1'
            assert len(calls) == 2
            assert calls[1]['gen_config'].max_new_tokens == 0
            assert calls[1]['gen_config'].logprob_start_len == 0

    asyncio.run(run())


def test_chat_runner_bind_disconnect_noop_on_opaque_session_without_raw_request():
    async def run():
        req = ChatCompletionRequest(model='demo', messages=[{'role': 'user', 'content': 'hi'}])

        async def gen_stream():
            yield SimpleNamespace(
                response='ok', token_ids=[1], logprobs=None, finish_reason='stop',
                input_token_len=1, generate_token_len=1, cached_tokens=0,
                routed_experts=None, cache_block_ids=None, pd_handoff=None,
                stop_sequence=None, weight_version_spans=None,
            )

        # Opaque object() session with raw_request=None must succeed in both stream() and collect().
        runner_stream = ChatRunner(
            request=req, gen_config=GenerationConfig(), response_parser=_Parser(req),
            result_generator=gen_stream(), session=object(), session_manager=SimpleNamespace(remove=lambda s: None),
            prompt_token_ids=[1], prompt_text='hi',
        )
        chunks = [c async for c in runner_stream.stream()]
        assert chunks[-1].finish_reason == 'stop'

        runner_collect = ChatRunner(
            request=req, gen_config=GenerationConfig(), response_parser=_Parser(req),
            result_generator=gen_stream(), session=object(), session_manager=SimpleNamespace(remove=lambda s: None),
            prompt_token_ids=[1], prompt_text='hi',
        )
        result = await runner_collect.collect()
        assert result.text == 'ok' and result.finish_reason == 'stop'

    asyncio.run(run())


def test_concurrency_limit_full_middleware_stack_allows_suspend_wakeup_and_lifecycle(monkeypatch, tmp_path):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.serve.managers.session_manager import SessionManager
    from lmdeploy.serve.openai import api_server

    async def run():
        handle_pool = [_Handle() for _ in range(4)]
        handle_iter = iter(handle_pool)
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: next(handle_iter)), 4)

        first_started = asyncio.Event()
        release_first = asyncio.Event()
        stream_started = asyncio.Event()
        release_stream = asyncio.Event()
        stream_active_count = 0
        max_concurrent_in_backend = 0
        dispatches = []

        @asynccontextmanager
        async def safe_run(handle, *, session, input_ids, gen_config, stream_output=True, **kwargs):
            nonlocal stream_active_count, max_concurrent_in_backend
            dispatches.append((session.session_id, list(input_ids), stream_output))
            tag = input_ids[0]

            async def gen():
                nonlocal stream_active_count, max_concurrent_in_backend
                if tag == 101 and len(input_ids) == 1:
                    first_started.set()
                    yield EngineOutput(ResponseType.SUCCESS, [1])
                    await release_first.wait()
                    yield EngineOutput(ResponseType.SUSPENDED, [])
                    return
                if tag == 202:
                    stream_active_count += 1
                    max_concurrent_in_backend = max(max_concurrent_in_backend, stream_active_count)
                    try:
                        yield EngineOutput(ResponseType.SUCCESS, [7])
                        stream_started.set()
                        await release_stream.wait()
                        yield EngineOutput(ResponseType.FINISH, [8])
                    finally:
                        stream_active_count -= 1
                    return
                yield EngineOutput(ResponseType.FINISH, [2, 3])

            yield gen()

        ae = _make_engine(handle_pool[0], safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.model_name = 'demo'
        ae.backend = 'pytorch'
        ae.backend_config = PytorchEngineConfig(session_len=64, max_batch_size=4)
        ae.speculative_config = None
        ae.chat_template = SimpleNamespace()
        ae.tokenizer.model = SimpleNamespace(model='fake-tokenizer')
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)
        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config

        async def get_prompt_input(**kw):
            text = kw['prompt'][0]['content']
            code = {'first': 101, 'second': 102, 'third': 103, 'stream': 202}[text]
            return {'input_ids': [code], 'prompt': text}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=get_prompt_input)

        async def engine_sleep(level=1, mode='cancel', weight_version=None):
            release_first.set()

        ae.engine = SimpleNamespace(
            sleep=AsyncMock(side_effect=engine_sleep),
            wakeup=Mock(),
            get_sleep_error=AsyncMock(return_value=None),
            discard_routed_experts_keys=AsyncMock(),
        )
        ae.stop_all_session = AsyncMock()
        ae.get_health_status = AsyncMock(return_value={'status': 'healthy', 'alive': True})
        ae.get_schedule_metrics = Mock()
        ae.close = Mock()

        captured = {}
        monkeypatch.setattr(api_server, 'get_task', Mock(return_value=('llm', Mock(return_value=ae))))
        monkeypatch.setattr(api_server, 'create_lifespan_handler', lambda *a, **kw: None)
        monkeypatch.setattr(api_server, 'APIServer', lambda config, draining: SimpleNamespace(
            started=True, run=lambda: captured.setdefault('app', config.app)))

        def fake_set_parsers(context, *args, **kw):
            context.response_parser_cls = _Parser
            context.health_monitor = SimpleNamespace(
                snapshot=lambda: {'status': 'healthy', 'alive': True},
                refresh_snapshot=AsyncMock(return_value={'status': 'healthy', 'alive': True}),
            )

        monkeypatch.setattr(api_server, 'set_parsers', fake_set_parsers)

        api_server.serve(
            str(tmp_path),
            backend='pytorch',
            backend_config=ae.backend_config,
            generation_config='lmdeploy',
            max_concurrent_requests=2,
            api_keys=['secret'],
            allow_origins=['*'],
        )
        app = captured['app']
        headers = {'Authorization': 'Bearer secret'}

        # 1) Full middleware stack: 2 suspended non-streaming requests fill both HTTP slots;
        #    unauth 401, OPTIONS, /health, /is_sleeping, and two-stage /wakeup must NOT deadlock.
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            req1 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                headers=headers,
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'first'}], 'stream': False},
            ))
            await asyncio.wait_for(first_started.wait(), timeout=2)

            sleep_resp = await asyncio.wait_for(
                client.post('/sleep', headers=headers, params={'level': 2, 'mode': 'suspend'}, json={}),
                timeout=2,
            )
            assert sleep_resp.status_code == 200

            req2 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                headers=headers,
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'second'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert not req1.done() and not req2.done()

            # A 3rd inference request waits on the inference semaphore while both slots are held.
            req3 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                headers=headers,
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'third'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert not req3.done()

            # Auth / CORS / health / sleep status / two-stage wakeup all complete immediately.
            unauth = await asyncio.wait_for(
                client.post('/v1/chat/completions', json={'model': 'demo', 'messages': []}),
                timeout=2,
            )
            assert unauth.status_code == 401

            preflight = await asyncio.wait_for(
                client.options(
                    '/v1/chat/completions',
                    headers={'Origin': 'https://client.example', 'Access-Control-Request-Method': 'POST'},
                ),
                timeout=2,
            )
            assert preflight.status_code == 200

            health = await asyncio.wait_for(client.get('/health'), timeout=2)
            assert health.status_code == 200

            sleeping = await asyncio.wait_for(client.get('/is_sleeping', headers=headers), timeout=2)
            assert sleeping.status_code == 200 and sleeping.json()['is_sleeping'] is True

            wake_w = await asyncio.wait_for(
                client.post('/wakeup', headers=headers, params={'tags': ['weights']}, json={}),
                timeout=2,
            )
            assert wake_w.status_code == 200
            # Suspended requests still hold both HTTP slots until kv_cache wakes up.
            assert not req1.done() and not req2.done()

            wake_kv = await asyncio.wait_for(
                client.post('/wakeup', headers=headers, params={'tags': ['kv_cache'], 'policy_version': 1}, json={}),
                timeout=2,
            )
            assert wake_kv.status_code == 200

            r1, r2, r3 = await asyncio.wait_for(asyncio.gather(req1, req2, req3), timeout=3)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 200
            assert r1.json()['choices'][0]['message']['content'] == '123'
            assert r2.json()['choices'][0]['message']['content'] == '23'
            assert r3.json()['choices'][0]['message']['content'] == '23'

        # 2) Pure ASGI streaming concurrency: stream=True holds its slot until body completes
        #    while /health still bypasses the semaphore.
        captured_stream = {}
        monkeypatch.setattr(api_server, 'APIServer', lambda config, draining: SimpleNamespace(
            started=True, run=lambda: captured_stream.setdefault('app', config.app)))
        api_server.serve(
            str(tmp_path),
            backend='pytorch',
            backend_config=ae.backend_config,
            generation_config='lmdeploy',
            max_concurrent_requests=1,
        )
        stream_app = captured_stream['app']

        async with AsyncClient(transport=ASGITransport(app=stream_app), base_url='http://test') as client:
            async def consume_stream():
                chunks = []
                async with client.stream(
                    'POST',
                    '/v1/chat/completions',
                    json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'stream'}], 'stream': True},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line:
                            chunks.append(line)
                return chunks

            s_task = asyncio.create_task(consume_stream())
            await asyncio.wait_for(stream_started.wait(), timeout=2)

            # Second inference request is held behind the streaming request's semaphore slot.
            queued_req = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'third'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert not queued_req.done()

            # Lifecycle endpoint still responds immediately.
            assert (await asyncio.wait_for(client.get('/health'), timeout=2)).status_code == 200

            release_stream.set()
            s_chunks, q_resp = await asyncio.wait_for(asyncio.gather(s_task, queued_req), timeout=3)
            assert any('[DONE]' in line for line in s_chunks)
            assert q_resp.status_code == 200
            assert max_concurrent_in_backend == 1

    asyncio.run(run())


def test_pipeline_queued_session_abort_and_reuse_regression():
    import threading

    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pipeline import Pipeline, _EventLoopThread
    from lmdeploy.serve.managers.session_manager import SessionManager

    loop_thread = _EventLoopThread(daemon=True)
    try:
        handle = _Handle()
        mgr = SessionManager()
        mgr.attach_event_loop(loop_thread.loop)
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 2)

        backend_calls = []
        hold_started = threading.Event()
        release_hold_box = {}

        @asynccontextmanager
        async def safe_run(h, *, session, input_ids, gen_config, **kwargs):
            backend_calls.append((session.session_id, list(input_ids)))

            async def gen():
                if input_ids == [1]:
                    ev = asyncio.Event()
                    release_hold_box['ev'] = ev
                    yield EngineOutput(ResponseType.SUCCESS, [11])
                    hold_started.set()
                    while not ev.is_set() and not session.abort_event.is_set():
                        await asyncio.sleep(0.005)
                    if session.abort_event.is_set():
                        yield EngineOutput(ResponseType.CANCEL, [])
                    else:
                        yield EngineOutput(ResponseType.FINISH, [12])
                else:
                    yield EngineOutput(ResponseType.FINISH, [21])

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.backend_config = PytorchEngineConfig(session_len=64, max_batch_size=1)
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)
        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config

        async def get_prompt_input(**kw):
            prompt = kw['prompt']
            content = prompt[-1]['content'] if isinstance(prompt, list) else str(prompt)
            if content == 'bad_prompt':
                raise RequestError(ErrorCode.INVALID_REQUEST, 'bad prompt')
            code = 1 if content == 'hold' else 2
            return {'input_ids': [code], 'prompt': content}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=get_prompt_input)

        pipe = Pipeline.__new__(Pipeline)
        pipe.internal_thread = loop_thread
        pipe.async_engine = ae
        pipe.session_mgr = mgr
        pipe.backend_config = ae.backend_config
        pipe.limiter = None

        # 1) Reviewer repro: max_batch_size=1, [a, b], abort b while queued -> only a hits backend;
        #    subsequent turn on b succeeds.
        a, b = pipe.session(), pipe.session()
        hold_started.clear()
        gen = pipe.stream_infer(['hold', 'cancel this'], sessions=[a, b])
        first = next(gen)
        assert first.index == 0 and first.text == '11'
        assert hold_started.wait(timeout=2)
        b.abort()
        loop_thread.loop.call_soon_threadsafe(release_hold_box['ev'].set)
        outs = [first] + list(gen)
        b_outs = [o for o in outs if o.index == 1]
        assert len(backend_calls) == 1 and backend_calls[0][0] == a.session_id
        assert b_outs[-1].finish_reason == 'abort'

        reuse_outs = list(pipe.stream_infer('reuse_b', sessions=b))
        assert reuse_outs[-1].finish_reason in ('stop', 'length')
        assert ''.join(o.text for o in reuse_outs) == '21'
        assert len(backend_calls) == 2 and backend_calls[-1][0] == b.session_id

        # 2) 3-session batch [a2, b2, c2]: abort c2 while a2 is running -> only a2 and b2 hit backend.
        backend_calls.clear()
        a2, b2, c2 = pipe.session(), pipe.session(), pipe.session()
        hold_started.clear()
        gen3 = pipe.stream_infer(['hold', 'mid', 'cancel_c'], sessions=[a2, b2, c2])
        first3 = next(gen3)
        assert hold_started.wait(timeout=2)
        c2.abort()
        loop_thread.loop.call_soon_threadsafe(release_hold_box['ev'].set)
        outs3 = [first3] + list(gen3)
        c2_outs = [o for o in outs3 if o.index == 2]
        assert [sid for sid, _ in backend_calls] == [a2.session_id, b2.session_id]
        assert c2_outs[-1].finish_reason == 'abort'

        # 3) pipe.chat(stream_response=True) early break (fire-and-forget async_abort) + immediate Turn 2.
        backend_calls.clear()
        s_chat = pipe.session()
        chat_gen = pipe.chat('fast_turn1', session=s_chat, stream_response=True)
        for _ in chat_gen:
            break
        chat_gen.close()
        s_chat2 = pipe.chat('turn2_after_break', session=s_chat, stream_response=False)
        assert s_chat2.response.finish_reason in ('stop', 'length')
        assert s_chat2.response.text == '21'
        assert len(backend_calls) == 2

        # 4) Duplicate sessions [dup, dup]: abort during item 0 cancels both; subsequent reuse succeeds.
        backend_calls.clear()
        dup = pipe.session()
        hold_started.clear()
        gen_dup = pipe.stream_infer(['hold', 'second_dup'], sessions=[dup, dup])
        first_dup = next(gen_dup)
        assert hold_started.wait(timeout=2)
        dup.abort()
        outs_dup = [first_dup] + list(gen_dup)
        assert len(backend_calls) == 1
        assert [o for o in outs_dup if o.index == 0][-1].finish_reason == 'abort'
        assert [o for o in outs_dup if o.index == 1][-1].finish_reason == 'abort'
        dup_after = list(pipe.stream_infer('dup_turn2', sessions=dup))
        assert dup_after[-1].finish_reason in ('stop', 'length')

        # 5) Idle abort and preprocess error do not poison subsequent turn.
        backend_calls.clear()
        s_idle = pipe.session()
        s_idle.abort()
        err_outs = list(pipe.stream_infer('bad_prompt', sessions=s_idle))
        assert err_outs[-1].finish_reason == 'error'
        ok_outs = list(pipe.stream_infer('after_error', sessions=s_idle))
        assert ok_outs[-1].finish_reason in ('stop', 'length')
        assert len(backend_calls) == 1
    finally:
        loop_thread.close()


def test_concurrency_limit_rechecks_cancel_epoch_vs_suspend_on_slot_admission(monkeypatch, tmp_path):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.serve.managers.session_manager import SessionManager
    from lmdeploy.serve.openai import api_server

    async def run():
        handle_pool = [_Handle() for _ in range(4)]
        handle_iter = iter(handle_pool)
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: next(handle_iter)), 4)

        a_started = asyncio.Event()
        release_a = asyncio.Event()
        a_mode = {'suspend_on_release': False}
        dispatches = []

        @asynccontextmanager
        async def safe_run(handle, *, session, input_ids, gen_config, stream_output=True, **kwargs):
            dispatches.append((session.session_id, list(input_ids)))
            tag = input_ids[0]

            async def gen():
                if tag == 101 and len(input_ids) == 1:
                    a_started.set()
                    yield EngineOutput(ResponseType.SUCCESS, [1])
                    await release_a.wait()
                    if a_mode['suspend_on_release']:
                        yield EngineOutput(ResponseType.SUSPENDED, [])
                    else:
                        yield EngineOutput(ResponseType.CANCEL, [])
                    return
                yield EngineOutput(ResponseType.FINISH, [2, 3])

            yield gen()

        ae = _make_engine(handle_pool[0], safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.model_name = 'demo'
        ae.backend = 'pytorch'
        ae.backend_config = PytorchEngineConfig(session_len=64, max_batch_size=4)
        ae.speculative_config = None
        ae.chat_template = SimpleNamespace()
        ae.tokenizer.model = SimpleNamespace(model='fake-tokenizer')
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)

        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config

        async def get_prompt_input(**kw):
            text = kw['prompt'][0]['content']
            code = {'req_a': 101, 'req_b': 102}[text]
            return {'input_ids': [code], 'prompt': text}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=get_prompt_input)

        async def engine_sleep(level=1, mode='cancel', weight_version=None):
            if mode == 'suspend':
                release_a.set()

        ae.engine = SimpleNamespace(
            sleep=AsyncMock(side_effect=engine_sleep),
            wakeup=Mock(),
            get_sleep_error=AsyncMock(return_value=None),
            discard_routed_experts_keys=AsyncMock(),
        )
        ae.get_health_status = AsyncMock(return_value={'status': 'healthy', 'alive': True})
        ae.get_schedule_metrics = Mock()
        ae.close = Mock()

        captured = {}
        monkeypatch.setattr(api_server, 'get_task', Mock(return_value=('llm', Mock(return_value=ae))))
        monkeypatch.setattr(api_server, 'create_lifespan_handler', lambda *a, **kw: None)
        monkeypatch.setattr(api_server, 'APIServer', lambda config, draining: SimpleNamespace(
            started=True, run=lambda: captured.setdefault('app', config.app)))

        def fake_set_parsers(context, *args, **kw):
            context.response_parser_cls = _Parser

        monkeypatch.setattr(api_server, 'set_parsers', fake_set_parsers)

        api_server.serve(
            str(tmp_path),
            backend='pytorch',
            backend_config=ae.backend_config,
            generation_config='lmdeploy',
            max_concurrent_requests=1,
        )
        app = captured['app']

        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            # 1) Cancel + Wakeup complete while B is queued behind A: B must be rejected (499),
            #    never reaching the backend under the new weights.
            a_started.clear()
            release_a.clear()
            a_mode['suspend_on_release'] = False
            req_a = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_a'}], 'stream': False},
            ))
            await asyncio.wait_for(a_started.wait(), timeout=2)

            req_b = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_b'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert not req_b.done()

            sleep_resp = await asyncio.wait_for(
                client.post('/sleep', params={'level': 2, 'mode': 'cancel'}, json={}), timeout=2)
            assert sleep_resp.status_code == 200
            wake_resp = await asyncio.wait_for(client.post('/wakeup', json={}), timeout=2)
            assert wake_resp.status_code == 200
            release_a.set()

            resp_a, resp_b = await asyncio.wait_for(asyncio.gather(req_a, req_b), timeout=3)
            assert resp_a.status_code == 200
            assert resp_b.status_code == 499
            assert [ids for _, ids in dispatches] == [[101]]

            # 2) Cancel sleep still active when A releases slot: B must be rejected with 503.
            dispatches.clear()
            a_started.clear()
            release_a.clear()
            req_a2 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_a'}], 'stream': False},
            ))
            await asyncio.wait_for(a_started.wait(), timeout=2)
            req_b2 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_b'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert (await client.post('/sleep', params={'level': 2, 'mode': 'cancel'}, json={})).status_code == 200
            release_a.set()
            _, resp_b2 = await asyncio.wait_for(asyncio.gather(req_a2, req_b2), timeout=3)
            assert resp_b2.status_code == 503
            assert [ids for _, ids in dispatches] == [[101]]
            assert (await client.post('/wakeup', json={})).status_code == 200

            # 3) Suspend + Wakeup while B is queued behind A: epoch does not bump, so B succeeds.
            dispatches.clear()
            a_started.clear()
            release_a.clear()
            a_mode['suspend_on_release'] = True
            req_a3 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_a'}], 'stream': False},
            ))
            await asyncio.wait_for(a_started.wait(), timeout=2)
            req_b3 = asyncio.create_task(client.post(
                '/v1/chat/completions',
                json={'model': 'demo', 'messages': [{'role': 'user', 'content': 'req_b'}], 'stream': False},
            ))
            await asyncio.sleep(0.05)
            assert (await client.post('/sleep', params={'level': 2, 'mode': 'suspend'}, json={})).status_code == 200
            assert (await client.post('/wakeup', params={'tags': ['weights']}, json={})).status_code == 200
            assert (await client.post('/wakeup', params={'tags': ['kv_cache'], 'policy_version': 1},
                                      json={})).status_code == 200
            resp_a3, resp_b3 = await asyncio.wait_for(asyncio.gather(req_a3, req_b3), timeout=3)
            assert resp_a3.status_code == 200 and resp_a3.json()['choices'][0]['message']['content'] == '123'
            assert resp_b3.status_code == 200 and resp_b3.json()['choices'][0]['message']['content'] == '23'

    asyncio.run(run())


def test_parked_task_cancellation_restores_waiting_and_routed_metrics():
    async def run():
        stats = metrics_processor.scheduler_stats

        def make_real_safe_run_engine(stream_fn, handle):
            ae = AsyncEngine.__new__(AsyncEngine)
            ae.tokenizer = _Tokenizer()
            ae.num_spec_token = 0
            ae.request_logger = SimpleNamespace(log_response=lambda *a, **kw: None)
            ae.session_mgr = SimpleNamespace(remove=lambda s: None)
            ae.epoch = 0
            ae.policy_version = 0
            ae._resume_event = asyncio.Event()
            ae._resume_event.set()
            ae.engine = SimpleNamespace(discard_routed_experts_keys=handle.discard_routed_experts_keys)
            handle.async_stream_infer = stream_fn
            return ae

        # 1) Direct Task.cancel() while parked at _wait_for_resume restores uncompleted/waiting/routed
        #    to baseline and records cancellation exactly once.
        base_uncompleted = stats.num_uncompleted_reqs
        base_waiting = stats.num_api_waiting_reqs
        base_routed = stats.num_api_routed_reqs
        base_cancelled = stats.num_cancelled_reqs

        handle = _Handle()
        parked = asyncio.Event()
        ae_ref = {}

        async def parked_stream(session_id, **kwargs):
            yield EngineOutput(ResponseType.SUCCESS, [1])
            ae_ref['ae']._resume_event.clear()
            yield EngineOutput(ResponseType.SUSPENDED, [], routed_experts='k-park')
            parked.set()

        ae = make_real_safe_run_engine(parked_stream, handle)
        ae_ref['ae'] = ae
        session = _make_session(handle)
        task = asyncio.create_task(_collect(ae, _prep(
            session, GenerationConfig(max_new_tokens=8, return_routed_experts=True))))
        await asyncio.wait_for(parked.wait(), timeout=1)
        await asyncio.sleep(0.02)
        assert stats.num_uncompleted_reqs == base_uncompleted + 1
        assert stats.num_api_routed_reqs == base_routed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stats.num_uncompleted_reqs == base_uncompleted
        assert stats.num_api_waiting_reqs == base_waiting
        assert stats.num_api_routed_reqs == base_routed
        assert stats.num_cancelled_reqs == base_cancelled + 1
        assert handle.discarded == ['k-park']

        # 2) Direct Task.cancel() INSIDE real safe_run records cancellation exactly once (no double count).
        base_uncompleted = stats.num_uncompleted_reqs
        base_waiting = stats.num_api_waiting_reqs
        base_routed = stats.num_api_routed_reqs
        base_cancelled = stats.num_cancelled_reqs
        in_stream = asyncio.Event()
        never = asyncio.Event()

        async def blocking_stream(session_id, **kwargs):
            in_stream.set()
            yield EngineOutput(ResponseType.SUCCESS, [1])
            await never.wait()

        handle2 = _Handle()
        ae2 = make_real_safe_run_engine(blocking_stream, handle2)
        task2 = asyncio.create_task(_collect(ae2, _prep(_make_session(handle2), GenerationConfig(max_new_tokens=8))))
        await asyncio.wait_for(in_stream.wait(), timeout=1)
        await asyncio.sleep(0.02)
        task2.cancel()
        await asyncio.wait_for(asyncio.gather(task2, return_exceptions=True), timeout=1)
        assert stats.num_uncompleted_reqs == base_uncompleted
        assert stats.num_api_waiting_reqs == base_waiting
        assert stats.num_api_routed_reqs == base_routed
        assert stats.num_cancelled_reqs == base_cancelled + 1

        # 3) Direct Task.cancel() during handle.trim_routed_experts after ResponseType.FINISH settles
        #    exactly once (as success at FINISH), restores uncompleted/waiting/routed, and discards keys.
        base_uncompleted = stats.num_uncompleted_reqs
        base_waiting = stats.num_api_waiting_reqs
        base_routed = stats.num_api_routed_reqs
        base_succeeded = stats.num_succeeded_reqs
        base_cancelled = stats.num_cancelled_reqs
        block_trim = asyncio.Event()
        handle3 = _Handle(block_trim=block_trim)

        async def trim_stream(session_id, **kwargs):
            yield EngineOutput(ResponseType.SUCCESS, [1])
            yield EngineOutput(ResponseType.FINISH, [7, 9], routed_experts='k-trim')

        ae3 = make_real_safe_run_engine(trim_stream, handle3)
        cfg3 = GenerationConfig(
            max_new_tokens=8, return_routed_experts=True, include_stop_str_in_output=False, stop_token_ids=[9])
        task3 = asyncio.create_task(_collect(ae3, _prep(_make_session(handle3), cfg3)))
        await asyncio.wait_for(handle3.trim_started.wait(), timeout=1)
        task3.cancel()
        await asyncio.wait_for(asyncio.gather(task3, return_exceptions=True), timeout=1)
        assert stats.num_uncompleted_reqs == base_uncompleted
        assert stats.num_api_waiting_reqs == base_waiting
        assert stats.num_api_routed_reqs == base_routed
        assert stats.num_succeeded_reqs == base_succeeded + 1
        assert stats.num_cancelled_reqs == base_cancelled
        assert handle3.discarded == ['k-trim']

    asyncio.run(run())


def test_non_streaming_anthropic_messages_abort_returns_protocol_error():
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.serve.managers.session_manager import SessionManager

    async def run():
        handle = _Handle()
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 2)

        parked = asyncio.Event()
        mode = {'kind': 'abort_parked'}

        @asynccontextmanager
        async def safe_run(h, *, session, input_ids, gen_config, **kwargs):
            async def gen():
                if mode['kind'] == 'abort_parked':
                    yield EngineOutput(ResponseType.SUCCESS, [1, 2])
                    ae._resume_event.clear()
                    yield EngineOutput(ResponseType.SUSPENDED, [])
                    parked.set()
                else:
                    yield EngineOutput(ResponseType.FINISH, [1, 9])

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.model_name = 'demo'
        ae.backend = 'pytorch'
        ae.backend_config = PytorchEngineConfig(session_len=64, max_batch_size=2)
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)

        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            if gen_config.stop_words and not gen_config.stop_token_ids:
                gen_config.stop_token_ids = [
                    tid for w in gen_config.stop_words for tid in ae.tokenizer.indexes_containing_token(w)
                ]
            return gen_config

        ae._determine_gen_config = _determine_gen_config

        async def get_prompt_input(**kw):
            return {'input_ids': [10], 'prompt': 'hi'}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=get_prompt_input)
        ae.engine = SimpleNamespace(
            sleep=AsyncMock(),
            wakeup=Mock(),
            get_sleep_error=AsyncMock(return_value=None),
            discard_routed_experts_keys=AsyncMock(),
        )
        ae.get_health_status = AsyncMock(return_value={'alive': True})
        ae.get_schedule_metrics = Mock()

        app = FastAPI()
        ctx = SimpleNamespace(
            async_engine=ae,
            engine_config=ae.backend_config,
            default_gen_config={},
            session_manager=mgr,
            create_session=lambda sid=None: mgr.get(sid),
            response_parser_cls=_Parser,
            model_names=['demo'],
            tokenizer=ae.tokenizer,
            api_keys=None,
            is_speculative_decoding=False,
            enable_abort_handling=True,
        )
        router = APIRouter()
        anthropic_messages.register(router, ctx)
        register_management(router, ctx)
        app.include_router(router)

        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            anth_headers = {'anthropic-version': '2023-06-01'}
            # 1) Parked non-streaming /v1/messages explicitly aborted via /abort_request(abort_all=true)
            #    must return an Anthropic protocol error (499), NOT HTTP 200 stop_reason='stop_sequence'.
            req_task = asyncio.create_task(client.post('/v1/messages', headers=anth_headers, json={
                'model': 'demo',
                'max_tokens': 16,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'stream': False,
                'return_token_ids': True,
            }))
            await asyncio.wait_for(parked.wait(), timeout=2)
            abort_resp = await asyncio.wait_for(
                client.post('/abort_request', json={'abort_all': True}), timeout=2)
            assert abort_resp.status_code == 200
            msg_resp = await asyncio.wait_for(req_task, timeout=2)
            assert msg_resp.status_code == 499
            body = msg_resp.json()
            assert body['type'] == 'error' and 'aborted' in body['error']['message'].lower()

            # 2) Genuine stop_sequence still returns HTTP 200 with stop_reason='stop_sequence'.
            ae._resume_event.set()
            mode['kind'] = 'genuine_stop'
            ok_resp = await asyncio.wait_for(client.post('/v1/messages', headers=anth_headers, json={
                'model': 'demo',
                'max_tokens': 16,
                'messages': [{'role': 'user', 'content': 'hi'}],
                'stop_sequences': ['</s>'],
                'stream': False,
            }), timeout=2)
            assert ok_resp.status_code == 200
            ok_body = ok_resp.json()
            assert ok_body['stop_reason'] == 'stop_sequence'
            assert ok_body['stop_sequence'] == '</s>'

    asyncio.run(run())


def test_resumed_prefill_preserves_original_prompt_cached_tokens_and_anthropic_usage(monkeypatch):
    from lmdeploy.messages import RequestMetrics
    from lmdeploy.serve.anthropic.protocol import MessageUsage

    async def run():
        queued_cached = []
        orig_queue_update = metrics_processor.queue_update

        def spy_queue_update(item):
            output = item[0]
            if getattr(output, 'req_metrics', None) is not None:
                queued_cached.append(output.req_metrics.cached_tokens)
            return orig_queue_update(item)

        monkeypatch.setattr(metrics_processor, 'queue_update', spy_queue_update)

        # 1) Original prompt (len=4) hits cached_tokens=2 in segment 0, suspends (req_metrics=None),
        #    then resumes on extended input (len=6) reporting cached_tokens=5 (> input_len=4).
        #    Original prompt cache accounting (2) must be preserved for GenOut, metrics_processor,
        #    and Anthropic MessageUsage (non-negative input_tokens).
        seg_calls = 0

        @asynccontextmanager
        async def safe_run_preserve(handle, *, session, input_ids, gen_config, **kwargs):
            nonlocal seg_calls
            seg_calls += 1
            call = seg_calls

            async def gen():
                if call == 1:
                    yield EngineOutput(
                        ResponseType.SUCCESS, [1, 2],
                        req_metrics=RequestMetrics(token_timestamp=1.0, cached_tokens=2))
                    yield EngineOutput(ResponseType.SUSPENDED, [])
                else:
                    yield EngineOutput(
                        ResponseType.FINISH, [3, 9],
                        req_metrics=RequestMetrics(token_timestamp=2.0, cached_tokens=5))

            yield gen()

        handle = _Handle()
        ae = _make_engine(handle, safe_run_preserve, policy_version=0)
        outs = await _collect(
            ae,
            _prep(_make_session(handle), GenerationConfig(max_new_tokens=8), inputs={'input_ids': [10, 11, 12, 13]}),
        )
        assert outs[-1].cached_tokens == 2
        assert queued_cached == [2, 2]
        usage = MessageUsage.build(
            input_tokens=outs[-1].input_token_len,
            output_tokens=outs[-1].generate_token_len,
            cached_tokens=outs[-1].cached_tokens,
        )
        assert usage.input_tokens == 2 and usage.cache_read_input_tokens == 2

        # 2) Suspended BEFORE first prefill (req_metrics=None): resumed segment runs real first prefill
        #    of the original prompt and records cached_tokens=3.
        queued_cached.clear()
        seg_calls = 0

        @asynccontextmanager
        async def safe_run_pre_prefill_suspend(handle, *, session, input_ids, gen_config, **kwargs):
            nonlocal seg_calls
            seg_calls += 1
            call = seg_calls

            async def gen():
                if call == 1:
                    yield EngineOutput(ResponseType.SUSPENDED, [])
                else:
                    yield EngineOutput(
                        ResponseType.FINISH, [3, 9],
                        req_metrics=RequestMetrics(token_timestamp=2.0, cached_tokens=3))

            yield gen()

        ae2 = _make_engine(handle, safe_run_pre_prefill_suspend, policy_version=0)
        outs2 = await _collect(
            ae2,
            _prep(_make_session(handle), GenerationConfig(max_new_tokens=8), inputs={'input_ids': [10, 11, 12, 13]}),
        )
        assert outs2[-1].cached_tokens == 3
        assert queued_cached == [3]

        # 3) Cold first prefill (cached_tokens=0) followed by resumed prefill hit (cached_tokens=5):
        #    0 must stay locked so Anthropic input_tokens stays 4 (not -1).
        queued_cached.clear()
        seg_calls = 0

        @asynccontextmanager
        async def safe_run_cold_zero(handle, *, session, input_ids, gen_config, **kwargs):
            nonlocal seg_calls
            seg_calls += 1
            call = seg_calls

            async def gen():
                if call == 1:
                    yield EngineOutput(
                        ResponseType.SUCCESS, [1, 2],
                        req_metrics=RequestMetrics(token_timestamp=1.0, cached_tokens=0))
                    yield EngineOutput(ResponseType.SUSPENDED, [])
                else:
                    yield EngineOutput(
                        ResponseType.FINISH, [3, 9],
                        req_metrics=RequestMetrics(token_timestamp=2.0, cached_tokens=5))

            yield gen()

        ae3 = _make_engine(handle, safe_run_cold_zero, policy_version=0)
        outs3 = await _collect(
            ae3,
            _prep(_make_session(handle), GenerationConfig(max_new_tokens=8), inputs={'input_ids': [10, 11, 12, 13]}),
        )
        assert outs3[-1].cached_tokens == 0
        assert queued_cached == [0, 0]
        usage3 = MessageUsage.build(
            input_tokens=outs3[-1].input_token_len,
            output_tokens=outs3[-1].generate_token_len,
            cached_tokens=outs3[-1].cached_tokens,
        )
        assert usage3.input_tokens == 4 and usage3.cache_read_input_tokens == 0

    asyncio.run(run())


def test_non_streaming_anthropic_messages_abort_after_resume_discards_routed_experts():
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.serve.managers.session_manager import SessionManager

    async def run():
        handle = _Handle()
        mgr = SessionManager()
        mgr.build_request_handle_pool(SimpleNamespace(create_instance=lambda: handle), 2)

        seg_calls = 0

        @asynccontextmanager
        async def safe_run(h, *, session, input_ids, gen_config, **kwargs):
            nonlocal seg_calls
            seg_calls += 1
            call = seg_calls

            async def gen():
                if call == 1:
                    yield EngineOutput(ResponseType.SUCCESS, [1, 2])
                    yield EngineOutput(ResponseType.SUSPENDED, [], routed_experts='k-seg0')
                else:
                    yield EngineOutput(ResponseType.SUCCESS, [3])
                    yield EngineOutput(ResponseType.CANCEL, [], routed_experts='k-seg1')

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.session_mgr = mgr
        ae.session_len = 64
        ae.stop_words = []
        ae.hf_gen_cfg = {}
        ae.model_name = 'demo'
        ae.backend = 'pytorch'
        ae.backend_config = PytorchEngineConfig(
            session_len=64, max_batch_size=2, enable_return_routed_experts=True)
        ae.request_logger = SimpleNamespace(log_prompt=lambda *a, **kw: None,
                                            log_inputs=lambda *a, **kw: None,
                                            log_response=lambda *a, **kw: None)

        def _determine_gen_config(input_ids, gen_config=None):
            if gen_config.max_new_tokens is None:
                gen_config.max_new_tokens = 16
            return gen_config

        ae._determine_gen_config = _determine_gen_config

        async def get_prompt_input(**kw):
            return {'input_ids': [10, 11], 'prompt': 'hi'}

        ae.prompt_processor = SimpleNamespace(get_prompt_input=get_prompt_input)
        discarded = []

        async def discard_keys(keys):
            discarded.extend(keys)

        ae.engine = SimpleNamespace(
            sleep=AsyncMock(),
            wakeup=Mock(),
            get_sleep_error=AsyncMock(return_value=None),
            discard_routed_experts_keys=AsyncMock(side_effect=discard_keys),
        )
        ae.get_health_status = AsyncMock(return_value={'alive': True})
        ae.get_schedule_metrics = Mock()

        app = FastAPI()
        ctx = SimpleNamespace(
            async_engine=ae,
            engine_config=ae.backend_config,
            default_gen_config={},
            session_manager=mgr,
            create_session=lambda sid=None: mgr.get(sid),
            response_parser_cls=_Parser,
            model_names=['demo'],
            tokenizer=ae.tokenizer,
            api_keys=None,
            is_speculative_decoding=False,
            enable_abort_handling=True,
        )
        router = APIRouter()
        anthropic_messages.register(router, ctx)
        app.include_router(router)

        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            resp = await client.post(
                '/v1/messages',
                headers={'anthropic-version': '2023-06-01'},
                json={
                    'model': 'demo',
                    'max_tokens': 16,
                    'messages': [{'role': 'user', 'content': 'hi'}],
                    'stream': False,
                    'return_routed_experts': True,
                },
            )
            assert resp.status_code == 499
            assert resp.json()['type'] == 'error'
            assert discarded == ['k-seg0', 'k-seg1']

    asyncio.run(run())


def test_sampling_strategy_uses_generated_ids_without_input_end_pos_when_no_replay_prefix():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy, _gather_generated_ids

    # 1) Minimal SimpleNamespace fixtures without input_end_pos / valid_ids (matching DSpark tests),
    #    including a 0-new-token fixture that also omits generated_ids.
    param = SamplingParam(repetition_penalty=1.2)
    empty_seq = SimpleNamespace(
        session=SimpleNamespace(session_id=1),
        seq_id=1,
        sampling_param=param,
        num_valid_ids=4,
        num_new_tokens=0,
    )
    gen_seq = SimpleNamespace(
        session=SimpleNamespace(session_id=2),
        seq_id=2,
        sampling_param=param,
        num_valid_ids=6,
        num_new_tokens=2,
        generated_ids=np.array([11, 12], dtype=np.int64),
    )
    si = SamplingInputs(repetition_penalty=torch.tensor([1.2, 1.2]), max_repetition_ngram_size=0)
    assert _gather_generated_ids([empty_seq], si).shape == (1, 0)
    assert _gather_generated_ids([empty_seq, gen_seq], si).tolist() == [[-1, -1], [11, 12]]

    # 2) Mixed batch: a normal SimpleNamespace sequence (prefix_len=0) alongside a resumed
    #    SchedulerSequence (internal_output_prefix_len=2).
    scheduler = Scheduler(
        SchedulerConfig(max_batches=4, max_session_len=64),
        CacheConfig(max_batches=4, block_size=8, num_cpu_blocks=16, num_gpu_blocks=16, cache_max_entry_count=0.8),
        SequenceMeta(8, strategy=ARSequenceStrategy()),
    )
    resumed = scheduler.add_session(3).add_sequence(np.array([1, 2, 3, 4, 5, 6]))
    resumed.sampling_param.repetition_penalty = 1.2
    resumed.sampling_param.internal_output_prefix_len = 2
    assert _gather_generated_ids([gen_seq, resumed], si).tolist() == [[11, 12], [5, 6]]

    # 3) Guided decoding PD first-token import without input_end_pos when internal_output_prefix_len == 0.
    pd_seq = SimpleNamespace(
        session=SimpleNamespace(session_id=4),
        seq_id=4,
        sampling_param=SamplingParam(response_format={'type': 'json_object'}),
        num_valid_ids=3,
        valid_ids=np.array([1, 2, 99], dtype=np.int64),
        num_new_tokens=1,
        generated_ids=np.array([99], dtype=np.int64),
    )
    out_inputs = ARSamplingStrategy(0).make_sampling_inputs([pd_seq])
    assert out_inputs.session_ctx[0]['initial_token_ids'] == (99, )


def test_ray_executor_hot_swa_sleep_waits_for_all_ranks_on_single_rank_failure(monkeypatch):
    pytest.importorskip('ray')
    from collections import deque

    from lmdeploy.pytorch.engine.executor import ray_executor as ray_executor_module

    async def run():
        events = []
        failed_rank0 = asyncio.get_running_loop().create_future()
        failed_rank0.set_exception(RuntimeError('rank0 hot-swa dispatch failed'))
        rank1_release = asyncio.Event()

        async def slow_rank1():
            await rank1_release.wait()
            events.append('rank1_done')

        executor = ray_executor_module.RayExecutor.__new__(ray_executor_module.RayExecutor)
        executor.dag = object()
        executor._prev_inputs = None
        executor._prev_out = None
        executor._local_ipc = None
        executor._output_steps = deque()
        executor._kv_output_aggregator = SimpleNamespace(clear=lambda: events.append('clear_agg'))
        executor.workers = [
            SimpleNamespace(forward_async=SimpleNamespace(remote=lambda _x: failed_rank0)),
            SimpleNamespace(forward_async=SimpleNamespace(remote=lambda _x: slow_rank1())),
        ]

        async def collective_rpc_async(method, args):
            events.append(('rpc', method, args))

        executor.collective_rpc_async = collective_rpc_async
        monkeypatch.setattr(ray_executor_module.ray, 'put', lambda x: 'hot-swa-inputs')
        monkeypatch.setattr(
            ray_executor_module.ray.internal, 'free', lambda refs, local_only=False: events.append(('free', refs)))

        cache_inputs = SimpleNamespace(
            ssm_state_access_id=None,
            pd_export=False,
            pd_forward_id=None,
            hot_swa_commit_plan=(1, ),
            hot_swa_flush_plan=(),
            hot_swa_restore_plan=(),
        )
        receipt = await executor.forward_async({'cache_inputs': cache_inputs})
        assert receipt is not None
        assert len(executor._prev_out) == 2

        sleep_task = asyncio.create_task(executor.sleep())
        await asyncio.sleep(0.02)
        # Rank 0 already failed, but rank 1 is still pending: sleep() must NOT free inputs or send sleep RPC yet.
        assert not sleep_task.done() and events == []

        rank1_release.set()
        await asyncio.wait_for(sleep_task, timeout=1)
        assert events.index('rank1_done') < events.index(('free', 'hot-swa-inputs'))
        assert events.index(('free', 'hot-swa-inputs')) < events.index(('rpc', 'sleep', (1, )))
        assert executor._prev_out is None and executor._prev_inputs is None

    asyncio.run(run())


@pytest.mark.parametrize('suspend_after', [1, 2])
@pytest.mark.parametrize('stream', [False, True])
def test_glm_separator_stop_preserves_boundary_across_suspension(suspend_after, stream):
    from tokenizers import AddedToken, decoders, models, pre_tokenizers
    from tokenizers import Tokenizer as HFTokenizer
    from transformers import PreTrainedTokenizerFast

    from lmdeploy.serve.core.content_stop import ChatContentStop
    from lmdeploy.serve.openai.protocol import ChatCompletionRequest
    from lmdeploy.serve.parsers.response_parser import BaseResponseParser
    from lmdeploy.tokenizer import HuggingFaceTokenizer

    special = {'<|endoftext|>'}
    control_tags = {'<think>', '</think>', '<tool_call>', '</tool_call>',
                    '<arg_key>', '</arg_key>', '<arg_value>', '</arg_value>'}
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    for piece in ('get', 'hi'):
        vocab.setdefault(piece, len(vocab))
    backend = HFTokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    ordinary = HFTokenizer.from_str(backend.to_str())
    for tag in sorted(special | control_tags):
        tok = AddedToken(tag, normalized=False, special=tag in special)
        if tok.special:
            backend.add_special_tokens([tok])
        else:
            backend.add_tokens([tok])
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    hf_tok.add_special_tokens({
        'additional_special_tokens': [AddedToken(t, normalized=False, special=True) for t in sorted(special)],
    })
    lm_tok = object.__new__(HuggingFaceTokenizer)
    lm_tok.model = hf_tok

    def ctl(s):
        return [hf_tok.get_vocab()[s]]

    def enc(s):
        return ordinary.encode(s).ids
    eos_id = ctl('<|endoftext|>')[0]
    call = (ctl('<tool_call>') + enc('get') + ctl('<arg_key>') + enc('q')
            + ctl('</arg_key>') + ctl('<arg_value>') + enc('hi')
            + ctl('</arg_value>') + ctl('</tool_call>'))
    nl = enc('\n')
    x_tok = enc('X')
    expected_ids = call + nl + nl

    async def run_case(stop_words, seg0_tokens, seg1_tokens):
        class _GlmParser(BaseResponseParser):
            pass

        _GlmParser.set_parsers(None, 'glm47', hf_tok)
        req = ChatCompletionRequest(
            model='glm',
            messages=[{'role': 'user', 'content': 'hi'}],
            stream=stream,
            stop=stop_words,
            tools=[{'type': 'function', 'function': {'name': 'get', 'parameters': {'type': 'object'}}}],
            return_token_ids=True,
            logprobs=True,
            return_routed_experts=True,
            chat_template_kwargs={'enable_thinking': False},
        )
        parser = _GlmParser(req)
        cfg = GenerationConfig(
            max_new_tokens=32,
            stop_token_ids=[eos_id],
            skip_special_tokens=True,
            logprobs=1,
            return_routed_experts=True,
        )
        parser.bind_generation_config(cfg)
        stop = ChatContentStop(stop_words, False, parser.preview_stop_text, parser.resolve_content_separator)

        handle = _Handle()
        seg_calls = 0

        @asynccontextmanager
        async def safe_run(h, *, session, input_ids, gen_config, **kwargs):
            nonlocal seg_calls
            seg_calls += 1
            call_idx = seg_calls

            async def gen():
                if call_idx == 1:
                    for tok in seg0_tokens:
                        yield EngineOutput(ResponseType.SUCCESS, [tok], logprobs=[{tok: -0.1}])
                    ae.policy_version = 1
                    yield EngineOutput(ResponseType.SUSPENDED, [], routed_experts='k-seg0')
                else:
                    for tok in seg1_tokens:
                        yield EngineOutput(ResponseType.SUCCESS, [tok], logprobs=[{tok: -0.2}])
                    yield EngineOutput(ResponseType.FINISH, [eos_id], routed_experts='k-seg1')

            yield gen()

        ae = _make_engine(handle, safe_run, policy_version=0)
        ae.tokenizer = lm_tok
        session = _make_session(handle)
        prep = PreprocessedRequest(
            session=session,
            inputs={'input_ids': ctl('<think>')},
            input_token_len=1,
            gen_config=cfg,
            adapter_name=None,
        )
        runner = ChatRunner(
            req, parser, cfg, session, ae.generate(prep, content_stop=stop), ae.session_mgr,
            engine=ae, content_stop=stop,
        )
        if stream:
            chunks = [c async for c in runner.stream()]
            out_ids = [t for c in chunks for t in c.token_ids]
            out_lps = [lp for c in chunks for lp in (c.logprobs or [])]
            return out_ids, out_lps, chunks[-1], handle
        res = await runner.collect()
        return res.token_ids, res.logprobs, res, handle

    # 1) Reinerzhou repro: </tool_call>\n\nX with stop=["\n\n"], suspending after 1st or 2nd newline.
    if suspend_after == 1:
        seg0, seg1 = call + nl, nl + x_tok
        expected_spans = [[0, len(call) + 1], [1, 1]]
    else:
        seg0, seg1 = call + nl + nl, x_tok
        expected_spans = [[0, len(expected_ids)]]
    out_ids, out_lps, last, handle = asyncio.run(run_case(['\n\n'], seg0, seg1))
    assert out_ids == expected_ids
    assert len(out_lps) == len(expected_ids)
    assert last.finish_reason == 'stop'
    assert last.stop_sequence == '\n\n'
    assert last.generate_token_len == len(expected_ids)
    assert last.weight_version_spans == expected_spans
    if suspend_after == 2:
        # New policy segment accepted 0 tokens: its R3 key must be discarded rather than kept as 0-row.
        assert last.routed_experts == 'k-seg0'
        assert 'k-seg1' in handle.discarded

    # 2) Same suspension, but resumed segment starts a second <tool_call>: must NOT trigger stop=["\n\n"].
    seg0_tool = call + (nl if suspend_after == 1 else nl + nl)
    seg1_tool = (nl + call) if suspend_after == 1 else call
    tool_ids, tool_lps, tool_last, _ = asyncio.run(run_case(['\n\n'], seg0_tool, seg1_tool))
    assert tool_ids == call + nl + nl + call
    assert len(tool_lps) == len(tool_ids)
    assert tool_last.stop_sequence is None
    assert tool_last.finish_reason == 'tool_calls'

    # 3) Single-newline stop=["\n"] suspended after TWO newlines before X: rolls back unyielded 2nd newline.
    if suspend_after == 2 and not stream:
        s1_ids, s1_lps, s1_last, s1_handle = asyncio.run(run_case(['\n'], call + nl + nl, x_tok))
        assert s1_ids == call + nl
        assert len(s1_lps) == len(call) + 1
        assert s1_last.stop_sequence == '\n'
        assert s1_last.generate_token_len == len(call) + 1
        assert s1_last.weight_version_spans == [[0, len(call) + 1]]
        assert s1_handle.trimmed and s1_handle.trimmed[0] == ('k-seg0', len(call) + 1)
        assert 'k-seg1' in s1_handle.discarded
