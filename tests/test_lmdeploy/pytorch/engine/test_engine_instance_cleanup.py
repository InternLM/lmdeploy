import asyncio

import numpy as np
import pytest

from lmdeploy.messages import GenerationConfig, ResponseType
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.pytorch.engine.mp_engine.base import MPEngineInstance, SessionState
from lmdeploy.pytorch.engine.request import RequestType, Response


class _FakeReqSender:
    def __init__(self, responses, send_async_responses=None):
        self.responses = list(responses)
        self.send_async_responses = {req_type: list(resps) for req_type, resps in (send_async_responses or {}).items()}
        self.sent_async = []
        self.sender_id = 0

    def send_async(self, req_type, data):
        self.sent_async.append((req_type, data))
        resps = self.send_async_responses.get(req_type)
        if resps:
            return resps.pop(0)
        return _response(ResponseType.SUCCESS)

    async def async_send(self, req_type, data):
        return self.send_async(req_type, data)

    async def async_recv(self, resp, wait_main=True):
        return self.responses.pop(0)


class _FakeReqManager:
    def __init__(self):
        self.senders = {0: object()}


class _FakeEngine:
    max_session_len = 1024
    vocab_size = 1000

    class _Config:
        enable_transfer_obj_ref = False
        distributed_executor_backend = None

    engine_config = _Config()

    def __init__(self):
        self.req_manager = _FakeReqManager()


def _response(resp_type, data=None, is_done=False):
    return Response(resp_type, 0, asyncio.Event(), data=data, is_done=is_done)


async def _consume(generator):
    outputs = []
    async for item in generator:
        outputs.append(item)
    return outputs


@pytest.mark.parametrize('role,bi,retain,reject', [
    (EngineRole.Hybrid, True, True, True), (EngineRole.Hybrid, True, False, False),
    (EngineRole.Hybrid, False, True, False), (EngineRole.Prefill, True, True, False),
    (EngineRole.Decode, True, True, False),
])
def test_bi_retention_admission_precedes_session_creation(monkeypatch, role, bi, retain, reject):
    engine = _FakeEngine()
    monkeypatch.setattr(engine.engine_config, 'role', role, raising=False)
    monkeypatch.setattr(engine.engine_config, 'enable_batch_invariant', bi, raising=False)
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = engine
    instance.req_sender = _FakeReqSender([_response(ResponseType.FINISH, data={'token_ids': np.array([1])})])
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False
    config = GenerationConfig(preserve_cache=retain)
    outputs = asyncio.run(_consume(instance.async_stream_infer(7, [1, 2], gen_config=config)))
    if reject:
        assert [out.status for out in outputs] == [ResponseType.NOT_SUPPORTED]
        assert instance.req_sender.sent_async == []
    else:
        assert outputs[-1].status == ResponseType.FINISH
        msg = next(data for typ, data in instance.req_sender.sent_async if typ == RequestType.ADD_MESSAGE)
        assert msg['preserve_cache'] is retain


def test_engine_instance_ends_session_after_finish():
    req_sender = _FakeReqSender(
        [
            _response(ResponseType.FINISH, data={'token_ids': np.array([10, 11])}),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False

    outputs = asyncio.run(_consume(instance.async_stream_infer(7, [1, 2])))

    assert outputs[-1].status == ResponseType.FINISH
    assert (RequestType.END_SESSION, {'session_id': 7}) in req_sender.sent_async


def test_engine_instance_forwards_finish_logprob_carrier():
    carrier = [([0.0, -1.0], [11, 12]), ([-2.0, -3.0], [13, 14])]
    req_sender = _FakeReqSender(
        [
            _response(
                ResponseType.FINISH,
                data={
                    'token_ids': np.array([], dtype=np.int64),
                    'logprobs': carrier,
                },
            ),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False

    outputs = asyncio.run(_consume(instance.async_stream_infer(17, [1, 2])))

    assert outputs[-1].status == ResponseType.FINISH
    assert outputs[-1].token_ids == []
    assert outputs[-1].logprobs == carrier


def test_engine_instance_ends_session_when_generator_is_closed():
    req_sender = _FakeReqSender(
        [
            _response(ResponseType.SUCCESS, data={'token_ids': np.array([10])}),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False

    async def _run():
        gen = instance.async_stream_infer(8, [1, 2])
        first = await gen.__anext__()
        await gen.aclose()
        return first

    first = asyncio.run(_run())

    assert first.status == ResponseType.SUCCESS
    assert (RequestType.END_SESSION, {'session_id': 8}) in req_sender.sent_async


def test_engine_instance_input_length_error_does_not_touch_backend_session():
    req_sender = _FakeReqSender([])
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1
    instance._enable_transfer_obj_ref = False

    outputs = asyncio.run(_consume(instance.async_stream_infer(8, [1, 2])))

    assert outputs[-1].status == ResponseType.INPUT_LENGTH_ERROR
    assert RequestType.ADD_SESSION not in [req_type for req_type, _ in req_sender.sent_async]
    assert RequestType.END_SESSION not in [req_type for req_type, _ in req_sender.sent_async]


@pytest.mark.parametrize('candidate_ids', [[1000], [1001], [0, 1000]])
def test_engine_instance_rejects_candidate_ids_before_submitting_requests(candidate_ids):
    req_sender = _FakeReqSender(
        [
            _response(ResponseType.FINISH, data={'token_ids': np.array([], dtype=np.int64)}),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False
    config = GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=0, logprob_extra_token_ids=candidate_ids)

    with pytest.raises(ValueError, match=r'logprob_extra_token_ids must be in \[0, 1000\)'):
        asyncio.run(_consume(instance.async_stream_infer(8, [1, 2], gen_config=config)))

    assert req_sender.sent_async == []
    # A rejected request must leave the same instance usable for a valid one.
    config.logprob_extra_token_ids = [0, 999]
    outputs = asyncio.run(_consume(instance.async_stream_infer(8, [1, 2], gen_config=config)))
    assert outputs[-1].status == ResponseType.FINISH


@pytest.mark.parametrize('candidate_ids', [[], [0, 999], [999, 999]])
def test_engine_instance_forwards_valid_candidate_ids(candidate_ids):
    req_sender = _FakeReqSender(
        [
            _response(ResponseType.FINISH, data={'token_ids': np.array([], dtype=np.int64)}),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False
    config = GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=0, logprob_extra_token_ids=candidate_ids)

    outputs = asyncio.run(_consume(instance.async_stream_infer(8, [1, 2], gen_config=config)))

    assert outputs[-1].status == ResponseType.FINISH
    message = next(data for req_type, data in req_sender.sent_async if req_type == RequestType.ADD_MESSAGE)
    assert message['sampling_param'].logprob_extra_token_ids == tuple(candidate_ids)


def test_engine_instance_rejected_add_session_does_not_end_session():
    req_sender = _FakeReqSender(
        [_response(ResponseType.CANCEL)],
        send_async_responses={
            RequestType.ADD_SESSION: [_response(ResponseType.CANCEL, is_done=True)],
        },
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = req_sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = False

    outputs = asyncio.run(_consume(instance.async_stream_infer(10, [1, 2])))

    assert outputs[-1].status == ResponseType.CANCEL
    assert RequestType.ADD_SESSION in [req_type for req_type, _ in req_sender.sent_async]
    assert RequestType.END_SESSION not in [req_type for req_type, _ in req_sender.sent_async]


class _FakeMPEngine:
    def __init__(self, pending_cancel_sessions=None):
        self.session_states = {9: SessionState()}
        self.pending_cancel_sessions = set(pending_cancel_sessions or [])

    async def _collective_rpc_streaming_async(self, func, init_done, *args, **kwargs):
        self.pending_cancel_sessions.add(kwargs['session_id'])
        init_done.set()
        yield 'done'


def test_mp_engine_instance_clears_local_session_state_after_stream():
    engine = _FakeMPEngine()
    instance = MPEngineInstance(engine)

    outputs = asyncio.run(_consume(instance.async_stream_infer(9, input_ids=[1])))

    assert outputs == ['done']
    assert 9 not in engine.session_states
    assert 9 not in engine.pending_cancel_sessions


def test_mp_engine_instance_pre_stream_cancel_clears_local_session_state():
    engine = _FakeMPEngine(pending_cancel_sessions={9})
    instance = MPEngineInstance(engine)

    outputs = asyncio.run(_consume(instance.async_stream_infer(9, input_ids=[1])))

    assert len(outputs) == 1
    assert outputs[-1].status == ResponseType.CANCEL
    assert 9 not in engine.session_states
    assert 9 not in engine.pending_cancel_sessions


@pytest.mark.parametrize('streamed', [False, True])
@pytest.mark.parametrize(
    'include_stop,ignore_eos,terminal,resp_type,expected',
    [
        (False, False, 9, ResponseType.FINISH, 2),
        (True, False, 9, ResponseType.FINISH, 3),
        (False, True, 9, ResponseType.FINISH, 3),
        (False, False, 11, ResponseType.FINISH, 3),
        (False, False, 9, ResponseType.CANCEL, 3),
    ],
)
@pytest.mark.parametrize('transfer', [False, True])
def test_r3_reference_payload_excludes_only_hidden_terminal_stop(
    monkeypatch, streamed, include_stop, ignore_eos, terminal, resp_type, expected, transfer
):
    from types import SimpleNamespace

    import ray

    import lmdeploy.pytorch.engine.engine_instance as module

    routes = np.arange(12, dtype=np.uint16).reshape(3, 2, 2)
    stored = []

    def put(array):
        stored.append(array.copy())
        return 'a' * 56

    monkeypatch.setattr(ray, 'get', lambda ref: ref)
    monkeypatch.setattr(module, '_SHARED_STORE', SimpleNamespace(put=SimpleNamespace(remote=put)))
    responses = []
    if streamed:
        responses.append(_response(ResponseType.SUCCESS, data={'token_ids': np.array([10])}))
    responses.append(_response(resp_type, data={'token_ids': np.array([10, terminal]), 'routed_experts': routes}))
    sender = _FakeReqSender(responses)
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = transfer
    config = GenerationConfig(
        max_new_tokens=2, stop_token_ids=[9], ignore_eos=ignore_eos, include_stop_str_in_output=include_stop
    )
    outputs = asyncio.run(_consume(instance.async_stream_infer(77, [1, 2], gen_config=config)))
    if transfer:
        assert outputs[-1].routed_experts == 'a' * 56 and len(stored) == 1
        assert np.array_equal(stored[0], routes[:expected])
    else:
        # Inline payload remains full: AsyncEngine owns its existing final trimming.
        assert not stored and np.array_equal(outputs[-1].routed_experts, routes)
    assert np.array_equal(routes, np.arange(12, dtype=np.uint16).reshape(3, 2, 2))
    assert (RequestType.END_SESSION, {'session_id': 77}) in sender.sent_async


@pytest.mark.parametrize('include_stop', [False, True])
@pytest.mark.parametrize('transfer', [False, True])
def test_r3_hidden_eos_contract_through_instance_and_async_engine(monkeypatch, include_stop, transfer):
    import importlib.util
    from contextlib import asynccontextmanager
    from pathlib import Path
    from types import SimpleNamespace

    import ray

    import lmdeploy.pytorch.engine.engine_instance as module
    from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest

    fixture_path = Path(__file__).resolve().parents[4] / 'tests/test_lmdeploy/serve/core/test_stop_sequence.py'
    spec = importlib.util.spec_from_file_location('r3_stop_fixture', fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    routes = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
    stored = {}

    def put(array):
        stored['a' * 56] = array.copy()
        return 'a' * 56

    monkeypatch.setattr(ray, 'get', lambda ref: ref)
    trim_calls = []
    async def truncate(key, num_rows):
        trim_calls.append((key, num_rows))
        stored[key] = stored[key][:num_rows].copy()
        return key
    monkeypatch.setattr(module, '_SHARED_STORE', SimpleNamespace(
        put=SimpleNamespace(remote=put), truncate=SimpleNamespace(remote=truncate)))
    sender = _FakeReqSender(
        [
            _response(ResponseType.SUCCESS, data={'token_ids': np.array([1])}),
            _response(ResponseType.FINISH, data={'token_ids': np.array([1, 9]), 'routed_experts': routes}),
        ]
    )
    instance = EngineInstance.__new__(EngineInstance)
    instance.engine = _FakeEngine()
    instance.req_sender = sender
    instance.max_input_len = 1024
    instance._enable_transfer_obj_ref = transfer
    config = GenerationConfig(max_new_tokens=2, stop_token_ids=[9], include_stop_str_in_output=include_stop)

    @asynccontextmanager
    async def handle():
        yield SimpleNamespace(trim_routed_experts=EngineInstance.trim_routed_experts)

    @asynccontextmanager
    async def safe_run(*args, **kwargs):
        yield instance.async_stream_infer(88, [0], gen_config=config)

    session = SimpleNamespace(session_id=88, epoch=None, request_handle=handle)
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.session_mgr = SimpleNamespace(remove=lambda session: None)
    engine.tokenizer = fixture.Tokenizer()
    engine.num_spec_token = 0
    engine.safe_run = safe_run
    engine.request_logger = SimpleNamespace(log_response=lambda *args: None)
    pre = PreprocessedRequest(
        session=session, inputs={'input_ids': [0]}, input_token_len=1, gen_config=config, adapter_name=None
    )
    chunks = asyncio.run(_consume(engine.generate(pre)))
    value = chunks[-1].routed_experts
    actual = stored[value] if isinstance(value, str) else value
    output_ids = [token for chunk in chunks for token in (chunk.token_ids or [])]
    assert output_ids == ([1, 9] if include_stop else [1])
    assert len(actual) == len(output_ids)
    assert np.array_equal(actual, routes[: len(output_ids)])

    assert trim_calls == ([('a' * 56, len(output_ids))] if transfer and not include_stop else [])
