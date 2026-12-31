# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from lmdeploy.messages import EngineOutput, GenerationConfig, ResponseType
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.pytorch.engine.mp_engine.base import MPEngine
from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineOutputGather
from lmdeploy.pytorch.engine.mp_engine.ray_engine import RayEngineWorker, RayMPEngine
from lmdeploy.routed_experts import encode_routed_experts
from lmdeploy.serve.anthropic.router import create_anthropic_router
from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest
from lmdeploy.serve.core.generation_config import build_generation_config
from lmdeploy.serve.core.routed_experts import validate_routed_experts_format
from lmdeploy.serve.openai.api_server import validation_exception_handler
from lmdeploy.serve.openai.chat_completions import register as register_chat
from lmdeploy.serve.openai.endpoints.generate import check_request as check_generate_request
from lmdeploy.serve.openai.endpoints.generate import register as register_generate
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage, GenerateReqInput


@pytest.mark.parametrize('fmt', ['bogus', None, 1])
def test_generation_config_rejects_invalid_routed_experts_format(fmt):
    with pytest.raises(ValueError, match='routed_experts_format'):
        GenerationConfig(routed_experts_format=fmt)


def test_chat_extra_body_format_maps_to_generation_config():
    request = ChatCompletionRequest(model='test', messages=[], input_ids=[1, 2],
                                    extra_body={'routed_experts_format': 'base64'})
    assert request.routed_experts_format == 'base64'
    assert build_generation_config(request, {}, max_new_tokens=1).routed_experts_format == 'base64'


@pytest.mark.parametrize('fmt, backend, transfer, expected', [
    ('auto', None, False, None),
    ('auto', None, True, None),
    ('base64', None, False, None),
    ('ray', None, False, 'routed_experts_format'),
    ('ray', None, True, 'routed_experts_format'),
    ('ray', 'mp', True, 'routed_experts_format'),
    ('ray', 'ray', False, 'routed_experts_format'),
    ('ray', 'ray', True, None),
])
def test_validate_routed_experts_format(fmt, backend, transfer, expected):
    config = SimpleNamespace(distributed_executor_backend=backend, enable_transfer_obj_ref=transfer)
    error = validate_routed_experts_format(config, fmt)
    if expected is None:
        assert error is None
    else:
        assert expected in error


def test_direct_engine_rejects_unsupported_ray_before_submission():
    instance = SimpleNamespace(max_input_len=32, _enable_transfer_obj_ref=False)
    iterator = EngineInstance.async_stream_infer(
        instance, 1, [1, 2],
        GenerationConfig(return_routed_experts=True, routed_experts_format='ray'))
    with pytest.raises(ValueError, match='routed_experts_format="ray"'):
        asyncio.run(anext(iterator))


def _config(backend=None, transfer=False):
    return SimpleNamespace(
        enable_return_routed_experts=True,
        enable_transfer_obj_ref=transfer,
        distributed_executor_backend=backend,
        logprobs_mode=None,
        adapters=None,
    )


class _FakeMPEngine(MPEngine):

    def __init__(self, worker_config):
        self._worker_config = worker_config
        super().__init__()

    def _collective_rpc(self, func, *args, **kwargs):
        assert func == 'get_engine_config'
        return self._worker_config


def test_mp_frontend_validation_uses_worker_engine_config():
    ray_engine = _FakeMPEngine(_config(backend='ray', transfer=True))
    context = _FakeContext(ray_engine.engine_config, _outputs('unused'))
    request = GenerateReqInput(input_ids=[1, 2], return_routed_experts=True, routed_experts_format='ray')
    assert check_generate_request(request, context) == ''

    auto_engine = _FakeMPEngine(_config(backend=None, transfer=False))
    assert validate_routed_experts_format(auto_engine.engine_config, 'auto') is None
    assert 'routed_experts_format' in validate_routed_experts_format(auto_engine.engine_config, 'ray')


class _SessionManager:

    def __init__(self):
        self.next_id = 0
        self.removed = []

    def get(self, session_id=None, create_if_not_exists=True):
        if session_id is None:
            session_id = self.next_id
            self.next_id += 1
        return SimpleNamespace(session_id=session_id, epoch=0)

    def has(self, session_id):
        return False

    def map_user_session_id(self, user_session_id):
        return user_session_id

    def remove(self, session):
        self.removed.append(session)


class _Tokenizer:

    def __init__(self):
        self.model = SimpleNamespace(model=SimpleNamespace())

    def encode(self, text, add_bos=True, **kwargs):
        return list(range(1, len(text.split()) + 1))


class _ChatTemplate:

    def messages2prompt(self, messages, **kwargs):
        return '\n'.join(f"{item['role']}:{item['content']}" for item in messages)


class _Parser:
    tool_parser_cls = None
    supports_glm_content_stop = False

    def __init__(self, request):
        self.request = request
        self.tool_parser = None
        self.reasoning_tokens = 0

    def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
        if not delta_text:
            return []
        return [(DeltaMessage(content=delta_text), False)]

    def parse_complete(self, text, token_ids=None, **kwargs):
        return text, None, None


class _FakeAsyncEngine:
    model_name = 'fake-model'
    backend = 'pytorch'
    arch = None
    _has_configured_model_name = True
    epoch = 0

    def __init__(self, config, outputs):
        self.backend_config = config
        self.session_mgr = _SessionManager()
        self.tokenizer = _Tokenizer()
        self.chat_template = _ChatTemplate()
        self.outputs = outputs
        self.gen_configs = []

    async def preprocess(self, *args, **kwargs):
        gen_config = kwargs.get('gen_config')
        self.gen_configs.append(gen_config)
        return SimpleNamespace(inputs={'input_ids': [1, 2]}, input_token_len=2, gen_config=gen_config)

    def generate(self, preprocessed, stream_response=True, **kwargs):
        async def generator():
            for output in self.outputs:
                yield output

        return generator()


class _FakeContext:

    def __init__(self, config, outputs, response_parser_cls=_Parser):
        self.async_engine = _FakeAsyncEngine(config, outputs)
        self.default_gen_config = {}
        self.response_parser_cls = response_parser_cls

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self.async_engine.session_mgr

    def create_session(self, user_session_id=None):
        session = self.session_manager.get(user_session_id)
        session.epoch = self.async_engine.epoch
        return session


def _outputs(routed_experts):
    return [
        SimpleNamespace(response='Hello ', token_ids=[101], input_token_len=2, generate_token_len=1,
                        finish_reason=None, logprobs=None, routed_experts=None, cached_tokens=0,
                        cache_block_ids=None, pd_handoff=None),
        SimpleNamespace(response='world', token_ids=[102], input_token_len=2, generate_token_len=2,
                        finish_reason='stop', logprobs=None, routed_experts=routed_experts,
                        cached_tokens=0, cache_block_ids=None, pd_handoff=None),
    ]


def _payload(api, fmt, stream):
    payload = dict(stream=stream, return_routed_experts=True, routed_experts_format=fmt)
    if api == 'generate':
        payload.update(input_ids=[1, 2], max_tokens=4)
    else:
        payload.update(model='fake-model', max_tokens=4, messages=[{'role': 'user', 'content': 'hi'}])
    return payload


def _make_app(api, context):
    app = FastAPI()
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    if api == 'generate':
        register_generate(app, context)
    elif api == 'chat':
        register_chat(app, context)
    else:
        app.include_router(create_anthropic_router(context))
    return app


def _post(api, context, payload):
    app = _make_app(api, context)
    headers = {'anthropic-version': '2023-06-01'} if api == 'anthropic' else {}
    path = {'generate': '/generate', 'chat': '/v1/chat/completions', 'anthropic': '/v1/messages'}[api]
    with TestClient(app) as client:
        return client.post(path, json=payload, headers=headers)


def _sse_payloads(text):
    payloads = []
    for line in text.splitlines():
        if line.startswith('data: '):
            data = line[6:]
            if data != '[DONE]':
                payloads.append(json.loads(data))
    return payloads


def _routed_experts_from_response(api, response, stream):
    if not stream:
        data = response.json()
        if api == 'generate':
            return data['meta_info'].get('routed_experts')
        if api == 'chat':
            return data['choices'][0].get('routed_experts')
        return data.get('routed_experts')

    events = _sse_payloads(response.text)
    if api == 'generate':
        parts = [event['meta_info'] for event in events]
    elif api == 'chat':
        parts = [choice for event in events for choice in event['choices']]
    else:
        parts = events
    final, = [part for part in parts if part.get('routed_experts') is not None]
    assert final.get('finish_reason') or final.get('type') == 'message_delta'
    return final['routed_experts']


@pytest.mark.parametrize('api', ['generate', 'chat', 'anthropic'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('fmt', ['auto', 'ray', 'base64'])
def test_http_final_response(api, stream, fmt):
    routes = np.arange(24, dtype=np.uint16).reshape(6, 2, 2)[::2]
    config = _config() if fmt == 'auto' else _config(backend='ray', transfer=True)
    context = _FakeContext(config, _outputs('ray-key' if fmt == 'ray' else routes))
    payload = _payload(api, fmt, stream)
    if fmt == 'auto':
        del payload['routed_experts_format']
    response = _post(api, context, payload)
    assert response.status_code == 200, response.text
    assert context.async_engine.gen_configs[0].routed_experts_format == fmt
    expected = {'auto': routes.tolist(), 'ray': 'ray-key', 'base64': encode_routed_experts(routes)}
    assert _routed_experts_from_response(api, response, stream) == expected[fmt]


@pytest.mark.parametrize('api', ['generate', 'chat', 'anthropic'])
@pytest.mark.parametrize('fmt', ['ray', 'bogus', None, 1])
def test_http_rejects_unsupported_format_before_generation(api, fmt):
    context = _FakeContext(_config(backend=None, transfer=True), _outputs('unused'))
    response = _post(api, context, _payload(api, fmt, stream=False))
    assert response.status_code == 400
    body = response.json()
    assert 'routed_experts_format' in (body['error']['message'] if api == 'anthropic' else body['message'])
    assert context.async_engine.gen_configs == []


class _StopTokenizer:

    def __init__(self):
        self.model = SimpleNamespace(model=SimpleNamespace())

    def encode(self, text, add_bos=True, **kwargs):
        return {'answer 6': [1, 6]}[text]

    def decode(self, ids, **kwargs):
        return ''.join({1: 'answer ', 6: '6'}[token] for token in ids)

    def detokenize_incrementally(self, ids, state, **kwargs):
        text = self.decode(ids[state.ids_offset:])
        state.ids_offset = len(ids)
        return text, state


class _ContentStopParser(_Parser):
    supports_glm_content_stop = True
    preview_stop_text = None


@pytest.mark.parametrize('stream', [False, True])
def test_http_base64_text_stop_trims_ndarray_before_encoding(stream, monkeypatch):
    from lmdeploy.serve.core.async_engine import metrics_processor

    monkeypatch.setattr(metrics_processor, 'queue_update', lambda item: None)
    routes = np.arange(14, dtype=np.uint16).reshape(7, 2, 1)
    original = routes.copy()
    cancel = AsyncMock()

    @asynccontextmanager
    async def request_handle():
        yield SimpleNamespace(async_cancel=cancel)

    @asynccontextmanager
    async def safe_run(*args, **kwargs):
        async def generator():
            yield EngineOutput(ResponseType.SUCCESS, [1, 6, 1],
                               logprobs=[{1: -0.1}, {6: -0.1}, {1: -0.1}])
            yield EngineOutput(ResponseType.FINISH, [], routed_experts=routes)

        yield generator()

    context = _FakeContext(_config(), [], response_parser_cls=_ContentStopParser)
    tokenizer = _StopTokenizer()
    context.async_engine.tokenizer = tokenizer
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.tokenizer = tokenizer
    engine.num_spec_token = 0
    engine.session_mgr = context.session_manager
    engine.request_logger = SimpleNamespace(log_response=lambda *args, **kwargs: None)
    engine.safe_run = safe_run
    engine.backend = 'pytorch'
    engine.epoch = 0

    async def preprocess(messages, session, gen_config, **kwargs):
        context.async_engine.gen_configs.append(gen_config)
        session.epoch = None
        session.request_handle = request_handle
        return PreprocessedRequest(session=session, inputs={'input_ids': [0, 0]}, input_token_len=2,
                                   gen_config=gen_config, adapter_name=None)

    context.async_engine.preprocess = preprocess
    context.async_engine.generate = engine.generate
    payload = dict(stream=stream, return_routed_experts=True, routed_experts_format='base64',
                   model='fake-model', max_tokens=4, messages=[{'role': 'user', 'content': 'hi'}],
                   stop=['answer 6'])
    response = _post('chat', context, payload)
    assert response.status_code == 200, response.text
    expected = encode_routed_experts(routes[:3])
    assert _routed_experts_from_response('chat', response, stream) == expected
    assert context.async_engine.gen_configs[0].routed_experts_format == 'base64'
    cancel.assert_awaited_once()
    np.testing.assert_array_equal(routes, original)


class _LocalRayMPEngine(RayMPEngine):

    def __init__(self, worker):
        self.worker = worker

    async def _collective_rpc_async(self, func, *args, **kwargs):
        return await getattr(self.worker, func)(*args, **kwargs)


def test_ray_mp_stream_forwards_format_and_preserves_final_ndarray():
    routes = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
    seen = []

    async def stream(session_id, input_ids, gen_config=None, notify_add_msg_func=None):
        seen.append(gen_config.routed_experts_format)
        notify_add_msg_func()
        yield EngineOutput(ResponseType.SUCCESS, [1])
        yield EngineOutput(ResponseType.FINISH, [2], routed_experts=routes)

    worker = RayEngineWorker.__new__(RayEngineWorker)
    worker._stream_id = 0
    worker._stream_aiter = {}
    worker._stream_task = {}
    worker._engine_output_gather = EngineOutputGather()
    worker.instance_async_stream_infer = stream
    engine = _LocalRayMPEngine(worker)
    config = GenerationConfig(return_routed_experts=True, routed_experts_format='base64')

    async def run():
        return [
            output async for output in engine._collective_rpc_streaming_async(
                'instance_async_stream_infer', asyncio.Event(), 7, [1, 2], gen_config=config)
        ]

    outputs = asyncio.run(run())
    assert seen == ['base64']
    assert outputs[-1].status == ResponseType.FINISH
    np.testing.assert_array_equal(outputs[-1].routed_experts, routes)
