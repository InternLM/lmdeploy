# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lmdeploy.serve.anthropic.protocol import CountTokensRequest, MessagesRequest
from lmdeploy.serve.anthropic.router import create_anthropic_router
from lmdeploy.serve.anthropic.streaming import stream_messages_response
from lmdeploy.serve.core.chat_runner import ChatStreamChunk
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.openai.api_server import validation_exception_handler
from lmdeploy.serve.openai.protocol import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionCall,
    ToolCall,
)
from lmdeploy.serve.parsers.gpt_oss_response_parser import GptOssResponseParser
from lmdeploy.serve.parsers.reasoning_parser import ReasoningParserManager
from lmdeploy.serve.parsers.response_parser import BaseResponseParser
from lmdeploy.serve.parsers.tool_parser.interns2preview_tool_parser import InternS2PreviewToolParser
from lmdeploy.serve.parsers.tool_parser.qwen3_tool_parser import Qwen3ToolParser
from lmdeploy.serve.parsers.tool_parser.qwen3coder_tool_parser import Qwen3CoderToolParser
from lmdeploy.serve.processors import MultimodalProcessor
from lmdeploy.serve.utils.server_utils import protocol_error_response

ANTHROPIC_HEADERS = {'anthropic-version': '2023-06-01'}
DEFAULT_MESSAGES = [{'role': 'user', 'content': 'Hi there'}]
SEARCH_TOOL = {
    'name': 'search',
    'description': 'demo',
    'input_schema': {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string'
            }
        },
        'required': ['query'],
    },
}


class _FakeSession:

    def __init__(self, session_id: int):
        self.session_id = session_id
        self.aborted = False

    async def async_abort(self):
        self.aborted = True


class _FakeSessionManager:

    def __init__(self):
        self.next_session_id = 0
        self.removed = []

    def get(self):
        session = _FakeSession(self.next_session_id)
        self.next_session_id += 1
        return session

    def remove(self, session):
        self.removed.append(session)


class _FakeTokenizer:

    def encode(self, text: str, add_bos: bool = True, **kwargs):
        tokens = text.split()
        if add_bos:
            return [0] + list(range(1, len(tokens) + 1))
        return list(range(len(tokens)))


class _FakeChatTemplate:

    def messages2prompt(self, messages, **kwargs):
        parts = [f"{item['role']}:{item['content']}" for item in messages]
        return '\n'.join(parts)


class _SystemFirstChatTemplate(_FakeChatTemplate):

    def messages2prompt(self, messages, **kwargs):
        for index, message in enumerate(messages):
            if message['role'] == 'system' and index != 0:
                raise ValueError('System message must be at the beginning.')
        parts = [f"{item['role']}:{item['content']}" for item in messages]
        return '\n'.join(parts)


class _ThinkingChatTemplate(_FakeChatTemplate):
    """Renders a suffix per ``enable_thinking``, like Qwen-style templates that
    open or close the ``<think>`` block of the assistant turn.

    The template default (no kwarg) keeps thinking on; disabling adds one
    extra token, mirroring the closed ``</think>`` prefix.
    """

    def messages2prompt(self, messages, **kwargs):
        prompt = super().messages2prompt(messages)
        enable_thinking = kwargs.get('enable_thinking')
        if enable_thinking is None:
            return f'{prompt} <think>'
        if enable_thinking:
            return f'{prompt} <think>'
        return f'{prompt} <think> </think>'


class _FakeEngine:

    arch = None
    _has_configured_model_name = True

    def __init__(
            self,
            *,
            logprobs_mode='raw_logprobs',
            enable_return_routed_experts: bool = True,
            chat_template=None,
    ):
        self.model_name = 'fake-model'
        self.backend_config = SimpleNamespace(adapters=['adapter-model'],
                                             logprobs_mode=logprobs_mode,
                                             enable_return_routed_experts=enable_return_routed_experts)
        self.tokenizer = _FakeTokenizer()
        self.chat_template = chat_template or _FakeChatTemplate()
        self.preprocess_calls = []
        self.generate_calls = []

    async def preprocess(self, *args, **kwargs):
        self.preprocess_calls.append((args, kwargs))
        input_ids = kwargs.get('input_ids')
        resolved_ids = list(input_ids) if input_ids is not None else list(range(8))
        return SimpleNamespace(args=args, kwargs=kwargs, inputs={'input_ids': resolved_ids})

    def generate(self, request, **kwargs):
        self.generate_calls.append((request, kwargs))

        async def _gen():
            yield SimpleNamespace(
                response='Hello ',
                token_ids=[101],
                input_token_len=8,
                generate_token_len=1,
                finish_reason=None,
                cached_tokens=0,
                cache_block_ids=None,
                pd_handoff=None,
                routed_experts=[[[1, 2, 3]]],
                logprobs=[{101: -0.5, 102: -1.2}],
            )
            yield SimpleNamespace(
                response='world!',
                token_ids=[102],
                input_token_len=8,
                generate_token_len=2,
                finish_reason='stop',
                cached_tokens=0,
                cache_block_ids=None,
                pd_handoff=None,
                routed_experts=[[[1, 2, 3]]],
                logprobs=[{102: -0.3, 103: -2.1}],
            )

        return _gen()


class _BasicParser:
    tool_parser_cls = None

    def __init__(self, request):
        self.request = request
        self.tool_parser = None
        self.reasoning_tokens = None

    def stream_chunk(self, delta_text: str, delta_token_ids: list[int], **kwargs):
        return [(DeltaMessage(role='assistant', content=delta_text), False)]

    def parse_complete(self, text: str, token_ids: list[int] | None = None, **kwargs):
        return text, None, None

class _FakeServerContext:
    def __init__(
            self,
            *,
            response_parser_cls=_BasicParser,
            logprobs_mode='raw_logprobs',
            enable_return_routed_experts: bool = True,
            chat_template=None,
    ):
        self.session_mgr = _FakeSessionManager()
        self.async_engine = _FakeEngine(
            logprobs_mode=logprobs_mode,
            enable_return_routed_experts=enable_return_routed_experts,
            chat_template=chat_template,
        )
        self.async_engine.session_mgr = self.session_mgr
        self.default_gen_config = {}
        self.response_parser_cls = response_parser_cls

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self.async_engine.session_mgr

    def create_session(self, _session_id: int | None = None):
        return self.session_mgr.get()

class _FakeRawRequest:

    def __init__(self, headers, body=None):
        self.headers = headers
        self.body = body or {}

    async def json(self):
        return self.body

    async def is_disconnected(self):
        return False


class _TestResponse:

    def __init__(self, status_code: int, payload=None, body: str = ''):
        self.status_code = status_code
        self._payload = jsonable_encoder(payload)
        self._body = body

    def json(self):
        return self._payload

    def iter_lines(self):
        return self._body.splitlines()


class _StreamContext:

    def __init__(self, response: _TestResponse):
        self.response = response

    def __enter__(self):
        return self.response

    def __exit__(self, *args):
        return False


class _AnthropicTestClient:

    def __init__(self, server_context):
        router = create_anthropic_router(server_context)
        self._routes = {route.path: route.endpoint for route in router.routes}

    def post(self, path: str, *, headers, json):
        return asyncio.run(self._post(path, headers=headers, json=json))

    def stream(self, method: str, path: str, *, headers, json):
        assert method == 'POST'
        return _StreamContext(self.post(path, headers=headers, json=json))

    def get(self, path: str):
        return asyncio.run(self._get(path))

    async def _post(self, path: str, *, headers, json):
        path = path.split('?', 1)[0]
        endpoint = self._routes[path]
        request_cls = CountTokensRequest if path == '/v1/messages/count_tokens' else MessagesRequest
        try:
            request = request_cls(**json)
        except ValidationError as exc:
            result = _validation_error_response(path, exc)
            return await self._response_from_result(result)
        result = await endpoint(request, _FakeRawRequest(headers, json))
        return await self._response_from_result(result)

    async def _get(self, path: str):
        endpoint = self._routes[path.split('?', 1)[0]]
        return await self._response_from_result(await endpoint())

    async def _response_from_result(self, result):
        if isinstance(result, JSONResponse):
            return _TestResponse(result.status_code, json.loads(result.body))
        if isinstance(result, StreamingResponse):
            chunks = []
            async for chunk in result.body_iterator:
                if isinstance(chunk, bytes):
                    chunk = chunk.decode()
                chunks.append(chunk)
            return _TestResponse(result.status_code, body=''.join(chunks))
        return _TestResponse(200, result)


class _ToolAndReasoningParser:
    tool_parser_cls = object

    def __init__(self, request):
        self.request = request
        self.tool_parser = object()
        self.reasoning_tokens = None

    def stream_chunk(self, delta_text: str, delta_token_ids: list[int], **kwargs):
        if delta_text.startswith('Hello'):
            return [(DeltaMessage(role='assistant',
                                  reasoning_content='internal reasoning',
                                  content='visible text'), False)]
        if delta_text.startswith('world'):
            return [(
                DeltaMessage(
                    role='assistant',
                    tool_calls=[
                        DeltaToolCall(
                            index=0,
                            id='toolu_123',
                            function=DeltaFunctionCall(
                                name='search',
                                arguments='{"query":"lmdeploy"}',
                            ),
                        )
                    ],
                ),
                True,
            )]
        return []

    def parse_complete(self, text: str, token_ids: list[int] | None = None, **kwargs):
        return (
            'visible text',
            [
                ToolCall(
                    id='toolu_123',
                    function=FunctionCall(
                        name='search',
                        arguments='{"query":"lmdeploy"}',
                    ),
                )
            ],
            'internal reasoning',
        )

def _make_client(response_parser_cls=_BasicParser,
                 *,
                 server_context=None,
                 logprobs_mode='raw_logprobs',
                 return_context=False):
    context = server_context or _FakeServerContext(response_parser_cls=response_parser_cls,
                                                  logprobs_mode=logprobs_mode)
    client = _AnthropicTestClient(context)
    if return_context:
        return client, context
    return client


def _messages_payload(**overrides):
    payload = {
        'model': 'fake-model',
        'max_tokens': 16,
        'messages': DEFAULT_MESSAGES,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('raw_input', [False, True])
def test_messages_forward_media_processing_kwargs(stream, raw_input):
    client, context = _make_client(return_context=True)
    mm_kwargs = {'image': {'min_image_tokens': 64, 'max_image_tokens': 64}}
    io_kwargs = {'video': {'fps': 1, 'num_frames': 2}}
    payload = _messages_payload(stream=stream, mm_processor_kwargs=mm_kwargs, media_io_kwargs=io_kwargs)
    if raw_input:
        payload.update(messages=[], input_ids=[1, 2], image_data='data:image/png;base64,AA==')
    response = client.post('/v1/messages', headers=ANTHROPIC_HEADERS, json=payload)
    assert response.status_code == 200
    _, kwargs = context.async_engine.preprocess_calls[-1]
    assert kwargs['mm_processor_kwargs'] == mm_kwargs
    assert kwargs['media_io_kwargs'] == io_kwargs


def _validation_error_response(path: str, exc: ValidationError):
    first_error = next(iter(exc.errors()), {})
    location = '.'.join(str(part) for part in first_error.get('loc', ()))
    detail = first_error.get('msg', 'Invalid request body.')
    message = f'{location}: {detail}' if location else detail
    return protocol_error_response(path, RequestError(ErrorCode.INVALID_REQUEST, message))


def test_messages_non_stream():
    client, context = _make_client(return_context=True)
    response = _post_messages(client)

    assert response.status_code == 200
    data = response.json()
    assert data['type'] == 'message'
    assert data['content'][0]['type'] == 'text'
    assert data['content'][0]['text'] == 'Hello world!'
    assert data['stop_reason'] == 'end_turn'
    assert data['usage']['input_tokens'] == 8
    assert data['usage']['output_tokens'] == 2
    assert len(context.session_mgr.removed) == 1


@pytest.mark.parametrize('stream', [False, True])
def test_http_unknown_extension_block_is_preserved_as_text(stream):
    context = _FakeServerContext()
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    block = dict(type='unsupported_probe', payload='Preserve this extension')
    payload = _messages_payload(messages=[dict(role='user', content=[block])], stream=stream)
    with TestClient(app) as client:
        response = client.post('/v1/messages', json=payload, headers=ANTHROPIC_HEADERS)

    assert response.status_code == 200, response.text
    if stream:
        assert 'event: message_stop' in response.text
    assert len(context.async_engine.preprocess_calls) == 1
    args, _ = context.async_engine.preprocess_calls[0]
    content = args[0][0]['content']
    # Anthropic deliberately accepts beta/extension blocks and renders them
    # as text. Unlike the Chat bug, their contents must not disappear.
    converted = json.loads(content)
    assert converted['type'] == block['type']
    assert converted['payload'] == block['payload']
    assert len(context.async_engine.generate_calls) == 1
    assert len(context.session_mgr.removed) == 1


@pytest.mark.parametrize(
    ('field_name', 'value'),
    [
        pytest.param('temperature', -0.1, id='temperature-below-range'),
        pytest.param('temperature', 1.1, id='temperature-above-range'),
        pytest.param('top_p', -0.1, id='top-p-below-range'),
        pytest.param('top_p', 1.1, id='top-p-above-range'),
        pytest.param('top_k', -2, id='top-k-below-minus-one'),
        pytest.param('repetition_penalty', 'invalid', id='repetition-penalty-invalid-number'),
    ],
)
def test_messages_rejects_invalid_sampling_parameter(field_name, value):
    response = _post_messages(_make_client(), **{field_name: value})

    assert response.status_code == 400
    data = response.json()
    assert data['type'] == 'error'
    assert field_name in data['error']['message']


@pytest.mark.parametrize('top_k', [-1, 0, 20])
def test_messages_normalizes_top_k_override(top_k):
    client, context = _make_client(return_context=True)
    context.default_gen_config = {'top_k': 10}
    response = _post_messages(client, top_k=top_k)

    assert response.status_code == 200
    config = context.async_engine.preprocess_calls[0][1]['gen_config']
    assert config.top_k == max(0, top_k)
    assert config.temperature == 1.0


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('raw_tokens', [False, True])
@pytest.mark.parametrize(
    ('overrides', 'defaults', 'expected'),
    [
        pytest.param({}, {}, 1.0, id='generation-default'),
        pytest.param({}, {'repetition_penalty': 1.3}, 1.3, id='server-default'),
        pytest.param({'repetition_penalty': None}, {'repetition_penalty': 1.3}, 1.3, id='null-uses-server-default'),
        pytest.param({'repetition_penalty': 0.8}, {'repetition_penalty': 1.3}, 0.8, id='encourage-repetition'),
        pytest.param({'repetition_penalty': 1.0}, {'repetition_penalty': 1.3}, 1.0, id='disable-server-penalty'),
        pytest.param({'repetition_penalty': 2.01}, {'repetition_penalty': 1.3}, 2.01, id='above-two'),
    ],
)
def test_http_messages_repetition_penalty_reaches_engine(stream, raw_tokens, overrides, defaults, expected):
    context = _FakeServerContext()
    context.default_gen_config = defaults
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    payload = _messages_payload(stream=stream, **overrides)
    if raw_tokens:
        payload.update(messages=[], input_ids=[1, 2, 3])

    with TestClient(app) as client:
        response = client.post('/v1/messages', json=payload, headers=ANTHROPIC_HEADERS)

    assert response.status_code == 200, response.text
    if stream:
        assert 'event: message_stop' in response.text
    else:
        assert response.json()['stop_reason'] == 'end_turn'
    assert len(context.async_engine.preprocess_calls) == 1
    config = context.async_engine.preprocess_calls[0][1]['gen_config']
    assert config.repetition_penalty == expected
    assert len(context.async_engine.generate_calls) == 1


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('raw_tokens', [False, True])
@pytest.mark.parametrize(
    'repetition_penalty',
    [
        pytest.param(0, id='zero'),
        pytest.param(-0.5, id='negative'),
        pytest.param('NaN', id='nan-string'),
        pytest.param('Infinity', id='infinity-string'),
        pytest.param('-Infinity', id='negative-infinity-string'),
        pytest.param('1e309', id='overflow-string'),
        pytest.param(float('nan'), id='nan'),
        pytest.param(float('inf'), id='infinity'),
        pytest.param(float('-inf'), id='negative-infinity'),
    ],
)
def test_http_messages_rejects_invalid_repetition_penalty(stream, raw_tokens, repetition_penalty):
    context = _FakeServerContext()
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    payload = _messages_payload(stream=stream, repetition_penalty=repetition_penalty)
    if raw_tokens:
        payload.update(messages=[], input_ids=[1, 2, 3])

    with TestClient(app) as client:
        # Send non-finite literals through the server's JSON parser as well as strings.
        response = client.post('/v1/messages', content=json.dumps(payload),
                               headers={**ANTHROPIC_HEADERS, 'content-type': 'application/json'})

    assert response.status_code == 400, response.text
    data = response.json()
    assert data['type'] == 'error'
    assert data['error']['type'] == 'invalid_request_error'
    assert 'repetition_penalty' in data['error']['message']
    assert context.async_engine.preprocess_calls == []
    assert context.async_engine.generate_calls == []
    assert context.session_mgr.next_session_id == 0


def test_messages_count_tokens_counts_declared_tools(hf_media_template):
    # A real chat template renders the whole tool schema into the prompt, so a
    # count that ignores `tools` is not the count the same request produces.
    # The template is also what rejects protocol objects, so the schemas have
    # to reach it dumped, exactly as the generation path dumps them.
    client = _make_client(server_context=_FakeServerContext(chat_template=hf_media_template('qwen3_vl')))
    described = {**SEARCH_TOOL, 'description': 'Search the public web and return ranked result snippets.'}
    two_parameters = {
        **SEARCH_TOOL,
        'input_schema': {
            'type': 'object',
            'properties': {
                'query': {
                    'type': 'string'
                },
                'limit': {
                    'type': 'integer'
                },
            },
            'required': ['query'],
        },
    }

    without_tools = _post_count_tokens(client)
    with_tools = _post_count_tokens(client, tools=[SEARCH_TOOL])
    with_description = _post_count_tokens(client, tools=[described])
    with_parameter = _post_count_tokens(client, tools=[two_parameters])

    for response in (without_tools, with_tools, with_description, with_parameter):
        assert response.status_code == 200
    declared = with_tools.json()['input_tokens']
    assert declared > without_tools.json()['input_tokens']
    # Descriptions and parameter schemas reach the prompt, not just names.
    assert with_description.json()['input_tokens'] > declared
    assert with_parameter.json()['input_tokens'] > declared


@pytest.mark.skipif(GptOssResponseParser is None, reason='openai_harmony is not installed')
def test_messages_count_tokens_renders_gpt_oss_tool_wrappers(hf_media_template):
    # Templates disagree on the tool shape: GPT-OSS reads `tool.function`, so
    # the dumped function schema every other template expects raises
    # UndefinedError and turns a valid request into HTTP 500 (PR review).
    # Counting has to render tools the way this model's generation path does.
    template = hf_media_template('gpt_oss')
    context = _FakeServerContext(chat_template=template, response_parser_cls=GptOssResponseParser)
    client = _make_client(server_context=context)

    without_tools = _post_count_tokens(client)
    with_tools = _post_count_tokens(client, tools=[SEARCH_TOOL])

    assert without_tools.status_code == 200
    assert with_tools.status_code == 200, with_tools.text

    # the wrapper shape GPT-OSS generation renders, spelled out here so the
    # assertion does not lean on the code under test
    wrapped = [{
        'type': 'function',
        'function': {
            'name': SEARCH_TOOL['name'],
            'description': SEARCH_TOOL['description'],
            'parameters': SEARCH_TOOL['input_schema'],
        },
    }]
    expected_prompt = template.messages2prompt(DEFAULT_MESSAGES, tools=wrapped)
    expected = len(context.async_engine.tokenizer.encode(expected_prompt, add_bos=True))
    assert with_tools.json()['input_tokens'] == expected
    assert expected > without_tools.json()['input_tokens']


def test_messages_count_tokens_combines_tools_and_thinking(hf_media_template):
    # Tools and the thinking switch travel to the template in one call, so
    # neither may swallow the other (PR review).
    client = _make_client(server_context=_FakeServerContext(chat_template=hf_media_template('qwen3_omni')))

    def count(**overrides):
        response = _post_count_tokens(client, **overrides)
        assert response.status_code == 200, response.text
        return response.json()['input_tokens']

    plain = count(thinking={'type': 'enabled'})
    no_thinking = count(thinking={'type': 'disabled'})
    with_tools = count(tools=[SEARCH_TOOL], thinking={'type': 'enabled'})
    with_both = count(tools=[SEARCH_TOOL], thinking={'type': 'disabled'})

    assert count(tools=[SEARCH_TOOL], tool_choice={'type': 'none'}, thinking={'type': 'enabled'}) == plain
    assert with_tools > plain
    assert no_thinking > plain  # a disabled think block is rendered, not dropped
    # each switch contributes the same amount whatever the other one is
    assert with_both - with_tools == no_thinking - plain
    assert with_both - no_thinking == with_tools - plain


def test_messages_count_tokens_rejects_empty_messages():
    response = _post_count_tokens(_make_client(), messages=[])

    assert response.status_code == 400
    assert response.json() == {
        'type': 'error',
        'error': {
            'type': 'invalid_request_error',
            'message': 'messages: at least one message is required',
        },
    }


def _post_messages(client: _AnthropicTestClient, **overrides):
    return client.post('/v1/messages', headers=ANTHROPIC_HEADERS, json=_messages_payload(**overrides))


def _count_tokens_payload(**overrides):
    payload = {
        'model': 'fake-model',
        'messages': DEFAULT_MESSAGES,
    }
    payload.update(overrides)
    return payload


def _post_count_tokens(client: _AnthropicTestClient, **overrides):
    return client.post('/v1/messages/count_tokens', headers=ANTHROPIC_HEADERS, json=_count_tokens_payload(**overrides))


def _stream_messages_body(client: _AnthropicTestClient, **overrides):
    payload = _messages_payload(**overrides)
    payload['stream'] = True
    with client.stream('POST', '/v1/messages', headers=ANTHROPIC_HEADERS, json=payload) as response:
        return response.status_code, '\n'.join(response.iter_lines())


def _sse_payloads(body: str):
    return [
        json.loads(line.removeprefix('data: '))
        for line in body.splitlines()
        if line.startswith('data: ')
    ]


async def _parsed_stream(result_generator, response_parser):
    streaming_tools = False
    async for res in result_generator:
        token_ids = res.token_ids if getattr(res, 'token_ids', None) is not None else []
        stream_deltas = response_parser.stream_chunk(
            res.response or '',
            token_ids,
            final=res.finish_reason is not None,
        )
        if not stream_deltas:
            if res.finish_reason is None and not token_ids:
                continue
            stream_deltas = [(DeltaMessage(role='assistant', content=''), False)]

        for delta_index, (delta_message, tool_emitted) in enumerate(stream_deltas):
            if tool_emitted:
                streaming_tools = True
            is_last_delta = delta_index == len(stream_deltas) - 1
            finish_reason = res.finish_reason if is_last_delta else None
            if finish_reason == 'stop' and streaming_tools:
                finish_reason = 'tool_calls'
            yield ChatStreamChunk(
                delta_message=delta_message,
                tool_emitted=tool_emitted,
                finish_reason=finish_reason,
                token_ids=token_ids,
                logprobs=getattr(res, 'logprobs', None),
                input_token_len=res.input_token_len,
                generate_token_len=res.generate_token_len,
                cached_tokens=getattr(res, 'cached_tokens', 0),
                routed_experts=getattr(res, 'routed_experts', None) if finish_reason is not None else None,
                reasoning_tokens=getattr(response_parser, 'reasoning_tokens', None),
                is_last_delta=is_last_delta,
            )


def _collect_stream_response_payloads(result_generator, response_parser, **kwargs):
    prompt_token_ids = kwargs.pop('prompt_token_ids', None)

    async def _collect_events():
        return [
            event async for event in stream_messages_response(
                _parsed_stream(result_generator, response_parser),
                request_id='msg_test',
                request=ChatCompletionRequest(
                    model='fake-model',
                    messages=[],
                    **kwargs,
                ),
                prompt_token_ids=prompt_token_ids,
            )
        ]

    return _sse_payloads('\n'.join(asyncio.run(_collect_events())))


def test_stream_messages_runtime_exception_emits_error_event():

    async def _result_generator():
        if False:
            yield None
        raise RequestError(ErrorCode.INTERNAL_ERROR)

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        _BasicParser(SimpleNamespace()),
    )

    assert payloads == [{
        'type': 'error',
        'error': {
            'type': 'api_error',
            'message': 'An internal server error occurred.',
        },
    }]


def test_messages_return_routed_experts_requires_engine_flag():
    client = _make_client(server_context=_FakeServerContext(enable_return_routed_experts=False))
    response = _post_messages(client, return_routed_experts=True)

    assert response.status_code == 400
    assert 'enable-return-routed-experts' in response.json()['error']['message']


def test_messages_tools_require_tool_parser():
    response = _post_messages(_make_client(), tools=[SEARCH_TOOL])

    assert response.status_code == 400
    assert '--tool-call-parser' in response.json()['error']['message']


@pytest.mark.parametrize('choice', ['none', {'type': 'none'}])
def test_messages_disabled_tools_do_not_require_tool_parser(choice):
    client, context = _make_client(return_context=True)
    response = _post_messages(client, tools=[SEARCH_TOOL], tool_choice=choice)

    assert response.status_code == 200
    assert context.async_engine.preprocess_calls[-1][1]['tools'] is None


@pytest.mark.parametrize('tool_choice', ['any', {'type': 'any'}])
def test_messages_any_tool_choice_requires_tools(tool_choice):
    response = _post_messages(
        _make_client(response_parser_cls=_ToolAndReasoningParser),
        tool_choice=tool_choice,
    )

    assert response.status_code == 400
    assert 'requires at least one tool' in response.json()['error']['message']


@pytest.mark.parametrize(
    ('tools', 'tool_choice', 'error_fragment'),
    [
        (None, {'type': 'tool', 'name': 'search'}, 'requires at least one tool'),
        ([SEARCH_TOOL], {'type': 'tool', 'name': 'missing'}, "not found in `tools`: 'missing'"),
    ],
)
def test_messages_named_tool_choice_validation(tools, tool_choice, error_fragment):
    response = _post_messages(
        _make_client(response_parser_cls=_ToolAndReasoningParser),
        tools=tools,
        tool_choice=tool_choice,
    )

    assert response.status_code == 400
    assert error_fragment in response.json()['error']['message']


def test_messages_beta_accepts_system_role_message():
    context = _FakeServerContext()
    client = _make_client(server_context=context)
    response = client.post(
        '/v1/messages?beta=true',
        headers=ANTHROPIC_HEADERS,
        json=_messages_payload(
            messages=[
                {
                    'role': 'user',
                    'content': [{
                        'type': 'text',
                        'text': '<system-reminder>Use the repo instructions.</system-reminder>',
                    }],
                },
                {
                    'role': 'system',
                    'content': [{
                        'type': 'text',
                        'text': 'Project instructions from Claude Code.',
                    }],
                },
                {
                    'role': 'user',
                    'content': 'hi',
                },
            ],
        ),
    )

    assert response.status_code == 200
    args, _kwargs = context.async_engine.preprocess_calls[-1]
    assert args[0] == [
        {
            'role': 'user',
            'content': '<system-reminder>Use the repo instructions.</system-reminder>',
        },
        {
            'role': 'system',
            'content': 'Project instructions from Claude Code.',
        },
        {
            'role': 'user',
            'content': 'hi',
        },
    ]


def test_messages_merges_inline_system_for_system_first_template():
    context = _FakeServerContext(chat_template=_SystemFirstChatTemplate())
    response = _post_messages(
        _make_client(server_context=context),
        system='Top-level.',
        messages=[
            {
                'role': 'user',
                'content': 'first',
            },
            {
                'role': 'system',
                'content': 'Inline.',
            },
            {
                'role': 'user',
                'content': 'second',
            },
        ],
    )

    assert response.status_code == 200
    args, _kwargs = context.async_engine.preprocess_calls[-1]
    assert args[0] == [
        {
            'role': 'system',
            'content': 'Top-level.Inline.',
        },
        {
            'role': 'user',
            'content': 'first',
        },
        {
            'role': 'user',
            'content': 'second',
        },
    ]


def test_messages_count_tokens_merges_inline_system_for_system_first_template():
    context = _FakeServerContext(chat_template=_SystemFirstChatTemplate())
    response = _post_count_tokens(
        _make_client(server_context=context),
        messages=[
            {
                'role': 'user',
                'content': 'first',
            },
            {
                'role': 'system',
                'content': 'Inline.',
            },
            {
                'role': 'user',
                'content': 'second',
            },
        ],
    )

    assert response.status_code == 200


def test_messages_non_stream_with_reasoning_and_tool_use_blocks():
    client = _make_client(response_parser_cls=_ToolAndReasoningParser)
    response = _post_messages(
        client,
        tools=[SEARCH_TOOL],
        tool_choice={
            'type': 'tool',
            'name': 'search',
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data['stop_reason'] == 'tool_use'
    assert data['content'][0] == {
        'type': 'thinking',
        'thinking': 'internal reasoning',
        'signature': 'lmdeploy-local',
    }
    assert data['content'][1] == {'type': 'text', 'text': 'visible text'}
    assert data['content'][2]['type'] == 'tool_use'
    assert data['content'][2]['name'] == 'search'
    assert data['content'][2]['input'] == {'query': 'lmdeploy'}


def test_messages_streaming_usage_matches_anthropic_event_spec():
    client, context = _make_client(return_context=True)
    status_code, body = _stream_messages_body(client)
    payloads = _sse_payloads(body)
    message_start = next(item for item in payloads if item['type'] == 'message_start')
    message_delta = next(item for item in payloads if item['type'] == 'message_delta')

    assert status_code == 200
    assert message_start['message']['usage'] == {
        'input_tokens': 8,
        'output_tokens': 1,
        'cache_read_input_tokens': 0,
        'output_tokens_details': {'thinking_tokens': 0},
    }
    assert message_delta['usage'] == {'output_tokens': 2, 'output_tokens_details': {'thinking_tokens': 0}}
    assert len(context.session_mgr.removed) == 1


@pytest.mark.parametrize('return_token_ids', [False, True])
def test_messages_streaming_prompt_token_ids_emitted_once_on_message_start(return_token_ids):
    client = _make_client()
    status_code, body = _stream_messages_body(client, return_token_ids=return_token_ids)
    payloads = _sse_payloads(body)

    assert status_code == 200
    message_start = next(item for item in payloads if item['type'] == 'message_start')
    if return_token_ids:
        assert message_start['prompt_token_ids'] == list(range(8))
        # The prompt IDs are a large array; they must ride exactly one event.
        assert sum('prompt_token_ids' in item for item in payloads) == 1
    else:
        assert 'prompt_token_ids' not in body


def test_messages_streaming_raw_input_ids_emits_prompt_token_ids_once():
    context = _FakeServerContext()
    client = _make_client(server_context=context)
    raw_ids = [101, 202, 303]
    status_code, body = _stream_messages_body(
        client,
        messages=[],
        input_ids=raw_ids,
        return_token_ids=True,
    )
    payloads = _sse_payloads(body)

    assert status_code == 200
    assert context.async_engine.preprocess_calls[-1][1]['do_preprocess'] is False
    message_start = next(item for item in payloads if item['type'] == 'message_start')
    assert message_start['prompt_token_ids'] == raw_ids
    assert sum('prompt_token_ids' in item for item in payloads) == 1


def test_stream_messages_response_gates_prompt_token_ids_on_request_flag():

    async def _result_generator():
        yield SimpleNamespace(
            response='Hello',
            token_ids=[1],
            input_token_len=2,
            generate_token_len=1,
            finish_reason='stop',
        )

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        _BasicParser(None),
        prompt_token_ids=[7, 8],
    )
    message_start = next(item for item in payloads if item['type'] == 'message_start')

    assert 'prompt_token_ids' not in message_start


def test_messages_unconsumed_streaming_response_cleans_up_session():
    context = _FakeServerContext()
    router = create_anthropic_router(context)
    endpoint = next(route.endpoint for route in router.routes if route.path == '/v1/messages')

    async def _close_without_consuming():
        response = await endpoint(
            MessagesRequest(**_messages_payload(stream=True)),
            _FakeRawRequest(ANTHROPIC_HEADERS),
        )
        await response.close()

    asyncio.run(_close_without_consuming())

    assert len(context.session_mgr.removed) == 1


def test_messages_streaming_with_reasoning_and_tool_use_events():
    client = _make_client(response_parser_cls=_ToolAndReasoningParser)
    status_code, body = _stream_messages_body(client, tools=[SEARCH_TOOL], return_token_ids=True)
    payloads = _sse_payloads(body)
    thinking_events = [payload for payload in payloads if payload.get('index') == 0]

    assert status_code == 200
    assert thinking_events == [
        {
            'type': 'content_block_start',
            'index': 0,
            'content_block': {
                'type': 'thinking',
                'thinking': '',
            },
        },
        {
            'type': 'content_block_delta',
            'index': 0,
            'delta': {
                'type': 'thinking_delta',
                'thinking': 'internal reasoning',
            },
        },
        {
            'type': 'content_block_delta',
            'index': 0,
            'delta': {
                'type': 'signature_delta',
                'signature': 'lmdeploy-local',
            },
        },
        {
            'type': 'content_block_stop',
            'index': 0,
        },
    ]
    assert '"type": "input_json_delta"' in body
    assert '"type": "tool_use"' in body
    assert '"output_ids": [102]' in body


def test_stream_messages_response_serializes_numpy_routed_experts():
    import numpy as np

    async def _result_generator():
        yield SimpleNamespace(
            response='Hello',
            token_ids=[1],
            input_token_len=2,
            generate_token_len=1,
            finish_reason='stop',
            routed_experts=np.array([[[1, 2]]]),
            logprobs=None,
        )

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        _BasicParser(None),
        return_routed_experts=True,
    )
    message_delta = next(item for item in payloads if item['type'] == 'message_delta')

    assert message_delta['routed_experts'] == [[[1, 2]]]


def test_stream_messages_response_preserves_tool_start_output_ids():
    class _ToolStartParser:

        def stream_chunk(self, delta_text: str, delta_token_ids: list[int], **kwargs):
            return [(
                DeltaMessage(
                    role='assistant',
                    tool_calls=[
                        DeltaToolCall(
                            index=0,
                            id='toolu_123',
                            function=DeltaFunctionCall(name='search', arguments=''),
                        )
                    ],
                ),
                True,
            )]

    async def _result_generator():
        yield SimpleNamespace(
            response='<tool_call><function=search>',
            token_ids=[11, 12, 13],
            input_token_len=8,
            generate_token_len=3,
            finish_reason=None,
            routed_experts=None,
            logprobs=None,
        )

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        _ToolStartParser(),
        return_token_ids=True,
    )
    output_ids = [
        token_id for item in payloads
        if item['type'] == 'content_block_delta'
        for token_id in item.get('output_ids', [])
    ]

    assert output_ids == [11, 12, 13]


def test_stream_messages_response_uses_identity_first_parser_contract():
    class _ArgumentsBeforeNameResponseParser(BaseResponseParser):
        reasoning_parser_cls = None
        tool_parser_cls = Qwen3ToolParser

    response_parser = _ArgumentsBeforeNameResponseParser(
        ChatCompletionRequest(
            model='fake-model',
            messages=[],
            tools=[{'type': 'function', 'function': {'name': 'search'}}],
            tool_choice='auto',
            stream=True,
        ))

    async def _result_generator():
        yield SimpleNamespace(
            response='<tool_call>{"arguments":{"query":"lmdeploy"}',
            token_ids=[],
            input_token_len=8,
            generate_token_len=1,
            finish_reason=None,
        )
        yield SimpleNamespace(
            response=',"name":"search"}</tool_call>',
            token_ids=[],
            input_token_len=8,
            generate_token_len=2,
            finish_reason='stop',
        )

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        response_parser,
    )

    tool_start = next(
        item for item in payloads
        if item['type'] == 'content_block_start' and item['content_block']['type'] == 'tool_use')
    argument_delta = next(
        item for item in payloads
        if item['type'] == 'content_block_delta' and item['delta']['type'] == 'input_json_delta')
    assert tool_start['content_block']['name'] == 'search'
    assert argument_delta['delta']['partial_json'] == '{"query":"lmdeploy"}'


def test_stream_messages_response_preserves_nested_tool_event_order():
    class _NestedToolResponseParser(BaseResponseParser):
        reasoning_parser_cls = ReasoningParserManager.get('default')
        tool_parser_cls = Qwen3ToolParser

    response_parser = _NestedToolResponseParser(
        ChatCompletionRequest(
            model='fake-model',
            messages=[],
            tools=[{'type': 'function', 'function': {'name': 'search'}}],
            tool_choice='auto',
            stream=True,
            chat_template_kwargs={'enable_thinking': True},
        ))

    async def _result_generator():
        chunks = [
            ('<think>before', None),
            ('<tool_call>{"name":"search","arguments":{"query":"lmdeploy"}}</tool_call>', None),
            ('after</think>answer', 'stop'),
        ]
        for index, (response, finish_reason) in enumerate(chunks, start=1):
            yield SimpleNamespace(
                response=response,
                token_ids=[],
                input_token_len=8,
                generate_token_len=index,
                finish_reason=finish_reason,
            )

    payloads = _collect_stream_response_payloads(_result_generator(), response_parser)
    block_starts = [item for item in payloads if item['type'] == 'content_block_start']

    assert [item['index'] for item in block_starts] == [0, 1, 2, 3]
    assert [item['content_block']['type'] for item in block_starts] == [
        'thinking',
        'tool_use',
        'thinking',
        'text',
    ]
    assert block_starts[1]['content_block']['name'] == 'search'
    assert [
        item['delta']['thinking'] for item in payloads
        if item['type'] == 'content_block_delta' and item['delta']['type'] == 'thinking_delta'
    ] == ['before', 'after']




def test_stream_messages_response_interns2preview_ignores_inter_tool_newline():
    """Ignore InternS2Preview's newline between consecutive tool blocks."""

    class _InternS2PreviewResponseParser(BaseResponseParser):
        reasoning_parser_cls = None
        tool_parser_cls = InternS2PreviewToolParser

    request = ChatCompletionRequest(
        model='fake-model',
        messages=[],
        stream=True,
        tool_choice='auto',
        tools=[
            {
                'type': 'function',
                'function': {
                    'name': 'get_weather',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'city': {
                                'type': 'string'
                            }
                        },
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'get_news',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'topic': {
                                'type': 'string'
                            }
                        },
                    },
                },
            },
        ],
    )
    response_parser = _InternS2PreviewResponseParser(request)
    raw_response = (
        '<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>'
        '\n'
        '<tool_call>\n<function=get_news>\n<parameter=topic>France</parameter>\n</function>\n</tool_call>')

    async def _result_generator():
        yield SimpleNamespace(
            response=raw_response,
            token_ids=[1],
            input_token_len=8,
            generate_token_len=1,
            finish_reason='stop',
        )

    payloads = _collect_stream_response_payloads(_result_generator(), response_parser)
    block_events = [item for item in payloads if item['type'].startswith('content_block_')]

    assert [(item['type'], item['index']) for item in block_events] == [
        ('content_block_start', 0),
        ('content_block_delta', 0),
        ('content_block_stop', 0),
        ('content_block_start', 1),
        ('content_block_delta', 1),
        ('content_block_stop', 1),
    ]
    assert [
        item['content_block']['type'] for item in block_events
        if item['type'] == 'content_block_start'
    ] == ['tool_use', 'tool_use']
    assert [
        item['delta'] for item in block_events
        if item['type'] == 'content_block_delta'
    ] == [
        {
            'type': 'input_json_delta',
            'partial_json': '{"city": "Paris"}',
        },
        {
            'type': 'input_json_delta',
            'partial_json': '{"topic": "France"}',
        },
    ]


def test_stream_messages_response_maps_stop_to_tool_use_on_empty_terminal_chunk():
    class _ToolParser:
        def stream_chunk(self, delta_text: str, delta_token_ids: list[int], **kwargs):
            if delta_text == 'chunk-1':
                return [(
                    DeltaMessage(
                        role='assistant',
                        tool_calls=[
                            DeltaToolCall(
                                index=0,
                                id='toolu_123',
                                function=DeltaFunctionCall(
                                    name='search',
                                    arguments='{"query":"lmdeploy"}',
                                ),
                            )
                        ],
                    ),
                    True,
                )]
            return []

    async def _result_generator():
        for idx, finish_reason in enumerate([None, 'stop'], start=1):
            yield SimpleNamespace(
                response=f'chunk-{idx}',
                token_ids=[idx],
                input_token_len=8,
                generate_token_len=idx,
                finish_reason=finish_reason,
            )

    payloads = _collect_stream_response_payloads(
        _result_generator(),
        _ToolParser(),
    )

    message_delta = next(item for item in payloads if item['type'] == 'message_delta')
    assert message_delta['delta']['stop_reason'] == 'tool_use'


def test_messages_non_stream_with_output_ids_and_routed_experts():
    client = _make_client()
    response = _post_messages(
        client,
        messages=[{'role': 'user', 'content': 'Hi'}],
        return_token_ids=True,
        return_routed_experts=True,
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get('output_ids') == [101, 102]
    assert data.get('prompt_token_ids') == list(range(8))
    assert data.get('routed_experts') == [[[1, 2, 3]]]


def test_messages_non_stream_does_not_add_prompt_ids_without_opt_in():
    client = _make_client()
    response = _post_messages(client, messages=[{'role': 'user', 'content': 'Hi'}])
    assert response.status_code == 200
    assert 'prompt_token_ids' not in response.json()


@pytest.mark.parametrize(
    ('overrides', 'error_fragment'),
    [
        pytest.param({'input_ids': [1, 2, 3]}, 'input_ids', id='input_ids-with-messages'),
        pytest.param({'image_data': 'https://example.com/img.png'}, 'image_data', id='image-data-with-messages'),
        pytest.param({
            'messages': [],
            'image_data': 'https://example.com/img.png',
        }, 'input_ids', id='image-data-without-input-ids'),
        pytest.param({
            'messages': [],
            'input_ids': [],
        }, 'input_ids', id='empty-input-ids'),
        pytest.param({'messages': []}, 'messages', id='empty-messages-without-input-ids'),
        pytest.param({
            'messages': [],
            'input_ids': [1, 2, 3],
            'system': 'ignored system prompt',
        }, 'system', id='system-with-input-ids'),
        pytest.param({
            'messages': [],
            'input_ids': [1, 2, 3],
            'output_config': {'effort': 'low'},
        }, 'output_config.effort', id='effort-with-input-ids'),
        pytest.param({
            'messages': [],
            'input_ids': [1, 2, 3],
            'image_data': 'https://example.com/img.png',
            'output_config': {'effort': 'low'},
        }, 'output_config.effort', id='effort-with-input-ids-and-image'),
    ],
)
def test_messages_rejects_invalid_input_combinations(overrides, error_fragment):
    response = _post_messages(_make_client(), **overrides)

    assert response.status_code == 400
    assert error_fragment in response.json()['error']['message']


def test_messages_image_data_preserves_input_ids_in_multimodal_content():
    context = _FakeServerContext()
    client = _make_client(server_context=context)
    response = _post_messages(
        client,
        messages=[],
        input_ids=[1, 2, 3],
        image_data='https://example.com/img.png',
    )
    assert response.status_code == 200
    args, kwargs = context.async_engine.preprocess_calls[-1]
    messages_arg = args[0]
    assert messages_arg[0]['content'][0] == {'type': 'text', 'text': [1, 2, 3]}
    assert kwargs['input_ids'] is None


@pytest.fixture
def search_tool_output():
    class Parser(BaseResponseParser):
        tool_parser_cls = Qwen3CoderToolParser

    context = _FakeServerContext(response_parser_cls=Parser)
    fragments = ['<tool_call><function=search>', '<parameter=query>hi</parameter>',
                 '</function></tool_call>']

    async def generate(*args, **kwargs):
        for index, fragment in enumerate(fragments):
            yield SimpleNamespace(
                response=fragment, token_ids=[101 + index], input_token_len=3,
                generate_token_len=index + 1, finish_reason='stop' if index == 2 else None,
                cached_tokens=0, cache_block_ids=None, routed_experts=None, logprobs=None,
                pd_handoff=None,
            )

    context.async_engine.generate = generate
    return context, ''.join(fragments)


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('options', [
    {},
    {'tools': []},
    {'tool_choice': 'auto'},
    {'tool_choice': {'type': 'auto'}},
    {'tools': [], 'tool_choice': {'type': 'auto'}},
    {'tools': [SEARCH_TOOL], 'tool_choice': {'type': 'none'}},
])
def test_messages_preserve_tool_markup_as_text(search_tool_output, stream, options):
    context, markup = search_tool_output
    response = _post_messages(_make_client(server_context=context), stream=stream, **options)
    assert response.status_code == 200
    assert context.async_engine.preprocess_calls[-1][1]['tools'] is None
    if stream:
        events = _sse_payloads('\n'.join(response.iter_lines()))
        assert [e['content_block']['type'] for e in events if e['type'] == 'content_block_start'] == ['text']
        assert ''.join(e['delta']['text'] for e in events if e['type'] == 'content_block_delta') == markup
        assert next(e for e in events if e['type'] == 'message_delta')['delta']['stop_reason'] == 'end_turn'
    else:
        assert response.json()['content'] == [{'type': 'text', 'text': markup}]
        assert response.json()['stop_reason'] == 'end_turn'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('options', [{}, {'tool_choice': {'type': 'auto'}},
                                     {'tool_choice': {'type': 'tool', 'name': 'search'}}])
def test_messages_raw_tokens_preserve_tool_parsing(search_tool_output, stream, options):
    context, _ = search_tool_output
    response = _post_messages(
        _make_client(server_context=context), messages=[], input_ids=[1, 2, 3],
        tools=[SEARCH_TOOL], stream=stream, **options,
    )
    assert response.status_code == 200
    args, kwargs = context.async_engine.preprocess_calls[-1]
    assert args[0] is None
    assert kwargs['input_ids'] == [1, 2, 3]
    assert kwargs['tools'][0]['name'] == 'search'
    if stream:
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith('data: ')]
        starts = [e['content_block'] for e in events if e['type'] == 'content_block_start']
        assert starts[0]['type'] == 'tool_use'
        assert starts[0]['name'] == 'search'
        arguments = ''.join(e['delta']['partial_json'] for e in events
                            if e['type'] == 'content_block_delta' and e['delta']['type'] == 'input_json_delta')
        assert json.loads(arguments) == {'query': 'hi'}
        assert next(e for e in events if e['type'] == 'message_delta')['delta']['stop_reason'] == 'tool_use'
    else:
        data = response.json()
        assert data['stop_reason'] == 'tool_use'
        assert data['content'][0]['name'] == 'search'
        assert data['content'][0]['input'] == {'query': 'hi'}


def test_anthropic_model_listing():
    client = _make_client()
    response = client.get('/anthropic/v1/models')
    assert response.status_code == 200
    data = response.json()
    assert data['has_more'] is False
    assert [item['id'] for item in data['data']] == ['fake-model', 'adapter-model']


def test_messages_non_stream_includes_logprobs():
    client = _make_client()
    response = _post_messages(client, messages=[{'role': 'user', 'content': 'Hi'}], return_logprob=True)
    assert response.status_code == 200
    data = response.json()
    # output_token_logprobs should be [(logprob, token_id), ...]
    assert data['output_token_logprobs'] == [[-0.5, 101], [-0.3, 102]]


def test_messages_rejects_logprobs_when_engine_logprobs_mode_disabled():
    client = _make_client(logprobs_mode=None)
    response = _post_messages(client, messages=[{'role': 'user', 'content': 'Hi'}], return_logprob=True)
    assert response.status_code == 400
    assert 'return_logprob' in response.json()['error']['message']


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('thinking_type', [None, 'enabled', 'disabled', 'adaptive'])
def test_messages_forwards_thinking_to_template_and_parser(stream, thinking_type):
    client, context = _make_client(return_context=True)
    options = {} if thinking_type is None else {'thinking': {'type': thinking_type}}
    if stream:
        status, _ = _stream_messages_body(client, **options)
    else:
        status = _post_messages(client, **options).status_code
    assert status == 200
    expected = None if thinking_type is None else {'enable_thinking': thinking_type != 'disabled'}
    assert context.async_engine.preprocess_calls[0][1]['chat_template_kwargs'] == expected


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('options, effort, suffix', [
    pytest.param({}, None, '<think>', id='omitted'),
    pytest.param({'output_config': {}}, None, '<think>', id='omitted-effort'),
    pytest.param({'output_config': None}, None, '<think>', id='null-config'),
    pytest.param({'output_config': {'effort': None}}, None, '<think>', id='null-effort'),
    pytest.param({'output_config': {'effort': 'low'}}, 'low', '<think>', id='low'),
    pytest.param({'output_config': {'effort': 'medium'}}, 'high', '<think>', id='medium-to-high'),
    pytest.param({'output_config': {'effort': 'xhigh'}}, 'max', '<think>', id='xhigh-to-max'),
    pytest.param({
        'output_config': {'effort': 'high'},
        'thinking': {'type': 'adaptive'},
    }, 'high', '<think>', id='adaptive-high'),
    pytest.param({
        'output_config': {'effort': 'max'},
        'thinking': {'type': 'enabled'},
    }, 'max', '<think>', id='enabled-max'),
    pytest.param({
        'output_config': {'effort': 'xhigh'},
        'thinking': {'type': 'disabled'},
    }, None, '<think></think>', id='disabled-wins-over-alias'),
])
def test_messages_glm_effort_renders_the_same_prompt_for_counting_and_generation(
        hf_media_template, stream, options, effort, suffix):
    template = hf_media_template()
    context = _FakeServerContext(chat_template=template)
    engine = context.async_engine
    engine.arch = 'Glm5NextForConditionalGeneration'
    engine.tokenizer.encode = Mock(wraps=engine.tokenizer.encode)
    client = _make_client(server_context=context)

    count = _post_count_tokens(client, **options)
    assert count.status_code == 200
    counted_prompt = engine.tokenizer.encode.call_args.args[0]

    if stream:
        status, body = _stream_messages_body(client, **options)
        assert 'event: message_stop' in body
    else:
        status = _post_messages(client, **options).status_code
    assert status == 200
    (args, kwargs), = engine.preprocess_calls
    assert kwargs['reasoning_effort'] == effort
    processor = MultimodalProcessor(engine.tokenizer, template)
    prompt_input = asyncio.run(processor.get_prompt_input(
        args[0], do_preprocess=kwargs['do_preprocess'], reasoning_effort=kwargs['reasoning_effort'],
        chat_template_kwargs=kwargs['chat_template_kwargs']))
    assert prompt_input['prompt'] == counted_prompt
    assert f'Reasoning Effort: {(effort or "max").capitalize()}' in counted_prompt
    assert counted_prompt.endswith(suffix)
    assert len(prompt_input['input_ids']) == count.json()['input_tokens']
    if suffix == '<think></think>':
        assert counted_prompt == template.messages2prompt(args[0], enable_thinking=False)


@pytest.mark.parametrize('post', [_post_messages, _post_count_tokens])
@pytest.mark.parametrize('effort', ['ultra', 'invalid'])
def test_messages_glm_rejects_unsupported_effort_even_with_thinking_disabled(post, effort):
    client, context = _make_client(return_context=True)
    context.async_engine.arch = 'Glm5NextForConditionalGeneration'
    response = post(client, output_config={'effort': effort}, thinking={'type': 'disabled'})

    assert response.status_code == 400
    assert response.json()['error']['type'] == 'invalid_request_error'
    assert 'output_config.effort:' in response.json()['error']['message']
    assert context.async_engine.preprocess_calls == []
    assert context.async_engine.generate_calls == []


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('options, effort, expected_level', [
    pytest.param({}, None, 'medium', id='omitted'),
    pytest.param({'output_config': {'effort': 'low'}}, 'low', 'low', id='low'),
    pytest.param({'output_config': {'effort': 'medium'}}, 'medium', 'medium', id='medium'),
    pytest.param({'output_config': {'effort': 'high'}}, 'high', 'high', id='high'),
])
def test_messages_gpt_oss_effort_renders_the_same_prompt_for_counting_and_generation(
        hf_media_template, stream, options, effort, expected_level):
    template = hf_media_template('gpt_oss')
    context = _FakeServerContext(chat_template=template)
    engine = context.async_engine
    engine.arch = 'GptOssForCausalLM'
    engine.tokenizer.encode = Mock(wraps=engine.tokenizer.encode)
    client = _make_client(server_context=context)

    count = _post_count_tokens(client, **options)
    assert count.status_code == 200
    counted_prompt = engine.tokenizer.encode.call_args.args[0]

    if stream:
        status, body = _stream_messages_body(client, **options)
        assert 'event: message_stop' in body
    else:
        status = _post_messages(client, **options).status_code
    assert status == 200
    (args, kwargs), = engine.preprocess_calls
    assert kwargs['reasoning_effort'] == effort
    processor = MultimodalProcessor(engine.tokenizer, template)
    prompt_input = asyncio.run(processor.get_prompt_input(
        args[0], do_preprocess=kwargs['do_preprocess'], reasoning_effort=kwargs['reasoning_effort'],
        chat_template_kwargs=kwargs['chat_template_kwargs']))
    assert prompt_input['prompt'] == counted_prompt
    assert f'Reasoning: {expected_level}\n\n' in counted_prompt
    assert len(prompt_input['input_ids']) == count.json()['input_tokens']


@pytest.mark.parametrize('post', [_post_messages, _post_count_tokens])
@pytest.mark.parametrize('effort', ['max', 'xhigh'])
@pytest.mark.parametrize('thinking', [None, {'type': 'disabled'}])
def test_messages_gpt_oss_rejects_unsupported_effort_before_rendering(hf_media_template, post, effort, thinking):
    template = hf_media_template('gpt_oss')
    context = _FakeServerContext(chat_template=template)
    engine = context.async_engine
    engine.arch = 'GptOssForCausalLM'
    engine.tokenizer.encode = Mock(wraps=engine.tokenizer.encode)
    client = _make_client(server_context=context)

    options = {'output_config': {'effort': effort}}
    if thinking is not None:
        options['thinking'] = thinking
    response = post(client, **options)

    assert response.status_code == 400
    assert response.json()['error']['type'] == 'invalid_request_error'
    assert f'Unsupported reasoning_effort {effort!r}' in response.json()['error']['message']
    assert 'Supported efforts are low, medium and high.' in response.json()['error']['message']
    assert engine.preprocess_calls == []
    assert engine.generate_calls == []
    assert engine.tokenizer.encode.call_count == 0


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('thinking', [None, {'type': 'enabled'}, {'type': 'disabled'}])
def test_messages_preserves_xhigh_compat_for_other_models(stream, thinking):
    template = _ThinkingChatTemplate()
    template.messages2prompt = Mock(wraps=template.messages2prompt)
    context = _FakeServerContext(chat_template=template)
    engine = context.async_engine
    engine.arch = 'Qwen3ForCausalLM'
    client = _make_client(server_context=context)

    base_options = {} if thinking is None else {'thinking': thinking}
    xhigh_options = {**base_options, 'output_config': {'effort': 'xhigh'}}

    baseline_count = _post_count_tokens(client, **base_options)
    xhigh_count = _post_count_tokens(client, **xhigh_options)
    assert baseline_count.status_code == 200
    assert xhigh_count.status_code == 200
    assert xhigh_count.json() == baseline_count.json()
    assert 'reasoning_effort' not in template.messages2prompt.call_args.kwargs

    if stream:
        status, body = _stream_messages_body(client, **xhigh_options)
        assert 'event: message_stop' in body
    else:
        status = _post_messages(client, **xhigh_options).status_code
    assert status == 200
    (_, kwargs), = engine.preprocess_calls
    assert kwargs['reasoning_effort'] is None
    expected_template_kwargs = None if thinking is None else {'enable_thinking': thinking['type'] != 'disabled'}
    assert kwargs['chat_template_kwargs'] == expected_template_kwargs


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('stop_sequence', [None, '6'])
def test_messages_preserves_usage_and_matched_stop(stream, stop_sequence):
    class Parser(_BasicParser):
        def __init__(self, request):
            super().__init__(request)
            self.reasoning_tokens = 1

    client, context = _make_client(Parser, return_context=True)
    original_generate = context.async_engine.generate

    def generate(request, **kwargs):
        async def results():
            async for result in original_generate(request, **kwargs):
                result.cached_tokens = 4
                result.stop_sequence = stop_sequence if result.finish_reason else None
                yield result
        return results()

    context.async_engine.generate = generate
    options = {'stop_sequences': ['6']}
    if stream:
        status, body = _stream_messages_body(client, **options)
        assert status == 200
        events = _sse_payloads(body)
        start = next(e['message'] for e in events if e['type'] == 'message_start')
        final = next(e for e in events if e['type'] == 'message_delta')
        usage = start['usage']
        output_usage = final['usage']
        result = final['delta']
        assert events[-1]['type'] == 'message_stop'
    else:
        response = _post_messages(client, **options)
        assert response.status_code == 200
        result = response.json()
        usage = output_usage = result['usage']
    assert usage['input_tokens'] == 4
    assert usage['cache_read_input_tokens'] == 4
    assert output_usage['output_tokens'] == 2
    assert output_usage['output_tokens_details']['thinking_tokens'] == 1
    assert result['stop_reason'] == ('end_turn' if stop_sequence is None else 'stop_sequence')
    assert result['stop_sequence'] == stop_sequence


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('thinking_type', ['enabled', 'disabled'])
@pytest.mark.parametrize('max_tokens', [64, 512])
def test_messages_thinking_mode_with_real_parser(stream, thinking_type, max_tokens):
    class Parser(BaseResponseParser):
        reasoning_parser_cls = ReasoningParserManager.get('default')
        tool_parser_cls = None
        tokenizer = SimpleNamespace(get_vocab=lambda: {'<think>': 1, '</think>': 2})

    client, context = _make_client(Parser, return_context=True)
    original_generate = context.async_engine.generate

    def generate(request, **kwargs):
        enabled = request.kwargs['chat_template_kwargs']['enable_thinking']
        assert request.kwargs['gen_config'].max_new_tokens == max_tokens

        async def results():
            async for index, result in _enumerate_async(original_generate(request, **kwargs)):
                if enabled:
                    result.response = 'analysis' if index == 0 else '</think>ok'
                    result.token_ids = [101] if index == 0 else [2, 102]
                    result.generate_token_len = 1 if index == 0 else 3
                else:
                    result.response = 'o' if index == 0 else 'k'
                yield result
        return results()

    context.async_engine.generate = generate
    options = {'thinking': {'type': thinking_type}, 'max_tokens': max_tokens}
    if stream:
        status, body = _stream_messages_body(client, **options)
        assert status == 200
        events = _sse_payloads(body)
        block_types = [e['content_block']['type'] for e in events if e['type'] == 'content_block_start']
        text = ''.join(e.get('delta', {}).get('text', '') for e in events)
        usage = next(e['usage'] for e in events if e['type'] == 'message_delta')
    else:
        response = _post_messages(client, **options)
        assert response.status_code == 200
        data = response.json()
        block_types = [b['type'] for b in data['content']]
        text = ''.join(b.get('text', '') for b in data['content'])
        usage = data['usage']
    assert block_types == (['thinking', 'text'] if thinking_type == 'enabled' else ['text'])
    assert text == 'ok'
    assert usage['output_tokens_details']['thinking_tokens'] == (1 if thinking_type == 'enabled' else 0)


async def _enumerate_async(results):
    index = 0
    async for result in results:
        yield index, result
        index += 1


@pytest.mark.parametrize('stream', [False, True])
def test_http_tool_result_images_keep_their_ids_and_content_order(stream):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    context = _FakeServerContext()
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    messages = [
        dict(role='user', content='Read both screenshots.'),
        dict(role='assistant', content=[dict(type='tool_use', id=identifier, name='screenshot', input={})
                                        for identifier in ('first', 'second')]),
        dict(role='user', content=[dict(type='tool_result', tool_use_id=identifier, content=[
            dict(type='text', text='before'),
            dict(type='image', source=dict(type='url', url=f'https://example.com/{identifier}.png')),
            dict(type='text', text='after'),
        ]) for identifier in ('second', 'first')]),
    ]
    with TestClient(app) as client:
        response = client.post('/v1/messages', headers=ANTHROPIC_HEADERS,
                               json=_messages_payload(messages=messages, stream=stream))
    assert response.status_code == 200
    if stream:
        assert 'event: message_stop' in response.text
    else:
        assert response.json()['stop_reason'] == 'end_turn'
    forwarded = context.async_engine.preprocess_calls[0][0][0]
    assert [m['role'] for m in forwarded] == ['user', 'assistant', 'tool', 'tool']
    for message, identifier in zip(forwarded[2:], ('second', 'first')):
        assert message['tool_call_id'] == identifier
        assert message['content'] == [dict(type='text', text='before'),
                                      dict(type='image_url', image_url=dict(url=f'https://example.com/{identifier}.png')),
                                      dict(type='text', text='after')]
    assert len(context.session_mgr.removed) == 1


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('raw_tokens', [False, True])
@pytest.mark.parametrize('fields, expected', [({}, 0), ({'routed_experts_start_len': 0}, 0),
                                           ({'routed_experts_start_len': 2}, 2)])
def test_http_messages_routed_experts_start_reaches_engine(stream, raw_tokens, fields, expected):
    context = _FakeServerContext()
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    payload = _messages_payload(stream=stream, return_routed_experts=True, **fields)
    if raw_tokens:
        payload.update(messages=[], input_ids=[1, 2, 3])
    with TestClient(app) as client:
        response = client.post('/v1/messages', json=payload, headers=ANTHROPIC_HEADERS)
    assert response.status_code == 200, response.text
    config = context.async_engine.preprocess_calls[0][1]['gen_config']
    assert config.return_routed_experts is True
    assert config.routed_experts_start_len == expected
    assert len(context.async_engine.generate_calls) == 1


@pytest.mark.parametrize('bad', [-1, 1.5, True, '2'])
def test_http_messages_rejects_invalid_routed_experts_start(bad):
    context = _FakeServerContext()
    app = FastAPI()
    app.include_router(create_anthropic_router(context))
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    with TestClient(app) as client:
        response = client.post('/v1/messages', headers=ANTHROPIC_HEADERS,
                               json=_messages_payload(routed_experts_start_len=bad))
    assert response.status_code == 400, response.text
    assert response.json()['error']['type'] == 'invalid_request_error'
    assert 'routed_experts_start_len' in response.json()['error']['message']
    assert context.async_engine.preprocess_calls == []
    assert context.async_engine.generate_calls == []


def test_count_tokens_applies_thinking_switch_like_generation():
    """count_tokens must apply the request's ``thinking`` config through the
    same chat template switch the messages endpoint uses, so the count never
    drifts from the generated usage (regression: a thinking default change on
    /v1/messages left count_tokens counting the other suffix)."""
    context = _FakeServerContext(chat_template=_ThinkingChatTemplate())
    client = _make_client(server_context=context)

    default_count = _post_count_tokens(client).json()['input_tokens']
    enabled_count = _post_count_tokens(client, thinking={'type': 'enabled'}).json()['input_tokens']
    disabled_count = _post_count_tokens(client, thinking={'type': 'disabled'}).json()['input_tokens']

    assert enabled_count == default_count  # template default keeps thinking on
    assert disabled_count == default_count + 1  # closing the think block adds a token

    # lockstep: for every thinking state, the messages endpoint hands the
    # engine the same switch that count_tokens applied to the template
    expected_kwargs = [
        (None, None),
        ({'type': 'enabled'}, {'enable_thinking': True}),
        ({'type': 'disabled'}, {'enable_thinking': False}),
    ]
    for thinking, expected in expected_kwargs:
        context.async_engine.preprocess_calls.clear()
        response = _post_messages(client, thinking=thinking)
        assert response.status_code == 200, response.text
        (_, kwargs), = context.async_engine.preprocess_calls
        assert kwargs['chat_template_kwargs'] == expected


def test_count_tokens_keeps_assistant_reasoning_structured():
    """Regression (PR review): with thinking enabled, a history ending in an
    assistant message with thinking+text blocks used to 500 on deepseek-style
    templates -- the count path flattened the thinking block into plain text,
    losing ``reasoning_content``, and the template's structural assert escaped
    the endpoint's ``except ValueError``.
    """
    from lmdeploy.model import DeepseekV32ChatTemplate
    from lmdeploy.serve.anthropic.adapter import to_lmdeploy_messages

    context = _FakeServerContext(chat_template=DeepseekV32ChatTemplate())
    client = _make_client(server_context=context)
    messages = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': 'let me think', 'signature': 'sig'},
            {'type': 'text', 'text': 'hello!'},
        ]},
    ]

    response = _post_count_tokens(client, messages=messages, thinking={'type': 'enabled'})

    assert response.status_code == 200, response.text
    assert response.json()['input_tokens'] > 0

    lm_messages = to_lmdeploy_messages(CountTokensRequest(model='fake-model', messages=messages))
    assert lm_messages[-1]['reasoning_content'] == 'let me think'
    assert lm_messages[-1]['content'] == 'hello!'


def test_count_tokens_keeps_assistant_tool_calls_structured():
    """Regression (PR review): with thinking enabled, a history ending in an
    assistant message with tool_use blocks (and no thinking text) used to be
    rejected by deepseek-style templates -- the count path flattened the blocks
    into ``[tool_use ...]`` text and dropped ``tool_calls``."""
    import json

    from lmdeploy.model import DeepseekV32ChatTemplate
    from lmdeploy.serve.anthropic.adapter import to_lmdeploy_messages

    context = _FakeServerContext(chat_template=DeepseekV32ChatTemplate())
    client = _make_client(server_context=context)
    messages = [
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': [
            {'type': 'text', 'text': 'checking'},
            {'type': 'tool_use', 'id': 't1', 'name': 'get_weather',
             'input': {'city': 'Beijing'}},
        ]},
    ]

    response = _post_count_tokens(client, messages=messages, thinking={'type': 'enabled'})

    assert response.status_code == 200, response.text
    assert response.json()['input_tokens'] > 0

    lm_messages = to_lmdeploy_messages(CountTokensRequest(model='fake-model', messages=messages))
    (tool_call, ) = lm_messages[-1]['tool_calls']
    assert tool_call['function']['name'] == 'get_weather'
    assert json.loads(tool_call['function']['arguments']) == {'city': 'Beijing'}
    assert lm_messages[-1]['content'] == 'checking'


def test_count_tokens_filters_named_tool_and_validates_tool_choice(hf_media_template):
    """count_tokens must filter tools for named tool_choice like generation and
    validate missing/unknown tool_choice targets."""
    weather_tool = {
        'name': 'get_weather',
        'description': 'Return the current local weather forecast for a given city name.',
        'input_schema': {
            'type': 'object',
            'properties': {
                'city': {
                    'type': 'string'
                },
            },
            'required': ['city'],
        },
    }

    configs = [('qwen3_vl', _BasicParser)]
    if GptOssResponseParser is not None:
        configs.append(('gpt_oss', GptOssResponseParser))

    for template_name, parser_cls in configs:
        context = _FakeServerContext(
            chat_template=hf_media_template(template_name),
            response_parser_cls=parser_cls,
        )
        client = _make_client(server_context=context)
        both = _post_count_tokens(client, tools=[SEARCH_TOOL, weather_tool])
        single = _post_count_tokens(client, tools=[SEARCH_TOOL])
        named = _post_count_tokens(
            client,
            tools=[SEARCH_TOOL, weather_tool],
            tool_choice={'type': 'tool', 'name': 'search'},
        )
        assert both.status_code == 200, both.text
        assert single.status_code == 200, single.text
        assert named.status_code == 200, named.text
        assert named.json()['input_tokens'] == single.json()['input_tokens']
        assert named.json()['input_tokens'] < both.json()['input_tokens']

    client = _make_client()
    invalid_cases = [
        ({'tool_choice': 'any'}, 'requires at least one tool'),
        ({'tools': [], 'tool_choice': {'type': 'any'}}, 'requires at least one tool'),
        ({'tool_choice': {'type': 'tool', 'name': 'search'}}, 'requires at least one tool'),
        ({'tools': [SEARCH_TOOL], 'tool_choice': {'type': 'tool', 'name': 'missing'}},
         "not found in `tools`: 'missing'"),
    ]
    for overrides, expected_fragment in invalid_cases:
        response = _post_count_tokens(client, **overrides)
        assert response.status_code == 400, response.text
        assert expected_fragment in response.json()['error']['message']


@pytest.mark.parametrize('tool_choice', [None, {'type': 'none'}])
def test_count_tokens_normalizes_assistant_tool_call_arguments_for_glm_template(
        hf_media_template, tool_choice):
    """GLM-5.3-Flash count_tokens must normalize assistant tool_calls arguments
    and preserve structured tool-result roles identically to generation."""
    class Parser(BaseResponseParser):
        tool_parser_cls = Qwen3CoderToolParser

    template = hf_media_template()
    context = _FakeServerContext(response_parser_cls=Parser, chat_template=template)
    engine = context.async_engine
    engine.arch = 'Glm5NextForConditionalGeneration'
    engine.tokenizer.encode = Mock(wraps=engine.tokenizer.encode)
    client = _make_client(server_context=context)
    messages = [
        {'role': 'user', 'content': 'What is the weather in Shanghai?'},
        {'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': 'need search'},
            {'type': 'tool_use', 'id': 'toolu_1', 'name': 'search', 'input': {'query': 'shanghai'}},
        ]},
        {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': '24C sunny'},
        ]},
    ]
    overrides = {'messages': messages, 'tools': [SEARCH_TOOL]}
    if tool_choice is not None:
        overrides['tool_choice'] = tool_choice

    count = _post_count_tokens(client, **overrides)
    assert count.status_code == 200, count.text
    counted_prompt = engine.tokenizer.encode.call_args.args[0]

    gen = _post_messages(client, **overrides)
    assert gen.status_code == 200, gen.text
    (args, kwargs), = engine.preprocess_calls
    processor = MultimodalProcessor(engine.tokenizer, template)
    prompt_input = asyncio.run(processor.get_prompt_input(
        args[0],
        do_preprocess=kwargs['do_preprocess'],
        tools=kwargs['tools'],
        reasoning_effort=kwargs['reasoning_effort'],
        chat_template_kwargs=kwargs['chat_template_kwargs'],
    ))
    assert '<|observation|><tool_response>24C sunny</tool_response>' in counted_prompt
    assert counted_prompt == prompt_input['prompt']
    assert count.json()['input_tokens'] == len(prompt_input['input_ids'])
