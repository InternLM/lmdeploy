# Copyright (c) OpenMMLab. All rights reserved.
"""User-image HTTP regressions across Chat, Messages, and Responses.

Generation and the remote HTTP transport are simulated; protocol conversion, HTTP/SSE handling, media loading, and image
decoding use production code. Use representative PNG scenarios here; codec coverage and protocol-specific validation
remain in the endpoint suites.
"""
import asyncio
import base64
import json
import threading
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import requests
from fastapi import APIRouter, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from PIL import Image, ImageOps, UnidentifiedImageError

from lmdeploy.model import BaseChatTemplate
from lmdeploy.serve.anthropic.adapter import to_openai_messages
from lmdeploy.serve.anthropic.protocol import MessagesRequest
from lmdeploy.serve.anthropic.router import create_anthropic_router
from lmdeploy.serve.openai.chat_completions import register
from lmdeploy.serve.openai.endpoints.generate import register as register_generate
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage
from lmdeploy.serve.openai.responses import ResponsesRequest, create_responses_router
from lmdeploy.serve.openai.responses.request import messages_from_input
from lmdeploy.serve.processors.multimodal import MultimodalProcessor

PATHS = {'chat': '/v1/chat/completions', 'messages': '/v1/messages', 'responses': '/v1/responses'}


@pytest.mark.parametrize('item_type', ['image', 'image_url', 'image_data'])
def test_direct_pil_exif_orientation(item_type):
    image = Image.new('RGBA', (56, 112), (120, 30, 200, 128))
    image.getexif()[274] = 6
    expected = ImageOps.exif_transpose(image)
    messages = [dict(role='user', content=[dict(type=item_type, **{item_type: dict(data=image)})])]
    result = asyncio.run(MultimodalProcessor.async_parse_multimodal_item(messages))
    actual = result[0]['content'][0]['data']
    assert actual.size == expected.size
    assert actual.mode == 'RGBA'  # Direct PIL inputs retain their existing mode policy.
    assert actual.tobytes() == expected.tobytes()
    assert actual.getexif().get(274, 1) == 1
    assert image.size == (56, 112) and image.getexif()[274] == 6
    if item_type == 'image_data':
        # Already prepared, non-PIL data is not reinterpreted as an encoded image.
        marker = object()
        messages[0]['content'][0][item_type]['data'] = marker
        assert asyncio.run(MultimodalProcessor.async_parse_multimodal_item(messages))[0]['content'][0]['data'] is marker


@pytest.mark.parametrize('cross_request', [False, True])
def test_shared_lazy_pil_decodes_once_before_orientation(monkeypatch, cross_request):
    import numpy as np

    from lmdeploy.serve.processors import multimodal

    x, y = np.arange(1536)[None, :], np.arange(1024)[:, None]
    pixels = np.stack(np.broadcast_arrays((x * 13 + y * 3) % 256, (x * 3 + y * 17) % 256,
                                          ((x // 16) ^ (y // 16)) % 256), axis=-1).astype(np.uint8)
    buffer = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(pixels).save(buffer, format='JPEG', quality=95, exif=exif)
    data = buffer.getvalue()
    expected = ImageOps.exif_transpose(Image.open(BytesIO(data)))
    shared = Image.open(BytesIO(data))
    assert shared.fp is not None
    gate = threading.Barrier(2)
    normalize = multimodal.apply_exif_orientation

    def concurrent_entry(image):
        gate.wait(timeout=5)
        return normalize(image)

    monkeypatch.setattr(multimodal, 'apply_exif_orientation', concurrent_entry)
    messages = [dict(role='user', content=[dict(type='image', image=dict(data=shared))])]

    async def parse():
        if cross_request:
            batches = await asyncio.gather(*[
                MultimodalProcessor.async_parse_multimodal_item(messages) for _ in range(2)])
            return batches[0] + batches[1]
        return await MultimodalProcessor.async_parse_multimodal_item(messages * 2)

    for message in asyncio.run(parse()):
        actual = message['content'][0]['data']
        assert actual.size == expected.size and actual.tobytes() == expected.tobytes()
    assert shared.size == (1536, 1024) and shared.getexif()[274] == 6


class _Parser:
    tool_parser_cls = None
    tool_parser = None
    reasoning_tokens = None

    def __init__(self, request):
        self.request = request

    def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
        return [(DeltaMessage(content=delta_text), False)] if delta_text else []

    def parse_complete(self, text, token_ids=None, **kwargs):
        return text, None, None

    def validate_complete(self, text=None):
        return True


class _ImageEngine:
    model_name = 'fake-model'
    backend_config = SimpleNamespace(adapters=[], logprobs_mode=None)
    chat_template = BaseChatTemplate()
    tokenizer = SimpleNamespace(model=SimpleNamespace(model=None))

    def __init__(self):
        self.decoded = None
        self.generate_calls = 0

    async def preprocess(self, prompt, session, **kwargs):
        assert kwargs['do_preprocess'] is True
        self.decoded = await MultimodalProcessor.async_parse_multimodal_item(prompt)
        return SimpleNamespace(session=session)

    def generate(self, request, **kwargs):
        self.generate_calls += 1

        async def generate():
            yield SimpleNamespace(response='ok', token_ids=[1], input_token_len=1, generate_token_len=1,
                                  finish_reason='stop', cached_tokens=0, logprobs=None, routed_experts=None,
                                  cache_block_ids=None, pd_handoff=None)

        return generate()


@pytest.fixture
def image_endpoints():
    engine = _ImageEngine()
    sessions, removed = [], []
    manager = SimpleNamespace(has=lambda _: False, remove=removed.append)

    def create_session(_):
        session = SimpleNamespace(session_id=len(sessions), epoch=0, async_abort=AsyncMock())
        sessions.append(session)
        return session

    context = SimpleNamespace(async_engine=engine, engine_config=engine.backend_config, session_manager=manager,
                              response_parser_cls=_Parser, default_gen_config={}, create_session=create_session)
    from lmdeploy.serve.openai.api_server import validation_exception_handler

    app = FastAPI(exception_handlers={RequestValidationError: validation_exception_handler})
    chat_router = APIRouter()
    register(chat_router, context)
    register_generate(chat_router, context)
    app.include_router(chat_router)
    app.include_router(create_anthropic_router(context))
    app.include_router(create_responses_router(context))
    with TestClient(app) as client:
        yield client, engine, sessions, removed


@pytest.fixture
def image_sources(monkeypatch):
    encoded = {}
    for color in ('red', 'blue'):
        buffer = BytesIO()
        Image.new('RGB', (32, 32), color).save(buffer, format='PNG')
        # A public IP exercises URL validation without external DNS.
        encoded[f'http://93.184.216.34/{color}.png'] = buffer.getvalue()

    def fetch(_session, url, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.headers['Content-Type'] = 'image/png'
        response._content = encoded[url]
        return response

    def source(color, source_type):
        url = f'http://93.184.216.34/{color}.png'
        if source_type == 'http':
            return url
        return f'data:image/png;base64,{base64.b64encode(encoded[url]).decode()}'

    # No network request is made: only the requests transport is replaced.
    monkeypatch.setattr(requests.Session, 'get', fetch)
    return source


def _history(scenario):
    red, blue = dict(type='image', color='red'), dict(type='image', color='blue')
    before, between, after = [dict(type='text', text=text) for text in ('before', 'between', 'after')]
    if scenario == 'image_only':
        return [dict(role='user', content=[red])]
    if scenario == 'multiple':
        return [dict(role='user', content=[before, red, between, blue, after])]
    assert scenario == 'multiturn'
    return [dict(role='user', content=[before, red, after]),
            dict(role='assistant', content='First image received.'),
            dict(role='user', content=[before, blue, after])]


def _payload(protocol, history, source):
    messages = []
    for message in history:
        content = message['content']
        if isinstance(content, list):
            parts = []
            for part in content:
                if part['type'] == 'text':
                    parts.append(dict(type='input_text' if protocol == 'responses' else 'text', text=part['text']))
                    continue
                url = source(part['color'])
                if protocol == 'responses':
                    parts.append(dict(type='input_image', image_url=url))
                elif protocol == 'chat':
                    parts.append(dict(type='image_url', image_url=dict(url=url)))
                else:
                    if url.startswith('data:'):
                        prefix, data = url.split(',', 1)
                        image_source = dict(type='base64', media_type=prefix[5:].split(';')[0], data=data)
                    else:
                        image_source = dict(type='url', url=url)
                    parts.append(dict(type='image', source=image_source))
            content = parts
        messages.append(dict(role=message['role'], content=content))
    if protocol == 'responses':
        return dict(model='fake-model', input=messages, max_output_tokens=16)
    return dict(model='fake-model', messages=messages, max_tokens=16)


def _convert(protocol, payload):
    if protocol == 'chat':
        return ChatCompletionRequest(**payload).messages
    if protocol == 'messages':
        return to_openai_messages(MessagesRequest(**payload))
    return messages_from_input(ResponsesRequest(**payload))


@pytest.mark.parametrize('protocol', PATHS)
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('scenario, source_type', [
    pytest.param('image_only', 'data', id='image-only-data'),
    pytest.param('multiple', 'http', id='interleaved-images-http'),
    pytest.param('multiturn', 'data', id='multiturn-data'),
])
def test_user_images_through_all_http_endpoints(image_endpoints, image_sources, protocol, stream,
                                               scenario, source_type):
    client, engine, sessions, removed = image_endpoints
    history = _history(scenario)
    payload = _payload(protocol, history, lambda color: image_sources(color, source_type))
    response = client.post(PATHS[protocol], json=dict(payload, stream=stream),
                           headers={'anthropic-version': '2023-06-01'})
    assert response.status_code == 200, response.text
    if stream:
        assert response.headers['content-type'].startswith('text/event-stream')
        assert {'chat': 'data: [DONE]', 'messages': 'event: message_stop',
                'responses': 'event: response.completed'}[protocol] in response.text
        assert 'event: error' not in response.text
        assert 'event: response.failed' not in response.text
    else:
        result = response.json()
        if protocol == 'chat':
            assert result['choices'][0]['message']['content'] == 'ok'
        elif protocol == 'messages':
            assert result['content'][0]['text'] == 'ok'
        else:
            assert result['output_text'] == 'ok'
            assert result['status'] == 'completed'
    assert engine.generate_calls == 1
    assert [m['role'] for m in engine.decoded] == [m['role'] for m in history]
    for actual, expected in zip(engine.decoded, history):
        if isinstance(expected['content'], str):
            assert actual['content'] == expected['content']
            continue
        assert [p['type'] for p in actual['content']] == [p['type'] for p in expected['content']]
        for actual_part, expected_part in zip(actual['content'], expected['content']):
            if expected_part['type'] == 'text':
                assert actual_part['text'] == expected_part['text']
            else:
                image = actual_part['data']
                assert image.size == (32, 32)
                target = (255, 0, 0) if expected_part['color'] == 'red' else (0, 0, 255)
                assert image.getpixel((0, 0)) == target
    assert len(sessions) == 1
    assert removed == sessions


@pytest.mark.parametrize('protocol', PATHS)
def test_corrupt_images_are_not_silently_dropped(protocol):
    payload = _payload(protocol, _history('image_only'), lambda _: 'data:image/png;base64,bm90IGFuIGltYWdl')
    messages = _convert(protocol, payload)
    with pytest.raises(UnidentifiedImageError):
        asyncio.run(MultimodalProcessor.async_parse_multimodal_item(messages))


@pytest.mark.parametrize('protocol', PATHS)
def test_text_only_model_rejects_images_for_every_protocol(protocol):
    payload = _payload(protocol, _history('image_only'), lambda _: 'https://example.com/image.png')
    messages = _convert(protocol, payload)
    processor = MultimodalProcessor(None, BaseChatTemplate(), vl_encoder=None)
    with pytest.raises(ValueError, match='Multimodal input is not supported'):
        asyncio.run(processor.get_prompt_input(messages, do_preprocess=True))


@pytest.mark.parametrize('path', ['/generate', PATHS['chat'], PATHS['messages']])
@pytest.mark.parametrize('stream', [False, True])
def test_expanded_image_request_forwards_raw_ids_and_returns_prepared_prompt(image_endpoints, image_sources,
                                                                            monkeypatch, path, stream):
    client, engine, sessions, removed = image_endpoints
    ids = [19, 7, 7, 23]
    image = image_sources('red', 'data')
    payload = dict(input_ids=ids, image_data=image, image_tokens_expanded=True, stream=stream, max_tokens=1)
    if path != '/generate':
        payload.update(model='fake-model', messages=[], return_token_ids=True)
    headers = {'anthropic-version': '2023-06-01'}
    bad = client.post(path, json=dict(payload, image_data=[]), headers=headers)
    assert bad.status_code == 400 and not sessions

    async def preprocess(messages, session_id, *, image_tokens_expanded, **kwargs):
        assert image_tokens_expanded is True
        assert kwargs['input_ids'] is None
        assert messages[0]['content'] == [dict(type='text', text=ids),
                                          dict(type='image_url', image_url=dict(url=image))]
        return SimpleNamespace(session=session_id, inputs={'input_ids': ids})

    monkeypatch.setattr(engine, 'preprocess', preprocess)
    res = client.post(path, json=payload, headers=headers)
    assert res.status_code == 200, res.text
    if stream:
        frames = [json.loads(line[6:]) for line in res.text.splitlines()
                  if line.startswith('data: ') and line != 'data: [DONE]']
        assert [x['prompt_token_ids'] for x in frames if x.get('prompt_token_ids') is not None] == [ids]
    else:
        assert res.json()['prompt_token_ids'] == ids
    assert engine.generate_calls == 1 and removed == sessions


@pytest.mark.parametrize('path', ['/generate', PATHS['chat'], PATHS['messages']])
@pytest.mark.parametrize('value', ['true', 1])
def test_image_tokens_expanded_rejects_non_boolean_before_preprocessing(image_endpoints, image_sources, path, value):
    client, engine, sessions, _ = image_endpoints
    payload = dict(input_ids=[7], image_data=image_sources('red', 'data'), image_tokens_expanded=value)
    if path != '/generate':
        payload.update(model='fake-model', messages=[], max_tokens=1)
    response = client.post(path, json=payload, headers={'anthropic-version': '2023-06-01'})
    assert response.status_code == 400 and 'image_tokens_expanded' in response.text
    assert not sessions and engine.generate_calls == 0
