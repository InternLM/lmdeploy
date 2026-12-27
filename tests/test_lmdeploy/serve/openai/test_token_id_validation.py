# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.openai.endpoints import auxiliary, generate
from lmdeploy.serve.openai.protocol import (
    ChatCompletionRequest,
    GenerateReqInput,
    PoolingRequest,
    PPLRequest,
)


class _SessionManager:

    def has(self, session_id):
        return False

    def get(self, *args, **kwargs):
        return SimpleNamespace(session_id=0)

    def remove(self, session):
        pass


def _make_context(vocab_size=100):
    session_mgr = _SessionManager()
    async_engine = SimpleNamespace(
        model_name='fake-model',
        backend_config=PytorchEngineConfig(),
        engine=SimpleNamespace(vocab_size=vocab_size),
        session_mgr=session_mgr,
        speculative_config=None,
        tokenizer=SimpleNamespace(encode=lambda text, **kwargs: [1, 2]),
        async_get_reward_score=AsyncMock(side_effect=lambda batch: [[0.5] for _ in batch]),
        async_get_ppl=AsyncMock(return_value=1.25),
    )
    return SimpleNamespace(
        async_engine=async_engine,
        engine_config=async_engine.backend_config,
        session_manager=session_mgr,
        create_session=session_mgr.get,
        default_gen_config={},
    )


def _get_route_endpoint(router: APIRouter, path: str):
    for route in router.routes:
        if getattr(route, 'path', None) == path:
            return route.endpoint
    raise AssertionError(f'Route {path!r} not registered')


@pytest.mark.parametrize('bad_ids', [[-1], [1, -5], [100], [0, 101]])
def test_generate_check_request_rejects_invalid_token_ids(bad_ids):
    context = _make_context(vocab_size=100)
    error = generate.check_request(GenerateReqInput(input_ids=bad_ids), context)
    assert 'input_ids' in error


def test_generate_check_request_rejects_bool_token_ids():
    context = _make_context(vocab_size=100)
    request = GenerateReqInput.model_construct(prompt=None, input_ids=[True])
    error = generate.check_request(request, context)
    assert 'input_ids' in error


def test_generate_check_request_accepts_valid_boundary_token_ids():
    context = _make_context(vocab_size=100)
    assert generate.check_request(GenerateReqInput(input_ids=[0, 99]), context) == ''


@pytest.mark.parametrize('payload_input', [
    [-1],
    [1, -2],
    [100],
    [[1, 2], [-1]],
    [[1, 2], [100]],
    [[1, 2], []],
    [[]],
])
def test_pooling_endpoint_rejects_invalid_token_ids(payload_input):
    context = _make_context(vocab_size=100)
    app, router = FastAPI(), APIRouter()
    auxiliary.register(router, context)
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post('/pooling', json={'model': 'fake-model', 'input': payload_input})

    assert response.status_code == 400
    context.async_engine.async_get_reward_score.assert_not_awaited()


def test_pooling_endpoint_rejects_bool_and_handles_value_error():
    context = _make_context(vocab_size=100)
    router = APIRouter()
    auxiliary.register(router, context)
    pooling_ep = _get_route_endpoint(router, '/pooling')

    resp_bool = asyncio.run(pooling_ep(PoolingRequest.model_construct(model='fake-model', input=[True])))
    assert resp_bool.status_code == 400
    context.async_engine.async_get_reward_score.assert_not_awaited()

    context.async_engine.async_get_reward_score = AsyncMock(side_effect=ValueError('unsupported reward model'))
    resp_err = asyncio.run(pooling_ep(PoolingRequest(model='fake-model', input=[0, 99])))
    assert resp_err.status_code == 400


def test_pooling_endpoint_accepts_valid_token_ids():
    context = _make_context(vocab_size=100)
    app, router = FastAPI(), APIRouter()
    auxiliary.register(router, context)
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post('/pooling', json={'model': 'fake-model', 'input': [[0, 1], [99]]})

    assert response.status_code == 200
    context.async_engine.async_get_reward_score.assert_awaited_once_with([[0, 1], [99]])


@pytest.mark.parametrize('payload_input', [
    [-1],
    [1, -1],
    [0, 100],
])
def test_get_ppl_endpoint_rejects_invalid_token_ids(payload_input):
    context = _make_context(vocab_size=100)
    app, router = FastAPI(), APIRouter()
    auxiliary.register(router, context)
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post('/get_ppl', json={'input': payload_input})

    assert response.status_code == 400
    context.async_engine.async_get_ppl.assert_not_awaited()


def test_get_ppl_endpoint_rejects_bool_and_accepts_valid_token_ids():
    context = _make_context(vocab_size=100)
    router = APIRouter()
    auxiliary.register(router, context)
    get_ppl_ep = _get_route_endpoint(router, '/get_ppl')

    resp_bool = asyncio.run(get_ppl_ep(PPLRequest.model_construct(input=[True, 1])))
    assert resp_bool.status_code == 400
    context.async_engine.async_get_ppl.assert_not_awaited()

    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post('/get_ppl', json={'input': [0, 99]})

    assert response.status_code == 200
    assert response.json() == {'ppl': 1.25}
    context.async_engine.async_get_ppl.assert_awaited_once_with([0, 99])


@pytest.mark.parametrize('bad_json', [
    '{"input_ids": [true]}',
    '{"input_ids": ["1"]}',
    '{"input_ids": [1.0]}',
])
def test_generate_req_input_rejects_coerced_token_ids(bad_json):
    with pytest.raises(ValidationError):
        GenerateReqInput.model_validate_json(bad_json)


@pytest.mark.parametrize('bad_json', [
    '{"model": "m", "messages": [], "input_ids": [true]}',
    '{"model": "m", "messages": [], "input_ids": ["1"]}',
    '{"model": "m", "messages": [], "input_ids": [1.0]}',
])
def test_chat_completion_request_rejects_coerced_token_ids(bad_json):
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate_json(bad_json)


@pytest.mark.parametrize('bad_json', [
    '{"input": [true]}',
    '{"input": [1.0]}',
    '{"input": [[true]]}',
])
def test_pooling_request_rejects_coerced_token_ids(bad_json):
    with pytest.raises(ValidationError):
        PoolingRequest.model_validate_json(bad_json)


def test_pooling_request_preserves_list_of_strings():
    req = PoolingRequest.model_validate_json('{"input": ["123"]}')
    assert req.input == ['123']


@pytest.mark.parametrize('bad_json', [
    '{"input": [true]}',
    '{"input": ["1"]}',
    '{"input": [1.0]}',
])
def test_ppl_request_rejects_coerced_token_ids(bad_json):
    with pytest.raises(ValidationError):
        PPLRequest.model_validate_json(bad_json)


def test_pooling_and_ppl_http_endpoints_reject_bool_via_json():
    context = _make_context(vocab_size=100)
    app, router = FastAPI(), APIRouter()
    auxiliary.register(router, context)
    app.include_router(router)

    with TestClient(app) as client:
        assert client.post('/pooling', json={'model': 'fake-model', 'input': [True]}).status_code == 422
        assert client.post('/pooling', json={'model': 'fake-model', 'input': [-1]}).status_code == 400
        assert client.post('/pooling', json={'model': 'fake-model', 'input': [100]}).status_code == 400
        assert client.post('/pooling', json={'model': 'fake-model', 'input': [0, 99]}).status_code == 200

        assert client.post('/get_ppl', json={'input': [True, 1]}).status_code == 422
        assert client.post('/get_ppl', json={'input': [-1]}).status_code == 400
        assert client.post('/get_ppl', json={'input': [100]}).status_code == 400
        assert client.post('/get_ppl', json={'input': [0, 99]}).status_code == 200
