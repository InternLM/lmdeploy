# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter

from lmdeploy.serve.openai.endpoints.auxiliary import register
from lmdeploy.serve.openai.protocol import PoolingRequest


def _make_pooling_endpoint():
    engine = SimpleNamespace(
        model_name='reward',
        async_get_reward_score=AsyncMock(return_value=[0.25]),
    )
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    pooling = next(r.endpoint for r in router.routes if r.path == '/pooling')
    return pooling, engine


@pytest.mark.parametrize('dimensions', [0, -1, 128])
def test_pooling_rejects_dimensions(dimensions):
    pooling, engine = _make_pooling_endpoint()

    result = asyncio.run(
        pooling(PoolingRequest(model='reward', input=[1, 2], dimensions=dimensions)))

    assert result.status_code == 400
    payload = json.loads(result.body)
    assert 'dimensions' in payload['message']
    engine.async_get_reward_score.assert_not_awaited()


def test_pooling_rejects_base64_encoding_format():
    pooling, engine = _make_pooling_endpoint()

    result = asyncio.run(
        pooling(
            PoolingRequest(model='reward',
                           input=[1, 2],
                           encoding_format='base64')))

    assert result.status_code == 400
    payload = json.loads(result.body)
    assert 'encoding_format' in payload['message']
    engine.async_get_reward_score.assert_not_awaited()


def test_pooling_accepts_default_float_encoding_without_dimensions():
    pooling, engine = _make_pooling_endpoint()

    result = asyncio.run(
        pooling(
            PoolingRequest(model='reward',
                           input=[1, 2],
                           encoding_format='float',
                           dimensions=None)))

    assert result['model'] == 'reward'
    assert result['data'][0]['data'] == 0.25
    engine.async_get_reward_score.assert_awaited_once_with([[1, 2]])
