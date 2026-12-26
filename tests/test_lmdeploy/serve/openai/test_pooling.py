# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import APIRouter

from lmdeploy.serve.openai.endpoints.auxiliary import register
from lmdeploy.serve.openai.protocol import PoolingRequest


def test_pooling_model_validation():
    engine = SimpleNamespace(model_name='reward',
                             async_get_reward_score=AsyncMock(
                                 return_value=[0.125]))
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    pooling = next(r.endpoint for r in router.routes if r.path == '/pooling')

    result = asyncio.run(pooling(PoolingRequest(model='unknown', input=[1])))
    assert result.status_code == 404
    engine.async_get_reward_score.assert_not_awaited()

    for model in (None, engine.model_name):
        result = asyncio.run(pooling(PoolingRequest(model=model, input=[1])))
        assert result['model'] == engine.model_name
        assert result['data'][0]['data'] == 0.125
