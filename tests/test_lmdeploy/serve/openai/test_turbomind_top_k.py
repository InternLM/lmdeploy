# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest

from lmdeploy.messages import TURBOMIND_MAX_TOP_K, GenerationConfig, PytorchEngineConfig, TurbomindEngineConfig
from lmdeploy.serve.openai.endpoints.common import validate_request
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, CompletionRequest


def _server_context(engine_config):
    return SimpleNamespace(engine_config=engine_config, async_engine=SimpleNamespace(model_name='fake-model'))


def _no_error(request, server_context):
    return ''


@pytest.mark.parametrize('request_cls,kwargs', [
    (ChatCompletionRequest, dict(messages=[{'role': 'user', 'content': 'hi'}])),
    (CompletionRequest, dict(prompt='hi')),
])
def test_turbomind_rejects_top_k_above_kernel_limit(request_cls, kwargs):
    context = _server_context(TurbomindEngineConfig())

    request = request_cls(model='fake-model', top_k=TURBOMIND_MAX_TOP_K + 1, **kwargs)
    response = validate_request(request, context, _no_error)
    assert response is not None and response.status_code == 400
    assert b'top_k' in response.body

    request = request_cls(model='fake-model', top_k=TURBOMIND_MAX_TOP_K, **kwargs)
    assert validate_request(request, context, _no_error) is None


def test_pytorch_accepts_top_k_above_turbomind_limit():
    context = _server_context(PytorchEngineConfig())
    request = ChatCompletionRequest(model='fake-model',
                                    messages=[{'role': 'user', 'content': 'hi'}],
                                    top_k=TURBOMIND_MAX_TOP_K + 1)
    assert validate_request(request, context, _no_error) is None


def test_turbomind_instance_rejects_top_k_above_kernel_limit():
    from lmdeploy import turbomind
    if not turbomind.is_available():
        pytest.skip('TurboMind extension is not built')
    from lmdeploy.turbomind.turbomind import TurboMindInstance

    with pytest.raises(ValueError, match='top_k'):
        TurboMindInstance._get_generation_config(None, GenerationConfig(top_k=TURBOMIND_MAX_TOP_K + 1))
