# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise output limits through all chat-like HTTP routes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from lmdeploy.model import BaseChatTemplate
from lmdeploy.serve.anthropic.router import create_anthropic_router
from lmdeploy.serve.core.async_engine import AsyncEngine, GenOut
from lmdeploy.serve.core.generation_config import OutputTokenLimits
from lmdeploy.serve.managers import SessionManager
from lmdeploy.serve.observability import otel_trace, request_trace
from lmdeploy.serve.openai.api_server import ServerContext, _TracingFastAPI
from lmdeploy.serve.openai.endpoints import create_openai_router
from lmdeploy.serve.openai.protocol import DeltaMessage
from lmdeploy.serve.openai.responses import create_responses_router


class _Engine(AsyncEngine):

    def __init__(self, prompt_len):
        self.arch = 'Glm5NextForConditionalGeneration'
        self.backend = 'pytorch'
        self.model_name = 'test-model'
        self.backend_config = SimpleNamespace(adapters=[], enable_prefix_caching=False)
        self.chat_template = BaseChatTemplate()
        self.session_mgr = SessionManager()
        self.epoch = 0
        self.session_len = 32
        self.tokenizer = SimpleNamespace(eos_token_id=2, model=SimpleNamespace(model=None))
        self.stop_words = [2]
        self.hf_gen_cfg = {}
        self.prompt_processor = SimpleNamespace(
            get_prompt_input=AsyncMock(return_value={'input_ids': [1] * prompt_len}))
        self.request_logger = Mock()
        self.generated_limits = []

    @request_trace.trace_generate
    async def generate(self, request, **kwargs):
        limit = request.gen_config.max_new_tokens
        self.generated_limits.append(limit)
        yield GenOut(response='reasoning', input_token_len=request.input_token_len, generate_token_len=limit,
                     finish_reason='length', token_ids=[3] * limit)


class _ReasoningParser:
    tool_parser_cls = tool_parser = None

    def __init__(self, request):
        self.request = request
        self.reasoning_tokens = None

    def stream_chunk(self, text, token_ids, **kwargs):
        self.reasoning_tokens = len(token_ids)
        return [(DeltaMessage(reasoning_content=text), False)]

    def parse_complete(self, text, token_ids):
        self.reasoning_tokens = len(token_ids)
        return None, None, text


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(('path', 'request_limits', 'prompt_len', 'requested', 'effective'), [
    ('/v1/messages', {'max_tokens': 12}, 24, 12, 8),
    ('/v1/responses', {'max_output_tokens': 12}, 8, 12, 8),
    ('/v1/chat/completions', {'max_tokens': 2, 'max_completion_tokens': 12}, 8, 12, 8),
    ('/v1/responses', {}, 8, None, 5),
    ('/v1/chat/completions', {}, 8, None, 5),
    ('/v1/chat/completions', {'max_tokens': 12}, 29, 12, 3),
    ('/v1/responses', {'max_output_tokens': 2}, 8, 2, 2),
])
def test_chat_output_limits_and_trace(monkeypatch, path, request_limits, prompt_len, requested, effective, stream):
    pytest.importorskip('opentelemetry.sdk')
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, '_tracer', provider.get_tracer('output-limits-test'))
    monkeypatch.setattr(request_trace, 'ENABLED', True)
    monkeypatch.setattr(request_trace, 'get_writer', lambda: None)
    records = {}
    monkeypatch.setattr(request_trace, 'emit', lambda event, rid, **attrs: records.update({event: attrs}))

    context = ServerContext()
    context.async_engine = _Engine(prompt_len)
    context.response_parser_cls = _ReasoningParser
    context.output_token_limits = OutputTokenLimits(max_output_tokens=8, default_max_output_tokens=5)
    app = _TracingFastAPI()
    app.include_router(create_openai_router(context))
    app.include_router(create_anthropic_router(context))
    app.include_router(create_responses_router(context))
    payload = dict(model='test-model', stream=stream, **request_limits)
    if path == '/v1/responses':
        payload['input'] = 'test'
    else:
        payload['messages'] = [dict(role='user', content='test')]
    try:
        with TestClient(app) as client:
            response = client.post(path, json=payload, headers={'anthropic-version': '2023-06-01'})
        assert response.status_code == 200, response.text
        assert context.async_engine.generated_limits == [effective]
        inference = next(span for span in exporter.get_finished_spans() if span.name == 'inference')
        assert inference.attributes.get('lmdeploy.requested_max_output_tokens') == requested
        assert inference.attributes['lmdeploy.max_output_tokens'] == effective
        assert inference.attributes['gen_ai.usage.input_tokens'] == prompt_len
        assert inference.attributes['gen_ai.usage.output_tokens'] == effective
        assert inference.attributes['lmdeploy.reasoning_tokens'] == effective
        assert inference.attributes['lmdeploy.finish_reason'] == 'length'
        http = next(span for span in exporter.get_finished_spans() if span.name == 'llm_request')
        assert http.attributes['lmdeploy.reasoning_tokens'] == effective
        assert records['engine_request_finished']['requested_max_output_tokens'] == requested
        assert records['engine_request_finished']['max_output_tokens'] == effective
        assert records['request_finished']['reasoning_tokens'] == effective
    finally:
        provider.shutdown()
