# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from openai.types.shared import Reasoning

from lmdeploy.serve.openai.api_server import validation_exception_handler
from lmdeploy.serve.openai.responses import ResponsesRequest, create_responses_router
from lmdeploy.serve.parsers.response_parser import BaseResponseParser
from lmdeploy.serve.parsers.tool_parser.glm47_tool_parser import Glm47ToolParser


@pytest.mark.parametrize('structured', [False, True])
def test_trace_keeps_oversized_terminal_response_success(responses_endpoint, monkeypatch, structured):
    from types import SimpleNamespace

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    from lmdeploy.serve.observability import otel_trace, request_trace
    from lmdeploy.serve.openai.responses import streaming

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, '_tracer', provider.get_tracer('large-responses'))
    monkeypatch.setattr(request_trace, 'ENABLED', True)
    monkeypatch.setattr(otel_trace, 'initialize', lambda: None)
    if not structured:
        monkeypatch.setattr(streaming, 'trace_frame', lambda frame, payload: frame)
    else:
        def reject_reparse(*args):
            raise AssertionError('Structured Responses output must not be decoded again')
        monkeypatch.setattr(request_trace, '_decode_json', reject_reparse)
    _, context = responses_endpoint

    def generate(request, **kwargs):
        async def outputs():
            yield SimpleNamespace(response='x' * (1150 * 1024), token_ids=[1], input_token_len=1,
                                  generate_token_len=1, finish_reason='stop', cached_tokens=0,
                                  logprobs=None, routed_experts=None, cache_block_ids=None, pd_handoff=None)
        return outputs()

    context.async_engine.generate = generate
    app = FastAPI()
    app.include_router(create_responses_router(context))
    try:
        with TestClient(request_trace.RequestTraceMiddleware(app)) as client:
            response = client.post('/v1/responses', json=dict(model='fake-model', input='Hi', stream=True))
        assert response.status_code == 200
        assert 'event: response.completed\n' in response.text
        assert len(response.content) > 1024 * 1024
        span, = exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.OK
        assert span.attributes['lmdeploy.outcome'] == 'success'
    finally:
        provider.shutdown()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('explicit_metadata', [False, True])
def test_http_response_preserves_required_nullable_fields(responses_endpoint, sse_payloads,
                                                         stream, explicit_metadata):
    """Required nullable fields must be present on JSON and every SSE
    response."""
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    payload = dict(model='fake-model', input='Hi', stream=stream)
    expected = dict(access_programs=None, error=None, incomplete_details=None,
                    instructions=None, metadata=None, temperature=None, top_p=None)
    if explicit_metadata:
        values = dict(instructions='Be brief.', metadata={'case': 'nullable'},
                      temperature=0, top_p=1)
        payload.update(values)
        expected.update(values)
    with TestClient(app) as client:
        response = client.post('/v1/responses', json=payload)

    assert response.status_code == 200
    if stream:
        events = sse_payloads([response.text])
        bodies = [event['response'] for event in events if 'response' in event]
        assert [body['status'] for body in bodies] == ['in_progress', 'in_progress', 'completed']
    else:
        bodies = [response.json()]
    for body in bodies:
        for field, value in expected.items():
            assert field in body, f'Required nullable field {field} was omitted'
            assert body[field] == value
        # Absent optional fields should still be omitted.
        assert 'conversation' not in body
    assert bodies[-1]['output'][0]['content'][0]['logprobs'] == []


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('tool_fields', [
    {},
    dict(strict=None, parameters=None),
    dict(strict=False, parameters={}),
    dict(strict=True, parameters={'type': 'object', 'properties': {}, 'additionalProperties': False}),
])
def test_http_function_tools_preserve_required_nullable_fields(responses_endpoint, sse_payloads, stream, tool_fields):
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    tool = dict(type='function', name='get_image', **tool_fields)
    with TestClient(app) as client:
        response = client.post('/v1/responses', json=dict(model='fake-model', input='Hi', stream=stream,
                                                        tools=[tool], tool_choice='none'))
    assert response.status_code == 200
    bodies = ([event['response'] for event in sse_payloads([response.text]) if 'response' in event]
              if stream else [response.json()])
    for body in bodies:
        assert body['tools'][0]['strict'] is tool_fields.get('strict')
        assert body['tools'][0]['parameters'] == tool_fields.get('parameters')
        assert body['tools'][0]['name'] == 'get_image'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('value', [None, False, True])
def test_http_parallel_tool_calls_echoes_effective_default(responses_endpoint, sse_payloads, stream, value):
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    with TestClient(app) as client:
        response = client.post('/v1/responses', json=dict(model='fake-model', input='Hi', stream=stream,
                                                        parallel_tool_calls=value))
    assert response.status_code == 200
    bodies = ([event['response'] for event in sse_payloads([response.text]) if 'response' in event]
              if stream else [response.json()])
    for body in bodies:
        assert body['parallel_tool_calls'] is (value is not False)


def test_http_streaming_text_parts_include_required_logprobs(responses_endpoint, sse_payloads):
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    with TestClient(app) as client:
        response = client.post('/v1/responses', json=dict(model='fake-model', input='Hi', stream=True))

    assert response.status_code == 200
    events = sse_payloads([response.text])
    parts = [event['part'] for event in events if event['type'] in
             ('response.content_part.added', 'response.content_part.done')]
    assert len(parts) == 2
    for part in parts:
        assert part['logprobs'] == []
    text_events = [event for event in events if event['type'] in
                   ('response.output_text.delta', 'response.output_text.done')]
    assert len(text_events) == 2
    for event in text_events:
        assert event['logprobs'] == []
    done = next(event['item'] for event in events if event['type'] == 'response.output_item.done')
    assert done['content'][0]['logprobs'] == []


@pytest.mark.parametrize('stream', [False, True])
def test_http_unknown_content_is_rejected_with_its_location(responses_endpoint, stream):
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    payload = dict(model='fake-model', stream=stream, input=[
        dict(role='assistant', content='History'),
        dict(role='user', content=[dict(type='input_text', text='Keep this'), dict(type='unsupported_probe')]),
    ])
    with TestClient(app) as client:
        response = client.post('/v1/responses', json=payload)

    assert response.status_code == 400
    assert response.headers['content-type'].startswith('application/json')
    error = response.json()['error']
    assert error['type'] == 'invalid_request_error'
    assert error['param'] == 'input'
    assert 'unsupported_probe' in error['message']
    assert 'input[1].content[1]' in error['message']
    assert context.async_engine.prompt is None
    assert context.sessions == []


@pytest.mark.parametrize(
    ('field_name', 'value'),
    [
        pytest.param('temperature', -0.1, id='temperature-below-range'),
        pytest.param('temperature', 2.1, id='temperature-above-range'),
        pytest.param('top_p', -0.1, id='top-p-below-range'),
        pytest.param('top_p', 1.1, id='top-p-above-range'),
        pytest.param('top_k', -2, id='top-k-below-minus-one'),
        pytest.param('min_p', -0.1, id='min-p-below-range'),
        pytest.param('min_p', 1.1, id='min-p-above-range'),
    ],
)
def test_responses_rejects_invalid_sampling_parameter(
        responses_endpoint, fake_raw_request, field_name, value):
    endpoint, _ = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(model='fake-model', input='Hi', **{field_name: value}),
            fake_raw_request,
        ))

    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == field_name


@pytest.mark.parametrize('top_k', [-1, 0, 20])
def test_responses_normalizes_top_k_override(responses_endpoint, fake_raw_request, top_k):
    endpoint, context = responses_endpoint
    context.default_gen_config = {'top_k': 10}
    response = asyncio.run(endpoint(
        ResponsesRequest(model='fake-model', input='Hi', top_k=top_k), fake_raw_request))

    assert response['output_text'] == 'ok'
    config = context.async_engine.preprocess_kwargs['gen_config']
    assert config.top_k == max(0, top_k)
    assert config.temperature == 1.0


def test_responses_rejects_empty_input_list(responses_endpoint,
                                            fake_raw_request):
    endpoint, _ = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(model='fake-model', input=[]),
            fake_raw_request,
        ))

    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'input'


def test_responses_tool_validation_uses_tools_error_param(
        responses_endpoint, fake_raw_request):
    endpoint, _ = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(
                model='fake-model',
                input='Hi',
                tools=[{
                    'type': 'function',
                }],
            ),
            fake_raw_request,
        ))

    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'tools'


def test_responses_tool_choice_validation_uses_tool_choice_error_param(
        responses_endpoint, fake_raw_request):
    endpoint, _ = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(
                model='fake-model',
                input='Hi',
                tools=[{
                    'type': 'function',
                    'name': 'search',
                }],
                tool_choice={
                    'type': 'function',
                    'name': 'missing',
                },
            ),
            fake_raw_request,
        ))

    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'tool_choice'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('options', [{}, {'tools': []}, {'tool_choice': 'auto'}])
def test_responses_without_tools_preserve_tool_markup(responses_endpoint, fake_raw_request, sse_payloads,
                                                       stream, options):
    class Parser(BaseResponseParser):
        tool_parser_cls = Glm47ToolParser

    endpoint, context = responses_endpoint
    context.response_parser_cls = Parser
    original_generate = context.async_engine.generate
    markup = '<tool_call>get_weather</tool_call>'

    async def generate(*args, **kwargs):
        async for result in original_generate(*args, **kwargs):
            result.response = markup
            yield result

    context.async_engine.generate = generate

    async def run():
        request = ResponsesRequest(model='fake-model', input='Hi', stream=stream, **options)
        response = await endpoint(request, fake_raw_request)
        if stream:
            events = sse_payloads([event async for event in response.body_iterator])
            assert ''.join(e['delta'] for e in events if e['type'] == 'response.output_text.delta') == markup
            return next(e['response'] for e in events if e['type'] == 'response.completed')
        return response

    result = asyncio.run(run())
    assert result['tool_choice'] == 'auto'
    assert result['tools'] == []
    assert [item['type'] for item in result['output']] == ['message']
    assert result['output'][0]['content'][0]['text'] == markup


def test_responses_tool_choice_none_does_not_require_tool_parser(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(
                model='fake-model',
                input='Hi',
                tools=[{
                    'type': 'function',
                    'name': 'search',
                }],
                tool_choice='none',
            ),
            fake_raw_request,
        ))

    assert response['output_text'] == 'ok'
    assert context.async_engine.preprocess_kwargs['tools'] is None


def test_responses_tools_require_tool_parser(responses_endpoint,
                                             fake_raw_request):
    endpoint, _ = responses_endpoint
    response = asyncio.run(
        endpoint(
            ResponsesRequest(
                model='fake-model',
                input='Hi',
                tools=[{
                    'type': 'function',
                    'name': 'search',
                }],
            ),
            fake_raw_request,
        ))

    assert response.status_code == 400
    body = json.loads(response.body)
    assert body['error']['param'] == 'tools'
    assert '--tool-call-parser' in body['error']['message']


def test_responses_non_streaming_cleans_up_session(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint

    response = asyncio.run(
        endpoint(ResponsesRequest(model='fake-model', input='Hi'),
                 fake_raw_request))

    assert response['output_text'] == 'ok'
    assert context.async_engine.session_mgr.removed == context.sessions


def test_responses_non_streaming_reports_reasoning_tokens(
        responses_endpoint, fake_raw_request, passthrough_response_parser_cls):
    class _ReasoningResponseParser(passthrough_response_parser_cls):
        reasoning_tokens = 3

    endpoint, context = responses_endpoint
    context.response_parser_cls = _ReasoningResponseParser

    response = asyncio.run(
        endpoint(ResponsesRequest(model='fake-model', input='Hi'),
                 fake_raw_request))

    assert response['usage']['output_tokens_details']['reasoning_tokens'] == 3


def test_responses_non_streaming_disconnect_cleans_up_session(
        responses_endpoint):
    class _DisconnectedRawRequest:

        async def json(self):
            return {}

        async def is_disconnected(self):
            return True

    endpoint, context = responses_endpoint

    response = asyncio.run(
        endpoint(ResponsesRequest(model='fake-model', input='Hi'),
                 _DisconnectedRawRequest()))

    assert response.status_code == 400
    assert context.sessions[0].aborted is True
    assert context.async_engine.session_mgr.removed == context.sessions


def test_responses_streaming_cleans_up_session(responses_endpoint,
                                               fake_raw_request):
    endpoint, context = responses_endpoint

    async def _collect_stream():
        response = await endpoint(
            ResponsesRequest(model='fake-model', input='Hi', stream=True),
            fake_raw_request)
        return [event async for event in response.body_iterator]

    events = asyncio.run(_collect_stream())

    assert any('event: response.completed' in event for event in events)
    assert context.async_engine.session_mgr.removed == context.sessions


def test_responses_unconsumed_streaming_response_cleans_up_session(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint

    async def _close_without_consuming():
        response = await endpoint(
            ResponsesRequest(model='fake-model', input='Hi', stream=True),
            fake_raw_request)
        await response.close()

    asyncio.run(_close_without_consuming())

    assert context.async_engine.session_mgr.removed == context.sessions


def test_responses_uses_parser_adjusted_messages_for_generation(
        responses_endpoint, fake_raw_request, passthrough_response_parser_cls):

    class _AdjustingResponseParser(passthrough_response_parser_cls):

        adjusted_messages = [{'role': 'user', 'content': 'adjusted'}]

        def __init__(self, request):
            super().__init__(request)
            self.request.messages = self.adjusted_messages

    endpoint, context = responses_endpoint
    context.response_parser_cls = _AdjustingResponseParser

    response = asyncio.run(
        endpoint(ResponsesRequest(model='fake-model', input='original'),
                 fake_raw_request))

    assert response['output_text'] == 'ok'
    assert context.async_engine.prompt is _AdjustingResponseParser.adjusted_messages


def test_responses_rejects_non_string_text_content_parts(
        responses_endpoint, fake_raw_request):
    request = ResponsesRequest(
        model='fake-model',
        input=[{
            'type': 'message',
            'role': 'user',
            'content': [{
                'type': 'input_text',
                'text': 123,
            }],
        }],
    )

    endpoint, _ = responses_endpoint
    response = asyncio.run(endpoint(request, fake_raw_request))

    assert response.status_code == 400
    body = json.loads(response.body)
    assert body['error']['param'] == 'input'
    assert 'Expected string' in body['error']['message']


def test_responses_forwards_repetition_penalty(responses_endpoint,
                                               fake_raw_request):
    endpoint, context = responses_endpoint
    request = ResponsesRequest(
        model='fake-model',
        input='Hi',
        repetition_penalty=1.1,
    )

    response = asyncio.run(endpoint(request, fake_raw_request))

    assert response['output_text'] == 'ok'
    assert context.async_engine.preprocess_kwargs[
        'gen_config'].repetition_penalty == 1.1


def test_responses_preserves_unspecified_generation_bool_defaults(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint
    context.default_gen_config = {
        'ignore_eos': True,
        'skip_special_tokens': False,
        'include_stop_str_in_output': True,
    }

    response = asyncio.run(
        endpoint(ResponsesRequest(model='fake-model', input='Hi'),
                 fake_raw_request))

    gen_config = context.async_engine.preprocess_kwargs['gen_config']
    assert response['output_text'] == 'ok'
    assert gen_config.ignore_eos is True
    assert gen_config.skip_special_tokens is False
    assert gen_config.include_stop_str_in_output is True


def test_responses_forwards_explicit_generation_bool_fields(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint
    context.default_gen_config = {
        'ignore_eos': True,
        'skip_special_tokens': False,
        'include_stop_str_in_output': True,
    }

    response = asyncio.run(
        endpoint(
            ResponsesRequest(
                model='fake-model',
                input='Hi',
                ignore_eos=False,
                skip_special_tokens=True,
                include_stop_str_in_output=False,
            ),
            fake_raw_request,
        ))

    gen_config = context.async_engine.preprocess_kwargs['gen_config']
    assert response['output_text'] == 'ok'
    assert gen_config.ignore_eos is False
    assert gen_config.skip_special_tokens is True
    assert gen_config.include_stop_str_in_output is False


def test_responses_parser_request_uses_max_completion_tokens(
        responses_endpoint, fake_raw_request, passthrough_response_parser_cls):
    endpoint, _ = responses_endpoint
    request = ResponsesRequest(model='fake-model',
                               input='Hi',
                               max_output_tokens=17)

    asyncio.run(endpoint(request, fake_raw_request))

    assert passthrough_response_parser_cls.last_request.max_completion_tokens == 17


def test_responses_engine_error_is_not_returned_as_bad_request(
        responses_endpoint, fake_raw_request):
    endpoint, context = responses_endpoint

    def _generate(_request, **kwargs):
        async def _generator():
            if False:
                yield None
            raise RuntimeError('engine exploded')

        return _generator()

    context.async_engine.generate = _generate

    with pytest.raises(RuntimeError, match='engine exploded'):
        asyncio.run(endpoint(ResponsesRequest(model='fake-model', input='Hi'), fake_raw_request))


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('arch, effort, resolved_effort', [
    (None, None, None),
    ('Glm5NextForConditionalGeneration', 'none', None),
    (None, 'low', 'low'),
    (None, 'medium', 'medium'),
    (None, 'high', 'high'),
    ('Glm5NextForConditionalGeneration', 'medium', 'high'),
    ('Glm5NextForConditionalGeneration', 'xhigh', 'max'),
    ('Glm5NextForConditionalGeneration', 'ultra', 'max'),
])
def test_responses_forwards_reasoning_effort(
        responses_endpoint, fake_raw_request, sse_payloads, stream, arch, effort, resolved_effort):
    endpoint, context = responses_endpoint
    context.async_engine.arch = arch
    options = {} if effort is None else {'reasoning': {'effort': effort}}

    async def run():
        response = await endpoint(
            ResponsesRequest(model='fake-model', input='Hi', stream=stream, **options), fake_raw_request)
        if stream:
            return [event async for event in response.body_iterator]
        return response

    result = asyncio.run(run())
    kwargs = context.async_engine.preprocess_kwargs
    assert kwargs['reasoning_effort'] == resolved_effort
    assert kwargs['chat_template_kwargs'] == (None if effort is None else {'enable_thinking': effort != 'none'})
    if stream:
        result = next(event['response'] for event in sse_payloads(result) if event['type'] == 'response.completed')
    assert (result.get('reasoning') or {}).get('effort') == effort


@pytest.mark.parametrize('stream', [False, True])
def test_responses_preserves_cached_tokens(responses_endpoint, fake_raw_request, sse_payloads, stream):
    endpoint, context = responses_endpoint
    original_generate = context.async_engine.generate

    def generate(request, **kwargs):
        async def results():
            async for result in original_generate(request, **kwargs):
                result.input_token_len = 2580
                result.cached_tokens = 2048
                yield result
        return results()

    context.async_engine.generate = generate

    async def run():
        response = await endpoint(
            ResponsesRequest(model='fake-model', input='Hi', stream=stream), fake_raw_request)
        if stream:
            events = sse_payloads([event async for event in response.body_iterator])
            return next(e['response'] for e in events if e['type'] == 'response.completed')
        return response

    result = asyncio.run(run())
    assert result['usage']['input_tokens'] == 2580
    assert result['usage']['input_tokens_details']['cached_tokens'] == 2048
    assert result['usage']['total_tokens'] == 2581


@pytest.mark.parametrize('effort', ['minimal', 'xhigh', 'ultra'])
def test_responses_rejects_unsupported_reasoning_effort(responses_endpoint, fake_raw_request, effort):
    endpoint, context = responses_endpoint
    response = asyncio.run(endpoint(
        ResponsesRequest(model='fake-model', input='Hi', reasoning={'effort': effort}), fake_raw_request))
    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'reasoning.effort'
    assert context.async_engine.preprocess_kwargs is None


@pytest.mark.parametrize('effort', ['bogus', 7])
def test_http_invalid_reasoning_effort_reports_request_field(responses_endpoint, effort):
    _, context = responses_endpoint
    app = FastAPI()
    app.include_router(create_responses_router(context))
    app.add_exception_handler(RequestValidationError, validation_exception_handler)

    with TestClient(app) as client:
        response = client.post('/v1/responses', json=dict(model='fake-model', input='Hi', reasoning={'effort': effort}))

    assert response.status_code == 400
    error = response.json()['error']
    assert error['type'] == 'invalid_request_error'
    assert error['message'].startswith('reasoning.effort:')
    assert context.async_engine.preprocess_kwargs is None


def test_responses_accepts_sdk_reasoning_instance():
    reasoning = Reasoning(effort='medium', summary='auto', provider_hint='custom')
    request = ResponsesRequest(model='fake-model', input='Hi', reasoning=reasoning)

    assert request.reasoning.model_dump(exclude_unset=True) == reasoning.model_dump(exclude_unset=True)
