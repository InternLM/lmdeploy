# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise the shared PD contract through each public HTTP endpoint."""

from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from lmdeploy.serve.anthropic import create_anthropic_router
from lmdeploy.serve.managers import SessionManager
from lmdeploy.serve.openai.api_server import ServerContext
from lmdeploy.serve.openai.chat_completions import register as register_chat
from lmdeploy.serve.openai.endpoints.completions import register as register_completion
from lmdeploy.serve.openai.protocol import DeltaMessage
from lmdeploy.serve.openai.responses import create_responses_router

HANDOFF = dict(version=4, transfer_id='transfer', engine_epoch='epoch', session_id=1,
               cache_schema='schema', prompt_digest='digest', prompt_token_count=3, valid_token_count=3,
               first_token_id=9, random_seed=7, random_offset=4, block_size=16, block_ids=[0])
CASES = [
    ('/v1/chat/completions', dict(messages=[dict(role='user', content='Hi')], max_tokens=8)),
    ('/v1/completions', dict(prompt='Hi', max_tokens=8)),
    ('/v1/responses', dict(input='Hi', max_output_tokens=8)),
    ('/v1/messages', dict(messages=[dict(role='user', content='Hi')], max_tokens=8)),
]


@pytest.fixture
def api():
    class Parser:
        tool_parser_cls = None
        tool_parser = None
        reasoning_tokens = 0

        def __init__(self, request):
            self.request = request

        def parse_complete(self, text, token_ids, **kwargs):
            assert not engine.calls[-1]['gen_config'].pd_prefill
            return text, None, None

        def stream_chunk(self, text, token_ids, **kwargs):
            return [(DeltaMessage(content=text), False)]

    class Engine:
        model_name = 'model'
        epoch = 0
        chat_template = None
        backend_config = SimpleNamespace(adapters=[], logprobs_mode=None)
        tokenizer = SimpleNamespace(model=SimpleNamespace(model=None))

        def __init__(self):
            self.session_mgr = SessionManager()
            self.calls = []

        async def preprocess(self, messages, session, **kwargs):
            self.calls.append(dict(messages=messages, **kwargs))
            return SimpleNamespace(session=session, inputs={'input_ids': [1, 2, 3]}, gen_config=kwargs['gen_config'])

        async def generate(self, prepared, **kwargs):
            yield SimpleNamespace(response='ok', token_ids=[9], input_token_len=3, generate_token_len=1,
                                  finish_reason='stop', cached_tokens=0, logprobs=None, routed_experts=None,
                                  cache_block_ids=None, pd_handoff=HANDOFF if prepared.gen_config.pd_prefill else None)

    engine = Engine()
    context = ServerContext()
    context.async_engine, context.response_parser_cls = engine, Parser
    router = APIRouter()
    register_chat(router, context)
    register_completion(router, context)
    app = FastAPI()
    app.include_router(router)
    app.include_router(create_responses_router(context))
    app.include_router(create_anthropic_router(context))
    with TestClient(app, headers={'anthropic-version': '2023-06-01'}) as client:
        yield client, engine


@pytest.mark.parametrize('path,payload', CASES)
def test_prefill_and_decode_keep_native_protocol(api, path, payload):
    client, engine = api
    payload = dict(model='model', **payload)
    prefill = client.post(path, json=dict(payload, pd_prefill=True, with_cache=True, preserve_cache=True))
    assert prefill.status_code == 200, prefill.text
    assert prefill.json() == dict(pd_handoff=HANDOFF, prompt_token_ids=[1, 2, 3])
    assert engine.calls[-1]['gen_config'].max_new_tokens == 8
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1,
                     handoff=HANDOFF, prompt_token_ids=[1, 2, 3])
    for stream in (False, True):
        response = client.post(path, json=dict(payload, stream=stream, migration_request=migration))
        assert response.status_code == 200, response.text
        call = engine.calls[-1]
        assert call['messages'] is None and call['input_ids'] == [1, 2, 3]
        assert call['gen_config'].migration_request.prompt_token_ids is None
        assert not engine.session_mgr.sessions
        assert 'pd_handoff' not in response.text
        if stream:
            terminal = {'/v1/responses': 'event: response.completed', '/v1/messages': 'event: message_stop'}
            assert terminal.get(path, 'data: [DONE]') in response.text
        else:
            field = {'/v1/responses': 'output', '/v1/messages': 'content'}.get(path, 'choices')
            assert field in response.json()


@pytest.mark.parametrize('path,payload', CASES)
def test_invalid_pd_control_never_starts_generation(api, path, payload):
    client, engine = api
    for control in (dict(pd_prefill=True), dict(migration_request={'protocol': 2}), dict(preserve_cache='yes')):
        response = client.post(path, json=dict(model='model', **payload, **control))
        assert response.status_code == 400, response.text
        error = response.json()['error'] if path in ('/v1/messages', '/v1/responses') else response.json()
        assert error['type'] == 'invalid_request_error'
    assert not engine.calls and not engine.session_mgr.sessions
