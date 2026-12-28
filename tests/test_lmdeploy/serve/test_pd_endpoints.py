# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise the shared PD contract through each public HTTP endpoint."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig, TurbomindEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole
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
        speculative_config = None
        chat_template = None
        tokenizer = SimpleNamespace(model=SimpleNamespace(model=None))

        def __init__(self):
            self.backend_config = PytorchEngineConfig(role=EngineRole.Decode)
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
    engine.backend_config.role = EngineRole.Prefill
    prefill = client.post(path, json=dict(payload, pd_prefill=True, with_cache=True, preserve_cache=True))
    assert prefill.status_code == 200, prefill.text
    assert prefill.json() == dict(pd_handoff=HANDOFF, prompt_token_ids=[1, 2, 3])
    assert engine.calls[-1]['gen_config'].max_new_tokens == 8
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1,
                     handoff=HANDOFF, prompt_token_ids=[1, 2, 3])
    engine.backend_config.role = EngineRole.Decode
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


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/messages'])
@pytest.mark.parametrize('submitted', [[1, 7, 3], [2, 7, 7]])
def test_expanded_decode_rejects_different_submitted_ids_before_stream(api, path, submitted):
    client, engine = api
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1,
                     handoff=dict(HANDOFF, multimodal_spans=[(1, 3, 'image', 'hash')]),
                     prompt_token_ids=[1, 7, 7])
    payload = dict(model='model', messages=[], image_data=['unused.png'], max_tokens=3, stream=True,
                   image_tokens_expanded=True, migration_request=migration)
    response = client.post(path, json=dict(payload, input_ids=submitted))
    assert response.status_code == 400 and 'handoff prompt_token_ids' in response.text
    assert not engine.calls and not engine.session_mgr.sessions
    assert client.post(path, json=dict(payload, input_ids=[1, 7, 7])).status_code == 200


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/messages'])
@pytest.mark.parametrize('images,modalities,valid', [
    ('a.png', ['image', 'image'], False),
    (['a.png', 'b.png', 'c.png'], ['image', 'image'], False),
    (['a.png', 'b.png'], ['image', 'video'], False),
    (['a.png', 'b.png'], ['image', 'image'], True),
    ({'url': 'a.png'}, ['image'], True),
])
def test_expanded_decode_checks_handoff_images_before_stream(api, monkeypatch, path, images, modalities, valid):
    client, engine = api
    ids = [7, 1, 7] if len(modalities) == 2 else [7, 1, 2]
    spans = [(2 * i, 2 * i + 1, modality, 'hash') for i, modality in enumerate(modalities)]
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1,
                     handoff=dict(HANDOFF, multimodal_spans=spans), prompt_token_ids=ids)
    if not valid:
        monkeypatch.setattr(engine.session_mgr, 'get', lambda *_: pytest.fail('Created a Decode session'))
    res = client.post(path, json=dict(model='model', messages=[], image_data=images, input_ids=ids, stream=True,
                                      max_tokens=3, image_tokens_expanded=True, migration_request=migration))
    if valid:
        assert res.status_code == 200 and res.headers['content-type'].startswith('text/event-stream')
    else:
        assert res.status_code == 400 and res.headers['content-type'].startswith('application/json')
        assert 'image span' in res.text and not engine.calls


@pytest.mark.parametrize('path,payload', CASES)
def test_invalid_pd_control_never_starts_generation(api, path, payload):
    client, engine = api
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1, handoff=HANDOFF)
    controls = [dict(pd_prefill=True), dict(migration_request={'protocol': 2}), dict(preserve_cache='yes')]
    controls.extend(dict(migration_request=dict(migration, prompt_token_ids=ids)) for ids in ([], [1, 2], [1, 2, 3, 4]))
    for control in controls:
        response = client.post(path, json=dict(model='model', **payload, **control))
        assert response.status_code == 400, response.text
        error = response.json()['error'] if path in ('/v1/messages', '/v1/responses') else response.json()
        assert error['type'] == 'invalid_request_error'
    assert not engine.calls and not engine.session_mgr.sessions


@pytest.mark.parametrize('path,payload', CASES[:2])
def test_pd_prefill_rejects_multiple_choices(api, path, payload):
    client, engine = api
    engine.backend_config.role = EngineRole.Prefill
    request = dict(model='model', **payload, pd_prefill=True, with_cache=True, preserve_cache=True, n=2)
    response = client.post(path, json=request)
    assert response.status_code == 400, response.text
    assert not engine.calls and not engine.session_mgr.sessions


@pytest.mark.parametrize('path,payload', CASES[2:])
def test_native_pd_rejects_unowned_cache_and_legacy_migration(api, path, payload):
    client, engine = api
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1)
    for control in (dict(with_cache=True), dict(preserve_cache=True), dict(migration_request=migration)):
        response = client.post(path, json=dict(model='model', **payload, **control))
        assert response.status_code == 400, response.text
        assert response.json()['error']['type'] == 'invalid_request_error'
    assert not engine.calls and not engine.session_mgr.sessions


@pytest.mark.parametrize('path,payload', CASES)
def test_pd_rejects_wrong_worker_before_creating_session(api, path, payload, monkeypatch):
    client, engine = api
    monkeypatch.setattr(engine.session_mgr, 'get', lambda *args, **kwargs: pytest.fail('Created a PD session'))
    prefill = dict(pd_prefill=True, with_cache=True, preserve_cache=True)
    migration = dict(migration_request=dict(protocol=2, remote_engine_id='prefill', remote_session_id=1,
                                             is_dummy_prefill=True))
    for config, control in ((PytorchEngineConfig(role=EngineRole.Hybrid), migration),
                            (PytorchEngineConfig(role=EngineRole.Prefill), migration),
                            (PytorchEngineConfig(role=EngineRole.Decode), prefill),
                            (TurbomindEngineConfig(), prefill)):
        engine.backend_config = config
        response = client.post(path, json=dict(model='model', **payload, **control))
        assert response.status_code == 400, response.text
        assert 'requires a PyTorch' in response.text
    assert not engine.calls and not engine.session_mgr.sessions


@pytest.mark.parametrize('path,payload', CASES[2:])
def test_native_pd_accepts_text_fallback_and_dummy_decode(api, path, payload):
    client, engine = api
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1)
    for extra in (dict(handoff=HANDOFF), dict(is_dummy_prefill=True)):
        response = client.post(path, json=dict(model='model', **payload, migration_request=dict(migration, **extra)))
        assert response.status_code == 200, response.text
        assert engine.calls[-1]['messages'] and engine.calls[-1]['input_ids'] is None
        assert not engine.session_mgr.sessions
    engine.backend_config.role = EngineRole.Hybrid
    assert client.post(path, json=dict(model='model', **payload)).status_code == 200


@pytest.mark.parametrize('path,payload', CASES)
def test_mtp_decode_rejects_dummy_without_handoff(api, path, payload):
    client, engine = api
    engine.speculative_config = SpeculativeConfig(method='deepseek_mtp', num_speculative_tokens=5)
    migration = dict(protocol=2, remote_engine_id='dummy:dummy', remote_session_id=0, is_dummy_prefill=True)
    with patch.object(engine.session_mgr, 'get', wraps=engine.session_mgr.get) as get_session:
        response = client.post(path, json=dict(model='model', **payload, migration_request=migration))
    assert response.status_code == 400, response.text
    assert 'handoff' in response.text
    get_session.assert_not_called()
    assert not engine.calls


@pytest.mark.parametrize('path,payload', CASES[:2])
def test_legacy_cache_ownership_and_migration_remain_supported(api, path, payload):
    client, engine = api
    response = client.post(path, json=dict(model='model', **payload, with_cache=True, preserve_cache=True))
    assert response.status_code == 200, response.text
    assert isinstance(response.json()['cache_session_id'], int)
    migration = dict(protocol=2, remote_engine_id='prefill', remote_session_id=1, remote_block_ids=[0])
    response = client.post(path, json=dict(model='model', **payload, migration_request=migration))
    assert response.status_code == 200, response.text
    assert not engine.session_mgr.sessions

    engine.speculative_config = SpeculativeConfig(method='deepseek_mtp')
    response = client.post(path, json=dict(model='model', **payload, migration_request=migration))
    assert response.status_code == 400, response.text
    assert 'handoff' in response.text
