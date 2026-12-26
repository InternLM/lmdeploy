import asyncio
import json
from types import SimpleNamespace

from fastapi import APIRouter

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.openai.endpoints.completions import register
from lmdeploy.serve.openai.protocol import CompletionRequest


class _Session:

    async def async_abort(self):
        pass


class _SessionManager:

    def __init__(self):
        self.removed = []

    def has(self, session_id):
        return False

    def remove(self, session):
        self.removed.append(session)


class _RawRequest:

    def __init__(self, payload=None):
        self._payload = payload or {}

    async def json(self):
        return self._payload

    async def is_disconnected(self):
        return False


def test_multi_prompt_preprocessing_is_concurrent_and_fails_as_one_request():

    class _AsyncEngine:
        model_name = 'fake-model'

        def __init__(self):
            self.started = 0
            self.all_started = asyncio.Event()
            self.generate_calls = 0

        async def preprocess(self, prompt, session, **kwargs):
            self.started += 1
            if self.started == 2:
                self.all_started.set()
            await asyncio.wait_for(self.all_started.wait(), timeout=1)
            if prompt == 'bad':
                raise RequestError(ErrorCode.PREPROCESS_FAILED)
            return SimpleNamespace(inputs={'input_ids': [1]}, input_token_len=1)

        def generate(self, request, **kwargs):
            self.generate_calls += 1
            raise AssertionError('generation must not start after a preprocessing failure')

    class _ServerContext:

        def __init__(self):
            self.async_engine = _AsyncEngine()
            self.engine_config = SimpleNamespace(logprobs_mode=None)
            self.session_manager = _SessionManager()
            self.default_gen_config = {}
            self.sessions = []

        def create_session(self, session_id=None):
            session = _Session()
            self.sessions.append(session)
            return session

    async def _run():
        context = _ServerContext()
        router = APIRouter()
        register(router, context)
        endpoint = router.routes[0].endpoint
        response = await endpoint(
            CompletionRequest(
                model='fake-model',
                prompt=['good', 'bad'],
                max_tokens=1,
            ),
            _RawRequest(),
        )
        return response, context

    response, context = asyncio.run(_run())
    body = json.loads(response.body)
    assert response.status_code == 400
    assert body['code'] == 400
    assert context.async_engine.generate_calls == 0
    assert context.session_manager.removed == context.sessions


def test_pretokenized_prompt_normalization_and_routing():
    calls, sids = [], []

    async def _gen(n):
        yield SimpleNamespace(token_ids=[9], response='ok', finish_reason='stop', logprobs=None,
                              cache_block_ids=[], pd_handoff={'v': 4}, input_token_len=n,
                              generate_token_len=1, cached_tokens=0)

    async def _preprocess(prompt, session, **kw):
        ids = list(kw['input_ids'])
        calls.append((prompt, kw.get('input_ids')))
        return SimpleNamespace(inputs={'input_ids': ids}, input_token_len=len(ids))

    ctx = SimpleNamespace(
        async_engine=SimpleNamespace(model_name='fake-model', speculative_config=None,
                                     backend_config=PytorchEngineConfig(role=EngineRole.Prefill),
                                     preprocess=_preprocess,
                                     generate=lambda req, **kw: _gen(req.input_token_len)),
        engine_config=SimpleNamespace(logprobs_mode=None), session_manager=_SessionManager(),
        default_gen_config={}, create_session=lambda sid=None: (sids.append(sid), _Session())[1])
    router = APIRouter()
    register(router, ctx)
    ep = router.routes[0].endpoint

    async def _run():
        resp = await ep(CompletionRequest(model='fake-model', prompt=[101, 102, 103, 104],
                                          max_tokens=2, session_id=42), _RawRequest())
        assert len(resp['choices']) == 1 and resp['usage']['prompt_tokens'] == 4
        assert sids == [42] and calls == [(None, [101, 102, 103, 104])]
        pd_raw = {'pd_prefill': True, 'with_cache': True, 'preserve_cache': True}
        pd_ok = await ep(CompletionRequest(model='fake-model', prompt=[101, 102, 103, 104],
                                           max_tokens=2), _RawRequest(pd_raw))
        assert pd_ok.status_code == 200 and json.loads(pd_ok.body)['prompt_token_ids'] == [101, 102, 103, 104]
        calls.clear()
        batch = await ep(CompletionRequest(model='fake-model', prompt=[[101, 102], [201, 202, 203]],
                                           max_tokens=2), _RawRequest())
        assert len(batch['choices']) == 2 and calls == [(None, [101, 102]), (None, [201, 202, 203])]
        calls.clear()
        for bad, raw in (([[101], [201]], pd_raw), ([], None), ([[]], None), ([True], None), ([101, 'x'], None)):
            bad_resp = await ep(CompletionRequest(model='fake-model', prompt=bad, max_tokens=2), _RawRequest(raw))
            assert bad_resp.status_code == 400
        assert not calls

    asyncio.run(_run())
