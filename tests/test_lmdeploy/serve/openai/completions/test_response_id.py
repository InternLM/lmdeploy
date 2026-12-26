# Tests for the /v1/completions response ``id``: OpenAI documents it as a
# unique identifier for the completion, and /v1/chat/completions already
# returns a fresh ``chatcmpl-*`` id per request. The completions endpoint
# must not reuse the request ``session_id`` (``-1`` by default) as the id,
# and every chunk of one stream must carry the same id.
import asyncio
import json
from types import SimpleNamespace

from fastapi import APIRouter

from lmdeploy.serve.openai.endpoints.completions import register
from lmdeploy.serve.openai.protocol import CompletionRequest


class _ResponseParser:
    reasoning_parser_cls = None
    tokenizer = None


class _Session:

    session_id = 0

    async def async_abort(self):
        pass


class _SessionManager:

    def has(self, session_id):
        return False

    def remove(self, session):
        pass


class _AsyncEngine:
    """Serves two chunks per prompt."""

    model_name = 'fake-model'

    async def preprocess(self, prompt, session, **kwargs):
        return SimpleNamespace(inputs={'input_ids': [1, 2]}, input_token_len=2)

    def generate(self, request, **kwargs):

        async def _generator():
            for token_id, finish_reason in [(7, None), (8, 'length')]:
                yield SimpleNamespace(token_ids=[token_id],
                                      response='x',
                                      finish_reason=finish_reason,
                                      logprobs=None,
                                      cache_block_ids=None,
                                      pd_handoff=None,
                                      input_token_len=2,
                                      generate_token_len=1,
                                      cached_tokens=0)

        return _generator()


class _ServerContext:

    def __init__(self):
        self.async_engine = _AsyncEngine()
        self.engine_config = SimpleNamespace(logprobs_mode=None)
        self.session_manager = _SessionManager()
        self.default_gen_config = {}
        self.response_parser_cls = _ResponseParser

    def create_session(self, session_id=None):
        return _Session()


class _RawRequest:

    async def json(self):
        return {}

    async def is_disconnected(self):
        return False


def _endpoint():
    router = APIRouter()
    register(router, _ServerContext())
    return router.routes[0].endpoint


async def _response_ids(stream, prompt='p', **kwargs):
    """Run the completions endpoint; return the ``id`` of every response object
    (one for non-streaming, one per data chunk for streaming)."""
    request = CompletionRequest(model='fake-model',
                                prompt=prompt,
                                max_tokens=8,
                                stream=stream,
                                stream_options={'include_usage': True} if stream else None,
                                **kwargs)
    response = await _endpoint()(request, _RawRequest())
    if not stream:
        return [response['id']]
    ids = []
    async for chunk in response.body_iterator:
        if chunk.startswith('data: ') and not chunk.startswith('data: [DONE]'):
            ids.append(json.loads(chunk.removeprefix('data: '))['id'])
    return ids


def test_completion_ids_are_unique_per_request():
    for stream in [False, True]:
        first = asyncio.run(_response_ids(stream))
        second = asyncio.run(_response_ids(stream))
        assert first[0] != second[0]
        assert first[0].startswith('cmpl-')
        assert second[0].startswith('cmpl-')


def test_completion_id_is_not_the_session_id():
    for stream in [False, True]:
        ids = asyncio.run(_response_ids(stream, session_id=42))
        assert all(response_id != '42' for response_id in ids)
        assert all(response_id.startswith('cmpl-') for response_id in ids)


def test_stream_chunks_share_one_completion_id():
    # two prompts, two chunks each, plus the final usage chunk
    ids = asyncio.run(_response_ids(True, prompt=['a', 'b']))
    assert len(ids) == 5
    assert len(set(ids)) == 1
    assert ids[0].startswith('cmpl-')
