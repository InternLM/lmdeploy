# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmark import profile_restful_api as profiler


async def _chat_stream(events: list[dict]) -> profiler.RequestFuncOutput:
    async def respond(request: web.Request) -> web.Response:
        body = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)
        return web.Response(text=body + 'data: [DONE]\n\n', content_type='text/event-stream')

    app = web.Application()
    app.router.add_post('/v1/chat/completions', respond)
    async with TestServer(app) as server:
        request = profiler.RequestFuncInput(prompt='test',
                                            api_url=str(server.make_url('/v1/chat/completions')),
                                            prompt_len=1,
                                            output_len=128,
                                            model='test',
                                            image_data=None,
                                            extra_request_body={})
        return await profiler.async_request_openai_chat_completions(request)


@pytest.mark.parametrize(('partial', 'wrapped'), [(False, True), (True, True), (True, False)])
def test_stream_error_is_not_a_completed_request(monkeypatch: pytest.MonkeyPatch, partial: bool, wrapped: bool) -> None:
    args = SimpleNamespace(disable_stream=False, disable_ignore_eos=False)
    monkeypatch.setattr(profiler, 'args', args, raising=False)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    chunk = {'choices': [{'delta': {'content': 'ok'}}]}
    payload = {'object': 'error', 'message': 'generation failed', 'code': 500}
    error = {'error': payload} if wrapped else payload
    failed = asyncio.run(_chat_stream([chunk, error] if partial else [error]))
    assert not failed.success
    assert 'generation failed' in failed.error

    final = {'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 2}, 'error': None}
    good = asyncio.run(_chat_stream([chunk, final]))
    assert good.success and good.generated_text == 'ok'
    row = profiler.DatasetRow(prompt='test', prompt_len=1, output_len=128)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    metrics, lengths = profiler.calculate_metrics([row, row], [failed, good], 1.0, tokenizer, 'lmdeploy')
    assert metrics.completed == 1
    assert metrics.total_output == 2
    assert lengths == [0, 2]
