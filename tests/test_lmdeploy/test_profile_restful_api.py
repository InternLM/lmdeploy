# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip('aiohttp')
pytest.importorskip('pybase64')

from aiohttp import web  # noqa: E402

SCRIPT = Path(__file__).parents[2] / 'benchmark' / 'profile_restful_api.py'
REQUESTED_LEN = 128
GENERATED_LEN = 16


@pytest.fixture
def bench():
    spec = importlib.util.spec_from_file_location('profile_restful_api', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.args = argparse.Namespace(disable_stream=False, disable_ignore_eos=True)
    return module


def _run(bench, *, report_usage=True, error_mid_stream=False, extra_request_body=None):
    """Send one request to a fake server that stops after GENERATED_LEN
    tokens."""
    payloads = []

    async def completions(request):
        payload = await request.json()
        payloads.append(payload)
        usage = dict(prompt_tokens=8, completion_tokens=GENERATED_LEN, total_tokens=8 + GENERATED_LEN)
        if not payload['stream']:
            body = dict(choices=[dict(index=0, text='hi ' * GENERATED_LEN)])
            if report_usage:
                body['usage'] = usage
            return web.json_response(body)

        # Same frames as lmdeploy: usage is null until a last chunk that has no choices
        include_usage = report_usage and (payload.get('stream_options') or {}).get('include_usage')
        frames = [dict(choices=[dict(index=0, text='hi ')]) for _ in range(GENERATED_LEN)]
        if error_mid_stream:
            frames = frames[:2] + [dict(error=dict(message='boom'))]
        elif include_usage:
            for frame in frames:
                frame['usage'] = None
            frames.append(dict(choices=[], usage=usage))
        response = web.StreamResponse()
        await response.prepare(request)
        for frame in frames:
            await response.write(f'data: {json.dumps(frame)}\n\n'.encode())
        await response.write(b'data: [DONE]\n\n')
        return response

    async def main():
        app = web.Application()
        app.router.add_post('/v1/completions', completions)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, '127.0.0.1', 0)
            await site.start()
            port = runner.addresses[0][1]
            return await bench.async_request_openai_completions(
                bench.RequestFuncInput(prompt='hello',
                                       api_url=f'http://127.0.0.1:{port}/v1/completions',
                                       prompt_len=8,
                                       output_len=REQUESTED_LEN,
                                       model='fake',
                                       image_data=None,
                                       extra_request_body=extra_request_body or {}))
        finally:
            await runner.cleanup()

    return asyncio.run(main()), payloads[0]


@pytest.mark.parametrize('disable_stream', [False, True])
def test_completions_output_len_uses_reported_usage(bench, disable_stream):
    bench.args.disable_stream = disable_stream
    output, payload = _run(bench)
    assert output.success, output.error
    assert output.output_len == GENERATED_LEN
    assert output.generated_text == 'hi ' * GENERATED_LEN
    # `stream_options` is only valid for streaming requests
    assert ('stream_options' in payload) is not disable_stream


def test_completions_output_len_falls_back_without_usage(bench):
    output, _ = _run(bench, report_usage=False)
    assert output.success, output.error
    assert output.output_len == REQUESTED_LEN


def test_completions_extra_request_body_takes_precedence(bench):
    _, payload = _run(bench, extra_request_body={'stream_options': {'include_usage': False}})
    assert payload['stream_options'] == {'include_usage': False}


def test_completions_error_mid_stream_is_a_failure(bench):
    output, _ = _run(bench, error_mid_stream=True)
    assert not output.success
