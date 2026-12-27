import asyncio
from types import SimpleNamespace

import pytest

from lmdeploy.messages import EngineOutput, GenerationConfig, ResponseType
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, MigrationRequest
from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest, resolve_vocab_size
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.managers import SessionManager
from lmdeploy.vl.media.base import MediaInputError


class _RequestLogger:

    def log_prompt(self, *args, **kwargs):
        pass

    def log_inputs(self, *args, **kwargs):
        pass


def _engine(prompt_processor=None, *, session_len=32):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.arch = 'Qwen3ForCausalLM'
    engine.session_mgr = SessionManager()
    engine.session_len = session_len
    engine.backend_config = SimpleNamespace(enable_prefix_caching=False)
    engine.request_logger = _RequestLogger()
    engine.prompt_processor = prompt_processor
    engine._determine_gen_config = lambda input_ids, gen_config=None: gen_config or GenerationConfig(max_new_tokens=8)
    return engine


def test_preprocess_returns_single_use_prepared_request():

    class _PromptProcessor:

        async def get_prompt_input(self, **kwargs):
            return {'prompt': 'rendered', 'input_ids': [1, 2, 3]}

    async def _run():
        engine = _engine(_PromptProcessor())
        request = await engine.preprocess('hello', 7)

        assert isinstance(request, PreprocessedRequest)
        assert request.session.session_id == 7
        assert request.inputs == {'prompt': 'rendered', 'input_ids': [1, 2, 3]}
        assert request.input_token_len == 3
        assert request.consumed is False

    asyncio.run(_run())


def test_pd_prompt_reuse_never_calls_media_processor():
    class _ForbiddenProcessor:

        async def get_prompt_input(self, **kwargs):
            pytest.fail('Decode must not render or preprocess the imported prompt')

    async def run():
        engine = _engine(_ForbiddenProcessor())
        migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill',
                                     remote_session_id=1, prompt_text='rendered <image> prompt')
        request = await engine.preprocess(None, 7, input_ids=[1, 2, 2, 3], do_preprocess=False,
                                          gen_config=GenerationConfig(max_new_tokens=8, migration_request=migration))
        assert request.inputs == {'input_ids': [1, 2, 2, 3], 'prompt': 'rendered <image> prompt'}
        assert request.gen_config.migration_request.prompt_text is None

    asyncio.run(run())


@pytest.mark.parametrize('recompute', [False, True])
def test_pd_media_is_materialized_only_on_recompute_without_losing_buffered_output(recompute):
    async def run():
        calls, resumed = [], []
        original = [dict(role='user', content=[dict(type='image_url', image_url=dict(url='stable.png'))])]

        class Processor:
            async def get_prompt_input(self, **kwargs):
                calls.append(kwargs)
                return dict(input_ids=[1, 2, 2, 3], multimodal=['processed pixels'])

        async def resume(session_id, seq_id, inputs):
            resumed.append((session_id, seq_id, inputs))

        migration = MigrationRequest.model_validate(dict(
            protocol=2, remote_engine_id='prefill', remote_session_id=1,
            handoff=dict(transfer_id='transfer', engine_epoch='epoch', cache_schema='schema',
                         prompt_digest='digest', prompt_token_count=4, valid_token_count=4,
                         multimodal_spans=[(1, 3, 'image', 'hash')], first_token_id=9,
                         random_seed=42, random_offset=5, block_size=64, block_ids=[1])))
        engine = _engine(Processor())
        request = await engine.preprocess(original, 7, input_ids=[1, 2, 2, 3],
                                          mm_processor_kwargs={'image': {'max_pixels': 1024}},
                                          gen_config=GenerationConfig(max_new_tokens=8, migration_request=migration))
        assert calls == [] and request.inputs == {'input_ids': [1, 2, 2, 3]}

        async def outputs():
            yield EngineOutput(ResponseType.SUCCESS, [9])
            if recompute:
                yield EngineOutput(ResponseType.SUCCESS, [10], logprobs=[{10: -0.5}],
                                   input_multimodals_request=13)
            yield EngineOutput(ResponseType.FINISH, [11])

        stream = engine._stream_with_multimodal_recompute(
            outputs(), SimpleNamespace(async_resume_multimodal=resume), request.session, request.recompute_prompt)
        assert (await anext(stream)).token_ids == [9]
        assert not calls
        if recompute:
            buffered = await anext(stream)
            assert buffered.token_ids == [10] and buffered.logprobs == [{10: -0.5}]
            assert buffered.input_multimodals_request is None and not calls
        assert (await anext(stream)).token_ids == [11]
        await stream.aclose()
        assert len(calls) == int(recompute)
        if recompute:
            assert calls[0]['prompt'] == original
            assert calls[0]['mm_processor_kwargs'] == {'image': {'max_pixels': 1024}}
            assert resumed == [(7, 13, dict(input_ids=[1, 2, 2, 3], multimodal=['processed pixels']))]

    asyncio.run(run())


def test_cancellation_during_deferred_media_does_not_resume_request():
    async def run():
        started = asyncio.Event()

        class Processor:
            async def get_prompt_input(self, **kwargs):
                started.set()
                await asyncio.Future()

        async def resume(*args):
            pytest.fail('Cancelled preprocessing must not resume the request')

        async def outputs():
            yield EngineOutput(ResponseType.SUCCESS, [], input_multimodals_request=13)

        engine = _engine(Processor())
        stream = engine._stream_with_multimodal_recompute(
            outputs(), SimpleNamespace(async_resume_multimodal=resume), SimpleNamespace(session_id=7), dict(prompt=[]))
        task = asyncio.create_task(anext(stream))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stream.aclose()

    asyncio.run(run())


def test_preprocess_reports_context_error_and_removes_session():

    async def _run():
        engine = _engine(session_len=3)
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess(None, 8, input_ids=[1, 2, 3])

        assert exc_info.value.code is ErrorCode.CONTEXT_LENGTH_EXCEEDED
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


@pytest.mark.parametrize('max_new_tokens', [0, -1])
def test_preprocess_rejects_non_positive_max_new_tokens(max_new_tokens):

    async def _run():
        engine = _engine()
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess(None,
                                    9,
                                    input_ids=[1],
                                    gen_config=GenerationConfig(max_new_tokens=max_new_tokens))

        assert exc_info.value.code is ErrorCode.INVALID_REQUEST
        assert exc_info.value.message == f'max_new_tokens must be at least 1, got {max_new_tokens}.'
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_preprocess_hides_unexpected_exception_details():

    class _PromptProcessor:

        async def get_prompt_input(self, **kwargs):
            raise RuntimeError('private tokenizer detail')

    async def _run():
        engine = _engine(_PromptProcessor())
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess('hello', 9)

        assert exc_info.value.code is ErrorCode.PREPROCESS_FAILED
        assert exc_info.value.message == 'Request preprocessing failed.'
        assert 'private tokenizer detail' not in exc_info.value.message
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_preprocess_reports_media_input_error_detail():

    class _PromptProcessor:

        async def get_prompt_input(self, **kwargs):
            raise MediaInputError('Failed to read media file /data/missing.png: No such file or directory')

    async def _run():
        engine = _engine(_PromptProcessor())
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess('hello', 9)

        assert exc_info.value.code is ErrorCode.PREPROCESS_FAILED
        assert 'No such file or directory' in exc_info.value.message
        assert '/data/missing.png' in exc_info.value.message
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_preprocess_hides_internal_file_errors():
    # Same exception type as a user-path failure, but raised against a
    # server-internal temp file: decoding an HTTP/base64 video stages the bytes
    # in a NamedTemporaryFile, and a vanished temp dir makes it raise
    # FileNotFoundError naming that internal path. The type alone must not make
    # the detail client-visible.
    internal_path = '/tmp/server-internal-video-cache/tmp9f3k.mp4'

    class _PromptProcessor:

        async def get_prompt_input(self, **kwargs):
            raise FileNotFoundError(2, 'No such file or directory', internal_path)

    async def _run():
        engine = _engine(_PromptProcessor())
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess('hello', 9)

        assert exc_info.value.code is ErrorCode.PREPROCESS_FAILED
        assert exc_info.value.message == 'Request preprocessing failed.'
        assert internal_path not in exc_info.value.message
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_preprocess_rejects_active_session_without_removing_it():

    async def _run():
        engine = _engine()
        session = engine.session_mgr.get(11)
        session._handle = object()

        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess(None, session, input_ids=[1])

        assert exc_info.value.code is ErrorCode.REQUEST_CONFLICT
        assert engine.session_mgr.sessions[11] is session

    asyncio.run(_run())


def test_preprocess_rejects_uncompilable_response_format():
    import xgrammar as xgr

    schema = {'type': 'not-a-json-schema-type'}
    response_format = xgr.get_model_structural_tag(
        'qwen_3',
        [{
            'type': 'function',
            'function': {
                'name': 'search',
                'parameters': schema,
            },
        }],
        tool_choice='required',
        reasoning=False,
    ).model_dump(mode='json')

    async def _run():
        engine = _engine()
        gen_config = GenerationConfig(max_new_tokens=8, response_format=response_format)
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess(None, 9, input_ids=[1], gen_config=gen_config)

        assert exc_info.value.code is ErrorCode.INVALID_REQUEST
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_generate_rejects_raw_and_consumed_requests():

    async def _run():
        engine = _engine()
        with pytest.raises(TypeError, match='PreprocessedRequest'):
            await anext(engine.generate('raw input'))

        request = PreprocessedRequest(
            session=engine.session_mgr.get(10),
            inputs={'input_ids': [1]},
            input_token_len=1,
            gen_config=GenerationConfig(max_new_tokens=1),
            adapter_name=None,
            consumed=True,
        )
        with pytest.raises(RequestError) as exc_info:
            await anext(engine.generate(request))
        assert exc_info.value.code is ErrorCode.REQUEST_CONFLICT

    asyncio.run(_run())


@pytest.mark.parametrize('start', [0, 2, 3])
@pytest.mark.parametrize('tokenize', [False, True])
def test_routed_experts_start_uses_processed_prompt_length(start, tokenize):
    class _PromptProcessor:

        async def get_prompt_input(self, **kwargs):
            return {'prompt': 'rendered', 'input_ids': [1, 2]}

    async def _run():
        engine = _engine(_PromptProcessor())
        config = GenerationConfig(return_routed_experts=True, routed_experts_start_len=start)
        kwargs = {'messages': 'render me'} if tokenize else {'messages': None, 'input_ids': [1, 2]}
        if start > 2:
            with pytest.raises(RequestError) as error:
                await engine.preprocess(session_id=17, gen_config=config, **kwargs)
            assert error.value.code is ErrorCode.INVALID_REQUEST
            assert engine.session_mgr.sessions == {}
        else:
            prepared = await engine.preprocess(session_id=17, gen_config=config, **kwargs)
            assert prepared.gen_config.routed_experts_start_len == start

    asyncio.run(_run())


@pytest.fixture
def expanded_image_case():
    import base64
    from io import BytesIO

    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.model import BaseChatTemplate
    from lmdeploy.serve.processors.multimodal import MultimodalProcessor
    from lmdeploy.vl.engine import ImageEncoder
    from lmdeploy.vl.model.base import MultimodalSpecialTokens
    from lmdeploy.vl.model.qwen3_5 import Qwen3_5Model

    image_token = '<|image_pad|>'
    vocab = {f'w{i}': i for i in range(30) if i != 7}
    vocab[image_token] = 7
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='w0')),
                                        unk_token='w0', pad_token='w0', additional_special_tokens=[image_token])
    model = Qwen3_5Model.__new__(Qwen3_5Model)
    model.processor = Qwen3VLProcessor(tokenizer=tokenizer, image_processor=Qwen2VLImageProcessor(patch_size=16),
                                       video_processor=Qwen3VLVideoProcessor())
    model.mm_tokens = MultimodalSpecialTokens(image_token=image_token, image_token_id=7, video_token_id=8)
    encoder = ImageEncoder.__new__(ImageEncoder)
    encoder.model, encoder.executor, encoder._uses_new_preprocess = model, None, True
    engine = _engine(MultimodalProcessor(None, BaseChatTemplate(), vl_encoder=encoder, backend='pytorch'))
    engine.backend_config = PytorchEngineConfig()
    good = [19] + [7] * 4 + [23] + [7] * 6 + [29]

    images = []
    # 16-pixel patches and 2x2 merging: the independent PNGs yield grids [1,4,4] and [1,4,6].
    for width in (64, 96):
        buf = BytesIO()
        Image.new('RGB', (width, 64), color=(width, 0, 0)).save(buf, format='PNG')
        images.append('data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode())
    return engine, images, good


def test_expanded_image_spans_checked_before_generate_stream(expanded_image_case):
    import json
    from unittest.mock import Mock

    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from lmdeploy.serve.openai.endpoints.generate import register

    engine, images, good = expanded_image_case

    async def generate(request, stream_response):
        assert request.inputs['input_ids'] == good
        assert [item['offset'] for item in request.inputs['multimodal']] == [(1, 5), (6, 12)]
        yield SimpleNamespace(response='x', token_ids=[1], input_token_len=len(good), generate_token_len=1,
                              finish_reason='length', routed_experts=None, logprobs=None)

    engine.generate = Mock(side_effect=generate)
    context = SimpleNamespace(async_engine=engine, engine_config=engine.backend_config,
                              session_manager=engine.session_mgr, create_session=engine.session_mgr.get,
                              default_gen_config={})
    app, router = FastAPI(), APIRouter()
    register(router, context)
    app.include_router(router)
    payload = dict(image_data=images, image_tokens_expanded=True, stream=True, session_id=17, max_tokens=1)
    with TestClient(app) as client:
        bad = client.post('/generate', json=dict(payload, input_ids=[19] + [7] * 5 + [23] + [7] * 5 + [29]))
        assert bad.status_code == 400 and 'image[0]' in bad.json()['message']
        orphan = client.post('/generate', json=dict(payload, input_ids=[*good, 8]))
        assert orphan.status_code == 400 and 'video token' in orphan.json()['message']
        engine.generate.assert_not_called()
        assert not engine.session_mgr.sessions
        ok = client.post('/generate', json=dict(payload, input_ids=good))
        assert ok.status_code == 200 and ok.headers['content-type'].startswith('text/event-stream')
        assert json.loads(ok.text.splitlines()[0].removeprefix('data: '))['prompt_token_ids'] == good
        engine.generate.assert_called_once()
        assert not engine.session_mgr.sessions


def test_pd_expanded_spans_reused_and_recomputed(expanded_image_case):
    from unittest.mock import AsyncMock

    import torch

    from lmdeploy.pytorch.disagg.config import EngineRole

    engine, images, ids = expanded_image_case
    media = [dict(type='image_url', image_url=dict(url=url)) for url in images]

    def messages(raw_ids):
        return [dict(role='user', content=[dict(type='text', text=raw_ids), *media])]

    async def run():
        engine.backend_config.role = EngineRole.Prefill
        with pytest.raises(RequestError, match=r'image\[0\]'):
            await engine.preprocess(messages([19] + [7] * 5 + [23] + [7] * 5 + [29]), 1,
                                    image_tokens_expanded=True)
        assert not engine.session_mgr.sessions
        p = await engine.preprocess(messages(ids), 1, image_tokens_expanded=True)
        assert p.inputs['input_ids'] == ids
        spans = [(1, 5), (6, 12)]
        assert [m['offset'] for m in p.inputs['multimodal']] == spans
        migration = MigrationRequest.model_validate(dict(
            protocol=2, remote_engine_id='prefill', remote_session_id=1,
            handoff=dict(transfer_id='transfer', engine_epoch='epoch', cache_schema='schema',
                         prompt_digest='digest', prompt_token_count=len(ids), valid_token_count=len(ids),
                         multimodal_spans=[(*span, 'image', 'hash') for span in spans], first_token_id=9,
                         random_seed=42, random_offset=len(ids) + 1, block_size=64, block_ids=[1])))
        engine.backend_config.role = EngineRole.Decode
        processor = engine.prompt_processor
        processor.get_prompt_input = AsyncMock(wraps=processor.get_prompt_input)
        d = await engine.preprocess(messages(ids), 2, input_ids=p.inputs['input_ids'], image_tokens_expanded=True,
                                    gen_config=GenerationConfig(max_new_tokens=8, migration_request=migration))
        assert d.inputs == {'input_ids': ids}
        processor.get_prompt_input.assert_not_awaited()

        async def outputs():
            yield EngineOutput(ResponseType.SUCCESS, [9])
            yield EngineOutput(ResponseType.SUCCESS, [], input_multimodals_request=13)
            yield EngineOutput(ResponseType.FINISH, [11])

        resume = AsyncMock()
        stream = engine._stream_with_multimodal_recompute(
            outputs(), SimpleNamespace(async_resume_multimodal=resume), d.session, d.recompute_prompt)
        assert (await anext(stream)).token_ids == [9]
        processor.get_prompt_input.assert_not_awaited()
        assert (await anext(stream)).token_ids == [11]
        await stream.aclose()
        processor.get_prompt_input.assert_awaited_once()
        resume.assert_awaited_once()
        sid, seq, replay = resume.await_args.args
        assert (sid, seq, replay['input_ids']) == (2, 13, ids)
        for got, expected in zip(replay['multimodal'], p.inputs['multimodal'], strict=True):
            assert got['offset'] == expected['offset']
            assert torch.equal(got['image_grid_thw'], expected['image_grid_thw'])
            assert torch.equal(got['pixel_values'], expected['pixel_values'])

    asyncio.run(run())


@pytest.mark.parametrize('bad_ids', [
    [-1],
    [1, -5],
    [True],
    [False],
    [100],
    [0, 101],
])
def test_preprocess_rejects_invalid_token_ids(bad_ids):

    async def _run():
        engine = _engine()
        engine.engine = SimpleNamespace(vocab_size=100)
        with pytest.raises(RequestError) as exc_info:
            await engine.preprocess(None, 21, input_ids=bad_ids)

        assert exc_info.value.code is ErrorCode.INVALID_REQUEST
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_preprocess_accepts_valid_token_ids_with_and_without_vocab():

    async def _run():
        engine = _engine()
        engine.engine = SimpleNamespace(vocab_size=100)
        prepared = await engine.preprocess(None, 22, input_ids=[0, 99])
        assert prepared.inputs['input_ids'] == [0, 99]

        hf_engine = _engine()
        hf_engine.hf_cfg = SimpleNamespace(vocab_size=50)
        with pytest.raises(RequestError) as exc_info:
            await hf_engine.preprocess(None, 23, input_ids=[50])
        assert exc_info.value.code is ErrorCode.INVALID_REQUEST
        assert hf_engine.session_mgr.sessions == {}

        unbounded = _engine()
        prepared_unbounded = await unbounded.preprocess(None, 24, input_ids=[0, 500000])
        assert prepared_unbounded.inputs['input_ids'] == [0, 500000]

    asyncio.run(_run())


@pytest.mark.parametrize('bad_batch', [
    [[-1]],
    [[1, -2]],
    [[True]],
    [[100]],
    [[1, 2], []],
    [[]],
    [],
])
def test_async_get_logits_rejects_invalid_token_ids(bad_batch):

    async def _run():
        engine = _engine()
        engine.engine = SimpleNamespace(vocab_size=100)
        with pytest.raises(ValueError):
            await engine.async_get_logits(bad_batch)
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


@pytest.mark.parametrize('bad_ids', [
    [-1],
    [1, -1],
    [True, 1],
    [0, 100],
])
def test_async_get_ppl_rejects_invalid_token_ids(bad_ids):

    async def _run():
        engine = _engine()
        engine.speculative_config = None
        engine.engine = SimpleNamespace(vocab_size=100)
        with pytest.raises(ValueError):
            await engine.async_get_ppl(bad_ids)
        assert engine.session_mgr.sessions == {}

    asyncio.run(_run())


def test_resolve_vocab_size_precedence():
    assert resolve_vocab_size(None) is None
    assert resolve_vocab_size(SimpleNamespace()) is None
    assert resolve_vocab_size(SimpleNamespace(engine=SimpleNamespace(vocab_size=True))) is None
    assert resolve_vocab_size(
        SimpleNamespace(engine=SimpleNamespace(vocab_size=128), hf_cfg=SimpleNamespace(vocab_size=64))) == 128
    assert resolve_vocab_size(SimpleNamespace(engine=SimpleNamespace(_vocab_size=96))) == 96
    assert resolve_vocab_size(
        SimpleNamespace(hf_cfg=SimpleNamespace(text_config=SimpleNamespace(vocab_size=256), vocab_size=64))) == 256
    assert resolve_vocab_size(
        SimpleNamespace(hf_cfg=SimpleNamespace(padded_vocab_size=65024, vocab_size=64798))) == 65024
