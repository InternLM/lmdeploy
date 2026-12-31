# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from lmdeploy.serve.core.chat_runner import ChatRunner, ChatRunnerOptions
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage, DeltaToolCall, ToolCall


class _FakeSession:

    def __init__(self, session_id=0):
        self.session_id = session_id
        self.aborted = False

    async def async_abort(self):
        self.aborted = True


class _FakeSessionManager:

    def __init__(self):
        self.removed = []
        self.session = _FakeSession()

    def get(self, session_id=None):
        if session_id is not None:
            self.session.session_id = session_id
        return self.session

    def remove(self, session):
        self.removed.append(session)


class _FakeEngine:

    model_name = 'fake-model'
    backend_config = SimpleNamespace(adapters=[])

    def __init__(self, outputs=None):
        self.outputs = outputs or [
            SimpleNamespace(
                response='ok',
                token_ids=[1],
                input_token_len=3,
                generate_token_len=1,
                finish_reason='stop',
                cached_tokens=0,
                logprobs=[{
                    1: -0.1,
                }],
                routed_experts=[[1]],
                cache_block_ids=['cache'],
                pd_handoff=None,
            )
        ]
        self.session_mgr = _FakeSessionManager()
        self.preprocess_messages = None
        self.preprocess_kwargs = None
        self.generator_closed = False

    async def preprocess(self, messages, session, **kwargs):
        self.preprocess_messages = messages
        self.preprocess_kwargs = kwargs
        return SimpleNamespace(messages=messages, session=session, inputs={'input_ids': [1, 2, 3]},
                               gen_config=kwargs['gen_config'])

    def generate(self, request, **kwargs):
        async def _generator():
            try:
                for output in self.outputs:
                    yield output
            finally:
                self.generator_closed = True

        return _generator()


class _FakeServerContext:

    def __init__(self, parser_cls, outputs=None):
        self.async_engine = _FakeEngine(outputs)
        self.default_gen_config = {}
        self.response_parser_cls = parser_cls

    @property
    def session_manager(self):
        return self.async_engine.session_mgr

    def create_session(self, session_id=None):
        return self.session_manager.get(session_id)


class _Parser:
    supports_required_tool_choice = False
    tool_parser_cls = object()
    tool_parser = object()
    reasoning_tokens = 2

    def __init__(self, request):
        self.request = request

    def stream_chunk(self, delta_text: str, delta_token_ids: list[int], **kwargs):
        return [(DeltaMessage(role='assistant', content=delta_text), False)]

    def parse_complete(self, text: str, token_ids: list[int] | None = None, **kwargs):
        return text, None, None

def _request(**kwargs):
    defaults = {
        'model': 'fake-model',
        'messages': [{
            'role': 'user',
            'content': 'hi',
        }],
    }
    defaults.update(kwargs)
    return ChatCompletionRequest(**defaults)


def _tools():
    return [{
        'type': 'function',
        'function': {
            'name': 'search',
            'parameters': {
                'type': 'object',
            },
        },
    }]


def test_runner_forwards_parser_adjusted_response_format_to_engine():
    response_format = {'type': 'json_object'}

    class _AdjustingParser(_Parser):

        def __init__(self, request):
            super().__init__(request)
            self.request = request.model_copy(update={'response_format': response_format})

    context = _FakeServerContext(_AdjustingParser)

    asyncio.run(ChatRunner.prepare(context, _request()))

    assert context.async_engine.preprocess_kwargs['gen_config'].response_format == response_format


@pytest.mark.parametrize('error', [
    RequestError(ErrorCode.INVALID_REQUEST, 'Invalid grammar'), asyncio.CancelledError(),
])
def test_runner_prepare_failure_releases_owned_session(error):
    context = _FakeServerContext(_Parser)

    async def preprocess(*args, **kwargs):
        raise error

    context.async_engine.preprocess = preprocess
    with pytest.raises(type(error)) as raised:
        asyncio.run(ChatRunner.prepare(context, _request()))
    if isinstance(error, RequestError):
        assert raised.value is error
    assert context.session_manager.removed == [context.session_manager.session]


@pytest.mark.parametrize('chat_endpoint, glm_parser, stop, engine_words, content_words', [
    (True, True, 'END', ['END'], None),
    (True, True, 'STOP_HERE', None, ['STOP_HERE']),
    (True, True, ['END', 'STOP_HERE'], ['END'], ['STOP_HERE']),
    (True, False, ['END', 'STOP_HERE'], ['END', 'STOP_HERE'], None),
    (False, True, ['END', 'STOP_HERE'], ['END', 'STOP_HERE'], None),
])
def test_runner_routes_stop_strings(chat_endpoint, glm_parser, stop, engine_words, content_words):
    class Parser(_Parser):
        supports_glm_content_stop = glm_parser

        def preview_stop_text(self, ids):
            return None

    context = _FakeServerContext(Parser)
    encodings = {'END': [8], 'STOP_HERE': [2, 3]}
    if chat_endpoint and glm_parser:
        context.async_engine.tokenizer = SimpleNamespace(encode=lambda word, add_bos: encodings[word])
    runner = asyncio.run(ChatRunner.prepare(context, _request(stop=stop),
                                            ChatRunnerOptions(match_glm_content_stop=chat_endpoint)))

    assert context.async_engine.preprocess_kwargs['gen_config'].stop_words == engine_words
    assert (runner.content_stop.words if runner.content_stop else None) == content_words


@pytest.mark.parametrize('backend, expected', [('pytorch', 0), ('turbomind', 8)])
def test_glm_text_stop_uses_backend_minimum(backend, expected):
    class Parser(_Parser):
        supports_glm_content_stop = True
        preview_stop_text = None

    context = _FakeServerContext(Parser)
    context.async_engine.backend = backend
    context.async_engine.tokenizer = SimpleNamespace(encode=lambda word, add_bos: [2, 3])
    request = _request(stop='STOP_HERE', min_new_tokens=8, max_completion_tokens=5)
    runner = asyncio.run(ChatRunner.prepare(context, request, ChatRunnerOptions(match_glm_content_stop=True)))

    assert runner.gen_config.min_new_tokens == expected
    assert context.async_engine.preprocess_kwargs['gen_config'].min_new_tokens == 8


def test_runner_maps_return_logprob_to_engine_logprobs():
    context = _FakeServerContext(_Parser)

    asyncio.run(ChatRunner.prepare(context, _request(return_logprob=True)))

    assert context.async_engine.preprocess_kwargs['gen_config'].logprobs == 1


def test_runner_maps_chat_logprobs_to_engine_logprobs():
    context = _FakeServerContext(_Parser)

    asyncio.run(ChatRunner.prepare(context, _request(logprobs=True, top_logprobs=3)))

    assert context.async_engine.preprocess_kwargs['gen_config'].logprobs == 3


def test_runner_always_preprocesses_chat_messages():
    context = _FakeServerContext(_Parser)

    asyncio.run(ChatRunner.prepare(context, _request()))

    assert context.async_engine.preprocess_kwargs['do_preprocess'] is True


def test_runner_skips_preprocess_for_raw_input_ids():
    context = _FakeServerContext(_Parser)

    chat_runner = asyncio.run(
        ChatRunner.prepare(
            context,
            _request(messages=[]),
            ChatRunnerOptions(input_ids=[1, 2, 3], do_preprocess=False),
        ))

    assert chat_runner.request.messages == []
    assert context.async_engine.preprocess_messages is None
    assert context.async_engine.preprocess_kwargs['do_preprocess'] is False
    assert context.async_engine.preprocess_kwargs['input_ids'] == [1, 2, 3]


def test_runner_rejects_required_tool_choice_for_unsupported_response_parser():
    context = _FakeServerContext(_Parser)

    with pytest.raises(RequestError) as exc_info:
        asyncio.run(ChatRunner.prepare(
            context,
            _request(tool_choice='required', tools=_tools()),
        ))

    assert exc_info.value.code == ErrorCode.INVALID_REQUEST
    assert 'does not support `tool_choice="required"`' in exc_info.value.message


def test_runner_stream_chunks_preserve_metadata():
    context = _FakeServerContext(_Parser)
    handoff = {'version': 2, 'transfer_id': 'export', 'block_ids': [], 'state_ids': [7]}
    context.async_engine.outputs[0].pd_handoff = handoff

    async def _run():
        chat_runner = await ChatRunner.prepare(
            context,
            _request(return_token_ids=True, return_routed_experts=True, return_logprob=True),
        )
        return [chunk async for chunk in chat_runner.stream()]

    chunks = asyncio.run(_run())

    assert len(chunks) == 1
    assert chunks[0].delta_message.content == 'ok'
    assert chunks[0].token_ids == [1]
    assert chunks[0].logprobs == [{1: -0.1}]
    assert chunks[0].routed_experts == [[1]]
    assert chunks[0].reasoning_tokens == 2
    assert chunks[0].pd_handoff == handoff
    assert context.async_engine.generator_closed is True
    assert context.session_manager.removed == [context.session_manager.session]


def test_runner_collect_preserves_empty_replay_handoff():
    context = _FakeServerContext(_Parser)
    output = context.async_engine.outputs[0]
    output.response, output.token_ids, output.generate_token_len = '', [], 0
    output.pd_handoff = {'version': 2, 'valid_token_count': 0, 'block_ids': []}

    async def run():
        runner = await ChatRunner.prepare(context, _request())
        return await runner.collect()

    assert asyncio.run(run()).pd_handoff == output.pd_handoff


@pytest.mark.parametrize('empty_finish', [False, True])
def test_content_stop_collect_preserves_pd_handoff_without_matching(empty_finish):
    class Parser(_Parser):
        supports_glm_content_stop = True
        preview_stop_text = None

    context = _FakeServerContext(Parser)
    context.async_engine.tokenizer = SimpleNamespace(encode=lambda word, add_bos: [2, 3])
    handoff = {'version': 4, 'transfer_id': 'prefill-export', 'first_token_id': 1}
    if empty_finish:
        output = context.async_engine.outputs[0]
        output.finish_reason = None
        context.async_engine.outputs.append(SimpleNamespace(
            **(vars(output) | dict(response='', token_ids=[], finish_reason='length'))))
    context.async_engine.outputs[-1].pd_handoff = handoff

    async def run():
        runner = await ChatRunner.prepare(context, _request(stop='STOP_HERE'),
                                          ChatRunnerOptions(match_glm_content_stop=True))
        result = await runner.collect()
        assert not runner.content_stop.matched
        return result

    result = asyncio.run(run())
    assert result.pd_handoff == handoff
    assert result.text == 'ok' and result.token_ids == [1]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('names,finish_reason,stop_sequence,valid', [
    ([], 'stop', None, False),
    (['search'], 'stop', None, True),
    (['other'], 'stop', None, False),
    (['search', 'search'], 'stop', None, False),
    ([], 'length', None, True),
    ([], 'stop', 'caller-stop', True),
])
def test_named_output_validation_preserves_interruption(stream, names, finish_reason, stop_sequence, valid):
    class Parser(_Parser):
        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            calls = [DeltaToolCall(index=i, id=f'call-{i}', type='function',
                                   function=dict(name=name, arguments='{}')) for i, name in enumerate(names)]
            return [(DeltaMessage(role='assistant', content='answer' if not calls else None,
                                  tool_calls=calls or None), bool(calls))]

        def parse_complete(self, text, token_ids=None, **kwargs):
            return text, [ToolCall(function=dict(name=name, arguments='{}')) for name in names], None

    context = _FakeServerContext(Parser)
    context.async_engine.outputs[0].finish_reason = finish_reason
    context.async_engine.outputs[0].stop_sequence = stop_sequence

    async def run():
        runner = await ChatRunner.prepare(context, _request(
            tools=_tools(), tool_choice={'type': 'function', 'function': {'name': 'search'}}))
        if stream:
            return [chunk async for chunk in runner.stream()][-1].finish_reason
        return (await runner.collect()).finish_reason

    if valid:
        assert asyncio.run(run()) == ('tool_calls' if names else finish_reason)
    else:
        with pytest.raises(RequestError) as error:
            asyncio.run(run())
        assert error.value.code == ErrorCode.INTERNAL_ERROR
    assert context.async_engine.generator_closed
    assert context.session_manager.removed == [context.session_manager.session]


def test_runner_close_cleans_prepared_unconsumed_request():
    context = _FakeServerContext(_Parser)

    async def _run():
        chat_runner = await ChatRunner.prepare(context, _request())
        await chat_runner.close()
        await chat_runner.close()

    asyncio.run(_run())

    assert context.session_manager.removed == [context.session_manager.session]


def test_runner_parser_complete_error_raises_request_error():
    class _FailingParser(_Parser):

        def parse_complete(self, text: str, token_ids: list[int] | None = None, **kwargs):
            raise RuntimeError('bad tool payload')

    async def _run():
        chat_runner = await ChatRunner.prepare(_FakeServerContext(_FailingParser), _request())
        return await chat_runner.collect()

    with pytest.raises(RequestError) as exc_info:
        asyncio.run(_run())

    assert exc_info.value.code == ErrorCode.INVALID_REQUEST
    assert 'bad tool payload' in exc_info.value.message


def test_runner_engine_error_is_not_reclassified_as_request_error():
    class _FailingEngine(_FakeEngine):

        def generate(self, request, **kwargs):
            async def _generator():
                if False:
                    yield None
                raise RuntimeError('engine exploded')

            return _generator()

    context = _FakeServerContext(_Parser)
    context.async_engine = _FailingEngine()

    async def _run():
        chat_runner = await ChatRunner.prepare(context, _request())
        return await chat_runner.collect()

    with pytest.raises(RuntimeError, match='engine exploded'):
        asyncio.run(_run())


def test_runner_binds_effective_preprocessed_decode_options():
    class StrictParser(_Parser):
        requires_output_chunks = True

        def bind_generation_config(self, config):
            self.bound_config = config

    class AdjustingEngine(_FakeEngine):

        async def preprocess(self, messages, session, **kwargs):
            result = await super().preprocess(messages, session, **kwargs)
            # AsyncEngine preprocess also copies and adjusts GenerationConfig.
            result.gen_config = SimpleNamespace(skip_special_tokens=False)
            self.effective_config = result.gen_config
            return result

    context = _FakeServerContext(StrictParser)
    context.async_engine = AdjustingEngine()

    async def run():
        runner = await ChatRunner.prepare(context, _request())
        assert runner.response_parser.bound_config is context.async_engine.effective_config
        assert runner.gen_config is not runner.response_parser.bound_config
        await runner.close()

    asyncio.run(run())


@pytest.mark.parametrize('stream', [False, True])
def test_runner_preserves_empty_batches_and_final_boundary(stream):
    class StrictParser(_Parser):
        requires_output_chunks = True

        def __init__(self, request):
            super().__init__(request)
            self.rows = []

        def stream_chunk(self, text, ids, *, final, engine_final):
            assert final == engine_final
            self.rows.append((text, ids, engine_final))
            return super().stream_chunk(text, ids)

        def parse_complete(self, text, ids, *, output_chunks):
            self.rows = output_chunks
            assert text == 'X</think>🧑'
            assert ids == [1, 2, 3, 4]
            return text, None, None

    rows = [('', [1, 2], False), ('X</think>🧑', [3, 4], False), ('', [], True)]
    outputs = [SimpleNamespace(response=text, token_ids=ids, finish_reason='stop' if final else None,
                               input_token_len=3, generate_token_len=4, cached_tokens=0,
                               logprobs=[{i: -0.1} for i in ids], routed_experts=None,
                               cache_block_ids=None, pd_handoff=None) for text, ids, final in rows]
    engine = _FakeEngine(outputs)
    parser = StrictParser(_request(return_token_ids=True))

    async def run():
        runner = ChatRunner(parser.request, parser, None, engine.session_mgr.session,
                            engine.generate(None), engine.session_mgr)
        if stream:
            chunks = [x async for x in runner.stream()]
            assert [i for x in chunks for i in x.token_ids] == [1, 2, 3, 4]
            assert [p for x in chunks for p in x.logprobs or []] == [{i: -0.1} for i in [1, 2, 3, 4]]
        else:
            result = await runner.collect()
            assert result.token_ids == [1, 2, 3, 4]
        assert parser.rows == rows
        assert engine.generator_closed
        assert engine.session_mgr.removed == [engine.session_mgr.session]

    asyncio.run(run())


def test_legacy_parser_does_not_receive_new_keywords():
    class LegacyParser(_Parser):

        def stream_chunk(self, text, ids, *, final):
            return super().stream_chunk(text, ids)

        def parse_complete(self, text, ids):
            return text, None, None

    async def run():
        for stream in (True, False):
            runner = await ChatRunner.prepare(_FakeServerContext(LegacyParser), _request())
            if stream:
                assert [x.delta_message.content async for x in runner.stream()] == ['ok']
            else:
                assert (await runner.collect()).text == 'ok'

    asyncio.run(run())


@pytest.mark.parametrize('stream', [False, True])
def test_runner_records_parser_reasoning_for_its_preprocessed_prompt(stream):
    class ReasoningParser(_Parser):
        reasoning_tokens = 0

        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            self.reasoning_tokens = 2
            return super().stream_chunk(delta_text, delta_token_ids, **kwargs)

        def parse_complete(self, text, token_ids=None, **kwargs):
            self.reasoning_tokens = 2
            return super().parse_complete(text, token_ids, **kwargs)

    context = _FakeServerContext(ReasoningParser)
    recorded = []
    preprocess = context.async_engine.preprocess

    async def traced_preprocess(*args, **kwargs):
        prepared = await preprocess(*args, **kwargs)
        prepared.trace = SimpleNamespace(record_reasoning=lambda parser: recorded.append(parser.reasoning_tokens))
        return prepared

    context.async_engine.preprocess = traced_preprocess

    async def run():
        runner = await ChatRunner.prepare(context, _request())
        if stream:
            _ = [chunk async for chunk in runner.stream()]
        else:
            await runner.collect()

    asyncio.run(run())
    assert recorded == [2]


def test_runner_records_partial_reasoning_on_explicit_stream_close():
    class CountingParser(_Parser):
        def __init__(self, request):
            super().__init__(request)
            self.reasoning_tokens = 0

        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            self.reasoning_tokens += len(delta_token_ids)
            return super().stream_chunk(delta_text, delta_token_ids, **kwargs)

    context = _FakeServerContext(CountingParser)
    final = context.async_engine.outputs[0]
    context.async_engine.outputs = [SimpleNamespace(**{**vars(final), 'finish_reason': None}), final]
    recorded = []
    preprocess = context.async_engine.preprocess

    async def traced_preprocess(*args, **kwargs):
        prepared = await preprocess(*args, **kwargs)
        prepared.trace = SimpleNamespace(record_reasoning=lambda parser: recorded.append(parser.reasoning_tokens))
        return prepared

    context.async_engine.preprocess = traced_preprocess

    async def run():
        runner = await ChatRunner.prepare(context, _request())
        stream = runner.stream()
        await anext(stream)
        await runner.close()
        assert recorded == [1]
        await stream.aclose()

    asyncio.run(run())
    assert recorded == [1]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('stop_sequence', [None, 'END'])
def test_runner_preserves_stop_sequence_with_token_id_parser(stream, stop_sequence):
    call = DeltaToolCall(index=0, id='call_search', function={'name': 'search', 'arguments': '{}'})

    class StrictParser(_Parser):
        requires_output_chunks = True

        def stream_chunk(self, text, ids, *, final, engine_final):
            assert final and engine_final
            return [(DeltaMessage(tool_calls=[call]), True)]

        def parse_complete(self, text, ids, *, output_chunks):
            assert output_chunks == [('ok', [1], True)]
            return '', [call], None

    engine = _FakeEngine()
    engine.outputs[0].stop_sequence = stop_sequence
    parser = StrictParser(_request(tools=_tools()))

    async def run():
        runner = ChatRunner(parser.request, parser, None, engine.session_mgr.session,
                            engine.generate(None), engine.session_mgr)
        if stream:
            chunks = [chunk async for chunk in runner.stream()]
            assert chunks[-1].delta_message.tool_calls == [call]
            result = chunks[-1]
        else:
            result = await runner.collect()
            assert result.tool_calls == [call]
        assert result.finish_reason == ('stop' if stop_sequence is not None else 'tool_calls')
        assert result.stop_sequence == stop_sequence
        assert runner._closed and engine.generator_closed
        assert engine.session_mgr.removed == [engine.session_mgr.session]

    asyncio.run(run())


@pytest.mark.parametrize('enabled', [False, None, True])
def test_runner_snapshots_preprocessed_prompt_ids(enabled):
    context = _FakeServerContext(_Parser)
    prompt_ids = [101, 102, 103]
    original_preprocess = context.async_engine.preprocess

    async def preprocess(*args, **kwargs):
        result = await original_preprocess(*args, **kwargs)
        # No rendered text is needed to return the engine input IDs.
        result.inputs = {'input_ids': prompt_ids}
        return result

    context.async_engine.preprocess = preprocess

    async def run():
        runner = await ChatRunner.prepare(context, _request(return_token_ids=enabled))
        prompt_ids.append(104)
        assert runner.prompt_token_ids == ([101, 102, 103] if enabled else None)
        await runner.close()

    asyncio.run(run())


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('finish_reason,stop_sequence', [
    ('length', None),
    ('stop', 'caller-stop'),
])
@pytest.mark.parametrize('names,valid', [
    (['search'], True),
    (['other'], False),
    (['search', 'search'], False),
])
def test_named_tool_choice_rejects_invalid_calls_even_on_interruption(
    stream, finish_reason, stop_sequence, names, valid
):
    class Parser(_Parser):
        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            calls = [DeltaToolCall(index=i, id=f'call-{i}', type='function',
                                   function=dict(name=name, arguments='{}')) for i, name in enumerate(names)]
            return [(DeltaMessage(role='assistant', tool_calls=calls), True)]

        def parse_complete(self, text, token_ids=None, **kwargs):
            return None, [ToolCall(function=dict(name=name, arguments='{}')) for name in names], None

    context = _FakeServerContext(Parser)
    context.async_engine.outputs[0].finish_reason = finish_reason
    context.async_engine.outputs[0].stop_sequence = stop_sequence

    async def run():
        runner = await ChatRunner.prepare(context, _request(
            tools=_tools(), tool_choice={'type': 'function', 'function': {'name': 'search'}}))
        if stream:
            return [chunk async for chunk in runner.stream()][-1].finish_reason
        return (await runner.collect()).finish_reason

    if valid:
        assert asyncio.run(run()) == finish_reason
    else:
        with pytest.raises(RequestError) as error:
            asyncio.run(run())
        assert error.value.code == ErrorCode.INTERNAL_ERROR
    assert context.async_engine.generator_closed
    assert context.session_manager.removed == [context.session_manager.session]


def test_named_tool_choice_stream_rejects_before_yielding_invalid_delta():
    """Invalid or duplicate named tool calls fail before yielding the offending
    chunk, even mid-stream before finish_reason arrives."""
    def _outputs(n):
        return [
            SimpleNamespace(
                response=f'chunk-{i}',
                token_ids=[i + 1],
                input_token_len=3,
                generate_token_len=i + 1,
                finish_reason='length' if i == n - 1 else None,
                cached_tokens=0,
                logprobs=None,
                routed_experts=None,
                cache_block_ids=None,
                pd_handoff=None,
            )
            for i in range(n)
        ]

    # Case 1: first chunk already carries a disallowed tool name -> 0 chunks yielded.
    class WrongFirstParser(_Parser):
        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            call = DeltaToolCall(index=0, id='c0', type='function', function=dict(name='other', arguments='{}'))
            return [(DeltaMessage(role='assistant', tool_calls=[call]), True)]

    context = _FakeServerContext(WrongFirstParser, outputs=_outputs(2))
    yielded = []

    async def run_wrong():
        runner = await ChatRunner.prepare(context, _request(
            tools=_tools(), tool_choice={'type': 'function', 'function': {'name': 'search'}}))
        async for chunk in runner.stream():
            yielded.append(chunk)

    with pytest.raises(RequestError) as exc_info:
        asyncio.run(run_wrong())
    assert exc_info.value.code == ErrorCode.INTERNAL_ERROR
    assert yielded == []
    assert context.async_engine.generator_closed
    assert context.session_manager.removed == [context.session_manager.session]

    # Case 2: chunk 0 = valid call index 0, chunk 1 = args for index 0 (valid),
    # chunk 2 = second call index 1 -> raises before yielding chunk 2.
    class SecondCallParser(_Parser):
        def __init__(self, request):
            super().__init__(request)
            self.step = 0

        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            step = self.step
            self.step += 1
            if step == 0:
                call = DeltaToolCall(index=0, id='c0', type='function', function=dict(name='search'))
            elif step == 1:
                call = DeltaToolCall(index=0, id=None, type=None, function=dict(arguments='{"q": "hi"}'))
            else:
                call = DeltaToolCall(index=1, id='c1', type='function', function=dict(name='search'))
            return [(DeltaMessage(role='assistant', tool_calls=[call]), True)]

    context2 = _FakeServerContext(SecondCallParser, outputs=_outputs(3))
    yielded2 = []

    async def run_second():
        runner = await ChatRunner.prepare(context2, _request(
            tools=_tools(), tool_choice={'type': 'function', 'function': {'name': 'search'}}))
        async for chunk in runner.stream():
            yielded2.append(chunk)

    with pytest.raises(RequestError) as exc_info2:
        asyncio.run(run_second())
    assert exc_info2.value.code == ErrorCode.INTERNAL_ERROR
    assert len(yielded2) == 2
    assert context2.async_engine.generator_closed
    assert context2.session_manager.removed == [context2.session_manager.session]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('mode', ['required', 'auto'])
@pytest.mark.parametrize('names,finish_reason,stop_sequence,expected_valid', [
    (['search'], 'stop', None, True),
    (['other'], 'stop', None, False),
    (['other'], 'length', None, False),
    (['other'], 'stop', 'caller-stop', False),
    (['search', 'other'], 'length', None, False),
    ([], 'length', None, True),
    ([], 'stop', 'caller-stop', True),
])
def test_allowed_tool_choice_rejects_disallowed_immediately(
    stream, mode, names, finish_reason, stop_sequence, expected_valid
):
    class Parser(_Parser):
        supports_required_tool_choice = True

        def stream_chunk(self, delta_text, delta_token_ids, **kwargs):
            calls = [DeltaToolCall(index=i, id=f'call-{i}', type='function',
                                   function=dict(name=name, arguments='{}')) for i, name in enumerate(names)]
            return [(DeltaMessage(role='assistant', content='text' if not calls else None,
                                  tool_calls=calls or None), bool(calls))]

        def parse_complete(self, text, token_ids=None, **kwargs):
            calls = [ToolCall(function=dict(name=name, arguments='{}')) for name in names]
            return ('text' if not calls else None), (calls or None), None

    tools = _tools() + [{'type': 'function', 'function': {'name': 'other', 'parameters': {'type': 'object'}}}]
    choice = {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': mode,
            'tools': [{'type': 'function', 'function': {'name': 'search'}}],
        },
    }
    context = _FakeServerContext(Parser)
    context.async_engine.outputs[0].finish_reason = finish_reason
    context.async_engine.outputs[0].stop_sequence = stop_sequence

    async def run():
        runner = await ChatRunner.prepare(context, _request(tools=tools, tool_choice=choice))
        if stream:
            return [chunk async for chunk in runner.stream()][-1].finish_reason
        return (await runner.collect()).finish_reason

    if expected_valid:
        assert asyncio.run(run()) == ('tool_calls' if names and finish_reason == 'stop' and stop_sequence is None
                                      else finish_reason)
    else:
        with pytest.raises(RequestError) as error:
            asyncio.run(run())
        assert error.value.code == ErrorCode.INTERNAL_ERROR
        assert 'disallowed tool' in error.value.message
    assert context.async_engine.generator_closed
    assert context.session_manager.removed == [context.session_manager.session]


def test_runner_prepare_rejects_allowed_required_without_tool_parser():
    from lmdeploy.serve.parsers import ResponseParserManager

    base_cls = ResponseParserManager.get('default')

    class NoToolParser(base_cls):
        reasoning_parser_cls = None
        tool_parser_cls = None

    context = _FakeServerContext(NoToolParser)
    choice = {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'required',
            'tools': [{'type': 'function', 'function': {'name': 'search'}}],
        },
    }
    with pytest.raises(RequestError) as exc_info:
        asyncio.run(ChatRunner.prepare(context, _request(tools=_tools(), tool_choice=choice)))

    assert exc_info.value.code == ErrorCode.INVALID_REQUEST
    assert 'tool-call parser' in exc_info.value.message
    assert context.async_engine.preprocess_kwargs is None


def test_runner_prepare_rejects_allowed_required_for_unsupported_response_parser():
    context = _FakeServerContext(_Parser)
    choice = {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'required',
            'tools': [{'type': 'function', 'function': {'name': 'search'}}],
        },
    }
    with pytest.raises(RequestError) as exc_info:
        asyncio.run(ChatRunner.prepare(context, _request(tools=_tools(), tool_choice=choice)))

    assert exc_info.value.code == ErrorCode.INVALID_REQUEST
    assert 'does not support `tool_choice="required"`' in exc_info.value.message
