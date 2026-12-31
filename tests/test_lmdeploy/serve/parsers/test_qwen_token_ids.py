# Copyright (c) OpenMMLab. All rights reserved.
"""Qwen control-ID parsing and compatibility with shared parser classes."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lmdeploy._guided_decoding import compile_response_format
from lmdeploy.messages import GenerationConfig
from lmdeploy.serve.core.chat_runner import ChatRunner
from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.parsers.response_parser import BaseResponseParser
from lmdeploy.serve.parsers.tool_parser import ToolParserManager
from lmdeploy.serve.parsers.tool_parser.qwen3coder_tool_parser import Qwen3CoderToolParser
from lmdeploy.tokenizer import DetokenizeState, HuggingFaceTokenizer

CONTROL_TAGS = ('<think>', '</think>', '<tool_call>', '</tool_call>')
TOOLS = [{'type': 'function', 'function': {'name': 'save_note', 'parameters': {
    'type': 'object', 'properties': {'text': {'type': 'string'}}}}}]
CALL = '<tool_call>\n<function=save_note>\n<parameter=text>hello</parameter>\n</function>\n</tool_call>'


@pytest.fixture
def vocabulary():
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    data = json.loads(backend.to_str())
    data['decoder'].update(add_prefix_space=False, trim_offsets=False, use_regex=False)
    backend = Tokenizer.from_str(json.dumps(data))
    backend.normalizer = normalizers.NFC()
    ordinary = Tokenizer.from_str(backend.to_str())
    backend.add_tokens([AddedToken(tag, normalized=False) for tag in CONTROL_TAGS])
    specials = ['<|im_start|>', '<|im_end|>', '<backend_only>']
    backend.add_special_tokens([AddedToken(tag, normalized=False, special=True) for tag in specials])
    hf = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    hf.add_special_tokens({'additional_special_tokens': specials})
    lm = object.__new__(HuggingFaceTokenizer)
    lm.model = hf
    return SimpleNamespace(hf=hf, lm=lm, enc=lambda text: ordinary.encode(text).ids,
                           ctl=lambda tag: [hf.get_added_vocab()[tag]])


def make_parser(v, reasoning='default', tool='qwen3coder', **request_kwargs):
    class Parser(BaseResponseParser):
        pass

    Parser.set_parsers(reasoning, tool, v.hf)
    options = dict(model='test', messages=[], tools=TOOLS, tool_choice='auto')
    options.update(request_kwargs)
    return Parser(ChatCompletionRequest(**options))


def native_chunks(v, ids, batch, skip=True, spaces=True):
    all_ids = v.ctl('<think>')
    state = DetokenizeState(len(all_ids))
    rows = []
    for begin in range(0, len(ids), batch):
        part = ids[begin:begin + batch]
        all_ids.extend(part)
        text, state = v.lm.detokenize_incrementally(
            all_ids, state, skip_special_tokens=skip,
            spaces_between_special_tokens=spaces)
        rows.append((text, part, False))
    rows.append(('', [], True))
    return rows


def parse_ids(v, parser, ids, batch, complete, skip=True):
    parser.bind_generation_config(GenerationConfig(skip_special_tokens=skip))
    rows = native_chunks(v, ids, batch, skip, parser.request.spaces_between_special_tokens)
    if complete:
        content, calls, reason = parser.parse_complete(
            ''.join(row[0] for row in rows), ids, output_chunks=rows)
    else:
        deltas = [delta for text, part, final in rows
                  for delta, _ in parser.stream_chunk(text, part, final=final, engine_final=final)]
        content = ''.join(delta.content or '' for delta in deltas)
        reason = ''.join(delta.reasoning_content or '' for delta in deltas)
        calls = parser.tool_parser.build_tool_calls(
            [call for delta in deltas for call in delta.tool_calls or []]) if parser.tool_parser else []
    return (content or '', reason or '',
            [(call.function.name, json.loads(call.function.arguments)) for call in calls or []])


@pytest.mark.parametrize('complete', [False, True])
@pytest.mark.parametrize('batch', [1, 3, 10000])
def test_qwen_literal_thinking_and_tool_example(vocabulary, complete, batch):
    v = vocabulary
    reason = '思考🙂引用 </think>。'
    content = '正文🚀引用 </think> 和 ' + CALL
    ids = v.enc(reason) + v.ctl('</think>') + v.enc(content)
    assert parse_ids(v, make_parser(v), ids, batch, complete) == (content, reason, [])


@pytest.mark.parametrize('complete', [False, True])
@pytest.mark.parametrize('batch', [1, 3, 10000])
@pytest.mark.parametrize('skip', [False, True])
def test_qwen_literal_tool_argument(vocabulary, complete, batch, skip):
    v = vocabulary
    value = '中文🚀 A </tool_call> B <tool_call> C </think> <|im_end|>'
    ids = (v.ctl('</think>') + v.ctl('<tool_call>')
           + v.enc('\n<function=save_note>\n<parameter=text>' + value + '</parameter>\n</function>\n')
           + v.ctl('</tool_call>'))
    assert parse_ids(v, make_parser(v), ids, batch, complete, skip) == (
        '', '', [('save_note', {'text': value})])


def test_qwen_stream_split_parameter_close(vocabulary):
    v = vocabulary
    parser = make_parser(v, reasoning='deepseek-v3', stream=True)
    assert not parser.requires_output_chunks
    ids = []
    for text in ('A</paramX', 'B'):
        body = CALL.removeprefix('<tool_call>').removesuffix('</tool_call>').replace('hello', text)
        ids.extend(v.ctl('<tool_call>') + v.enc(body) + v.ctl('</tool_call>'))

    # The byte-level vocabulary splits every inner tag, including the lookalike in the first value.
    assert parse_ids(v, parser, ids, batch=1, complete=False) == (
        '', '', [('save_note', {'text': 'A</paramX'}), ('save_note', {'text': 'B'})])


@pytest.mark.parametrize(('reasoning', 'tool', 'terminals'), [
    ('default', 'qwen3coder', CONTROL_TAGS),
    ('default', None, CONTROL_TAGS[:2]),
    (None, 'qwen3coder', CONTROL_TAGS[2:]),
    ('default', 'qwen3', ()),
    (None, 'qwen2d5', ()),
    (None, None, ()),
])
def test_qwen_terminal_selection_does_not_enable_glm_stop(vocabulary, reasoning, tool, terminals):
    parser = make_parser(vocabulary, reasoning, tool)
    profile = parser._scanner.profile if parser._scanner else None
    assert set(profile.controls.values() if profile else ()) == set(terminals)
    assert not parser.supports_glm_content_stop


@pytest.mark.parametrize('complete', [False, True])
@pytest.mark.parametrize('skip', [False, True])
def test_scanner_uses_native_special_ids_during_block_repair(vocabulary, monkeypatch, complete, skip):
    v = vocabulary
    backend_only = v.ctl('<backend_only>')[0]
    special_ids = [token_id for token_id in v.hf.all_special_ids if token_id != backend_only]
    monkeypatch.setattr(type(v.hf), 'all_special_ids', property(lambda self: special_ids))
    ids = v.ctl('</think>') + v.enc('🚀') + [backend_only] + v.enc(' END')
    assert parse_ids(v, make_parser(v), ids, len(ids), complete, skip) == (
        '🚀<backend_only> END', '', [])


class SlowTokenizer:
    """Expose the metadata used to select InternS2's Python tokenizer path."""

    is_fast = False

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


@pytest.mark.parametrize(('reasoning', 'tool'), [
    ('default', 'interns2-preview'), (None, 'interns2-preview'), ('default', None),
])
def test_python_tokenizer_keeps_existing_parser_path(vocabulary, reasoning, tool):
    v = vocabulary
    slow = SimpleNamespace(hf=SlowTokenizer(v.hf))
    parser = make_parser(slow, reasoning, tool)
    assert not parser.requires_output_chunks
    assert not parser.supports_glm_content_stop
    if tool:
        text = ('Done.</think>' if reasoning else '') + CALL
        content, calls, reason = parser.parse_complete(text)
        assert calls[0].function.name == 'save_note'
        assert json.loads(calls[0].function.arguments) == {'text': 'hello'}
        assert reason == ('Done.' if reasoning else None)


@pytest.mark.parametrize('tool', [None, 'qwen3coder'])
def test_selected_qwen_profile_rejects_unsupported_decoder(vocabulary, tool):
    vocabulary.hf.backend_tokenizer.decoder = decoders.WordPiece()
    with pytest.raises(ValueError, match='Unsupported decoder'):
        make_parser(vocabulary, tool=tool)


def test_explicit_qwen_tool_profile_requires_fast_tokenizer(vocabulary):
    with pytest.raises(ValueError, match='requires a fast ByteLevel'):
        make_parser(SimpleNamespace(hf=SlowTokenizer(vocabulary.hf)))


def test_glm_stop_configuration_is_kept_per_request(vocabulary):
    class Parser(BaseResponseParser):
        pass

    qwen = vocabulary.hf
    glm = copy.deepcopy(qwen)
    glm.add_special_tokens({'additional_special_tokens': ['[gMASK]', '<sop>', '<|observation|>']})
    request = ChatCompletionRequest(model='test', messages=[])
    Parser.set_parsers('default', None, glm)
    old_glm = Parser(request)
    assert old_glm.supports_glm_content_stop
    Parser.set_parsers('default', None, qwen)
    old_qwen = Parser(request)
    assert old_qwen.requires_output_chunks
    assert not old_qwen.supports_glm_content_stop
    Parser.set_parsers('default', None, glm)
    assert Parser(request).supports_glm_content_stop
    assert not old_qwen.supports_glm_content_stop
    assert old_glm.supports_glm_content_stop
    Parser.set_parsers(None, None, None)
    assert not Parser(request).supports_glm_content_stop


@pytest.fixture(params=['qwen3coder', 'test_inherited_qwen'])
def qwen_tool_parser_name(request, monkeypatch):
    if request.param != 'qwen3coder':
        class InheritedQwenParser(Qwen3CoderToolParser):
            pass

        monkeypatch.setitem(ToolParserManager.module_dict, request.param, InheritedQwenParser)
    return request.param


@pytest.mark.parametrize(('reasoning', 'terminals'), [
    ('default', CONTROL_TAGS), (None, CONTROL_TAGS[2:]), ('deepseek-v3', ()),
])
def test_tool_declarations_select_reasoning_boundaries(vocabulary, qwen_tool_parser_name, reasoning, terminals):
    parser = make_parser(vocabulary, reasoning=reasoning, tool=qwen_tool_parser_name)
    controls = parser._scanner.profile.controls.values() if parser._scanner else ()
    assert set(controls) == set(terminals)
    assert parser.requires_output_chunks == bool(terminals)
    assert not parser.supports_glm_content_stop


@pytest.fixture
def grammar_context(vocabulary):
    import xgrammar as xgr

    vocabulary.hf.eos_token = '<|im_end|>'
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(vocabulary.hf))
    return vocabulary, compiler


def accepts_ids(grammar, ids, eos):
    import xgrammar as xgr

    matcher = xgr.GrammarMatcher(grammar)
    mask = xgr.allocate_token_bitmask(1, grammar.tokenizer_info.vocab_size)
    for token_id in [*ids, eos]:
        matcher.fill_next_token_bitmask(mask)
        allowed = bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)
        assert matcher.accept_token(token_id) == allowed
        if not allowed:
            return False
    return matcher.is_terminated()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('choice', ['required', {'type': 'function', 'function': {'name': 'save_note'}}])
def test_mandatory_grammar_and_runner_share_control_ids(
    grammar_context, qwen_tool_parser_name, stream, thinking, choice,
):
    v, compiler = grammar_context
    parser = make_parser(v, tool=qwen_tool_parser_name, tool_choice=choice, stream=stream,
                         chat_template_kwargs={'enable_thinking': thinking})
    grammar = compile_response_format(compiler, parser.request.response_format)
    value = 'A </tool_call> B <tool_call> C </think>'
    payload = '\n<function=save_note>\n<parameter=text>\n' + value + '\n</parameter>\n</function>\n'
    parts = [v.ctl('<tool_call>'), v.enc(payload), v.ctl('</tool_call>')]
    tags = [(0, '<tool_call>'), (2, '</tool_call>')]
    if thinking:
        parts = [v.enc('Quote </think> here.'), v.ctl('</think>'), v.enc('\n\n'), *parts]
        tags = [(1, '</think>'), (3, '<tool_call>'), (5, '</tool_call>')]
    ids = [token_id for part in parts for token_id in part]
    assert accepts_ids(grammar, ids, v.hf.eos_token_id)
    for index, tag in tags:
        literal = parts.copy()
        literal[index] = v.enc(tag)
        assert not accepts_ids(grammar, [i for part in literal for i in part], v.hf.eos_token_id)

    config = GenerationConfig(skip_special_tokens=True)
    parser.bind_generation_config(config)
    removed = []

    async def generate():
        for text, part, final in native_chunks(v, ids, 3):
            yield SimpleNamespace(response=text, token_ids=part, finish_reason='stop' if final else None,
                                  input_token_len=1, generate_token_len=len(ids), cached_tokens=0,
                                  logprobs=None, routed_experts=None, cache_block_ids=None, pd_handoff=None)

    async def run():
        runner = ChatRunner(parser.request, parser, config, object(), generate(),
                            SimpleNamespace(remove=removed.append))
        if stream:
            chunks = [chunk async for chunk in runner.stream()]
            assert chunks[-1].finish_reason == 'tool_calls'
            return parser.tool_parser.build_tool_calls([
                call for chunk in chunks for call in chunk.delta_message.tool_calls or []])
        result = await runner.collect()
        assert result.finish_reason == 'tool_calls'
        return result.tool_calls

    calls = asyncio.run(run())
    assert len(calls) == 1
    assert calls[0].function.name == 'save_note'
    assert json.loads(calls[0].function.arguments) == {'text': value}
    assert len(removed) == 1


@pytest.mark.parametrize('constraint', ['const', 'enum'])
def test_mandatory_grammar_keeps_literal_schema_values(grammar_context, constraint):
    v, compiler = grammar_context
    value = 'A </tool_call> B </think>'
    tools = copy.deepcopy(TOOLS)
    schema = tools[0]['function']['parameters']
    schema['properties']['text'][constraint] = [value] if constraint == 'enum' else value
    schema['required'] = ['text']
    parser = make_parser(v, tools=tools, tool_choice='required', chat_template_kwargs={'enable_thinking': False})
    grammar = compile_response_format(compiler, parser.request.response_format)
    ids = (v.ctl('<tool_call>') + v.enc(
        '\n<function=save_note>\n<parameter=text>\n' + value + '\n</parameter>\n</function>\n')
        + v.ctl('</tool_call>'))
    assert accepts_ids(grammar, ids, v.hf.eos_token_id)


def test_required_grammar_allows_multiple_declared_tools(grammar_context):
    v, compiler = grammar_context
    tools = copy.deepcopy(TOOLS)
    tools.append(copy.deepcopy(tools[0]))
    tools[1]['function']['name'] = 'other_note'
    parser = make_parser(v, tools=tools, tool_choice='required', chat_template_kwargs={'enable_thinking': False})
    grammar = compile_response_format(compiler, parser.request.response_format)

    def call(name):
        return (v.ctl('<tool_call>') + v.enc(
            f'\n<function={name}>\n<parameter=text>\nhello\n</parameter>\n</function>\n') + v.ctl('</tool_call>'))

    assert accepts_ids(grammar, v.enc('Before') + call('save_note') + v.enc('Between')
                       + call('other_note') + v.enc('After'), v.hf.eos_token_id)
    assert not accepts_ids(grammar, v.enc(CALL), v.hf.eos_token_id)
    assert not accepts_ids(grammar, call('undeclared'), v.hf.eos_token_id)
    named = make_parser(v, tools=tools, tool_choice={'type': 'function', 'function': {'name': 'other_note'}},
                        chat_template_kwargs={'enable_thinking': False})
    grammar = compile_response_format(compiler, named.request.response_format)
    assert accepts_ids(grammar, call('other_note'), v.hf.eos_token_id)
    assert not accepts_ids(grammar, call('save_note'), v.hf.eos_token_id)
    assert not accepts_ids(grammar, call('other_note') * 2, v.hf.eos_token_id)


@pytest.mark.parametrize(('reasoning', 'tool'), [('default', 'interns2-preview'), ('deepseek-v3', 'qwen3coder')])
def test_legacy_mandatory_grammar_is_not_rewritten(vocabulary, reasoning, tool):
    parser = make_parser(vocabulary, reasoning=reasoning, tool=tool, tool_choice='required')
    assert not parser.requires_output_chunks
    assert '_token_id_only' not in parser.request.response_format
