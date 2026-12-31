# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json

import pytest

from lmdeploy._guided_decoding import compile_response_format
from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.parsers import ResponseParserManager
from lmdeploy.serve.parsers.reasoning_parser import ReasoningParserManager
from lmdeploy.serve.parsers.tool_parser import ToolParser, ToolParserManager


@pytest.fixture(scope='module')
def xgrammar_compiler():
    import xgrammar as xgr

    tokenizer_info = xgr.TokenizerInfo(
        [bytes([token_id]) for token_id in range(256)],
        vocab_type=xgr.VocabType.RAW,
        vocab_size=256,
        stop_token_ids=[0],
    )
    return xgr, xgr.GrammarCompiler(tokenizer_info)


def _tools():
    return [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get weather for a city.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string',
                    },
                },
                'required': ['city'],
            },
        },
    }, {
        'type': 'function',
        'function': {
            'name': 'get_time',
            'parameters': {
                'type': 'object',
                'properties': {
                    'timezone': {
                        'type': 'string',
                    },
                },
                'required': ['timezone'],
            },
        },
    }]


def _request(**kwargs):
    defaults = {
        'model': 'Qwen/Qwen3-8B',
        'messages': [{
            'role': 'user',
            'content': 'weather?',
        }],
        'tools': _tools(),
        'tool_choice': 'required',
    }
    defaults.update(kwargs)
    return ChatCompletionRequest(**defaults)


@pytest.fixture()
def configured_parser():
    parser_cls = ResponseParserManager.get('default')
    old_reasoning_cls = parser_cls.reasoning_parser_cls
    old_tool_cls = parser_cls.tool_parser_cls

    def _build(*, request=None, reasoning=False, reasoning_parser='default', tool_parser='qwen3', **request_kwargs):
        parser_cls.reasoning_parser_cls = ReasoningParserManager.get(reasoning_parser) if reasoning else None
        parser_cls.tool_parser_cls = ToolParserManager.get(tool_parser)
        if reasoning and request is None:
            request_kwargs.setdefault('chat_template_kwargs', {'enable_thinking': True})
        return parser_cls(request or _request(**request_kwargs))

    try:
        yield _build
    finally:
        parser_cls.reasoning_parser_cls = old_reasoning_cls
        parser_cls.tool_parser_cls = old_tool_cls


def _walk_formats(value):
    if isinstance(value, dict):
        if 'type' in value:
            yield value
        for child in value.values():
            yield from _walk_formats(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_formats(child)


def _named_call(tool_parser, name):
    arguments = {'city': 'Paris'} if name == 'get_weather' else {'timezone': 'UTC'}
    if tool_parser == 'qwen3':
        return '<tool_call>\n' + json.dumps({'name': name, 'arguments': arguments}) + '\n</tool_call>'
    if tool_parser == 'intern-s1':
        return '<|action_start|><|plugin|>' + json.dumps({'name': name, 'parameters': arguments}) + '<|action_end|>'
    key, value = next(iter(arguments.items()))
    if tool_parser == 'qwen3coder':
        return f'<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>'
    return f'<tool_call>{name}<arg_key>{key}</arg_key><arg_value>{value}</arg_value></tool_call>'


@pytest.mark.parametrize('tool_parser', ['qwen3', 'qwen3coder', 'glm47', 'intern-s1'])
@pytest.mark.parametrize('reasoning', [False, True])
def test_named_choice_requires_exactly_one_selected_call(configured_parser, xgrammar_compiler, tool_parser, reasoning):
    parser = configured_parser(tool_parser=tool_parser, reasoning=reasoning,
                               tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
    assert parser.request.response_format is not None
    xgr, compiler = xgrammar_compiler
    grammar = compile_response_format(compiler, parser.request.response_format)
    separator = '\n\n' if tool_parser in ('qwen3', 'qwen3coder', 'intern-s1') else ''
    prefix = 'Need to check.</think>' + separator if reasoning else ''
    selected = _named_call(tool_parser, 'get_weather')
    other = _named_call(tool_parser, 'get_time')
    for suffix, expected in [('', False), ('Hello', False), (selected, True), (other, False),
                             (selected + '\n' + selected, False)]:
        matcher = xgr.GrammarMatcher(grammar)
        accepted = matcher.accept_string(prefix + suffix) and matcher.accept_token(0)
        assert accepted is expected, (tool_parser, reasoning, suffix)


@pytest.mark.parametrize('tool_parser', [
    'qwen2d5', 'qwen3', 'qwen3coder', 'kimi-k2', 'glm47',
    'deepseek-v32', 'deepseek-v4', 'interns2-preview', 'intern-s1',
])
@pytest.mark.parametrize('reasoning', [False, True])
def test_builtin_named_formats_compile(configured_parser, xgrammar_compiler, tool_parser, reasoning):
    parser = configured_parser(tool_parser=tool_parser, reasoning=reasoning,
                               tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
    response_format = parser.request.response_format
    assert response_format is not None
    assert 'get_weather' in str(response_format)
    assert 'get_time' not in str(response_format)
    xgr, compiler = xgrammar_compiler
    assert isinstance(compile_response_format(compiler, response_format), xgr.CompiledGrammar)


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('reasoning', [False, True])
def test_named_choice_overrides_json_without_mutating_request(configured_parser, reasoning, stream):
    request = _request(tool_choice={'type': 'function', 'function': {'name': 'get_weather'}},
                       response_format={'type': 'json_object'},
                       chat_template_kwargs={'enable_thinking': reasoning})
    original = copy.deepcopy(request.model_dump())
    parser = configured_parser(request=request, tool_parser='glm47', reasoning=reasoning)
    text = ('Checking.</think>' if reasoning else '') + _named_call('glm47', 'get_weather')
    if stream:
        deltas = parser.stream_chunk(text, [], final=True)
        calls = parser.tool_parser.build_tool_calls([call for delta, _ in deltas for call in delta.tool_calls or []])
        reason = ''.join(delta.reasoning_content or '' for delta, _ in deltas)
    else:
        _, calls, reason = parser.parse_complete(text)
    assert len(calls or []) == 1
    assert calls[0].function.name == 'get_weather'
    assert json.loads(calls[0].function.arguments) == {'city': 'Paris'}
    assert (reason or '') == ('Checking.' if reasoning else '')
    assert parser.request.response_format['type'] == 'structural_tag'
    assert request.model_dump() == original


@pytest.mark.parametrize('tools', [None, [], _tools()[1:], [_tools()[0], _tools()[0]]])
@pytest.mark.parametrize('tool_parser', ['glm47', 'intern-s1'])
def test_named_choice_rejects_missing_or_ambiguous_tool(configured_parser, tools, tool_parser):
    with pytest.raises(ValueError):
        configured_parser(tools=tools, tool_parser=tool_parser,
                          tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})


def test_named_choice_rejects_unsupported_parser(configured_parser):
    with pytest.raises(ValueError, match='does not support.*named'):
        configured_parser(tool_parser='llama3',
                          tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})


@pytest.mark.parametrize(
    'parser_name',
    [
        'qwen2d5',
        'qwen3',
        'qwen3coder',
        'kimi-k2',
        'glm47',
        'deepseek-v32',
        'deepseek-v4',
        'interns2-preview',
        'intern-s1',
    ],
)
@pytest.mark.parametrize('reasoning', [False, True])
def test_builtin_required_formats_compile(parser_name, reasoning, xgrammar_compiler, configured_parser):
    """Compile required tool formats across XGrammar's supported tag
    representations."""
    request = _request()
    tools = request.tools
    parser = configured_parser(
        request=request,
        reasoning=reasoning,
        tool_parser=parser_name,
    )
    response_format = parser.request.response_format

    assert response_format['type'] == 'structural_tag'
    formats = list(_walk_formats(response_format['format']))
    required_groups = [
        item for item in formats
        if item['type'] in ('tags_with_separator', 'triggered_tags') and item.get('at_least_one') is True
    ]
    assert required_groups

    serialized = str(response_format)
    for tool in tools:
        assert tool.function.name in serialized
        assert str(tool.function.parameters) in serialized

    xgr, compiler = xgrammar_compiler
    compiled = compile_response_format(compiler, response_format)
    assert isinstance(compiled, xgr.CompiledGrammar)


@pytest.mark.parametrize('reasoning', [False, True])
@pytest.mark.parametrize('call_count', [0, 1, 2])
@pytest.mark.parametrize('tool_parser', ['qwen3', 'interns2-preview'])
def test_required_grammar_requires_at_least_one_tool_call(
    configured_parser, xgrammar_compiler, reasoning, call_count, tool_parser,
):
    """Require a tool call before EOS, including after reasoning, and allow
    multiple calls."""
    parser = configured_parser(reasoning=reasoning, tool_parser=tool_parser)
    xgr, compiler = xgrammar_compiler
    matcher = xgr.GrammarMatcher(compile_response_format(compiler, parser.request.response_format))
    if tool_parser == 'interns2-preview':
        call = '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>'
    else:
        call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    text = 'Need to check.</think>\n\n' if reasoning else ''
    text += '\n'.join([call] * call_count)

    assert matcher.accept_string(text)
    assert matcher.accept_token(0) is (call_count > 0)


def test_required_rejects_tool_parser_without_response_format(monkeypatch):
    class UnsupportedToolParser(ToolParser):
        pass

    parser_cls = ResponseParserManager.get('default')
    monkeypatch.setattr(parser_cls, 'tool_parser_cls', UnsupportedToolParser)

    with pytest.raises(ValueError, match='does not support `tool_choice="required"`'):
        parser_cls(_request())


@pytest.mark.parametrize('reasoning', [False, True])
@pytest.mark.parametrize('stream', [False, True])
def test_required_interns1_tool_round_trip(configured_parser, xgrammar_compiler, reasoning, stream):
    """Require JSON calls and preserve their arguments in both modes."""
    parser = configured_parser(tool_parser='intern-s1', reasoning=reasoning)
    xgr, compiler = xgrammar_compiler
    matcher = xgr.GrammarMatcher(compile_response_format(compiler, parser.request.response_format))
    prefix = 'Need to search.</think>\n\n' if reasoning else ''
    assert matcher.accept_string(prefix)
    assert not matcher.accept_token(0)
    opener = parser.tool_parser.get_tool_open_tag()
    closer = parser.tool_parser.get_tool_close_tag()
    payloads = [
        '{"name": "get_weather", "parameters": {"city": "Paris"}}',
        '{"name": "get_time", "parameters": {"timezone": "UTC"}}',
    ]
    calls = [opener + payload + closer for payload in payloads]
    text = prefix + '\n'.join(calls)
    assert matcher.accept_string('\n'.join(calls))
    assert matcher.accept_string('\n')
    assert matcher.accept_token(0)
    if stream:
        deltas = []
        chunks = [prefix]
        for payload in payloads:
            chunks.extend([opener, *payload, closer, '\n'])
        for chunk in chunks:
            deltas.extend(parser.stream_chunk(chunk, []))
        deltas.extend(parser.stream_chunk('', [], final=True))
        names = [call.function.name for delta, _ in deltas for call in delta.tool_calls or []
                 if call.function and call.function.name]
        arguments = [''.join(call.function.arguments or '' for delta, _ in deltas for call in delta.tool_calls or []
                             if call.index == index and call.function) for index in range(2)]
    else:
        _, parsed_calls, _ = parser.parse_complete(text)
        names = [call.function.name for call in parsed_calls]
        arguments = [call.function.arguments for call in parsed_calls]
    assert names == ['get_weather', 'get_time']
    assert [json.loads(value) for value in arguments] == [{'city': 'Paris'}, {'timezone': 'UTC'}]


@pytest.mark.parametrize('payload', [
    '{"name": "unknown", "parameters": {}}',
    '{"name": "get_weather", "parameters": {"city": 42}}',
    '{"name": "get_weather", "parameters": {}}',
])
def test_required_interns1_tool_rejects_invalid_call(configured_parser, xgrammar_compiler, payload):
    """Enforce the selected tool's parameter schema, not just JSON syntax."""
    parser = configured_parser(tool_parser='intern-s1')
    xgr, compiler = xgrammar_compiler
    matcher = xgr.GrammarMatcher(compile_response_format(compiler, parser.request.response_format))
    assert not matcher.accept_string(parser.tool_parser.get_tool_open_tag() + payload)


def test_required_rejects_unsupported_builtin_tool_parser(configured_parser):
    with pytest.raises(ValueError, match='does not support `tool_choice="required"`'):
        configured_parser(tool_parser='llama3')


def test_required_overrides_response_format_without_mutating_tools(configured_parser):
    request = _request(response_format={'type': 'json_object'})
    original_tools = request.tools
    original_dump = [tool.model_dump() for tool in request.tools]

    parser = configured_parser(request=request)

    assert parser.request.response_format['type'] == 'structural_tag'
    assert request.tools is original_tools
    assert [tool.model_dump() for tool in request.tools] == original_dump


def test_required_complete_parsing_accepts_multiple_calls(configured_parser):
    parser = configured_parser()
    text = (
        '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
        '<tool_call>{"name":"get_time","arguments":{"timezone":"UTC"}}</tool_call>'
    )

    content, tool_calls, reasoning = parser.parse_complete(text)

    assert content is None
    assert reasoning is None
    assert [call.function.name for call in tool_calls] == ['get_weather', 'get_time']


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('actual_call', [False, True])
def test_required_ignores_tool_examples_in_reasoning(configured_parser, stream, actual_call):
    parser = configured_parser(reasoning=True)
    call = '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
    example = '{"name":"get_weather","arguments":{"city":"Paris"}}'
    chunks = [f'Example: {example}</think>', call if actual_call else 'No tool called.']
    if stream:
        deltas = []
        for chunk in chunks:
            deltas.extend(parser.stream_chunk(chunk, []))
        assert any(delta.tool_calls for delta, _ in deltas) is actual_call
    else:
        _, calls, _ = parser.parse_complete(''.join(chunks))
        assert bool(calls) is actual_call


def test_required_streaming_preserves_reasoning_and_split_tags(configured_parser):
    parser = configured_parser(reasoning=True)
    chunks = [
        'Need to ',
        'check</th',
        'ink>\n\n<tool_',
        'call>{"name":"get_weather",',
        '"arguments":{"city":"Paris"}}',
        '</tool_call>',
    ]
    reasoning_parts = []
    tool_deltas = []
    for chunk in chunks:
        for delta, _ in parser.stream_chunk(chunk, []):
            if delta.reasoning_content:
                reasoning_parts.append(delta.reasoning_content)
            if delta.tool_calls:
                tool_deltas.extend(delta.tool_calls)

    assert ''.join(reasoning_parts) == 'Need to check'
    assert any(call.function and call.function.name == 'get_weather' for call in tool_deltas)


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('prefix', ['', 'assistant text'])
@pytest.mark.parametrize('stop_str', ['', '<|im_end|>', '<custom-stop>'])
def test_required_preserves_text_and_stop_output(configured_parser, stream, prefix, stop_str):
    parser = configured_parser(include_stop_str_in_output=bool(stop_str), return_token_ids=True)
    text = prefix + '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
    if stream:
        deltas = parser.stream_chunk(text, [])
        deltas += parser.stream_chunk(stop_str, [0], final=True)
        content = ''.join(delta.content or '' for delta, _ in deltas)
    else:
        content, _, _ = parser.parse_complete(text + stop_str)
    assert (content or '') == prefix + stop_str


@pytest.mark.parametrize('tool_parser', ['qwen3coder', 'glm47'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('tool_choice', ['auto', 'required'])
def test_xml_direct_types(configured_parser, tool_parser, stream, tool_choice):
    values = {'string': '42', 'integer': 42, 'number': 1.5, 'boolean': True, 'null': None,
              'array': [1, 2], 'object': {'value': 42}}
    tools = _tools()[:1]
    tools[0]['function']['parameters'] = {
        'type': 'object', 'properties': {kind: {'type': kind} for kind in values}}
    parser = configured_parser(tools=tools, tool_parser=tool_parser, tool_choice=tool_choice)
    # XML string values are raw text, not JSON string literals.
    encoded = {kind: value if isinstance(value, str) else json.dumps(value) for kind, value in values.items()}
    if tool_parser == 'qwen3coder':
        payload = '<function=get_weather>' + ''.join(
            f'<parameter={kind}>{value}</parameter>' for kind, value in encoded.items()) + '</function>'
    else:
        payload = 'get_weather' + ''.join(
            f'<arg_key>{kind}</arg_key><arg_value>{value}</arg_value>' for kind, value in encoded.items())
    if stream:
        deltas = parser.stream_chunk('<tool_call>', [])
        deltas += parser.stream_chunk(payload, [])
        deltas += parser.stream_chunk('</tool_call>', [], final=True)
        arguments = ''.join(call.function.arguments or '' for delta, _ in deltas for call in delta.tool_calls or []
                            if call.function)
    else:
        _, calls, _ = parser.parse_complete(f'<tool_call>{payload}</tool_call>')
        arguments = calls[0].function.arguments
    assert json.loads(arguments) == values


@pytest.mark.parametrize('tool_parser', ['qwen3coder', 'glm47'])
@pytest.mark.parametrize('stream', [False, True])
def test_xml_required_format_round_trip(configured_parser, xgrammar_compiler, tool_parser, stream):
    tools = _tools()[:1]
    tools[0]['function']['parameters'] = {
        'type': 'object',
        'properties': {'value': {'type': 'integer'}},
        'required': ['value'],
    }
    parser = configured_parser(tools=tools, tool_parser=tool_parser)
    if tool_parser == 'qwen3coder':
        payload = '\n<function=get_weather>\n<parameter=value>\n42\n</parameter>\n</function>\n'
    else:
        payload = 'get_weather<arg_key>value</arg_key><arg_value>42</arg_value>'
    text = f'<tool_call>{payload}</tool_call>'

    xgr, compiler = xgrammar_compiler
    matcher = xgr.GrammarMatcher(compile_response_format(compiler, parser.request.response_format))
    assert matcher.accept_string(text)
    assert matcher.accept_token(0)
    if stream:
        deltas = parser.stream_chunk('<tool_call>', [])
        deltas.extend(parser.stream_chunk(payload, []))
        deltas.extend(parser.stream_chunk('</tool_call>', [], final=True))
        arguments = ''.join(call.function.arguments or '' for delta, _ in deltas for call in delta.tool_calls or []
                            if call.function)
    else:
        _, calls, _ = parser.parse_complete(text)
        arguments = calls[0].function.arguments
    assert json.loads(arguments) == {'value': 42}


@pytest.mark.parametrize(
    ('reasoning_parser', 'tool_parser', 'model', 'block_name'),
    [
        ('deepseek-v32', 'deepseek-v32', 'deepseek-ai/DeepSeek-V3.2', 'function_calls'),
        ('deepseek-v4', 'deepseek-v4', 'deepseek-ai/DeepSeek-V4', 'tool_calls'),
    ],
)
def test_deepseek_required_default_disables_reasoning_grammar(
    configured_parser,
    reasoning_parser,
    tool_parser,
    model,
    block_name,
):
    parser = configured_parser(
        request=_request(model=model),
        reasoning=True,
        reasoning_parser=reasoning_parser,
        tool_parser=tool_parser,
    )

    assert parser.request.response_format['format']['elements'][0]['type'] == 'const_string'

    completion = (
        f'\n\n<｜DSML｜{block_name}>\n'
        '<｜DSML｜invoke name="get_weather">\n'
        '<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>\n'
        '</｜DSML｜invoke>\n'
        f'</｜DSML｜{block_name}>'
    )
    content, tool_calls, reasoning = parser.parse_complete(completion)

    assert content is None
    assert reasoning is None
    assert tool_calls is not None
    assert tool_calls[0].function.name == 'get_weather'


def test_is_mandatory_tool_choice_helper():
    from lmdeploy.serve.openai.protocol import AllowedToolChoice, AllowedTools, ToolChoice, ToolChoiceFuncName
    from lmdeploy.serve.parsers.response_parser import is_mandatory_tool_choice

    assert is_mandatory_tool_choice('required') is True
    assert is_mandatory_tool_choice(ToolChoice(function=ToolChoiceFuncName(name='get_weather'))) is True
    assert is_mandatory_tool_choice(AllowedToolChoice(
        allowed_tools=AllowedTools(mode='required', tools=[{'type': 'function', 'function': {'name': 'get_weather'}}])
    )) is True
    assert is_mandatory_tool_choice('auto') is False
    assert is_mandatory_tool_choice('none') is False
    assert is_mandatory_tool_choice(AllowedToolChoice(
        allowed_tools=AllowedTools(mode='auto', tools=[{'type': 'function', 'function': {'name': 'get_weather'}}])
    )) is False


@pytest.mark.parametrize('tool_choice', [
    'required',
    {'type': 'function', 'function': {'name': 'get_weather'}},
    {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'required',
            'tools': [{'type': 'function', 'function': {'name': 'get_weather'}}],
        },
    },
])
def test_mandatory_tool_choice_rejects_missing_tool_parser_upfront(monkeypatch, tool_choice):
    parser_cls = ResponseParserManager.get('default')
    monkeypatch.setattr(parser_cls, 'tool_parser_cls', None)
    monkeypatch.setattr(parser_cls, 'reasoning_parser_cls', None)

    with pytest.raises(ValueError, match='tool-call parser'):
        parser_cls(_request(tool_choice=tool_choice))


@pytest.mark.parametrize('tool_parser', ['qwen3', 'glm47', 'intern-s1'])
@pytest.mark.parametrize('reasoning', [False, True])
def test_allowed_tools_required_constrains_grammar_to_allowed_subset(
    configured_parser, xgrammar_compiler, tool_parser, reasoning
):
    allowed_choice = {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'required',
            'tools': [{'type': 'function', 'function': {'name': 'get_weather'}}],
        },
    }
    parser = configured_parser(tool_parser=tool_parser, reasoning=reasoning, tool_choice=allowed_choice)
    response_format = parser.request.response_format
    assert response_format is not None
    assert response_format['type'] == 'structural_tag'
    assert 'get_weather' in str(response_format)
    assert 'get_time' not in str(response_format)

    xgr, compiler = xgrammar_compiler
    grammar = compile_response_format(compiler, response_format)
    separator = '\n\n' if tool_parser in ('qwen3', 'intern-s1') else ''
    prefix = 'Need to check.</think>' + separator if reasoning else ''
    allowed_call = _named_call(tool_parser, 'get_weather')
    disallowed_call = _named_call(tool_parser, 'get_time')

    for suffix, expected in [('', False), ('Hello', False), (allowed_call, True), (disallowed_call, False)]:
        matcher = xgr.GrammarMatcher(grammar)
        accepted = matcher.accept_string(prefix + suffix) and matcher.accept_token(0)
        assert accepted is expected, (tool_parser, reasoning, suffix)


def test_allowed_tools_required_falls_back_to_allowed_tools_definitions(configured_parser, xgrammar_compiler):
    allowed_choice = {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'required',
            'tools': [_tools()[0]],
        },
    }
    parser = configured_parser(tools=None, tool_parser='qwen3', reasoning=False, tool_choice=allowed_choice)
    response_format = parser.request.response_format
    assert response_format is not None
    assert 'get_weather' in str(response_format)
    assert 'get_time' not in str(response_format)

    xgr, compiler = xgrammar_compiler
    grammar = compile_response_format(compiler, response_format)
    matcher_ok = xgr.GrammarMatcher(grammar)
    assert matcher_ok.accept_string(_named_call('qwen3', 'get_weather')) and matcher_ok.accept_token(0)
    matcher_bad = xgr.GrammarMatcher(grammar)
    assert not (matcher_bad.accept_string(_named_call('qwen3', 'get_time')) and matcher_bad.accept_token(0))
