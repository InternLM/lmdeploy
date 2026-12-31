# Copyright (c) OpenMMLab. All rights reserved.
import pytest

from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.parsers.response_parser import BaseResponseParser
from lmdeploy.serve.parsers.tool_parser import ToolParserManager

from .helpers import feed_tool_payload, tool_arguments


@pytest.mark.parametrize('parser_name', ['qwen3', 'internlm', 'llama3'])
@pytest.mark.parametrize('arguments_first', [False, True])
def test_split_function_name_releases_arguments_only_after_name(parser_name, arguments_first):
    """An incomplete escaped name must retain its input and any earlier
    arguments."""
    parser = ToolParserManager.get(parser_name)()
    parser.begin_tool_block()
    arguments = '{"value":1,"value":2}'
    field = f'"{parser.argument_field}":{arguments}'
    prefix = f'{{{field},"name":' if arguments_first else '{"name":'
    suffix = '}' if arguments_first else f',{field}}}'

    pending, deltas = feed_tool_payload(parser, prefix + ' \n"get\\u0', final=False)
    assert pending == '"get\\u0'
    assert deltas == []

    pending, deltas = feed_tool_payload(parser, pending + '05fweather', final=False)
    assert pending == '"get\\u005fweather'
    assert deltas == []

    text = pending + '"' + suffix + (parser.get_tool_close_tag() or '') + ' tail'
    pending, deltas = feed_tool_payload(parser, text, final=False)

    assert pending == ' tail'
    assert parser.block_closed
    assert [delta.function.name for delta in deltas if delta.function.name is not None] == ['get_weather']
    assert deltas[0].function.arguments is None
    assert tool_arguments(deltas) == arguments


@pytest.mark.parametrize('parser_name', ['qwen3', 'internlm', 'llama3'])
def test_empty_envelope_does_not_leak_arguments_into_next_call(parser_name):
    """Closing an empty envelope must leave trailing input and allow a fresh
    call."""
    parser = ToolParserManager.get(parser_name)()
    close_tag = parser.get_tool_close_tag() or ''
    parser.begin_tool_block()

    pending, deltas = feed_tool_payload(parser, '{}' + close_tag + ' tail', final=False)
    assert pending == ' tail'
    assert parser.block_closed
    assert deltas == []

    parser.begin_tool_block()
    pending, deltas = feed_tool_payload(parser, '{"name":"f"}' + close_tag, final=True)

    assert pending == ''
    assert parser.block_closed
    assert [delta.function.name for delta in deltas if delta.function.name is not None] == ['f']
    assert tool_arguments(deltas) == '{}'


class _Qwen3ToolOnlyParser(BaseResponseParser):
    reasoning_parser_cls = None
    tool_parser_cls = ToolParserManager.get('qwen3')
    tokenizer = None


@pytest.mark.parametrize(
    'malformed_prefix,expected_calls',
    [
        ('<tool_call>{"name":"f", ', [('f', '{}'), ('g', '{}')]),
        ('<tool_call>  ', [('g', '{}')]),
        ('<tool_call>{"name":"f","arguments" ', [('f', '{}'), ('g', '{}')]),
        ('<tool_call>{"name":"f","arguments": ', [('f', '{}'), ('g', '{}')]),
    ],
)
def test_close_tag_after_whitespace_during_malformed_envelope_recovery(malformed_prefix, expected_calls):
    """Whitespace/comma skipping must not let recovery consume an outer close
    tag."""
    tools = [{'type': 'function', 'function': {'name': name, 'parameters': {}}} for name in ('f', 'g')]
    suffix = '</tool_call>OK<tool_call>{"name":"g","arguments":{}}</tool_call>'
    full = malformed_prefix + suffix

    complete_parser = _Qwen3ToolOnlyParser(
        ChatCompletionRequest(model='m', messages=[], stream=False, tools=tools, tool_choice='auto'))
    content, calls, _ = complete_parser.parse_complete(full)
    assert content == 'OK'
    assert [(call.function.name, call.function.arguments) for call in (calls or [])] == expected_calls

    # Streaming split right before </tool_call> and mid-</tool_call> must match parse_complete.
    for split_offset in (0, 1, 6):
        split_at = len(malformed_prefix) + split_offset
        stream_parser = _Qwen3ToolOnlyParser(
            ChatCompletionRequest(model='m', messages=[], stream=True, tools=tools, tool_choice='auto'))
        deltas = [
            delta for delta, _ in stream_parser.stream_chunk(full[:split_at], [])
            + stream_parser.stream_chunk(full[split_at:], [], final=True)
        ]
        stream_content = ''.join(delta.content or '' for delta in deltas)
        grouped: dict[int, list[str]] = {}
        names: dict[int, str] = {}
        for delta in deltas:
            for tc in delta.tool_calls or []:
                if tc.function and tc.function.name:
                    names[tc.index] = tc.function.name
                if tc.function and tc.function.arguments:
                    grouped.setdefault(tc.index, []).append(tc.function.arguments)
        stream_calls = [(names[idx], ''.join(grouped.get(idx, []))) for idx in sorted(names)]
        assert stream_content == 'OK'
        assert stream_calls == expected_calls
