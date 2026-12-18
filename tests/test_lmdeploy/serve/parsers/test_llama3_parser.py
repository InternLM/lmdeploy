import json

from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.parsers import ResponseParserManager
from lmdeploy.serve.parsers.tool_parser import ToolParserManager

from .helpers import first_stream_delta


def _build_parser(with_tools=True):
    cls = ResponseParserManager.get('default')
    cls.reasoning_parser_cls = None
    cls.tool_parser_cls = ToolParserManager.get('llama3')
    if not with_tools:
        return cls(request=ChatCompletionRequest(model='meta-llama/Llama-3.1-8B-Instruct', messages=[], stream=True))
    request = ChatCompletionRequest(
        model='meta-llama/Llama-3.1-8B-Instruct',
        messages=[],
        stream=True,
        tool_choice='auto',
        tools=[{
            'type': 'function',
            'function': {
                'name': 'find_user_id_by_name_zip',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'first_name': {
                            'type': 'string'
                        },
                        'last_name': {
                            'type': 'string'
                        },
                        'zip': {
                            'type': 'integer'
                        },
                    },
                },
            },
        }],
    )
    return cls(request=request)


def test_llama3_streaming_without_close_tag():
    parser = _build_parser()
    payload = ('{"name":"find_user_id_by_name_zip","parameters":{"first_name":"Chen",'
               '"last_name":"Johnson","zip":77004}}')

    delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk('<|python_tag|>', []))
    assert delta_msg is None
    assert tool_emitted is False

    delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk(payload, []))
    assert delta_msg is not None
    assert tool_emitted is True
    assert delta_msg.tool_calls is not None

    names = [c.function.name for c in delta_msg.tool_calls if c.function and c.function.name]
    args_text = ''.join(c.function.arguments or '' for c in delta_msg.tool_calls if c.function)
    assert names == ['find_user_id_by_name_zip']
    assert json.loads(args_text) == {
        'first_name': 'Chen',
        'last_name': 'Johnson',
        'zip': 77004,
    }


def test_llama3_streaming_emits_arguments_before_json_payload_complete():
    parser = _build_parser()

    reference = [
        ('<|python_tag|>', []),
        ('{"name":"find_user_id_by_name_zip","parameters":{"first_name":"Ch', [
            ('function', 'find_user_id_by_name_zip', None),
            (None, None, '{"first_name":"Ch'),
        ]),
        ('en","last_name":"Johnson","zip":77004', [
            (None, None, 'en","last_name":"Johnson","zip":77004'),
        ]),
    ]

    for chunk, expected_calls in reference:
        deltas = parser.stream_chunk(chunk, [])
        assert all(tool_emitted for _, tool_emitted in deltas)
        actual_calls = [
            (call.type, call.function.name, call.function.arguments)
            for delta_msg, _ in deltas
            for call in (delta_msg.tool_calls or [])
        ]
        assert actual_calls == expected_calls


def test_llama3_parse_complete_without_close_tag():
    parser = _build_parser()
    text = ('<|python_tag|>{"name":"find_user_id_by_name_zip","parameters":{"first_name":"Chen",'
            '"last_name":"Johnson","zip":77004}}')

    content, tool_calls, reasoning = parser.parse_complete(text)

    assert content is None
    assert reasoning is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == 'find_user_id_by_name_zip'
    assert json.loads(tool_calls[0].function.arguments) == {
        'first_name': 'Chen',
        'last_name': 'Johnson',
        'zip': 77004,
    }


def test_llama3_streaming_emits_plain_text_after_tool_call_finishes():
    parser = _build_parser()
    payload = ('{"name":"find_user_id_by_name_zip","parameters":{"first_name":"Chen",'
               '"last_name":"Johnson","zip":77004}}')

    parser.stream_chunk('<|python_tag|>', [])
    delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk(payload, []))
    assert delta_msg is not None
    assert tool_emitted is True

    delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk(' Done.', []))
    assert delta_msg is not None
    assert tool_emitted is False
    assert delta_msg.content == ' Done.'
    assert delta_msg.tool_calls is None


def test_llama3_preserves_post_tool_whitespace_across_chunk_boundaries():
    payload = ('{"name":"find_user_id_by_name_zip","parameters":{"first_name":"Chen",'
               '"last_name":"Johnson","zip":77004}}')
    text = f'<|python_tag|>{payload} Done.'

    single_chunk = _build_parser().stream_chunk(text, [], final=True)
    split_parser = _build_parser()
    split_chunks = split_parser.stream_chunk(f'<|python_tag|>{payload}', [])
    split_chunks.extend(split_parser.stream_chunk(' Done.', [], final=True))

    single_content = ''.join(delta.content or '' for delta, _ in single_chunk)
    split_content = ''.join(delta.content or '' for delta, _ in split_chunks)
    assert single_content == split_content == ' Done.'


# The Llama 3.1/3.2/3.3 chat templates render custom tool calls as bare JSON,
# without <|python_tag|>, so the model emits them that way too.
UNTAGGED_CALL = ('{"name": "find_user_id_by_name_zip", "parameters": {"first_name": "Chen", '
                 '"last_name": "Johnson", "zip": 77004}}')


def _tool_call_events(deltas):
    names = [c.function.name for d, _ in deltas for c in (d.tool_calls or []) if c.function and c.function.name]
    args = ''.join(c.function.arguments or '' for d, _ in deltas for c in (d.tool_calls or []) if c.function)
    content = ''.join(d.content or '' for d, _ in deltas)
    return names, args, content


def test_llama3_parse_complete_untagged_json_call():
    content, tool_calls, _ = _build_parser().parse_complete(UNTAGGED_CALL)

    assert content is None
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].function.name == 'find_user_id_by_name_zip'
    assert json.loads(tool_calls[0].function.arguments) == {'first_name': 'Chen', 'last_name': 'Johnson', 'zip': 77004}


def test_llama3_streaming_untagged_json_call_split_across_chunks():
    parser = _build_parser()
    chunks = ['\n', '{"', 'na', 'me": "find_user_id_by_name_zip", "parameters": {"first_name": "Chen", ',
              '"last_name": "Johnson", "zip": 77004}}']
    deltas = []
    for i, chunk in enumerate(chunks):
        deltas.extend(parser.stream_chunk(chunk, [], final=i == len(chunks) - 1))

    names, args, content = _tool_call_events(deltas)
    assert names == ['find_user_id_by_name_zip']
    assert json.loads(args) == {'first_name': 'Chen', 'last_name': 'Johnson', 'zip': 77004}
    assert content == ''


def test_llama3_plain_text_and_json_content_are_not_tool_calls():
    content, tool_calls, _ = _build_parser().parse_complete('Hello! How can I help?')
    assert content == 'Hello! How can I help?'
    assert tool_calls is None

    content, tool_calls, _ = _build_parser().parse_complete('{"answer": 42}')
    assert content == '{"answer": 42}'
    assert tool_calls is None

    # Without tools in the request, a JSON answer is content.
    content, tool_calls, _ = _build_parser(with_tools=False).parse_complete(UNTAGGED_CALL)
    assert content == UNTAGGED_CALL
    assert tool_calls is None


def test_llama3_plain_text_streams_without_waiting_for_more_input():
    parser = _build_parser()
    names, _, content = _tool_call_events(parser.stream_chunk('Sure', []))
    assert names == []
    assert content == 'Sure'
