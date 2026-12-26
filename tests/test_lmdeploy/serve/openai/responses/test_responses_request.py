# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import json

import pytest
from openai.types.responses import ResponseFunctionToolCall

from lmdeploy.serve.openai.responses import ResponsesRequest
from lmdeploy.serve.openai.responses.protocol import ResponseInputOutputItem
from lmdeploy.serve.openai.responses.request import (
    messages_from_input,
    openai_tools_from_responses,
    to_generation_config,
    tool_choice_from_responses,
    validate_text_v1_request,
)


def test_responses_request_uses_structured_input_item_alias():
    item: ResponseInputOutputItem = ResponseFunctionToolCall(
        id='fc_1',
        call_id='call_1',
        name='search',
        arguments='{"query":"lmdeploy"}',
        type='function_call',
    )
    request = ResponsesRequest(model='fake-model', input=[item])

    assert messages_from_input(request) == [{
        'role': 'assistant',
        'content': None,
        'tool_calls': [{
            'id': 'call_1',
            'type': 'function',
            'function': {
                'name': 'search',
                'arguments': '{"query":"lmdeploy"}',
            },
        }],
    }]


def test_responses_string_input_maps_to_user_message():
    request = ResponsesRequest(model='fake-model', input='Hi there')

    assert messages_from_input(request) == [{'role': 'user', 'content': 'Hi there'}]


def test_responses_maps_instructions_and_typed_message_input():
    request = ResponsesRequest(
        model='fake-model',
        instructions='You are concise.',
        input=[{
            'type': 'message',
            'role': 'user',
            'content': [{
                'type': 'input_text',
                'text': 'Say hello.',
            }],
        }],
    )

    assert messages_from_input(request) == [
        {
            'role': 'system',
            'content': 'You are concise.',
        },
        {
            'role': 'user',
            'content': 'Say hello.',
        },
    ]


def test_responses_merges_multiple_system_messages():
    request = ResponsesRequest(
        model='fake-model',
        instructions='You are concise.',
        input=[
            {
                'type': 'message',
                'role': 'developer',
                'content': 'Follow the repo instructions.',
            },
            {
                'type': 'message',
                'role': 'system',
                'content': 'Use plain text.',
            },
            {
                'type': 'message',
                'role': 'user',
                'content': 'Say hello.',
            },
        ],
    )

    assert messages_from_input(request) == [
        {
            'role': 'system',
            'content': 'You are concise.\n\nFollow the repo instructions.\n\nUse plain text.',
        },
        {
            'role': 'user',
            'content': 'Say hello.',
        },
    ]


def test_responses_moves_developer_messages_before_conversation():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {
                'type': 'message',
                'role': 'user',
                'content': 'Say hello.',
            },
            {
                'type': 'message',
                'role': 'developer',
                'content': 'Follow the repo instructions.',
            },
        ],
    )

    assert messages_from_input(request) == [
        {
            'role': 'system',
            'content': 'Follow the repo instructions.',
        },
        {
            'role': 'user',
            'content': 'Say hello.',
        },
    ]


def test_responses_maps_function_call_history_to_chat_messages():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {
                'type': 'message',
                'role': 'user',
                'content': 'Search for lmdeploy.',
            },
            {
                'type': 'function_call',
                'call_id': 'call_123',
                'name': 'search',
                'arguments': '{"query":"lmdeploy"}',
            },
            {
                'type': 'function_call_output',
                'call_id': 'call_123',
                'output': '{"result":"ok"}',
            },
        ],
    )

    assert messages_from_input(request) == [
        {
            'role': 'user',
            'content': 'Search for lmdeploy.',
        },
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [{
                'id': 'call_123',
                'type': 'function',
                'function': {
                    'name': 'search',
                    'arguments': '{"query":"lmdeploy"}',
                },
            }],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_123',
            'content': '{"result":"ok"}',
        },
    ]


def test_responses_attaches_function_call_to_preceding_assistant_message():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {
                'type': 'message',
                'role': 'user',
                'content': 'Search for lmdeploy.',
            },
            {
                'type': 'message',
                'role': 'assistant',
                'content': [{
                    'type': 'output_text',
                    'text': 'Let me look it up. ',
                    'annotations': [],
                }],
            },
            {
                'type': 'function_call',
                'call_id': 'call_123',
                'name': 'search',
                'arguments': '{"query":"lmdeploy"}',
            },
            {
                'type': 'function_call_output',
                'call_id': 'call_123',
                'output': '{"result":"ok"}',
            },
        ],
    )

    # One assistant turn stays one message: replaying it as two consecutive
    # assistant messages renders an end-of-turn marker before the tool call.
    assert messages_from_input(request) == [
        {
            'role': 'user',
            'content': 'Search for lmdeploy.',
        },
        {
            'role': 'assistant',
            'content': 'Let me look it up. ',
            'tool_calls': [{
                'id': 'call_123',
                'type': 'function',
                'function': {
                    'name': 'search',
                    'arguments': '{"query":"lmdeploy"}',
                },
            }],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_123',
            'content': '{"result":"ok"}',
        },
    ]


def test_responses_merges_function_call_before_assistant_message():
    call_1 = {
        'type': 'function_call',
        'call_id': 'call_1',
        'name': 'search',
        'arguments': '{"query":"lmdeploy"}',
    }
    assistant_msg = {
        'type': 'message',
        'role': 'assistant',
        'content': [{
            'type': 'output_text',
            'text': 'Let me look it up.',
            'annotations': [],
        }],
    }
    user_msg = {
        'type': 'message',
        'role': 'user',
        'content': 'Search for lmdeploy.',
    }
    tool_output = {
        'type': 'function_call_output',
        'call_id': 'call_1',
        'output': '{"result":"ok"}',
    }

    expected = [
        {
            'role': 'user',
            'content': 'Search for lmdeploy.',
        },
        {
            'role': 'assistant',
            'content': 'Let me look it up.',
            'tool_calls': [{
                'id': 'call_1',
                'type': 'function',
                'function': {
                    'name': 'search',
                    'arguments': '{"query":"lmdeploy"}',
                },
            }],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_1',
            'content': '{"result":"ok"}',
        },
    ]

    msg_first = messages_from_input(
        ResponsesRequest(model='fake-model', input=[user_msg, assistant_msg, call_1, tool_output]))
    call_first = messages_from_input(
        ResponsesRequest(model='fake-model', input=[user_msg, call_1, assistant_msg, tool_output]))

    assert msg_first == expected
    assert call_first == expected

    call_2 = {
        'type': 'function_call',
        'call_id': 'call_2',
        'name': 'search',
        'arguments': '{"query":"responses"}',
    }
    tool_output_2 = {
        'type': 'function_call_output',
        'call_id': 'call_2',
        'output': '{"result":"done"}',
    }
    interleaved = messages_from_input(
        ResponsesRequest(
            model='fake-model',
            input=[user_msg, call_1, assistant_msg, call_2, tool_output, tool_output_2],
        ))
    assert interleaved == [
        expected[0],
        {
            **expected[1],
            'tool_calls': [
                expected[1]['tool_calls'][0],
                {
                    'id': 'call_2',
                    'type': 'function',
                    'function': {
                        'name': 'search',
                        'arguments': '{"query":"responses"}',
                    },
                },
            ],
        },
        expected[2],
        {
            'role': 'tool',
            'tool_call_id': 'call_2',
            'content': '{"result":"done"}',
        },
    ]


def test_responses_merges_function_call_with_empty_reasoning_and_assistant_text():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {'role': 'user', 'content': 'Check weather.'},
            {'type': 'reasoning', 'id': 'rs_empty', 'summary': []},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'weather', 'arguments': '{}'},
            {'type': 'message', 'role': 'assistant', 'content': 'Checking.'},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'sunny'},
        ],
    )

    assert messages_from_input(request) == [
        {'role': 'user', 'content': 'Check weather.'},
        {
            'role': 'assistant',
            'content': 'Checking.',
            'tool_calls': [{
                'id': 'call_1',
                'type': 'function',
                'function': {'name': 'weather', 'arguments': '{}'},
            }],
        },
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'sunny'},
    ]


@pytest.mark.parametrize('order', [
    ('call', 'msg', 'reason'),
    ('call', 'reason', 'msg'),
    ('reason', 'call', 'msg'),
    ('reason', 'msg', 'call'),
    ('msg', 'call', 'reason'),
    ('msg', 'reason', 'call'),
])
def test_responses_merges_call_text_and_reasoning_in_any_order(order):
    parts = {
        'call': {'type': 'function_call', 'call_id': 'call_1', 'name': 'weather', 'arguments': '{}'},
        'msg': {'type': 'message', 'role': 'assistant', 'content': 'Checking.'},
        'reason': {'type': 'reasoning', 'id': 'rs_1', 'summary': [{'type': 'summary_text', 'text': 'Need tool.'}]},
    }
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {'role': 'user', 'content': 'Check weather.'},
            *(parts[key] for key in order),
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'sunny'},
        ],
    )

    assert messages_from_input(request) == [
        {'role': 'user', 'content': 'Check weather.'},
        {
            'role': 'assistant',
            'content': 'Checking.',
            'reasoning_content': 'Need tool.',
            'tool_calls': [{
                'id': 'call_1',
                'type': 'function',
                'function': {'name': 'weather', 'arguments': '{}'},
            }],
        },
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'sunny'},
    ]


@pytest.mark.parametrize(('items', 'expected'), [
    (
        [
            {'role': 'user', 'content': 'Check.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
            {'role': 'assistant', 'content': 'First.'},
            {'role': 'assistant', 'content': 'Second.'},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'},
        ],
        [
            {'role': 'user', 'content': 'Check.'},
            {
                'role': 'assistant',
                'content': 'First.',
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }],
            },
            {'role': 'assistant', 'content': 'Second.'},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'ok'},
        ],
    ),
    (
        [
            {'role': 'user', 'content': 'Check.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
            {'role': 'assistant', 'content': ''},
            {'role': 'assistant', 'content': 'After empty.'},
        ],
        [
            {'role': 'user', 'content': 'Check.'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }],
            },
            {'role': 'assistant', 'content': 'After empty.'},
        ],
    ),
    (
        [
            {'role': 'user', 'content': 'Check.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
            {'role': 'assistant', 'content': 'Calling.'},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'},
            {'role': 'assistant', 'content': 'Done.'},
        ],
        [
            {'role': 'user', 'content': 'Check.'},
            {
                'role': 'assistant',
                'content': 'Calling.',
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }],
            },
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'ok'},
            {'role': 'assistant', 'content': 'Done.'},
        ],
    ),
    (
        [
            {'role': 'user', 'content': 'Check.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
            {'role': 'developer', 'content': 'Be brief.'},
            {'role': 'assistant', 'content': 'Next turn.'},
        ],
        [
            {'role': 'system', 'content': 'Be brief.'},
            {'role': 'user', 'content': 'Check.'},
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }],
            },
            {'role': 'assistant', 'content': 'Next turn.'},
        ],
    ),
    (
        [
            {'role': 'user', 'content': 'Check.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'lookup', 'arguments': '{}'},
            {'role': 'user', 'content': 'Stop and summarize.'},
            {'role': 'assistant', 'content': 'Summary.'},
        ],
        [
            {'role': 'user', 'content': 'Check.'},
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }],
            },
            {'role': 'user', 'content': 'Stop and summarize.'},
            {'role': 'assistant', 'content': 'Summary.'},
        ],
    ),
], ids=[
    'second_assistant_message',
    'empty_assistant_content',
    'after_tool_output',
    'after_developer_message',
    'after_user_message',
])
def test_responses_keeps_separate_assistant_turns_after_function_call(items, expected):
    assert messages_from_input(ResponsesRequest(model='fake-model', input=items)) == expected


def test_responses_groups_parallel_function_calls_into_one_message():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {
                'type': 'message',
                'role': 'user',
                'content': 'Search twice.',
            },
            {
                'type': 'function_call',
                'call_id': 'call_1',
                'name': 'search',
                'arguments': '{"query":"a"}',
            },
            {
                'type': 'function_call',
                'call_id': 'call_2',
                'name': 'search',
                'arguments': '{"query":"b"}',
            },
        ],
    )

    messages = messages_from_input(request)

    assert [message['role'] for message in messages] == ['user', 'assistant']
    assert messages[1]['tool_calls'] == [
        {
            'id': 'call_1',
            'type': 'function',
            'function': {
                'name': 'search',
                'arguments': '{"query":"a"}',
            },
        },
        {
            'id': 'call_2',
            'type': 'function',
            'function': {
                'name': 'search',
                'arguments': '{"query":"b"}',
            },
        },
    ]


def test_responses_rejects_non_string_function_call_arguments():
    request = ResponsesRequest(
        model='fake-model',
        input=[{
            'type': 'function_call',
            'call_id': 'call_123',
            'name': 'search',
            'arguments': {
                'query': 'lmdeploy',
            },
        }],
    )

    try:
        messages_from_input(request)
    except ValueError as err:
        assert 'Unsupported `arguments` in function_call item' in str(err)
    else:
        raise AssertionError(
            'non-string function_call arguments should be rejected')


def test_responses_maps_function_call_output_text_parts():
    request = ResponsesRequest(
        model='fake-model',
        input=[{
            'type': 'function_call_output',
            'call_id': 'call_123',
            'output': [{
                'type': 'input_text',
                'text': '{"result":"ok"}',
            }],
        }],
    )

    assert messages_from_input(request) == [{
        'role': 'tool',
        'tool_call_id': 'call_123',
        'content': '{"result":"ok"}',
    }]


def test_responses_maps_function_tools_to_openai_tools():
    request = ResponsesRequest(
        model='fake-model',
        input='Hi',
        tools=[{
            'type': 'function',
            'name': 'search',
            'description': 'demo',
            'parameters': {
                'type': 'object',
            },
        }, {
            'type': 'web_search',
        }],
    )

    tools = openai_tools_from_responses(request)

    assert tools is not None
    assert len(tools) == 1
    assert tools[0].function.name == 'search'
    assert tools[0].function.description == 'demo'
    assert tools[0].function.parameters == {'type': 'object'}


def test_responses_tool_choice_without_function_tools_validation():
    assert tool_choice_from_responses('auto', None) == 'none'
    assert tool_choice_from_responses('none', None) == 'none'

    for tool_choice in ('required', {'type': 'function', 'name': 'search'}):
        try:
            tool_choice_from_responses(tool_choice, None)
        except ValueError as err:
            assert 'tools' in str(err)
        else:
            raise AssertionError(
                f'{tool_choice!r} should require function tools')


def test_responses_named_tool_choice_must_match_function_tools():
    request = ResponsesRequest(
        model='fake-model',
        input='Hi',
        tools=[{
            'type': 'function',
            'name': 'search',
        }],
        tool_choice={
            'type': 'function',
            'name': 'missing',
        },
    )
    tools = openai_tools_from_responses(request)

    try:
        tool_choice_from_responses(request.tool_choice, tools)
    except ValueError as err:
        assert 'not found' in str(err)
    else:
        raise AssertionError(
            'named tool_choice should match one of the function tools')


def test_responses_explicit_unsupported_tool_choice_is_rejected():
    try:
        tool_choice_from_responses({'type': 'web_search_preview'}, None)
    except ValueError as err:
        assert 'Unsupported tool_choice type' in str(err)
    else:
        raise AssertionError(
            'explicit unsupported tool_choice should be rejected')


def test_responses_generation_config_mapping():
    request = ResponsesRequest(
        model='fake-model',
        input='Hi',
        max_output_tokens=32,
        temperature=0.2,
        top_p=0.9,
        top_k=20,
        stop=['!'],
        repetition_penalty=1.1,
        text={
            'format': {
                'type': 'json_schema',
                'name': 'answer',
                'schema': {
                    'type': 'object',
                },
                'strict': True,
            }
        },
    )

    gen_config = to_generation_config(request)

    assert gen_config.max_new_tokens == 32
    assert gen_config.temperature == 0.2
    assert gen_config.top_p == 0.9
    assert gen_config.top_k == 20
    assert gen_config.stop_words == ['!']
    assert gen_config.repetition_penalty == 1.1
    assert gen_config.response_format == {
        'type': 'json_schema',
        'json_schema': {
            'name': 'answer',
            'schema': {
                'type': 'object',
            },
            'strict': True,
        },
    }


def test_responses_rejects_unsupported_agentic_fields_for_text_v1():
    request = ResponsesRequest(model='fake-model',
                               input='Hi',
                               previous_response_id='resp_123')

    response = validate_text_v1_request(request)

    assert response is not None
    assert response.status_code == 400
    assert json.loads(
        response.body)['error']['param'] == 'previous_response_id'


def test_responses_rejects_unsupported_conversation_for_text_v1():
    request = ResponsesRequest(model='fake-model',
                               input='Hi',
                               conversation={'id': 'conv_123'})

    response = validate_text_v1_request(request)

    assert response is not None
    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'conversation'


def test_responses_rejects_unsupported_prompt():
    request = ResponsesRequest(model='fake-model',
                               input='Hi',
                               prompt={'id': 'pmpt_123'})

    response = validate_text_v1_request(request)

    assert response is not None
    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'prompt'


def test_responses_rejects_missing_input_for_text_v1():
    request = ResponsesRequest(model='fake-model')

    response = validate_text_v1_request(request)

    assert response is not None
    assert response.status_code == 400
    assert json.loads(response.body)['error']['param'] == 'input'


def test_responses_rejects_unsupported_input_items():
    request = ResponsesRequest(
        model='fake-model',
        input=[{
            'type': 'message',
            'role': 'user',
            'content': [{
                'type': 'input_audio',
                'input_audio': {'data': 'abc', 'format': 'wav'},
            }],
        }],
    )

    try:
        messages_from_input(request)
    except ValueError as err:
        assert 'input_audio' in str(err)
    else:
        raise AssertionError('input_audio should be rejected')


def test_responses_replays_reasoning_with_its_assistant_turn():
    request = ResponsesRequest(
        model='fake-model',
        input=[
            {'role': 'user', 'content': 'Check the status.'},
            {'type': 'reasoning', 'id': 'rs_1',
             'content': [{'type': 'reasoning_text', 'text': 'Use the '},
                         {'type': 'reasoning_text', 'text': 'status tool.'}],
             'summary': [{'type': 'summary_text', 'text': 'Look up the status.'}]},
            {'role': 'assistant', 'content': 'Checking.'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'get_status', 'arguments': '{}'},
            {'type': 'reasoning', 'id': 'rs_2', 'summary': [{'type': 'summary_text', 'text': ' Wait for its result.'}]},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ready'},
            {'type': 'reasoning', 'id': 'rs_empty', 'summary': []},
            {'role': 'assistant', 'content': 'It is ready.'},
        ],
    )

    assert messages_from_input(request) == [
        {'role': 'user', 'content': 'Check the status.'},
        {'role': 'assistant', 'content': 'Checking.',
         'reasoning_content': 'Use the status tool. Wait for its result.',
         'tool_calls': [{'id': 'call_1', 'type': 'function',
                         'function': {'name': 'get_status', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'ready'},
        {'role': 'assistant', 'content': 'It is ready.'},
    ]


@pytest.mark.parametrize('role', ['developer', 'system'])
def test_responses_reasoning_starts_new_turn_after_instruction(role):
    request = ResponsesRequest(input=[
        {'role': 'user', 'content': 'Start.'},
        {'role': 'assistant', 'content': 'First answer.'},
        {'role': role, 'content': 'Continue to the next step.'},
        {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'Consider the second step.'}]},
        {'role': 'assistant', 'content': 'Second answer.'},
    ])

    assert messages_from_input(request) == [
        {'role': 'system', 'content': 'Continue to the next step.'},
        {'role': 'user', 'content': 'Start.'},
        {'role': 'assistant', 'content': 'First answer.'},
        {'role': 'assistant', 'content': 'Second answer.', 'reasoning_content': 'Consider the second step.'},
    ]


@pytest.mark.parametrize(('fields', 'error'), [
    ({'content': 'invalid'}, 'Expected an array of text parts'),
    ({'summary': [{'text': 123}]}, r'input\[0\]\.summary\[0\]\.text'),
    ({'summary': [], 'encrypted_content': 'opaque'}, 'Encrypted reasoning'),
])
def test_responses_rejects_unusable_reasoning_items(fields, error):
    request = ResponsesRequest(input=[{'type': 'reasoning', 'id': 'rs_1', **fields}])

    with pytest.raises(ValueError, match=error):
        messages_from_input(request)
