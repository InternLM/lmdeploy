from __future__ import annotations

import pytest

from lmdeploy.serve.anthropic.adapter import (
    to_lmdeploy_messages,
    to_openai_messages,
)
from lmdeploy.serve.anthropic.protocol import MessagesRequest


def _make_request(*, messages, system=None):
    return MessagesRequest.model_validate(
        {
            'model': 'fake-model',
            'max_tokens': 32,
            'messages': messages,
            'system': system,
        })


def test_to_openai_messages_keeps_plain_text_messages():
    request = _make_request(messages=[{'role': 'user', 'content': 'hello'}])
    assert to_openai_messages(request) == [{'role': 'user', 'content': 'hello'}]


def test_to_openai_messages_preserves_system_role_message_order():
    request = _make_request(
        messages=[
            {
                'role': 'user',
                'content': 'first',
            },
            {
                'role': 'system',
                'content': 'mid-conversation instruction',
            },
            {
                'role': 'user',
                'content': 'second',
            },
        ])
    assert to_openai_messages(request) == [
        {
            'role': 'user',
            'content': 'first',
        },
        {
            'role': 'system',
            'content': 'mid-conversation instruction',
        },
        {
            'role': 'user',
            'content': 'second',
        },
    ]


def test_to_openai_messages_merges_inline_system_messages_at_the_front():
    request = _make_request(
        system='Top-level.',
        messages=[
            {
                'role': 'user',
                'content': 'first',
            },
            {
                'role': 'system',
                'content': 'Inline one.',
            },
            {
                'role': 'assistant',
                'content': 'ack',
            },
            {
                'role': 'system',
                'content': 'Inline two.',
            },
        ])

    expected = [
        {
            'role': 'system',
            'content': 'Top-level.Inline one.Inline two.',
        },
        {
            'role': 'user',
            'content': 'first',
        },
        {
            'role': 'assistant',
            'content': 'ack',
        },
    ]
    assert to_openai_messages(request, merge_inline_system=True) == expected
    assert to_lmdeploy_messages(request, merge_inline_system=True) == expected


def test_to_openai_messages_converts_system_text_blocks():
    request = _make_request(
        system=[
            {
                'type': 'text',
                'text': 'You are helpful.',
            },
            {
                'type': 'text',
                'text': 'Answer briefly.',
            },
        ],
        messages=[{
            'role': 'user',
            'content': 'hi',
        }],
    )
    assert to_openai_messages(request)[0] == {
        'role': 'system',
        'content': 'You are helpful.Answer briefly.',
    }


def test_to_openai_messages_skips_anthropic_billing_header_system_block():
    request = _make_request(
        system=[
            {
                'type': 'text',
                'text': 'x-anthropic-billing-header: request-hash',
            },
            {
                'type': 'text',
                'text': 'You are helpful.',
            },
        ],
        messages=[{
            'role': 'user',
            'content': 'hi',
        }],
    )
    assert to_openai_messages(request)[0] == {
        'role': 'system',
        'content': 'You are helpful.',
    }


def test_to_openai_messages_converts_image_blocks_to_openai_image_urls():
    request = _make_request(
        messages=[{
            'role': 'user',
            'content': [
                {
                    'type': 'text',
                    'text': 'describe these',
                },
                {
                    'type': 'image',
                    'source': {
                        'type': 'url',
                        'url': 'https://example.com/cat.png',
                    },
                },
                {
                    'type': 'image',
                    'source': {
                        'type': 'base64',
                        'media_type': 'image/png',
                        'data': 'abc123',
                    },
                },
            ],
        }])
    assert to_openai_messages(request) == [{
        'role': 'user',
        'content': [
            {
                'type': 'text',
                'text': 'describe these',
            },
            {
                'type': 'image_url',
                'image_url': {
                    'url': 'https://example.com/cat.png',
                },
            },
            {
                'type': 'image_url',
                'image_url': {
                    'url': 'data:image/png;base64,abc123',
                },
            },
        ],
    }]


def test_to_openai_messages_maps_tool_use_to_tool_calls():
    request = _make_request(
        messages=[{
            'role': 'assistant',
            'content': [{
                'type': 'tool_use',
                'id': 'toolu_123',
                'name': 'search',
                'input': {
                    'query': 'lmdeploy'
                },
            }],
        }])
    messages = to_openai_messages(request)
    assert messages == [{
        'role': 'assistant',
        'tool_calls': [{
            'id': 'toolu_123',
            'type': 'function',
            'function': {
                'name': 'search',
                'arguments': '{"query": "lmdeploy"}',
            },
        }],
    }]


def test_to_openai_messages_uses_vllm_style_fallback_tool_call_id():
    request = _make_request(
        messages=[{
            'role': 'assistant',
            'content': [{
                'type': 'tool_use',
                'name': 'search',
                'input': {
                    'query': 'lmdeploy'
                },
            }],
        }])
    tool_call_id = to_openai_messages(request)[0]['tool_calls'][0]['id']
    assert tool_call_id.startswith('call_')


def test_to_openai_messages_maps_user_tool_result_to_tool_role_message():
    request = _make_request(
        messages=[
            {
                'role': 'assistant',
                'content': [{
                    'type': 'tool_use',
                    'id': 'toolu_123',
                    'name': 'search',
                    'input': {
                        'query': 'lmdeploy'
                    },
                }],
            },
            {
                'role': 'user',
                'content': [{
                    'type': 'tool_result',
                    'tool_use_id': 'toolu_123',
                    'content': [{
                        'type': 'text',
                        'text': 'LMDeploy serves LLMs.',
                    }],
                }],
            },
        ])
    messages = to_openai_messages(request)
    assert messages[1] == {
        'role': 'tool',
        'tool_call_id': 'toolu_123',
        'content': 'LMDeploy serves LLMs.',
    }


@pytest.mark.parametrize('content', ['not found', [{'type': 'text', 'text': 'not found'}], None])
def test_tool_result_error_survives_generation_and_token_counting(content):
    result = dict(type='tool_result', tool_use_id='first', content=content)
    request = _make_request(messages=[dict(role='user', content=[
        dict(result, is_error=True),
        dict(result, tool_use_id='second', is_error=False),
    ])])

    payload = 'not found' if content else ''
    error = 'Tool execution failed.' + ('\n' + payload if payload else '')
    assert to_openai_messages(request) == [
        dict(role='tool', tool_call_id='first', content=error),
        dict(role='tool', tool_call_id='second', content=payload),
    ]
    counted = to_lmdeploy_messages(request)[0]['content']
    assert counted.count('Tool execution failed.') == 1
    assert error in counted


@pytest.mark.parametrize('image_first', [True, False])
def test_tool_result_error_keeps_image_and_text_in_the_same_tool_message(image_first):
    url = 'https://example.com/error.png'
    image = dict(type='image', source=dict(type='url', url=url))
    image_url = dict(type='image_url', image_url=dict(url=url))
    text = dict(type='text', text='see screenshot')
    content = [image, text] if image_first else [text, image]
    result = dict(type='tool_result', tool_use_id='image', is_error=True, content=content)
    request = _make_request(messages=[dict(role='user', content=[result])])
    expected = [image_url, text] if image_first else [text, image_url]
    assert to_openai_messages(request) == [
        dict(role='tool', tool_call_id='image', content=[
            dict(type='text', text='Tool execution failed.\n'),
            *expected,
        ])
    ]


def test_to_openai_messages_keeps_tool_result_images_with_tool_id():
    request = _make_request(
        messages=[{
            'role': 'user',
            'content': [{
                'type': 'tool_result',
                'tool_use_id': 'toolu_123',
                'content': [
                    {
                        'type': 'text',
                        'text': 'see image',
                    },
                    {
                        'type': 'image',
                        'source': {
                            'type': 'base64',
                            'media_type': 'image/jpeg',
                            'data': 'xyz789',
                        },
                    },
                ],
            }],
        }])
    assert to_openai_messages(request) == [
        {
            'role': 'tool',
            'tool_call_id': 'toolu_123',
            'content': [{
                'type': 'text',
                'text': 'see image',
            }, {
                'type': 'image_url',
                'image_url': {
                    'url': 'data:image/jpeg;base64,xyz789',
                },
            }],
        },
    ]


def test_to_openai_messages_puts_assistant_tool_result_into_content():
    request = _make_request(
        messages=[{
            'role': 'assistant',
            'content': [{
                'type': 'tool_result',
                'tool_use_id': 'toolu_123',
                'content': 'search done',
            }],
        }])
    messages = to_openai_messages(request)
    assert messages == [{
        'role': 'assistant',
        'content': 'Tool result: search done',
    }]


def test_to_openai_messages_maps_signed_thinking_block_to_reasoning_content():
    request = _make_request(
        messages=[{
            'role': 'assistant',
            'content': [{
                'type': 'thinking',
                'thinking': 'internal chain',
                'signature': 'lmdeploy-local',
            }],
        }])
    messages = to_openai_messages(request)
    assert messages == [{
        'role': 'assistant',
        'reasoning_content': 'internal chain',
    }]


def test_to_openai_messages_ignores_redacted_thinking_block():
    request = _make_request(
        messages=[{
            'role': 'assistant',
            'content': [{
                'type': 'redacted_thinking',
                'data': 'opaque',
            }],
        }])
    assert to_openai_messages(request) == []


def test_to_openai_messages_skips_empty_user_tool_result_block_message():
    request = _make_request(
        messages=[{
            'role': 'user',
            'content': [{
                'type': 'tool_result',
                'tool_use_id': 'toolu_123',
                'content': None,
            }],
        }])
    messages = to_openai_messages(request)
    assert messages == [{
        'role': 'tool',
        'tool_call_id': 'toolu_123',
        'content': '',
    }]
