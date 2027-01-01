import asyncio
import sys

import pytest
from PIL import Image

from lmdeploy.serve.processors import MultimodalProcessor
from lmdeploy.vl.constants import Modality

multimodal_module = sys.modules[MultimodalProcessor.__module__]


def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class TestMergeMessageContent:
    """Test suite for merge_message_content function."""

    def test_missing_content_field(self):
        """Test that missing content field is added with empty string.

        This case occurs with assistant messages that only have tool_calls.
        """
        msg = {
            'role':
            'assistant',
            'tool_calls': [{
                'id': 'chatcmpl-tool-123',
                'type': 'function',
                'function': {
                    'name': 'get_weather',
                    'arguments': '{"city": "Paris"}'
                }
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert 'content' in result
        assert result['content'] == ''
        assert 'tool_calls' in result
        assert result['tool_calls'] == msg['tool_calls']

    def test_explicit_none_content(self):
        """Test that explicit None content is converted to empty string.

        This matches vLLM's behavior: None → [] → ''.join([]) → ''.
        """
        msg = {
            'role':
            'assistant',
            'content':
            None,
            'tool_calls': [{
                'id': 'chatcmpl-tool-456',
                'type': 'function',
                'function': {
                    'name': 'Bash',
                    'arguments': '{"command": "ls"}'
                }
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == ''
        assert 'tool_calls' in result

    def test_string_content_unchanged(self):
        """Test that string content remains unchanged."""
        msg = {'role': 'user', 'content': 'Hello, world!'}
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == 'Hello, world!'
        assert result is msg  # Should return the same object

    def test_single_text_block(self):
        """Test extraction of single text block from list content."""
        msg = {'role': 'user', 'content': [{'type': 'text', 'text': 'Single block'}]}
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == 'Single block'

    def test_multiple_text_blocks_newline_join(self):
        """Test that multiple text blocks are merged with newline separator.

        This matches vLLM's behavior: text_prompt = "\\n".join(texts)
        """
        msg = {
            'role':
            'user',
            'content': [{
                'type': 'text',
                'text': 'First block'
            }, {
                'type': 'text',
                'text': 'Second block'
            }, {
                'type': 'text',
                'text': 'Third block'
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == 'First block\nSecond block\nThird block'

    def test_mixed_content_types(self):
        """Test that only text blocks are extracted from mixed content.

        Non-text blocks (like image_url) should be filtered out.
        """
        msg = {
            'role':
            'user',
            'content': [{
                'type': 'text',
                'text': 'Analyze this image:'
            }, {
                'type': 'image_url',
                'image_url': {
                    'url': 'http://example.com/img.jpg'
                }
            }, {
                'type': 'text',
                'text': 'What do you see?'
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == 'Analyze this image:\nWhat do you see?'

    def test_empty_list_content(self):
        """Test that empty list content produces empty string."""
        msg = {'role': 'user', 'content': []}
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == ''

    def test_list_with_non_text_blocks_only(self):
        """Test content with only non-text blocks (e.g., only images)."""
        msg = {
            'role':
            'user',
            'content': [{
                'type': 'image_url',
                'image_url': {
                    'url': 'http://example.com/img1.jpg'
                }
            }, {
                'type': 'image_url',
                'image_url': {
                    'url': 'http://example.com/img2.jpg'
                }
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == ''

    def test_preserve_all_message_fields(self):
        """Test that all message fields are preserved during content merge."""
        msg = {
            'role': 'assistant',
            'content': [{
                'type': 'text',
                'text': 'Response'
            }],
            'tool_calls': [{
                'id': '123',
                'type': 'function'
            }],
            'name': 'assistant',
            'custom_field': 'custom_value'
        }
        result = MultimodalProcessor.merge_message_content(msg)

        assert result['content'] == 'Response'
        assert result['tool_calls'] == msg['tool_calls']
        assert result['name'] == 'assistant'
        assert result['custom_field'] == 'custom_value'
        assert set(result.keys()) == set(msg.keys())

    def test_text_block_with_missing_text_field(self):
        """Test handling of text block without 'text' field."""
        msg = {
            'role':
            'user',
            'content': [
                {
                    'type': 'text',
                    'text': 'First'
                },
                {
                    'type': 'text'
                },  # Missing 'text' field
                {
                    'type': 'text',
                    'text': 'Third'
                }
            ]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        # Missing text field should be treated as empty string
        assert result['content'] == 'First\n\nThird'

    def test_gpt_oss_tool_call_scenario(self):
        """Test the specific GPT-OSS tool call scenario from the bug report.

        When GPT-OSS assistant returns tool calls, content is empty/missing.
        """
        msg = {
            'role':
            'assistant',
            'tool_calls': [{
                'id': 'chatcmpl-tool-UK9rkwzMAyxt9DxBezk7E2',
                'type': 'function',
                'function': {
                    'name': 'Bash',
                    'arguments': '{"command": "ls", "description": "List files in current directory"}'
                }
            }]
        }
        result = MultimodalProcessor.merge_message_content(msg)

        # Should add content field with empty string
        assert 'content' in result
        assert result['content'] == ''
        # Should preserve tool_calls
        assert len(result['tool_calls']) == 1
        assert result['tool_calls'][0]['function']['name'] == 'Bash'


def test_async_parse_multimodal_item_supports_new_value_encodings(monkeypatch):
    """Test parsing direct-valued and dict-valued multimodal content."""
    image = Image.new('RGB', (1, 1))
    load_calls = []

    class FakeVideoMediaIO:

        def __init__(self, image_io=None, **kwargs):
            self.image_io = image_io
            self.kwargs = kwargs

    class FakeAudioMediaIO:

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def fake_load_from_url(data_src, media_io, allowed_media_domains=None):
        load_calls.append((data_src, type(media_io).__name__))
        if isinstance(media_io, FakeVideoMediaIO):
            return f'loaded:{data_src}', {'duration': 2}
        return f'loaded:{data_src}'

    monkeypatch.setattr(multimodal_module, 'VideoMediaIO', FakeVideoMediaIO)
    monkeypatch.setattr(multimodal_module, 'AudioMediaIO', FakeAudioMediaIO)
    monkeypatch.setattr(multimodal_module, 'load_from_url', fake_load_from_url)

    messages = [{
        'role':
        'user',
        'content': [
            {
                'type': 'text',
                'text': 'describe'
            },
            {
                'type': 'image_url',
                'image_url': {
                    'url': 'http://example.com/a.png',
                    'detail': 'low'
                }
            },
            {
                'type': 'image',
                'image': '/tmp/b.png',
                'detail': 'high'
            },
            {
                'type': 'image',
                'image': image,
                'source': 'camera'
            },
            {
                'type': 'image_data',
                'image_data': {
                    'data': image,
                    'detail': 'auto'
                }
            },
            {
                'type': 'video',
                'video': 'file:///tmp/a.mp4',
                'fps': 1
            },
            {
                'type': 'audio',
                'audio': 'file:///tmp/a.wav',
                'sample_rate': 16000
            },
            {
                'type': 'time_series',
                'time_series': {
                    'url': 'file:///tmp/a.npy',
                    'sr': 16000
                }
            },
        ]
    }]

    parsed = _run_async(MultimodalProcessor.async_parse_multimodal_item(messages))
    content = parsed[0]['content']

    assert content[0] == {'type': 'text', 'text': 'describe'}
    assert content[1] == {'type': Modality.IMAGE, 'data': 'loaded:http://example.com/a.png', 'detail': 'low'}
    assert content[2] == {'type': Modality.IMAGE, 'data': 'loaded:/tmp/b.png', 'detail': 'high'}
    assert content[3] == {'type': Modality.IMAGE, 'data': image, 'source': 'camera'}
    assert content[3]['data'] is image
    assert content[4] == {'type': Modality.IMAGE, 'data': image, 'detail': 'auto'}
    assert content[4]['data'] is image
    assert content[5] == {
        'type': Modality.VIDEO,
        'data': 'loaded:file:///tmp/a.mp4',
        'fps': 1,
        'video_metadata': {
            'duration': 2
        }
    }
    assert content[6] == {'type': Modality.AUDIO, 'data': 'loaded:file:///tmp/a.wav', 'sample_rate': 16000}
    assert content[7] == {'type': Modality.TIME_SERIES, 'data': 'loaded:file:///tmp/a.npy', 'sr': 16000}
    assert load_calls == [
        ('http://example.com/a.png', 'ImageMediaIO'),
        ('/tmp/b.png', 'ImageMediaIO'),
        ('file:///tmp/a.mp4', 'FakeVideoMediaIO'),
        ('file:///tmp/a.wav', 'FakeAudioMediaIO'),
        ('file:///tmp/a.npy', 'TimeSeriesMediaIO'),
    ]


def test_async_parse_multimodal_item_passes_allowed_media_domains(monkeypatch):
    """Test server-owned domain allowlist is forwarded to URL loaders."""
    load_calls = []

    class FakeVideoMediaIO:

        def __init__(self, image_io=None, **kwargs):
            self.image_io = image_io
            self.kwargs = kwargs

    def fake_load_from_url(data_src, media_io, allowed_media_domains=None):
        load_calls.append((data_src, type(media_io).__name__, allowed_media_domains))
        if isinstance(media_io, FakeVideoMediaIO):
            return f'loaded:{data_src}', {'duration': 2}
        return f'loaded:{data_src}'

    monkeypatch.setattr(multimodal_module, 'VideoMediaIO', FakeVideoMediaIO)
    monkeypatch.setattr(multimodal_module, 'load_from_url', fake_load_from_url)

    messages = [{
        'role':
        'user',
        'content': [
            {
                'type': 'image_url',
                'image_url': {
                    'url': 'https://example.com/a.png',
                }
            },
            {
                'type': 'video_url',
                'video_url': {
                    'url': 'https://example.com/a.mp4',
                }
            },
        ]
    }]

    _run_async(MultimodalProcessor.async_parse_multimodal_item(messages, allowed_media_domains=['example.com']))

    assert load_calls == [
        ('https://example.com/a.png', 'ImageMediaIO', ['example.com']),
        ('https://example.com/a.mp4', 'FakeVideoMediaIO', ['example.com']),
    ]


def test_format_prompts_defers_image_loading(monkeypatch):
    """Tuple prompt formatting should not load image data."""
    monkeypatch.setattr(multimodal_module, 'load_from_url', lambda *args, **kwargs: pytest.fail('unexpected load'))

    prompts = MultimodalProcessor.format_prompts(('describe', 'https://example.com/a.png'))

    assert prompts[0][0]['content'][0] == {'type': 'text', 'text': 'describe'}
    assert prompts[0][0]['content'][1] == {
        'type': 'image_url',
        'image_url': {
            'url': 'https://example.com/a.png'
        }
    }


def test_async_parse_multimodal_item_preserves_tool_image_content(monkeypatch):
    """Tool result images should be parsed in place like vLLM."""
    load_calls = []

    def fake_load_from_url(data_src, media_io, allowed_media_domains=None):
        load_calls.append((data_src, type(media_io).__name__))
        return f'loaded:{data_src}'

    monkeypatch.setattr(multimodal_module, 'load_from_url', fake_load_from_url)

    image_data_url = 'data:image/png;base64,abc'
    messages = [
        {
            'role': 'user',
            'content': 'describe the image from the tool result',
        },
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{
                'id': 'call_read',
                'type': 'function',
                'function': {
                    'name': 'file_read',
                    'arguments': '{}',
                },
            }],
        },
        {
            'role':
            'tool',
            'tool_call_id':
            'call_read',
            'content': [
                {
                    'type': 'text',
                    'text': 'Image file read successfully: file-read-demo.png',
                },
                {
                    'type': 'image_url',
                    'image_url': {
                        'url': image_data_url,
                        'detail': 'auto',
                    },
                },
            ],
        },
    ]

    parsed = _run_async(MultimodalProcessor.async_parse_multimodal_item(messages))

    assert len(parsed) == 3
    assert parsed[2]['role'] == 'tool'
    assert parsed[2]['tool_call_id'] == 'call_read'
    assert parsed[2]['content'][0] == {
        'type': 'text',
        'text': 'Image file read successfully: file-read-demo.png',
    }
    assert parsed[2]['content'][1]['type'] == Modality.IMAGE
    assert parsed[2]['content'][1]['data'] == f'loaded:{image_data_url}'
    assert parsed[2]['content'][1]['detail'] == 'auto'
    assert load_calls == [(image_data_url, 'ImageMediaIO')]


@pytest.mark.parametrize('item', [{'type': 'image_url'}, {'type': 'image', 'image': {}},
                                  {'type': 'time_series', 'time_series': {'sr': 16000}}])
def test_async_parse_multimodal_item_rejects_missing_payload(item):
    """Test missing multimodal payloads fail with a clear error."""
    messages = [{'role': 'user', 'content': [item]}]

    with pytest.raises(ValueError, match='Expected .* direct value or a dict containing "url" or "data"'):
        _run_async(MultimodalProcessor.async_parse_multimodal_item(messages))


def test_async_parse_multimodal_item_rejects_unknown_type():
    """Test unknown multimodal item types still fail explicitly."""
    messages = [{'role': 'user', 'content': [{'type': 'unknown_media', 'unknown_media': 'file:///tmp/a.bin'}]}]

    with pytest.raises(NotImplementedError, match='unknown type: unknown_media'):
        _run_async(MultimodalProcessor.async_parse_multimodal_item(messages))


def test_has_multimodal_input_detects_all_supported_types():
    """Test multimodal detection includes every supported item type."""
    processor = MultimodalProcessor(tokenizer=None, chat_template=None)

    for item_type in [
            'image_url', 'image_data', 'image', 'video_url', 'video', 'audio_url', 'audio', 'time_series_url',
            'time_series'
    ]:
        assert processor._has_multimodal_input([{'role': 'user', 'content': [{'type': item_type}]}])
    assert processor._has_multimodal_input([{'role': 'tool', 'content': [{'type': 'image_url'}]}])
    assert not processor._has_multimodal_input([{'role': 'user', 'content': [{'type': 'text', 'text': 'hello'}]}])


@pytest.mark.parametrize('role', ['user', 'assistant', 'system', 'developer', 'tool'])
def test_unknown_blocks_are_rejected_before_text_rendering(role):
    processor = MultimodalProcessor(tokenizer=None, chat_template=None)
    messages = [dict(role=role, content=[dict(type='unsupported_probe')])]

    with pytest.raises(ValueError, match=r'unsupported_probe.*messages\[0\]\.content\[0\]\.type'):
        _run_async(processor.get_prompt_input(messages, do_preprocess=True))


@pytest.mark.parametrize(
    'msg,expected_content',
    [
        # Basic cases
        ({
            'role': 'user',
            'content': 'test'
        }, 'test'),
        ({
            'role': 'user',
            'content': None
        }, ''),
        ({
            'role': 'assistant'
        }, ''),

        # List content cases
        ({
            'role': 'user',
            'content': [{
                'type': 'text',
                'text': 'a'
            }]
        }, 'a'),
        ({
            'role': 'user',
            'content': [{
                'type': 'text',
                'text': 'a'
            }, {
                'type': 'text',
                'text': 'b'
            }]
        }, 'a\nb'),

        # Empty cases
        ({
            'role': 'user',
            'content': []
        }, ''),
        ({
            'role': 'user',
            'content': [{
                'type': 'image_url'
            }]
        }, ''),
    ])
def test_merge_message_content_parametrized(msg, expected_content):
    """Parametrized test for various message content scenarios."""
    result = MultimodalProcessor.merge_message_content(msg)
    assert result['content'] == expected_content


def test_batch_message_processing():
    """Test processing multiple messages in a batch (typical usage pattern)."""
    messages = [{
        'role': 'user',
        'content': 'Hello'
    }, {
        'role': 'assistant',
        'tool_calls': [{
            'id': '123',
            'type': 'function'
        }]
    }, {
        'role': 'user',
        'content': [{
            'type': 'text',
            'text': 'Block 1'
        }, {
            'type': 'text',
            'text': 'Block 2'
        }]
    }]

    processed = [MultimodalProcessor.merge_message_content(msg) for msg in messages]

    # Verify all messages have content field
    assert all('content' in msg for msg in processed)

    # Verify content values
    assert processed[0]['content'] == 'Hello'
    assert processed[1]['content'] == ''
    assert processed[2]['content'] == 'Block 1\nBlock 2'

    # Should pass model.py assertion
    assert all(isinstance(m, dict) and 'role' in m and 'content' in m for m in processed)


def test_parse_multimodal_item_normalizes_missing_content():
    """Assistant messages with only tool_calls may omit the content key.

    The anthropic adapter emits this shape for pure tool_use turns; _parse_multimodal_item must not raise and must
    normalize content to '' so model.messages2prompt's per-message assertion holds.
    """
    messages = [{
        'role': 'assistant',
        'tool_calls': [{
            'id': 'chatcmpl-tool-xyz',
            'type': 'function',
            'function': {
                'name': 'Bash',
                'arguments': '{}'
            }
        }]
    }]
    out_messages = [None]

    MultimodalProcessor._parse_multimodal_item(0, messages, out_messages, {})

    assert out_messages[0]['content'] == ''
    assert out_messages[0]['tool_calls'] == messages[0]['tool_calls']
    assert all(isinstance(m, dict) and 'role' in m and 'content' in m for m in out_messages)


@pytest.mark.parametrize('prompt', ['x' * 2048, 'x' * 262144, [dict(role='user', content='a')] * 3])
def test_heavy_text_processing_yields_to_loop(monkeypatch, prompt):
    import threading
    from types import SimpleNamespace

    main = threading.get_ident()
    release = threading.Event()
    calls = []

    async def check():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def merge(msg, **kwargs):
            calls.append(('merge', threading.get_ident()))
            return msg

        def render(messages, **kwargs):
            calls.append(('render', threading.get_ident()))
            return 'rendered'

        def encode(text, add_bos):
            calls.append(('encode', threading.get_ident()))
            assert text == 'rendered' and add_bos
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=3)
            return [7, 3]

        processor = MultimodalProcessor(SimpleNamespace(encode=encode), SimpleNamespace(messages2prompt=render))
        monkeypatch.setattr(processor, 'merge_message_content', merge)
        task = asyncio.create_task(processor.get_prompt_input(prompt, True))
        try:
            await asyncio.wait_for(started.wait(), 3)
            assert not task.done()
        finally:
            release.set()
        assert await task == dict(prompt='rendered', input_ids=[7, 3])

    asyncio.run(check())
    assert [stage for stage, _ in calls] == (['merge'] * 3 if isinstance(prompt, list) else []) + ['render', 'encode']
    assert all(thread != main for _, thread in calls)


def test_short_string_inline_and_worker_errors_propagate():
    import threading
    from types import SimpleNamespace

    main = threading.get_ident()

    def encode(text, **kwargs):
        if text == 'short':
            assert threading.get_ident() == main
            return [1]
        raise ValueError('bad input')

    processor = MultimodalProcessor(SimpleNamespace(encode=encode), None)
    assert asyncio.run(processor.get_prompt_input('short', False))['input_ids'] == [1]
    with pytest.raises(ValueError, match='bad input'):
        asyncio.run(processor.get_prompt_input('x' * 8192, False))


def test_auxiliary_text_encoding_off_loop():
    import threading
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi import APIRouter

    from lmdeploy.serve.openai.endpoints.auxiliary import register
    from lmdeploy.serve.openai.protocol import EncodeRequest, PoolingRequest, PPLRequest

    main = threading.get_ident()

    def encode(text, add_bos=True):
        assert threading.get_ident() != main
        return [int(add_bos), len(text)]

    engine = SimpleNamespace(tokenizer=SimpleNamespace(encode=encode), model_name='mock',
                             chat_template=SimpleNamespace(get_prompt=lambda s: 'user ' + s),
                             async_get_ppl=AsyncMock(return_value=3.0),
                             async_get_reward_score=AsyncMock(return_value=[1., 2.]))
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    endpoints = {route.path: route.endpoint for route in router.routes}
    texts = ['x' * 8192, 'abc']
    req = EncodeRequest(input=texts, do_preprocess=True, add_bos=False)
    encoded = asyncio.run(endpoints['/v1/encode'](req))
    assert encoded.input_ids == [[0, 8197], [0, 8]] and encoded.length == [2, 2]
    assert asyncio.run(endpoints['/v1/encode'](EncodeRequest(input=texts[0]))).input_ids == [1, 8192]
    asyncio.run(endpoints['/pooling'](PoolingRequest(input=texts)))
    engine.async_get_reward_score.assert_awaited_once_with([[1, 8192], [1, 3]])
    asyncio.run(endpoints['/get_ppl'](PPLRequest(input=texts[0])))
    engine.async_get_ppl.assert_awaited_once_with([1, 8192])
