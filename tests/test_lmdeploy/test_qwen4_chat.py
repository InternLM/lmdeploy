# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from unittest.mock import Mock

import pytest

from lmdeploy.model import HFChatTemplate
from lmdeploy.serve.anthropic.adapter import count_input_tokens
from lmdeploy.serve.processors import MultimodalProcessor


@pytest.mark.parametrize('continue_assistant', [False, True])
def test_qwen4_uses_segment_token_ids(continue_assistant):
    # Rendering to text loses the distinction between a user-written <think>
    # and an assistant delimiter. Only the native tokenizer sees both segments.
    template = HFChatTemplate.__new__(HFChatTemplate)
    template.uses_qwen4_encoder = True
    template.is_glm5_next = False
    template.tokenizer = Mock()
    parts = [dict(type='text', text='Keep '), dict(type='text', text='<think>')]
    messages = [dict(role='user', content=parts)]
    ids = [11, 12, 13]
    if continue_assistant:
        messages.append(dict(role='assistant', content='Continuing'))
    suffix = [248046, 198]
    template.tokenizer.apply_chat_template.return_value = ids + (suffix if continue_assistant else [])
    template.tokenizer.encode.return_value = suffix
    template.tokenizer.decode.return_value = 'rendered'
    processor = MultimodalProcessor(None, template)
    result = asyncio.run(processor.get_prompt_input(messages, do_preprocess=True, reasoning_effort='high'))
    template.tokenizer.apply_chat_template.assert_called_once_with(
        messages, tokenize=True, add_generation_prompt=not continue_assistant, tools=None, reasoning_effort='high')
    template.tokenizer.decode.assert_called_once_with(ids)
    assert result == dict(prompt='rendered', input_ids=ids)
    assert count_input_tokens(Mock(chat_template=template), messages) == len(ids)


def test_qwen4_explicit_jinja_override(hf_media_template):
    template = hf_media_template()
    template.uses_qwen4_encoder = True
    template.tokenizer.add_tokens(['override'])
    messages = [dict(role='user', content='<think>')]
    ids = template.encode_qwen4_messages(messages, chat_template='override')
    assert ids == template.tokenizer.encode('override', add_special_tokens=False)


def test_encode_endpoint_uses_qwen4_segment_ids():
    from fastapi import APIRouter

    from lmdeploy.serve.openai.endpoints.auxiliary import register
    from lmdeploy.serve.openai.protocol import EncodeRequest

    router = APIRouter()
    template = HFChatTemplate.__new__(HFChatTemplate)
    template.uses_qwen4_encoder = True
    template.tokenizer = Mock()
    template.tokenizer.apply_chat_template.return_value = [4, 5, 6]
    register(router, Mock(async_engine=Mock(chat_template=template)))
    endpoint = next(route.endpoint for route in router.routes if route.path == '/v1/encode')
    result = asyncio.run(endpoint(EncodeRequest(input='literal <think>', do_preprocess=True)))
    assert result.input_ids == [4, 5, 6]
    assert result.length == 3
