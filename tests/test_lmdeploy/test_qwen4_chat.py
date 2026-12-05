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
