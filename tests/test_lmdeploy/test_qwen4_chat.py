# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from lmdeploy.model import HFChatTemplate
from lmdeploy.serve.anthropic.adapter import count_input_tokens
from lmdeploy.serve.processors import MultimodalProcessor
from lmdeploy.vl.model.base import MultimodalSpecialTokens
from lmdeploy.vl.model.qwen4 import Qwen4VisionModel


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


def test_qwen4_expands_images_from_segment_ids_in_prompt_order():
    image_id = 248056
    template = HFChatTemplate.__new__(HFChatTemplate)
    template.uses_qwen4_encoder = True
    template.is_glm5_next = False
    template.tokenizer = Mock()
    segment_ids = [10, image_id, 11, image_id, 12]
    template.tokenizer.apply_chat_template.return_value = segment_ids
    first = Image.new('RGB', (64, 32), 'red')
    second = Image.new('RGB', (32, 96), 'blue')
    vision = Qwen4VisionModel.__new__(Qwen4VisionModel)
    vision.mm_feature_dtype = torch.bfloat16
    vision.mm_tokens = MultimodalSpecialTokens(image_token='<|image_pad|>', image_token_id=image_id)
    expanded = [10, image_id, image_id, 11, image_id, image_id, image_id, 12]
    vision.processor = Mock(return_value=dict(input_ids=torch.tensor([expanded]),
                                              pixel_values=torch.arange(20).float().unsqueeze(-1),
                                              image_grid_thw=torch.tensor([[1, 2, 4], [1, 6, 2]])))
    encoder = Mock(model=vision, _uses_new_preprocess=True)

    async def preprocess(messages, **kwargs):
        return vision.preprocess(messages, **kwargs)

    encoder.preprocess = preprocess
    processor = MultimodalProcessor(None, template, encoder, backend='pytorch')
    message = dict(role='user', content=[dict(type='image_data', image_data={'data': first}),
                                        dict(type='text', text='literal <|image_pad|>'),
                                        dict(type='image_data', image_data={'data': second})])
    result = asyncio.run(processor.get_prompt_input([message], do_preprocess=True))
    vision.processor.assert_called_once_with(input_ids=segment_ids, images=[first, second],
                                             images_kwargs={}, return_tensors='pt')
    assert result['input_ids'] == expanded
    items = result['multimodal']
    assert [item['offset'] for item in items] == [(1, 3), (4, 7)]
    assert [item['pixel_values'][0].item() for item in items] == [0, 8]
    assert all(item['pixel_values'].dtype == torch.bfloat16 for item in items)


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
