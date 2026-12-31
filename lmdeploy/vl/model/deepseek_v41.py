# Copyright (c) OpenMMLab. All rights reserved.
"""Multimodal frontend for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from PIL import Image

from lmdeploy.deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    _Prompt,
    merge_tool_messages,
    process_image_messages,
    sort_tool_results_by_call_order,
    tokenize_prompt,
)
from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor, _unwrap_hf_tokenizer
from lmdeploy.pytorch.multimodal.data_type import make_multimodal_content_hash
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.vl.constants import Modality
from lmdeploy.vl.model.base import VISION_MODELS, MultimodalSpecialTokens, VisionModel


@VISION_MODELS.register_module()
class DeepSeekV41VisionModel(VisionModel):
    """Prepare DeepSeek-V4.1 images for the native PyTorch vision tower."""

    _arch = ['DeepseekV41ForCausalLM']
    supports_expanded_image_tokens = True

    @classmethod
    def match(cls, config):
        """Return whether a HuggingFace config matches DeepSeek-V4.1 vision
        architecture."""
        arch = config.architectures[0] if getattr(config, 'architectures', None) else None
        if arch not in cls._arch:
            return False
        vcfg = getattr(config, 'vision_config', None)
        if vcfg is None:
            return False
        n_layers = (
            vcfg.get('num_hidden_layers', 32)
            if isinstance(vcfg, Mapping)
            else getattr(vcfg, 'num_hidden_layers', 32)
        )
        return int(n_layers) > 0

    def build_preprocessor(self, trust_remote_code: bool = False):
        """Validate backend and instantiate the V4.1 image preprocessor."""
        if self.backend not in ('', None, 'pytorch'):
            raise ValueError('DeepSeek-V4.1 image preprocessing currently supports only the PyTorch engine.')

        self.image_processor = V41ImageProcessor.from_config(self.hf_config, dtype=torch.bfloat16)
        self.tokenizer = Tokenizer(self.model_path, trust_remote_code=trust_remote_code)
        self.image_token = IMAGE_PLACEHOLDER
        self.image_token_id = int(self.image_processor.image_token_id)

        hf_tok = _unwrap_hf_tokenizer(self.tokenizer)
        if hasattr(hf_tok, 'convert_tokens_to_ids'):
            token_id = hf_tok.convert_tokens_to_ids(self.image_token)
            unk_id = getattr(hf_tok, 'unk_token_id', None)
            if token_id is not None and token_id != unk_id and int(token_id) != self.image_token_id:
                raise ValueError(
                    f'DeepSeek-V4.1 image placeholder token mismatch: '
                    f'tokenizer={token_id}, config={self.image_token_id}.'
                )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.image_token,
            image_token_id=self.image_token_id,
        )

    def _encode_prompt(self, input_prompt: str | list[int]) -> list[int]:
        """Encode a prompt string or token ID list using the V4.1 tokenizer."""
        if isinstance(input_prompt, str):
            hf_tok = _unwrap_hf_tokenizer(self.tokenizer)
            if isinstance(input_prompt, _Prompt):
                return tokenize_prompt(input_prompt, hf_tok)
            if hasattr(self.tokenizer, 'model'):
                return list(self.tokenizer.encode(input_prompt, add_bos=True))
            return list(hf_tok.encode(input_prompt))
        return [int(tok) for tok in input_prompt]

    @staticmethod
    def _build_context_shadow(context: list[dict]) -> list[dict[str, Any]]:
        """Build minimal shadow messages for historical context (tool-call
        order only, no image payloads)."""
        shadow_context: list[dict[str, Any]] = []
        for msg in context:
            role = msg.get('role')
            if role == 'developer':
                role = 'system'
            shadow: dict[str, Any] = {'role': role, 'content': ''}
            if 'tool_call_id' in msg:
                shadow['tool_call_id'] = msg['tool_call_id']
            if 'task' in msg:
                shadow['task'] = msg['task']
            if role == 'assistant' and msg.get('tool_calls'):
                shadow['tool_calls'] = [
                    {'id': tc.get('id') or tc.get('function', {}).get('id', '')}
                    if isinstance(tc, dict)
                    else tc
                    for tc in msg['tool_calls']
                ]
            shadow_context.append(shadow)
        return shadow_context

    @classmethod
    def _collect_ordered_images(
        cls,
        messages: list[dict],
        *,
        context_shadow: list[dict[str, Any]] | None = None,
        preserve_raw_order: bool = False,
    ) -> list[Any]:
        """Collect pre-loaded image payloads in final prompt placeholder order
        without deepcopying image data."""
        raw_images: list[Any] = []

        def _walk_blocks(blocks: list[Any]) -> list[Any]:
            shadow_blocks: list[Any] = []
            for block in blocks:
                if not isinstance(block, dict):
                    shadow_blocks.append(block)
                    continue
                modality = block.get('type')
                if modality is None:
                    continue
                if modality == 'text':
                    shadow_blocks.append({'type': 'text', 'text': ''})
                elif modality == 'image_url':
                    raise ValueError(
                        'DeepSeekV41VisionModel.preprocess only accepts pre-loaded PIL.Image or raw bytes; '
                        'unparsed image_url blocks must be loaded via MultimodalProcessor.'
                    )
                elif modality in (Modality.IMAGE, Modality.IMAGE.value):
                    if block.get('url') is not None or block.get('source') is not None:
                        raise ValueError(
                            'DeepSeekV41VisionModel.preprocess only accepts pre-loaded PIL.Image or raw bytes; '
                            'unparsed url/source image records must be loaded via MultimodalProcessor.'
                        )
                    payload = block.get('data')
                    if not isinstance(payload, (Image.Image, bytes, bytearray)):
                        raise ValueError(
                            'DeepSeekV41VisionModel.preprocess requires pre-loaded image payloads '
                            f'(PIL.Image.Image or bytes/bytearray), got {type(payload).__name__}.'
                        )
                    idx = len(raw_images)
                    raw_images.append(payload)
                    shadow_blocks.append({'type': 'image', 'data': f'#img{idx}'})
                elif modality == 'tool_result' and isinstance(block.get('content'), list):
                    shadow_blocks.append({
                        'type': 'tool_result',
                        'tool_use_id': block.get('tool_use_id', ''),
                        'content': _walk_blocks(block['content']),
                    })
                elif modality == 'tool_result':
                    shadow_blocks.append({
                        'type': 'tool_result',
                        'tool_use_id': block.get('tool_use_id', ''),
                        'content': '',
                    })
                else:
                    raise ValueError(f'DeepSeek-V4.1 only supports image inputs, got modality {modality!r}.')
            return shadow_blocks

        shadow_messages: list[dict[str, Any]] = []
        has_tool_structure = bool(
            context_shadow and any(m.get('role') == 'assistant' and m.get('tool_calls') for m in context_shadow)
        )
        for msg in messages:
            role = msg.get('role')
            if role == 'developer':
                role = 'system'
            shadow: dict[str, Any] = {'role': role}
            if 'tool_call_id' in msg:
                shadow['tool_call_id'] = msg['tool_call_id']
            if 'task' in msg:
                shadow['task'] = msg['task']
            if role == 'assistant' and msg.get('tool_calls'):
                has_tool_structure = True
                shadow['tool_calls'] = [
                    {'id': tc.get('id') or tc.get('function', {}).get('id', '')}
                    if isinstance(tc, dict)
                    else tc
                    for tc in msg['tool_calls']
                ]
            if role == 'tool':
                has_tool_structure = True

            content_blocks = msg.get('content_blocks')
            content = msg.get('content')
            if role == 'tool':
                # Match merge_tool_messages precedence: non-empty content_blocks wins when content is not a str.
                if content_blocks and isinstance(content_blocks, list) and not isinstance(content, str):
                    shadow['content_blocks'] = _walk_blocks(content_blocks)
                elif isinstance(content, list):
                    shadow['content'] = _walk_blocks(content)
                else:
                    shadow['content'] = ''
            elif isinstance(content_blocks, list):
                if any(isinstance(b, dict) and b.get('type') == 'tool_result' for b in content_blocks):
                    has_tool_structure = True
                shadow['content_blocks'] = _walk_blocks(content_blocks)
                if isinstance(content, str):
                    shadow['content'] = ''
            elif isinstance(content, list):
                if any(isinstance(b, dict) and b.get('type') == 'tool_result' for b in content):
                    has_tool_structure = True
                shadow['content'] = _walk_blocks(content)
            else:
                shadow['content'] = ''
            shadow_messages.append(shadow)

        if preserve_raw_order or len(raw_images) <= 1 or not has_tool_structure:
            return raw_images

        merged_ctx = merge_tool_messages(context_shadow) if context_shadow else []
        merged_msgs = merge_tool_messages(shadow_messages)
        ordered_msgs = sort_tool_results_by_call_order(merged_ctx + merged_msgs)[len(merged_ctx):]
        _, ordered_records = process_image_messages(ordered_msgs)
        return [raw_images[int(rec['data'][4:])] for rec in ordered_records]

    @staticmethod
    def has_input_ids(messages: list[dict]) -> bool:
        """Return whether user messages carry pre-tokenized input_ids
        payloads."""
        user_contents = [x.get('content') for x in messages if x.get('role') == 'user']
        if len(user_contents) != 1:
            return False
        content = user_contents[0]
        if not isinstance(content, list) or not content:
            return False
        first_item = content[0]
        return isinstance(first_item, dict) and isinstance(first_item.get('text'), list)

    @classmethod
    def get_input_prompt(
        cls,
        messages: list[dict],
        chat_template,
        tools: list[object] | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> str | list[int]:
        """Format multimodal chat messages into the V4.1 prompt text."""
        if cls.has_input_ids(messages):
            return messages[0]['content'][0]['text']
        prompt = chat_template.messages2prompt(messages, tools=tools, **(chat_template_kwargs or {}))
        context = chat_template_kwargs.get('context') if isinstance(chat_template_kwargs, Mapping) else None
        if isinstance(prompt, _Prompt):
            prompt._v41_context_shadow = cls._build_context_shadow(context) if context else []
        return prompt

    def preprocess(
        self,
        messages: list[dict],
        input_prompt: str | list[int],
        mm_processor_kwargs: dict[str, Any] | None = None,
        *,
        image_tokens_expanded: bool = False,
    ) -> dict[str, Any]:
        """Preprocess images and expand image tokens for DeepSeek-V4.1
        inference."""
        if image_tokens_expanded and (isinstance(input_prompt, str) or not input_prompt):
            raise ValueError('image_tokens_expanded requires a non-empty raw-ID prompt.')
        prompt_context_shadow = getattr(input_prompt, '_v41_context_shadow', None)
        mm_context = mm_processor_kwargs.get('context') if isinstance(mm_processor_kwargs, Mapping) else None
        if mm_context is not None:
            mm_context_shadow = self._build_context_shadow(mm_context)
            if prompt_context_shadow is not None and mm_context_shadow != prompt_context_shadow:
                raise ValueError('Conflicting context provided in mm_processor_kwargs and chat_template_kwargs.')
            context_shadow = mm_context_shadow
        else:
            context_shadow = prompt_context_shadow
        preserve_raw_order = image_tokens_expanded or self.has_input_ids(messages)
        raw_images = self._collect_ordered_images(
            messages,
            context_shadow=context_shadow,
            preserve_raw_order=preserve_raw_order,
        )
        if image_tokens_expanded and not raw_images:
            raise ValueError('image_tokens_expanded requires static images only.')

        prompt_tokens = self._encode_prompt(input_prompt)
        target_dtype = (
            self.mm_feature_dtype
            if isinstance(self.mm_feature_dtype, torch.dtype) and self.mm_feature_dtype.is_floating_point
            else torch.bfloat16
        )
        processed = self.image_processor.process_images(raw_images, dtype=target_dtype) if raw_images else []
        input_ids, _, offsets, _ = self.image_processor.build_token_layout(
            prompt_tokens,
            processed,
            expanded=image_tokens_expanded,
        )

        multimodal: list[dict[str, Any]] = []
        for item, offset in zip(processed, offsets):
            meta = dict(
                image_grid_thw=item.image_grid_thw,
                token_types=item.token_types,
                image_token_id=self.image_token_id,
            )
            multimodal.append(
                dict(
                    modality=Modality.IMAGE,
                    pixel_values=item.pixel_values,
                    image_grid_thw=item.image_grid_thw,
                    token_types=item.token_types,
                    content_hash=make_multimodal_content_hash(item.pixel_values, meta),
                    offset=offset,
                    image_token_id=self.image_token_id,
                    image_tokens=item.num_tokens,
                )
            )
        return dict(input_ids=input_ids, multimodal=multimodal)
