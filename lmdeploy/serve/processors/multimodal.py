# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from typing import Any, Literal

import PIL

from lmdeploy.model import MODELS, BaseChatTemplate, HFChatTemplate
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality
from lmdeploy.vl.media.audio import AudioMediaIO
from lmdeploy.vl.media.connection import load_from_url
from lmdeploy.vl.media.image import ImageMediaIO, apply_exif_orientation
from lmdeploy.vl.media.time_series import TimeSeriesMediaIO
from lmdeploy.vl.media.video import VideoMediaIO

logger = get_logger('lmdeploy')

MULTIMODAL_TYPES = (
    'image_url',
    'image_data',
    'image',
    'video_url',
    'video',
    'audio_url',
    'audio',
    'time_series_url',
    'time_series',
)


class UnsupportedMultimodalInputError(ValueError):
    """The requested media modality is unavailable on this model."""


class MultimodalProcessor:
    """Processor for handling prompt preprocessing, message content merging,
    and multimodal processing."""

    def __init__(self,
                 tokenizer: Tokenizer,
                 chat_template: BaseChatTemplate,
                 vl_encoder=None,
                 backend: str | None = None,
                 allowed_media_domains: list[str] | None = None,
                 defer_image_decode: bool = False):
        """Initialize MultimodalProcessor.

        Args:
            tokenizer: Tokenizer instance for encoding prompts.
            chat_template: Chat template instance for message processing.
            vl_encoder: Optional ImageEncoder instance for multimodal processing.
            backend: Optional backend name ('turbomind' or 'pytorch') for multimodal processing.
            allowed_media_domains: Optional HTTP(S) media URL domain allowlist.
        """
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.vl_encoder = vl_encoder
        self.backend = backend
        self.allowed_media_domains = allowed_media_domains
        self.defer_image_decode = defer_image_decode
        self._raw_text_encoder = None
        self._raw_text_executor = None
        hf_tokenizer = getattr(getattr(tokenizer, 'model', None), 'model', None)
        if (backend == 'pytorch' and os.getenv('LMDEPLOY_ASYNC_RAW_TEXT_TOKENIZER') == '1'
                and getattr(hf_tokenizer, 'is_fast', False)):
            # Use a private tokenizer on a single worker. Request templates,
            # detokenization and tokenizer settings stay on the main instance.
            self._raw_text_encoder = partial(deepcopy(tokenizer).encode, add_bos=True)
            self._raw_text_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='raw_text_tokenizer')

    def close(self):
        if self._raw_text_executor is not None:
            self._raw_text_executor.shutdown(wait=True, cancel_futures=True)
            self._raw_text_executor = None
            self._raw_text_encoder = None

    @staticmethod
    def merge_message_content(msg: dict, preserve_content_parts: bool = False) -> dict:
        """Merge multimodal content blocks and ensure content field exists.

        This function normalizes message content for the selected chat template:
        1. Missing content field -> add content='' (empty string)
        2. None content -> convert to content='' (empty string)
        3. String content -> return as-is
        4. List content -> preserve structured parts when requested, otherwise merge text blocks with newlines

        Args:
            msg: A message dict with 'role' and optionally 'content' field
            preserve_content_parts: Let the template render structured content lists directly.

        Returns:
            A message dict with 'content' field guaranteed to exist

        Note:
            This implementation is based on vLLM's content processing logic.
            vLLM uses "\n".join() for string-format templates; structured templates receive content parts.

        References:
            - vLLM content normalization:
              https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/chat_utils.py
              See _parse_chat_message_content() and _parse_chat_message_content_parts()
            - vLLM text merging logic:
              text_prompt = "\n".join(texts)
        """
        # If content is missing or None, convert to empty string (matches vLLM behavior)
        # This prevents Jinja2 template errors when rendering chat templates
        if 'content' not in msg or msg['content'] is None:
            result = dict(msg)
            result['content'] = ''
            return result

        # If content is already a string, return as-is
        if isinstance(msg['content'], str):
            return msg

        if preserve_content_parts and isinstance(msg['content'], list):
            return msg

        # If content is a list, merge all text blocks into a single string
        # This matches vLLM's behavior: text_prompt = "\n".join(texts)
        content_parts = []
        for block in msg['content']:
            if isinstance(block, dict) and block.get('type') == 'text':
                content_parts.append(block.get('text', ''))
        merged_content = '\n'.join(content_parts)

        # Preserve all other fields in the message (e.g., tool_calls)
        result = dict(msg)
        result['content'] = merged_content
        return result

    @staticmethod
    def _parse_multimodal_item(i: int,
                               in_messages: list[dict],
                               out_messages: list[dict],
                               media_io_kwargs: dict[str, Any],
                               allowed_media_domains: list[str] | None = None,
                               defer_image_decode: bool = False):
        """Synchronous helper to parse a single multimodal message item."""
        role = in_messages[i]['role']
        # OpenAI protocol allows tool_call messages with missing/null content;
        # the anthropic adapter emits exactly that for pure tool_use turns.
        # Normalize those to content='' so downstream chat-template asserts
        # (model.messages2prompt requires the key on every message) hold.
        content = in_messages[i].get('content')

        if role not in ('user', 'tool') or not isinstance(content, list):
            if content is None:
                normalized = dict(in_messages[i])
                normalized['content'] = ''
                out_messages[i] = normalized
                return
            out_messages[i] = in_messages[i]
            return

        out_message = dict(in_messages[i])
        out_message['content'] = []

        for item in content:
            item_type = item.get('type')
            if item_type == 'text':
                out_message['content'].append(item)
                continue

            item_val = item.get(item_type, {})
            if isinstance(item_val, dict):
                # value is a dict containing data and other params
                # msg = {'type': 'image_url', 'image_url': {'url': xxx, ...}}
                # msg = {'type': 'image', 'image': {'url': xxx, ...}}
                # msg = {'type': 'image_data', 'image_data': {'data': PIL.Image.Image, ...}}
                item_params = item_val.copy()
                data_src = item_params.pop('url', None) or item_params.pop('data', None)
            else:
                # value is a direct data reference
                # msg = {'type': 'image_url', 'image_url': 'xxx', ...}
                # msg = {'type': 'image', 'image': 'xxx', ...}
                item_params = {k: v for k, v in item.items() if k not in ('type', item_type)}
                data_src = item_val

            def _require_data_src():
                if data_src is not None:
                    return data_src
                raise ValueError(f'Invalid multimodal item at index {i}: {item}. '
                                 f'Expected "{item_type}" to be a direct value or a dict containing "url" or "data".')

            if item_type == 'image_data':
                modality = Modality.IMAGE
                data = _require_data_src()
            elif item_type in ('image_url', 'image'):
                modality = Modality.IMAGE
                data_src = _require_data_src()
                if isinstance(data_src, PIL.Image.Image):
                    data = data_src
                elif isinstance(data_src, str):
                    image_kwargs = dict(media_io_kwargs.get('image', {}), defer_decode=defer_image_decode)
                    data = load_from_url(data_src,
                                         ImageMediaIO(**image_kwargs),
                                         allowed_media_domains=allowed_media_domains)
                else:
                    raise ValueError(f'Invalid multimodal image item at index {i}: {item}. '
                                     'Expected a str URL/path/data URL or PIL.Image.Image.')
            elif item_type in ('video_url', 'video'):
                modality = Modality.VIDEO
                data, metadata = load_from_url(
                    _require_data_src(),
                    VideoMediaIO(image_io=ImageMediaIO(), **media_io_kwargs.get('video', {})),
                    allowed_media_domains=allowed_media_domains)
                item_params['video_metadata'] = metadata
            elif item_type in ('audio_url', 'audio'):
                modality = Modality.AUDIO
                data = load_from_url(_require_data_src(),
                                     AudioMediaIO(**media_io_kwargs.get('audio', {})),
                                     allowed_media_domains=allowed_media_domains)
            elif item_type in ('time_series_url', 'time_series'):
                modality = Modality.TIME_SERIES
                data = load_from_url(_require_data_src(),
                                     TimeSeriesMediaIO(**media_io_kwargs.get('time_series', {})),
                                     allowed_media_domains=allowed_media_domains)
            else:
                raise NotImplementedError(f'unknown type: {item_type}')

            # URL/path images are request-owned and already normalized by ImageMediaIO.
            if modality == Modality.IMAGE and isinstance(data_src, PIL.Image.Image):
                data = apply_exif_orientation(data)
            out_message['content'].append({'type': modality.value, 'data': data, **item_params})

        out_messages[i] = out_message

    @staticmethod
    async def async_parse_multimodal_item(messages: list[dict],
                                          media_io_kwargs: dict[str, Any] | None = None,
                                          allowed_media_domains: list[str] | None = None,
                                          defer_image_decode: bool = False) -> list[dict]:
        """Convert user-input multimodal data into GPT4V message format."""
        if isinstance(messages, dict):
            messages = [messages]
        assert isinstance(messages, list)

        out_messages = [None] * len(messages)
        media_io_kwargs = media_io_kwargs or {}
        loop = asyncio.get_event_loop()

        await asyncio.gather(*[
            loop.run_in_executor(None, MultimodalProcessor._parse_multimodal_item, i, messages, out_messages,
                                 media_io_kwargs, allowed_media_domains, defer_image_decode)
            for i in range(len(messages))
        ])
        return out_messages

    async def get_prompt_input(self,
                               prompt: str | list[dict],
                               do_preprocess: bool,
                               adapter_name: str | None = None,
                               tools: list[object] | None = None,
                               reasoning_effort: Literal['low', 'medium', 'high', 'max'] | None = None,
                               chat_template_kwargs: dict | None = None,
                               media_io_kwargs: dict[str, Any] | None = None,
                               mm_processor_kwargs: dict[str, Any] | None = None,
                               image_tokens_expanded: bool = False,
                               **kwargs):
        """Process prompt and return prompt string and input_ids.

        Handles both text-only and multimodal prompts. Multimodal input is
        rejected when no vision encoder is available.

        Args:
            prompt: Input prompt as string or list of message dicts.
            do_preprocess: Whether to apply chat template preprocessing.
            adapter_name: Adapter name for selecting chat template.
            tools: Optional list of tools.
            reasoning_effort: Optional reasoning effort level.
            chat_template_kwargs: Optional kwargs for chat template.
            media_io_kwargs: Optional kwargs for media IO operations.
            mm_processor_kwargs: Optional kwargs for multimodal processor.
            **kwargs: Additional keyword arguments.

        Returns:
            dict with 'prompt' (str) and 'input_ids' (list[int]) keys for text-only,
            or dict with multimodal data for multimodal prompts.

        Raises:
            ValueError: If multimodal input is provided to a text-only model.
        """
        # Handle string input
        if isinstance(prompt, str):
            return await self._get_text_prompt_input(prompt=prompt,
                                                     do_preprocess=do_preprocess,
                                                     adapter_name=adapter_name,
                                                     tools=tools,
                                                     reasoning_effort=reasoning_effort,
                                                     chat_template_kwargs=chat_template_kwargs,
                                                     **kwargs)

        # Handle list input
        elif isinstance(prompt, list):
            # Check if multimodal input exists
            has_multimodal_input = self._has_multimodal_input(prompt)

            if has_multimodal_input and self.vl_encoder is None:
                raise UnsupportedMultimodalInputError('Multimodal input is not supported by this model.')

            # If no multimodal input, use text-only processing
            if not has_multimodal_input:
                return await self._get_text_prompt_input(prompt=prompt,
                                                         do_preprocess=do_preprocess,
                                                         adapter_name=adapter_name,
                                                         tools=tools,
                                                         reasoning_effort=reasoning_effort,
                                                         chat_template_kwargs=chat_template_kwargs,
                                                         **kwargs)

            # Process multimodal input
            return await self._get_multimodal_prompt_input(messages=prompt,
                                                           do_preprocess=do_preprocess,
                                                           adapter_name=adapter_name,
                                                           tools=tools,
                                                           reasoning_effort=reasoning_effort,
                                                           chat_template_kwargs=chat_template_kwargs,
                                                           media_io_kwargs=media_io_kwargs,
                                                           mm_processor_kwargs=mm_processor_kwargs,
                                                           image_tokens_expanded=image_tokens_expanded,
                                                           **kwargs)
        else:
            raise RuntimeError(f'unsupported prompt type: {type(prompt)}')

    @staticmethod
    def format_prompts(prompts: Any) -> list[dict]:
        """Format prompts."""
        if not isinstance(prompts, list):
            prompts = [prompts]
        # str or batch of str
        if all(isinstance(prompt, str) for prompt in prompts):
            return prompts
        if (MultimodalProcessor._is_openai_message(prompts)
                or all(MultimodalProcessor._is_openai_message(prompt) for prompt in prompts)):
            return prompts
        if all(MultimodalProcessor._is_str_images_pair(prompt) for prompt in prompts):
            # batch of (prompt, image or [images]) or (image or [images], prompt) ->
            # [[openai_gpt4v_message], [openai_gpt4v_message], ...]
            return [[MultimodalProcessor._re_format_prompt_images_pair(prompt)] for prompt in prompts]
        raise ValueError(f'Unsupported prompts: {prompts}. Only support str, openai message format, '
                         'or (prompt, image or [images]) or (image or [images], prompt) pair.')

    @staticmethod
    def _is_openai_message(message) -> bool:
        """Check if the message conforms to openai message format."""
        return isinstance(message, list) and all(isinstance(msg, dict) for msg in message)

    @staticmethod
    def _is_str_images_pair(message) -> bool:
        """Check if the message is a (prompt, image or [images]) or (image or
        [images], prompt) pair."""
        if not (isinstance(message, tuple) and len(message) == 2):
            return False
        _1, _2 = message
        if MultimodalProcessor._is_image(_1) or MultimodalProcessor._is_image_list(_1):
            _1, _2 = _2, _1
        return isinstance(_1, str) and (MultimodalProcessor._is_image(_2) or MultimodalProcessor._is_image_list(_2))

    @staticmethod
    def _is_image(obj) -> bool:
        # image or image url or base64-encoded image data
        return (isinstance(obj, PIL.Image.Image)
                or isinstance(obj, str) and (obj.startswith('http') or obj.startswith('data:image')))

    @staticmethod
    def _is_image_list(obj) -> bool:
        return isinstance(obj, list) and all(MultimodalProcessor._is_image(img) for img in obj)

    @staticmethod
    def _re_format_prompt_images_pair(prompt: tuple) -> dict:
        """Reformat the prompt to openai message format."""
        messages = {'role': 'user', 'content': []}
        prompt, images = prompt
        prompt_first = True
        if MultimodalProcessor._is_image(prompt) or MultimodalProcessor._is_image_list(prompt):
            prompt, images = images, prompt
            prompt_first = False
        image_contents = []
        images = images if isinstance(images, list) else [images]
        for image in images:
            # 'image_url': means url or local path to image.
            # 'image_data': means PIL.Image.Image object.
            if isinstance(image, str):
                item = {'type': 'image_url', 'image_url': {'url': image}}
            elif isinstance(image, PIL.Image.Image):
                item = {'type': 'image_data', 'image_data': {'data': image}}
            else:
                raise ValueError('image should be a str(url/path) or PIL.Image.Image')
            image_contents.append(item)

        if prompt_first:
            messages['content'].append({'type': 'text', 'text': prompt})
            messages['content'].extend(image_contents)
        else:
            messages['content'].extend(image_contents)
            messages['content'].append({'type': 'text', 'text': prompt})
        return messages

    def _has_multimodal_input(self, messages: list[dict]) -> bool:
        """Validate block types before choosing text or multimodal
        processing."""
        has_multimodal_input = False
        for message_idx, message in enumerate(messages):
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for item_idx, item in enumerate(content):
                field = f'messages[{message_idx}].content[{item_idx}]'
                if not isinstance(item, dict):
                    raise ValueError(f'Invalid content block at `{field}`. Expected an object.')
                item_type = item.get('type')
                if item_type == 'text':
                    continue
                if item_type not in MULTIMODAL_TYPES:
                    raise ValueError(f'Unsupported content block type {item_type!r} at `{field}.type`.')
                # Scan the entire history: an earlier image must not hide an
                # invalid block later in this message or a subsequent turn.
                has_multimodal_input = True
        return has_multimodal_input

    async def _get_text_prompt_input(self,
                                     prompt: str | list[dict],
                                     do_preprocess: bool,
                                     adapter_name: str,
                                     tools: list[object] | None = None,
                                     reasoning_effort: Literal['low', 'medium', 'high', 'max'] | None = None,
                                     chat_template_kwargs: dict | None = None,
                                     **kwargs):
        """Process text-only prompt and return prompt string and input_ids."""
        if do_preprocess:
            # use adapter's chat template if possible
            chat_template = self.chat_template
            if adapter_name in MODELS.module_dict:
                chat_template = MODELS.module_dict[adapter_name]()
        else:
            chat_template = BaseChatTemplate()
        chat_template_kwargs = dict(chat_template_kwargs or {})
        if isinstance(prompt, list):
            # GLM-5.3 renders adjacent text parts without a separator. Preserve
            # them for its default tokenizer/template. Explicit request-level
            # overrides retain the existing string-content input contract.
            preserve_parts = (isinstance(chat_template, HFChatTemplate) and chat_template.is_glm5_next
                              and chat_template_kwargs.get('chat_template') is None)
            prompt = [self.merge_message_content(msg, preserve_content_parts=preserve_parts) for msg in prompt]
        template_reasoning_effort = reasoning_effort
        if template_reasoning_effort is None:
            template_reasoning_effort = chat_template_kwargs.pop('reasoning_effort', None)
        else:
            chat_template_kwargs.pop('reasoning_effort', None)
        prompt = chat_template.messages2prompt(prompt,
                                               tools=tools,
                                               reasoning_effort=template_reasoning_effort,
                                               **chat_template_kwargs)
        if prompt is None:
            raise ValueError(
                f'You are using base template to handle chat task. Please specify a `--chat-template` name chosen from `lmdeploy list` if you want to use OpenAI messages input.'  # noqa
            )
        if self._raw_text_executor is not None and not do_preprocess:
            loop = asyncio.get_running_loop()
            input_ids = await loop.run_in_executor(self._raw_text_executor, self._raw_text_encoder, prompt)
        else:
            input_ids = self.tokenizer.encode(prompt, add_bos=True)
        return {'prompt': prompt, 'input_ids': input_ids}

    async def _get_multimodal_prompt_input(self,
                                           messages: list[dict],
                                           do_preprocess: bool,
                                           adapter_name: str,
                                           tools: list[object] | None = None,
                                           reasoning_effort: Literal['low', 'medium', 'high', 'max'] | None = None,
                                           chat_template_kwargs: dict | None = None,
                                           media_io_kwargs: dict[str, Any] | None = None,
                                           mm_processor_kwargs: dict[str, Any] | None = None,
                                           image_tokens_expanded: bool = False,
                                           **kwargs):
        """Process multimodal prompt and return processed data for inference
        engines."""
        chat_template = self.chat_template if do_preprocess else BaseChatTemplate()
        # Match the text path: the top-level effort overrides template kwargs.
        # Copy the caller's dict so subsequent requests cannot inherit this value.
        chat_template_kwargs = dict(chat_template_kwargs or {})
        if reasoning_effort is not None:
            chat_template_kwargs['reasoning_effort'] = reasoning_effort
        if image_tokens_expanded:
            model = self.vl_encoder.model
            if (self.backend != 'pytorch' or not getattr(model, 'supports_expanded_image_tokens', False)
                    or not model.has_input_ids(messages)):
                raise ValueError('image_tokens_expanded requires a supported PyTorch raw-ID image processor')
            supplied_ids = messages[0]['content'][0]['text']
        # Mixed modalities retain the processor's existing eager media path.
        defer_image_decode = self.defer_image_decode and all(
            item.get('type') in ('text', 'image', 'image_url', 'image_data')
            for message in messages if isinstance(message.get('content'), list)
            for item in message['content'])
        messages = await self.async_parse_multimodal_item(messages,
                                                          media_io_kwargs,
                                                          allowed_media_domains=self.allowed_media_domains,
                                                          defer_image_decode=defer_image_decode)
        messages = chat_template.prepare_multimodal_messages(messages)

        if self.backend == 'turbomind':
            if self.vl_encoder._uses_new_preprocess:
                input_prompt = self.vl_encoder.model.get_input_prompt(messages=messages,
                                                                      chat_template=chat_template,
                                                                      tools=tools,
                                                                      chat_template_kwargs=chat_template_kwargs)
                results = await self.vl_encoder.preprocess(messages,
                                                           input_prompt=input_prompt,
                                                           mm_processor_kwargs=mm_processor_kwargs)
            else:
                results = await self.vl_encoder.preprocess(messages, mm_processor_kwargs=mm_processor_kwargs)
                if not self.vl_encoder.model._turbomind_native_vision:
                    results = await self.vl_encoder.async_infer(results)
                results = await self.vl_encoder.wrap_for_turbomind(messages=results,
                                                                chat_template=chat_template,
                                                                tokenizer=self.tokenizer,
                                                                tools=tools,
                                                                chat_template_kwargs=chat_template_kwargs)
        elif self.backend == 'pytorch':
            expanded_kwargs = {'image_tokens_expanded': True} if image_tokens_expanded else {}
            if self.vl_encoder._uses_new_preprocess:
                input_prompt = self.vl_encoder.model.get_input_prompt(messages=messages,
                                                                      chat_template=chat_template,
                                                                      tools=tools,
                                                                      chat_template_kwargs=chat_template_kwargs)
                results = await self.vl_encoder.preprocess(messages,
                                                           input_prompt=input_prompt,
                                                           mm_processor_kwargs=mm_processor_kwargs,
                                                           **expanded_kwargs)
                if image_tokens_expanded and results['input_ids'] != supplied_ids:
                    raise RuntimeError('Expanded image preprocessing changed the submitted token IDs.')
            else:
                results = await self.vl_encoder.preprocess(messages,
                                                           mm_processor_kwargs=mm_processor_kwargs)
                results = await self.vl_encoder.wrap_for_pytorch(messages=results,
                                                                 chat_template=chat_template,
                                                                 tokenizer=self.tokenizer,
                                                                 tools=tools,
                                                                 chat_template_kwargs=chat_template_kwargs)

        return results
