# Copyright (c) OpenMMLab. All rights reserved.

import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import torch

from lmdeploy.messages import PytorchEngineConfig, TurbomindEngineConfig, VisionConfig
from lmdeploy.utils import is_bf16_supported
from lmdeploy.vl.model.builder import load_vl_model


def _get_hf_config_mm_feature_dtype(hf_config) -> torch.dtype | None:
    """Get multimodal feature dtype from the original Transformers config."""

    def _to_torch_dtype(dtype):
        if isinstance(dtype, torch.dtype):
            return dtype
        if isinstance(dtype, str):
            return getattr(torch, dtype.removeprefix('torch.'), None)
        return None

    if hf_config is None:
        return None

    configs = [hf_config, getattr(hf_config, 'text_config', None), getattr(hf_config, 'llm_config', None)]

    # for qwen3-omni thinker
    if hasattr(hf_config, 'thinker_config'):
        configs.append(hf_config.thinker_config)

    for config in configs:
        if config is None:
            continue
        for attr_name in ('dtype', 'torch_dtype'):
            dtype = _to_torch_dtype(getattr(config, attr_name, None))
            if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
                return dtype
    return None


def _resolve_mm_feature_dtype(hf_config, backend_config) -> torch.dtype | None:
    """Resolve multimodal feature dtype.

    HF config provides the default. An explicit backend dtype overrides it,
    while ``auto`` keeps the HF-derived dtype.
    """
    dtype = _get_hf_config_mm_feature_dtype(hf_config)
    backend_dtype = getattr(backend_config, 'dtype', 'auto')
    device_type = getattr(backend_config, 'device_type', 'cuda')
    if backend_dtype != 'auto':
        dtype = {
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
        }[backend_dtype]
    if dtype == torch.bfloat16 and not is_bf16_supported(device_type):
        dtype = torch.float16
    return dtype


def _raise_exception_on_finish(task: asyncio.Task) -> None:
    """Raise exception on finish."""
    try:
        task.result()
    except asyncio.CancelledError:
        return
    except Exception as e:
        raise e


class ImageEncoder:
    """Image encoder."""

    def __init__(
        self,
        model_path: str,
        backend: str,
        vision_config: VisionConfig = None,
        backend_config: TurbomindEngineConfig | PytorchEngineConfig | None = None,
        trust_remote_code: bool = False,
    ):
        self.model = load_vl_model(model_path,
                                   backend,
                                   backend_config=backend_config,
                                   trust_remote_code=trust_remote_code)
        self.mm_feature_dtype = _resolve_mm_feature_dtype(
            getattr(self.model, 'hf_config', None), backend_config)
        if self.model is not None and hasattr(self.model, 'set_mm_feature_dtype'):
            self.model.set_mm_feature_dtype(self.mm_feature_dtype)
        if vision_config is None:
            vision_config = VisionConfig()
        self.vision_config = vision_config
        if self.model.supports_image_cache:
            max_bytes = vision_config.image_cache_max_bytes
            if max_bytes is None:
                from lmdeploy.pytorch import envs
                max_bytes = envs.image_cache_max_bytes
            if max_bytes < 0:
                raise ValueError('image_cache_max_bytes must be non-negative')
            self.model.image_cache.max_bytes = max_bytes
            # Match Engine.from_pretrained's frontend-to-engine transport,
            # independently of the engine's distributed executor backend.
            self.model.image_cache.share_memory = (backend == 'pytorch'
                                                   and backend_config is not None
                                                   and backend_config.enable_mp_engine
                                                   and backend_config.mp_engine_backend == 'mp')
        self.max_batch_size = vision_config.max_batch_size
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._uses_new_preprocess = self._is_new_preprocess_api(self.model)
        torch.cuda.empty_cache()

    @staticmethod
    def _is_new_preprocess_api(model) -> bool:
        """New-style preprocess takes `input_prompt` + `mm_processor_kwargs`,
        legacy takes only `messages`."""
        if model is None:
            return False
        sig = inspect.signature(model.preprocess).parameters
        return 'input_prompt' in sig and 'mm_processor_kwargs' in sig

    async def preprocess(self,
                         messages: list[dict],
                         input_prompt: str | list[int] | None = None,
                         mm_processor_kwargs: dict[str, Any] | None = None,
                         *, image_tokens_expanded: bool = False) -> list[dict]:
        """Preprocess multimodal data in the messages."""
        preprocess = self.model.preprocess
        if image_tokens_expanded:
            if not isinstance(input_prompt, list) or not input_prompt:
                raise ValueError('image_tokens_expanded requires a non-empty raw-ID prompt')
            preprocess = partial(preprocess, image_tokens_expanded=True)
        if self._uses_new_preprocess:
            future = asyncio.get_event_loop().run_in_executor(
                self.executor, preprocess, messages, input_prompt, mm_processor_kwargs)
        else:
            future = asyncio.get_event_loop().run_in_executor(
                self.executor, self.model.preprocess, messages)
        return await future

    async def async_infer(self, messages: list[dict]) -> list[dict]:
        """Get multimodal embedding.

        Args:
            messages (list[dict]): a list of message, which is the output
            of `preprocess()`
        """
        future = asyncio.get_event_loop().run_in_executor(self.executor, self.model.forward, messages,
                                                          self.max_batch_size)
        future.add_done_callback(_raise_exception_on_finish)
        outputs = await future
        return outputs

    async def wrap_for_pytorch(
        self,
        messages: list[dict],
        chat_template,
        tokenizer,
        tools: list[object] | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> list[dict]:
        """
        Args:
            messages (list[dict]): a list of message, which is supposed to be
                the output of `preprocess`

        Returns:
            list[dict]: a list of dicts passed to pytorch engine_instance's forward.
                Each dict has the following structure::

                    {
                        'prompt': 'the prompt after applying chat template',
                        'input_ids': [],
                        'multimodal': {
                            'pixel_values': torch.Tensor,
                            ...
                        },
                    }
        """
        has_input_ids = self.model.has_input_ids(messages)
        if not has_input_ids:
            result = self.model.to_pytorch(messages,
                                           chat_template,
                                           tokenizer,
                                           tools=tools,
                                           chat_template_kwargs=chat_template_kwargs)
        else:
            result = self.model.to_pytorch_with_input_ids(messages)
        # clear data
        for i, message in enumerate(messages):
            if isinstance(message['content'], list):
                messages[i]['preprocess'] = None
        return result

    async def wrap_for_turbomind(
        self,
        messages: list[dict],
        chat_template,
        tokenizer,
        tools: list[object] | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> dict:
        """
        Args:
            messages (list[dict]): a list of message, which is supposed to be
                the output of `async_infer`

        Returns:
            dict: a dict passed to turbomind engine_instance's forward.
                The dict has the following structure::

                    {
                        'prompt': 'the prompt after applying chat template',
                        'input_ids': [],
                        'input_embeddings': list[torch.Tensor],
                        'input_embedding_ranges': list[torch.Tensor],
                        ...
                    }
        """
        if self.model._turbomind_native_vision:
            return await self.wrap_for_pytorch(messages,
                                               chat_template,
                                               tokenizer,
                                               tools=tools,
                                               chat_template_kwargs=chat_template_kwargs)

        result = self.model.to_turbomind(messages,
                                         chat_template,
                                         tokenizer,
                                         tools=tools,
                                         chat_template_kwargs=chat_template_kwargs)
        # clear data
        for i, message in enumerate(messages):
            if isinstance(message['content'], list):
                messages[i]['preprocess'] = None
                messages[i]['forward'] = None
        return result
