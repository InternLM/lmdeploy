# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 image frontend for LMDeploy's multimodal scheduler."""

from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from transformers import AutoTokenizer

from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER
from lmdeploy.pytorch.models.deepseek_v41.vision_input import prepare_image
from lmdeploy.vl.constants import Modality
from lmdeploy.vl.model.base import VISION_MODELS, MultimodalSpecialTokens, VisionModel


@VISION_MODELS.register_module()
class DeepseekV41VisionModel(VisionModel):
    """Expand each image placeholder into the official patch-grid span."""

    _arch = 'DeepseekV41ForCausalLM'

    def build_preprocessor(self, trust_remote_code: bool = False):
        if self.backend not in ('', None, 'pytorch'):
            raise ValueError('DeepSeek-V4.1 vision requires the PyTorch engine.')
        self.processor = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=trust_remote_code))
        self.image_token = IMAGE_PLACEHOLDER
        config_id = int(self.hf_config.image_token_id)
        actual_id = self.processor.tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        if actual_id != config_id:
            raise ValueError(f'V4.1 image token mismatch: tokenizer={actual_id}, config={config_id}.')
        self.image_token_id = config_id
        self.mm_tokens = MultimodalSpecialTokens(image_token=self.image_token,
                                                  image_token_id=config_id)

    def preprocess(self,
                   messages: list[dict],
                   input_prompt: str | list[int],
                   mm_processor_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
        if mm_processor_kwargs:
            raise ValueError('DeepSeek-V4.1 does not support image processor overrides.')
        if isinstance(input_prompt, str):
            prompt_ids = self.processor.tokenizer.encode(input_prompt)
        elif isinstance(input_prompt, list) and all(isinstance(x, int) and x >= 0 for x in input_prompt):
            prompt_ids = input_prompt
        else:
            raise TypeError('V4.1 input prompt must be text or nonnegative token IDs.')

        images = []
        for modality, data, _ in self.collect_multimodal_items(messages):
            if modality != Modality.IMAGE:
                raise ValueError(f'DeepSeek-V4.1 supports images only; got {modality!r}.')
            if not isinstance(data, Image.Image):
                raise TypeError('V4.1 image data must be a parsed PIL image.')
            images.append(data)
        n_placeholders = prompt_ids.count(self.image_token_id)
        if n_placeholders != len(images):
            raise ValueError(f'V4.1 prompt has {n_placeholders} image placeholders but {len(images)} images.')

        vision_config = self.hf_config.vision_config
        if isinstance(vision_config, dict):
            vision_config = SimpleNamespace(**vision_config)
        output_ids = []
        multimodal = []
        image_iter = iter(images)
        for token in prompt_ids:
            if token != self.image_token_id:
                output_ids.append(token)
                continue
            patches, n_h, n_w, types = prepare_image(next(image_iter), vision_config,
                                                       self.mm_feature_dtype or torch.bfloat16)
            start = len(output_ids)
            output_ids.extend([self.image_token_id] * types.numel())
            multimodal.append(dict(modality=Modality.IMAGE,
                                   pixel_values=patches,
                                   n_vit_h=n_h,
                                   n_vit_w=n_w,
                                   image_token_types=types,
                                   image_token_id=self.image_token_id,
                                   image_tokens=types.numel(),
                                   offset=start))
        return dict(input_ids=output_ids, multimodal=multimodal)
