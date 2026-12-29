# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any

from transformers import AutoProcessor

from lmdeploy.vl.constants import Modality
from lmdeploy.vl.model.base import VISION_MODELS, MultimodalSpecialTokens, VisionModel
from lmdeploy.vl.model.preprocess_utils import get_expanded_mm_items, get_mm_items_offset, get_processor_kwargs


@VISION_MODELS.register_module()
class Qwen4VisionModel(VisionModel):
    """Use the checkpoint's Python chat encoder and image processor."""

    _arch = 'Qwen4MoeForConditionalGeneration'

    def build_preprocessor(self, trust_remote_code: bool = False):
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=trust_remote_code)
        self.image_token_id = self.processor.image_token_id
        if self.image_token_id != self.hf_config.image_token_id:
            raise ValueError('Qwen4 processor and model must use the same image token ID.')
        self.mm_tokens = MultimodalSpecialTokens(image_token=self.processor.image_token,
                                                  image_token_id=self.image_token_id)

    @staticmethod
    def get_input_prompt(messages, chat_template, tools=None, chat_template_kwargs=None):
        """Render native Qwen4 chat in token space before expanding images."""
        if getattr(chat_template, 'uses_qwen4_encoder', False) and not VisionModel.has_input_ids(messages):
            return chat_template.encode_qwen4_messages(messages, tools=tools, **(chat_template_kwargs or {}))
        return VisionModel.get_input_prompt(messages, chat_template, tools, chat_template_kwargs)

    def preprocess(self,
                   messages: list[dict],
                   input_prompt: str | list[int],
                   mm_processor_kwargs: dict[str, Any] | None = None):
        """Expand image pads and split batched patches by prompt span."""
        if isinstance(input_prompt, list):
            from lmdeploy.model import HFChatTemplate

            messages = HFChatTemplate.reorder_qwen4_tool_messages(messages)
        items = self.collect_multimodal_items(messages)
        if not items or any(modality != Modality.IMAGE for modality, _, _ in items):
            raise ValueError('Qwen4 multimodal requests require image inputs.')
        if isinstance(input_prompt, str):
            input_prompt = self.processor.tokenizer.encode(input_prompt, add_special_tokens=False)
        image_kwargs = get_processor_kwargs(self.processor.image_processor,
                                            (mm_processor_kwargs or {}).get('image'), modality='image')
        outputs = self.processor(input_ids=input_prompt,
                                 images=[data for _, data, _ in items],
                                 images_kwargs=image_kwargs,
                                 return_tensors='pt')
        input_ids = outputs['input_ids'].flatten()
        image_inputs = dict(feature=self._postprocess_mm_output(outputs['pixel_values'], self.mm_feature_dtype),
                            image_grid_thw=outputs['image_grid_thw'],
                            offset=get_mm_items_offset(input_ids, self.mm_tokens.image_token_id))
        multimodal = get_expanded_mm_items({Modality.IMAGE: image_inputs}, self.mm_tokens)
        return dict(input_ids=input_ids.tolist(), multimodal=multimodal)
