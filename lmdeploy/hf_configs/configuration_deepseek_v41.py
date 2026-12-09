# Copyright (c) OpenMMLab. All rights reserved.
"""Local config registration for the official V4.1 checkpoint schema."""

from transformers import PretrainedConfig


class DeepseekV41Config(PretrainedConfig):
    model_type = 'deepseek_v41'

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = text_config or {}
        self.vision_config = vision_config or {}
