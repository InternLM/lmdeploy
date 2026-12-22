# Copyright (c) OpenMMLab. All rights reserved.
"""Read the nested Qwen4 checkpoint config on Transformers versions before
Qwen4."""
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)


class Qwen4MoeTextConfig(Qwen3_5MoeTextConfig):
    """Parse text and hybrid-layer settings from the official nested config."""
    model_type = 'qwen4_moe_text'


class Qwen4MoeVisionConfig(Qwen3_5MoeVisionConfig):
    """Preserve the checkpoint vision config when loading a text-only
    engine."""
    model_type = 'qwen4_moe_vision'


class Qwen4MoeConfig(Qwen3_5MoeConfig):
    """Dispatch the checkpoint text and vision dictionaries to their respective
    config types."""
    model_type = 'qwen4_moe'
    sub_configs = {'vision_config': Qwen4MoeVisionConfig, 'text_config': Qwen4MoeTextConfig}
