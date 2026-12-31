# Copyright (c) OpenMMLab. All rights reserved.
from functools import lru_cache

from transformers import AutoConfig

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')


@lru_cache
def register_config(model_type: str):
    """Register an LMDeploy-owned Transformers config when available."""
    if model_type == 'glm5_next':
        from .configuration_glm5_next import Glm5NextConfig
        AutoConfig.register(Glm5NextConfig.model_type, Glm5NextConfig)
    elif model_type == 'qwen4_moe':
        from .configuration_qwen4_moe import Qwen4MoeConfig
        AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)
    elif model_type == 'kimi_k2':
        # Standalone Kimi EAGLE checkpoints do not provide an auto_map.
        from .configuration_kimi_k2 import KimiK2Config
        AutoConfig.register(KimiK2Config.model_type, KimiK2Config)
    elif model_type == 'deepseek_v41':
        from .configuration_deepseek_v41 import DeepseekV41Config
        AutoConfig.register(DeepseekV41Config.model_type, DeepseekV41Config)
    elif model_type == 'deepseek_v41_text':
        from .configuration_deepseek_v41 import DeepseekV41TextConfig
        AutoConfig.register(DeepseekV41TextConfig.model_type, DeepseekV41TextConfig)
    elif model_type == 'deepseek_v41_vision':
        from .configuration_deepseek_v41 import DeepseekV41VisionConfig
        AutoConfig.register(DeepseekV41VisionConfig.model_type, DeepseekV41VisionConfig)
    else:
        logger.debug(f'Can not register config for model_type: {model_type}')


def _finalize_config(config, pretrained_model_name_or_path: str):
    if getattr(config, 'model_type', None) in ('deepseek_v41', 'deepseek_v41_text') and not getattr(
            config, '_model_path', None):
        from .configuration_deepseek_v41 import _normalize_model_path
        config._model_path = _normalize_model_path(pretrained_model_name_or_path)
    return config


def config_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
    try:
        return _finalize_config(AutoConfig.from_pretrained(pretrained_model_name_or_path, **kwargs),
                                pretrained_model_name_or_path)
    except Exception as error:
        logger.debug(f'AutoConfig.from_pretrained failed: {error}, try register config manually.')

    # Some models neither provide an auto_map nor have a native Transformers
    # config. Read model_type without executing remote code so LMDeploy can
    # register a local config, then fall back to the generic config when no
    # local implementation exists.
    from transformers import PretrainedConfig
    trust_remote_code = kwargs.pop('trust_remote_code', None)
    config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path, **kwargs)
    model_type = config_dict.get('model_type')
    if trust_remote_code is not None:
        kwargs['trust_remote_code'] = trust_remote_code
    register_config(model_type)
    try:
        return _finalize_config(AutoConfig.from_pretrained(pretrained_model_name_or_path, **kwargs),
                                pretrained_model_name_or_path)
    except Exception:
        return _finalize_config(PretrainedConfig.from_pretrained(pretrained_model_name_or_path, **kwargs),
                                pretrained_model_name_or_path)
