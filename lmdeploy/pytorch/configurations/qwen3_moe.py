# Copyright (c) OpenMMLab. All rights reserved.

from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from .builder import AutoModelConfigBuilder
from .default import DefaultModelConfigBuilder

logger = get_logger('lmdeploy')


class Qwen3MoeModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        """config."""
        return hf_config.model_type == 'qwen3_moe'

    @classmethod
    def build(cls, hf_config, model_path: str = None, **kwargs):
        """build."""
        quantization_config = getattr(hf_config, 'quantization_config', None)
        is_lmdeploy_patched_fp8 = (quantization_config is not None
                                   and quantization_config.get('quant_method') == 'fp8'
                                   and quantization_config.get('lmdeploy_patched', False))
        if _envs.fp8_moe_only and is_lmdeploy_patched_fp8:
            quantization_config['fp8_quant_scope'] = 'moe_only'
            logger.info('Enable fp8_quant_scope=moe_only for qwen3_moe because LMDEPLOY_FP8_MOE_ONLY=1 '
                        'and the FP8 quantization config is LMDeploy-synthesized.')
        return DefaultModelConfigBuilder.build(hf_config, model_path, **kwargs)
