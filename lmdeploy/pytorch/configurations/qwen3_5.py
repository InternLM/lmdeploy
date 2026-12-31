# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.config import StateCacheSpec
from lmdeploy.utils import get_logger, is_bf16_supported

from .builder import AutoModelConfigBuilder
from .default import DefaultModelConfigBuilder
from .qwen3_next import _check_env_qwen3_next, configure_gdn_replayssm

logger = get_logger('lmdeploy')


class Qwen3_5ModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        """config."""
        return hf_config.model_type in ['qwen3_5', 'qwen3_5_moe', 'intern_s2_preview']

    @classmethod
    def build(cls,
              hf_config,
              model_path: str = None,
              tp: int = 1,
              is_draft_model: bool = False,
              spec_method: str = None,
              num_spec_tokens: int = 0,
              **kwargs):
        """build."""
        enable_replayssm = kwargs.get('enable_replayssm', False) and not is_draft_model
        text_config = hf_config.text_config
        # propagate quantization_config from top-level hf_config into text_config
        quantization_config = getattr(hf_config, 'quantization_config', None)
        if quantization_config is not None:
            qcfg_dict = (dict(quantization_config) if isinstance(quantization_config, dict)
                         else (quantization_config.to_dict() if hasattr(quantization_config, 'to_dict') else None))
            if isinstance(qcfg_dict, dict) and qcfg_dict.get('quant_method') == 'awq':
                changed = False
                for key in ('ignored_layers', 'modules_to_not_convert'):
                    rules = qcfg_dict.get(key)
                    if not isinstance(rules, list) or not any(
                            isinstance(r, str) and r.startswith('model.layers.') for r in rules):
                        continue
                    expanded = list(rules)
                    seen = set(expanded)
                    for rule in rules:
                        if isinstance(rule, str) and rule.startswith('model.layers.'):
                            alias = 'model.language_model.' + rule[len('model.'):]
                            if alias not in seen:
                                expanded.append(alias)
                                seen.add(alias)
                    if len(expanded) != len(rules):
                        qcfg_dict[key] = expanded
                        changed = True
                if changed:
                    quantization_config = qcfg_dict
                    hf_config.quantization_config = quantization_config
        if quantization_config is not None and not hasattr(text_config, 'quantization_config'):
            text_config.quantization_config = quantization_config
        cfg = DefaultModelConfigBuilder.build(text_config, model_path, tp=tp, **kwargs)

        if getattr(hf_config.text_config, 'attn_output_gate', False):
            cfg.num_attention_heads *= 2

        is_lmdeploy_patched_fp8 = (quantization_config is not None and quantization_config.get('quant_method') == 'fp8'
                                   and quantization_config.get('lmdeploy_patched', False))
        is_moe_model = hf_config.model_type in ['qwen3_5_moe', 'intern_s2_preview']
        if is_lmdeploy_patched_fp8 and _envs.fp8_moe_only and is_moe_model:
            quantization_config['fp8_quant_scope'] = 'moe_only'
            logger.info(f'Enable fp8_quant_scope=moe_only for {hf_config.model_type} '
                        f'(is_draft_model={is_draft_model}, spec_method={spec_method}) because '
                        'LMDEPLOY_FP8_MOE_ONLY=1 and the FP8 quantization config is LMDeploy-synthesized.')

        # update num layers
        num_layers = cfg.num_layers
        layer_types = text_config.layer_types
        num_delta_layers = sum([1 for lt in layer_types if lt == 'linear_attention'])
        num_full_layers = num_layers - num_delta_layers
        cfg.num_layers = num_full_layers

        # set state shapes
        head_k_dim = text_config.linear_key_head_dim
        head_v_dim = text_config.linear_value_head_dim
        num_v_heads = text_config.linear_num_value_heads // tp
        num_k_heads = text_config.linear_num_key_heads // tp
        key_dim = head_k_dim * num_k_heads
        value_dim = head_v_dim * num_v_heads
        conv_dim = key_dim * 2 + value_dim
        conv_kernel_size = text_config.linear_conv_kernel_dim + num_spec_tokens
        conv_state_shape = (num_delta_layers, conv_dim, conv_kernel_size)

        # for spec decoding
        if num_spec_tokens > 0:
            recurrent_state_shape = (num_delta_layers, 1 + num_spec_tokens, num_v_heads, head_v_dim, head_k_dim)
        else:
            recurrent_state_shape = (num_delta_layers, num_v_heads, head_v_dim, head_k_dim)

        device_type = kwargs.get('device_type', 'auto')
        if is_bf16_supported(device_type):
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        ssm_dtype = dtype if not _envs.fp32_mamba_ssm_dtype else torch.float32
        cfg.state_cache_is_indexed = (device_type in ('cuda', 'auto')
                                      and hf_config.model_type in ('qwen3_5', 'qwen3_5_moe'))
        if cfg.state_cache_is_indexed:
            conv_state_shape = (num_delta_layers, conv_dim, text_config.linear_conv_kernel_dim - 1)
            recurrent_state_shape = (num_delta_layers, num_v_heads, head_v_dim, head_k_dim)
        cfg.states_shapes = [(conv_state_shape, dtype), (recurrent_state_shape, ssm_dtype)]
        if cfg.state_cache_is_indexed:
            cfg.state_cache_specs = [StateCacheSpec('state_0', conv_state_shape, dtype),
                                     StateCacheSpec('state_1', recurrent_state_shape, ssm_dtype)]
        if device_type == 'ascend':
            from lmdeploy.pytorch.backends.ascend.model_config import configure_qwen3_5_states
            configure_qwen3_5_states(cfg, text_config, tp, num_spec_tokens, dtype)
        elif device_type == 'maca':
            from lmdeploy.pytorch.backends.maca.model_config import configure_qwen3_5_states
            configure_qwen3_5_states(cfg, text_config, tp, num_spec_tokens, dtype)
        cfg.is_gated_delta = True
        cfg.check_env_func = _check_env_qwen3_next
        configure_gdn_replayssm(
            cfg,
            text_config,
            tp=tp,
            activation_dtype=dtype,
            ssm_dtype=ssm_dtype,
            num_spec_tokens=num_spec_tokens,
            enable_replayssm=enable_replayssm,
            replayssm_buffer_len=kwargs.get('replayssm_buffer_len', 16),
        )

        cfg.use_mrope = True

        # for spec
        if device_type == 'ascend' and spec_method is not None:
            assert spec_method == 'qwen3_5_mtp', 'Ascend Qwen3.5 supports qwen3_5_mtp.'
        if device_type == 'maca' and spec_method is not None:
            raise NotImplementedError('MACA Qwen3.5 speculative decoding is not supported yet.')
        if spec_method is not None:
            assert spec_method in ['qwen3_5_mtp', 'dflash', 'dspark']
            cfg.model_paradigm = 'ar_spec'

        # draft model cfg
        if is_draft_model:
            cfg.state_cache_is_indexed = False
            cfg.model_paradigm = 'ar_spec'
            cfg.states_shapes = []
            cfg.state_cache_specs = []

            if spec_method == 'qwen3_5_mtp':
                hf_config.architectures[0] = 'Qwen3_5MTPModel'
                # remove for correct mapping when building the patched model
                if hasattr(hf_config, 'auto_map'):
                    del hf_config.auto_map
                cfg.num_layers = text_config.mtp_num_hidden_layers

        return cfg
