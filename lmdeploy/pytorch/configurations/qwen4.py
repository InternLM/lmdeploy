# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Mapping
from functools import partial

import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.config import StateCacheSpec
from lmdeploy.pytorch.disagg.config import EngineRole

from .builder import AutoModelConfigBuilder
from .default import DefaultModelConfigBuilder
from .qwen3_next import _check_env_qwen3_next


def get_qwen4_quant_config(config):
    """Resolve the published Qwen4 checkpoint weight format."""
    text_config = getattr(config, 'text_config', config)
    quant_config = getattr(config, 'quantization_config', None)
    text_quant_config = getattr(text_config, 'quantization_config', None)
    if quant_config is not None and text_quant_config is not None and quant_config != text_quant_config:
        raise ValueError('Qwen4 has conflicting top-level and text quantization configs.')
    if quant_config is None:
        quant_config = text_quant_config
    if quant_config is None:
        return None
    if (not isinstance(quant_config, Mapping) or quant_config.get('quant_method') != 'fp8'
            or quant_config.get('activation_scheme') != 'dynamic'
            or quant_config.get('weight_block_size') not in ([128, 128], (128, 128))
            or quant_config.get('fmt', 'e4m3') != 'e4m3'
            or quant_config.get('weight_per_tensor', False)
            or quant_config.get('act_per_tensor', False)
            or quant_config.get('lmdeploy_patched', False)):
        raise ValueError('Qwen4 supports BF16 and the official dynamic 128x128 E4M3 FP8 checkpoint.')
    return quant_config


def _validate_cache_config(cache_config, *, use_mrope=False):
    """Check that paged QSA and indexed recurrent states share a supported
    local cache layout."""
    if cache_config.quant_policy != QuantPolicy.NONE:
        raise ValueError('Qwen4 manages its QSA KV cache format. Set quant_policy=0.')
    if cache_config.role != EngineRole.Hybrid or cache_config.kv_transfer_config is not None:
        raise ValueError('Qwen4 currently requires local prefill and decode without KV transfer.')
    if cache_config.enable_replayssm:
        raise ValueError('Qwen4 does not yet support ReplaySSM.')
    if cache_config.block_size != cache_config.kernel_block_size or cache_config.block_size % 4:
        raise ValueError('Qwen4 requires matching scheduler and kernel cache block sizes divisible by 4.')
    if cache_config.enable_prefix_caching:
        if cache_config.prefill_save_alignment % cache_config.block_size:
            raise ValueError('Qwen4 prefill_save_alignment must be a multiple of the cache block size.')
        from lmdeploy.pytorch.qwen4_prefill import (
            LONG_PREFILL_TOKENS,
            MULTIMODAL_PREFILL_TOKENS,
            plan_qwen4_prefill_dispatch,
        )

        cache_config.prefix_cache_block_aligned = True
        cache_config.prefix_cache_exact_kv = True
        prefill_tokens = MULTIMODAL_PREFILL_TOKENS if use_mrope else LONG_PREFILL_TOKENS
        cache_config.prefill_checkpoint_planner = partial(plan_qwen4_prefill_dispatch, prefill_tokens=prefill_tokens)


class Qwen4ModelConfigBuilder(AutoModelConfigBuilder):
    """Declare the per-request Gated DeltaNet and PLE state pools for Qwen4."""

    @classmethod
    def condition(cls, hf_config):
        """Match the multimodal wrapper and its nested text configuration."""
        return hf_config.model_type in ('qwen4_moe', 'qwen4_moe_text')

    @classmethod
    def build(cls,
              hf_config,
              model_path: str | None = None,
              tp: int = 1,
              device_type: str = 'auto',
              is_draft_model: bool = False,
              spec_method: str | None = None,
              num_spec_tokens: int = 0,
              enable_replayssm: bool = False,
              language_model_only: bool = False,
              **kwargs):
        """Keep the actual KV head count while allocating only model-owned QSA
        pages."""
        if tp != 1 or device_type not in ('auto', 'cuda'):
            raise ValueError('Qwen4 text inference requires CUDA with tp=1.')
        if is_draft_model or spec_method is not None or num_spec_tokens:
            raise ValueError('Qwen4 does not yet support speculative decoding.')
        if enable_replayssm:
            raise ValueError('Qwen4 does not yet support ReplaySSM.')

        text = getattr(hf_config, 'text_config', hf_config)
        get_qwen4_quant_config(hf_config)
        # Transformers 5.26 normalizes the on-disk 'full_attention' alias.
        kinds = set(text.layer_types)
        sparse = {'full_attention', 'indexed_attention'}
        if (len(text.layer_types) != text.num_hidden_layers or 'linear_attention' not in kinds
                or not kinds.intersection(sparse) or not kinds.issubset(sparse | {'linear_attention'})):
            raise ValueError('Qwen4 requires a mixture of Gated DeltaNet and QSA layers.')
        if text.hidden_act != 'silu' or text.output_gate_type != 'sigmoid':
            raise ValueError('Qwen4 requires SiLU for GDN convolution and sigmoid for its output gate.')
        if text.mamba_ssm_dtype != 'float32':
            raise ValueError('Qwen4 requires FP32 Gated DeltaNet recurrent state.')

        from lmdeploy.pytorch.models.qwen4_ple import ple_state_cache_specs

        config = DefaultModelConfigBuilder.build(text, model_path, tp=tp)
        config.use_mrope = not language_model_only and getattr(hf_config, 'vision_config', None) is not None
        gdn_layers = [i for i, kind in enumerate(text.layer_types) if kind == 'linear_attention']
        key_dim = text.linear_key_head_dim * text.linear_num_key_heads
        value_dim = text.linear_value_head_dim * text.linear_num_value_heads
        conv_shape = (2 * key_dim + value_dim, text.linear_conv_kernel_dim - 1)
        recurrent_shape = (text.linear_num_value_heads, text.linear_value_head_dim, text.linear_key_head_dim)
        config.state_cache_specs = [
            StateCacheSpec('state_0', conv_shape, torch.bfloat16, layer_ids=gdn_layers),
            StateCacheSpec('state_1', recurrent_shape, torch.float32, layer_ids=gdn_layers),
            *ple_state_cache_specs(text, torch.bfloat16),
        ]
        config.states_shapes = [(spec.shape, spec.dtype) for spec in config.state_cache_specs]
        config.state_cache_is_indexed = True
        config.is_gated_delta = True
        config.use_standard_kv_cache = False
        config.reserve_dsa_score_workspace = True
        config.sliding_window = -1
        config.check_env_func = _check_env_qwen3_next
        config.update_cache_config_func = partial(_validate_cache_config, use_mrope=config.use_mrope)
        return config
