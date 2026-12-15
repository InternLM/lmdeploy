# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace

import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.config import StateCacheSpec, validate_replayssm_config
from lmdeploy.pytorch.consts import (
    GDN_CONV_STATE_CACHE_NAME,
    GDN_REPLAY_BETA_CACHE_NAME,
    GDN_REPLAY_CHECKPOINT_CACHE_NAME,
    GDN_REPLAY_CURSOR_CACHE_NAME,
    GDN_REPLAY_D_CACHE_NAME,
    GDN_REPLAY_G_CACHE_NAME,
    GDN_REPLAY_K_CACHE_NAME,
    GDN_REPLAY_RAW_K_CACHE_NAME,
    GDN_REPLAY_RAW_V_CACHE_NAME,
)

from .builder import AutoModelConfigBuilder
from .default import DefaultModelConfigBuilder


def _check_env_qwen3_next(device: str):
    """Check env for qwen3 next."""
    if device != 'cuda':
        return

    try:
        import fla  # noqa: F401
    except ImportError:
        raise ImportError('Qwen3-Next cuda support requires https://github.com/fla-org/flash-linear-attention.')


def configure_gdn_replayssm(cfg,
                            hf_config,
                            *,
                            tp: int,
                            activation_dtype: torch.dtype,
                            ssm_dtype: torch.dtype,
                            num_spec_tokens: int,
                            enable_replayssm: bool,
                            replayssm_buffer_len: int) -> None:
    """Replace legacy GDN state shapes with the named ReplaySSM schema."""
    cfg.enable_replayssm = False
    cfg.replayssm_buffer_len = replayssm_buffer_len
    if not enable_replayssm:
        return
    validate_replayssm_config(replayssm_buffer_len, num_spec_tokens)

    layer_ids = [idx for idx, layer_type in enumerate(hf_config.layer_types)
                 if layer_type == 'linear_attention']
    if not layer_ids:
        raise ValueError('ReplaySSM requires at least one linear_attention layer.')

    head_k_dim = hf_config.linear_key_head_dim
    head_v_dim = hf_config.linear_value_head_dim
    num_v_heads = hf_config.linear_num_value_heads // tp
    num_k_heads = hf_config.linear_num_key_heads // tp
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    conv_dim = key_dim * 2 + value_dim
    conv_kernel_size = hf_config.linear_conv_kernel_dim + num_spec_tokens
    checkpoint_dtype = torch.float32 if num_spec_tokens > 0 else ssm_dtype
    ring_len = replayssm_buffer_len

    specs = [
        StateCacheSpec(GDN_CONV_STATE_CACHE_NAME,
                       (conv_dim, conv_kernel_size), activation_dtype,
                       layer_ids=layer_ids),
        StateCacheSpec(GDN_REPLAY_CHECKPOINT_CACHE_NAME,
                       (num_v_heads, head_v_dim, head_k_dim), checkpoint_dtype,
                       layer_ids=layer_ids),
        StateCacheSpec(GDN_REPLAY_D_CACHE_NAME,
                       (num_v_heads, ring_len, head_v_dim),
                       activation_dtype if num_spec_tokens > 0 else ssm_dtype,
                       layer_ids=layer_ids),
        StateCacheSpec(GDN_REPLAY_K_CACHE_NAME,
                       (num_k_heads, ring_len, head_k_dim),
                       activation_dtype if num_spec_tokens > 0 else ssm_dtype,
                       layer_ids=layer_ids),
        StateCacheSpec(GDN_REPLAY_G_CACHE_NAME,
                       (num_v_heads, ring_len), torch.float32,
                       layer_ids=layer_ids),
    ]
    if num_spec_tokens > 0:
        specs.extend([
            StateCacheSpec(GDN_REPLAY_RAW_V_CACHE_NAME,
                           (num_v_heads, ring_len, head_v_dim), activation_dtype,
                           layer_ids=layer_ids),
            StateCacheSpec(GDN_REPLAY_RAW_K_CACHE_NAME,
                           (num_k_heads, ring_len, head_k_dim), activation_dtype,
                           layer_ids=layer_ids),
            StateCacheSpec(GDN_REPLAY_BETA_CACHE_NAME,
                           (num_v_heads, ring_len), torch.float32,
                           layer_ids=layer_ids),
        ])
    specs.append(StateCacheSpec(GDN_REPLAY_CURSOR_CACHE_NAME, (3, ), torch.int32))
    cfg.state_cache_specs = specs
    # Compatibility bridge for scheduler/executor SSM feature gates. Named
    # specs remain the allocation authority.
    from lmdeploy.pytorch.consts import GDN_REPLAY_SHARED_CONV_CACHE_NAME, GDN_REPLAY_SHARED_STATE_CACHE_NAME

    runtime_specs = [replace(spec, prefix_checkpoint=False, store_cacheable=False) for spec in specs]
    conv_spec = next(spec for spec in runtime_specs if spec.name == GDN_CONV_STATE_CACHE_NAME)
    recurrent_spec = next(spec for spec in runtime_specs if spec.name == GDN_REPLAY_CHECKPOINT_CACHE_NAME)
    cfg.state_cache_specs = [
        *runtime_specs,
        replace(conv_spec, name=GDN_REPLAY_SHARED_CONV_CACHE_NAME,
                shape=(conv_spec.shape[0], hf_config.linear_conv_kernel_dim - 1),
                prefix_checkpoint=True, store_cacheable=True, family='conv'),
        replace(recurrent_spec, name=GDN_REPLAY_SHARED_STATE_CACHE_NAME,
                prefix_checkpoint=True, store_cacheable=True, family='rec'),
    ]
    cfg.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in cfg.state_cache_specs]
    # Shared exact checkpoints use unit IDs; Replay runtime uses auxiliary IDs.
    cfg.state_cache_is_indexed = True
    cfg.enable_replayssm = True


def qwen3_next_state_cache_specs(hf_config, *, tp: int, dtype: torch.dtype) -> list[StateCacheSpec]:
    """Indexed compact state declaration (DESIGN §2.2, exact-boundary conv).

    Conv width is ``linear_conv_kernel_dim - 1`` (indexed convention, same as
    qwen3_5); recurrent keeps the per-head view.
    """
    head_k_dim = hf_config.linear_key_head_dim
    head_v_dim = hf_config.linear_value_head_dim
    num_v_heads = hf_config.linear_num_value_heads // tp
    num_k_heads = hf_config.linear_num_key_heads // tp
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    conv_dim = key_dim * 2 + value_dim
    num_delta_layers = hf_config.layer_types.count('linear_attention')
    return [
        StateCacheSpec('state_0', (num_delta_layers, conv_dim, hf_config.linear_conv_kernel_dim - 1), dtype,
                       family='conv'),
        StateCacheSpec('state_1', (num_delta_layers, num_v_heads, head_v_dim, head_k_dim), dtype, family='rec'),
    ]


class Qwen3NextModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        """config."""
        return hf_config.model_type == 'qwen3_next'

    @classmethod
    def build(cls, hf_config, model_path: str = None, tp: int = 1, **kwargs):
        """build."""
        is_draft_model = kwargs.get('is_draft_model', False)
        enable_replayssm = kwargs.get('enable_replayssm', False) and not is_draft_model
        cfg = DefaultModelConfigBuilder.build(hf_config, model_path, tp=tp, **kwargs)

        # update num layers
        layer_types = hf_config.layer_types
        num_full_layers = layer_types.count('full_attention')
        num_delta_layers = layer_types.count('linear_attention')
        if len(layer_types) != cfg.num_layers or num_full_layers + num_delta_layers != cfg.num_layers:
            raise ValueError('Unexpected Qwen3-Next layer layout')
        cfg.num_layers = num_full_layers

        # set state shapes
        head_k_dim = hf_config.linear_key_head_dim
        head_v_dim = hf_config.linear_value_head_dim
        num_v_heads = hf_config.linear_num_value_heads // tp
        num_k_heads = hf_config.linear_num_key_heads // tp
        key_dim = head_k_dim * num_k_heads
        value_dim = head_v_dim * num_v_heads
        conv_dim = key_dim * 2 + value_dim
        conv_kernel_size = hf_config.linear_conv_kernel_dim

        conv_state_shape = (num_delta_layers, conv_dim, conv_kernel_size)
        recurrent_state_shape = (num_delta_layers, num_v_heads, head_v_dim, head_k_dim)
        dtype = torch.bfloat16
        cfg.states_shapes = [(conv_state_shape, dtype), (recurrent_state_shape, dtype)]
        # Unified block pool indexed declaration (DESIGN §2.2). The switch is
        # read once here; env 装配层 reads it once and may pass it explicitly.
        mode = kwargs.get('unified_pool_mode')
        if mode is None:
            mode = _envs.unified_pool_mode
        device_type = kwargs.get('device_type', 'auto')
        indexed = (mode != 'off' and device_type in ('cuda', 'auto') and not is_draft_model
                   and not enable_replayssm and hf_config.model_type == 'qwen3_next')
        cfg.state_cache_is_indexed = indexed
        if indexed:
            cfg.state_cache_specs = qwen3_next_state_cache_specs(hf_config, tp=tp, dtype=dtype)
            cfg.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in cfg.state_cache_specs]
        cfg.is_gated_delta = True
        cfg.check_env_func = _check_env_qwen3_next
        configure_gdn_replayssm(
            cfg,
            hf_config,
            tp=tp,
            activation_dtype=dtype,
            ssm_dtype=dtype,
            num_spec_tokens=kwargs.get('num_spec_tokens', 0),
            enable_replayssm=enable_replayssm,
            replayssm_buffer_len=kwargs.get('replayssm_buffer_len', 16),
        )
        return cfg
