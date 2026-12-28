# Copyright (c) OpenMMLab. All rights reserved.
"""MACA model configuration adapters invoked explicitly by shared builders."""

import torch


def configure_qwen3_5_states(cfg, text_config, tp: int, num_spec_tokens: int, dtype: torch.dtype) -> None:
    """Configure Qwen3.5 / Intern-Decision GDN state cache layout for MACA.

    Each linear-attention layer receives its own contiguous state pools:
    - conv_state: ``(conv_dim, linear_conv_kernel_dim + num_spec_tokens)`` in ``dtype``
    - recurrent_state: ``(num_v_heads, head_k_dim, head_v_dim)`` in ``torch.float32``
      (with leading ``1 + num_spec_tokens`` ring axis when speculative decoding is enabled).
    """
    num_layers = sum(lt == 'linear_attention' for lt in text_config.layer_types)
    num_v_heads = text_config.linear_num_value_heads // tp
    num_k_heads = text_config.linear_num_key_heads // tp
    head_k_dim = text_config.linear_key_head_dim
    head_v_dim = text_config.linear_value_head_dim
    conv_dim = 2 * head_k_dim * num_k_heads + head_v_dim * num_v_heads
    conv_shape = (conv_dim, text_config.linear_conv_kernel_dim + num_spec_tokens)
    recurrent_shape = (num_v_heads, head_k_dim, head_v_dim)
    if num_spec_tokens:
        recurrent_shape = (1 + num_spec_tokens, *recurrent_shape)
    cfg.state_cache_is_indexed = False
    cfg.state_cache_specs = []
    cfg.states_shapes = [(conv_shape, dtype)] * num_layers + [(recurrent_shape, torch.float32)] * num_layers
