# Copyright (c) OpenMMLab. All rights reserved.
"""Static cache geometry for DeepSeek-V4.1 target and bundled DSpark."""

import torch

from lmdeploy.pytorch.config import ModelConfig, StateCacheSpec
from lmdeploy.pytorch.models.deepseek_v41.config import DeepseekV41Topology, normalize_text_config

from .builder import AutoModelConfigBuilder

V41_BLOCK_SIZE = 256


def update_cache_config(cache_config):
    """Keep full physical history for shared compressed-cache references."""
    cache_config.block_size = V41_BLOCK_SIZE
    cache_config.kernel_block_size = V41_BLOCK_SIZE
    cache_config.window_size = -1


class DeepseekV41ModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        return getattr(hf_config, 'model_type', None) in ('deepseek_v41', 'deepseek_v41_draft')

    @classmethod
    def build(cls, hf_config, model_path: str | None = None, tp: int = 1, num_spec_tokens: int = 0, **kwargs):
        del model_path, tp, kwargs
        if num_spec_tokens < 0:
            raise ValueError('V4.1 speculative token count must be nonnegative.')
        is_draft = hf_config.model_type == 'deepseek_v41_draft'
        if is_draft:
            config = hf_config
            n_layers = hf_config.num_hidden_layers
            ratio_two_sources = []
        else:
            topology = DeepseekV41Topology.from_config(hf_config)
            config = normalize_text_config(hf_config)
            n_layers = len(topology.layers)
            ratio_two_sources = [layer.layer_id for layer in topology.layers
                                 if layer.owns_kv and layer.compress_ratio == 2]

        result = ModelConfig(hidden_size=config.hidden_size,
                             num_layers=n_layers,
                             num_attention_heads=config.num_attention_heads,
                             num_key_value_heads=config.num_key_value_heads,
                             bos_token_id=getattr(hf_config, 'bos_token_id', None),
                             eos_token_id=getattr(hf_config, 'eos_token_id', None),
                             head_dim=config.head_dim,
                             sliding_window=config.sliding_window,
                             vocab_size=config.vocab_size,
                             llm_config=config,
                             use_standard_kv_cache=False)
        result.state_cache_specs = []
        if ratio_two_sources:
            # Retain all verification tokens and the preceding partial pair.
            # Round the ring to whole pairs; store KV and gate scores separately.
            num_groups = (num_spec_tokens + 3) // 2
            result.state_cache_specs.append(StateCacheSpec('v41_compress_partial',
                                                            (4 * num_groups, config.head_dim), torch.float32,
                                                            layer_ids=ratio_two_sources))
        result.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in result.state_cache_specs]
        result.update_cache_config_func = update_cache_config
        result.prefix_caching_unsupported_reason = (
            'DeepSeek-V4.1 shared compressed caches do not support prefix-state restore yet.')
        return result
