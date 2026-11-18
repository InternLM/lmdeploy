# Copyright (c) OpenMMLab. All rights reserved.
"""NCP cache declarations, using framework-owned state slots and KV pages."""
import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.config import StateCacheSpec
from lmdeploy.pytorch.disagg.config import EngineRole

GDN_CHUNK_SIZE = 64
GDN_STATE_NAMES = ('gdn_conv', 'gdn_boundary', 'gdn_tail_q', 'gdn_tail_k', 'gdn_tail_v',
                   'gdn_tail_decay', 'gdn_tail_beta', 'gdn_tail_length', 'gdn_initialized')


def build_state_specs(config):
    """Declare full request state; boundary S axes are [value_head, key,
    value]."""
    layers = []
    offset = 0
    for stage in ('encoder', 'predictor', 'decoder'):
        depth = getattr(config, f'{stage}_layers')
        layers.extend(offset + index for index in range(depth) if index % 4 != 3)
        offset += depth
    c = config
    heads, key, value = c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
    channels = 2 * c.linear_num_key_heads * key + heads * value
    shapes = ((channels, c.linear_conv_kernel_dim), (heads, key, value),
              (GDN_CHUNK_SIZE, heads, key), (GDN_CHUNK_SIZE, heads, key), (GDN_CHUNK_SIZE, heads, value),
              (GDN_CHUNK_SIZE, heads), (GDN_CHUNK_SIZE, heads), (), ())
    dtypes = (torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16,
              torch.float32, torch.bfloat16, torch.int32, torch.bool)
    specs = [StateCacheSpec(name, shape, dtype, layer_ids=layers)
             for name, shape, dtype in zip(GDN_STATE_NAMES, shapes, dtypes)]
    specs.extend([
        StateCacheSpec('encoder_pool', (c.chunk_size - 1, c.hidden_size), torch.bfloat16),
        StateCacheSpec('encoder_bank_pool', (c.chunk_size - 1, c.encoder_cross_num_sources, c.hidden_size),
                       torch.bfloat16),
        StateCacheSpec('latest_concept', (c.hidden_size,), torch.bfloat16),
        StateCacheSpec('latest_predictor_bank', (c.predictor_cross_num_sources, c.hidden_size), torch.bfloat16),
    ])
    return specs


def validate_cache_config(cache_config):
    """Keep text/concept page geometry and unsupported reuse paths explicit."""
    if cache_config.device_type != 'cuda':
        raise ValueError('NCP cache execution currently requires CUDA.')
    if cache_config.kernel_block_size not in (64, 128, 256):
        raise ValueError('NCP requires text kernel pages of 64, 128 or 256 tokens (concept pages are one quarter).')
    if cache_config.block_size % cache_config.kernel_block_size:
        raise ValueError('NCP scheduler blocks must be a multiple of the text kernel page.')
    if cache_config.quant_policy != QuantPolicy.NONE:
        raise ValueError('NCP quantized KV caches are not supported.')
    if cache_config.role != EngineRole.Hybrid or cache_config.kv_transfer_config is not None:
        raise ValueError('NCP cache transfer requires complete recurrent/concept state and is not supported yet.')
    if cache_config.enable_prefix_caching and cache_config.use_mooncake_store:
        raise ValueError('NCP prefix checkpoints are supported only in the local engine.')
    cache_config.prefix_cache_save_prompt_tail = cache_config.enable_prefix_caching
    if cache_config.window_size > 0:
        raise ValueError('NCP sliding-window cache eviction is not supported.')
