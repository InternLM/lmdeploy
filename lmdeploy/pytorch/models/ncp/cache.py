# Copyright (c) OpenMMLab. All rights reserved.
"""NCP cache declarations, using framework-owned state slots and KV pages."""
import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.config import StateCacheSpec
from lmdeploy.pytorch.disagg.config import EngineRole

GDN_STATE_NAMES = ('gdn_conv', 'gdn_recurrent')


class NCPPrefillChunkPolicy:
    """Size an isolated prefill against free memory after weights, state and
    KV."""
    chunk_sizes = (4096, 8192, 16384)
    shared_rows = chunk_sizes[0]
    max_rows = chunk_sizes[-1]
    bytes_per_row_factor = 512
    supported_kernel_block_sizes = (64, 128, 256)

    @classmethod
    def select_capacity(cls, configured_rows: int, headroom: int, hidden_size: int) -> int:
        # Above 4K the H200 allocator high-water mark grew by up to 12.33 GiB
        # per extra 8K rows at width 4096. Round up for temporary and graph pools.
        bytes_per_row = cls.bytes_per_row_factor * hidden_size
        for rows in reversed(cls.chunk_sizes[1:]):
            if rows <= configured_rows and rows * bytes_per_row <= headroom:
                return rows
        return min(configured_rows, cls.shared_rows)


def build_state_specs(config):
    """Declare full request state; recurrent S axes are [value_head, value,
    key]."""
    layers = []
    offset = 0
    for stage in ('encoder', 'predictor', 'decoder'):
        depth = getattr(config, f'{stage}_layers')
        layers.extend(offset + index for index in range(depth) if index % 4 != 3)
        offset += depth
    c = config
    heads, key, value = c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
    channels = 2 * c.linear_num_key_heads * key + heads * value
    ssm_dtype = torch.float32 if _envs.fp32_mamba_ssm_dtype else torch.bfloat16
    specs = [
        StateCacheSpec('gdn_conv', (channels, c.linear_conv_kernel_dim - 1), torch.bfloat16, layer_ids=layers),
        StateCacheSpec('gdn_recurrent', (heads, value, key), ssm_dtype, layer_ids=layers),
    ]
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
    if cache_config.device_type not in ('cuda', 'ascend', 'npu'):
        raise ValueError('NCP cache execution currently requires CUDA or Ascend.')
    if cache_config.kernel_block_size not in NCPPrefillChunkPolicy.supported_kernel_block_sizes:
        raise ValueError('NCP requires text kernel pages of 64, 128 or 256 tokens (concept pages are one quarter).')
    if cache_config.block_size % cache_config.kernel_block_size:
        raise ValueError('NCP scheduler blocks must be a multiple of the text kernel page.')
    if cache_config.quant_policy != QuantPolicy.NONE:
        raise ValueError('NCP quantized KV caches are not supported.')
    if cache_config.role != EngineRole.Hybrid or cache_config.kv_transfer_config is not None:
        raise ValueError('NCP cache transfer requires complete recurrent/concept state and is not supported yet.')
    cache_config.prefill_chunk_policy = NCPPrefillChunkPolicy
    if cache_config.enable_prefix_caching and cache_config.use_mooncake_store:
        raise ValueError('NCP prefix checkpoints are supported only in the local engine.')
    if cache_config.enable_prefix_caching and not cache_config.prefix_cache_save_prompt_tail:
        from .metadata import NCPPrefixCheckpointPolicy
        cache_config.prefill_checkpoint_policy = NCPPrefixCheckpointPolicy
    if cache_config.window_size > 0:
        raise ValueError('NCP sliding-window cache eviction is not supported.')
