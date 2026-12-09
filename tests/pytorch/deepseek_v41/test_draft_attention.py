# Copyright (c) OpenMMLab. All rights reserved.
"""DSpark query reads target context and all fixed block positions."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.models.deepseek_v41.draft import V41DSparkAttention


@torch.no_grad()
def test_dspark_materialized_context_and_noncausal_block():
    config = SimpleNamespace(hidden_size=4, q_lora_rank=4, head_dim=4,
                             qk_rope_head_dim=2, o_groups=2, o_lora_rank=2,
                             num_attention_heads=2, sliding_window=2,
                             rms_norm_eps=1e-6, quantization_config=None)
    attention = V41DSparkAttention(config, 0, torch.float32, 'cpu')
    request, = collect_block_cache_requests(
        attention, BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    cache = {request.name: torch.zeros(1, 3, *request.shape)}
    for param in attention.parameters():
        param.fill_(0.1)
    block_offsets = torch.tensor([[0, 1, 2]])
    attention.store_context(torch.ones(1, 4), torch.tensor([0]),
                            torch.tensor([0]), cache, block_offsets, 4,
                            torch.ones(1, 1), torch.zeros(1, 1))
    assert torch.any(cache['v41_window'] != 0)
    x = torch.randn(5, 4)
    output = attention.query(x, torch.arange(1, 6),
                             torch.zeros(5, dtype=torch.long),
                             cache, block_offsets, 4,
                             torch.ones(5, 1), torch.zeros(5, 1), 5)
    assert output.shape == (5, 4)
    assert torch.isfinite(output).all()
