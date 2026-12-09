# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 shared cache addressing with scheduler block tables."""

import torch

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.models.deepseek_v41.paged_cache import PagedV41Cache


def test_two_source_layers_bind_separate_rows_and_share_block_table():
    sources = torch.nn.ModuleList([
        PagedV41Cache('v41_compressed_kv_r2', 2, 3, torch.bfloat16),
        PagedV41Cache('v41_compressed_kv_r2', 2, 3, torch.bfloat16),
    ])
    requests = collect_block_cache_requests(sources,
                                            BlockCacheRequestContext(BlockCacheGeometry(8, 8)))
    assert len(requests) == 2
    cache = {'v41_compressed_kv_r2': torch.zeros(2, 4, 4, 3, dtype=torch.bfloat16)}
    blocks = torch.tensor([[2, 0], [1, 3]])
    sources[0].write(cache, torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
                     torch.tensor([0, 8]), torch.tensor([0, 0]), blocks, 8)
    sources[1].write(cache, torch.tensor([[7., 8., 9.]]),
                     torch.tensor([2]), torch.tensor([1]), blocks, 8)
    result = sources[0].read(cache, torch.tensor([8, -1, 0]),
                             torch.tensor([0, 0, 0]), blocks, 8)
    torch.testing.assert_close(result.float(), torch.tensor([[4., 5., 6.], [0., 0., 0.],
                                                               [1., 2., 3.]]))
    other = sources[1].read(cache, torch.tensor([2]), torch.tensor([1]), blocks, 8)
    torch.testing.assert_close(other.float(), torch.tensor([[7., 8., 9.]]))
