# Copyright (c) OpenMMLab. All rights reserved.
"""Causal compressed-index selection and candidate-block pinning."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.models.deepseek_v41.indexing import (
    V41Indexer,
    score_index_keys,
    select_candidate_blocks,
    select_sparse_positions,
)


def test_index_scores_rectify_per_head_before_weighting():
    query = torch.tensor([[[[1., 0.], [-1., 0.]]]])
    keys = torch.tensor([[[2., 0.], [-2., 0.]]])
    weights = torch.tensor([[[2., 3.]]])
    scores = score_index_keys(query, keys, weights, softmax_scale=0.5)
    torch.testing.assert_close(scores, torch.tensor([[[2., 3.]]]))


def test_candidates_pin_newest_partially_filled_block():
    scores = torch.tensor([[[10., 9., 1., 1., 1., 1.]]])
    mask = select_candidate_blocks(scores, visible_lengths=torch.tensor([[5]]),
                                   topk_blocks=1, block_size=2)
    assert mask.tolist() == [[[False, False, False, False, True, True]]]
    indices = select_sparse_positions(scores, visible_lengths=torch.tensor([[5]]),
                                      topk=2, candidates=mask)
    assert indices.tolist() == [[[4, -1]]] or indices.tolist() == [[[-1, 4]]]


def test_causal_visibility_and_offset():
    scores = torch.tensor([[[1., 100., 50.], [1., 2., 50.]]])
    visible = torch.tensor([[1, 2]])
    selected = select_sparse_positions(scores, visible, topk=1, offset=128)
    assert selected.tolist() == [[[128], [129]]]


def test_indexer_writes_source_keys_and_selects_causally():
    config = SimpleNamespace(index_n_heads=2, index_head_dim=4,
                             qk_rope_head_dim=2, index_topk=2,
                             candidate_topk_blocks=2, candidate_block_size=2,
                             q_lora_rank=4, hidden_size=4, head_dim=4,
                             rms_norm_eps=1e-6, quantization_config=None)
    indexer = V41Indexer(config, layer_id=0, ratio=1, owns_key=True,
                         is_candidate_source=False, uses_candidates=False,
                         dtype=torch.float32, device='cpu')
    collect_block_cache_requests(indexer, BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    cache = {'v41_index_key_r1': torch.zeros(1, 2, 4, 4)}
    blocks = torch.tensor([[1, 0]])
    positions = torch.tensor([0, 1])
    seq_ids = torch.tensor([0, 0])
    cos, sin = torch.ones(2, 1), torch.zeros(2, 1)
    with torch.no_grad():
        for param in indexer.parameters():
            param.fill_(0.1)
        indexer.write_key(torch.ones(2, 4), positions, seq_ids, blocks, 4, cache, cos, sin)
        selected, candidates = indexer(torch.ones(2, 4), torch.ones(2, 4),
                                       positions, seq_ids, indexer.key_cache,
                                       cache, blocks, 4, cos, sin)
    assert candidates is None
    assert selected.shape == (2, 2)
    assert selected[0].tolist().count(0) == 1
    assert 1 in selected[1].tolist()
