# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import torch


def test_block_ids_keep_partial_tail_and_do_not_mutate_tokens():
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import pack_pool_indices
    tokens = torch.tensor([[8, 9, 10, 11, 16, 17, -1], [0, 1, 2, 3, -1, -1, -1]], dtype=torch.int32)
    before = tokens.clone()
    output = pack_pool_indices(tokens, 4)
    assert torch.equal(before, tokens)
    assert output.dtype == torch.int32
    assert output.tolist() == [[2, 4], [0, -1]]


def test_dense_prefill_restores_prefix_and_batch_order():
    from lmdeploy.pytorch.kernels.ascend.dense_prefill import DensePrefill
    meta = SimpleNamespace(q_seqlens=torch.tensor([1, 2]), kv_seqlens=torch.tensor([3, 2]),
                           block_offsets=torch.tensor([[1, 2], [0, 0]]), block_size=2)
    plan = DensePrefill.build(meta, 3)
    assert plan.q_ends == (1, 3)
    assert plan.kv_ends == (3, 5)
    cache = torch.arange(6).reshape(3, 2, 1, 1)
    assert plan.flatten_latent(None, cache).flatten().tolist() == [2, 3, 4, 0, 1]
    assert DensePrefill.build(meta, 2) is None


def test_pool_update_preserves_history_on_partial_continuation():
    from lmdeploy.pytorch.kernels.ascend.kpool_update import PrefillKPoolUpdate
    meta = SimpleNamespace(q_seqlens=torch.tensor([1]), kv_seqlens=torch.tensor([3]),
                           block_offsets=torch.tensor([[0]]))
    plan = PrefillKPoolUpdate.build(meta, torch.tensor([1]), 1, 4, 16)
    cache = torch.ones(1, 16, 1, 1)
    keys = torch.zeros(2, 4, 4, 1)
    keys[1, 2, :2, 0] = torch.tensor([3., 5.])
    scores = keys.clone()
    plan.write(cache, torch.tensor([[7.]]), torch.tensor([[9.]]), keys, scores, torch.zeros(4, 1))
    assert keys[1, 3, :, 0].tolist() == [3., 5., 7., 0.]
    assert scores[1, 3, :, 0].tolist() == [3., 5., 9., 0.]
    assert keys[1, 2, :, 0].tolist() == [3., 5., 0., 0.]
    assert cache.eq(1).all()
