# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 learned sink and sparse gather math."""

import torch

from lmdeploy.pytorch.models.deepseek_v41.sparse_attention import sparse_attention


def test_sink_contributes_to_softmax_denominator():
    query = torch.zeros(1, 2, 2)
    kv = torch.tensor([[[2., 4.], [6., 8.]]])
    valid = torch.tensor([[True, False]])
    sink = torch.tensor([0., 0.])
    result = sparse_attention(query, kv, valid, sink, scale=1.)
    torch.testing.assert_close(result, torch.tensor([[[1., 2.], [1., 2.]]]))


def test_empty_sparse_set_is_zero_and_finite():
    result = sparse_attention(torch.randn(3, 2, 4), torch.randn(3, 2, 4),
                              torch.zeros(3, 2, dtype=torch.bool), torch.zeros(2), 0.5)
    assert torch.count_nonzero(result) == 0
    assert torch.isfinite(result).all()
