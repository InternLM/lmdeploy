# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.moe import topk


def test_missing_or_old_flashinfer(monkeypatch):
    monkeypatch.setitem(sys.modules, 'flashinfer', None)
    with pytest.raises(RuntimeError, match='runtime dependency flashinfer-python') as info:
        topk._load_flashinfer()
    assert isinstance(info.value.__cause__, ImportError)
    monkeypatch.setitem(sys.modules, 'flashinfer', SimpleNamespace(top_k=lambda x, k: None))
    with pytest.raises(RuntimeError, match='tie_break') as info:
        topk._load_flashinfer()
    assert isinstance(info.value.__cause__, TypeError)
    monkeypatch.setattr(topk, 'is_batch_invariant_policy_enabled', lambda: False)
    assert topk.CudaSoftmaxTopKImpl(2).flashinfer is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA worker')
def test_worker_stable_topk(monkeypatch):
    monkeypatch.setattr(topk, 'is_batch_invariant_policy_enabled', lambda: True)
    op = topk.CudaSoftmaxTopKImpl(2)
    # The second row reverses score order and ties at the cutoff.
    row = torch.tensor([[0., 2., 2., 2.], [0., 2., 3., 2.]], device='cuda')
    for batch in (row, row.repeat(8, 1)):
        weights, indices = op.forward(batch)
        assert indices.tolist() == [[1, 2]] * len(batch)
        assert torch.equal(weights, batch.softmax(-1)[:, 1:3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA worker')
def test_worker_top8_matches_flashinfer(monkeypatch):
    monkeypatch.setattr(topk, 'is_batch_invariant_policy_enabled', lambda: True)
    op = topk.CudaSoftmaxTopKImpl(8)
    rows = torch.randint(-4, 5, (128, 256), device='cuda').float()
    rows[0].zero_()
    rows[1, 255] = 1000
    for batch in (rows, rows[:1], torch.randn_like(rows)):
        expected = op._flashinfer_topk(batch.softmax(-1), 8)
        weights, ids = op.forward(batch)
        assert torch.equal(ids, expected[1])
        assert torch.equal(weights, expected[0])
