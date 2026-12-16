# Copyright (c) OpenMMLab. All rights reserved.
import torch


def test_restore_vocab_mask():
    from lmdeploy.pytorch.backends.ascend.logits import restore_vocab_mask

    # Keep only some tied tokens. The mask need not form a prefix.
    logits = torch.tensor([[3., 3., 3., 3., 1.], [-torch.inf, -2., -2., -4., -5.]])
    ids = torch.tensor([[2, 3, 0, 1, 4], [1, 2, 3, 4, 0]])
    scores = logits.gather(1, ids)
    scores[:, 1::2] = -torch.inf
    original = logits.clone()
    expected = torch.full_like(logits, -torch.inf).scatter_(1, ids, scores)
    actual = restore_vocab_mask(logits, ids, scores)
    assert torch.equal(actual, expected)
    assert torch.equal(logits, original)
