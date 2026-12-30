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


def test_unsupported_sampling_inputs_use_fallback():
    from lmdeploy.pytorch.kernels.ascend.ascendc.fused_recovery import try_recover
    from lmdeploy.pytorch.kernels.ascend.ascendc.vocab_restore import try_restore
    from lmdeploy.pytorch.kernels.ascend.triton_ops.philox import philox_uniform

    x = torch.zeros((2, 4))
    assert try_restore(x, x.long(), x) is None
    assert not try_recover(x, x, x, x, x, x)
    assert philox_uniform(x.long(), x.long(), x.long(), 1) is None
