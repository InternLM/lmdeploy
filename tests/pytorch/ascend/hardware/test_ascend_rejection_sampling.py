# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.backends.ascend.rejection_sampling import AscendRejectionSamplingImpl
from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl


@pytest.mark.parametrize('has_draft_probs', [False, True])
@pytest.mark.parametrize('mixed', [False, True])
def test_seeded_ascend_recovers_with_first_rejected_offset(monkeypatch, has_draft_probs, mixed):
    from lmdeploy.pytorch.kernels.ascend.triton_ops.reject_sample import _TRITON_AVAILABLE

    if not _TRITON_AVAILABLE:
        pytest.skip('requires Ascend Triton with get_element')

    # Cross the 4096-token tile boundary and cover every rejection position
    # as well as rows that accept all drafts and emit the bonus token.
    batch, steps, vocab = 240, 3, 4099
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn((batch, steps, vocab), generator=generator)
    drafts = torch.randint(vocab, (batch, steps), generator=generator)
    bonus = torch.randint(vocab, (batch,), generator=generator)
    rows = torch.arange(batch)
    first_rejected = rows % (steps + 1)
    for pos in range(steps):
        accepted = rows[first_rejected > pos]
        rejected = rows[first_rejected == pos]
        logits[accepted, pos] = -1000
        logits[accepted, pos, drafts[accepted, pos]] = 1000
        logits[rejected, pos, drafts[rejected, pos]] = -1000

    logits, drafts, bonus = (value.to('npu') for value in (logits, drafts, bonus))
    draft_probs = None
    if has_draft_probs:
        draft_probs = torch.randn((batch, steps, vocab), generator=generator).softmax(dim=-1).to('npu')
    # RejectionSampler selects one entry per request from the expanded batch.
    stride = steps + 1
    expanded = torch.arange(batch * stride, dtype=torch.long, device='npu')
    kwargs = dict(
        is_greedy=(rows % 5 == 0).to('npu') if mixed else None,
        random_seeds=(expanded + 1234)[::stride],
        random_offsets=(expanded + 2**32)[::stride],
        draft_probs=draft_probs,
    )
    expected = DefaultRejectionSamplingImpl().forward(logits, drafts, bonus, **kwargs)
    torch.testing.assert_close(expected[1].cpu(), steps - first_rejected, rtol=0, atol=0)

    monkeypatch.setenv('DLINFER_ASCEND_REJECT_SAMPLE_USE_TRITON', '1')
    actual = AscendRejectionSamplingImpl().forward(logits, drafts, bonus, **kwargs)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
