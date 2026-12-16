# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.mark.parametrize('width', [1024, 154879, 154880])
def test_ascend_filter_logits_writeback(monkeypatch, width):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends.ascend import logits as ascend_logits
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs

    # Quantize to create many ties at the nucleus boundary.
    logits = torch.randn(8, width, device='npu', dtype=torch.float32).round_()
    logits[0].zero_()
    logits[1].fill_(-torch.inf)
    logits[:, ::13] = -torch.inf
    before = logits.clone()
    top_p = torch.tensor([.01, .1, .25, .5, .8, .9, .95, 1.], device='npu')
    top_k = torch.tensor([0, 0, 1, 40, 0, 0, 5, 10], device='npu')
    calls = []
    restore = ascend_logits.restore_vocab_mask

    def tracked(*args):
        calls.append(True)
        return restore(*args)

    monkeypatch.setattr(ascend_logits, 'restore_vocab_mask', tracked)
    for policy in (SamplingInputs(max_top_k=0, top_p=top_p),
                   SamplingInputs(max_top_k=0, top_p=top_p, top_k=top_k, min_p=top_p * .1),
                   SamplingInputs(max_top_k=40, top_p=top_p)):
        processor = FusedLogitsProcessor(policy)
        monkeypatch.setattr(envs, 'ascend_vocab_mask_sort', False)
        reference = processor.filter_logits(logits)
        monkeypatch.setattr(envs, 'ascend_vocab_mask_sort', True)
        actual = processor.filter_logits(logits)
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
        assert torch.equal(logits, before)
    assert len(calls) == 2
