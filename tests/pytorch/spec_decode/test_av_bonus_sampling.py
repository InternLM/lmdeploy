# Copyright (c) OpenMMLab. All rights reserved.
"""AV bonus sampling keeps its categorical distribution and request RNG
slots."""
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler


@pytest.mark.parametrize('policy,enabled,fast', [
    ({}, True, True),
    ({}, False, False),
    ({'top_k': torch.tensor([0, 0])}, True, False),
    ({'max_top_k': 4}, True, False),
    ({'top_p': torch.tensor([.9, 1.])}, True, False),
    ({'min_p': torch.tensor([.1, 0.])}, True, False),
    ({'has_greedy': True}, True, False),
])
def test_av_bonus_keeps_filters_and_rng(monkeypatch, policy, enabled, fast):
    from lmdeploy.pytorch.spec_decode import reject_sampler as module

    seeds, offsets = torch.tensor([42, 43]), torch.tensor([17, 31])
    values = dict(batch_size=2, max_top_k=0, random_seeds=seeds, random_offsets=offsets)
    values.update(policy)
    inputs = SamplingInputs(**values)
    logits = torch.tensor([[1., -torch.inf, 0.], [-2., 2., 3.]])
    original = logits.clone()
    observed = {}

    def sample(probs, actual_seeds, actual_offsets, indices=None):
        observed.update(probs=probs, seeds=actual_seeds, offsets=actual_offsets, indices=indices)
        return indices.gather(-1, probs.argmax(-1)[:, None]).squeeze(-1)

    fallback = Mock(return_value=torch.tensor([2, 1]))
    monkeypatch.setattr(module, 'multinomial_sampling', sample)
    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', fallback)
    result = RejectionSampler._sample_bonus(logits, inputs, enabled)
    torch.testing.assert_close(logits, original)
    if fast:
        fallback.assert_not_called()
        probs, indices = observed['probs'], observed['indices']
        restored = torch.zeros_like(probs).scatter(1, indices, probs)
        expected = torch.nn.functional.pad(logits.softmax(1), (0, probs.size(1) - logits.size(1)))
        torch.testing.assert_close(restored, expected)
        assert observed['seeds'] is seeds and observed['offsets'] is offsets
        assert observed['probs'][0, 1] == 0
        assert result.tolist() == [0, 2]
    else:
        fallback.assert_called_once_with(logits)
        assert not observed
        assert result.tolist() == [2, 1]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA sampler required')
@torch.inference_mode()
def test_av_bonus_block_sort_cuda_distribution_and_determinism(dtype):
    count = 32768
    probabilities = torch.zeros(2051, device='cuda')
    positions = torch.tensor([17, 1030, 2049, 2050], device='cuda')
    probabilities[positions] = probabilities.new_tensor([.1, .2, .3, .4])
    logits = probabilities.log().to(dtype)[None].expand(count, -1).contiguous()
    seeds = torch.arange(count, dtype=torch.long, device='cuda') + 42
    offsets = seeds * 19
    inputs = SamplingInputs(batch_size=count, max_top_k=0, random_seeds=seeds, random_offsets=offsets)
    before = seeds.clone(), offsets.clone()
    sorted_sample = RejectionSampler._sample_bonus(logits, inputs)
    direct_sample = RejectionSampler._sample_bonus(logits, inputs, True)
    assert torch.equal(direct_sample, RejectionSampler._sample_bonus(logits, inputs, True))
    for sample in (sorted_sample, direct_sample):
        observed = torch.bincount(sample, minlength=probabilities.numel()).float() / count
        torch.testing.assert_close(observed, logits[0].float().softmax(0), atol=.012, rtol=0)
        assert torch.isin(sample, positions).all()
    assert torch.equal(seeds, before[0]) and torch.equal(offsets, before[1])
