# Copyright (c) OpenMMLab. All rights reserved.
"""An all-anchor AV step must preserve target-only sampling semantics."""

from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.spec_decode.packed_verification import VerificationLayout
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler


@pytest.mark.parametrize('policy', [{}, {'max_top_k': 4}, {'top_p': torch.tensor([.9, 1.])},
                                    {'min_p': torch.tensor([.1, 0.])}, {'has_greedy': True}])
def test_anchor_bonus_keeps_filters_and_rng(monkeypatch, policy):
    seeds, offsets = torch.tensor([42, 43]), torch.tensor([17, 31])
    values = dict(batch_size=2, max_top_k=0, random_seeds=seeds, random_offsets=offsets)
    values.update(policy)
    inputs = SamplingInputs(**values)
    logits = torch.tensor([[1., -torch.inf, 0.], [-2., 2., 3.]])
    layout = VerificationLayout.build(torch.zeros(2, dtype=torch.long), 8, 2)
    drafts = torch.zeros(2, 7, dtype=torch.long)
    observed = []

    def sample(processor, scores):
        observed.append((processor.sampling_inputs, scores))
        return torch.tensor([2, 1])

    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', sample)
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = Mock()
    tokens, rejected, bonus = sampler.forward_packed(logits, drafts, inputs, layout=layout, request_inputs=inputs)
    assert len(observed) == 1 and observed[0][0] is inputs and observed[0][1] is logits
    assert inputs.random_seeds is seeds and inputs.random_offsets is offsets
    assert bonus.tolist() == [2, 1] and rejected.tolist() == [7, 7]
    assert torch.equal(tokens[:, 0], bonus) and (tokens[:, 1:] == -1).all()
    assert not sampler._impl.mock_calls
