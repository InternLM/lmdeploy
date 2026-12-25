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


def test_refit_changes_admission_but_not_sampling_given_the_same_layout(monkeypatch):
    import numpy as np

    from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
    from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator, choose_budget
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = DefaultRejectionSamplingImpl()
    request = SamplingInputs(batch_size=1, max_top_k=0, random_seeds=torch.tensor([42]),
                             random_offsets=torch.tensor([16]))
    logits = torch.zeros(2, 2)

    def draw(processor, scores):
        inputs = processor.sampling_inputs
        rng = torch.Generator().manual_seed(int(inputs.random_seeds[0] + inputs.random_offsets[0]))
        return torch.multinomial(scores.softmax(-1), 1, generator=rng).flatten()

    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', draw)
    # p=q. The admitted draft must be accepted even when the independent
    # target-only draw at the same position would pick the other token.
    drafts = (1 - draw(FusedLogitsProcessor(request), logits[:1])).view(1, 1)

    def sample(v):
        layout = VerificationLayout.build(torch.tensor([v]), 2, 1 + v)
        probs = torch.full((1, 1, 2), .5)
        if layout.full:
            result = sampler.forward(logits[None], drafts, _expand_sampling_inputs(request, 2), probs)
        else:
            result = sampler.forward_packed(logits[:1], drafts, request, probs, layout=layout, request_inputs=request)
        return result[0][0, 0].item()

    estimator = AcceptanceEstimator(1, 'cpu')
    features = torch.zeros(1, 1)
    one = torch.ones(1, dtype=torch.long)

    def budget():
        return choose_budget(estimator.predict(features).numpy(), one.numpy(), np.ones(2), np.array([0., 1., 2.2]))

    before = [sample(v) for v in (0, 1)]
    assert budget() == 0
    before_selected = sample(budget())
    for _ in range(estimator.REFIT_INTERVAL):
        estimator.step(features, estimator.predict(features), one, one)
    assert budget() == 1
    assert before == [sample(v) for v in (0, 1)] == [1 - drafts.item(), drafts.item()]
    # A seed alone cannot freeze admission as the estimator learns. The
    # actually selected target-only and verified paths may emit different IDs.
    assert before_selected != sample(budget())
