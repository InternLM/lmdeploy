# Copyright (c) OpenMMLab. All rights reserved.
"""Internal processor rows must not force other AV requests to full width."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence, PackedVerification
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def _prepare(agent, sampling, remaining, *, dp=1, tp=1, rank=0, graphs=False):
    batch = len(remaining)
    inputs = make_dummy_inputs(batch, 4, True)
    inputs.is_dummy = False
    remaining = torch.tensor(remaining)
    prior = torch.full((batch, 3), .01)
    # Ordinary row 0 outranks the processor rows on the device.
    current = prior.clone()
    current[0] = 1.
    conf = DraftConfidence(current, *DraftConfidence.stage(prior, remaining, 1))
    drafts = torch.zeros(batch, 3, dtype=torch.long)
    proposal = CandidateProposal(drafts[..., None], torch.ones(batch, 3, 1), drafts, drafts[:, 0],
                                 inputs.history_lengths, torch.ones(batch, dtype=torch.bool), sampling.sequence_ids)
    extra = ARSpecExtraInputs(draft_features=prior, draft_confidence=conf, proposal=proposal,
                              output_draft_token_ids=drafts)
    target = SimpleNamespace(rank=rank, dist_config=SimpleNamespace(dp=dp, attn_tp=tp),
                             dist_ctx=SimpleNamespace(attn_tp_group=None), need_output=True)
    policy = agent.packed_verification = PackedVerification(4)
    if graphs:
        policy.batches, policy.graphs = (batch,), (batch, 4 * batch)
        policy.native_live[False, batch] = 4. * batch
    policy.draft = policy.mixed_draft = np.ones(batch + 1)
    policy.target[False, batch] = policy.mixed_target[batch] = np.arange(4 * batch + 1, dtype=float)
    policy.mixed_native = np.full(batch + 1, 4. * batch)
    stop = SimpleNamespace(num_appendable_ids=remaining)
    return asyncio.run(agent.prepare_verification(target, inputs, extra, stop, None, sampling))


@pytest.mark.parametrize('dp,tp', [(4, 2), (8, 1)])
@pytest.mark.parametrize('mode', ['graph', 'mixed', 'eager'])
def test_full_verification_is_request_local(dp, tp, mode):
    plans = []
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.guided_helper = GuidedSpecHelper()
    for owner in range(dp):
        sampling = SamplingInputs(batch_size=1, logits_processors=[[object()] if owner == 0 else None])
        plan, _ = _prepare(agent, sampling, [4], dp=dp, tp=tp,
                           rank=owner * tp, graphs=mode != 'eager')
        plan.policy.ep_refill = dp == 8
        plans.append(plan)
    votes = torch.tensor([p.values() for p in plans for _ in range(tp)])
    counts = torch.ones(dp * tp, dtype=torch.long)
    decoding = counts.clone()
    tokens = counts * 4
    if mode == 'mixed':
        decoding[-tp:] = 0
        tokens[-tp:] = 8192
    for i, plan in enumerate(plans[:dp - int(mode == 'mixed')]):
        meta = SimpleNamespace(is_decoding=decoding, is_dummy=torch.zeros_like(counts),
                               batch_size=counts, num_tokens=tokens)
        result = plan.resolve(plan.original, meta, votes)
        assert plan.budget == (3 if i == 0 else 0)
        assert result.input_ids.numel() == (4 if i == 0 else 1)
        if mode == 'graph':
            assert plan.graph_shape == (1, 4) and not plan.full_block


@pytest.fixture
def guided_agent():
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = 3
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    agent.guided_helper = SimpleNamespace(cleanup_sessions=lambda _: None,
                                          get_processors=Mock(return_value={1: object()}),
                                          apply_serial_bitmask=AsyncMock(),
                                          accept_rejection_sampled_tokens=AsyncMock())
    sampler = agent.rejection_sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = DefaultRejectionSamplingImpl()
    return agent


@pytest.mark.parametrize('top_k', [1, 0])
def test_mixed_processors_preserve_packed_rows_and_caps(monkeypatch, top_k, guided_agent):
    from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl

    monkeypatch.setattr('lmdeploy.pytorch.nn.multinomial_sampling.multinomial_sampling',
                        DefaultMultinomialSamplingImpl().forward)
    monkeypatch.setattr(FusedLogitsProcessor, '_wait_stream_once', AsyncMock())
    calls = []

    def custom(history, logits):
        calls.append(history.tolist())
        logits.fill_(-torch.inf)
        logits[2] = 0.
        return logits

    async def mask(scores, processors, drafts, k):
        assert list(processors) == [1] and scores.shape == (3, 4, 5)
        scores[1, 1].fill_(-torch.inf)
        scores[1, 1, 3] = 0.

    agent = guided_agent
    agent.guided_helper.apply_serial_bitmask = mask
    sampling = SamplingInputs(batch_size=3, max_top_k=top_k, sequence_ids=torch.arange(3),
                              random_offsets=torch.arange(3), random_seeds=torch.arange(3) + 123,
                              all_ids=torch.tensor([[11], [22], [33]]), max_num_logprobs=1,
                              response_formats=(None, {'type': 'json_schema'}, None),
                              logits_processors=[None, None, [custom]])
    plan, packed = _prepare(agent, sampling, [4, 4, 2])
    assert plan.layout.verified.tolist() == [0, 3, 1]
    inputs = plan.restore(packed)
    plan.extra.target_logits = torch.full((7, 5), -torch.inf)
    plan.extra.target_logits[:, 0] = 0.
    result = asyncio.run(agent._rejection_sampling(inputs, plan.extra, sampling))
    # The second verification row sees the first draft token, never the next draft.
    assert calls == [[33], [33, 0]]
    assert sampling.all_ids.tolist() == [[11], [22], [33]]
    assert result.next_token_ids.tolist() == [0, 3, 2]
    assert result.num_rejected_tokens.tolist() == [3, 2, 3]
    assert result.output_token_ids.tolist() == [[0, -1, -1, -1], [0, 3, -1, -1], [2, -1, -1, -1]]
    assert result.logprobs.vals.shape[0] == 12
    assert result.verification_processors is None
    agent.guided_helper.get_processors.assert_called_once()
    agent.guided_helper.accept_rejection_sampled_tokens.assert_awaited_once()


def test_guided_only_internal_request_can_propose_after_verification(guided_agent):
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash

    sampling = SamplingInputs(batch_size=2, max_num_logprobs=-1)
    agent = guided_agent
    plan, packed = _prepare(agent, sampling, [4, 4])
    assert plan.layout.verified.tolist() == [0, 3]
    inputs = plan.restore(packed)
    plan.extra.target_logits = torch.zeros(5, 4)
    result = asyncio.run(agent._rejection_sampling(inputs, plan.extra, sampling))
    assert result.num_rejected_tokens.tolist() == [3, 0]
    config = SimpleNamespace(enable_adaptive_verification=True, num_speculative_tokens=3)
    proposer = DFlash(config, device='cpu')
    proposer.guided_helper = agent.guided_helper
    proposer.propose_block = AsyncMock(return_value=torch.zeros(2, 3, dtype=torch.long))
    context = SimpleNamespace(cache_engine=None)
    asyncio.run(proposer.propose(inputs, result, sampling, context))
    proposer.propose_block.assert_awaited_once()
    config.enable_adaptive_verification = False
    with pytest.raises(NotImplementedError, match='DFlash guided'):
        asyncio.run(proposer.propose(inputs, result, sampling, context))
