# Copyright (c) OpenMMLab. All rights reserved.
"""Selector -> proposal -> agent -> actual sampler distribution regression."""
import asyncio
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs


def _policy_oracle(probs, top_k, top_p, min_p):
    """Independent scalar serial-policy oracle, including filter ordering."""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    if top_k > 0:
        order = order[:top_k]
    total = sum(probs[i] for i in order)
    cumulative = 0.
    kept = []
    for i in order:
        if cumulative <= top_p:
            kept.append(i)
        cumulative += probs[i] / total
    kept = [i for i in kept if probs[i] >= min_p * probs[kept[0]]]
    total = sum(probs[i] for i in kept)
    return [probs[i] / total if i in kept else 0. for i in range(len(probs))]


@pytest.fixture(params=['cpu', 'cuda'])
def sampler_backend(request, monkeypatch):
    device = request.param
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    if device == 'cpu':
        from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
        from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
        monkeypatch.setattr('lmdeploy.pytorch.nn.multinomial_sampling.multinomial_sampling',
                            DefaultMultinomialSamplingImpl().forward)
        sampler = RejectionSampler.__new__(RejectionSampler)
        nn.Module.__init__(sampler)
        sampler._impl = DefaultRejectionSamplingImpl()
    else:
        sampler = RejectionSampler('cuda')
    return device, sampler


@torch.inference_mode()
def test_mixed_policy_selector_agent_joint_distribution_100k(sampler_backend):
    device, sampler = sampler_backend
    torch.manual_seed(593)
    # .55 nucleus is deliberately non-idempotent: a second application drops
    # another token. Include unrestricted and greedy rows in the same batch.
    policies = [(0, 1., 0.), (2, 1., 0.), (0, .55, 0.),
                (0, 1., .3), (3, .65, .6), (1, 1., 0.)]
    trials, vocab = 100000, 5
    n = trials * len(policies)
    def tensor(data, **kwargs):
        return torch.tensor(data, device=device, **kwargs)

    policy_ids = torch.arange(len(policies), device=device).repeat(trials)
    seeds = torch.arange(n, device=device)
    offsets = torch.full_like(seeds, 7)
    top_k = tensor([p[0] for p in policies])[policy_ids]
    top_p = tensor([p[1] for p in policies])[policy_ids]
    min_p = tensor([p[2] for p in policies])[policy_ids]
    policy = SamplingInputs(batch_size=n, max_top_k=0, top_k=top_k, top_p=top_p, min_p=min_p,
                            has_greedy=True, random_seeds=seeds, random_offsets=offsets,
                            sequence_ids=seeds, logits_processors=[None] * n, max_num_logprobs=-1)
    cfg = SimpleNamespace(hidden_size=8, vocab_size=vocab,
                          dflash_config={'selector_rank': 3, 'selector_top_k': 3})
    selector = CandidateSelector(cfg, dtype=torch.float32, device=device)
    for param in selector.parameters():
        param.normal_(std=.5)
    hidden = torch.randn(1, 2, 8, device=device).expand(n, -1, -1)
    logits = tensor([[[1., -.5, .3, -2., -1.], [-1., .5, -.3, 1., -2.]]]).expand(n, -1, -1)
    anchors = torch.zeros_like(seeds)
    draft, ids, q = selector.select(hidden, logits, anchors, torch.ones(n, device=device),
                                   top_k == 1, seeds, offsets)
    original_q = q.clone()
    positions = torch.full_like(seeds, 5)
    proposal = CandidateProposal(ids, q, draft.clone(), anchors, positions,
                                 torch.ones(n, device=device, dtype=torch.bool), seeds)
    p0 = [.4, .3, .2, .08, .02]
    p1 = [[.1, .5, .25, .1, .05], [.55, .05, .25, .1, .05],
          [.25, .5, .1, .1, .05], [.5, .25, .1, .1, .05], [.25, .3, .2, .15, .1]]
    expected0 = tensor([_policy_oracle(p0, *p) for p in policies])
    expected1 = tensor([[_policy_oracle(row, *p) for row in p1] for p in policies])
    target = torch.stack([tensor(p0).expand(n, -1), tensor(p1)[draft[:, 0]], tensor(p0).expand(n, -1)], 1)
    inputs = ModelInputs(input_ids=torch.cat([anchors[:, None], draft], -1).reshape(1, -1),
                         seq_length=torch.full_like(seeds, 3), history_lengths=positions,
                         block_offsets=torch.zeros(n, 1, device=device, dtype=torch.long),
                         num_ignored_history=torch.zeros_like(seeds), is_decoding=True,
                         max_q_seqlen=3, max_kv_seqlen=8, sum_kv_seqlen=8 * n)
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = 2
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = GuidedSpecHelper()
    agent.rejection_sampler = sampler
    extra = ARSpecExtraInputs(target_logits=target.log().reshape(n * 3, vocab),
                              output_draft_token_ids=draft, proposal=proposal)
    result = asyncio.run(agent._rejection_sampling(inputs, extra, policy))
    output, rejected = result.output_token_ids, result.num_rejected_tokens
    torch.testing.assert_close(q, original_q, rtol=0, atol=0)

    # Continue serially after the first rejection to compare full joint laws,
    # not biased marginals conditioned on acceptance/rejection.
    second_serial = torch.multinomial(expected1[policy_ids, output[:, 0]], 1).squeeze(1)
    second = torch.where(rejected == 2, second_serial, output[:, 1])
    third_serial = torch.multinomial(expected0[policy_ids], 1).squeeze(1)
    third = torch.where(rejected > 0, third_serial, output[:, 2])
    counts = torch.bincount(policy_ids * vocab**3 + output[:, 0] * vocab**2 + second * vocab + third,
                            minlength=len(policies) * vocab**3).reshape(len(policies), vocab, vocab, vocab)
    expected = expected0[:, :, None, None] * expected1[:, :, :, None] * expected0[:, None, None, :]
    tolerance = 5 * (expected * (1 - expected) / trials).sqrt() + 1 / trials
    assert ((counts / trials - expected).abs() <= tolerance).all(), (counts / trials, expected)
    assert (counts[expected == 0] == 0).all()
    for i in range(len(policies) - 1):
        # Both rejection positions and the all-accepted bonus path were used.
        assert set(rejected[policy_ids == i].cpu().tolist()) == {0, 1, 2}

    # Serial sampling is checked against the same independent distribution;
    # verification's first-token frequencies must match it, not unfiltered p.
    serial = FusedLogitsProcessor(policy).sampling(tensor(p0).log().expand(n, -1))
    serial_counts = torch.bincount(policy_ids * vocab + serial, minlength=len(policies) * vocab)
    serial_counts = serial_counts.reshape(len(policies), vocab)
    tolerance = 5 * (expected0 * (1 - expected0) / trials).sqrt() + 1 / trials
    assert ((serial_counts / trials - expected0).abs() <= tolerance).all()
    assert (serial_counts[expected0 == 0] == 0).all()


@pytest.mark.parametrize('explicit_q', [False, True])
@torch.inference_mode()
def test_filtering_at_each_rejection_position(sampler_backend, explicit_q):
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    device, sampler = sampler_backend
    steps, batch, vocab = 7, 8, 3
    rows = torch.arange(steps, device=device)
    draft = torch.ones(batch, steps, device=device, dtype=torch.long)
    # Row j agrees up to position j, then proposes an excluded token. The last
    # row accepts all seven positions and samples the filtered bonus instead.
    draft[rows, rows] = 2
    target = torch.full((batch, steps + 1, vocab), -torch.inf, device=device)
    target[:, :, 1] = 0
    logp = torch.tensor([.6, .3, .1], device=device).log()
    target[rows, rows] = logp
    target[:, -1] = logp
    policy = SamplingInputs(batch_size=batch, max_top_k=2, random_seeds=torch.arange(batch, device=device),
                            random_offsets=torch.zeros(batch, device=device, dtype=torch.long))
    # None is the legacy point-mass draft contract, used by native MTP/v1.
    q = nn.functional.one_hot(draft, vocab).float() if explicit_q else None
    output, rejected, last = sampler(target, draft, _expand_sampling_inputs(policy, steps + 1), draft_probs=q)
    assert rejected.tolist() == list(range(steps, -1, -1))
    for row in range(batch):
        assert (output[row, :row] == 1).all()
        assert output[row, row] in (0, 1)
        assert (output[row, row + 1:] == -1).all()
        assert last[row] == output[row, row]


@pytest.mark.parametrize('explicit_q', [False, True])
@pytest.mark.parametrize('max_top_k', [0, 32])
@pytest.mark.parametrize('vocab', [257, 154880])
@torch.inference_mode()
def test_mixed_greedy_verification_preserves_argmax_ties(sampler_backend, explicit_q, max_top_k, vocab):
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    device, sampler = sampler_backend
    steps = 7
    low, high = (120, 128) if vocab == 257 else (0, 1)
    target = torch.zeros(3, steps + 1, vocab, device=device, dtype=torch.bfloat16)
    target[:, :, low] = 1
    target[:, 0, high] = target[:, -1, high] = 1
    draft = torch.full((3, steps), low, device=device, dtype=torch.long)
    draft[2, 0] = high  # The other tied maximum must reject, not change the tie rule.
    policy = SamplingInputs(batch_size=3, max_top_k=max_top_k, has_greedy=True,
                            top_k=torch.tensor([1, max_top_k, 1], device=device),
                            random_seeds=torch.arange(3, device=device),
                            random_offsets=torch.zeros(3, device=device, dtype=torch.long))
    q = nn.functional.one_hot(draft, vocab).float() if explicit_q else None
    expanded = _expand_sampling_inputs(policy, steps + 1)
    mixed = sampler(target, draft, expanded, draft_probs=q)
    # Compare both verification and bonus positions with ordinary AR sampling.
    serial = FusedLogitsProcessor(expanded).sampling(target.flatten(0, 1)).view(3, steps + 1)
    for row, expected in [(0, [low] * (steps + 1)), (2, [low] + [-1] * steps)]:
        alone = sampler(target[row:row + 1], draft[row:row + 1],
                        SamplingInputs(batch_size=steps + 1, max_top_k=1),
                        draft_probs=q[row:row + 1] if q is not None else None)
        assert serial[row].tolist() == [low] * (steps + 1)
        assert mixed[0][row].tolist() == expected
        for actual, reference in zip(mixed, alone):
            torch.testing.assert_close(actual[row:row + 1], reference, rtol=0, atol=0)


@pytest.mark.parametrize('seeded', [False, True])
@torch.inference_mode()
def test_selector_single_candidate(sampler_backend, monkeypatch, seeded):
    device, _ = sampler_backend
    import lmdeploy.pytorch.nn.multinomial_sampling as multinomial_module

    calls = []
    original = multinomial_module.multinomial_sampling

    def sample(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(multinomial_module, 'multinomial_sampling', sample)
    config = SimpleNamespace(hidden_size=8, vocab_size=11,
                             dflash_config={'selector_rank': 3, 'selector_top_k': 1})
    selector = CandidateSelector(config, dtype=torch.bfloat16, device=device)
    for param in selector.parameters():
        param.normal_()
    hidden = torch.randn(2, 3, 8, device=device, dtype=torch.bfloat16)
    logits = torch.arange(66, device=device, dtype=torch.bfloat16).reshape(2, 3, 11)
    logits[1] = -logits[1]
    seeds = torch.tensor([17, 31], device=device) if seeded else None
    offsets = torch.tensor([7, 13], device=device) if seeded else None
    path, candidates, q = selector.select(hidden, logits, torch.tensor([2, 5], device=device),
                                          torch.tensor([.1, 2.], device=device),
                                          torch.tensor([False, True], device=device), seeds, offsets)
    assert path.shape == (2, 3)
    assert candidates.shape == q.shape == (2, 3, 1)
    assert q.dtype == torch.float32
    torch.testing.assert_close(path, logits.argmax(-1), rtol=0, atol=0)
    torch.testing.assert_close(candidates.squeeze(-1), path, rtol=0, atol=0)
    torch.testing.assert_close(q, torch.ones_like(q), rtol=0, atol=0)
    assert not calls, 'Single-candidate selection must not call multinomial sampling.'
