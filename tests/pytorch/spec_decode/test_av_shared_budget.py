# Copyright (c) OpenMMLab. All rights reserved.
"""DP owners choose a local AV optimum before EP padding and free refill."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.spec_decode.packed_verification import (
    DecodeTiming,
    DraftConfidence,
    PackedBatch,
    PackedVerification,
    capture_sizes,
    packed_token_sizes,
)
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def test_dp_preserves_the_largest_local_optimum():
    # The first replica prefers all four drafts (4.08/3.35 > 3.6/3).
    # Averaging across saturated smaller replicas would shorten it.
    policy = PackedVerification(3)
    policy.batches = (1, 2)
    policy.graphs = capture_sizes(policy.batches, 3)
    policy.draft = np.zeros(3)
    policy.target = {(False, 2): np.array([2.8, 2.8, 2.8, 3., 3., 3.35, 3.35]),
                     (False, 1): np.array([2.8, 2.8, 3., 3.35])}
    policy.native = {(False, 1): 3.35, (False, 2): 3.35}
    plans, votes = [], []
    counts = torch.tensor([2, 2, 1, 1, 1, 1, 1, 1])
    for rank, batch in enumerate(counts.tolist()):
        agent = SimpleNamespace(rank=rank, dist_config=SimpleNamespace(attn_tp=2, dp=4),
                                dist_ctx=SimpleNamespace(attn_tp_group=None), need_output=rank % 2 == 0)
        inputs = make_dummy_inputs(batch, 3, True)
        inputs.is_dummy = False
        prior = torch.tensor([[.8, .3]] * batch) if batch == 2 else torch.full((batch, 2), .01)
        remaining = torch.full((batch,), 3)
        confidence = DraftConfidence(torch.zeros_like(prior), *DraftConfidence.stage(prior, remaining, 1))
        extra = SimpleNamespace(draft_confidence=confidence, draft_features=prior)
        plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining))
        plans.append(plan)
        votes.append(plan.values())
    assert votes[0][2] == 4
    assert all(len(v) == 7 for v in votes)
    for plan in plans:
        meta = SimpleNamespace(global_is_decoding=True, is_decoding=torch.ones(8, dtype=torch.bool),
                               is_dummy=torch.zeros(8, dtype=torch.bool), batch_size=counts, num_tokens=counts*3)
        prepared = plan.resolve(plan.original, meta, torch.tensor(votes))
        assert plan.full_block and prepared is plan.original
        assert plan.budget == int(counts[plan.rank]) * 2
        assert meta.num_tokens.tolist() == (counts * 3).tolist()


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('native_votes,physical', [([35, 18], 40), ([19, 18], 24), ([35, 42], 48)])
def test_shared_graph_prices_only_the_executable_route(fit, native_votes, physical):
    # Five and six requests share a six-row graph. A five-row native
    # vote can reach 40 tokens but native replay requires all 48.
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4, 6, 8)
    policy.graphs = packed_token_sizes(6, 8)
    policy.all_fit_limit = 128
    policy.draft = np.ones(9)
    policy.target[fit, 6] = np.where(np.arange(49) <= 24, 1., 2.)
    policy.native[fit, 6] = 1.3
    counts = torch.tensor([5, 6, 5, 6]).repeat_interleave(2)
    votes = torch.zeros((8, 7), dtype=torch.long)
    votes[:, 0] = torch.arange(0, 8, 2).repeat_interleave(2)
    votes[::2, 1] = counts[::2] * 7
    votes[::2, 2 + int(fit)] = torch.tensor(native_votes * 2)
    for rank, n in enumerate(counts.tolist()):
        policy.timing = DecodeTiming()
        meta = SimpleNamespace(global_is_decoding=True, batch_size=counts, num_tokens=counts * 8,
                               max_kv_seqlen=torch.full_like(counts, 128 if fit else 129),
                               is_dummy=torch.zeros_like(counts), is_decoding=torch.ones_like(counts))
        inputs = make_dummy_inputs(n, 8, True)
        inputs.is_dummy = False
        extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.ones(n, 7)))
        plan = PackedBatch(policy, inputs, extra, rank, rank, None, available=torch.full((n,), 7), limit=n*7)
        result = plan.resolve(inputs, meta, votes)
        assert plan.full_block == (physical == 48)
        assert meta.num_tokens.tolist() == [min(physical, b * 8) for b in counts.tolist()]
        assert torch.equal(meta.draft_num_tokens, counts * 8)
        assert result.input_ids.numel() == n + plan.budget == meta.num_tokens[rank]
        assert plan.layout.verified.sum() == plan.budget
        assert policy.timing.previous_tokens == (None if plan.full_block else physical)
        cost = 2.3 if plan.full_block else 1. + policy.target[fit, 6][physical]
        assert policy.timing.previous[1] == pytest.approx(cost)
        if not plan.full_block:
            assert result.packed_graph_shape == (6, physical)


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('fit', [False, True])
def test_sync_then_refill_matches_independent_oracle(monkeypatch, tp, fit):
    """Uneven batches, capped rows, idle owners and peers must agree on EP
    counts."""
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4, 8, 16)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 100 if fit else 0
    # Observe host admission only. Device allocation and TP broadcast have separate tests.
    monkeypatch.setattr(PackedBatch, 'pack', lambda self, inputs: inputs)
    rng = np.random.default_rng(123)
    for _ in range(100):
        batch = rng.integers(1, 17, size=4)
        idle = rng.random(4) < .3
        idle[0] = False
        batch[idle] = 1
        caps = rng.integers(0, batch*7+1)
        caps[idle] = 0
        caps[0] = min(caps[0], batch[0]*7-1)
        local = rng.integers(0, caps+1)
        votes = torch.zeros((4*tp, 7), dtype=torch.long)
        votes[:, 0] = torch.arange(4).repeat_interleave(tp)*tp
        votes[::tp, 1] = torch.from_numpy(caps)
        votes[::tp, 2+int(fit)] = torch.from_numpy(local)
        bucket = next(n for n in policy.batches if n >= max(batch))
        sizes = ((4, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128)
                 if bucket >= 4 else range(bucket, 8*bucket+1, bucket))
        physical = next(n for n in sizes if n >= max(bucket, max(batch+local)))
        expected = [min(int(b+c), physical) for b,c in zip(batch,caps)]
        counts = torch.from_numpy(batch).repeat_interleave(tp)
        for rank in range(4*tp):
            meta = SimpleNamespace(global_is_decoding=True, batch_size=counts, num_tokens=counts*8,
                                   max_kv_seqlen=torch.full_like(counts, 90),
                                   is_dummy=torch.from_numpy(idle).repeat_interleave(tp),
                                   is_decoding=torch.ones_like(counts))
            plan = PackedBatch(policy, None, None, rank, rank//tp*tp, None)
            plan.resolve(None, meta, votes)
            assert not plan.full_block
            assert meta.num_tokens.tolist() == [v for v in expected for _ in range(tp)]
            assert plan.budget == expected[rank//tp] - batch[rank//tp]
            assert torch.equal(meta.draft_num_tokens, counts*8)


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('custom', ['logits_processors', 'response_formats'])
def test_processor_requires_real_full_target_rows_on_all_ranks(tp, custom):
    policy = PackedVerification(8)
    policy.batches = policy.graphs = (1, 2)
    sampling = SimpleNamespace(logits_processors=None, response_formats=None)
    setattr(sampling, custom, [None, [object()]])
    inputs = make_dummy_inputs(2, 8, True)
    inputs.is_dummy = False
    extra = SimpleNamespace(draft_confidence=object(), draft_features=object())
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=tp, dp=2),
                            dist_ctx=SimpleNamespace(attn_tp_group=None))
    forced = policy.prepare(agent, inputs, extra, None, sampling)
    assert forced.force_full and forced.full_block
    votes = torch.tensor([forced.values()] * tp + [[tp, 1, 1, 1, 1, 0, 0]] * tp)
    counts = torch.tensor([2, 1]).repeat_interleave(tp)
    for rank, n in enumerate(counts.tolist()):
        meta = SimpleNamespace(is_decoding=torch.ones_like(counts), is_dummy=torch.zeros_like(counts),
                               batch_size=counts, num_tokens=counts*8)
        original = make_dummy_inputs(n, 8, True)
        original.is_dummy = False
        plan = PackedBatch(policy, original, extra, rank, rank//tp*tp, None)
        assert plan.resolve(original, meta, votes) is original
        assert plan.full_block and plan.layout.full
        assert torch.equal(meta.num_tokens, counts*8)
        assert plan.restore(original) is original and extra.verification_layout is None
