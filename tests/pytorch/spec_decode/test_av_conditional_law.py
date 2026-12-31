# Copyright (c) OpenMMLab. All rights reserved.
"""Conditional scores are safe for prefix ranking, not the current total.

Integrate every binary proposal path and rejection/recovery outcome. The reference is two requests' joint autoregressive
two-token law.
"""
import asyncio
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor
from lmdeploy.pytorch.kernels.default.random import rejection_uniform
from lmdeploy.pytorch.messages import SamplingParam
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator, allocate_prefixes, choose_budget
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent, _expand_sampling_inputs
from lmdeploy.pytorch.strategies.ar.step_inputs import step_sampling_delta
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

Q0 = np.array([[.8, .2], [.7, .3]])
Q1 = np.array([[[.95, .05], [.6, .4]], [[.51, .49], [.02, .98]]])
P0 = np.array([[.4, .6], [.45, .55]])
P1 = np.array([[[.3, .7], [.6, .4]], [[.8, .2], [.2, .8]]])


def rejection_given_draw(p, q, x):
    accept = min(1., p[x]/q[x])
    residual = np.maximum(p-q, 0.)
    out = np.eye(2)[x]*accept
    if accept < 1.:
        out += (1.-accept)*residual/residual.sum()
    return out


def emitted_pair(req, x0, x1, admitted):
    p0, p1, q0, q1 = P0[req], P1[req], Q0[req], Q1[req, x0]
    out = np.zeros((2, 2))
    if admitted == 0:
        return p0[:, None]*p1
    accept = min(1., p0[x0]/q0[x0])
    out[x0] += accept*(p1[x0] if admitted == 1 else rejection_given_draw(p1[x0], q1, x1))
    if accept < 1.:
        recovered = np.maximum(p0-q0, 0.)
        recovered /= recovered.sum()
        out += (1.-accept)*recovered[:, None]*p1
    return out


def enumerate_law(budget):
    joint = np.zeros((2, 2, 2, 2))
    for a, b, c, d in product(range(2), repeat=4):
        paths = ((a, b), (c, d))
        probability = Q0[0, a]*Q1[0, a, b]*Q0[1, c]*Q1[1, c, d]
        confidence = np.array([[Q0[r].max(), Q1[r, x].max()] for r, (x, _) in enumerate(paths)])
        chosen = budget(confidence) if callable(budget) else budget
        admitted = allocate_prefixes(torch.from_numpy(confidence), torch.full((2,), 2), chosen).tolist()
        left, right = (emitted_pair(r, *paths[r], admitted[r]) for r in range(2))
        joint += probability*left[:, :, None, None]*right[None, None, :, :]
    target = (P0[0, :, None]*P1[0])[:, :, None, None]*(P0[1, :, None]*P1[1])[None, None, :, :]
    return float(np.max(np.abs(joint-target)))


@pytest.mark.parametrize('budget', range(5))
def test_conditional_prefix_allocation_preserves_joint_target_law(budget):
    assert enumerate_law(budget) < 1e-14


def _strategy(rank=0, adaptive=True):
    spec = SimpleNamespace(num_speculative_tokens=7, enable_adaptive_verification=adaptive,
                           dist_config=SimpleNamespace(dp=4, dp_rank=rank))
    return ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), spec).build_sampling_strategy()


def _sampling(ids=(0, 73), lengths=(16, 17), rank=0, adaptive=True, top_k=0, strategy=None):
    strategy = strategy or _strategy(rank, adaptive)
    seqs = [SimpleNamespace(seq_id=i, num_valid_ids=n, num_new_tokens=0, session=SimpleNamespace(session_id=i),
                            sampling_param=SamplingParam(top_k=top_k, random_seed=42)) for i, n in zip(ids, lengths)]
    return strategy.make_sampling_inputs(seqs)


def test_av_keys_follow_requests_across_batches_and_replicas():
    strategy = _strategy()
    keys = _sampling(strategy=strategy).random_seeds
    torch.testing.assert_close(_sampling(ids=(73, 0), strategy=strategy).random_seeds, keys.flip(0))
    torch.testing.assert_close(_sampling(ids=(73,), lengths=(91,), strategy=strategy).random_seeds, keys[1:])
    assert torch.cat([_sampling(rank=i).random_seeds for i in range(4)]).unique().numel() == 8
    assert (keys & 0xffffffff).tolist() == [42, 42]
    assert _sampling(adaptive=False).random_seeds.tolist() == [42, 42]
    assert _sampling(top_k=1).random_seeds is None
    expanded = _expand_sampling_inputs(_sampling(), 8)
    torch.testing.assert_close(expanded.random_seeds[::8], keys)
    positions = torch.full_like(keys, 17)
    draws = [rejection_uniform(keys, positions, torch.zeros_like(keys), stream) for stream in (1, 2)]
    assert torch.cat(draws).unique().numel() == 4


def test_av_never_recycles_keys_after_sessions_end():
    strategy = _strategy(rank=2)
    first = _sampling(ids=(0,), strategy=strategy)
    peer = _sampling(ids=(1,), strategy=strategy)
    strategy.on_session_end(0)
    new = _sampling(ids=(2,), strategy=strategy)
    assert new.session_to_cleanup == [0]
    assert torch.cat([first.random_seeds, peer.random_seeds, new.random_seeds]).unique().numel() == 3
    strategy.on_session_end(1)
    strategy.on_session_end(2)
    repeated = _sampling(ids=(0,), strategy=strategy)
    assert repeated.session_to_cleanup == [1, 2]
    assert torch.cat([first.random_seeds, peer.random_seeds, new.random_seeds,
                      repeated.random_seeds]).unique().numel() == 4
    torch.testing.assert_close(first.random_offsets, repeated.random_offsets)
    assert set(strategy._av_streams) == {0}


def test_prior_session_feedback_cannot_select_a_recycled_draw():
    # First request has p=q=(.45,.55) at position zero. Its second
    # position is accepted only after A, so actual feedback reveals A.
    # Integrate the next request exactly, rather than trusting Monte Carlo.
    predictions, expected = [], []
    for accepted in (1, 2):
        estimator = AcceptanceEstimator(7, 'cpu')
        estimator.steps = estimator.REFIT_INTERVAL - 1
        features = torch.zeros(1, 7)
        estimator.step(features, estimator.predict(features), torch.tensor([2]), torch.tensor([accepted]))
        prior = estimator.predict(features).numpy()
        predictions.append(prior)
        expected.append(1 + prior.cumprod(axis=1)[0, :2].sum())
    target = np.array([0., 1., 99., sum(expected) - 1])
    budgets = [choose_budget(p, np.array([2]), np.ones(2), target) for p in predictions]
    assert budgets == [0, 2]
    strategy = _strategy()
    first = _sampling(ids=(0,), strategy=strategy).random_seeds.item()
    strategy.on_session_end(0)
    later = _sampling(ids=(1,), strategy=strategy).random_seeds.item()

    def probability(reused):
        # When the old A draw is reused, the full-prefix branch forces A.
        full = 1. if reused else .45
        return .45 * full + .55 * .45

    assert probability(True) == pytest.approx(.6975)
    assert probability(first == later) == pytest.approx(.45)


def test_fresh_session_keys_preserve_the_marginal_after_feedback():
    strategy = _strategy()
    old = _sampling(ids=(0,), strategy=strategy).random_seeds.item()
    strategy.on_session_end(0)
    new = _sampling(ids=(0,), strategy=strategy).random_seeds.item()
    seeds = torch.arange(100000) + 1
    positions = torch.full_like(seeds, 16)
    lanes = torch.zeros_like(seeds)
    old_keys = seeds | (old & ~0xffffffff)
    new_keys = seeds | (new & ~0xffffffff)
    history = rejection_uniform(old_keys ^ 0xDFA52, positions, lanes, 0) < .45
    proposal = rejection_uniform(new_keys ^ 0xDFA52, positions, lanes, 0) < .45
    direct = rejection_uniform(new_keys, positions, lanes, 0) < .45
    # The preceding request's second-position feedback chooses full verification
    # after A and anchor-only sampling after B. p=q at the new first position.
    observed = torch.where(history, proposal, direct).double().mean().item()
    recycled_direct = rejection_uniform(old_keys, positions, lanes, 0) < .45
    recycled = torch.where(history, history, recycled_direct).double().mean().item()
    assert abs(observed - .45) < .008
    assert abs(recycled - .6975) < .008


def test_av_stream_identity_never_wraps():
    strategy = _strategy(rank=2)
    strategy._next_stream = (0xffffffff - 3) // 4
    last = _sampling(ids=(0,), strategy=strategy).random_seeds.item()
    assert (last >> 32) & 0xffffffff == 0xffffffff
    strategy.on_session_end(0)
    with pytest.raises(RuntimeError, match='RNG streams exhausted'):
        _sampling(ids=(1,), strategy=strategy)


@pytest.mark.parametrize('draw', ['proposal', 'bonus'])
def test_shared_user_seed_does_not_leak_a_draw_through_another_prefix(monkeypatch, draw):
    # A's first draft matches its target distribution. With two slots,
    # B's prefill or first draft determines whether A receives a slot.
    bonus = draw == 'bonus'
    estimator = AcceptanceEstimator(2, 'cpu')
    admitted = []
    for confidence_b in (.99, .5):
        row_b = [confidence_b, .99] if bonus else [.8, confidence_b]
        scores = torch.tensor([[.55, .5], row_b])
        confidence = estimator.predict(scores.logit())
        caps = torch.tensor([1 if bonus else 2, 2])
        admitted.append(int(allocate_prefixes(confidence, caps, 2)[0]))
    assert admitted == [0, 1]

    def first_token_probability(keys):
        # Integrate the uniform CDF exactly at both first-token thresholds.
        # Equal keys at the same offset consume the same uniform.
        shared = keys[0] == keys[1]
        intervals = [(.25, .55), (.7, .25), (.9, .20)]
        probability = 0.
        for a, mass in intervals:
            for b, weight in ([(a, 1.)] if shared else intervals):
                slots = admitted[int(b > .8)]
                use_draw = slots == 0 if bonus else slots == 1
                probability += mass * weight * (float(a < .55) if use_draw else .55)
        return probability

    if bonus:
        # B's prefill output at offset 17 sets its first confidence. A's
        # anchor-only bonus uses that same offset one round later.
        sampling = _sampling()
        agent = SpecModelAgent.__new__(SpecModelAgent)
        agent.specdecode_config = SimpleNamespace(enable_adaptive_verification=True)
        agent.guided_helper = GuidedSpecHelper()
        agent.misc_config = SimpleNamespace(logprobs_mode=None)
        inputs = SimpleNamespace(is_dummy=False, is_decoding=False, is_chunk=False, seq_length=torch.tensor([16, 17]))
        extra = ARSpecExtraInputs(target_logits=torch.tensor([[.7, .3], [.8, .2]]).log())
        monkeypatch.setattr(FusedLogitsProcessor, 'sampling', lambda proc, _: proc.sampling_inputs.random_seeds)
        prefill = asyncio.run(agent._rejection_sampling(inputs, extra, sampling)).next_token_ids
        sampling.update_delta(step_sampling_delta(sampling.get_delta(), torch.zeros(2, dtype=torch.long)))
        assert sampling.random_offsets[0] == inputs.seq_length[1] == 17
        assert torch.cat([prefill, sampling.random_seeds, sampling.random_seeds ^ 0xDFA52]).unique().numel() == 6
        keys = sampling.random_seeds[0], prefill[1]
    else:
        keys = _sampling(lengths=(16, 16)).random_seeds
    assert first_token_probability([42, 42]) == pytest.approx(.66 if bonus else .44)
    assert first_token_probability(keys) == pytest.approx(.55)


def test_current_conditional_total_is_biased_and_must_remain_stale():
    curve = np.array([1., 1., 1., 1.6, 1.77, 3., 4.])
    def fresh(confidence):
        return choose_budget(confidence, np.array([2, 2]), np.zeros(3), curve)
    # This reproduces the unsafe total-budget refresh after a prefill gap.
    # No amount of elapsed time makes an unverified proposal an observation.
    assert enumerate_law(fresh) > .02


def test_survival_sort_is_equivalent_to_revealing_only_frontier_scores():
    import heapq
    rng = np.random.default_rng(20261218)
    for batch in (1, 2, 4, 16):
        for _ in range(50):
            # Exact binary fractions also test row-order ties and zero tails.
            p = torch.from_numpy(rng.choice([0., .25, .5, 1.], size=(batch, 7))).float()
            caps = torch.from_numpy(rng.integers(0, 8, size=batch))
            budget = int(rng.integers(0, int(caps.sum())+1))
            survival = p.cumprod(-1)
            frontier = [(-float(survival[row, 0]), row, 0)
                        for row in range(batch) if caps[row] > 0]
            heapq.heapify(frontier)
            counts = torch.zeros_like(caps)
            for _ in range(budget):
                _, row, step = heapq.heappop(frontier)
                counts[row] += 1
                # A suffix is revealed only after its predecessor is admitted.
                if step+1 < caps[row]:
                    heapq.heappush(frontier, (-float(survival[row, step+1]), row, step+1))
            torch.testing.assert_close(allocate_prefixes(p, caps, budget), counts)
