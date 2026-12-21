# Copyright (c) OpenMMLab. All rights reserved.
"""Conditional scores are safe for prefix ranking, not the current total.

Integrate every binary proposal path and rejection/recovery outcome. The reference is two requests' joint autoregressive
two-token law.
"""
from itertools import product

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator, allocate_prefixes, choose_budget
from lmdeploy.pytorch.spec_decode.proposers.dflash import _av_proposal_seeds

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


def test_shared_user_seed_does_not_leak_a_draw_through_another_prefix():
    # A's first draft matches its target distribution. With two slots,
    # B's second conditional score decides whether A receives a slot.
    estimator = AcceptanceEstimator(2, 'cpu')
    admitted = []
    for suffix in (.99, .5):
        scores = torch.tensor([[.55, .5], [.8, suffix]])
        confidence = estimator.predict(scores.logit())
        admitted.append(int(allocate_prefixes(confidence, torch.tensor([2, 2]), 2)[0]))
    assert admitted == [0, 1]

    def first_token_probability(keys):
        # Integrate the uniform CDF exactly at both first-token thresholds.
        # Equal keys at the same offset consume the same uniform.
        shared = keys[0] == keys[1]
        intervals = [(.25, .55), (.7, .25), (.9, .20)]
        probability = 0.
        for a, mass in intervals:
            for b, weight in ([(a, 1.)] if shared else intervals):
                probability += mass * weight * (float(a < .55) if admitted[int(b > .8)] else .55)
        return probability

    seeds = torch.tensor([42, 42])
    ids = torch.tensor([0, 73])
    keys = _av_proposal_seeds(seeds, ids)
    assert first_token_probability(seeds) == pytest.approx(.44)
    assert first_token_probability(keys) == pytest.approx(.55)
    torch.testing.assert_close(_av_proposal_seeds(seeds, ids.flip(0)), keys.flip(0))
    torch.testing.assert_close(keys & 0xffffffff, seeds)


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
