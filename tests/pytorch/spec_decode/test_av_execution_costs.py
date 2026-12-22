# Copyright (c) OpenMMLab. All rights reserved.
"""AV execution alternatives use observed costs at the agreed DP shape."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.spec_decode.packed_verification import (
    DecodeTiming,
    PackedBatch,
    PackedVerification,
    _budget_pair,
    _mixed_budget,
    capture_sizes,
    packed_graph_shape,
    packed_request_sizes,
    packed_token_sizes,
)
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


@pytest.mark.parametrize('grid', [[1, 2, 4, 8, 16], [1, 2, 4, 6, 8, 12, 16]])
def test_packed_queries_preserve_native_request_buckets(grid):
    for batch in range(1, 17):
        original = next(n for n in grid if n >= batch)
        for tokens in range(batch, batch * 8 + 1):
            cap, physical = packed_graph_shape(grid, batch, tokens, 8)
            assert cap == original
            assert tokens <= physical <= cap * 8
            assert packed_graph_shape(grid, batch, min(batch*8, physical), 8) == (cap, physical)
    assert packed_token_sizes(12, 7) == tuple(range(12, 85, 12))
    assert packed_token_sizes(12, 8) == (12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96)
    assert packed_graph_shape(grid, 16, 50, 8) == (16, 56)


def test_packed_midpoints_do_not_change_native_or_custom_graphs():
    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner

    runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner.cache_config = SimpleNamespace(cudagraph_capture_batch_sizes=None, max_batches=16)
    native = (1, 2, 4, 8, 16)
    assert packed_request_sizes(native, 7, False) == native
    assert packed_request_sizes(native, 8, True) == native
    grid = packed_request_sizes(native, 8, False)
    assert grid == (1, 2, 4, 6, 8, 12, 16)
    bank = SimpleNamespace(output_state_ids=torch.empty(3, 8))
    for batch in range(3, 17):
        context = SimpleNamespace(ssm_state_meta=bank, dp_meta=SimpleNamespace(dp_batches=[batch, 3]))
        tokens = batch * 5
        assert runner._packed_shape(context, tokens) == packed_graph_shape(grid, batch, tokens, 8)
    assert tuple(runner.get_capture_batch_sizes()) == native
    assert runner._get_capture_tokens(6) == 8
    assert runner._get_capture_tokens(12) == 16
    runner.cache_config.cudagraph_capture_batch_sizes = list(native)
    context.dp_meta.dp_batches = [11, 3]
    assert runner._packed_shape(context, 52) == (16, 56)


def test_mixed_vote_uses_device_prices_even_after_large_dp_waits():
    policy = PackedVerification(8)
    policy.batches = (1,)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.draft = np.ones(2)
    policy.target[False, 1] = np.arange(9, dtype=float)
    policy.timing = DecodeTiming()
    inputs = make_dummy_inputs(1, 8, True)
    inputs.is_dummy = False
    prior = np.full((1, 7), .6)
    confidence = SimpleNamespace(budget_inputs=lambda _: (prior, np.array([7])))
    extra = SimpleNamespace(draft_confidence=confidence, draft_features=torch.ones(1, 7))
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=2))
    stop = SimpleNamespace(num_appendable_ids=torch.tensor([8]))
    for i in range(16):
        policy.timing.update((False, 1), 20., i * .42, tokens=2)
        plan = policy.prepare(agent, inputs, extra, stop)
        assert plan.mixed_budget == 1
        assert plan.limit == 7


def test_local_budget_can_price_replay_overhead_without_forcing_full_k():
    expected = np.array([1., 1.6, 1.8, 1.85])
    draft, target = np.ones(2), np.array([0., 1., 2., 3., 4.])
    assert _budget_pair(expected, 1, draft, target)[0] == 1
    assert _budget_pair(expected, 1, draft, target, overhead_ms=400.)[0] == 3
    # A suffix with no expected gain still must not be admitted by the policy.
    expected[-1] = expected[-2]
    assert _budget_pair(expected, 1, draft, target, overhead_ms=400.)[0] == 2


def test_mixed_budget_charges_native_only_at_full_width():
    expected = np.array([1., 1.6, 1.8, 1.85])
    draft = np.ones(2)
    target = np.array([0., 1., 2., 3., 4.])
    assert _mixed_budget(expected, 1, draft, target, None) == 1
    assert _mixed_budget(expected, 1, draft, target, 2.) == 3
    assert _mixed_budget(expected, 1, draft, target, 90.) == 1
    assert target.tolist() == [0., 1., 2., 3., 4.]


def test_mixed_replicas_can_keep_native_and_packed_queries_in_one_round():
    votes = torch.zeros(8, 9, dtype=torch.long)
    votes[:, 0] = torch.arange(8) // 2 * 2
    votes[0, 1] = votes[0, 8] = 14
    votes[2, 1] = votes[2, 8] = 11
    for rank in range(8):
        replica = rank // 2
        meta = SimpleNamespace(global_is_decoding=False,
                               is_decoding=torch.tensor([1, 1, 0, 1]).repeat_interleave(2),
                               is_dummy=torch.tensor([0, 0, 0, 1]).repeat_interleave(2),
                               batch_size=torch.tensor([2, 2, 1, 1]).repeat_interleave(2),
                               num_tokens=torch.tensor([16, 16, 8, 8]).repeat_interleave(2))
        inputs = make_dummy_inputs(2 if replica < 2 else 1, 8, replica != 2)
        inputs.is_dummy = replica == 3
        extra = SimpleNamespace()
        plan = PackedBatch(PackedVerification(8), inputs, extra, rank, rank // 2 * 2, None)
        if replica == 1:
            # The staged ordering includes a capped request. Both TP peers
            # see exactly the same permutation from the owner.
            plan.prefix_ranks = torch.tensor([[0, 2, 4, 6, 11, 12, 13], [1, 3, 5, 7, 8, 9, 10]])
        prepared = plan.resolve(inputs, meta, votes)
        assert meta.num_tokens.tolist() == [16, 16, 13, 13, 8, 8, 1, 1]
        assert meta.draft_num_tokens.tolist() == [16, 16, 16, 16, 8, 8, 8, 8]
        assert prepared.input_ids.numel() == meta.num_tokens[rank]
        assert plan.full_block is (replica == 0)
        assert (prepared is inputs) is (replica in (0, 2))
        if replica < 2:
            assert plan.layout.verified.tolist() == ([7, 7] if replica == 0 else [4, 7])
            plan.restore(prepared)
            assert (extra.verification_layout is None) is (replica == 0)


@pytest.mark.parametrize('capped', [False, True])
def test_mixed_vote_and_native_eager_layout_preserve_capped_requests(capped):
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.timing = DecodeTiming()
    policy.draft = np.ones(5)
    policy.target[False, 4] = np.ones(33)
    policy.native[False, 4] = 2.
    inputs = make_dummy_inputs(3, 8, True)
    inputs.is_dummy = False
    votes = torch.zeros(4, 9, dtype=torch.long)
    votes[:, 0] = torch.arange(4)
    votes[0, 1] = votes[0, 8] = 21-int(capped)
    votes[0, 2] = 3  # pure-decode choice is distinct from the mixed choice
    caps = torch.tensor([7, 7, 7-int(capped)])
    extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.full((3, 7), .8)))
    plan = PackedBatch(policy, inputs, extra, 0, 0, None, available=caps, limit=int(caps.sum()))
    meta = SimpleNamespace(global_is_decoding=False, is_decoding=torch.tensor([1, 0, 1, 1]),
                           is_dummy=torch.tensor([0, 0, 1, 1]), batch_size=torch.tensor([3, 1, 1, 1]),
                           num_tokens=torch.tensor([24, 8192, 8, 8]))
    actual = plan.resolve(inputs, meta, votes)
    assert plan.budget == 21-int(capped) and plan.full_block is (not capped)
    assert (actual is inputs) is (not capped)
    assert meta.num_tokens.tolist() == [24-int(capped), 8192, 1 if capped else 8, 1 if capped else 8]
    assert plan.layout.verified.tolist() == caps.tolist()
    assert policy.timing.previous is None
    restored = plan.restore(actual)
    assert (extra.verification_layout is None) is (not capped)
    assert restored.input_ids.shape == (1, 24)


def test_mixed_native_idle_rank_has_physical_ep_token_count():
    policy = PackedVerification(8)
    for rank in range(3):
        inputs = make_dummy_inputs(1, 8, rank != 2)
        inputs.is_dummy = rank == 1
        meta = SimpleNamespace(global_is_decoding=False, is_decoding=torch.tensor([1, 1, 0]),
                               is_dummy=torch.tensor([0, 1, 0]), batch_size=torch.ones(3, dtype=torch.long),
                               num_tokens=torch.full((3,), 8))
        votes = torch.zeros(3, 9, dtype=torch.long)
        votes[:, 0] = torch.arange(3)
        votes[0, 1] = votes[0, 8] = 7
        plan = PackedBatch(policy, inputs, SimpleNamespace(), rank, rank, None)
        actual = plan.resolve(inputs, meta, votes)
        assert plan.full_block and actual is inputs
        assert actual.input_ids.numel() == meta.num_tokens[rank] == 8


def test_decode_overhead_separates_routes_and_has_no_unmeasured_discount():
    timing = DecodeTiming()
    key = False, 16
    now = 0.
    for native, overhead in ((False, 8.), (True, 2.)):
        for _ in range(10):
            timing.update(key, 20., now, native=native)
            now += (20. + overhead) / 1000
    assert timing.overhead(key, False) == pytest.approx(8.)
    assert timing.overhead(key, True) == pytest.approx(2.)
    assert timing.route_costs(key) == pytest.approx((6., 0.))
    assert timing.overhead((True, 16), False) == 0.
    timing.previous = None
    timing.update(key, 20., now + 1000, native=True)
    assert timing.overhead(key, True) == pytest.approx(2.)
    unknown = DecodeTiming()
    for step in range(10):
        unknown.update(key, 20., step * .027)
    assert unknown.overhead(key, True) == unknown.overhead(key) == pytest.approx(7.)
    assert unknown.route_costs(key) == (0., 0.)


@pytest.mark.parametrize('shared', [0., 10., 50.])
def test_common_dp_wait_never_increases_local_pure_decode_budget(shared):
    timing = DecodeTiming()
    key = True, 8
    now = 0.
    for i in range(20):
        native = bool(i % 2)
        timing.update(key, 15., now, native=native)
        now += (15. + shared + native * 3.) / 1000
    assert timing.route_costs(key) == pytest.approx((0., 3.))
    assert timing.route_costs((False, 8)) == (0., 0.)


@pytest.mark.parametrize('common', [0., 12.])
def test_packed_costs_remove_shared_wait_and_follow_physical_buckets(common):
    timing = DecodeTiming()
    key = False, 16
    sizes = np.array(packed_token_sizes(16, 8))
    curve = sizes[np.searchsorted(sizes, np.arange(129))].astype(float)
    now = 0.
    for tokens, penalty in [(64, 1.), (80, 0.), (128, 7.)]:
        for _ in range(10):
            timing.update(key, 20., now, native=tokens == 128, tokens=tokens)
            now += (20. + common + penalty) / 1000
        if tokens == 64:
            assert timing.packed_costs(key, curve, 8) is curve
    expected = curve.copy()
    expected[57:65] += 1.
    np.testing.assert_allclose(timing.packed_costs(key, curve, 8), expected)
    assert timing.route_costs(key) == pytest.approx((0., 7.))
    assert timing.packed_costs((True, 16), curve, 8) is curve
    assert curve[64] == 64 and 128 not in timing.packed_samples[key]
    timing.previous = None
    timing.update(key, 20., now + 1000., tokens=64)
    assert len(timing.packed_samples[key][64]) == 10


def test_native_probe_uses_stale_gain_and_only_missing_route_observations():
    timing = DecodeTiming()
    key = False, 16
    expected = np.array([1., 1.9, 2.])
    args = expected, 1, 4., 25., 28.
    assert not timing.probe_native(key, *args)
    for i in range(8):
        timing.update(key, 29., i * .031, tokens=64)
    assert timing.probe_native(key, *args)
    assert not timing.probe_native((True, 16), *args)
    assert not timing.probe_native(key, expected, 1, 4., 25., 30.)
    assert timing.route_costs(key) == (0., 0.)
    for i in range(8):
        timing.update(key, 32., .248 + i * .033, native=True)
    assert not timing.probe_native(key, *args)
    assert timing.route_costs(key) == pytest.approx((1., 0.))


def test_stale_native_price_can_be_remeasured_without_charging_prefill():
    timing = DecodeTiming()
    key = False, 16
    args = key, np.array([1., 1.9, 2.]), 1, 4., 25., 28.
    for i in range(8):
        timing.update(key, 32., i * .037, native=True)
    for i in range(timing.MAX_ABSENCE):
        timing.update(key, 29., .296 + i * .031, tokens=64)
    assert timing.route_costs(key) == pytest.approx((0., 3.))
    assert not timing.probe_native(*args)
    timing.previous = None
    timing.update(key, 29., 100., tokens=64)
    assert not timing.probe_native(*args)
    timing.update(key, 29., 100.031, tokens=64)
    assert timing.route_costs(key) == (0., 0.)
    assert timing.probe_native(*args)
    assert not timing.probe_native(*args[:-1], 35.)
    for i in range(8):
        timing.update(key, 32., 100.062 + i * .033, native=True)
    assert timing.route_costs(key) == pytest.approx((1., 0.))


def test_continuous_native_replay_retires_only_matching_packed_prices():
    timing = DecodeTiming()
    key = False, 16
    peer = True, 16
    for shape in (key, peer):
        for i in range(8):
            timing.update(shape, 29., i * .031, tokens=64)
    for i in range(timing.MAX_ABSENCE + 1):
        timing.update(key, 32., 1. + i * .033, native=True)
    assert key not in timing.packed_overheads and key not in timing.packed_samples
    assert (key, False) not in timing.mode_samples
    assert timing.overhead(key, True) == pytest.approx(1.)
    assert timing.packed_overheads[peer][64] == pytest.approx(2.)


def test_native_probe_is_bounded_even_if_all_native_intervals_are_interrupted():
    timing = DecodeTiming()
    key = False, 8
    for i in range(8):
        timing.update(key, 20., i * .024)
    args = key, np.array([1., 2., 2.1]), 1, 3., 17., 19.
    assert timing.probe_native(*args)
    for _ in range(timing.MIN_SAMPLES * 2):
        timing.previous = None
        timing.update(key, 22., 1., native=True)
    assert not timing.probe_native(*args)
    assert timing.route_costs(key) == (0., 0.)


@pytest.mark.parametrize('peer_limit', [6, 7])
def test_native_probe_does_not_override_a_capped_peer(peer_limit):
    policy = PackedVerification(8)
    policy.batches = (1, 2)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.draft = np.ones(3)
    policy.target[False, 2] = np.array([1.] * 15 + [5.] * 2)
    policy.native[False, 2] = 1.5
    policy.timing = DecodeTiming()
    for i in range(8):
        policy.timing.update((False, 2), 2., i * .003, tokens=14)
    inputs = make_dummy_inputs(2, 8, True)
    inputs.is_dummy = False
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=2))
    prior = np.full((2, 7), .8)
    confidence = SimpleNamespace(budget_inputs=lambda _: (prior, np.array([7, 7])),
                                 current=torch.ones(2, 7))
    extra = SimpleNamespace(draft_confidence=confidence, draft_features=confidence.current)
    plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=torch.tensor([8, 8])))
    assert (plan.budget, plan.native_budget) == (12, 14)
    votes = torch.tensor([plan.values(), [1, peer_limit, 0, 0, 0, 0, 0, 0, 0]])
    meta = SimpleNamespace(global_is_decoding=True, is_decoding=torch.ones(2), is_dummy=torch.zeros(2),
                           batch_size=torch.tensor([2, 1]), num_tokens=torch.tensor([16, 8]))
    plan.resolve(inputs, meta, votes)
    assert plan.full_block == (peer_limit == 7)
    assert meta.num_tokens.tolist() == [16 if peer_limit == 7 else 14, peer_limit + 1]


def test_native_cost_includes_its_own_observed_launch_overhead():
    expected = np.array([1., 1.4, 1.5])
    draft, target = np.ones(2), np.array([0., 1., 2., 3.])
    assert _budget_pair(expected, 1, draft, target, 1.8, 10., 1.) == (1, 2)
    assert _budget_pair(expected, 1, draft, target, 1.8, 10., 100.) == (1, 1)


def test_alternating_routes_charge_the_preceding_execution():
    timing = DecodeTiming()
    key = False, 16
    now = 0.
    for step in range(20):
        native = bool(step % 2)
        timing.update(key, 20., now, native=native)
        now += (20. + (2. if native else 8.)) / 1000.
    assert len(timing.mode_samples[key, True]) == 9
    assert len(timing.mode_samples[key, False]) == 10
    assert timing.overhead(key, True) == pytest.approx(2.)
    assert timing.overhead(key, False) == pytest.approx(8.)
    # A capacity change still discards the interval, and an idle reset
    # cannot attach the ensuing gap to either execution mode.
    timing.update((False, 8), 10., now, native=True)
    timing.previous = None
    timing.update(key, 20., now + 1000., native=False)
    assert len(timing.mode_samples[key, True]) == 9
    assert len(timing.mode_samples[key, False]) == 10


@pytest.mark.parametrize('capacity', [1, 2, 4, 6, 8, 12, 16])
def test_execution_choice_matches_exhaustive_expected_throughput(capacity):
    rng = np.random.default_rng(721 + capacity)
    for batch in range(1, capacity + 1):
        for _ in range(100):
            expected = batch + np.r_[0., np.cumsum(np.sort(rng.random(batch*7))[::-1])]
            sizes = packed_token_sizes(capacity, 8)
            buckets = np.maximum.accumulate(rng.uniform(1., 20., len(sizes)))
            target = buckets[np.searchsorted(sizes, np.arange(capacity*8 + 1))]
            native, packed_overhead, native_overhead = rng.uniform(.1, 20., 3)
            draft = np.ones(capacity + 1)
            _, actual = _budget_pair(expected, batch, draft, target, native,
                                     packed_overhead, native_overhead)

            def rate(budget):
                physical = next(t for t in sizes if t >= batch + budget)
                packed_cost = packed_overhead + target[batch + budget]
                native_cost = native_overhead + native
                if physical == capacity*8:
                    return expected[-1] / (1. + native_cost)
                if budget == len(expected) - 1:
                    return expected[-1] / (1. + min(packed_cost, native_cost))
                return expected[budget] / (1. + packed_cost)

            assert rate(actual) >= max(map(rate, range(len(expected)))) - 1e-10


@pytest.mark.parametrize('extra_packed', [False, True])
def test_native_live_profiles_existing_graphs_with_real_occupancy(monkeypatch, extra_packed):
    policy = PackedVerification(8)
    policy.batches, policy.graphs = (1, 2, 4), (8, 16, 32)
    policy.native = {(fit, n): n + int(fit)*.1 for fit in (False, True) for n in policy.batches}
    before = policy.native.copy()
    if extra_packed:
        policy.batches = (1, 2, 3, 4)
    seen = []

    def dummy(batch, **kwargs):
        inputs = SimpleNamespace(batch=batch)
        inputs.build_dp_meta = lambda sizes: setattr(inputs, 'dp_meta', SimpleNamespace(sizes=sizes))
        return inputs

    def measure(agent, inputs, overrides):
        assert inputs.dp_meta.dp_is_decoding and inputs.dp_meta.sizes == [inputs.batch*8]*8
        seen.append((bool(overrides['kpool_all_fit']), inputs.batch))
        return inputs.batch + .5

    monkeypatch.setattr(policy, 'profile_inputs', lambda agent, inputs, overrides: inputs)
    monkeypatch.setattr(policy, '_measure_target', measure)
    agent = SimpleNamespace(inputs_strategy=SimpleNamespace(make_dummy=dummy),
                            dist_config=SimpleNamespace(dp=4, world_size=8),
                            device='cpu', model_config=SimpleNamespace(vocab_size=10), make_dummy_meta=None,
                            _decode_warmup_variants=lambda: ({'kpool_all_fit': False}, {'kpool_all_fit': True}))
    policy.warmup_native_live(agent, 4)
    assert seen == [(False, 3), (True, 3)]
    assert policy.native == before
    assert len(policy.native_live) == 8
    assert policy.native_live[False, 3] == 3.5
    assert policy.native_live[True, 4] == policy.native[True, 4]


@pytest.mark.parametrize('buckets', [(1, 2, 4, 8, 16), (1, 3, 5, 9, 16)])
def test_underfilled_native_budget_only_reuses_the_dp_agreed_capacity(buckets):
    policy = PackedVerification(8)
    policy.batches, policy.graphs = buckets, (8, 16)
    for largest in range(1, 17):
        counts = torch.tensor([largest, largest, max(1, largest-2), max(1, largest-2)])
        full = counts * 8
        meta = SimpleNamespace(global_is_decoding=True, batch_size=counts, num_tokens=full,
                               is_dummy=torch.zeros(4, dtype=torch.bool))
        capacity = next(n for n in buckets if n >= largest)
        votes = torch.zeros(4, 8, dtype=torch.long)
        votes[:, 1] = counts*7
        votes[:, 2] = counts
        votes[:, 3] = counts*7
        inputs = SimpleNamespace()
        plan = PackedBatch(policy, inputs, None, 0, 0, None)
        result = plan._select_budgets(meta, votes.numpy(), False)
        expected = [int(n)*7 if next(b for b in buckets if b >= int(n)) == capacity else int(n)
                    for n in counts]
        assert result.tolist() == expected
        # A naturally capped live request disables native counterfactuals.
        votes[1, 1] -= 1
        np.testing.assert_array_equal(plan._select_budgets(meta, votes.numpy(), False), votes[:, 2].numpy())
