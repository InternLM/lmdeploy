# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 AV policy, device layout, distributed admission, and recovery."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.compact_state import SSMStateMetadata
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.spec_decode.packed_verification import (
    AcceptanceEstimator,
    DecodeTiming,
    DraftConfidence,
    PackedBatch,
    PackedState,
    PackedVerification,
    VerificationLayout,
    _budget_pair,
    allocate_prefixes,
    capture_sizes,
    choose_budget,
    cost_table,
    packed_graph_shape,
    padded_tokens,
)
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def test_fit_against_direct_newton_solve():
    # The reference builds a full, regularized logistic-regression matrix.
    fit = AcceptanceEstimator(7, 'cpu')
    design, residual, weights = [], [], []
    rng = np.random.default_rng(42)
    for i in range(100):
        x = rng.normal(0, 1.3, (8, 7)).astype(np.float32)
        x[i % 8, i % 7] = np.nan
        verified = rng.integers(0, 8, 8)
        accepted = rng.integers(0, verified + 1)
        features = torch.from_numpy(x)
        predicted = fit.predict(features)
        assert predicted[~features.isfinite()].eq(0.).all()
        for row in range(8):
            for k in range(min(verified[row], accepted[row] + 1)):
                if not np.isfinite(x[row, k]):
                    continue
                design.append([x[row, k], *np.eye(7)[k]])
                prob = 1 / (1 + np.exp(.2 - x[row, k] * .5))
                residual.append(int(k < accepted[row]) - prob)
                weights.append(prob*(1 - prob))
        fit.step(features, predicted, torch.from_numpy(verified), torch.from_numpy(accepted))
        if i < 99:
            assert fit.slope.item() == .5
            torch.testing.assert_close(fit.bias, torch.full((7,), -.2))
    mat = np.stack(design)
    info = (mat.T * weights) @ mat + np.eye(8) * .001
    grad = mat.T @ residual
    delta = np.linalg.solve(info, grad)[0] * len(mat) / (len(mat) + 50.)
    delta = np.clip(delta, -.025, .025)
    if delta < -.5:
        delta = 0.
    counts = mat[:, 1:].sum(0)
    bias = (grad[1:] - info[1:, 0]*delta) / info.diagonal()[1:] * counts / (counts + 50.)
    limit = 2. - abs(delta)*40.
    bias = np.clip(bias, -limit, limit)
    assert fit.slope.item() == pytest.approx(.5 + delta, abs=2e-6)
    np.testing.assert_allclose(fit.bias, bias - .2, atol=2e-6)
    assert not fit.stats.any() and fit.steps == 0


def test_observe_only_graded_positions():
    fit = AcceptanceEstimator(4, 'cpu')
    x = torch.zeros(4, 4)
    x[1, 0] = float('nan')
    fit.step(x, fit.predict(x), torch.tensor([4, 4, 2, 0]), torch.tensor([0, 1, 2, 0]))
    assert fit.stats[-1].tolist() == [2, 2, 0, 0]
    assert fit.stats.isfinite().all()
    fit.stats[3].fill_(-1e5)
    fit._refit()
    assert fit.slope.item() == pytest.approx(.475)
    fit.stats[3].fill_(float('inf'))
    fit._refit()
    assert fit.slope.item() == pytest.approx(.475) and fit.bias.isfinite().all()


@pytest.mark.parametrize('label', [0, 1])
def test_saturated_fit_has_vllm_bounded_logit_steps(label):
    fit = AcceptanceEstimator(7, 'cpu')
    fit.bias.fill_(-100. if label else 100.)
    features = torch.linspace(-40., 40., 35).view(5, 7)
    before = features * fit.slope + fit.bias
    slope = fit.slope.clone()
    for _ in range(100):
        fit.step(features, fit.predict(features), torch.full((5,), 7), torch.full((5,), 7*label))
    after = features * fit.slope + fit.bias
    assert (after-before).abs().max() <= 2.00001
    assert abs(fit.slope.item()-slope.item()) <= .025001
    assert fit.slope >= 0 and fit.bias.isfinite().all() and not fit.stats.any()


def test_eager_only_costs_interpolate_between_measurements():
    costs = cost_table({128: 1., 160: 2.}, 164, graph_limit=0)
    assert costs[129] == pytest.approx(1.03125)
    np.testing.assert_allclose(costs[[0, 127, 128, 144, 160, 164]], [1., 1., 1., 1.5, 2., 2.125])
    # The first extra token is profitable without graph padding.
    available = np.zeros(128, dtype=np.int64)
    available[0] = 1
    assert choose_budget(np.ones((128, 1)), available, np.full(129, 4.), costs) == 1
    assert cost_table({1: 0.}, 3, graph_limit=0, minimum=0.).tolist() == [0.] * 4


def test_cost_table_graph_buckets_and_eager_tail():
    table = cost_table({2: 2., 4: 1., 8: 4., 12: 7., 16: 9.}, 18, 8)
    np.testing.assert_equal(table, [2]*5 + [4]*4 + [7]*4 + [7.5, 8., 8.5, 9., 9.5, 10.])
    assert cost_table({1: 0.}, 4, 1).min() == 1e-6
    with pytest.raises(ValueError):
        cost_table({}, 8, 8)


@pytest.mark.parametrize('buckets', [[1, 2, 4, 8, 16], [3, 5, 7, 11]])
def test_capture_state_capacity_and_refill(buckets):
    shapes = set()
    for batch in range(1, max(buckets)+1):
        for n in range(batch, batch*8 + 1):
            capacity, padded = packed_graph_shape(buckets, batch, n, 8)
            assert capacity == min(b for b in buckets if b >= batch)
            assert n <= padded <= capacity*8 and padded - n < capacity
            # DP refill up to the shared graph (or the actual available
            # drafts) must select the same graph on every rank.
            assert packed_graph_shape(buckets, batch, min(batch*8, padded), 8) == (capacity, padded)
            shapes.add((capacity, padded))
    reference = (4, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128)
    for b in buckets:
        expected = ({n for n in reference if b <= n <= b*8} if b in (4, 8, 16)
                    else set(range(b, b*8+1, b)))
        assert {t for cap, t in shapes if cap == b} == expected
    with pytest.raises(ValueError):
        packed_graph_shape(buckets, 1, 9, 8)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_packed_graph_block_table_reuse_and_refill(monkeypatch, device):
    from contextlib import nullcontext

    from lmdeploy.pytorch.backends.cuda.graph_runner import full_graph, runner
    from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig
    from lmdeploy.pytorch.models.utils import cudagraph
    from lmdeploy.pytorch.strategies.ar_spec.cudagraph import ARSpecCudagraphStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    if device == 'cpu':
        monkeypatch.setattr(torch.cuda, 'graph_pool_handle', lambda: None)
        monkeypatch.setattr('lmdeploy.pytorch.kernels.cuda.compact_state.stage_compact_state_ids', lambda *a: None)
    monkeypatch.setattr(full_graph, 'fake_capture', device == 'cpu')

    class Model(cudagraph.CudaGraphMixin):
        def get_cudagraph_extra_key(self, kpool_all_fit=False, **kwargs):
            return (kpool_all_fit,)

        def __call__(self, attn_metadata, **kwargs):
            return attn_metadata.block_offsets[:, 0].clone()[None]

    ctx = SimpleNamespace(dp_meta=None, is_decoding=True, global_is_decoding=lambda: True,
                          enable_microbatch=False, local_adapter_ids=None)
    factory = SimpleNamespace(build_cudagraph_strategy=lambda: ARSpecCudagraphStrategy(3, 'dflash'))
    model = Model()
    model.ctx_mgr = SimpleNamespace(build_ctx=SimpleNamespace(strategy_factory=factory),
                                    current_context=lambda: ctx, backend_step_meta_plan=None)
    for module in (runner, cudagraph):
        monkeypatch.setattr(module, 'get_step_ctx_manager', lambda: model.ctx_mgr)
    config = ModelConfig(4, 1, 1, 1, 0, [1], 4, states_shapes=[((1,), torch.float32)])
    config.block_size = 64
    graphs = runner.CUDAGraphRunner(model, config, CacheConfig(4, 64, 0, 8),
                                    BackendConfig(eager_mode=False), torch.device(device))

    def run(lengths, all_fit, value):
        dummy = MakeDummyMeta(use_ssm=True, compact_bank_width=5)
        inputs = make_dummy_inputs(len(lengths), 4, True, device=device, meta=dummy)
        ctx.ssm_state_meta = inputs.ssm_state_meta
        ctx.packed_q_lengths = torch.tensor(lengths, device=device)
        n = sum(lengths)
        ctx.packed_graph_shape = packed_graph_shape((1, 2, 4), len(lengths), n, 4)
        ids = torch.zeros((1, n), dtype=torch.long, device=device)
        attn = SimpleNamespace(q_start_loc=torch.arange(n, device=device), q_seqlens=ids[0] + 1,
                               kv_seqlens=ids[0] + 1, block_offsets=ids.T.int() + value)
        result = graphs(input_ids=ids, position_ids=ids, attn_metadata=attn, past_key_values=[],
                        inputs_embeds=None, state_ids=inputs.state_offsets, kpool_all_fit=all_fit)
        assert result['hidden_states'].tolist() == [[value] * n]
        assert ctx.block_offsets[n:].eq(0).all() and ctx.block_offsets[:, 1:].eq(0).all()
        return ctx.block_offsets

    with torch.cuda.stream(torch.cuda.Stream()) if device == 'cuda' else nullcontext():
        small = run([1], False, 1)
        large = run([4, 4, 4, 4], True, 2)
        padded = run([2, 1, 2], False, 3)
        other = run([2, 1, 2], True, 4)
        assert run([2, 1, 2], False, 5).data_ptr() == padded.data_ptr()
        assert [b.shape for b in (small, large, padded)] == [(1, 8), (16, 8), (8, 8)]
        assert len(graphs._full_graph_runners) == 4
        assert small.data_ptr() == large.data_ptr() == padded.data_ptr() == other.data_ptr()
        assert large.untyped_storage().nbytes() == 16 * 8 * 4
        graphs.reset()
        assert run([1], False, 6).data_ptr() != small.data_ptr()


def test_same_attention_capacity_different_state_sizes():
    buckets = (1, 2, 4, 8, 16)
    assert packed_graph_shape(buckets, 1, 8, 8) == (1, 8)
    assert packed_graph_shape(buckets, 4, 8, 8) == (4, 8)
    assert packed_graph_shape(buckets, 3, 18, 8) == (4, 20)
    assert packed_graph_shape(buckets, 4, 28, 8) == (4, 28)
    assert packed_graph_shape(buckets, 16, 85, 8) == (16, 96)


@pytest.mark.parametrize('batch', [1, 3, 8, 32])
def test_budget_and_current_prefixes(batch):
    rng = np.random.default_rng(2026)
    for _ in range(32):
        current, stale = rng.choice([0., .25, .5, .75, 1.], (2, batch, 7)).astype(np.float32)
        cap = rng.integers(0, 8, batch)
        draft = .2 + np.arange(batch + 1) * .1
        verify = .3 + np.arange(batch * 8 + 1) * .3
        def ranked(prob):
            return sorted([(-np.prod(prob[i, :k+1]), i, k) for i, n in enumerate(cap)
                           for k in range(n)])
        scores = ranked(stale)
        gain = [batch]
        for score, _, _ in scores:
            gain.append(gain[-1] - score)
        expected = max(range(len(gain)), key=lambda j: gain[j] / (draft[batch] + verify[batch + j]))
        assert choose_budget(stale, cap, draft, verify) == expected
        for budget in [0, expected, int(cap.sum()), int(cap.sum() // 2)]:
            counts = np.bincount([i for _, i, _ in ranked(current)[:budget]], minlength=batch)
            actual = allocate_prefixes(torch.from_numpy(current), torch.from_numpy(cap), budget)
            np.testing.assert_equal(actual.numpy(), counts)


def test_confidence_history_and_merged_request_order():
    def make(prob, remaining, step, last=None):
        p = torch.tensor(prob)[:, None].repeat(1, 7)
        conf = DraftConfidence.publish(p, torch.tensor(remaining), step, last)
        return ARSpecExtraInputs(output_draft_token_ids=torch.zeros_like(p).long(),
                                 num_rejected_tokens=torch.zeros(len(prob), dtype=torch.long),
                                 draft_confidence=conf)
    first = make([.2, .1], [99, 18], 0)
    old = make([.4, .3], [5, 0], 1, first.draft_confidence)
    new = make([.7], [10], 2)
    actual = old.merge(new).select_rows(torch.tensor([2, 1, 0]), [2, 1, 0]).draft_confidence
    stale, limit = actual.budget_inputs(3)
    np.testing.assert_allclose(stale[:, 0], [1., .1, .2])
    np.testing.assert_equal(limit, [7, 0, 4])
    np.testing.assert_allclose(actual.current[:, 0], [.7, .3, .4])
    np.testing.assert_allclose(old.draft_confidence.budget_inputs(2)[0][:, 0], [.2, .1])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_first_budget_is_independent_of_first_draft(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    policy = PackedVerification(8)
    policy.estimator = AcceptanceEstimator(7, device)
    plan = PackedBatch(policy, SimpleNamespace(is_dummy=False, is_chunk=False), None, 0, 0, None)
    stop = SimpleNamespace(num_appendable_ids=torch.tensor([1, 5, 80], device=device))
    extra = SimpleNamespace(draft_features=torch.randn(3, 7, device=device))
    plan.complete(extra, None, stop)
    snapshot = extra.draft_confidence
    stale, caps = snapshot.budget_inputs(policy.step)
    np.testing.assert_array_equal(stale, np.ones((3, 7)))
    np.testing.assert_array_equal(caps, [0, 4, 7])
    torch.testing.assert_close(snapshot.current, policy.estimator.predict(extra.draft_features))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_staged_budget_reuses_prior_but_keeps_fresh_limits(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    policy = PackedVerification(8)
    policy.estimator = AcceptanceEstimator(7, device)
    policy.step = 2
    prior = torch.tensor([.9, .2, .7], device=device)[:, None].repeat(1, 7)
    caps = torch.full((3,), 7, device=device)
    extra = SimpleNamespace(draft_features=torch.zeros_like(prior),
                            draft_confidence=DraftConfidence.publish(prior, caps + 1, 1))
    plan = PackedBatch(policy, SimpleNamespace(is_dummy=False, is_chunk=False), extra, 0, 0, None,
                       available=caps, layout=VerificationLayout.build(caps, 8, 24))
    remaining = torch.tensor([3, 0, 23], device=device)
    stop = SimpleNamespace(num_appendable_ids=remaining)
    updated = SimpleNamespace(draft_features=torch.ones_like(prior), num_rejected_tokens=caps - 2)
    output = SimpleNamespace(stopped=remaining == 0, stop_pos=torch.tensor([-1, 1, -1], device=device))
    plan.complete(updated, output, stop)
    confidence = updated.draft_confidence
    stale, available = confidence.budget_inputs(3)
    np.testing.assert_equal(stale, prior.cpu().numpy())
    np.testing.assert_equal(available, [2, 0, 7])
    # An intervening prefill must not expose an unverified proposal's path
    # to the total-budget decision. Reordering retains the stale snapshot.
    selected = confidence.select(torch.tensor([2, 0], device=device), [2, 0])
    stale, available = selected.budget_inputs(4)
    np.testing.assert_equal(stale, prior[[2, 0]].cpu().numpy())
    np.testing.assert_equal(available, [7, 2])
    np.testing.assert_equal(confidence.budget_inputs(3)[0], prior.cpu().numpy())


@pytest.mark.parametrize('lengths', [[7, 5, 3], [0, 0, 0], [7, 7, 7], [0, 7, 3], [0]])
def test_token_axis_and_state_banks(lengths):
    n = len(lengths)
    history = 62 + torch.arange(n) * 5
    x = make_dummy_inputs(n, 8, True)
    x.history_lengths = history
    x.input_ids = torch.arange(8*n).view(1, -1)
    x.block_offsets = torch.arange(n * 3).view(n, -1) + 1
    tokens = n + sum(lengths)
    layout = VerificationLayout.build(torch.tensor(lengths), 8, tokens)
    if lengths == [7, 5, 3]:
        assert layout.offsets.tolist() == [0, 8, 14, 18]
    packed = layout.pack(x)
    assert packed.input_ids.shape == (1, tokens)
    assert packed.seq_length.tolist() == [1] * tokens
    assert packed.packed_q_lengths.tolist() == [1 + v for v in lengths]
    assert packed.input_ids.flatten().tolist() == [i*8+j for i, v in enumerate(lengths) for j in range(v+1)]
    assert packed.target_position_ids.flatten().tolist() == [
        int(history[i])+j for i, v in enumerate(lengths) for j in range(v+1)]
    size = padded_tokens(capture_sizes([1, 2, 4, 8], 8), tokens)
    tail = size - tokens
    padded = torch.cat([packed.packed_q_lengths, torch.zeros(2, dtype=torch.long)])
    attention = SimpleNamespace(kv_seqlens=torch.nn.functional.pad(packed.history_lengths + 1, (0, tail)),
                                block_offsets=torch.nn.functional.pad(packed.block_offsets, (0, 0, 0, tail)))
    bank = torch.arange(1, (n + 2)*8+1).view(-1, 8)
    state = SSMStateMetadata(bank, torch.zeros(n+2, dtype=torch.long), bank)
    groups, masked = PackedState.build(size, padded, attention, state)
    assert groups.kv_lengths.tolist() == (history + torch.tensor(lengths) + 1).tolist() + [0, 0]
    assert groups.blocks[:n].tolist() == x.block_offsets.tolist()
    assert groups.expand[groups.compact[:tokens]].tolist() == list(range(tokens))
    assert masked.output_state_ids.gt(0).sum(-1).tolist() == padded.tolist()
    assert state.output_state_ids.gt(0).all()
    assert (groups.offsets[1:] - groups.offsets[:-1]).tolist() == padded.tolist()


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA required'))])
def test_single_request_graph_keeps_packed_time_axis(device):
    bank = torch.arange(1, 9, device=device).view(1, 8)
    state = SSMStateMetadata(bank, bank[:, 0], bank)
    for tokens in range(1, 9):
        attention = SimpleNamespace(kv_seqlens=torch.arange(101, 101 + tokens, device=device),
                                    block_offsets=torch.arange(tokens, device=device)[:, None])
        key = torch.randn(tokens, 8, device=device)
        for length in range(tokens + 1):
            lengths = bank.new_tensor([length])
            groups, masked = PackedState.build(tokens, lengths, attention, state)
            assert groups.expand is groups.compact is None
            assert masked.state_ids is state.state_ids
            assert masked.output_state_ids.tolist() == [list(range(1, length+1)) + [-1]*(tokens-length)]
            assert groups.kv_lengths.item() == (100 + length if length else 0)
            assert all(t is key for t in groups.kpool_inputs(key, key)[:2])
    assert state.output_state_ids.tolist() == [list(range(1, 9))]


@pytest.mark.parametrize('kv,cap,native_ms,expected', [
    (128, 7, .5, 14),   # All replicas can use the fast native graph.
    (128, 6, .5, 12),   # A capped peer rules out the cheap native graph.
    (129, 7, .5, 0),    # The longest context selects the normal KPool path.
    (128, 7, 10., 12),  # A slower native graph can lose to a shorter prefix.
])
def test_dp_native_budget_global_admission(kv, cap, native_ms, expected):
    policy = PackedVerification(8)
    policy.batches = (1, 2)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 128
    policy.draft = np.ones(3)
    policy.target[True, 2] = np.array([1.]*15 + [10.]*2)
    policy.target[False, 2] = np.array([1.]*3 + [20.]*14)
    policy.native = {(True, 2): native_ms, (False, 2): 20.}
    policy.mixed_draft = policy.draft
    policy.mixed_native = np.full(3, 20.)
    policy.mixed_target[2] = policy.target[False, 2]
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=2))
    inputs = make_dummy_inputs(2, 8, True)
    inputs.is_dummy = False
    stop = SimpleNamespace(num_appendable_ids=torch.tensor([8, 8]))
    features = torch.ones(2, 7)
    extra = SimpleNamespace(draft_features=features,
                            draft_confidence=DraftConfidence.publish(features, stop.num_appendable_ids, 0))
    plan = policy.prepare(agent, inputs, extra, stop)
    votes = torch.tensor([plan.values(), [1, cap] + [0] * (len(plan.values()) - 2)])
    meta = SimpleNamespace(is_dummy=torch.zeros(2, dtype=torch.bool), max_kv_seqlen=torch.tensor([1, kv]),
                           is_decoding=torch.ones(2), global_is_decoding=True, batch_size=torch.tensor([2, 1]),
                           num_tokens=torch.tensor([16, 8]))
    result = plan.resolve(inputs, meta, votes)
    assert plan.budget == expected
    assert result.input_ids.numel() == 2 + expected
    assert plan.full_block == (expected == 14 and cap == 7)


@pytest.mark.parametrize('spike', [0, 1, 2])
def test_target_warmup_isolates_transient_cost_spikes(monkeypatch, spike):
    from unittest.mock import Mock

    from lmdeploy.pytorch.spec_decode import packed_verification as module

    # One timing window stalls. A single window would make all larger
    # graph buckets inherit that inflated cost.
    samples = [10., 11., 12.]
    samples[spike] = 100.
    samples = iter(samples)

    def measure(forward):
        for _ in range(5):
            forward()
        return next(samples)

    monkeypatch.setattr(module, 'median_latency', measure)
    hidden = torch.empty(1)
    agent = SimpleNamespace(_forward_impl=Mock(return_value={'hidden_states': hidden}),
                            spec_agent=SimpleNamespace(update_main_model_outputs=Mock(return_value=(hidden, {}))),
                            get_logits=Mock(return_value=hidden))
    inputs = object()
    cost = PackedVerification._measure_target(agent, inputs, {'kpool_all_fit': False})
    assert cost == (12. if spike < 2 else 11.)
    assert agent.get_logits.call_count == 16
    agent.get_logits.assert_called_with(hidden)
    assert agent.spec_agent.update_main_model_outputs.call_count == 16
    assert agent._forward_impl.call_count == 16
    agent._forward_impl.assert_called_with(inputs, decode_warmup_kwargs={'kpool_all_fit': False})


def test_av_decode_overhead_is_local_to_consecutive_matching_graphs():
    timing = DecodeTiming()
    key = False, 16
    for i in range(7):
        timing.update(key, 20., i * .025)
    assert timing.overhead(key) == 0.
    timing.update(key, 20., .175)
    assert timing.overhead(key) == pytest.approx(5.)
    timing.update(key, 20., 20.)  # an isolated long stall
    assert timing.overhead(key) == pytest.approx(5.)
    timing.update((True, 16), 10., 21.)
    timing.update((False, 8), 10., 22.)
    assert timing.overhead((True, 16)) == timing.overhead((False, 8)) == 0.
    assert len(timing.samples[key]) == 8
    for i in range(40):
        timing.update(key, 20., 50. + i * .015)
    assert len(timing.samples[key]) == 31
    assert timing.overhead(key) == 0.


def test_av_overhead_changes_break_even_not_gain():
    draft = np.ones(2)
    verify = np.array([1., 1., 2.])
    expected = np.array([1., 1.3])
    assert _budget_pair(expected, 1, draft, verify, 2.) == (0, 0)
    assert _budget_pair(expected, 1, draft, verify, 2., 5.) == (1, 1)
    assert _budget_pair(np.ones(2), 1, draft, verify, 2., 5.) == (0, 0)


@pytest.mark.parametrize('native_ms,expected', [(1., 105), (10., 97)])
def test_native_budget_non_power_of_two(native_ms, expected):
    # Fifteen requests fit in a 16-row graph. Its 112-token bucket still
    # holds 97 drafts. Price the final packed bucket separately.
    gains = np.arange(15, 121)
    curve = np.ones(129)
    assert _budget_pair(gains, 15, np.ones(17), curve, native_ms) == (105, 105)
    curve[113:] = 4.
    assert _budget_pair(gains, 15, np.ones(17), curve, native_ms) == (97, expected)


def test_full_capped_admission_skips_device_sort(monkeypatch):
    def unexpected(*args):
        raise AssertionError('All admissible positions are known')

    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.packed_verification.allocate_prefixes', unexpected)
    inputs = make_dummy_inputs(3, 8, True)
    caps = torch.tensor([0, 2, 7])
    plan = PackedBatch(PackedVerification(8), inputs, None, 0, 0, None, budget=9, limit=9, available=caps)
    assert plan.pack(inputs).packed_q_lengths.tolist() == [1, 3, 8]


def _packed_votes(*owners):
    """One leader per TP pair, with identical costs for both KPool variants."""
    votes = []
    for rank, (budget, limit) in enumerate(owners):
        votes.extend([[2*rank, limit, budget, budget, 0, budget, budget, budget],
                      [2*rank, 0, 0, 0, 0, 0, 0, 0]])
    return torch.tensor(votes)


@pytest.mark.parametrize('mixed,eager', [(False, False), (True, False), (False, True)])
def test_dp4_tp2_ep8_one_gather_refills_only_full_graphs(mixed, eager):
    policy = PackedVerification(8)
    if not eager:
        policy.batches = [1, 2, 4]
        policy.graphs = capture_sizes(policy.batches, 8)
    inputs = make_dummy_inputs(3, 8, True)
    inputs.is_dummy = False
    extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.tensor([[.9]*7, [.8]*7, [.5]*7])))
    plan = PackedBatch(policy, inputs, extra, 2, 2, None, available=torch.tensor([7, 5, 3]))
    policy.mixed_draft = np.ones(4)
    assert len(plan.values()) == 8
    votes = _packed_votes((9, 14), (4, 15), (0, 0), (1, 7))
    meta = SimpleNamespace(is_dummy=torch.zeros(8, dtype=torch.bool),
                           is_decoding=torch.tensor([1]*6 + [int(not mixed)]*2),
                           batch_size=torch.tensor([2, 2, 3, 3, 1, 1, 1, 1]),
                           global_is_decoding=not mixed, num_tokens=torch.tensor([16]*6 + [21]*2))
    packed = plan.resolve(inputs, meta, votes)
    refill = not mixed and not eager
    assert packed.input_ids.numel() == (12 if refill else 7)
    assert meta.num_tokens.tolist() == ([12]*4+[1, 1, 8, 8] if refill else
                                        [11, 11, 7, 7, 1, 1] + [21 if mixed else 2]*2)
    assert meta.draft_num_tokens.tolist()[:4] == [16, 16, 24, 24]
    assert plan.layout.verified.sum() == plan.budget
    assert plan.restore(packed).input_ids.shape == (1, 24)


def test_recovery_uses_target_bonus_at_admission_boundary():
    # First row accepts all V, then rejects the excluded draft. The random
    # recovered value at V must never replace the independent target bonus.
    result = (torch.tensor([[1, 2, 8, -1], [5, -1, -1, -1], [6, 2, 3, 4]]),
              torch.tensor([1, 3, 0]), torch.tensor([8, 5, 4]))
    output, rejected, last = RejectionSampler._truncate(result, torch.tensor([2, 3, 0]), torch.tensor([9, 2, 4]))
    assert output.tolist() == [[1, 2, 9, -1], [5, -1, -1, -1], [4, -1, -1, -1]]
    assert rejected.tolist() == [1, 3, 3]
    assert last.tolist() == [9, 5, 4]


@pytest.mark.parametrize('batch,limit,native', [(4, 14, True), (4, 13, False), (3, 14, False)])
def test_full_block_requires_global_admission_and_same_capacity(batch, limit, native):
    # The last two replicas are idle. A capped live prefix keeps all ranks packed.
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    counts = torch.tensor([batch, batch, 2, 2, 1, 1, 1, 1])
    idle = torch.arange(8) >= 4
    votes = _packed_votes((7*batch, 7*batch), (8, limit), (0, 0), (0, 0))
    votes[0, 4] = int(batch == 4)  # Only the full bucket prefers native.
    for rank in (0, 2, 4, 6):
        n = int(counts[rank])
        meta = SimpleNamespace(global_is_decoding=True, is_decoding=torch.ones_like(idle), is_dummy=idle,
                               batch_size=counts, num_tokens=counts*8)
        inputs = make_dummy_inputs(n, 8, True)
        inputs.is_dummy = bool(idle[rank])
        caps = torch.full((n,), 7)
        if rank == 2:
            caps[-1] = limit - 7
        extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.full((n, 7), .8)))
        plan = PackedBatch(policy, inputs, extra, rank, rank, None, available=caps)
        actual = plan.resolve(inputs, meta, votes)
        assert plan.full_block is native and (actual is inputs) == native
        assert actual.input_ids.numel() == meta.num_tokens[rank]
        assert plan.budget == (0 if idle[rank] else int(caps.sum()))
        restored = plan.restore(actual)
        assert (extra.verification_layout is None) == native
        assert restored.input_ids.shape == (1, n*8)


@pytest.mark.parametrize('fit', [True, False])
@pytest.mark.parametrize('cap,expected', [(84, True), (83, False)])
def test_underfilled_native_graph_requires_full_admission(fit, cap, expected):
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4, 8, 16)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 128
    counts = torch.tensor([14, 14, 12, 12, 4, 4, 1, 1])
    votes = _packed_votes((98, 98), (cap, cap), (28, 28), (7, 7))
    # Use the actual KPool mode. The other mode would select a smaller graph.
    votes[0, 2 + int(not fit)] = 0
    votes[0, 4] = 1 << int(fit)
    for rank in (0, 2, 4, 6):
        n = int(counts[rank])
        inputs = make_dummy_inputs(n, 8, True)
        inputs.is_dummy = False
        limits = torch.full((n,), 7)
        if rank == 2:
            limits[-1] = cap - 77
        meta = SimpleNamespace(global_is_decoding=True, is_decoding=torch.ones(8, dtype=torch.bool),
                               is_dummy=torch.zeros(8, dtype=torch.bool),
                               max_kv_seqlen=torch.full((8,), 128 if fit else 129),
                               batch_size=counts, num_tokens=counts*8)
        extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.full((n, 7), .8)))
        plan = PackedBatch(policy, inputs, extra, rank, rank, None, available=limits)
        actual = plan.resolve(inputs, meta, votes)
        assert plan.full_block == expected
        assert (actual is inputs) == expected
        assert actual.input_ids.numel() == meta.num_tokens[rank]
        assert plan.layout.verified.tolist() == limits.tolist()


@pytest.mark.parametrize('verified', [None, 0, 2])
def test_engine_reports_full_proposal_and_optional_verified_prefix(verified):
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    from lmdeploy.pytorch.messages import MessageStatus

    loop = EngineLoop.__new__(EngineLoop)
    loop.seq_strategy = SimpleNamespace(update_running=lambda **kwargs: None)
    loop.scheduler = SimpleNamespace(cache_routed_experts=lambda running: None)
    loop.config = SimpleNamespace(num_speculative_tokens=7, enable_metrics=True)
    response = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=None)
    msg = SimpleNamespace(session_id=1, status=MessageStatus.RUNNING, num_token_ids=8, generated_ids=[1],
                          resp=response, resp_cache=False, sampling_param=SimpleNamespace(num_logprobs=0),
                          cached_tokens=0, remote_prefill_cached_tokens=None, prefill_trace=None, engine_events=[],
                          routed_experts=None, return_ce_loss=False, return_logits=False)
    tokens = torch.full((1, 8), -1)
    accepted = 2 if verified is None else verified
    tokens[:, :accepted + 1] = 1
    output = BatchedOutputs(next_token_ids=tokens, stopped=torch.tensor([False]),
                            verified_lengths=None if verified is None else torch.tensor([verified]))
    info = loop._make_infer_outputs(output, [msg], None, None)[1].req_metrics.spec_info
    assert info['num_draft_tokens'] == 7 and info['num_accepted_tokens'] == accepted
    assert info.get('num_verified_tokens') == verified


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('native_ms,native', [(.5, True), (3., False)])
def test_local_underfilled_replay_follows_owner_cost_vote(monkeypatch, tp, native_ms, native):
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.draft = np.ones(5)
    policy.target[False, 4] = np.ones(33)
    if native:
        # Without the native price the best packed graph stops at 20 tokens.
        policy.target[False, 4][21:] = 4.
    policy.native_live[False, 3] = native_ms
    inputs = make_dummy_inputs(3, 8, True)
    inputs.is_dummy = False
    stop = SimpleNamespace(num_appendable_ids=torch.full((3,), 8))
    scores = torch.ones(3, 7)
    extra = SimpleNamespace(draft_features=scores, draft_confidence=DraftConfidence.publish(
        scores, stop.num_appendable_ids, 0))
    group = SimpleNamespace(cpu_group=object())
    messages = []

    def broadcast(tensor, src, group):
        assert src == 0 and group is agent.dist_ctx.attn_tp_group.cpu_group
        if agent.rank == 0:
            messages.append(tensor.clone())
        else:
            tensor.copy_(messages.pop())

    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    for rank in range(tp):
        agent = SimpleNamespace(rank=rank, need_output=rank == 0, dist_config=SimpleNamespace(attn_tp=tp, dp=1),
                                dist_ctx=SimpleNamespace(attn_tp_group=group))
        plan = policy.prepare(agent, inputs, extra if rank == 0 else None, stop)
        result = plan.pack(inputs, local=True)
        assert plan.budget == 21
        assert plan.full_block is native and (result is inputs) == native
        assert plan.layout.verified.tolist() == [7, 7, 7]
    assert not messages


@pytest.mark.parametrize('batch,native', [(1, True), (3, False), (4, True), (4, False)])
def test_local_full_block_preserves_feedback(batch, native):
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.estimator = AcceptanceEstimator(7, 'cpu')
    inputs = make_dummy_inputs(batch, 8, True)
    inputs.is_dummy = False
    caps = torch.full((batch,), 7)
    features = torch.zeros(batch, 7)
    confidence = DraftConfidence.publish(policy.estimator.predict(features), caps + 1, 0)
    extra = SimpleNamespace(draft_features=features, draft_confidence=confidence)
    capacity = next(n for n in policy.batches if n >= batch)
    policy.draft = np.ones(5)
    policy.target[False, capacity] = np.ones(8 * capacity + 1)
    policy.native_live[False, batch] = .5 if native else 2.
    owner = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=1))
    plan = policy.prepare(owner, inputs, extra, SimpleNamespace(num_appendable_ids=caps + 1))
    prepared = plan.pack(inputs, local=True)
    assert plan.full_block is native
    plan.restore(prepared)
    output = SimpleNamespace(stopped=caps < 0, stop_pos=caps)
    updated = SimpleNamespace(draft_features=features, num_rejected_tokens=caps - 2)
    plan.complete(updated, output, SimpleNamespace(num_appendable_ids=caps))
    assert output.verified_lengths.tolist() == [7]*batch
    assert policy.estimator.stats[-1].tolist() == [batch]*3 + [0]*4


@pytest.mark.parametrize('budget', [0, 5])
def test_context_reuses_current_packed_tokens(budget, monkeypatch):
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash

    proposer = DFlash(SimpleNamespace(mask_token_id=99, target_layer_ids=(1,),
                                      num_speculative_tokens=7, model_config=None), device='cpu')
    policy = PackedVerification(8)
    inputs = make_dummy_inputs(2, 8, True)
    inputs.input_ids = torch.arange(16)[None]
    caps = torch.tensor([4, 1])
    extra = SimpleNamespace(num_rejected_tokens=7 - caps, target_hidden_states=torch.zeros(2 + budget, 4))
    plan = PackedBatch(policy, inputs, extra, 0, 0, None, budget=budget, limit=5, available=caps)
    packed = plan.pack(inputs)
    original = plan.restore(packed)
    assert plan.layout.context_ids is None and plan.layout.context_lengths is None

    def no_repack(*args):
        raise AssertionError('This target query is already packed')

    monkeypatch.setattr(VerificationLayout, 'pack_tokens', no_repack)
    ctx, _, _, _ = proposer._prepare_context_materialization(original, extra)
    assert ctx.input_ids is packed.input_ids
    assert ctx.seq_length is packed.packed_q_lengths


@pytest.mark.parametrize('batch,budget', [(1, 0), (1, 5), (3, 0), (3, 21)])
def test_tp_static_layout_reuses_indices_only(batch, budget, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('Unambiguous admission should not broadcast device lengths.')
    monkeypatch.setattr(torch.distributed, 'broadcast', unexpected)
    policy = PackedVerification(8)
    inputs = make_dummy_inputs(batch, 8, True)
    inputs.is_dummy = False
    inputs.input_ids = torch.arange(batch * 8)[None]
    inputs.target_position_ids = inputs.input_ids + 42
    assert policy.static_layout(torch.ones(2, dtype=torch.long), 5) is None
    layouts = []
    for rank in (0, 1):
        plan = PackedBatch(policy, inputs, None, rank, 0, object(), budget)
        packed = plan.pack(inputs)
        layouts.append(plan.layout)
        assert plan.layout.verified.tolist() == [budget // batch] * batch
        expected = inputs.input_ids.view(batch, 8)[:, :1 + budget // batch].reshape(1, -1)
        assert torch.equal(packed.input_ids, expected)
        assert torch.equal(packed.target_position_ids, expected + 42)
        if budget == batch * 7 or batch == 1:
            assert packed.input_ids.data_ptr() == inputs.input_ids.data_ptr()
        inputs.input_ids = inputs.input_ids + 100
        inputs.target_position_ids = inputs.input_ids + 42
    assert layouts[0] is layouts[1]


@pytest.mark.parametrize('batch', [1, 4])
@pytest.mark.parametrize('policy', ['greedy', 'sampling', 'mixed'])
def test_zero_verification_uses_one_direct_target_decision(batch, policy, monkeypatch):
    layout = VerificationLayout.build(torch.zeros(batch, dtype=torch.long), 8, batch)
    assert layout.anchors_only
    inputs = make_dummy_inputs(batch, 8, True)
    inputs.input_ids = torch.arange(8 * batch)[None]
    inputs.history_lengths = torch.arange(batch, dtype=torch.int32) + 42
    inputs.target_position_ids = None
    packed = layout.pack(inputs)
    assert torch.equal(packed.input_ids, inputs.input_ids[:, ::8])
    assert torch.equal(packed.target_position_ids, inputs.history_lengths[None])
    assert packed.history_lengths.dtype == torch.long
    assert packed.block_offsets.data_ptr() == inputs.block_offsets.data_ptr()
    assert torch.equal(packed.packed_q_lengths, torch.ones(batch))
    drafts = torch.arange(7 * batch).view(batch, 7)
    cfg = SamplingInputs(batch_size=batch, max_top_k=1 if policy == 'greedy' else 0,
                         has_greedy=policy == 'mixed',
                         top_k=torch.arange(batch) % 2 if policy == 'mixed' else None,
                         random_seeds=torch.arange(batch) + 9, random_offsets=torch.arange(batch) + 24)
    assert _expand_sampling_inputs(cfg, 8, layout) is cfg
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    logits = torch.ones(batch, 29)
    if policy == 'greedy':
        expected = logits.argmax(-1)
        result = sampler(logits, drafts, cfg, layout=layout)
    else:
        expected = torch.arange(batch) + 5

        def sample(proc, values):
            assert proc.sampling_inputs is cfg
            assert torch.equal(values, logits)
            return expected

        monkeypatch.setattr(FusedLogitsProcessor, 'sampling', sample)
        result = sampler(logits, drafts, cfg, layout=layout, request_inputs=cfg)
    output, rejected, last = result
    assert torch.equal(last, expected)
    assert torch.equal(output[:, 0], expected)
    assert (output[:, 1:] == -1).all() and (rejected == 7).all()


@pytest.mark.parametrize('mixed', [False, True])
def test_packed_random_filter_and_bonus_rng(mixed, monkeypatch):
    # Intercept the device ABI to compare every verified logit and RNG
    # position even when the CUDA rejection kernel isn't available.
    verified = torch.tensor([0, 2, 1, 3])
    layout = VerificationLayout.build(verified, 4, 10)
    logits = torch.randn(10, 13, generator=torch.Generator().manual_seed(32))
    drafts = torch.arange(12).view(4, 3)
    policy = SamplingInputs(batch_size=4, max_top_k=0, has_greedy=mixed,
                            top_k=torch.tensor([1, 4, 0, 1]) if mixed else None,
                            top_p=torch.tensor([1., .5, 1., 1.]) if mixed else None,
                            random_seeds=torch.tensor([7, 5, 3, 9]), random_offsets=torch.arange(4) * 19)
    observed = {}

    def sample(processor, values, *args):
        config = processor.sampling_inputs
        observed['bonus'] = (values, config.random_seeds, config.random_offsets)
        return values.argmax(-1)

    def sample_sorted(processor, values, scores, indices):
        # #5478 routes the dense reference's bonus through _sample_sorted,
        # bypassing sampling(): record through the same ABI so the RNG
        # assertions stay meaningful, and keep CPU logits away from the
        # multinomial kernel.
        return sample(processor, values)

    def verify(values, ids, bonus, **kwargs):
        assert values.is_contiguous()
        observed['draft'] = values
        observed['seed'] = kwargs['random_seeds']
        observed['offset'] = kwargs['random_offsets']
        return torch.cat((ids, bonus[:, None]), 1), torch.zeros_like(bonus), bonus

    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', sample)
    monkeypatch.setattr(FusedLogitsProcessor, '_sample_sorted', sample_sorted)
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = SimpleNamespace(forward=verify)
    # A dense reference for the real prefix. The last row contains the
    # exact bonus logits, with its request's true offset.
    expanded = _expand_sampling_inputs(policy, 4)
    expanded.random_offsets = expanded.random_offsets.clone()
    expanded.random_offsets[3::4] = policy.random_offsets + verified
    result = sampler(logits[layout.restore], drafts, expanded)
    expected = sampler._truncate(result, verified, result[-1])
    dense = observed.copy()
    actual = sampler(logits, drafts, _expand_sampling_inputs(policy, 4, layout), layout=layout,
                     request_inputs=policy)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(observed['bonus'], dense['bonus'])
    assert torch.equal(observed['bonus'][2], policy.random_offsets + verified)
    assert torch.equal(observed['offset'], policy.random_offsets)
    assert torch.equal(observed['seed'], policy.random_seeds)
    for i, v in enumerate(verified):
        assert torch.equal(observed['draft'][i, :v], dense['draft'][i, :v])


@pytest.mark.parametrize('batch', [1, 3, 8])
def test_stage_budget_preserves_prior_and_post_stop_caps(batch):
    from lmdeploy.pytorch.spec_decode.packed_verification import PackedBatch

    original = make_dummy_inputs(batch, 8, True)
    original.is_dummy = False
    scores = torch.arange(batch * 7, dtype=torch.float32).reshape(batch, 7) / (batch * 7)
    available = torch.arange(batch) * 2
    prior = DraftConfidence.publish(scores, available + 8, 0)
    extra = SimpleNamespace(draft_confidence=prior)
    plan = PackedBatch(SimpleNamespace(step=5), original, extra, 0, 0, None, layout=object())
    stop = SimpleNamespace(num_appendable_ids=available)
    plan.stage_budget(stop)
    predicted = torch.full_like(scores, .33)
    early = DraftConfidence(predicted, *plan.staged_budget)
    ordinary = DraftConfidence.publish(predicted, available, 5, prior)
    assert torch.equal(early.host, ordinary.host)
    assert torch.equal(early.current, predicted)
    assert torch.equal(early.host[:, :-2], scores)
    assert torch.equal(early.host[:, -2], (available - 1).clamp(0, 7))
    assert early.host[:, -1].tolist() == [5] * batch
