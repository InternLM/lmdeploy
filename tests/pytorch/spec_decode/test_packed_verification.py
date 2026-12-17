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
    DraftConfidence,
    PackedBatch,
    PackedState,
    PackedVerification,
    VerificationLayout,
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
    if delta < -.5:
        delta = 0.
    counts = mat[:, 1:].sum(0)
    bias = (grad[1:] - info[1:, 0]*delta) / info.diagonal()[1:] * counts / (counts + 50.)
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
    assert fit.slope.item() == .5
    fit.stats[3].fill_(float('inf'))
    fit._refit()
    assert fit.slope.item() == .5 and fit.bias.isfinite().all()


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
    assert shapes == {(b, b*q) for b in buckets for q in range(1, 9)}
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
    np.testing.assert_allclose(stale[:, 0], [1., .3, .4])
    np.testing.assert_equal(limit, [7, 0, 4])
    np.testing.assert_allclose(actual.current[:, 0], [.7, .3, .4])
    np.testing.assert_allclose(old.draft_confidence.budget_inputs(2)[0][:, 0], [.2, .1])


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
    plan.stage_budget(stop)
    updated = SimpleNamespace(draft_features=torch.ones_like(prior), num_rejected_tokens=caps - 2)
    output = SimpleNamespace(stopped=remaining == 0, stop_pos=torch.tensor([-1, 1, -1], device=device))
    plan.complete(updated, output, stop)
    confidence = updated.draft_confidence
    assert confidence.host is plan.staged_budget[0]
    stale, available = confidence.budget_inputs(3)
    np.testing.assert_equal(stale, prior.cpu().numpy())
    np.testing.assert_equal(available, [2, 0, 7])
    # An intervening prefill makes the new prediction eligible without
    # overwriting the staged snapshot retained by the original batch.
    selected = confidence.select(torch.tensor([2, 0], device=device), [2, 0])
    fresh, available = selected.budget_inputs(4)
    np.testing.assert_equal(fresh, policy.estimator.predict(updated.draft_features)[[2, 0]].cpu().numpy())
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
    assert len(plan.values()) == 3
    votes = torch.tensor([[0, 9, 14], [0, 0, 0], [2, 4, 15], [2, 0, 0],
                          [4, 0, 0], [4, 0, 0], [6, 1, 7], [6, 0, 0]])
    meta = SimpleNamespace(is_decoding=torch.tensor([1]*6 + [int(not mixed)]*2),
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
    # The last two replicas are idle. A shorter live prefix or a cheaper
    # packed graph must keep every rank on the variable-length path.
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    counts = torch.tensor([batch, batch, 2, 2, 1, 1, 1, 1])
    idle = torch.arange(8) >= 4
    votes = torch.tensor([[0, 7*batch, 7*batch], [0, 0, 0], [2, 8, limit], [2, 0, 0],
                          [4, 0, 0], [4, 0, 0], [6, 0, 0], [6, 0, 0]])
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


@pytest.mark.parametrize('batch,native', [(1, True), (3, False), (4, True)])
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
    plan = PackedBatch(policy, inputs, extra, 0, 0, None, budget=7*batch, available=caps)
    prepared = plan.pack(inputs, local=True)
    assert plan.full_block is native
    plan.restore(prepared)
    output = SimpleNamespace(stopped=caps < 0, stop_pos=caps)
    updated = SimpleNamespace(draft_features=features, num_rejected_tokens=caps - 2)
    plan.complete(updated, output, SimpleNamespace(num_appendable_ids=caps))
    assert output.verified_lengths.tolist() == [7]*batch
    assert policy.estimator.stats[-1].tolist() == [batch]*3 + [0]*4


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

    def sample(processor, values):
        config = processor.sampling_inputs
        observed['bonus'] = (values, config.random_seeds, config.random_offsets)
        return values.argmax(-1)

    def verify(values, ids, bonus, **kwargs):
        assert values.is_contiguous()
        observed['draft'] = values
        observed['seed'] = kwargs['random_seeds']
        observed['offset'] = kwargs['random_offsets']
        return torch.cat((ids, bonus[:, None]), 1), torch.zeros_like(bonus), bonus

    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', sample)
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = SimpleNamespace(forward=verify)
    expected = sampler(logits[layout.restore], drafts, _expand_sampling_inputs(policy, 4), layout=layout)
    dense = observed.copy()
    actual = sampler.forward_packed(logits, drafts, _expand_sampling_inputs(policy, 4, layout), layout=layout,
                                    request_inputs=policy)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(observed['bonus'], dense['bonus'])
    assert torch.equal(observed['bonus'][2], policy.random_offsets + verified)
    assert torch.equal(observed['offset'], policy.random_offsets)
    assert torch.equal(observed['seed'], policy.random_seeds)
    for i, v in enumerate(verified):
        assert torch.equal(observed['draft'][i, :v], dense['draft'][i, :v])
