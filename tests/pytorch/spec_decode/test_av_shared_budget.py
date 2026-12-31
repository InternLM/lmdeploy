# Copyright (c) OpenMMLab. All rights reserved.
"""DP owners price admissible AV prefixes on each shared EP graph."""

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
    policy.mixed_draft = policy.draft
    policy.mixed_native = np.full(3, 3.35)
    policy.mixed_target = {n: policy.target[False, n] for n in policy.batches}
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
    assert all(len(v) == 8 for v in votes)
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
    votes = torch.zeros((8, 6), dtype=torch.long)
    votes[:, 0] = torch.arange(0, 8, 2).repeat_interleave(2)
    votes[::2, 1] = counts[::2] * 7
    votes[::2, 2 + int(fit)] = torch.tensor(native_votes * 2)
    votes[2::4, 4] = int(native_votes[1] == 42) << int(fit)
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
        votes = torch.zeros((4*tp, 6), dtype=torch.long)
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


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('response_format', [None, {'type': 'text'}])
def test_plain_text_keeps_adaptive_budget(monkeypatch, mixed, response_format):
    import asyncio

    from lmdeploy.messages import GenerationConfig
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.engine.model_agent import agent as model_agent
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.spec_decode.dflash_utils import validate_dflash2_sampling
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    policy = PackedVerification(8)
    policy.batches = (1,)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.draft = np.ones(2)
    policy.target[False, 1] = np.arange(9, dtype=float)
    policy.native[False, 1] = 8.
    policy.mixed_draft = policy.draft
    policy.mixed_native = np.array([0., 8.])
    policy.mixed_target[1] = policy.target[False, 1]
    policy.timing = DecodeTiming()
    spec = SpecModelAgent.__new__(SpecModelAgent)
    spec.guided_helper = GuidedSpecHelper()
    spec.packed_verification = policy
    config = SimpleNamespace(attn_tp=1, dp=4)
    ctx = SimpleNamespace(dist_config=config)
    monkeypatch.setattr(model_agent, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))

    # Capture the actual vote at the DP gather boundary before any model work.
    plans = []

    async def capture(inputs, plan):
        plans.append(plan)
        return None, False

    remaining = torch.tensor([8])
    prior = torch.full((1, 7), .01)
    confidence = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 0))
    extra = SimpleNamespace(draft_confidence=confidence, draft_features=prior)
    for rank in range(4):
        fmt = response_format if rank == 0 else None
        param = SamplingParam.from_gen_config(GenerationConfig(response_format=fmt))
        validate_dflash2_sampling(param)
        sampling = SamplingInputs(response_formats=(param.response_format,), batch_size=1)
        decode = not mixed or rank < 3
        inputs = make_dummy_inputs(1, 8 if decode else 30, decode)
        inputs.is_dummy = False
        agent = SimpleNamespace(rank=rank, need_output=True, dist_config=config, spec_agent=spec, kv_connector=None,
                                _cleanup_guided_sessions=lambda _: None,
                                _prepare_inputs_prefill=lambda x, delta: x, _prepare_dp_v1=capture)
        stopping = SimpleNamespace(num_appendable_ids=remaining)
        asyncio.run(model_agent.BaseModelAgent._async_step(
            agent, inputs, sampling_inputs=sampling, stopping_criteria=stopping, extra_inputs=extra))

    votes = torch.tensor([plan.values() for plan in plans])
    for plan in plans:
        meta = SimpleNamespace(is_decoding=torch.tensor([True, True, True, not mixed]),
                               is_dummy=torch.zeros(4, dtype=torch.bool), batch_size=torch.ones(4, dtype=torch.long),
                               num_tokens=torch.tensor([8, 8, 8, 30 if mixed else 8]))
        plan.resolve(plan.original, meta, votes)
        assert meta.num_tokens.tolist() == [1, 1, 1, 30 if mixed else 1]


@pytest.mark.parametrize('enabled,chunk,expected', [(False, 1024, [3, 6]), (True, 23, [3, 6]),
                                                     (True, 24, [8, 14])])
def test_mixed_ep_prefill_dominates_only_when_safe(monkeypatch, enabled, chunk, expected):
    policy = PackedVerification(8)
    policy.ep_refill = enabled
    monkeypatch.setattr(PackedBatch, 'pack', lambda self, inputs: inputs)
    votes = torch.zeros((8, 7), dtype=torch.long)
    votes[:, 0] = torch.arange(8)
    votes[:2, 1] = torch.tensor([7, 12])
    votes[:2, 6] = torch.tensor([2, 4])
    for rank in range(8):
        meta = SimpleNamespace(is_decoding=torch.tensor([1, 1, 0, 1, 1, 1, 1, 1]),
                               is_dummy=torch.tensor([0, 0, 0, 1, 1, 1, 1, 1]),
                               num_tokens=torch.tensor([8, 16, chunk, 8, 8, 8, 8, 8]),
                               batch_size=torch.tensor([1, 2, 1, 1, 1, 1, 1, 1]))
        plan = PackedBatch(policy, None, None, rank, rank, None)
        plan.resolve(None, meta, votes)
        assert meta.num_tokens.tolist()[:3] == [*expected, chunk]
        assert meta.draft_num_tokens.tolist()[:3] == [8, 16, chunk]
        if rank == 1:
            assert not plan.full_block  # one active row is capped
        if rank == 0:
            assert plan.full_block == (expected[0] == 8)


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('bound,expected', [(1, 1), (8, 3)])
def test_mixed_draft_uses_padded_batch_on_all_tp_peers(tp, bound, expected):
    policy = PackedVerification(8)
    policy.draft = np.ones(9)
    policy.target[False, 1] = np.arange(9, dtype=float)
    policy.mixed_draft = np.arange(9, dtype=float)
    policy.mixed_native = np.full(9, 8.)
    policy.mixed_target[1] = np.arange(9, dtype=float)
    batches = torch.tensor([1, bound, 1, 1]).repeat_interleave(tp)
    decode = torch.tensor([True, False, True, True]).repeat_interleave(tp)
    idle = torch.tensor([False, False, False, True]).repeat_interleave(tp)
    plans = []
    for rank, batch in enumerate(batches.tolist()):
        agent = SimpleNamespace(rank=rank, need_output=rank % tp == 0,
                                dist_config=SimpleNamespace(attn_tp=tp, dp=4),
                                dist_ctx=SimpleNamespace(attn_tp_group=None))
        inputs = make_dummy_inputs(batch, 8, bool(decode[rank]))
        inputs.is_dummy = bool(idle[rank])
        remaining = torch.tensor([8 if rank // tp == 0 else 2])
        prior = torch.full((1, 7), .6)
        conf = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
        extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
        plans.append(policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining)))
    votes = torch.tensor([plan.values() for plan in plans])
    for plan in plans:
        meta = SimpleNamespace(is_decoding=decode, is_dummy=idle, batch_size=batches, num_tokens=batches * 8)
        plan.resolve(plan.original, meta, votes)
        # The second decoder can only verify one token. Padding provides
        # no additional slots for capped or idle rows.
        assert meta.num_tokens.tolist() == [n for n in (1 + expected, bound * 8, 2, 1) for _ in range(tp)]
        assert meta.draft_num_tokens.tolist() == (batches * 8).tolist()


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('capped', [False, True])
def test_dp8_native_preference_never_inflates_packed_fallback(fit, capped):
    policy = PackedVerification(8)
    policy.batches = (1, 2)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 128
    policy.draft = policy.mixed_draft = np.ones(3)
    policy.target[False, 2] = policy.target[True, 2] = np.array([1.] * 9 + [10.] * 8)
    policy.native_live[False, 2] = policy.native_live[True, 2] = .5
    policy.mixed_native = np.ones(3)
    policy.mixed_target[2] = policy.target[False, 2]
    plans = []
    for rank in range(8):
        agent = SimpleNamespace(rank=rank, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=8))
        inputs = make_dummy_inputs(2, 8, True)
        inputs.is_dummy = False
        remaining = torch.tensor([8, 1 if capped and rank == 7 else 8])
        prior = torch.full((2, 7), .42)
        conf = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
        extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
        plans.append(policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining)))
    votes = torch.tensor([plan.values() for plan in plans])
    assert votes[:, 2 + int(fit)].tolist() == [6] * 8
    for plan in plans:
        meta = SimpleNamespace(is_decoding=torch.ones(8), is_dummy=torch.zeros(8), batch_size=torch.full((8,), 2),
                               num_tokens=torch.full((8,), 16), max_kv_seqlen=torch.full((8,), 128 if fit else 129))
        plan.resolve(plan.original, meta, votes)
        assert plan.full_block == (not capped)
        assert plan.graph_shape == ((2, 8) if capped else None)
        assert meta.num_tokens.tolist() == [8 if capped else 16] * 8
        if capped and plan.rank == 7:
            assert plan.layout.verified.tolist() == [6, 0]


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('native_ms,capped,use_native', [(1.5, False, True), (2., False, False), (1.5, True, False)])
def test_native_repriced_after_dp_padding(monkeypatch, fit, native_ms, capped, use_native):
    channels = {}

    def broadcast(tensor, src, group):
        if src in channels:
            tensor.copy_(channels.pop(src))
        else:
            channels[src] = tensor.clone()

    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4, 8, 16)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 128
    policy.draft = policy.mixed_draft = np.ones(17)
    policy.mixed_native = np.ones(17)
    policy.timing = DecodeTiming()
    # The 14-row owner wants a short prefix. The 13-row owner buys 104
    # queries, so all ranks can use 112 after graph padding.
    costs = np.where(np.arange(129) <= 32, 1., np.where(np.arange(129) <= 96, 1.7, 1.8))
    for mode in (True, False):
        policy.target[mode, 16] = costs
        policy.native_live[mode, 14] = native_ms if fit == mode else 3.
        policy.native_live[mode, 13] = 2.
    counts = torch.tensor([14, 13, 14, 13]).repeat_interleave(2)
    plans = []
    for rank, batch in enumerate(counts.tolist()):
        policy.mixed_target[batch] = costs
        inputs = make_dummy_inputs(batch, 8, True)
        inputs.is_dummy = False
        group = SimpleNamespace(gpu_group=None)
        agent = SimpleNamespace(rank=rank, need_output=rank % 2 == 0, dist_ctx=SimpleNamespace(attn_tp_group=group),
                                dist_config=SimpleNamespace(attn_tp=2, dp=4))
        prior = torch.full((batch, 7), .01 if batch == 14 else 1.)
        remaining = torch.full((batch,), 8)
        if capped and rank >= 6:
            remaining[0] = 7
        conf = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
        extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
        plans.append(policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining)))
    votes = torch.tensor([plan.values() for plan in plans])
    assert votes[0, 2 + int(fit)] < 98
    assert votes[2, 2 + int(fit)] == 91
    for plan in plans:
        meta = SimpleNamespace(is_decoding=torch.ones(8), is_dummy=torch.zeros(8), batch_size=counts,
                               num_tokens=counts * 8, max_kv_seqlen=torch.full((8,), 128 if fit else 129))
        plan.resolve(plan.original, meta, votes)
        assert plan.full_block == use_native
        assert plan.graph_shape == (None if use_native else (16, 112))
        assert policy.timing.previous[1] == pytest.approx(1. + (native_ms if use_native else 1.8))
        assert meta.num_tokens.tolist() == [112, 112, 104, 104, 112, 112, 104-int(capped), 104-int(capped)]
    assert not channels


def test_local_partial_budget_in_last_graph():
    policy = PackedVerification(8)
    policy.batches, policy.graphs = (1, 2), (8, 16)
    policy.draft = np.ones(3)
    policy.target[False, 2] = np.ones(17)
    policy.native[False, 2] = 1.
    policy.local_costs[2] = np.arange(15) * .1
    inputs = make_dummy_inputs(2, 8, True)
    inputs.is_dummy = False
    prior = torch.ones(2, 7)
    prior[1, -1] = .01
    remaining = torch.full((2,), 8)
    confidence = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
    extra = SimpleNamespace(draft_confidence=confidence, draft_features=prior)
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=1))
    plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining))
    packed = plan.pack(inputs, local=True)
    # Both V=13 and V=14 use a 16-token graph, but only the latter pays
    # for the final, almost certainly rejected, context row.
    assert plan.budget == 13 and not plan.full_block
    assert plan.graph_shape == (2, 16)
    assert packed.packed_q_lengths.tolist() == [8, 7]


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('tp', [1, 2])
def test_smaller_owner_uses_shared_graph_prices(monkeypatch, fit, tp):
    policy = PackedVerification(8)
    policy.batches, policy.graphs = (1, 2, 4), (8, 16, 32)
    policy.all_fit_limit = 128
    policy.draft = policy.mixed_draft = np.ones(5)
    policy.mixed_native = np.ones(5)
    for mode in (False, True):
        policy.target[mode, 2] = np.where(np.arange(17) <= 6, 1., 40.)
        # Only the shared capacity has a jump after 4 tokens. Selecting
        # 6 locally and rounding up to 8 would pay for the wrong graph.
        cutoff = 4 if mode == fit else 8
        policy.target[mode, 4] = np.where(np.arange(33) <= cutoff, 1., 40.)
    counts = torch.tensor([2, 4, 2, 4]).repeat_interleave(tp)
    plans = []
    for rank, batch in enumerate(counts.tolist()):
        policy.mixed_target[batch] = policy.target[False, batch]
        inputs = make_dummy_inputs(batch, 8, True)
        inputs.is_dummy = False
        agent = SimpleNamespace(rank=rank, need_output=rank % tp == 0,
                                dist_ctx=SimpleNamespace(attn_tp_group=None),
                                dist_config=SimpleNamespace(attn_tp=tp, dp=4))
        prior = torch.full((batch, 7), .8)
        remaining = torch.full((batch,), 8)
        conf = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
        extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
        plans.append(policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=remaining)))
    votes = torch.tensor([p.values() for p in plans])
    monkeypatch.setattr(PackedBatch, 'pack', lambda self, inputs: inputs)
    for plan in plans:
        meta = SimpleNamespace(is_decoding=torch.ones_like(counts), is_dummy=torch.zeros_like(counts),
                               batch_size=counts, num_tokens=counts * 8,
                               max_kv_seqlen=torch.full_like(counts, 128 if fit else 129))
        plan.resolve(plan.original, meta, votes)
        assert plan.graph_shape == (4, 4)
        assert plan.budget == 4 - counts[plan.rank]
        assert meta.num_tokens.tolist() == [4] * len(plans)


def _decode_plans(policy, rows, fit=False, tp=1):
    return _decode_round([policy] * (len(rows) * tp), rows, fit, tp)


def _decode_round(policies, rows, fit, tp):
    plans = []
    counts = torch.tensor([row[0] for row in rows]).repeat_interleave(tp)
    for rank, batch in enumerate(counts.tolist()):
        policy = policies[rank]
        _, prob, remaining = rows[rank // tp]
        agent = SimpleNamespace(rank=rank, need_output=rank % tp == 0,
                                dist_config=SimpleNamespace(attn_tp=tp, dp=len(rows)),
                                dist_ctx=SimpleNamespace(attn_tp_group=None))
        inputs = make_dummy_inputs(batch, policy.width, True)
        inputs.is_dummy = False
        prior = torch.full((batch, policy.width - 1), prob)
        stop = torch.full((batch,), remaining)
        conf = DraftConfidence(prior, *DraftConfidence.stage(prior, stop, 1))
        extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
        plans.append(policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=stop)))
    votes = torch.tensor([plan.values() for plan in plans])
    for plan in plans:
        meta = SimpleNamespace(is_decoding=torch.ones_like(counts), is_dummy=torch.zeros_like(counts),
                               batch_size=counts, num_tokens=counts * plan.policy.width,
                               max_kv_seqlen=torch.full_like(counts, 128 if fit else 129))
        plan.resolve(plan.original, meta, votes)
    return plans


@pytest.mark.parametrize('dp,tp', [(4, 2), (8, 1)])
@pytest.mark.parametrize('head_ms', [.1, 0.])
def test_dp_timing_excludes_peer_wait_after_rebalancing(monkeypatch, dp, tp, head_ms):
    from lmdeploy.pytorch.spec_decode import packed_verification as av

    # The same per-row time is spent either in the target head or on
    # draft KV writes. Neither should look like a layout-specific penalty.
    policies = [PackedVerification(8) for _ in range(dp * tp)]
    for rank, policy in enumerate(policies):
        policy.batches = (1, 2, 4)
        policy.graphs = capture_sizes(policy.batches, 8)
        policy.draft = policy.mixed_draft = np.ones(5)
        policy.mixed_native = np.full(5, 4.)
        policy.target_projection = np.arange(33) * head_ms
        if rank % tp == 0:
            policy.timing = DecodeTiming()
        for b in policy.batches:
            policy.target[False, b] = policy.mixed_target[b] = np.ones(b * 8 + 1)
            policy.native_live[False, b] = .8 + b * 8 * head_ms
            policy.local_costs[b] = np.arange(b, b * 8 + 1) * (.1 - head_ms)

    now = 0.
    monkeypatch.setattr(av, 'time', SimpleNamespace(perf_counter=lambda: now))
    # This host-only test has no TP group to broadcast the device layout.
    monkeypatch.setattr(PackedBatch, 'pack', lambda self, inputs: inputs)
    # Alternate small and large owners. Every gather waits for the 4-request
    # owner, which projects 32 live rows on native and 16 on packed.
    for prob, native, ms in [(.95, True, 5.), (.7, False, 3.6)]:
        rows = [(1, prob, 8), (4, prob, 8)] * (dp // 2)
        for _ in range(DecodeTiming.MIN_SAMPLES + 1):
            plans = _decode_round(policies, rows, False, tp)
            assert all(plan.full_block == native for plan in plans)
            now += ms / 1000

    # Owners previously projecting just eight rows are now also allowed
    # to choose native for the entire group. Packed must still win.
    plans = _decode_round(policies, [(4, .7, 8)] * dp, False, tp)
    assert all(plan.graph_shape == (4, 16) for plan in plans)
    for policy in policies[::tp]:
        assert policy.timing.route_costs((False, 4)) == pytest.approx((0., 0.))


def test_dp_timing_uses_one_active_owner_for_projection_and_local_work():
    policy = PackedVerification(8)
    policy.target_projection = np.arange(33) * .1
    policy.local_costs = {1: np.full(8, .2), 4: np.full(29, .5), 2: np.full(15, 5.)}
    plan = PackedBatch(policy, None, None, 0, 0, None)
    # The capped owner has the larger active batch but projects just four
    # rows. The idle owner's selector does not run.
    peak = plan._peak_replica_ms(np.arange(3), [False, False, True], [1, 4, 2], [7, 0, 0])
    assert peak == pytest.approx(max(.8 + .2, .4 + .5))


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('cap,kv,prefer_native', [(8, 0., True), (7, 0., False), (8, 3., False)])
def test_dp_native_competes_with_intermediate_refill(fit, cap, kv, prefer_native):
    policy = PackedVerification(8)
    policy.batches = (1, 2, 4)
    policy.graphs = capture_sizes(policy.batches, 8)
    policy.all_fit_limit = 128
    policy.draft = policy.mixed_draft = policy.mixed_native = np.ones(5)
    policy.local_costs[4] = np.linspace(0., kv, 29)
    for mode in (False, True):
        policy.target[mode, 4] = np.where(np.arange(33) <= 8, 1., 1.8)
        policy.native_live[mode, 4] = 1.5 if mode == fit else 5.
    policy.mixed_target = {b: np.ones(8 * b + 1) for b in (3, 4)}
    # The larger owner prefers <=8 queries. Its peer forces the 24-query
    # graph, slower than native unless the extra KV writes outweigh the gain.
    plans = _decode_plans(policy, [(4, .01, cap), (3, 1., 8)], fit)
    for plan in plans:
        assert plan.full_block == prefer_native
        assert plan.graph_shape == (None if prefer_native else (4, 24))


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('bound,expected', [(1, 1), (8, 3)])
def test_eager_decode_uses_padded_draft_batch(tp, bound, expected):
    policy = PackedVerification(8)
    policy.draft = policy.mixed_draft = np.arange(9, dtype=float)
    policy.mixed_native = np.full(9, 8.)
    for b in {1, bound}:
        policy.mixed_target[b] = policy.target[False, b] = np.arange(b * 8 + 1, dtype=float)
    plans = _decode_plans(policy, [(1, .6, 8), (bound, .1, 8)], tp=tp)
    for plan in plans[:tp]:
        assert plan.budget == expected
        assert not plan.full_block


@pytest.mark.parametrize('fit', [True, False])
def test_native_preference_survives_wide_custom_grid(fit):
    policy = PackedVerification(32)
    policy.batches = (1, 32)
    policy.graphs = capture_sizes(policy.batches, 32)
    policy.all_fit_limit = 128
    policy.draft = policy.mixed_draft = policy.mixed_native = np.ones(33)
    for mode in (False, True):
        policy.target[mode, 32] = np.where(np.arange(1025) <= 64, 1., 2.)
        policy.native_live[mode, 32] = 1.5 if fit == mode else 5.
    policy.mixed_target = {b: np.ones(32 * b + 1) for b in (31, 32)}
    # The 31st graph's preference is in the second metadata word.
    plans = _decode_plans(policy, [(32, .01, 32), (31, 1., 32)], fit)
    assert all(plan.full_block for plan in plans)


@pytest.mark.parametrize('fit', [False, True])
def test_eager_full_and_partial_replicas_use_their_own_layout(fit):
    policy = PackedVerification(8)
    policy.draft = policy.mixed_draft = policy.mixed_native = np.ones(5)
    policy.all_fit_limit = 128
    for batch in (1, 4):
        policy.mixed_target[batch] = np.ones(batch * 8 + 1)
        for mode in (False, True):
            curve = policy.target[mode, batch] = np.ones(batch * 8 + 1)
            curve[-1] = .5 if mode == fit else 100.
    plans = _decode_plans(policy, [(1, .6, 8), (4, .6, 2)], fit, tp=2)
    assert [plan.full_block for plan in plans] == [True, True, False, False]
    assert [plan.budget for plan in plans] == [7, 7, 4, 4]
