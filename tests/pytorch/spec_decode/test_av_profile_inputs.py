# Copyright (c) OpenMMLab. All rights reserved.
"""AV cost measurements must exercise valid cache reads and state writes."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import SSMStateCapacity
from lmdeploy.pytorch.spec_decode.packed_verification import PackedVerification, VerificationLayout
from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta, make_dummy_inputs


def _agent(blocks=4097, max_position=131072):
    capacity = SSMStateCapacity(request_slots=17, max_update_tokens=8)
    config = SimpleNamespace(num_gpu_blocks=blocks, block_size=64, compact_state_capacity=capacity)
    model = SimpleNamespace(config=SimpleNamespace(index_kpool=4, index_topk=64))
    return SimpleNamespace(cache_config=config,
                           model_config=SimpleNamespace(hf_config=SimpleNamespace(
                               max_position_embeddings=max_position)),
                           patched_model=SimpleNamespace(get_model=lambda: model))


def _inputs(batch=4):
    return make_dummy_inputs(batch, 8, True, meta=MakeDummyMeta(use_ssm=True, compact_bank_width=8))


@pytest.mark.parametrize('blocks,position,expected', [(4097, 131072, 8192), (7, 131072, 120), (4097, 128, 120)])
def test_distributed_draft_profile_survives_query_padding(monkeypatch, blocks, position, expected):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
    from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy

    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', 8192)
    monkeypatch.setattr(DPMeta, 'build', staticmethod(
        lambda n, counts: DPMeta(tp_sizes=list(counts), moe_tp_sizes=list(counts))))
    agent = _agent(blocks, position)
    agent.cache_config.kernel_block_size = 32
    proposer = DFlash(SimpleNamespace(mask_token_id=9, num_speculative_tokens=7,
                                      model_config=agent.model_config), device='cpu')
    proposer.model = SimpleNamespace(backend_config=SimpleNamespace(eager_mode=False),
                                     _get_capture_tokens=lambda n: 4, get_meta=SimpleNamespace,
                                     update_inputs=lambda x: x)
    proposer._materialize_context = lambda *args: None
    inputs = ARSpecModelInputsStrategy(7).make_dummy(3, True, max_q_seqlen=8, target_hidden_size=4)
    inputs.dp_meta = DPMeta(tp_sizes=[24]*8, moe_tp_sizes=[24]*8, dp_batches=[3]*8, dp_is_decoding=True)
    for adaptive in (False, True):
        proposer.specdecode_config.enable_adaptive_verification = adaptive
        query = proposer.prepare_warmup_forward(inputs, agent)
        assert inputs.is_dummy and not inputs.history_lengths.any() and not inputs.block_offsets.any()
        assert query.dp_meta.dp_batches == [4] * 8
        if not adaptive:
            assert query.is_dummy and not query.history_lengths.any() and not query.block_offsets.any()
            continue
        assert not query.is_dummy and query.history_lengths.tolist() == [expected]*3 + [0]
        assert query.max_kv_seqlen == expected + 8 and query.sum_kv_seqlen == 3*expected + 32
        positions = query.target_position_ids.view(4, 8)
        assert torch.equal(positions, query.history_lengths[:, None] + torch.arange(8))
        pages = query.block_offsets[:3]
        assert pages.size(1) * 32 >= expected + 8
        assert pages.unique().numel() == pages.numel() and pages.min() >= 2 and pages.max() < blocks * 2
        assert not query.block_offsets[-1].any()


def test_profile_has_disjoint_pages_and_valid_private_states(monkeypatch):
    from lmdeploy.pytorch import envs
    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', 8192)
    original = _inputs()
    profile = PackedVerification.profile_inputs(_agent(), original)
    assert not profile.is_dummy and original.is_dummy
    assert profile.max_kv_seqlen == 8200 and profile.sum_kv_seqlen == 32800
    assert profile.history_lengths.tolist() == [8192] * 4
    assert profile.block_offsets.shape == (4, 129)
    assert profile.block_offsets.unique().numel() == 516
    assert profile.block_offsets.min() == 1 and profile.block_offsets.max() == 516
    state = profile.ssm_state_meta
    assert state.state_ids.unique().numel() == 32
    assert state.state_ids.min() == 1 and state.state_ids.max() == 32
    torch.testing.assert_close(state.input_state_ids, state.state_ids[:, -1])
    torch.testing.assert_close(state.output_state_ids, state.state_ids)
    assert profile.state_offsets.tolist() == [1, 2, 3, 4]
    # Creating profile inputs does not mutate graph capture or real inputs.
    assert original.history_lengths.eq(0).all()
    assert original.block_offsets.eq(0).all()
    assert original.ssm_state_meta.state_ids.eq(-1).all()
    verified = torch.tensor([7, 0, 3, 5])
    layout = VerificationLayout.build(verified, 8, int((verified + 1).sum()))
    packed = layout.pack(profile)
    assert not packed.is_dummy
    torch.testing.assert_close(packed.history_lengths, 8192 + layout.columns)
    torch.testing.assert_close(packed.block_offsets, profile.block_offsets[layout.rows])


@pytest.mark.parametrize('packed', [False, True])
def test_profile_executes_expert_routes_without_changing_capture_dummies(monkeypatch, packed):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe.ep_utils import mask_invalid_tokens

    original = _inputs()
    profile = PackedVerification.profile_inputs(_agent(), original)
    if packed:
        layout = VerificationLayout.build(torch.tensor([7, 0, 3, 5]), 8, 19)
        profile = layout.pack(profile)
    context = SimpleNamespace(is_dummy=profile.is_dummy, moe_valid_token_count=None)
    monkeypatch.setattr(model_inputs, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(current_context=lambda: context))
    routes = torch.arange(profile.input_ids.numel() * 2).view(-1, 2)
    expected = routes.clone()
    mask_invalid_tokens(routes)
    torch.testing.assert_close(routes, expected)
    context.is_dummy = original.is_dummy
    mask_invalid_tokens(routes)
    assert routes.eq(-1).all()


@pytest.mark.parametrize('blocks,max_position,expected', [(17, 131072, 248), (4097, 128, 120)])
def test_profile_context_is_bounded_by_real_capacity(monkeypatch, blocks, max_position, expected):
    from lmdeploy.pytorch import envs
    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', 8192)
    profile = PackedVerification.profile_inputs(_agent(blocks, max_position), _inputs())
    assert profile.history_lengths.tolist() == [expected] * 4
    assert profile.block_offsets.max() < blocks
    assert profile.max_kv_seqlen <= max_position


def test_kpool_all_fit_profile_respects_its_dispatch_bound(monkeypatch):
    from lmdeploy.pytorch import envs
    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', 8192)
    profile = PackedVerification.profile_inputs(_agent(), _inputs(), {'kpool_all_fit': True})
    assert profile.max_kv_seqlen == 67
    assert profile.history_lengths.eq(59).all()


def test_profile_rejects_live_inputs_invalid_capacity_and_context(monkeypatch):
    from lmdeploy.pytorch import envs
    inputs = _inputs()
    inputs.is_dummy = False
    with pytest.raises(ValueError, match='startup dummy'):
        PackedVerification.profile_inputs(_agent(), inputs)
    inputs.is_dummy = True
    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', -1)
    with pytest.raises(ValueError, match='non-negative'):
        PackedVerification.profile_inputs(_agent(), inputs)
    monkeypatch.setattr(envs, 'adaptive_verification_profile_context_len', 8192)
    with pytest.raises(ValueError, match='Insufficient cache'):
        PackedVerification.profile_inputs(_agent(blocks=4), inputs)
    with pytest.raises(ValueError, match='private state banks'):
        PackedVerification.profile_inputs(_agent(), _inputs(18))


def test_profile_initializes_owned_state_storage():
    tensors = (torch.full((3, 4), float('nan')), torch.ones(9))
    agent = SimpleNamespace(state_cache_engine=SimpleNamespace(
        allocation=SimpleNamespace(pools=[SimpleNamespace(tensor=t) for t in tensors])))
    PackedVerification._initialize_profile_states(agent)
    assert all(t.eq(0).all() for t in tensors)


@pytest.mark.parametrize('width', [2, 8])
def test_mixed_target_uses_global_prefill_and_local_decode_without_graph_padding(monkeypatch, width):
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs

    policy = PackedVerification(width)
    agent = _agent()
    agent.cache_config.max_batches = 4
    agent.dist_config = SimpleNamespace(dp=4, world_size=8)
    agent.device = 'cpu'
    agent.make_dummy_meta = None
    agent.model_config.vocab_size = 128
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda batch, **kw: make_dummy_inputs(batch, width, True))
    seen = []

    def build_meta(inputs, counts):
        inputs.dp_meta = DPMeta(dp_token_counts=tuple(counts))

    def measure(agent, query, overrides):
        batch = query.dp_meta.dp_batches[0]
        tokens = query.input_ids.numel()
        assert query.is_decoding and not query.global_is_decoding()
        assert query.dp_meta.dp_token_counts == (tokens,) * 8
        assert query.dp_meta.dp_batches == [batch] * 8
        assert not query.is_dummy and not overrides
        assert query.packed_graph_shape is None
        assert (query.packed_q_lengths is None) == (tokens == batch * width)
        seen.append((batch, tokens))
        return float(tokens) if query.packed_q_lengths is not None else batch * 5.

    monkeypatch.setattr(ModelInputs, 'build_dp_meta', build_meta)
    monkeypatch.setattr(policy, '_measure_target', measure)
    policy._warmup_mixed_target(agent, [4, 2, 1])
    assert (4, 4) in seen and (4, 4 * width) in seen
    # Neither dimension may round up to the next capture bucket.
    if width == 2:
        from lmdeploy.pytorch.spec_decode.packed_verification import _unpadded_budgets
        assert (4, 7) in seen
        assert policy.mixed_target[4][4:8].tolist() == [4., 5., 6., 7.]
        assert policy.mixed_target[3][3:6].tolist() == [3., 4., 5.]
        # A flat packed curve would verify three near-useless drafts.
        expected = 4 + .01 * np.arange(5)
        assert _unpadded_budgets(expected, 4, np.ones(5), policy.mixed_target[4], policy.mixed_native[4])[-1] == 0
    else:
        assert policy.mixed_target[3][11] == pytest.approx(11.)
    assert policy.mixed_native[3] == pytest.approx(15.)
    assert not policy.target and not policy.native_live
    policy.reset()
    assert not policy.mixed_target and policy.mixed_native is None


def test_dp_draft_warmup_prices_mixed_query_separately(monkeypatch):
    from contextlib import nullcontext

    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode import packed_verification
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    query = _inputs(2)
    query.dp_meta = DPMeta(dp_is_decoding=True, dp_batches=[2] * 8)
    case = SimpleNamespace(batch_size=2, is_decoding=True, max_q_seqlen=8, target_hidden_size=4)
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = 7
    agent.draft_context = nullcontext
    agent.draft_dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(dp=4), cpu_group=None)
    cache = _agent(blocks=9)
    cache.cache_config.kernel_block_size = 32
    agent.cache_engine = cache
    agent.specdecode_config = SimpleNamespace(enable_adaptive_verification=True, model_config=cache.model_config)
    agent.model_config = SimpleNamespace(vocab_size=4, dtype=torch.float32)
    agent.make_dummy_meta = None

    def make_dummy(batch, **kwargs):
        return query if kwargs['max_q_seqlen'] == 8 else make_dummy_inputs(batch, 1, True)

    agent.inputs_strategy = SimpleNamespace(make_dummy=make_dummy)
    def materialize(inputs, *args):
        # Record actual write addresses for both anchor-only and full KV writes.
        width = inputs.max_q_seqlen
        positions = inputs.history_lengths[:, None] + torch.arange(width)
        pages = inputs.block_offsets.gather(1, positions // 32)
        addresses = pages * 32 + positions % 32
        assert addresses.unique().numel() == 2 * width
        assert pages.min() >= 2 and pages.max() < 18
        return width / 4

    agent.proposer = SimpleNamespace(
        model=SimpleNamespace(get_capture_batch_sizes=lambda: [2]),
        get_warmup_plan=lambda *a: SimpleNamespace(cases=[case]),
        get_target_hidden_size=lambda _: 4, materialize_context=materialize,
        prepare_warmup_forward=lambda *a: query, profile_head=lambda *a: (2., 1.))
    agent._build_warmup_dp_meta = lambda _: None

    def run(inputs):
        assert inputs.is_decoding and inputs.dp_meta.dp_batches == [2] * 8
        return {'hidden_states': None, 'ms': 5. if inputs.global_is_decoding() else 9.}

    def measure(fn):
        out = fn()
        return out['ms'] if isinstance(out, dict) else out

    agent._forward_impl = run
    monkeypatch.setattr(torch.distributed, 'barrier', lambda **kw: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(packed_verification, 'median_latency', measure)
    agent.warmup(2, SimpleNamespace())
    assert query.global_is_decoding()
    policy = PackedVerification(8)
    owner = SimpleNamespace(spec_agent=agent, cache_config=SimpleNamespace(max_batches=2), need_output=False,
                            dist_config=SimpleNamespace(dp=4, attn_tp=2, ep=8))
    policy.mixed_target[2] = torch.ones(17).numpy()
    policy.mixed_native = torch.ones(3).numpy()
    policy.finish_warmup(owner)
    assert policy.draft[2] == 7.
    assert policy.local_costs[2][[0, 6, 14]].tolist() == [1.25, 2., 3.]
    assert policy.mixed_draft[2] == 11.  # padded transformer + head
    assert policy.mixed_target[2][2] == 2.25  # target + local selector + two KV rows
    assert policy.mixed_target[2][8] == 3.  # eight KV rows
    assert policy.mixed_native[2] == 4.
    assert not policy.ep_refill


@pytest.mark.parametrize('rank', [0, 1])
def test_draft_head_separates_padded_projection_and_owner_selection(monkeypatch, rank):
    from lmdeploy.pytorch.spec_decode.proposers import dflash

    seen = []
    proposer = dflash.DFlash(SimpleNamespace(enable_adaptive_verification=True, num_speculative_tokens=7), device='cpu')
    proposer._draft_model = lambda: SimpleNamespace(select_proposal=lambda *a, **kw: seen.append('select'))

    def project(*args):
        seen.append('project')
        return torch.ones(2, 7, 4), torch.ones(2, 7, 8)

    def measure(fn):
        fn()
        return 2. if seen[-1] == 'project' else 3.

    proposer._project_masks = project
    monkeypatch.setattr(dflash, 'get_tp_world_rank', lambda _: (2, rank))
    monkeypatch.setattr(dflash, 'median_latency', measure)
    costs = proposer.profile_head(torch.ones(1, 16, 4), 2, 7)
    assert costs == (2., 3. if rank == 0 else 0.)
    assert ('select' in seen) == (rank == 0)


@pytest.mark.parametrize('dp,graphs', [(1, False), (1, True), (4, True), (8, False)])
def test_decode_prices_only_materialized_kv_rows(dp, graphs):
    from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence

    policy = PackedVerification(8)
    if graphs:
        policy.batches, policy.graphs = (1,), (8,)
    policy.target[False, 1] = np.ones(9)
    policy.native[False, 1] = 1.
    policy.mixed_target[1] = np.ones(9)
    policy.mixed_native = np.ones(2)
    spec = SimpleNamespace(profile_costs={(1, 8): .5}, mixed_profile_costs={(1, 8): .5},
                           projection_costs={(1, 8): .5}, selector_costs={(1, 8): 0.},
                           context_costs={(1, 1): 1., (1, 8): 8.})
    dist = SimpleNamespace(dp=dp, attn_tp=1, ep=dp)
    owner = SimpleNamespace(spec_agent=spec, cache_config=SimpleNamespace(max_batches=1),
                            dist_config=dist, need_output=False, rank=0)
    policy.finish_warmup(owner)
    owner.need_output = True
    inputs = make_dummy_inputs(1, 8, True)
    inputs.is_dummy = False
    remaining = torch.tensor([8])
    prior = torch.full((1, 7), .6)
    confidence = DraftConfidence(prior, *DraftConfidence.stage(prior, remaining, 1))
    extra = SimpleNamespace(draft_confidence=confidence, draft_features=prior)
    plan = policy.prepare(owner, inputs, extra, SimpleNamespace(num_appendable_ids=remaining))
    # Delivered tokens / ms for V = 0,1,2,3: 1/3, 1.6/4, 1.96/5, 2.176/6.
    # Charging eight context rows at every V would always choose V=7.
    assert plan.budget == 1
    if dp > 1:
        assert plan.mixed_budgets == [1]
    if dp > 1 and graphs:
        from lmdeploy.pytorch.spec_decode.packed_verification import DecodeTiming
        policy.timing = DecodeTiming()
        meta = SimpleNamespace(is_decoding=torch.ones(dp), is_dummy=torch.zeros(dp),
                               batch_size=torch.ones(dp, dtype=torch.long), num_tokens=torch.full((dp,), 8))
        plan.resolve(inputs, meta, torch.tensor([plan.values()] * dp))
        assert policy.timing.previous[1] == pytest.approx(4.)
    policy.reset()
    assert not policy.local_costs


@pytest.mark.parametrize('graphs,selector', [(True, 4.), (False, 3.)])
def test_selector_and_context_follow_different_execution_grids(monkeypatch, graphs, selector):
    policy = PackedVerification(8)
    if graphs:
        policy.batches, policy.graphs = (2, 4), (16, 32)
    policy.mixed_native = np.ones(5)
    policy.mixed_target[3] = np.ones(25)
    monkeypatch.setattr(policy, 'warmup_native_live', lambda *args: None)
    query = {(2, 8): 1., (4, 8): 1.}
    spec = SimpleNamespace(profile_costs=query, projection_costs=query, mixed_profile_costs=query,
                           selector_costs={(2, 8): 2., (4, 8): 4.},
                           context_costs={(b, w): b * w for b in (2, 4) for w in (1, 8)})
    owner = SimpleNamespace(spec_agent=spec, cache_config=SimpleNamespace(max_batches=4), need_output=False,
                            dist_config=SimpleNamespace(dp=4, attn_tp=2, ep=8))
    policy.finish_warmup(owner)
    # For B=3 the selector replays B=4 even in a global prefill round,
    # while context materialization writes exactly 3 + V rows.
    np.testing.assert_allclose(policy.local_costs[3], selector + np.arange(3, 25))
    np.testing.assert_allclose(policy.mixed_target[3][3:], 1. + selector + np.arange(3, 25))
    assert policy.mixed_native[3] == 1. + selector + 24


@pytest.mark.parametrize('dp,expected', [(1, 43.), (4, 44.)])
def test_draft_projection_charges_only_projected_rows(monkeypatch, dp, expected):
    policy = PackedVerification(8)
    policy.batches, policy.graphs = (2, 4), (16, 32)
    policy.mixed_native = np.ones(5)
    monkeypatch.setattr(policy, 'warmup_native_live', lambda *a: None)
    costs = {(2, 8): 20., (4, 8): 40.}
    spec = SimpleNamespace(profile_costs=costs, mixed_profile_costs=costs,
                           projection_costs={(2, 8): 2., (4, 8): 4.}, selector_costs={(2, 8): 0.},
                           context_costs={(2, 1): 0., (2, 8): 0.})
    owner = SimpleNamespace(spec_agent=spec, cache_config=SimpleNamespace(max_batches=4),
                            dist_config=SimpleNamespace(dp=dp, attn_tp=1, ep=dp), need_output=False)
    policy.finish_warmup(owner)
    assert policy.draft[3] == expected


@pytest.mark.parametrize('dp', [1, 4])
@pytest.mark.parametrize('batches', [(1, 2, 4), (4,)])
def test_target_projection_charges_live_rows_after_graph_replay(monkeypatch, dp, batches):
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
    from lmdeploy.pytorch.spec_decode import packed_verification as module

    agent = _agent()
    agent.cache_config.cudagraph_capture_batch_sizes = list(batches)
    agent.dist_config = SimpleNamespace(dp=dp, world_size=dp)
    agent.device = 'cpu'
    agent.make_dummy_meta = None
    agent.model_config.vocab_size = 128
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda batch, **kw: make_dummy_inputs(batch, 8, True))
    agent._decode_warmup_variants = lambda: ({'kpool_all_fit': False}, {'kpool_all_fit': True})
    meta = SimpleNamespace()
    agent.patched_model.get_meta = lambda: meta
    elapsed = [0.]
    projected = []

    def forward(query, **kwargs):
        assert query.input_ids.numel() == query.packed_graph_shape[1]
        elapsed[0] += 1.  # One ms of decoder work for every capture.
        return {'hidden_states': torch.zeros(1, query.input_ids.numel(), 4)}

    def project(hidden):
        rows = hidden.size(-2)
        projected.append(rows)
        elapsed[0] += rows  # Linear synthetic LM Head cost.

    def measure(run):
        start = elapsed[0]
        run()
        return elapsed[0] - start

    def build_meta(inputs, counts):
        inputs.dp_meta = DPMeta(dp_token_counts=tuple(counts))

    monkeypatch.setattr(ModelInputs, 'build_dp_meta', build_meta)
    monkeypatch.setattr(module, 'median_latency', measure)
    agent._forward_impl = forward
    agent.get_logits = project
    agent.spec_agent = SimpleNamespace(update_main_model_outputs=lambda out, _: (out['hidden_states'], {}))
    policy = PackedVerification(8)
    policy._warmup_graph_target(agent, batches)

    prior = np.full((3, 7), .6)
    available = np.full(3, 7)
    draft = np.full(5, 2.)
    for fit in (False, True):
        target = policy.target[fit, 4]
        # Six live rows replay eight decoder rows. DP1 projects only six;
        # DP still projects the shared padded rows.
        assert target[6] == (7. if dp == 1 else 9.)
        assert target[8] == 9.
        # An underfilled custom capture also needs the three-anchor price.
        assert target[3] == (4. if dp == 1 else 5.)
        budget = module.choose_budget(prior, available, draft, target)
        assert budget == (3 if dp == 1 else 1)
    if batches == (4,):
        assert (1 in projected) == (dp == 1)


@pytest.fixture
def eager_profile(monkeypatch):
    agent = _agent()
    agent.cache_config.max_batches = 4
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.device = 'cpu'
    agent.make_dummy_meta = None
    agent.model_config.vocab_size = 128
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda batch, **kw: make_dummy_inputs(batch, 8, True))
    agent.patched_model.backend_config = SimpleNamespace(eager_mode=True)
    agent.state_cache_engine = SimpleNamespace(allocation=SimpleNamespace(pools=[]))
    agent._decode_warmup_variants = lambda: ({},)
    policy = PackedVerification(8)
    seen = set()

    def measure(agent, query, overrides):
        lengths = query.packed_q_lengths
        batch = (query.seq_length if lengths is None else lengths).numel()
        tokens = query.input_ids.numel()
        seen.add((batch, tokens, lengths is None))
        return 100. if lengths is None else float(batch + tokens)

    monkeypatch.setattr(policy, '_measure_target', measure)
    policy.warmup_target(agent, [4, 2, 1])
    return policy, seen


def test_eager_prices_same_tokens_at_different_occupancies(eager_profile):
    policy, seen = eager_profile
    assert {(2, 8, False), (4, 8, False)} <= seen
    assert policy.target[False, 2][8] == 10.
    assert policy.target[False, 4][8] == 12.


def test_eager_full_block_charges_native_not_packed(eager_profile):
    policy, seen = eager_profile
    assert (1, 8, True) in seen
    assert policy.target[False, 1][8] == 100.
    policy.draft = np.ones(5)
    inputs = make_dummy_inputs(1, 8, True)
    inputs.is_dummy = False
    prior = torch.ones(1, 7)
    conf = SimpleNamespace(budget_inputs=lambda _: (prior.numpy(), np.array([7])), current=prior)
    extra = SimpleNamespace(draft_confidence=conf, draft_features=prior)
    agent = SimpleNamespace(rank=0, need_output=True, dist_config=SimpleNamespace(attn_tp=1, dp=1))
    plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=torch.tensor([8])))
    assert plan.budget == 6
    plan.pack(inputs, local=True)
    assert not plan.full_block
