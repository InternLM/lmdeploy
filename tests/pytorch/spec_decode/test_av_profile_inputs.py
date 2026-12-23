# Copyright (c) OpenMMLab. All rights reserved.
"""AV cost measurements must exercise valid cache reads and state writes."""
from types import SimpleNamespace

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


def test_mixed_target_uses_global_prefill_and_local_decode_without_graph_padding(monkeypatch):
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs

    policy = PackedVerification(8)
    agent = _agent()
    agent.cache_config.max_batches = 4
    agent.dist_config = SimpleNamespace(dp=4, world_size=8)
    agent.device = 'cpu'
    agent.make_dummy_meta = None
    agent.model_config.vocab_size = 128
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda batch, **kw: _inputs(batch))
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
        assert (query.packed_q_lengths is None) == (tokens == batch * 8)
        seen.append((batch, tokens))
        return float(tokens) if query.packed_q_lengths is not None else batch * 5.

    monkeypatch.setattr(ModelInputs, 'build_dp_meta', build_meta)
    monkeypatch.setattr(policy, '_measure_target', measure)
    policy._warmup_mixed_target(agent, [4, 2, 1])
    assert (4, 4) in seen and (4, 32) in seen
    # Three real requests, eleven tokens. Neither dimension may round up
    # to the next capture bucket. The native route has a distinct cost.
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
    agent.specdecode_config = SimpleNamespace(enable_adaptive_verification=True)
    agent.model_config = SimpleNamespace(vocab_size=4, dtype=torch.float32)
    agent.make_dummy_meta = None
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda *a, **kw: query)
    agent.proposer = SimpleNamespace(
        model=SimpleNamespace(get_capture_batch_sizes=lambda: [2]),
        get_warmup_plan=lambda *a: SimpleNamespace(cases=[case]),
        get_target_hidden_size=lambda _: 4, materialize_context=lambda *a: 2.,
        prepare_warmup_forward=lambda *a: query, profile_head=lambda *a: 3.)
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
    policy.finish_warmup(owner)
    assert policy.draft[2] == 10.
    assert policy.mixed_draft[2] == 14.
    assert not policy.ep_refill
