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
