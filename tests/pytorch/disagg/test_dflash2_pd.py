# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 handoff from Prefill through the first Decode verification."""
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, MigrationRequest, PDHandoff, PDProposal
from lmdeploy.pytorch.disagg.messages import PDTransferResult
from lmdeploy.pytorch.disagg.schema import execution_schema
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs


@pytest.mark.parametrize('dp,tp', [(4, 1), (4, 2), (8, 1)])
@pytest.mark.parametrize('pcg', [None, 8192])
@pytest.mark.parametrize('adaptive', [False, True])
def test_dflash2_pd_roles(monkeypatch, tmp_path, dp, tp, adaptive, pcg):
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.engine.config_builder import ConfigBuilder

    # Exercise the real config builder with synthetic checkpoint metadata.
    target = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next'), is_gated_delta=True,
                             state_cache_is_indexed=True, enable_replayssm=False, dtype=torch.bfloat16,
                             quant_config=SimpleNamespace(quant_method='fp8'), num_layers=11,
                             llm_config=SimpleNamespace(num_hidden_layers=45, hidden_size=4096, vocab_size=154880))
    draft = SimpleNamespace(states_shapes=[], dtype=torch.bfloat16)
    draft.hf_config = SimpleNamespace(
        architectures=['DFlash2DraftModel'], head_dim=128, hidden_size=4096, vocab_size=154880, num_target_layers=45,
        num_hidden_layers=5, layer_types=['sliding_attention'] * 5, sliding_window=1024, is_causal=False,
        dflash_config=dict(block_size=8, target_layer_ids=[5, 14, 24, 33, 42], mask_token_id=154856,
                           conv_kernel_size=2, conv_group_size=2, selector_rank=3, selector_top_k=8))
    monkeypatch.setattr(ModelConfig, 'from_pretrained', lambda path, **kw: draft if kw['is_draft_model'] else target)
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    spec = SpeculativeConfig(method='dflash', model=str(tmp_path), num_speculative_tokens=7,
                             enable_adaptive_verification=adaptive)
    draft.hf_config.to_dict = lambda: dict(architectures=draft.hf_config.architectures)
    schemas = {}
    for role in (EngineRole.Prefill, EngineRole.Decode):
        engine = PytorchEngineConfig(dp=dp, ep=dp * tp, tp=tp, dp_rank=dp - 1, role=role,
                                     distributed_executor_backend='ray', piecewise_cudagraph_max_tokens=pcg,
                                     moe_backend='deepgemm_mega_moe', migration_backend=MigrationBackend.Mooncake,
                                     enable_prefix_caching=True, prefix_cache_state_budget=16, max_batch_size=16,
                                     prefill_save_alignment=1024)
        dist = ConfigBuilder.build_dist_config(engine)
        cache = ConfigBuilder.build_cache_config(engine)
        result = ConfigBuilder.build_specdecode_config('target', spec, engine, cache, dist)
        assert result.enable_adaptive_verification == adaptive and result.cache_config.role == role
        strategy = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), result).build_sequence_strategy()
        assert strategy.recompute_blocks == (0 if role == EngineRole.Prefill else 1)
        assert result.dist_config == dist and dist.attn_tp == dist.mlp_tp == tp
        assert cache.dflash2_piecewise == (pcg is not None) and not result.cache_config.dflash2_piecewise
        assert dist.world_size == dp * tp and dist.dp_rank == dp - 1 and dist.moe_tp == 1
        target.hf_config.to_dict = lambda path=role.name: dict(_name_or_path=path, model_type='glm5_next')
        schemas[role] = execution_schema(target, cache, tp, [], [], result)
        with pytest.raises(ValueError, match='Mooncake TE'):
            ConfigBuilder.build_specdecode_config('target', spec, engine, replace(cache, migration_backend=None), dist)
        # Isolate PD admission from MegaMoE's own topology restrictions.
        small = replace(engine, dp=2, tp=2, dp_rank=0, ep=4, moe_backend='default')
        with pytest.raises(ValueError, match='DFlash PD requires .*EP8'):
            ConfigBuilder.build_specdecode_config('target', spec, small, cache, ConfigBuilder.build_dist_config(small))

    schema = schemas[EngineRole.Prefill]
    assert schema == schemas[EngineRole.Decode]
    assert schema != execution_schema(target, cache, 1 if tp == 2 else 2, [], [], result)
    for change in (dict(enable_adaptive_verification=not adaptive), dict(num_speculative_tokens=6)):
        assert schema != execution_schema(target, cache, tp, [], [], replace(result, **change))


@pytest.fixture
def factory():
    spec = SimpleNamespace(method='dflash', num_speculative_tokens=7)
    return ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), spec)


def scheduler(factory, role, pages=8):
    cache = CacheConfig(max_batches=2, block_size=64, num_gpu_blocks=pages, num_cpu_blocks=0, role=role)
    return Scheduler(SchedulerConfig(max_batches=2, max_session_len=128), cache,
                     SequenceMeta(64, strategy=factory.build_sequence_strategy()))


def export(factory, prefill, tokens, anchor, drafts, proposal, session=1):
    source = prefill.add_session(session).add_sequence(tokens, preserve_cache=True)
    source.prepare_pd_prefill()
    strategy = factory.build_engine_strategy(prefill.cache_config, prefill.scheduler_config)
    prefill.block_manager.allocate(source, strategy.get_prealloc_size(False))
    source.sampling_param.random_seed = 42
    source.update_token_ids(np.array([anchor]), draft_token_ids=np.array(drafts),
                            mode=UpdateTokenMode.PREFILL, stop_pos=0)
    handoff = prefill.pd_coordinator.publish(source, 'schema', [], draft_token_ids=drafts, proposal=proposal)
    return source.num_blocks, PDHandoff.model_validate_json(handoff.model_dump_json())


def enqueue(decode, tokens, handoff, session=1):
    request = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='p',
                               remote_session_id=handoff.session_id, handoff=handoff)
    seq = decode.add_session(session).add_sequence(tokens, migration_request=request)
    owner = decode.pd_coordinator
    owner.enqueue_receive(seq)
    owner.receives[seq.seq_id].lease_deadline = monotonic() + 300
    return seq


@pytest.mark.parametrize('adaptive', [True, False])
def test_dflash2_pd_first_verification(factory, adaptive):
    from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector

    # Export a greedy and a sampled row, then verify them in reverse order.
    config = SimpleNamespace(vocab_size=16, hidden_size=8, dflash_config=dict(selector_rank=3, selector_top_k=2))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        selector = CandidateSelector(config, dtype=torch.float32)
        for param in selector.parameters():
            param.normal_(std=0.2)
        selected = selector.select(torch.randn(2, 7, 8), torch.randn(2, 7, 16),
                                   torch.tensor([8, 9]), torch.tensor([1., .8]), torch.tensor([True, False]),
                                   adaptive=adaptive)
    outputs = ARSpecExtraOutputs(draft_token_ids=selected[0], pd_candidate_ids=selected[1],
                                 pd_candidate_probs=selected[2], pd_features=selected[3] if adaptive else None)
    payload = outputs.to_numpy().to_tensor()
    prefill = scheduler(factory, EngineRole.Prefill)
    decode = scheduler(factory, EngineRole.Decode)
    rows = []
    for i in range(2):
        tokens = np.arange(8 + i)
        drafts = selected[0][i].tolist()
        _, handoff = export(factory, prefill, tokens, 8 + i, drafts, payload.pd_proposal(i), session=i)
        handoff.proposal.validate_for(drafts, 2, 16, adaptive)
        seq = enqueue(decode, tokens, handoff, session=100 + i)
        seq.sampling_param.max_new_tokens = (17, 4)[i]
        assert decode.schedule_migration() == [seq]
        seq.state.activate()
        result = PDTransferResult(transfer_id=handoff.transfer_id, status='completed')
        assert decode.pd_coordinator.finish_receive(seq, result) == 'ready'
        seq.state.deactivate()
        assert seq.num_new_tokens == 1
        rows.append(seq)

    rows.reverse()
    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.tensor(np.concatenate([s.token_ids for s in rows])),
                             history_lengths=torch.tensor([9, 8]))
    strategy = factory.build_model_agent_strategy()
    extra = strategy.make_extra_inputs(rows, inputs).to_device('cpu')
    policy = SimpleNamespace(estimator=AcceptanceEstimator(7, 'cpu'), step=5) if adaptive else None
    ids = torch.tensor([s.seq_id for s in rows])
    assert strategy.make_stopping_criteria(rows).num_appendable_ids.tolist() == [3, 16]
    extra.restore_pd(inputs, ids, policy)
    extra.proposal.validate(outputs.draft_token_ids.flip(0), inputs.input_ids.view(2, 8), inputs.history_lengths, ids)
    expected_q = torch.zeros(2, 7, 16).scatter_(-1, selected[1], selected[2])
    torch.testing.assert_close(extra.proposal.dense(16), expected_q.flip(0), rtol=0, atol=0)
    if adaptive:
        prior, available = extra.draft_confidence.budget_inputs(5)
        np.testing.assert_array_equal(prior, np.ones((2, 7)))
        assert available.tolist() == [2, 7]
        expected = policy.estimator.predict(outputs.pd_features.flip(0))
        torch.testing.assert_close(extra.draft_confidence.current, expected)
    else:
        assert extra.draft_confidence is None
    assert extra.pd_remaining is None


@pytest.mark.parametrize('prompt_len,p_pages,d_pages,finish', [
    (48, 1, 1, None), (49, 1, 2, None), (56, 1, 2, None), (57, 2, 2, None), (64, 2, 2, None),
    (64, 2, 1, 'length'), (64, 2, 1, 'stop'),
])
def test_dflash2_pd_reserves_anchor_pages(factory, prompt_len, p_pages, d_pages, finish):
    tokens = np.arange(prompt_len)
    proposal = PDProposal(candidate_ids=[[66]] * 7, candidate_probs=[[1.]] * 7)
    prefill = scheduler(factory, EngineRole.Prefill)
    pages, handoff = export(factory, prefill, tokens, 65, [66] * 7, proposal)
    assert pages == p_pages and len(handoff.block_ids) == 1

    for capacity in (1, 2):
        decode = scheduler(factory, EngineRole.Decode, capacity)
        seq = enqueue(decode, tokens, handoff)
        if finish == 'length':
            seq.sampling_param.max_new_tokens = 1
        elif finish == 'stop':
            seq.sampling_param.stop_words = [65]
        receive = decode.pd_coordinator.receives[seq.seq_id]
        if capacity < d_pages:
            assert not decode.schedule_migration()
            assert receive.logical_blocks is None
            assert decode.block_manager.get_num_free_gpu_blocks() == capacity
        else:
            assert decode.schedule_migration() == [seq]
            assert seq.num_blocks == d_pages
            assert len(receive.request.block_pairs) == 1


def test_dflash2_pd_chunked_replay_under_kv_pressure(factory):
    cache = CacheConfig(max_batches=2, block_size=64, num_gpu_blocks=10, num_cpu_blocks=0,
                        role=EngineRole.Decode, enable_prefix_caching=True, prefix_cache_block_aligned=True,
                        states_shapes=[((1,), torch.float32)], num_state_caches=4, max_prefill_token_num=128)
    decode = Scheduler(SchedulerConfig(max_batches=2, max_session_len=640), cache,
                       SequenceMeta(64, strategy=factory.build_sequence_strategy()))
    # Three old KV pages without a matching state checkpoint. A nine-page
    # replay fits only if the old pages can be reclaimed or shared as history.
    tokens = np.arange(9 * 64)
    old = decode.add_session(1).add_sequence(tokens[:3 * 64])
    decode.block_manager.allocate(old)
    decode.block_trie.allocate(old)
    cached = set(old.logical_blocks.get_real_blocks())
    decode.end_session(1)

    seq = decode.add_session(2).add_sequence(tokens[:64])
    seq.update_token_ids(tokens[64:], draft_token_ids=np.array([]), mode=UpdateTokenMode.PREFILL)
    seq.remote_prefill_cached_tokens = 0
    seq.state.release_paging_resources()
    assert decode.schedule(is_prefill=True).running == [seq]
    decode.activate_seqs([seq])
    assert cached.isdisjoint(seq.logical_blocks.get_real_blocks())
    for step in range(128, len(tokens), 128):
        seq.set_step(step)
        size = min(128, len(tokens) - step)
        assert decode.reserve_long_context_chunk(seq, size, is_last_chunk=step + size == len(tokens))
    assert seq.num_blocks == 9
    decode.end_session(2)
    decode.block_trie.clear()
    assert decode.block_manager.get_num_free_gpu_blocks() == cache.num_gpu_blocks


def test_dflash2_pd_budget_never_reads_back_device_tensors(factory):
    """A readback from a meta tensor would fail."""
    proposal = PDProposal(candidate_ids=[[1]] * 7, candidate_probs=[[1.]] * 7, features=[0.] * 7)
    seq = SimpleNamespace(pd_proposal=proposal, pd_prompt_tokens=None, num_new_tokens=1,
                          sampling_param=SimpleNamespace(max_new_tokens=2))
    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.ones(1, 8, dtype=torch.long))
    extra = factory.build_model_agent_strategy().make_extra_inputs([seq], inputs).to_device('meta')
    inputs.input_ids = inputs.input_ids.to('meta')
    inputs.history_lengths = torch.empty(1, device='meta', dtype=torch.long)
    policy = SimpleNamespace(step=4, estimator=SimpleNamespace(predict=torch.sigmoid))
    extra.restore_pd(inputs, torch.empty_like(inputs.history_lengths), policy)
    assert extra.draft_confidence.current.device.type == 'meta'
    assert extra.draft_confidence.budget_inputs(4)[1].tolist() == [0]


@pytest.mark.parametrize('reverse', [False, True])
def test_dflash2_pd_rejects_inconsistent_batches(factory, reverse):
    inputs = SimpleNamespace(is_decoding=True, input_ids=torch.ones(2, 8, dtype=torch.long))
    fixed = PDProposal(candidate_ids=[[1]] * 7, candidate_probs=[[1.]] * 7)
    adaptive = fixed.model_copy(update=dict(features=[0.] * 7))
    for other, reason in ((None, 'Missing PD proposal'), (adaptive, 'Mixed PD verification')):
        rows = [SimpleNamespace(pd_proposal=fixed), SimpleNamespace(pd_proposal=other)]
        if reverse:
            rows.reverse()
        with pytest.raises(ValueError, match=reason):
            factory.build_model_agent_strategy().make_extra_inputs(rows, inputs)


@pytest.mark.parametrize('ids,probs,features', [
    ([1, 1], [.5, .5], [0.]),
    ([1, 16], [.5, .5], [0.]),
    ([1, 2], [0., 1.], [0.]),
    ([1, 2], [1e-100, 1.], [0.]),
    ([1, 2], [.9, .9], [0.]),
    ([1, 2], [float('nan'), .5], [0.]),
    ([1, 2], [.5, .5], None),
    ([1, 2], [.5, .5], [float('inf')]),
    ([1, 2], [.5, .5], [1e100]),
    ([1, 2], [.5, .5], [float('nan')]),
    ([1, 2], [.5, .5], []),
])
def test_invalid_pd_proposal(ids, probs, features):
    proposal = PDProposal(candidate_ids=[ids], candidate_probs=[probs], features=features)
    with pytest.raises(ValueError, match='Invalid PD'):
        proposal.validate_for([1], 2, 16, True)


@pytest.mark.parametrize('peer_ready', [False, True])
def test_dflash2_pd_intermediate_chunk_obeys_global_plan(monkeypatch, peer_ready):
    import asyncio
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent import agent as module
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.block_parallel import BlockDraftStepPlan
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    dist = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=2, dp=4))
    monkeypatch.setattr(module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist))
    step = BlockDraftStepPlan((1,) * 4, (False, peer_ready, False, False), False)
    inputs = SimpleNamespace(is_chunk=True, is_last_chunk=False, is_first_chunk=True, is_dummy=False,
                             is_decoding=False, logits_indices=None, seq_length=torch.tensor([4]),
                             input_ids=torch.arange(4)[None], dp_meta=SimpleNamespace(block_plan=step),
                             ssm_state_meta=object(), state_offsets=torch.tensor([1]))
    agent = module.BaseModelAgent.__new__(module.BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.cache_config = SimpleNamespace(role=EngineRole.Prefill)
    agent.ssm_state_cursor = Mock()
    agent._prepare_inputs_prefill = lambda inputs, _: inputs
    agent._prepare_dp_v1 = AsyncMock(return_value=(inputs, False))
    agent._push_output = Mock()
    agent._async_model_forward = AsyncMock(side_effect=RuntimeError('normal forward'))
    aux = torch.randn(1, 4, 6)
    agent.async_forward = AsyncMock(return_value=dict(hidden_states=aux[:, :, :2], aux_hidden_states=aux))
    spec = agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    spec.method, spec.packed_verification, spec._enabled = 'dflash', None, True
    spec.specdecode_config = SimpleNamespace(target_layer_ids=(0, 1, 2))
    spec.draft_context, spec.proposer, spec.cache_engine = nullcontext, Mock(), object()
    extra = ARSpecExtraInputs()
    work = agent._async_step(inputs, extra_inputs=extra, sampling_inputs=Mock(),
                             cache_inputs=CacheCheckpointInputs(ssm_state_access_id=17))
    if peer_ready:
        with pytest.raises(RuntimeError, match='normal forward'):
            asyncio.run(work)
        agent.async_forward.assert_not_called()
        return
    asyncio.run(work)
    spec.proposer.materialize_context.assert_called_once_with(inputs, extra, spec.cache_engine)
    assert extra.target_hidden_states is aux
    agent.ssm_state_cursor.advance.assert_called_once()
    output, = agent._push_output.call_args.args
    assert output.ssm_state_access_id == 17 and output.next_token_ids is None
