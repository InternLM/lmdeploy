# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for DSpark checkpoint ownership, sampling, transfers and
graph reuse."""
import asyncio
from collections import deque
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs
from lmdeploy.pytorch.model_inputs import (
    BuildModelContext,
    SpecModelBuildContext,
    StepContextManager,
)
from lmdeploy.pytorch.models.deepseek_v41 import dspark
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.embedding import ParallelLMHead
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecExtraOutputs,
    ARSpecModelAgentStrategy,
)
from tests.pytorch.model.test_deepseek_v41_dspark import (
    _build_synthetic_dspark_model,
    _make_tiny_v41_bundled_hf_config,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _empty_module(cls):
    """Construct just the module registry for focused V4.1 method tests."""
    with patch.object(cls, '__init__', nn.Module.__init__):
        return cls()


@pytest.mark.parametrize('ep,hook', [(1, False), (4, False), (8, False), (4, True), (8, True)])
def test_draft_local_manifest(ep, hook):
    """Require only this stage's owned expert pairs, retaining all shared
    projections."""
    draft = _empty_module(dspark.DeepseekV41DSparkModel)
    draft.num_stages = 3
    draft.confidence_head = nn.Identity()
    draft.quantization_config = {}
    draft.args = SimpleNamespace(n_routed_experts=128)
    draft.layers = []
    count = 128 // ep
    for sid in range(draft.num_stages):
        rank = (ep - sid - 1) % ep
        experts = SimpleNamespace(ep_size=ep, expert_offset=rank * count,
                                  gate_up=SimpleNamespace(num_local_experts=count))
        if hook:
            experts.expert_offset = 0
            experts.owns_expert = lambda eid, rank=rank: eid % ep == rank
        draft.layers.append(SimpleNamespace(ffn=SimpleNamespace(experts=experts)))
    expected = draft.expected_checkpoint_weight_names()
    assert len(expected) == 2401 - 3 * (128 - count) * 6
    for sid, layer in enumerate(draft.layers):
        assert f'mtp.{sid}.ffn.shared_experts.w1.scale' in expected
        offset = layer.ffn.experts.expert_offset
        for eid in range(128):
            owned = (eid % ep == (ep - sid - 1) % ep) if hook else offset <= eid < offset + count
            for proj in ('w1', 'w2', 'w3'):
                for kind in ('weight', 'scale'):
                    key = f'mtp.{sid}.ffn.experts.{eid}.{proj}.{kind}'
                    assert (key in expected) == owned
                    local = f'mtp.{sid}.ffn.experts.{eid - offset}.{proj}.{kind}'
                    assert draft.local_weight_update_key(key) == (local if owned else None)


@pytest.mark.parametrize('experts,count', [(4, 169), (128, 2401)])
def test_draft_empty_init_manifest(experts, count):
    """Verify complete-load validation against the actual expert layout after
    level-2 sleep."""
    config = _make_tiny_v41_bundled_hf_config(dspark_n_routed_experts=experts, quantized=True)
    spec = SpecModelBuildContext(target_aux_hidden_state_layers=(5, 6, 7),
                                 speculative_mask_token_id=254)
    ctx = BuildModelContext(enable_deterministic=True, spec_model_ctx=spec)
    with build_model_context(ctx):
        draft = dspark.DeepseekV41DSparkModel(
            dspark.prepare_v41_dspark_hf_config(config), StepContextManager(ctx), device='meta')
    draft.on_sleep(2)
    expected = draft.expected_checkpoint_weight_names()
    assert len(expected) == count
    draft.begin_weight_update()
    draft._loaded_checkpoint_keys.update(expected - {'mtp.2.confidence_head.proj.weight'})
    with pytest.raises(RuntimeError, match='Missing 1 .*confidence_head'):
        draft.process_weights_after_loading()
    assert draft.confidence_head is not None and not draft._weights_materialized


@pytest.mark.parametrize('tp,initialized', [(1, True), (2, False)])
def test_noncollective_proposal_seed(monkeypatch, tp, initialized):
    """Keep single-rank and pre-distributed construction independent of process
    groups."""
    monkeypatch.setattr(dspark, 'get_tp_world_rank', lambda layer: (tp, 0))
    monkeypatch.setattr(dist, 'is_initialized', lambda: initialized)
    no_group = Mock(side_effect=AssertionError('unexpected group lookup'))
    monkeypatch.setattr(dspark, 'get_dist_group', no_group)
    with patch.object(dist, 'broadcast') as broadcast:
        for seed in (1, 2**64 - 1):
            with patch.object(torch, 'initial_seed', return_value=seed):
                assert dspark._init_proposal_seed(True) == 0xD5A4C0DE
                assert dspark._init_proposal_seed(False) == seed
        broadcast.assert_not_called()


@requires_cuda
def test_greedy_prefill_ignores_target_temperature():
    """Exercise actual greedy Markov sampling without materializing proposal
    probabilities."""
    with torch.random.fork_rng(devices=[0]):
        draft, _, _ = _build_synthetic_dspark_model('cuda', sample_method='greedy')
        assert draft._proposal_seed == 0xD5A4C0DE
        width = draft.dspark_draft_query_len
        hidden = torch.randn(1, 3 * width, draft.args.dim, dtype=draft.dtype, device='cuda')
        ids = torch.arange(3 * width, device='cuda').reshape(1, -1)
    policy = SimpleNamespace(max_top_k=8, temperature=torch.tensor([.4, .9], device='cuda'),
                             top_k=None, has_greedy=False)
    expected, _, _ = draft.sample_proposal(hidden[:, :2 * width], ids[:, :2 * width])
    with patch.object(draft, 'sample_proposal', wraps=draft.sample_proposal) as sample:
        tokens, _, probs = dspark.sample_dspark_from_inputs(
            draft, {'hidden_states': hidden}, SimpleNamespace(input_ids=ids), policy, 2,
            is_decoding_step=False)
    assert torch.equal(tokens, expected) and probs is None
    assert sample.call_args.kwargs.keys() == {'sync_output'}
    assert draft._sample_probs_f32 is draft._proposal_z is draft._proposal_gather is None


def _transfer_agent():
    """Use real asynchronous copies and a small pinned memory pool."""
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent._out_que = asyncio.Queue()
    agent._pending_h2d_transfers = deque()
    agent._d2h_stream = torch.cuda.Stream()
    agent.cache_config = SimpleNamespace(max_batches=4)
    agent.dist_config = SimpleNamespace(dp=1)
    agent._reset_d2h_buffers()
    return agent


@requires_cuda
@pytest.mark.parametrize('drafts', [False, True])
def test_pinned_verified_lengths_toggle(drafts):
    """Exercise both pool size transitions, same-size reuse and delayed CPU
    serialization."""
    agent = _transfer_agent()
    previous = None
    published = []
    for i, has_lengths in enumerate((False, True, True, False, False, True)):
        batch = 3 - i % 2
        ids = torch.arange(batch * (3 if drafts else 1), device='cuda') + i
        if drafts:
            ids = ids.view(batch, 3)
        extra = ARSpecExtraOutputs(ids[:, 1:]) if drafts else None
        lengths = torch.full((batch,), i, dtype=torch.int32, device='cuda') if has_lengths else None
        packet = BatchedOutputs(ids, torch.zeros(batch, dtype=torch.bool, device='cuda'),
                                torch.arange(batch, device='cuda'), extra_outputs=extra,
                                verified_lengths=lengths)
        agent._push_output(packet)
        buffers, pool, size, has_drafts, has_vlen = agent._d2h_slots[id(packet)]
        assert (size, has_drafts, has_vlen) == (batch, drafts, has_lengths)
        assert len(buffers) == 3 + drafts + has_lengths
        assert all(buf.is_pinned() for buf in buffers)
        if previous is not None:
            assert (previous is buffers) == (len(previous) == len(buffers))
        out = asyncio.run(agent.get_output_async())
        assert pool[-1] is buffers and not agent._d2h_slots
        previous = buffers
        assert torch.equal(out.next_token_ids, ids.cpu())
        assert out.stop_pos.device.type == out.stopped.device.type == 'cpu'
        if drafts:
            assert extra.draft_token_ids.is_cuda
            assert torch.equal(out.extra_outputs.draft_token_ids, ids[:, 1:].cpu())
        if has_lengths:
            assert out.verified_lengths.device.type == 'cpu'
            assert out.verified_lengths.data_ptr() != buffers[-1].data_ptr()
            published.append((out, lengths.cpu()))
        else:
            assert out.verified_lengths is None
    for out, expected in published:
        assert torch.equal(out.verified_lengths, expected)
        assert out.to_numpy().verified_lengths.tolist() == expected.tolist()


@requires_cuda
@pytest.mark.parametrize('device,shape', [('cuda', (2, 1)), ('cpu', (2,))])
def test_verified_lengths_fallback(device, shape):
    """Reject malformed or cross-device lengths before taking a pool slot."""
    agent = _transfer_agent()
    ids = torch.arange(2, device='cuda')
    lengths = torch.ones(shape, device=device, dtype=torch.int32)
    packet = BatchedOutputs(ids, ids.bool(), ids, verified_lengths=lengths)
    ready = torch.cuda.Event()
    ready.record()
    assert agent._stage_decode_output(packet, ready) is ready
    assert not agent._d2h_slots
    agent._out_que.put_nowait((packet, ready))
    out = asyncio.run(agent.get_output_async())
    assert torch.equal(out.verified_lengths, lengths.cpu())


@requires_cuda
@pytest.mark.parametrize('rank,reduce,triton', [
    (0, True, True), (1, True, True), (0, False, True), (0, True, False),
])
def test_proposal_gather_allocation(monkeypatch, rank, reduce, triton):
    """Reserve full TP gather space only for the sharded Triton sampler's
    receiver."""
    draft = _empty_module(dspark.DeepseekV41DSparkModel)
    head = _empty_module(ParallelLMHead)
    head.tp, head.rank, head.all_reduce, head.vocab_size_padded = 2, rank, reduce, 16
    draft.markov_head = SimpleNamespace(markov_w2=head)
    draft._dspark_ops = SimpleNamespace(supports_triton_kernels=triton)
    config = SimpleNamespace(dspark=SimpleNamespace(draft_sample_method='probabilistic'))
    agent = SimpleNamespace(specdecode_config=config, proposer=SimpleNamespace(model=draft),
                            num_spec_tokens=5, device='cuda:0',
                            cache_config=SimpleNamespace(max_batches=4),
                            model_config=SimpleNamespace(vocab_size=31),
                            _draft_probs_scratch=None)
    monkeypatch.setattr(dspark, 'get_tp_world_rank', lambda layer: (2, rank))
    dspark.alloc_dspark_draft_probs_scratch(agent)
    assert (agent._draft_probs_scratch is None) == (rank != 0)
    assert hasattr(draft, '_proposal_z') == triton
    if triton and reduce and rank == 0:
        assert draft._proposal_gather.shape == (2 * 4 * 5, 16)
        assert draft._proposal_z.shape == (4 * 5, 16)
        view = draft._sampling_buffer('_proposal_gather', 10, 16, torch.device(agent.device))
        assert view.data_ptr() == draft._proposal_gather.data_ptr()
    else:
        assert not hasattr(draft, '_proposal_gather')


def _graph_agent(device='cpu'):
    """Build a small target/draft pair with V4.1 storage and real shared-module
    rebinding."""
    target = _empty_module(DeepseekV41ForCausalLM)
    target._prepare_replay_graphs = False
    target.embed = nn.Embedding(2, 2, device=device)
    target.head = nn.Linear(2, 2, bias=False, device=device)
    target.register_buffer('hilo', torch.ones(2, 2, device=device), persistent=False)
    target.commit_weight_update = Mock()
    draft = _empty_module(dspark.DeepseekV41DSparkModel)
    draft.proj = nn.Linear(2, 2, bias=False, device=device)
    draft.sync_shared_target_weights(target)
    draft._ctx_mat_graphs = {1: object()}
    draft._ctx_mat_bufs = {'hidden': torch.ones(1, 2, device=device)}

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.dist_config = SimpleNamespace(world_size=1)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.patched_model = SimpleNamespace(get_model=lambda: target,
                                          _full_graph_runners={1: object()})
    runner = SimpleNamespace(get_model=lambda: draft, _full_graph_runners={1: object()})
    agent.spec_agent = SimpleNamespace(get_model=lambda: draft, shares_target_weights=True,
                                       proposer=SimpleNamespace(model=runner))
    agent._prepare_and_validate_updated_modules = Mock()
    agent._finalize_updated_modules = lambda: draft.sync_shared_target_weights(target)
    agent._reset_live_weight_state = Mock()
    agent.reset_graph_runner = Mock(side_effect=draft.clear_context_materialize_graphs)
    agent.warmup = Mock()
    return agent, target, draft


@requires_cuda
def test_awake_stable_graph_observes_new_weights():
    """Replay genuine CUDA graphs over both updated modules and check request
    state is reset."""
    agent, target, draft = _graph_agent('cuda')
    target_graph, draft_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(target_graph):
        target_result = target.head.weight + target.hilo
    with torch.cuda.graph(draft_graph):
        draft_result = draft.proj.weight + draft.get_output_head().weight
    agent.patched_model._full_graph_runners[1] = target_graph
    agent.spec_agent.proposer.model._full_graph_runners[1] = draft_graph
    agent._drain_weight_streams()
    with torch.no_grad():
        target.head.weight.fill_(3)
        draft.proj.weight.fill_(4)
        target.hilo.fill_(5)
    agent._finalize_updated_weights()
    agent.reset_graph_runner.assert_not_called()
    agent.warmup.assert_not_called()
    agent._reset_live_weight_state.assert_called_once_with()
    target.commit_weight_update.assert_called_once_with()
    assert draft._ctx_mat_graphs and not draft._defer_context_graph_reset
    target_graph.replay()
    draft_graph.replay()
    assert target_result.eq(8).all() and draft_result.eq(7).all()


@requires_cuda
def test_graph_reuse_primes_only_invalidated_tail():
    """Keep full graphs while rebuilding an invalidated prefill replay pool."""
    agent, target, _ = _graph_agent()
    agent.stream = torch.cuda.Stream()
    target.get_replay_tail_warmup_shape = Mock(return_value=(1, 1536))
    agent._make_prefill_warmup_inputs = Mock()
    agent._forward_impl = Mock()
    agent._finalize_updated_weights()
    agent.reset_graph_runner.assert_not_called()
    agent.warmup.assert_not_called()
    agent._make_prefill_warmup_inputs.assert_called_once_with(1, 1536)
    agent._forward_impl.assert_called_once_with(agent._make_prefill_warmup_inputs.return_value)


@pytest.mark.parametrize('change', [
    'before_finalize', 'target', 'draft', 'alias', 'stride', 'shape', 'packed', 'impl',
    'humming', 'engram',
    'peer', 'context', 'missing_buffers', 'uncaptured', 'inactive', 'sleeping', 'eager', 'dirty',
])
def test_graph_refresh_fallback(change):
    """Reset on storage changes, incomplete state or ineligible runners."""
    agent, target, draft = _graph_agent()
    draft.proj._packed_fp8_weight = torch.ones(2, 2)
    draft.proj.impl = SimpleNamespace(_packed_s=torch.ones(2),
                                      _humming=SimpleNamespace(_ws2_1=torch.ones(2)))
    target.embed.store = SimpleNamespace(uva_weight=torch.ones(2),
                                         _peer_handle=SimpleNamespace(w_ptrs=torch.ones(2)))
    if change == 'before_finalize':
        agent._drain_weight_streams()
        target.head.weight = nn.Parameter(target.head.weight.clone())
    elif change == 'missing_buffers':
        draft._ctx_mat_bufs = None
    elif change in ('uncaptured', 'inactive'):
        agent.spec_agent.proposer.model._full_graph_runners.clear()
        if change == 'inactive':
            agent.patched_model._full_graph_runners.clear()
    elif change == 'sleeping':
        agent.state.is_sleeping = True
    elif change == 'eager':
        agent.backend_config = SimpleNamespace(eager_mode=True)
    elif change == 'dirty':
        agent._dirty_weight_roles = {0}
        agent._target_weights_touched = True

    def finalize():
        """Simulate independent post-load storage changes without modifying
        other inputs."""
        if change == 'target':
            target.head.weight = nn.Parameter(target.head.weight.clone())
        elif change == 'draft':
            draft.proj.weight = nn.Parameter(draft.proj.weight.clone())
        elif change == 'alias':
            draft.set_input_embeddings(nn.Embedding(2, 2))
        elif change == 'stride':
            target.hilo = target.hilo.t()
        elif change == 'shape':
            target.hilo = target.hilo.flatten()
        elif change == 'packed':
            draft.proj._packed_fp8_weight = draft.proj._packed_fp8_weight.clone()
        elif change == 'impl':
            draft.proj.impl._packed_s = draft.proj.impl._packed_s.clone()
        elif change == 'humming':
            draft.proj.impl._humming._ws2_1 = draft.proj.impl._humming._ws2_1.clone()
        elif change == 'engram':
            target.embed.store.uva_weight = target.embed.store.uva_weight.clone()
        elif change == 'peer':
            target.embed.store._peer_handle.w_ptrs = target.embed.store._peer_handle.w_ptrs.clone()
        elif change == 'context':
            draft._ctx_mat_bufs['hidden'] = draft._ctx_mat_bufs['hidden'].clone()

    agent._finalize_updated_modules = finalize
    agent._finalize_updated_weights()
    agent.reset_graph_runner.assert_called_once_with()
    assert not draft._ctx_mat_graphs and not draft._defer_context_graph_reset
    assert agent.warmup.call_count == int(change not in ('inactive', 'sleeping', 'eager'))


def _gloo_worker(rank, uri):
    """Share rank zero's entire seed and exercise unanimous and split graph
    votes."""
    dist.init_process_group('gloo', init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        group = DistGroup(rank=rank, cpu_group=dist.group.WORLD)
        config = SimpleNamespace(attn_tp=2, world_size=2, dp=1)
        ctx = DistContext(rank=rank, dist_config=config, attn_tp_group=group,
                          cpu_group=dist.group.WORLD)
        seed = (1 << 63) + 123
        torch.manual_seed(seed + rank)
        with get_dist_manager().context(ctx), torch.inference_mode():
            assert dspark._init_proposal_seed(False) == seed
            assert dspark._init_proposal_seed(True) == 0xD5A4C0DE
            ctx.attn_tp_group = DistGroup(rank=rank, gpu_group=dist.group.WORLD)
            assert dspark._init_proposal_seed(False) == seed
            ctx.attn_tp_group = DistGroup(rank=rank)
            assert dspark._init_proposal_seed(False) == seed
        for case in ('stable', 'changed', 'missing', 'different_shape'):
            agent, target, draft = _graph_agent()
            agent.dist_config, agent.dist_ctx = config, ctx
            if case == 'different_shape':
                target.get_replay_tail_warmup_shape = Mock(return_value=(1, 1024 + rank))
            if rank and case == 'missing':
                agent.patched_model._full_graph_runners.clear()
                agent.spec_agent.proposer.model._full_graph_runners.clear()
            agent._drain_weight_streams()
            if rank and case == 'changed':
                draft.proj.weight = nn.Parameter(draft.proj.weight.clone())
            agent._finalize_updated_weights()
            expected = int(case != 'stable')
            assert agent.reset_graph_runner.call_count == agent.warmup.call_count == expected
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='requires Gloo')
def test_tp_seed_alignment_and_graph_votes(tmp_path, monkeypatch):
    """Run two Gloo ranks with intentionally different process seeds and
    capture histories."""
    monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo')
    mp.spawn(_gloo_worker, args=((tmp_path / 'store').as_uri(),), nprocs=2)


@pytest.mark.parametrize('need_output', [False, True])
def test_speculative_step_uses_full_logits_without_slicing(need_output):
    """Exercise both speculative postprocessing paths with the real ARSpec
    strategy."""
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.need_output = need_output
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.agent_strategy = ARSpecModelAgentStrategy(num_spec_tokens=2)
    agent._slice_outs = Mock(side_effect=AssertionError('redundant speculative slice'))
    logits = torch.randn(1, 6, 8)
    agent._async_model_forward = AsyncMock(return_value={'logits': logits})
    inputs = SimpleNamespace(is_dummy=True, is_decoding=True, is_chunk=False, is_first_chunk=True,
                             is_last_chunk=True, dp_meta=None, seq_length=torch.tensor([3, 3]),
                             input_ids=torch.zeros(1, 6, dtype=torch.long))
    extra = ARSpecExtraInputs(next_token_ids=torch.zeros(2, dtype=torch.long))
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: True,
                                       async_sampling_logits=AsyncMock(return_value=extra),
                                       async_model_forward=AsyncMock(return_value=extra))
    asyncio.run(agent._async_step(inputs, extra_inputs=extra))
    agent._slice_outs.assert_not_called()
    assert agent.spec_agent.async_sampling_logits.await_count == int(need_output)
    spec = agent.spec_agent
    call = spec.async_sampling_logits if need_output else spec.async_model_forward
    data = call.await_args.args[1]
    assert torch.equal(data.target_logits, logits[0])
    if not need_output:
        assert data.output_token_ids.shape == (2, 3)


def test_ar_step_still_slices_last_logits():
    """Retain ordinary next-token selection when speculation is disabled."""
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.need_output = False
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.cache_config = SimpleNamespace(role=None)
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: False)
    agent.agent_strategy = Mock()
    agent._prepare_inputs_prefill = lambda inputs, delta: inputs
    agent._slice_outs = Mock(return_value=torch.ones(2, 8))
    logits = torch.randn(1, 6, 8)
    agent._async_model_forward = AsyncMock(return_value={'logits': logits})
    inputs = SimpleNamespace(is_dummy=False, is_decoding=True, is_chunk=False, is_first_chunk=True,
                             is_last_chunk=True, dp_meta=None, seq_length=torch.tensor([3, 3]),
                             input_ids=torch.zeros(1, 6, dtype=torch.long), ssm_state_meta=None,
                             merge_into_decode=False)
    agent._step_postprocess_without_output = AsyncMock(return_value=(inputs, None, None, None))
    asyncio.run(agent._async_step(inputs, sampling_inputs=Mock()))
    agent._slice_outs.assert_called_once()
    call = agent._step_postprocess_without_output.await_args
    assert call.args[1] is agent._slice_outs.return_value


def test_fallback_graph_refresh_clears_replay_tail_and_votes_shape(monkeypatch):
    """Audit #1: fallback graph reset must clear private replay-tail pools and
    vote shape."""
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.cache_config = SimpleNamespace()
    agent.dist_config = SimpleNamespace(dp=1, world_size=2)
    agent.dist_ctx = SimpleNamespace(cpu_group=object())
    agent._has_distributed_error_vote = lambda: True
    agent.spec_agent = SimpleNamespace(shares_target_weights=True, proposer=SimpleNamespace(model=None),
                                       get_model=lambda: None)
    cleared = []
    target = SimpleNamespace(
        _replay_tail_graphs={'k': object()},
        _clear_replay_tail_graphs=lambda: cleared.append('cleared'),
        get_replay_tail_warmup_shape=lambda _cfg: (1, 1536),
    )
    agent.patched_model = SimpleNamespace(get_model=lambda: target, _full_graph_runners={})
    agent.reset_graph_runner = Mock()
    agent.warmup = Mock()
    agent._refresh_replay_tail = Mock()
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)

    # Case 1: unanimous vote on fallback shape runs _refresh_replay_tail.
    def _agree_reduce(tensor, op=None, group=None):
        return None

    monkeypatch.setattr(dist, 'all_reduce', _agree_reduce)
    agent._refresh_updated_graphs()
    assert cleared == ['cleared']
    agent.reset_graph_runner.assert_called_once()
    agent._refresh_replay_tail.assert_called_once_with((1, 1536))

    # Case 2: disagreeing peer (peer has no shape) vetoes dummy prefill on all ranks.
    cleared.clear()
    agent.reset_graph_runner.reset_mock()
    agent._refresh_replay_tail.reset_mock()

    def _disagree_reduce(tensor, op=None, group=None):
        if tensor.numel() == 5:
            tensor[0] = 0

    monkeypatch.setattr(dist, 'all_reduce', _disagree_reduce)
    agent._refresh_updated_graphs()
    assert cleared == ['cleared']
    agent._refresh_replay_tail.assert_called_once_with(None)


@pytest.mark.parametrize('role', ['target', 'draft'])
def test_half_wo_a_update_rejected_and_clears_buffer(monkeypatch, role):
    """Audit #3: a half wo_a weight-only update must fail validation and clear
    _load_buffers."""
    import base64
    import pickle
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest
    from lmdeploy.utils import FlattenedTensorBucket

    class _FakePairedModel(nn.Module):
        """Minimal model mimicking wo_a buffering without incrementing write
        generation."""

        def __init__(self):
            super().__init__()
            self._weights_materialized = True
            self._has_completed_initial_load = True
            self._online_write_generation = 0
            self._in_online_weight_update = False
            self._wrote_weights_in_update = False
            self._load_buffers: dict[str, torch.Tensor] = {}

        def begin_weight_update(self):
            self._in_online_weight_update = True

        def load_weights(self, weights):
            for name, tensor in weights:
                if name.endswith('wo_a.weight'):
                    self._load_buffers['wo_a.weight'] = tensor.clone()
                elif name.endswith('wo_a.scale') and 'wo_a.weight' in self._load_buffers:
                    self._load_buffers.clear()
                    self._online_write_generation += 1
                    self._wrote_weights_in_update = True

        def validate_weight_update(self):
            if self._load_buffers:
                raise RuntimeError(f'Unpaired wo_a weight/scale buffers remaining: {sorted(self._load_buffers)}')

        def abort_weight_update(self, *, force: bool = True):
            self._load_buffers.clear()
            self._in_online_weight_update = False
            if force or self._wrote_weights_in_update:
                self._weights_materialized = False

        def commit_weight_update(self):
            self._in_online_weight_update = False
            self._wrote_weights_in_update = False

    target, draft = _FakePairedModel(), _FakePairedModel()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.dist_ctx = SimpleNamespace(cpu_group=None, tp_group=SimpleNamespace(rank=0))
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.patched_model = SimpleNamespace(get_model=lambda: target)
    agent.spec_agent = SimpleNamespace(
        shares_target_weights=True,
        get_model=lambda: draft,
        split_updated_weights=lambda ws: ([(n, t) for n, t in ws if not n.startswith('mtp.')],
                                          [(n, t) for n, t in ws if n.startswith('mtp.')]),
        allows_frozen_weight_skip=lambda: False,
        sync_shared_target_weights=Mock(),
        proposer=SimpleNamespace(model=None),
    )
    agent.reset_graph_runner = Mock()
    agent.warmup = Mock()
    agent._update_params_ipc_event = None
    agent._update_params_ipc_tensor = None
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', lambda _m: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)

    def _send(named):
        bucket = FlattenedTensorBucket(named_tensors=named)
        agent._update_params_ipc_tensor = bucket.get_flattened_tensor() if named else None
        payload = base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
        agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload,
                                                load_format='flattened_bucket', finished=True))

    prefix = 'layers.0' if role == 'target' else 'mtp.0'
    victim = target if role == 'target' else draft
    with pytest.raises(RuntimeError, match='Unpaired wo_a'):
        _send([(f'{prefix}.attn.wo_a.weight', torch.ones(4, 4))])
    # Buffer must be cleared while healthy materialized weights are preserved.
    assert not victim._load_buffers and victim._weights_materialized
    assert agent.get_weight_update_state()[1] == 0
    # Follow-up scale-only transaction cannot silently pair with the aborted weight.
    _send([(f'{prefix}.attn.wo_a.scale', torch.ones(1, 1))])
    assert not victim._load_buffers and victim._online_write_generation == 0


def test_online_fp8_accepts_uint8_ue8m0_scale():
    """Audit #7: online _load_checkpoint_tensor accepts uint8 UE8M0 scales and
    decodes to 2^-5."""
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear

    model = _empty_module(DeepseekV41ForCausalLM)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'fp8'})
    model._checkpoint_label = 'DeepSeek-V4.1'
    model._in_online_weight_update = True
    model._wrote_weights_in_update = False
    model._online_write_generation = 0
    model._online_fp8_weight_keys = set()
    model._online_fp8_scale_keys = set()
    model._claimed_fields = set()
    model._auto_quantized_scale_keys = set()
    model._claim_field = lambda key, label=None: model._claimed_fields.add(key)
    model._mark_online_write = lambda: setattr(model, '_online_write_generation', model._online_write_generation + 1)

    lin = BlockedF8Linear.__new__(BlockedF8Linear)
    nn.Module.__init__(lin)
    lin.checkpoint_shape = (128, 128)
    lin.block_size = 128
    lin.fp8_dtype = torch.float8_e4m3fn
    lin.scale_fmt = 'ue8m0'
    lin.is_tp = False
    lin.colwise = True
    lin.register_parameter('weight', nn.Parameter(torch.empty((128, 128), dtype=torch.float8_e4m3fn),
                                                  requires_grad=False))
    lin.register_parameter('weight_scale_inv', nn.Parameter(torch.empty((1, 1), dtype=torch.float32),
                                                            requires_grad=False))
    lin.register_parameter('bias', None)
    lin.setup_loaders()

    params = {
        'layers.0.attn.wq_b.weight': lin.weight,
        'layers.0.attn.wq_b.weight_scale_inv': lin.weight_scale_inv,
    }
    raw_scale = torch.full((1, 1), 122, dtype=torch.uint8)  # 2^(122-127) = 0.03125
    model._load_checkpoint_tensor('layers.0.attn.wq_b.scale', 'layers.0.attn.wq_b.scale', raw_scale, params)
    torch.testing.assert_close(lin.weight_scale_inv.data, torch.full((1, 1), 0.03125, dtype=torch.float32))
    assert 'layers.0.attn.wq_b' in model._online_fp8_scale_keys


def test_non_versioned_sleep1_update_restores_weights_on_kv_wakeup(monkeypatch):
    """Audit #8: non-versioned sleep(1) update restores CPU weights before
    warmup on wakeup(['kv_cache'])."""
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.engine.model_agent.agent import SleepWakeupState

    events = []

    class _CpuModel(nn.Module):
        """Toy model tracking CPU->GPU transfer and on_wakeup ordering."""

        def __init__(self, tag):
            super().__init__()
            self.tag = tag
            self.w = nn.Parameter(torch.ones(1))

        def to(self, *args, **kwargs):
            target = args[0] if args else kwargs.get('device')
            if target != 'cpu':
                events.append((self.tag, 'to_gpu'))
            return self

        def on_wakeup(self):
            events.append((self.tag, 'on_wakeup'))

        def commit_weight_update(self):
            events.append((self.tag, 'commit'))

    model, draft = _CpuModel('target'), _CpuModel('draft')
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.memdecode_agent = None
    agent.all_context = nullcontext
    agent.state = SleepWakeupState()
    agent.state.is_sleeping = True
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.dist_ctx = SimpleNamespace(cpu_group=None)
    agent.state_cache_engine = None
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent.spec_agent = SimpleNamespace(
        shares_target_weights=True,
        get_model=lambda: draft,
        sync_shared_target_weights=lambda _m: events.append(('sync_shared',)),
        on_cache_wakeup=lambda: events.append(('on_cache_wakeup',)),
        proposer=SimpleNamespace(model=None),
    )
    agent.reset_graph_runner = Mock()
    agent.build_cache_engine = lambda: events.append(('build_cache_engine',))
    agent.warmup = lambda: events.append(('warmup',))
    agent._weights_offloaded = True
    agent._target_weights_touched = True
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', lambda _m: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    agent._finalize_updated_weights()
    assert getattr(agent, '_pending_weight_version', None) is None
    assert agent._pending_offloaded_restore is True
    assert agent._weights_offloaded is True

    # Management API consumed 'weights'; caller now invokes wakeup(['kv_cache']).
    agent.wakeup(['kv_cache'])
    assert agent._weights_offloaded is False
    assert agent._pending_offloaded_restore is False
    assert events.index(('target', 'to_gpu')) < events.index(('build_cache_engine',)) < events.index(('warmup',))
    assert ('draft', 'to_gpu') in events and ('sync_shared',) in events
    assert ('target', 'on_wakeup') in events and ('draft', 'on_wakeup') in events


def test_c4b_arspec_extra_inputs_select_rows_slice_and_tensor():
    """C-4b: ARSpecExtraInputs.select_rows handles slice without touching
    _draft_probs_base, preserves auxiliary fields, and reuses base for Tensor
    indices."""
    from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence
    from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal

    base = torch.arange(4 * 3 * 5, dtype=torch.float32).view(4, 3, 5)
    base_snapshot = base.clone()
    draft_probs = base[2:4].clone() + 100.0
    proposal = CandidateProposal(
        candidate_ids=torch.arange(2 * 3 * 2).view(2, 3, 2),
        candidate_probs=torch.full((2, 3, 2), 0.5),
        selected_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        anchor_ids=torch.tensor([10, 20]),
        positions=torch.tensor([5, 6]),
        valid=torch.tensor([True, True]),
        sequence_ids=torch.tensor([101, 102]),
    )
    confidence = DraftConfidence(
        current=torch.tensor([[0.9, 0.8], [0.7, 0.6]]),
        host=torch.tensor([[0.9, 0.8, 2.0, 1.0], [0.7, 0.6, 2.0, 2.0]]),
    )
    extra = ARSpecExtraInputs(
        next_token_ids=torch.tensor([11, 22]),
        last_token_indices=torch.tensor([3, 7]),
        output_draft_token_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        num_rejected_tokens=torch.tensor([0, 1]),
        output_token_ids=torch.tensor([[1, 2, 3, 11], [4, 5, 22, -1]]),
        stop_pos=torch.tensor([-1, 2]),
        target_state_committed=True,
        effective_accepted=torch.tensor([3, 2]),
        swa_stopped=torch.tensor([False, True]),
        proposal=proposal,
        draft_confidences=torch.tensor([[0.8, 0.7], [0.6, 0.5]]),
        draft_probs=draft_probs,
        _draft_probs_base=base,
        draft_features=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        draft_confidence=confidence,
    )

    # 1. Read-only slice(1) must not call .to(...) or overwrite _draft_probs_base.
    sliced = extra.select_rows(slice(1))
    assert sliced.draft_probs.shape == (1, 3, 5)
    assert torch.equal(sliced.draft_probs, draft_probs[:1])
    assert torch.equal(base, base_snapshot)
    assert torch.equal(sliced.next_token_ids, extra.next_token_ids[:1])
    assert torch.equal(sliced.last_token_indices, extra.last_token_indices[:1])
    assert torch.equal(sliced.stop_pos, extra.stop_pos[:1])
    assert torch.equal(sliced.effective_accepted, extra.effective_accepted[:1])
    assert torch.equal(sliced.swa_stopped, extra.swa_stopped[:1])
    assert torch.equal(sliced.output_draft_token_ids, extra.output_draft_token_ids[:1])
    assert torch.equal(sliced.num_rejected_tokens, extra.num_rejected_tokens[:1])
    assert torch.equal(sliced.output_token_ids, extra.output_token_ids[:1])
    assert sliced.target_state_committed is True
    assert torch.equal(sliced.proposal.selected_ids, proposal.selected_ids[:1])
    assert torch.equal(sliced.draft_confidence.current, confidence.current[:1])

    # 2. Tensor index selection reuses _draft_probs_base storage in-place.
    selected = extra.select_rows(torch.tensor([1]))
    assert selected.draft_probs.shape == (1, 3, 5)
    assert selected.draft_probs.data_ptr() == base.data_ptr()
    assert torch.equal(selected.draft_probs, draft_probs[1:2])
    assert torch.equal(selected.next_token_ids, extra.next_token_ids[1:2])
    assert torch.equal(selected.stop_pos, extra.stop_pos[1:2])
    assert torch.equal(selected.effective_accepted, extra.effective_accepted[1:2])
    assert torch.equal(selected.swa_stopped, extra.swa_stopped[1:2])

    # 3. None guards for optional output_draft_token_ids / num_rejected_tokens.
    partial = ARSpecExtraInputs(draft_probs=draft_probs, _draft_probs_base=base).select_rows(slice(1))
    assert partial.output_draft_token_ids is None
    assert partial.num_rejected_tokens is None
    assert partial.draft_probs.shape == (1, 3, 5)


def test_c4c_planned_draft_num_tokens_dspark_and_diffusion():
    """C-4c: BaseSpecModelAgent.get_planned_draft_num_tokens supports both
    dspark (num_draft_seqs) and ProposalMethod.DIFFUSION (draft_batch_size)."""
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod

    # 1. dspark with num_draft_seqs and fallback when absent.
    agent_ds = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent_ds.method = 'dspark'
    agent_ds.num_spec_tokens = 3
    agent_ds.proposer = None
    agent_ds.specdecode_config = SimpleNamespace(dspark=SimpleNamespace(draft_query_len=5))
    inputs_plain = SimpleNamespace(input_ids=torch.zeros((1, 42), dtype=torch.long))
    assert agent_ds.get_planned_draft_num_tokens(inputs_plain) == 42
    inputs_ds = SimpleNamespace(input_ids=torch.zeros((1, 42), dtype=torch.long), num_draft_seqs=3)
    assert agent_ds.get_planned_draft_num_tokens(inputs_ds) == 15
    inputs_ds_zero = SimpleNamespace(input_ids=torch.zeros((1, 42), dtype=torch.long), num_draft_seqs=0)
    assert agent_ds.get_planned_draft_num_tokens(inputs_ds_zero) == 5

    # 2. Diffusion proposer (e.g. dflash) using draft_batch_size() and proposer.draft_query_len.
    agent_diff = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent_diff.method = 'dflash'
    agent_diff.num_spec_tokens = 4
    agent_diff.specdecode_config = None
    agent_diff.proposer = SimpleNamespace(draft_query_len=8)
    agent_diff.get_proposal_method = lambda: ProposalMethod.DIFFUSION
    inputs_diff = SimpleNamespace(input_ids=torch.zeros((1, 99), dtype=torch.long), draft_batch_size=lambda: 3)
    assert agent_diff.get_planned_draft_num_tokens(inputs_diff) == 24
    inputs_diff_zero = SimpleNamespace(input_ids=torch.zeros((1, 99), dtype=torch.long), draft_batch_size=lambda: 0)
    assert agent_diff.get_planned_draft_num_tokens(inputs_diff_zero) == 8

    # Width fallback to num_spec_tokens + 1 when proposer/policy omit draft_query_len.
    agent_diff.proposer = None
    assert agent_diff.get_planned_draft_num_tokens(inputs_diff) == 15

    # 3. Non-diffusion autoregressive proposer returns input_ids.numel().
    agent_ar = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent_ar.method = 'deepseek_mtp'
    agent_ar.get_proposal_method = lambda: ProposalMethod.AUTOREGRESSIVE
    assert agent_ar.get_planned_draft_num_tokens(inputs_diff) == 99


def _distributed_s2_spec_wakeup_worker(rank, rendezvous):
    """Two-rank Gloo check for S-2 non-versioned _restore_offloaded_weights
    voting when spec_model is present and shares target weights."""
    from lmdeploy.pytorch.engine.model_agent.agent import SleepWakeupState

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        def _make_agent(target_mod, draft_mod, *, sync_hook=None):
            agent = BaseModelAgent.__new__(BaseModelAgent)
            agent.memdecode_agent = None
            agent.state = SleepWakeupState()
            agent.cache_config = SimpleNamespace(kv_transfer_config=None)
            agent.dist_config = SimpleNamespace(dp=1, world_size=2)
            agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
            agent.patched_model = SimpleNamespace(get_model=lambda: target_mod)
            agent.spec_agent = SimpleNamespace(
                shares_target_weights=True,
                get_model=lambda: draft_mod,
                sync_shared_target_weights=sync_hook or Mock(),
            )
            agent._weights_offloaded = True
            agent._pending_offloaded_restore = False
            return agent

        # 1. Pre-on_wakeup failure on rank 1's spec_model.to(cuda) aborts both ranks before on_wakeup.
        target1 = SimpleNamespace(to=Mock(), on_wakeup=Mock(), parameters=lambda: iter([torch.empty(1)]))
        draft1 = SimpleNamespace(
            to=Mock(side_effect=RuntimeError('draft cuda oom') if rank == 1 else None),
            on_wakeup=Mock(),
        )
        agent1 = _make_agent(target1, draft1)
        with patch.object(torch.cuda, 'current_device', return_value=0):
            with pytest.raises(RuntimeError, match='GPU weight restore failed on rank 1.*draft cuda oom'):
                agent1.wakeup(['weights'])
        target1.on_wakeup.assert_not_called()
        draft1.on_wakeup.assert_not_called()
        assert agent1._weights_offloaded is True

        # 2. Post-on_wakeup failure on rank 1's spec_model.on_wakeup votes so rank 0 also raises.
        target2 = SimpleNamespace(to=Mock(), on_wakeup=Mock(), parameters=lambda: iter([torch.empty(1)]))
        draft2 = SimpleNamespace(
            to=Mock(),
            on_wakeup=Mock(side_effect=RuntimeError('draft wakeup err') if rank == 1 else None),
        )
        agent2 = _make_agent(target2, draft2)
        with patch.object(torch.cuda, 'current_device', return_value=0):
            with pytest.raises(RuntimeError, match='Model wakeup failed on rank 1.*draft wakeup err'):
                agent2.wakeup(['weights'])
        assert agent2._weights_offloaded is True

        # 3. Happy path with _pending_offloaded_restore=True syncs shared weights, wakes, and commits both models.
        events = []
        target3 = SimpleNamespace(
            to=lambda _d: events.append('target_to'),
            on_wakeup=lambda: events.append('target_wakeup'),
            commit_weight_update=Mock(),
            parameters=lambda: iter([torch.empty(1)]),
        )
        draft3 = SimpleNamespace(
            to=lambda _d: events.append('draft_to'),
            on_wakeup=lambda: events.append('draft_wakeup'),
            commit_weight_update=Mock(),
        )
        agent3 = _make_agent(target3, draft3, sync_hook=lambda _m: events.append('sync_shared'))
        agent3._pending_offloaded_restore = True
        with patch.object(torch.cuda, 'current_device', return_value=0), patch.object(torch.cuda, 'synchronize'):
            agent3.wakeup(['weights'])
        assert events == ['target_to', 'draft_to', 'sync_shared', 'target_wakeup', 'draft_wakeup']
        target3.commit_weight_update.assert_called_once()
        draft3.commit_weight_update.assert_called_once()
        assert agent3._weights_offloaded is False
        assert agent3._pending_offloaded_restore is False
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo required')
def test_s2_distributed_restore_offloaded_weights_with_spec_model(tmp_path):
    """S-2: two-rank Gloo non-versioned _restore_offloaded_weights votes across
    target + bundled spec_model before and after on_wakeup."""
    mp.spawn(_distributed_s2_spec_wakeup_worker, args=((tmp_path / 's2_spec_init').as_uri(),), nprocs=2)


@pytest.mark.parametrize('bundled', [False, True])
@pytest.mark.parametrize('versioned', [False, True])
def test_p1_3_destroy_weights_update_group_after_finished_offloaded_update(monkeypatch, bundled, versioned):
    """P1-3: destroy_weights_update_group after a finished offloaded distributed
    update must NOT abort the pending GPU restore, while mid-transfer teardown
    (finished=False) STILL aborts and blocks KV wakeup."""
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.engine.model_agent.agent import SleepWakeupState
    from lmdeploy.serve.openai.protocol import (
        DestroyWeightsUpdateGroupRequest,
        UpdateWeightsFromDistributedRequest,
    )

    events = []

    class _OffloadModel(nn.Module):

        def __init__(self, tag):
            super().__init__()
            self.tag = tag
            self.w = nn.Parameter(torch.ones(1))
            self.aborted = False

        def to(self, *args, **kwargs):
            target = args[0] if args else kwargs.get('device')
            events.append((self.tag, 'to_cpu' if target == 'cpu' else 'to_gpu'))
            return self

        def load_weights(self, weights):
            for _ in weights:
                events.append((self.tag, 'load'))

        def commit_weight_update(self):
            events.append((self.tag, 'commit'))

        def abort_weight_update(self, **_kwargs):
            self.aborted = True
            events.append((self.tag, 'abort'))

        def on_wakeup_local(self):
            events.append((self.tag, 'wake_local'))

        def on_wakeup_sync(self):
            events.append((self.tag, 'wake_sync'))

    def _make_offload_agent():
        target = _OffloadModel('target')
        draft = _OffloadModel('draft') if bundled else None
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = None
        agent.all_context = nullcontext
        agent.state = SleepWakeupState()
        agent.kv_connector = None
        extra = {'rl_weight_versioning': True, 'weight_version': 'v1'}
        agent.cache_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector='MooncakeStoreConnector',
                kv_connector_extra_config=extra,
            )
            if versioned
            else None
        )
        agent.backend_config = SimpleNamespace(eager_mode=False)
        agent.dist_config = SimpleNamespace(dp=1, world_size=1)
        agent.dist_ctx = SimpleNamespace(cpu_group=None, rank=0, tp_group=SimpleNamespace(rank=0))
        agent.state_cache_engine = None
        agent.patched_model = SimpleNamespace(get_model=lambda: target)
        agent.spec_agent = SimpleNamespace(
            shares_target_weights=bundled,
            get_model=lambda: draft,
            split_updated_weights=lambda ws: (
                [(n, t) for n, t in ws if not n.startswith('mtp.')],
                [(n, t) for n, t in ws if n.startswith('mtp.')],
            ),
            sync_shared_target_weights=lambda _m: events.append(('sync_shared',)),
            on_cache_wakeup=lambda: events.append(('on_cache_wakeup',)),
            allows_frozen_weight_skip=lambda: False,
            proposer=SimpleNamespace(model=None),
        )
        agent.shutdown_kv_connector = Mock()
        agent._close_pd_runtime = Mock()
        agent.reset_runtime_state = Mock()
        agent.reset_graph_runner = Mock()
        agent.build_cache_engine = lambda: events.append(('kv',))
        agent.warmup = lambda: events.append(('warmup',))
        agent._model_update_group = {'trainer': object()}
        agent._model_update_group_gen = {'trainer': 1}
        agent._pending_weight_group = None
        agent._dirty_weight_roles = set()
        agent._bundled_update_pending = False
        agent._committed_weight_epoch = 0
        agent._rl_store_needs_commit = False
        agent._clear_weight_round()
        return agent, target, draft, extra

    monkeypatch.setattr(agent_module, 'process_weights_after_loading', lambda _m: None)
    monkeypatch.setattr(dist, 'destroy_process_group', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    # 1. Finished offloaded distributed update -> destroy group -> wakeup(['kv_cache']) succeeds.
    agent, target, draft, extra = _make_offload_agent()
    asyncio.run(agent.sleep(level=1))
    req = UpdateWeightsFromDistributedRequest(
        names=['w'] + (['mtp.w'] if bundled else []),
        dtypes=['float32'] * (2 if bundled else 1),
        shapes=[[1]] * (2 if bundled else 1),
        group_name='trainer',
        finished=True,
        weight_version='v2' if versioned else None,
    )
    weights = [('w', torch.ones(1))] + ([('mtp.w', torch.ones(1))] if bundled else [])
    monkeypatch.setattr(agent, '_prepare_weight_receive', lambda _r: (agent._model_update_group['trainer'], [], None))
    monkeypatch.setattr(agent, '_receive_trainer_bucket', lambda _pg, _t, _b: list(weights))

    ok, msg = agent.update_weights_from_distributed(req)
    assert ok is True, msg
    assert agent._pending_offloaded_restore is True
    assert agent._active_weight_tx_source is None
    assert agent._pending_weight_group is None

    ok_d, msg_d = agent.destroy_weights_update_group(DestroyWeightsUpdateGroupRequest(group_name='trainer'))
    assert ok_d is True, msg_d
    assert target.aborted is False
    assert draft is None or draft.aborted is False
    assert agent._pending_offloaded_restore is True
    assert not agent.has_dirty_weight_update()

    agent.wakeup(['kv_cache'])
    assert agent._weights_offloaded is False
    assert agent._pending_offloaded_restore is False
    assert events.index(('target', 'to_gpu')) < events.index(('target', 'commit')) < events.index(('kv',))
    assert events.index(('kv',)) < events.index(('warmup',))
    if versioned:
        assert extra['weight_version'] == 'v2'
        assert not agent._rl_store_needs_commit

    # 2. Mid-transfer teardown (finished=False) STILL aborts and rejects wakeup(['kv_cache']).
    events.clear()
    agent2, target2, _draft2, _ = _make_offload_agent()
    asyncio.run(agent2.sleep(level=1))
    req_mid = UpdateWeightsFromDistributedRequest(
        names=['w'],
        dtypes=['float32'],
        shapes=[[1]],
        group_name='trainer',
        finished=False,
        weight_version='v2' if versioned else None,
    )
    monkeypatch.setattr(agent2, '_prepare_weight_receive', lambda _r: (agent2._model_update_group['trainer'], [], None))
    monkeypatch.setattr(agent2, '_receive_trainer_bucket', lambda _pg, _t, _b: [('w', torch.ones(1))])
    ok_mid, _ = agent2.update_weights_from_distributed(req_mid)
    assert ok_mid is True
    assert agent2._active_weight_tx_source is not None

    ok_d2, _ = agent2.destroy_weights_update_group(DestroyWeightsUpdateGroupRequest(group_name='trainer'))
    assert ok_d2 is True
    assert target2.aborted is True
    assert agent2.has_dirty_weight_update() is True
    with pytest.raises(RuntimeError, match='KV wakeup requires|RL Store KV wakeup requires'):
        agent2.wakeup(['kv_cache'])


def _distributed_p1_4_spec_wakeup_worker(rank, rendezvous):
    """Two-rank Gloo P1-4 check with spec_model present: rank-1 OOM in
    on_wakeup_local() votes before either target or spec_model enters
    on_wakeup_sync()."""
    from lmdeploy.pytorch.engine.model_agent.agent import SleepWakeupState

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        for failing_role in ('target', 'spec'):
            agent = BaseModelAgent.__new__(BaseModelAgent)
            agent.memdecode_agent = None
            agent.state = SleepWakeupState()
            agent.cache_config = SimpleNamespace(kv_transfer_config=None)
            agent.dist_config = SimpleNamespace(dp=1, world_size=2)
            agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
            agent._weights_offloaded = True
            agent._pending_offloaded_restore = False

            target_sync = Mock(side_effect=AssertionError('rank 0 must not enter target.on_wakeup_sync'))
            spec_sync = Mock(side_effect=AssertionError('rank 0 must not enter spec.on_wakeup_sync'))
            target_err = RuntimeError('rank1 target local oom') if (rank == 1 and failing_role == 'target') else None
            spec_err = RuntimeError('rank1 spec local oom') if (rank == 1 and failing_role == 'spec') else None
            target = SimpleNamespace(
                to=Mock(),
                parameters=lambda: iter([torch.empty(1)]),
                on_wakeup_local=Mock(side_effect=target_err),
                on_wakeup_sync=target_sync,
            )
            spec = SimpleNamespace(
                to=Mock(),
                on_wakeup_local=Mock(side_effect=spec_err),
                on_wakeup_sync=spec_sync,
            )
            agent.patched_model = SimpleNamespace(get_model=lambda t=target: t)
            agent.spec_agent = SimpleNamespace(
                shares_target_weights=True,
                get_model=lambda s=spec: s,
                sync_shared_target_weights=Mock(),
            )
            expected_msg = f'GPU weight restore failed on rank 1.*rank1 {failing_role} local oom'
            with patch.object(torch.cuda, 'current_device', return_value=0):
                with pytest.raises(RuntimeError, match=expected_msg):
                    agent.wakeup(['weights'])
            target_sync.assert_not_called()
            spec_sync.assert_not_called()
            assert agent._weights_offloaded is True

            # Recovery: once local wakeup succeeds on both ranks, both sync hooks execute cleanly.
            target.on_wakeup_local = Mock()
            spec.on_wakeup_local = Mock()
            target.on_wakeup_sync = Mock()
            spec.on_wakeup_sync = Mock()
            with patch.object(torch.cuda, 'current_device', return_value=0):
                agent.wakeup(['weights'])
            target.on_wakeup_sync.assert_called_once()
            spec.on_wakeup_sync.assert_called_once()
            assert agent._weights_offloaded is False
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo required')
def test_p1_4_distributed_on_wakeup_local_oom_blocks_on_wakeup_sync_with_spec_model(tmp_path):
    """P1-4 on #5533 with spec_model: rank-1 OOM in target or spec
    on_wakeup_local() votes before rank 0 enters on_wakeup_sync()."""
    mp.spawn(_distributed_p1_4_spec_wakeup_worker, args=((tmp_path / 'p1_4_spec').as_uri(),), nprocs=2)


def test_dspark_sharded_gumbel_shift_invariance_and_tie_fairness():
    """Centering sharded Gumbel logits by TP-shared per-row max makes draws and
    probabilities invariant to constant logit shifts and removes FP32 rounding
    tie bias at small temperatures."""
    from lmdeploy.pytorch.backends.cuda.dspark import CudaDSparkOpsImpl
    from lmdeploy.pytorch.backends.default.dspark import DefaultDSparkOpsImpl

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    ops = CudaDSparkOpsImpl() if use_cuda else DefaultDSparkOpsImpl()

    num_draws = 32000 if use_cuda else 8000
    num_shards = 8
    shard = 16
    low_id = 3                      # rank 0, local col 3
    high_id = 7 * shard + 3         # rank 7, local col 3
    temp = torch.full((num_draws,), 1e-5, dtype=torch.float32, device=device)

    def _run_sharded(offset: float, *, greedy: torch.Tensor | None = None):
        bases = []
        biases = []
        row_maxes = []
        for rank in range(num_shards):
            base = torch.full((num_draws, shard), -100.0 + offset, dtype=torch.float32, device=device)
            bias = torch.zeros((num_draws, shard), dtype=torch.float32, device=device)
            if rank == 0:
                base[:, 3] = offset * 0.75
                bias[:, 3] = offset * 0.25
            elif rank == 7:
                base[:, 3] = offset * 0.5
                bias[:, 3] = offset * 0.5
            rm = torch.empty((num_draws,), dtype=torch.float32, device=device)
            ops.sharded_row_max(base, bias, rm, shard)
            bases.append(base)
            biases.append(bias)
            row_maxes.append(rm)
        global_max = row_maxes[0].clone()
        for rm in row_maxes[1:]:
            torch.maximum(global_max, rm, out=global_max)

        packed_best = torch.zeros((num_draws,), dtype=torch.int64, device=device)
        z_shards = []
        max_shards = []
        mass_shards = []
        for rank in range(num_shards):
            packed = torch.empty((num_draws,), dtype=torch.int64, device=device)
            z = torch.empty((num_draws, shard), dtype=torch.float32, device=device)
            mx = torch.empty((num_draws, 1), dtype=torch.float32, device=device)
            ms = torch.empty((num_draws, 1), dtype=torch.float32, device=device)
            ops.sharded_gumbel_draw(
                bases[rank], biases[rank], temp, greedy, packed, z, mx, ms,
                seed=0xD5A4C0DE, counter=12345, step=0, start=rank * shard,
                valid=shard, shard=shard, steps=1, row_max=global_max,
            )
            torch.maximum(packed_best, packed, out=packed_best)
            z_shards.append(z)
            max_shards.append(mx)
            mass_shards.append(ms)

        # Normalize sharded probabilities using global max and sum.
        g_zmax = max_shards[0].clone()
        for mx in max_shards[1:]:
            torch.maximum(g_zmax, mx, out=g_zmax)
        g_mass = torch.zeros_like(mass_shards[0])
        for mx, ms in zip(max_shards, mass_shards):
            g_mass.add_(ms * torch.exp(mx - g_zmax))
        for z in z_shards:
            ops.sharded_normalize(z, g_zmax, g_mass, shard, shard, num_draws)
        probs = torch.cat(z_shards, dim=-1)
        tokens = 0xFFFFFF - (packed_best & 0xFFFFFF)
        return tokens, probs

    tokens_zero, probs_zero = _run_sharded(0.0)
    tokens_shifted, probs_shifted = _run_sharded(32.0)

    # 1. Exact constant-shift invariance across all draws and probabilities.
    assert torch.equal(tokens_shifted, tokens_zero)
    torch.testing.assert_close(probs_shifted, probs_zero, atol=0.0, rtol=0.0)
    assert ((tokens_shifted == low_id) | (tokens_shifted == high_id)).all()

    # 2. Statistical fairness (no ~53.7% FP32 rounding tie bias toward lower ID).
    low_rate = float((tokens_shifted == low_id).float().mean().item())
    assert 0.485 <= low_rate <= 0.515, f'Expected balanced tie win rate in [0.485, 0.515], got {low_rate:.4f}'

    # 3. Greedy path stays exact and picks lower ID on ties for both shifts.
    greedy = torch.ones((num_draws,), dtype=torch.bool, device=device)
    g_zero, _ = _run_sharded(0.0, greedy=greedy)
    g_shifted, _ = _run_sharded(32.0, greedy=greedy)
    assert (g_zero == low_id).all() and torch.equal(g_shifted, g_zero)

    # 4. Standalone row_max=None path and all-(-inf) shift safety.
    b_single = torch.full((64, 8), -100.0, dtype=torch.float32, device=device)
    b_single[:, 1] = 0.0
    b_single[:, 5] = 0.0
    z_bias = torch.zeros_like(b_single)
    p0 = torch.empty((64,), dtype=torch.int64, device=device)
    p32 = torch.empty((64,), dtype=torch.int64, device=device)
    ops.sharded_gumbel_draw(b_single, z_bias, temp[:64], None, p0, None, None, None,
                            7, 9, 0, 0, 8, 8, 1)
    ops.sharded_gumbel_draw(b_single + 32.0, z_bias, temp[:64], None, p32, None, None, None,
                            7, 9, 0, 0, 8, 8, 1)
    assert torch.equal(p0, p32)

    all_neg_inf = torch.full((4, 8), -float('inf'), dtype=torch.float32, device=device)
    p_inf = torch.empty((4,), dtype=torch.int64, device=device)
    ops.sharded_gumbel_draw(all_neg_inf, torch.zeros_like(all_neg_inf), temp[:4], None, p_inf,
                            None, None, None, 7, 9, 0, 0, 8, 8, 1)
    assert (0xFFFFFF - (p_inf & 0xFFFFFF) == 0).all()

    # 5. Non-sharded _sample_gumbel_max fallback is also shift-invariant & overflow-safe.
    dense = torch.tensor([[-100.0, 0.0, -100.0, 0.0]] * 64, dtype=torch.float32, device=device)
    g1 = torch.Generator(device=device).manual_seed(42)
    g2 = torch.Generator(device=device).manual_seed(42)
    ids_0, pr_0 = dspark._sample_gumbel_max(dense, 1e-5, None, generator=g1)
    ids_32, pr_32 = dspark._sample_gumbel_max(dense + 32.0, 1e-5, None, generator=g2)
    assert torch.equal(ids_0, ids_32)
    torch.testing.assert_close(pr_0, pr_32, atol=0.0, rtol=0.0)
    ids_big, pr_big = dspark._sample_gumbel_max(dense + 1000.0, 1e-5, None,
                                                generator=torch.Generator(device=device).manual_seed(42))
    assert torch.isfinite(pr_big).all() and ((ids_big == 1) | (ids_big == 3)).all()
    torch.testing.assert_close(pr_big, pr_0, atol=0.0, rtol=0.0)


def _gloo_sharded_proposal_worker(rank, rendezvous):
    """Two-rank Gloo check for ShardedProposal TP row_max centering and zero-
    valid tail rank deadlock safety."""
    from lmdeploy.pytorch.backends.default.dspark import DefaultDSparkOpsImpl
    from lmdeploy.pytorch.models.deepseek_v41.dspark_sampling import ShardedProposal

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        def _make_model():
            m = _empty_module(dspark.DeepseekV41DSparkModel)
            m._dspark_ops = DefaultDSparkOpsImpl()
            m._proposal_seed = 0xD5A4C0DE
            m._proposal_counter = 100
            return m

        head = SimpleNamespace(all_reduce=True, tp_group=dist.group.WORLD, tp=2, rank=rank,
                               vocab_size=8, vocab_size_padded=4)

        # 1. Tied maxima across rank 0 (col 1) and rank 1 (col 1) at temp=1e-5: shift by +32.0 is bit-exact.
        batch = 32
        results = []
        for offset in (0.0, 32.0):
            model = _make_model()
            ids = torch.empty((batch, 1), dtype=torch.long)
            prop = ShardedProposal(model, head, ids, 1e-5, None, want_probs=True)
            base = torch.full((batch, 4), -100.0 + offset, dtype=torch.float32)
            base[:, 1] = offset
            bias = torch.zeros_like(base)
            packed = prop.draw(base, bias, step=0, start=rank * 4, valid=4)
            dist.all_reduce(packed, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
            probs = prop.probabilities(valid=4, out=None)
            results.append((packed.clone(), probs.clone() if probs is not None else None))
        assert torch.equal(results[0][0], results[1][0])
        if rank == 0:
            torch.testing.assert_close(results[0][1], results[1][1], atol=0.0, rtol=0.0)
            torch.testing.assert_close(results[0][1][:, 0, 1], torch.full((batch,), 0.5))
            torch.testing.assert_close(results[0][1][:, 0, 5], torch.full((batch,), 0.5))

        # 2. Padded tail rank (rank 1 has valid=0, base=None, bias=None) MUST still join all_reduce without deadlock.
        head_tail = SimpleNamespace(all_reduce=True, tp_group=dist.group.WORLD, tp=2, rank=rank,
                                    vocab_size=4, vocab_size_padded=4)
        model_t = _make_model()
        ids_t = torch.empty((8, 1), dtype=torch.long)
        prop_t = ShardedProposal(model_t, head_tail, ids_t, 1e-5, None, want_probs=True)
        if rank == 0:
            base_t = torch.full((8, 4), -100.0, dtype=torch.float32)
            base_t[:, 2] = 32.0
            bias_t = torch.zeros_like(base_t)
            packed_t = prop_t.draw(base_t, bias_t, step=0, start=0, valid=4)
        else:
            packed_t = prop_t.draw(None, None, step=0, start=4, valid=0)
        dist.all_reduce(packed_t, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
        assert (0xFFFFFF - (packed_t & 0xFFFFFF) == 2).all()
        probs_t = prop_t.probabilities(valid=4 if rank == 0 else 0, out=None)
        if rank == 0:
            torch.testing.assert_close(probs_t[:, 0, 2], torch.ones(8))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo required')
def test_dspark_sharded_proposal_tp_row_max_and_zero_valid_rank(tmp_path):
    """Two-rank Gloo check verifying TP-shared row_max centering and deadlock-
    free participation of padded tail ranks with valid == 0."""
    mp.spawn(_gloo_sharded_proposal_worker, args=((tmp_path / 'tp_row_max').as_uri(),), nprocs=2)
