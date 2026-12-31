# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import DistContext, DistGroup
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.nn.embedding import ParallelLMHead
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod
from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecModelAgentStrategy
from lmdeploy.pytorch.utils import forbid_cuda_sync
from tests.pytorch.spec_decode.test_v41_dspark_staging_and_overlap import _cpu_draft, _inputs


def _context(group, rank=0, tp=2):
    return DistContext(rank=rank, dist_config=DistConfig(tp=tp),
                       attn_tp_group=DistGroup(rank=rank, cpu_group=group, gpu_group=group))


def _agent(ctx):
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent._enabled = True
    agent.method = 'dspark'
    agent.dist_ctx = agent.draft_dist_ctx = ctx
    agent.agent_strategy = ARSpecModelAgentStrategy(5)
    agent.cache_engine = SimpleNamespace(cache_config=SimpleNamespace(has_store_checkpoints=False))
    return agent


def test_post_broadcast_only_skips_current_synced_ids():
    agent = _agent(_context(object()))
    ids = torch.arange(5)[None]
    extra = ARSpecExtraInputs(output_draft_token_ids=ids, draft_tokens_tp_synced=True)
    assert not extra.clone(output_draft_token_ids=ids.clone()).draft_tokens_tp_synced
    with patch.object(dist, 'broadcast') as send, patch.object(dist, 'get_global_rank', return_value=4):
        with agent.post_broadcast(extra, agent.dist_ctx, True):
            send.assert_not_called()
        assert not extra.draft_tokens_tp_synced
        with agent.post_broadcast(extra, agent.dist_ctx, True):
            send.assert_called_once_with(ids, src=4, group=agent.dist_ctx.attn_tp_group.gpu_group, async_op=True)
            send.return_value.wait.assert_not_called()
        send.return_value.wait.assert_called_once()


@pytest.mark.parametrize('case', ['same', 'owner_only', 'other_group', 'no_group', 'other_method',
                                  'mixed', 'dummy', 'chunk', 'prefill'])
def test_post_broadcast_topology_and_phase(case):
    group = Mock()
    group.size.return_value = 2
    agent = _agent(_context(None if case == 'no_group' else group))
    if case == 'owner_only':
        agent.draft_dist_ctx = _context(group, tp=1)
    elif case == 'other_group':
        agent.draft_dist_ctx = _context(object())
    elif case == 'other_method':
        agent.method = 'dflash'
    inputs = SimpleNamespace(is_mixed_batch=case == 'mixed', is_dummy=case == 'dummy', is_chunk=case == 'chunk',
                             is_decoding=case != 'prefill')
    extra = ARSpecExtraInputs(output_draft_token_ids=torch.ones(1, 5), draft_tokens_tp_synced=True)
    agent.proposer = SimpleNamespace(proposal_method=ProposalMethod.DIFFUSION, propose=AsyncMock(return_value=extra))
    agent._prepare_mixed_block_inputs = lambda *args: args
    result = asyncio.run(agent.async_model_forward(inputs, extra, None))
    assert result.draft_tokens_tp_synced == (case == 'same')


def test_skipped_query_does_not_forward_a_stale_flag():
    cfg = SimpleNamespace(num_speculative_tokens=5, dspark=SimpleNamespace(bundled_draft=True))
    proposer = DSpark(cfg, device='cpu')
    proposer.materialize_context = Mock()
    inp = _inputs([6])
    inp.is_dummy = True
    extra = ARSpecExtraInputs(next_token_ids=torch.tensor([0]), draft_tokens_tp_synced=True)
    result = asyncio.run(proposer.propose(inp, extra, None, SimpleNamespace(cache_engine=object())))
    assert not result.draft_tokens_tp_synced


def _sync_worker(rank, uri):
    dist.init_process_group('gloo', init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        agent = _agent(_context(dist.group.WORLD, rank))
        cfg = SimpleNamespace(num_speculative_tokens=5, mask_token_id=0,
                              dspark=SimpleNamespace(bundled_draft=True, draft_query_len=5))
        proposer = agent.proposer = DSpark(cfg, device='cpu')
        model = proposer.model = _cpu_draft()
        proposer._materialize_context = lambda *args, **kwargs: None
        proposer._prepare_context_materialization = lambda inp, extra: (None, None, inp.seq_length, None)
        hidden = torch.randn(1, 10, 8)
        proposer._forward = lambda *a, **k: {'hidden_states': hidden}
        for mode in ('dense_greedy', 'dense_random', 'sharded_greedy', 'captured_greedy'):
            if mode == 'sharded_greedy':
                with agent.draft_context():
                    w2 = ParallelLMHead(32, 4, device='cpu', dtype=torch.float32)
                model.markov_head.markov_w2 = w2
            if mode == 'captured_greedy':
                def forward(query, **kwargs):
                    outputs = {'hidden_states': hidden}
                    ids, _, _ = model.sample_proposal(hidden, query.input_ids, sync_output=outputs)
                    outputs['draft_token_ids'] = ids
                    return model.get_outputs_cudagraph(outputs, query.input_ids)

                proposer._forward = forward
            policy = SamplingInputs(batch_size=2, max_top_k=0 if mode == 'dense_random' else 1)
            extra = ARSpecExtraInputs(next_token_ids=torch.tensor([1, 2]))
            with patch.object(dist, 'broadcast', wraps=dist.broadcast) as send, \
                    patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as reduce, forbid_cuda_sync():
                result = asyncio.run(agent.async_model_forward(_inputs([6, 6]), extra, policy))
                assert result.draft_tokens_tp_synced == (mode != 'dense_greedy')
                with agent.post_broadcast(result, agent.dist_ctx, True):
                    pass
                assert send.call_count == {'dense_random': 5, 'dense_greedy': 1}.get(mode, 0)
                assert reduce.call_count == (5 if mode in ('sharded_greedy', 'captured_greedy') else 0)
            ids = result.output_draft_token_ids
            peers = [torch.empty_like(ids) for _ in range(2)]
            dist.all_gather(peers, ids)
            assert torch.equal(*peers)
    finally:
        dist.destroy_process_group()


def test_tp_proposal_collective_counts_and_consensus(tmp_path, monkeypatch):
    monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo')
    mp.spawn(_sync_worker, args=((tmp_path / 'store').as_uri(),), nprocs=2)
