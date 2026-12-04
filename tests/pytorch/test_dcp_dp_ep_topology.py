# Copyright (c) OpenMMLab. All rights reserved.
"""Check actual TP/DCP/EP groups and their collectives with Gloo and NCCL."""
import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.pytorch.distributed_test_utils import spawn_with_timeout

WORLD = 8


def _gather_ranks(group, rank, device):
    """Collect the global ranks that actually share ``group``."""
    size = dist.get_world_size(group)
    out = torch.empty(size, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(out, torch.tensor([rank], dtype=torch.int64, device=device), group=group)
    return sorted(out.tolist())


def _check_rank_groups(context, device):
    from lmdeploy.pytorch.backends.cuda.attention.cp import get_dcp_manager
    from lmdeploy.pytorch.model_inputs import DPMeta

    rank, cfg = context.rank, context.dist_config
    attn_tp = WORLD // cfg.dp
    attn_block = context.dp_rank * attn_tp
    expected_attn = list(range(attn_block, attn_block + attn_tp))
    assert _gather_ranks(context.attn_tp_group.gpu_group, rank, device) == expected_attn
    dcp_start = rank // cfg.dcp * cfg.dcp
    expected_dcp = list(range(dcp_start, dcp_start + cfg.dcp))
    assert _gather_ranks(context.dcp_group.gpu_group, rank, device) == expected_dcp
    assert set(expected_dcp) <= set(expected_attn)
    if cfg.ep > 1:
        assert _gather_ranks(context.ep_gpu_group, rank, device) == list(range(WORLD))
    for size, group in ((cfg.mlp_tp, context.mlp_tp_group), (cfg.moe_tp, context.moe_tp_group)):
        if size == 1:
            assert group.gpu_group is None
        else:
            start = rank // size * size
            assert _gather_ranks(group.gpu_group, rank, device) == list(range(start, start + size))
    if cfg.mlp_tp > attn_tp:
        mlp_start = rank // cfg.mlp_tp * cfg.mlp_tp
        expected = list(range(mlp_start + rank % attn_tp, mlp_start + cfg.mlp_tp, attn_tp))
        group = context.mlp_tp_group.gpu_gather_group
        assert group != dist.GroupMember.NON_GROUP_MEMBER, f'rank {rank} expected MLP gather group {expected}'
        assert _gather_ranks(group, rank, device) == expected
        rows_per_rank = [1 + r // attn_tp for r in range(WORLD)]
        assert DPMeta.build(rows_per_rank[rank], rows_per_rank).tp_sizes == [rows_per_rank[r] for r in expected]

    # Each DP replica gathers a different number of query rows. The output
    # identifies both the source rank and the token within that replica.
    token_ids = torch.arange(1 + context.dp_rank, dtype=torch.float32, device=device) * WORLD
    gathered = get_dcp_manager().gather_query((token_ids + rank).view(-1, 1, 1))
    expected = token_ids[:, None] + torch.tensor(expected_dcp, device=device)
    torch.testing.assert_close(gathered[..., 0], expected, rtol=0, atol=0)
    return expected_dcp


async def _check_uneven_dp_requests(context, device, expected_dcp):
    from lmdeploy.pytorch.backends.cuda.attention.cp import get_dcp_manager
    from lmdeploy.pytorch.backends.graph_runner import GraphRunner
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.strategies.ar.model_inputs import ARModelInputsStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta

    strategy = ARModelInputsStrategy()
    runner = GraphRunner(SimpleNamespace(ctx_mgr=None), None, None, None, device)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.dist_ctx = context
    agent.dist_config = context.dist_config
    agent.device = device
    agent.inputs_strategy = strategy
    agent.make_dummy_meta = MakeDummyMeta()
    agent.model_config = SimpleNamespace(vocab_size=1)
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid, max_batches=8)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.enable_microbatch = False
    agent.spec_agent = BaseSpecModelAgent(None, None, strategy, None, None, context)
    agent.patched_model = runner
    agent._in_que = asyncio.Queue()
    agent._pre_in_que = asyncio.Queue()
    # Inputs are already ready. Exercise the real queues, dummy maker and
    # distributed metadata protocol without a tokenizer or model weights.
    with patch.object(torch.cuda, 'Event') as event:
        event.return_value.query.return_value = True
        maker = DPForwardInputsMaker(agent)
    replica = context.dp_rank
    for counts, widths in [((3, 2), (1, 1)), ((3, 0), (1, 1)), ((0, 2), (1, 1)),
                           ((1, 2), (3, 1)), ((0, 0), (1, 1))]:
        if counts[replica]:
            real = strategy.make_dummy(counts[replica], is_decoding=widths[replica] == 1,
                                       device=device, max_q_seqlen=widths[replica])
            real.is_dummy = False
            agent._in_que.put_nowait(dict(inputs=real))
        inputs = (await maker.get())['inputs']
        assert inputs.is_dummy == (counts[replica] == 0)
        prepared, _ = await agent._prepare_dp_v1(inputs)
        if not any(counts):
            assert prepared is None
            continue
        batches = [max(n, 1) for n in counts]  # An idle replica supplies one dummy decode row.
        tokens = [n * w for n, w in zip(batches, widths)]
        assert prepared.dp_meta.dp_batches == [n for n in batches for _ in range(WORLD // 2)]
        cfg = context.dist_config
        assert prepared.dp_meta.tp_sizes == (tokens if cfg.mlp_tp > cfg.attn_tp else [tokens[replica]])
        assert prepared.dp_meta.moe_tp_sizes == (tokens if cfg.moe_tp > cfg.attn_tp else [tokens[replica]])
        assert prepared.global_is_decoding() == (max(widths) == 1)
        if prepared.global_is_decoding():
            assert runner.get_meta().padding_batch_size == max(tokens)
        if prepared.is_decoding:
            rows = torch.arange(tokens[replica], dtype=torch.float32, device=device) * WORLD
            gathered = get_dcp_manager().gather_query((rows + context.rank).view(-1, 1, 1))
            torch.testing.assert_close(gathered[..., 0], rows[:, None] + torch.tensor(expected_dcp, device=device))


def _check_captured_gather(context, device, expected_dcp):
    # The DCP group collective must stay capturable: decode replays it inside
    # CUDA graphs. Warm up on a side stream, capture, mutate the input, then
    # verify the replay reads current memory contents.
    group = context.dcp_group.gpu_group
    rank = context.rank
    inp = torch.tensor([rank], dtype=torch.float32, device=device)
    out = torch.empty(len(expected_dcp), dtype=torch.float32, device=device)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(3):
            dist.all_gather_into_tensor(out, inp, group=group)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.all_gather_into_tensor(out, inp, group=group)
    inp.fill_(rank + 100)
    graph.replay()
    torch.cuda.synchronize()
    expected = sorted([100.0 + r for r in expected_dcp])
    assert sorted(out.tolist()) == expected, f'rank={rank} out={out.tolist()}'
    # NCCL teardown hangs if a captured graph still references the
    # communicator: drop the graph, sync, and align before destroying.
    del graph
    torch.cuda.synchronize()


def _topology_worker(rank, rendezvous, dcp, tp=8, dp=2, ep=8, backend='nccl', mlp_tp=None, moe_tp=None):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager

    torch.set_num_threads(1)
    device = torch.device('cuda', rank) if backend == 'nccl' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=120))
    attn_tp = WORLD // dp
    config = PytorchEngineConfig(tp=tp, dp=dp, ep=ep, dcp=dcp, mlp_tp_size=mlp_tp, moe_tp_size=moe_tp,
                                 dp_rank=rank // attn_tp)
    cfg = DistConfig.from_engine_config(config)
    assert (cfg.world_size, cfg.attn_tp) == (WORLD, attn_tp)
    assert cfg.mlp_tp == (mlp_tp or tp)
    assert cfg.moe_tp == (moe_tp or (1 if ep > 1 else cfg.mlp_tp))
    context = DistContext.build(rank, cfg, ccl_backend=backend)
    try:
        with get_dist_manager().context(context):
            expected_dcp = _check_rank_groups(context, device)
            if dp == 2:
                asyncio.run(_check_uneven_dp_requests(context, device, expected_dcp))
            if device.type == 'cuda':
                _check_captured_gather(context, device, expected_dcp)
        dist.barrier(group=context.cpu_group)
    finally:
        context.close()
        dist.destroy_process_group()


def _gloo_topology_worker(rank, rendezvous):
    layouts = [(8, 1, 1, 2), (8, 1, 8, 2), (8, 2, 1, 2), (8, 2, 8, 2), (8, 2, 8, 4), (4, 4, 8, 2)]
    for tp, dp, ep, dcp in layouts:
        _topology_worker(rank, f'{rendezvous}-{tp}-{dp}-{ep}-{dcp}', dcp, tp, dp, ep, 'gloo')
    _topology_worker(rank, f'{rendezvous}-mlp4', 2, 8, 2, 1, 'gloo', mlp_tp=4, moe_tp=8)


def _dp_ep_gqa_worker(rank, rendezvous):
    from lmdeploy.messages import QuantPolicy
    from tests.pytorch.test_dcp_gqa_reference import _gqa_worker
    _gqa_worker(rank, rendezvous, QuantPolicy.NONE, world_size=WORLD, dist_spec=(8, 2, 8, 2))


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight idle CUDA GPUs')
@pytest.mark.parametrize('dcp', [2, 4])
def test_dcp_groups_inside_attn_tp_under_dp_ep(tmp_path, dcp):
    spawn_with_timeout(_topology_worker, args=(f'file://{tmp_path}/topo{dcp}', dcp), nprocs=WORLD,
                       timeout=300)


@pytest.mark.skipif(not dist.is_gloo_available(), reason='requires Gloo')
def test_dcp_worker_groups_with_gloo(tmp_path):
    spawn_with_timeout(_gloo_topology_worker, args=(f'file://{tmp_path}/topo',), nprocs=WORLD, timeout=240)


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight idle CUDA GPUs')
def test_dcp_multiple_mlp_tp_groups(tmp_path):
    spawn_with_timeout(_topology_worker, args=(f'file://{tmp_path}/mlp_groups', 2, 4, 4, 8), nprocs=WORLD,
                       timeout=300)


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight idle CUDA GPUs')
def test_dcp_with_explicit_mlp_and_expert_groups(tmp_path):
    spawn_with_timeout(_topology_worker, args=(f'file://{tmp_path}/mlp4', 2, 8, 2, 1, 'nccl', 4, 8),
                       nprocs=WORLD, timeout=300)


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight idle CUDA GPUs')
def test_gqa_dcp_communication_under_dp_ep(tmp_path):
    """DCP attention correctness (all modes) on the TP8/DP2/EP8/DCP2 grid."""
    spawn_with_timeout(_dp_ep_gqa_worker, args=(f'file://{tmp_path}/gqa_dp_ep', ), nprocs=WORLD,
                       timeout=600)
