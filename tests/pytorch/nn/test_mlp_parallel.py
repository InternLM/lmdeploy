# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from lmdeploy.pytorch.config import DistConfig, TPMode
from lmdeploy.pytorch.distributed import DistGroup, get_dist_manager
from lmdeploy.pytorch.models.glm4_moe import Glm4MoeMLP
from lmdeploy.pytorch.models.qwen2_moe import Qwen2MoeMLP
from lmdeploy.pytorch.models.qwen3_moe import Qwen3MoeMLP
from tests.pytorch.distributed_test_utils import spawn_with_timeout

MLP_CLASSES = [Glm4MoeMLP, Qwen2MoeMLP, Qwen3MoeMLP]


@pytest.mark.parametrize('model_class', MLP_CLASSES)
@pytest.mark.parametrize('mlp_tp', [1, 4, 8])
@pytest.mark.parametrize('dcp', [1, 2])
@pytest.mark.parametrize('rank', [0, 7])
def test_dense_mlp_weights_follow_mlp_group(model_class, mlp_tp, dcp, rank):
    manager = get_dist_manager()
    cfg = DistConfig(tp=8, dp=2, mlp_tp=mlp_tp, dcp=dcp)
    context = replace(manager.current_context(), dist_config=cfg,
                      attn_tp_group=DistGroup(rank=rank % 4), mlp_tp_group=DistGroup(rank=rank % mlp_tp))
    with manager.context(context):
        layer = model_class(SimpleNamespace(hidden_size=16, intermediate_size=64), dtype=torch.float32,
                            device=torch.device('cpu'))
        assert (layer.gate_up_proj.tp, layer.down_proj.tp) == (mlp_tp, mlp_tp)
        assert layer.gate_up_proj.weight.shape == (128 // mlp_tp, 16)
        assert layer.down_proj.weight.shape == (16, 64 // mlp_tp)
        assert layer.gate_up_proj.dp_gather == (mlp_tp > cfg.attn_tp)
        assert layer.down_proj.tp_mode == (TPMode.DP_TP if mlp_tp > cfg.attn_tp else TPMode.DEFAULT)
        gate = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16)
        down = gate.T.contiguous()
        layer.gate_up_proj.weight_loader(layer.gate_up_proj.weight, gate, 0)
        layer.gate_up_proj.weight_loader(layer.gate_up_proj.weight, gate + 1, 1)
        layer.down_proj.weight_loader(layer.down_proj.weight, down)
        shard = rank % mlp_tp
        expected = torch.cat([gate.chunk(mlp_tp)[shard], (gate + 1).chunk(mlp_tp)[shard]])
        torch.testing.assert_close(layer.gate_up_proj.weight, expected)
        torch.testing.assert_close(layer.down_proj.weight, down.chunk(mlp_tp, dim=1)[shard])


@pytest.mark.parametrize('model_class', [Glm4MoeMLP, Qwen2MoeMLP])
@pytest.mark.parametrize('dp,ep,mlp_tp', [(1, 1, 8), (1, 8, 8), (2, 1, 1), (2, 1, 8), (2, 8, 8)])
def test_shared_expert_retains_its_reduction_layout(model_class, dp, ep, mlp_tp):
    cfg = DistConfig(tp=8, dp=dp, ep=ep, mlp_tp=mlp_tp)
    manager = get_dist_manager()
    with manager.context(replace(manager.current_context(), dist_config=cfg)):
        layer = model_class(SimpleNamespace(hidden_size=16, intermediate_size=64), dtype=torch.float32,
                            device=torch.device('meta'), is_shared_expert=True, all_reduce=False)
        expected_tp = 1 if model_class is Glm4MoeMLP and dp > 1 else cfg.attn_tp
        assert (layer.gate_up_proj.tp, layer.down_proj.tp) == (expected_tp, expected_tp)
        assert not layer.gate_up_proj.dp_gather
        assert not layer.down_proj.all_reduce
        assert layer.down_proj.tp_mode == TPMode.DEFAULT


@pytest.mark.parametrize('dcp', [1, 2])
def test_hy3_shared_expert_uses_attention_tp(monkeypatch, dcp):
    from lmdeploy.pytorch.models import hy3

    config = SimpleNamespace(hidden_size=16, moe_intermediate_size=64, num_experts=8,
                             num_shared_experts=1, num_experts_per_tok=1, router_scaling_factor=1.,
                             enable_moe_fp32_combine=True)
    # Only the shared branch is under test. The routed branch needs an EP process group.
    monkeypatch.setattr(hy3, 'build_fused_moe', lambda *args, **kwargs: torch.nn.Identity())
    dist_config = DistConfig(tp=8, dp=2, ep=8, dcp=dcp)
    manager = get_dist_manager()
    with manager.context(replace(manager.current_context(), dist_config=dist_config)):
        moe = hy3.Hy3MoE(config, layer_idx=0, dtype=torch.float32, device=torch.device('meta'))
        shared = moe.shared_mlp
        assert (shared.gate_up_proj.tp, shared.down_proj.tp) == (4, 4)
        assert not shared.gate_up_proj.dp_gather
        assert not shared.down_proj.all_reduce
        assert moe._all_reduce


def _mlp_reference_worker(rank, rendezvous, dtype, dp):
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.model_inputs import DPMeta, StepContextManager, get_step_ctx_manager, step_ctx_manager

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=8,
                            timeout=timedelta(seconds=90))
    try:
        generator = torch.Generator().manual_seed(42)
        gate, up = [(torch.randn(64, 16, generator=generator) * 0.1).to(device, dtype) for _ in range(2)]
        down = (torch.randn(16, 64, generator=generator) * 0.1).to(device, dtype)
        # With four replicas, [0..3] and [4..7] are independent MLP groups.
        tp, ep, moe_tp, mlp_sizes, rows = ((8, 1, 4, (1, 4, 8), [3, 1]) if dp == 2
                                           else (4, 8, 1, (4,), [3, 1, 2, 4]))
        attn_tp = 8 // dp
        replica = rank // attn_tp
        rows_per_rank = [count for count in rows for _ in range(attn_tp)]
        inputs = torch.randn(sum(rows), 16, generator=generator).to(device, dtype)
        local = inputs.split(rows)[replica]
        expected = F.linear(F.silu(F.linear(local, gate)) * F.linear(local, up), down)
        tolerance = 2e-5 if dtype == torch.float32 else 2e-3
        for dcp in (1, 2):
            for mlp_tp in mlp_sizes:
                cfg = DistConfig(tp=tp, dp=dp, ep=ep, dp_rank=replica, mlp_tp=mlp_tp, moe_tp=moe_tp, dcp=dcp)
                context = DistContext.build(rank, cfg)
                try:
                    with get_dist_manager().context(context), step_ctx_manager(StepContextManager()):
                        step = SimpleNamespace(dp_meta=DPMeta.build(len(local), rows_per_rank))
                        with get_step_ctx_manager().context(step):
                            for cls in MLP_CLASSES:
                                layer = cls(SimpleNamespace(hidden_size=16, intermediate_size=64),
                                            dtype=dtype, device=device)
                                layer.gate_up_proj.weight_loader(layer.gate_up_proj.weight, gate, 0)
                                layer.gate_up_proj.weight_loader(layer.gate_up_proj.weight, up, 1)
                                layer.down_proj.weight_loader(layer.down_proj.weight, down)
                                actual = layer(local)
                                error = None
                                try:
                                    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
                                except AssertionError as exc:
                                    error = f'rank={rank}, {cls.__name__}, mlp_tp={mlp_tp}, dcp={dcp}: {exc}'
                                # Every rank exits together when a numerical comparison fails.
                                failures = [None] * 8
                                dist.all_gather_object(failures, error, group=context.cpu_group)
                                assert not any(failures), '\n'.join(filter(None, failures))
                                del layer
                        dist.barrier(group=context.cpu_group)
                finally:
                    context.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight idle CUDA GPUs')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
@pytest.mark.parametrize('dp', [2, 4])
def test_dense_mlp_matches_reference_with_uneven_dp_inputs(tmp_path, dtype, dp):
    spawn_with_timeout(_mlp_reference_worker, args=(f'file://{tmp_path}/mlp', dtype, dp), nprocs=8, timeout=240)
