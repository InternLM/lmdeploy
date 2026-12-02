# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from lmdeploy.pytorch.config import DistConfig, QuantizationConfig, TPMode
from lmdeploy.pytorch.distributed import DistGroup, get_dist_manager
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.glm4_moe import Glm4MoeMLP
from lmdeploy.pytorch.models.hy3 import Hy3MLP
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.models.qwen2_moe import Qwen2MoeMLP
from lmdeploy.pytorch.models.qwen3_moe import Qwen3MoeMLP
from tests.pytorch.distributed_test_utils import spawn_with_timeout

MLP_CLASSES = [Glm4MoeMLP, Qwen2MoeMLP, Qwen3MoeMLP]


@pytest.mark.parametrize('model_class', [*MLP_CLASSES, Hy3MLP])
@pytest.mark.parametrize('method', ['smooth_quant', 'awq'])
@pytest.mark.parametrize('mlp_tp,dcp', [(4, 1), (4, 2), (2, 1)])
def test_quantized_dense_mlp_layout(model_class, method, mlp_tp, dcp):
    config = SimpleNamespace(hidden_size=128, intermediate_size=512, quantization_config={'quant_method': method})
    quant = QuantizationConfig.from_config(config)
    manager = get_dist_manager()
    cfg = DistConfig(tp=4, dp=2, mlp_tp=mlp_tp, dcp=dcp)
    with manager.context(replace(manager.current_context(), dist_config=cfg)), \
            build_model_context(BuildModelContext(quant_config=quant)):
        layer = model_class(config, dtype=torch.float16, device=torch.device('meta'))
    assert layer.gate_up_proj.out_features == 2 * config.intermediate_size // mlp_tp
    assert layer.down_proj.in_features == config.intermediate_size // mlp_tp
    assert layer.gate_up_proj.dp_gather == (mlp_tp > cfg.attn_tp)
    assert layer.down_proj.tp == mlp_tp


@pytest.mark.parametrize('quant_config,width,shard_widths', [
    (None, 514, [129, 129, 128, 128]),
    ({'quant_method': 'smooth_quant'}, 514, [129, 129, 128, 128]),
    ({'quant_method': 'fp8', 'activation_scheme': 'static'}, 514, [129, 129, 128, 128]),
    ({'quant_method': 'awq'}, 768, [256, 256, 128, 128]),
    ({'quant_method': 'fp8', 'weight_block_size': [128, 128]}, 768, [256, 256, 128, 128]),
], ids=['float', 'w8a8', 'static-fp8', 'awq', 'block-fp8'])
def test_dense_mlp_loads_uneven_checkpoint_shards(quant_config, width, shard_widths):
    config = SimpleNamespace(hidden_size=128, intermediate_size=width, quantization_config=quant_config)
    quant = QuantizationConfig.from_config(config)
    manager = get_dist_manager()
    cfg = DistConfig(tp=4, dp=2)
    gate_dim, down_dim = (1, 0) if (quant_config or {}).get('quant_method') == 'awq' else (0, 1)
    with build_model_context(BuildModelContext(quant_config=quant)):
        full = Qwen3MoeMLP(config, dtype=torch.float16, device=torch.device('cpu'))
        for rank, local_width in enumerate(shard_widths):
            ctx = replace(manager.current_context(), dist_config=cfg, mlp_tp_group=DistGroup(rank=rank))
            with manager.context(ctx):
                layer = Qwen3MoeMLP(config, dtype=torch.float16, device=torch.device('cpu'))
            assert layer.gate_up_proj.all_out_features == [local_width, local_width]
            assert layer.down_proj.in_features == local_width
            for gate_up, src, dst in [(True, full.gate_up_proj, layer.gate_up_proj),
                                      (False, full.down_proj, layer.down_proj)]:
                dim = gate_dim if gate_up else down_dim
                for name, original in src.named_parameters(recurse=False):
                    # The static input scale and per-output-channel down scales are replicated.
                    if name == 'input_scale' or (not gate_up and name in ('scale', 'weight_scale')):
                        continue
                    target = getattr(dst, name)
                    values = torch.arange(original.numel()).reshape(original.shape).remainder(251).to(original.dtype)
                    pieces = values.chunk(2, dim=dim) if gate_up else (values,)
                    expected = []
                    for index, piece in enumerate(pieces):
                        if gate_up:
                            target.weight_loader(target, piece, index)
                        else:
                            target.weight_loader(target, piece)
                        channels_per_entry = width // piece.size(dim)
                        start = sum(shard_widths[:rank]) // channels_per_entry
                        expected.append(piece.narrow(dim, start, local_width // channels_per_entry))
                    torch.testing.assert_close(target.float(), torch.cat(expected, dim=dim).float(), rtol=0, atol=0)


@pytest.mark.parametrize('width', [384, 576])
def test_block_fp8_mlp_requires_complete_local_blocks(width):
    config = SimpleNamespace(hidden_size=128, intermediate_size=width,
                             quantization_config={'quant_method': 'fp8', 'weight_block_size': [128, 128]})
    manager = get_dist_manager()
    ctx = replace(manager.current_context(), dist_config=DistConfig(tp=4, dp=2))
    build_ctx = BuildModelContext(quant_config=QuantizationConfig.from_config(config))
    with manager.context(ctx), build_model_context(build_ctx):
        with pytest.raises(ValueError, match=f'Block FP8 MLP width {width}'):
            Qwen3MoeMLP(config, dtype=torch.float16, device=torch.device('meta'))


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


@torch.no_grad()
def _quantized_mlp_outputs(rank, device, x, quant_config, tp):
    """Use identical quantized weight shards in the reference and DP runs."""
    from lmdeploy.pytorch.nn import RMSNorm

    width = 128 * tp if quant_config['quant_method'] == 'smooth_quant' else 768
    config = SimpleNamespace(hidden_size=128, intermediate_size=width, quantization_config=quant_config)
    quant = QuantizationConfig.from_config(config)
    with build_model_context(BuildModelContext(quant_config=quant)):
        layer = Qwen3MoeMLP(config, dtype=x.dtype, device=device)
        gen = torch.Generator(device=device).manual_seed(42 + rank)
        for proj in (layer.gate_up_proj, layer.down_proj):
            if quant.quant_method in ('smooth_quant', 'fp8'):
                weights = torch.randint(-16, 16, proj.weight.shape, dtype=torch.int8, device=device, generator=gen)
                proj.weight.copy_(weights)
                if quant.quant_method == 'smooth_quant':
                    scale = proj.scale
                elif quant.weight_block_size:
                    scale = proj.weight_scale_inv
                else:
                    proj.input_scale.fill_(0.02)
                    scale = proj.weight_scale
                scale.uniform_(0.005, 0.015, generator=gen)
            else:
                proj.qweight.random_(0, 2**31, generator=gen)
                proj.qzeros.fill_(0x77777777)
                proj.scales.uniform_(0.01, 0.03, generator=gen)
            proj.update_weights()
        outputs = [layer(x)]
        if quant.quant_method == 'smooth_quant':
            norm = RMSNorm(128, dtype=x.dtype, device=device, quant_config=quant)
            norm.weight.fill_(1)
            outputs.append(layer(norm(x)))  # Prequantized activations carry one scale per token.
        return outputs


def _quantized_mlp_worker(rank, rendezvous, world):
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.model_inputs import DPMeta, StepContextManager, get_step_ctx_manager, step_ctx_manager

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=90))
    try:
        rows = [3, 2]
        replica = rank // (world // 2)
        x = torch.randn(1, sum(rows), 128, generator=torch.Generator().manual_seed(17)).to(device, torch.float16)
        local = x.split(rows, dim=1)[replica]
        quant_configs = [dict(quant_method='smooth_quant'), dict(quant_method='awq')]
        if torch.cuda.get_device_capability(device)[0] >= 9:
            quant_configs.append(dict(quant_method='smooth_quant', quant_dtype='float8_e4m3fn'))
            quant_configs.append(dict(quant_method='fp8', weight_block_size=[128, 128]))
            quant_configs.append(dict(quant_method='fp8', activation_scheme='static'))
        outputs = []
        # Ordinary TP processes both replicas' rows and provides the numerical reference
        # with the same quantization domains and weight shards as the distributed MLP.
        layouts = [(1, 1), (2, 1)]
        if world == 4:
            layouts.append((2, 2))
        for dp, dcp in layouts:
            cfg = DistConfig(tp=world, dp=dp, dcp=dcp, dp_rank=replica if dp > 1 else 0)
            context = DistContext.build(rank, cfg)
            try:
                with get_dist_manager().context(context), step_ctx_manager(StepContextManager()):
                    inputs = local if dp > 1 else x
                    sizes = [r for r in rows for _ in range(world // 2)] if dp > 1 else [x.size(1)] * world
                    step = SimpleNamespace(dp_meta=DPMeta.build(inputs.size(1), sizes))
                    with get_step_ctx_manager().context(step):
                        results = []
                        for quant_config in quant_configs:
                            results.extend(_quantized_mlp_outputs(rank, device, inputs, quant_config, world))
                        outputs.append(results)
            finally:
                context.close()
        for results in outputs[1:]:
            for actual, full in zip(results, outputs[0]):
                torch.testing.assert_close(actual, full.split(rows, dim=1)[replica], rtol=0.003, atol=0.003)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world', [2, 4])
def test_quantized_dense_mlp_matches_tp_with_uneven_dp_inputs(tmp_path, world):
    if torch.cuda.device_count() < world:
        pytest.skip(f'requires {world} CUDA GPUs')
    spawn_with_timeout(_quantized_mlp_worker, args=(f'file://{tmp_path}/quant_mlp', world),
                       nprocs=world, timeout=240)
