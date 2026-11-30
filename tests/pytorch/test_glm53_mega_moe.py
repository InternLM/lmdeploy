# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import os
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda.graph_runner.standard import StandardDecoderPiecewiseGraphRuntime
from lmdeploy.pytorch.backends.cuda.moe.mega_moe import DeepGemmMegaMoE, Sm90MegaMoE
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.model_inputs import DPMeta
from lmdeploy.pytorch.nn.moe.blocked_fp8 import LinearWeightsBlockedF8


@pytest.mark.parametrize('backend', ['default', 'deepgemm_mega_moe', 'flashinfer_mega_moe'])
def test_sm90_mega_moe_backend_is_passed_to_the_model_builder(backend):
    cfg = PytorchEngineConfig(dp=8, ep=8, tp=1, moe_backend=backend)
    assert ConfigBuilder.build_backend_config(cfg).moe_backend == backend


@pytest.mark.parametrize('change', [dict(dp=1), dict(ep=4), dict(tp=2), dict(device_type='maca')])
def test_sm90_mega_moe_rejects_an_incompatible_topology(change):
    config = dict(dp=8, ep=8, tp=1, moe_backend='deepgemm_mega_moe') | change
    with pytest.raises(ValueError, match=r'DP8 \+ EP8 \+ TP1'):
        PytorchEngineConfig(**config)


def test_unknown_moe_backend_raises():
    with pytest.raises(ValueError, match='Unsupported PyTorch MoE backend'):
        PytorchEngineConfig(moe_backend='unknown')


def test_mega_moe_frontend_keeps_the_peer_device_order(monkeypatch):
    launcher = importlib.import_module('lmdeploy.serve.openai.launch_server')
    order = '6,5,4,3,2,1,0,7'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', order)
    monkeypatch.delenv('LMDEPLOY_EP_CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(os, 'setpgrp', lambda: None)
    seen = {}

    def mock_serve(*args, **kwargs):
        seen['frontend'] = os.environ['CUDA_VISIBLE_DEVICES']
        seen['peers'] = os.environ['LMDEPLOY_EP_CUDA_VISIBLE_DEVICES']

    monkeypatch.setattr(launcher, 'serve', mock_serve)
    config = PytorchEngineConfig(dp=8, ep=8, tp=1, moe_backend='deepgemm_mega_moe')
    launcher._run_server([2], 'glm53', backend_config=config)
    assert seen == {'frontend': '4', 'peers': order}


def test_interleaved_gate_up_loads_only_the_updated_expert_shard():
    gate_up = LinearWeightsBlockedF8(2, 128, 256, 'gate_up', 128, torch.float8_e4m3fn, torch.device('cpu'),
                                     expert_list=[12, 13])
    gate_up.gate_up_interleave = 8
    payload = gate_up.weight.view(torch.uint8)
    payload.zero_()
    gate = torch.arange(128 * 128, dtype=torch.int32).to(torch.uint8).view(128, 128)
    up = gate.flip(0)
    for name, values in [('gate', gate), ('up', up)]:
        gate_up.weight.weight_loader(gate_up.weight, values.view(torch.float8_e4m3fn), 13, name)
    gate_up.update_weight(gate_up.weight, gate_up.weight_scale_inv)
    packed = payload[1].view(-1, 2, 8, 128)
    assert torch.equal(packed[:, 0].reshape(128, 128), gate)
    assert torch.equal(packed[:, 1].reshape(128, 128), up)
    replacement = gate ^ 0x1F
    gate_up.weight.weight_loader(gate_up.weight, replacement.view(torch.float8_e4m3fn), 13, 'gate')
    assert torch.equal(packed[:, 0].reshape(128, 128), replacement)
    assert torch.equal(packed[:, 1].reshape(128, 128), up)
    assert not payload[0].any()
    scales = gate_up.weight_scale_inv
    scales.data.zero_()
    scales.weight_loader(scales, torch.tensor([[2.]]), 13, 'gate')
    scales.weight_loader(scales, torch.tensor([[7.]]), 13, 'up')
    scales.weight_loader(scales, torch.tensor([[5.]]), 13, 'gate')
    assert scales.tolist() == [[[0.], [0.]], [[5.], [7.]]]


@pytest.mark.parametrize(('decoding', 'counts', 'budget', 'expected'), [
    (True, (8,) * 8, 8192, 32),
    (True, (32,) * 8, 16, 32),  # verify capacity is independent of prefill
    (False, (0,) * 7 + (32,), 8192, 32),
    (False, (4,) * 7 + (33,), 8192, 8192),
    (False, (8192,) * 8, 8192, 8192),
    (False, (4,) * 7 + (4097,), 4096, None),  # reduced after workspace allocation
    (False, (4,) * 7 + (17,), 16, None),
    (False, None, 8192, None),
])
def test_common_workspace_selection(decoding, counts, budget, expected):
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 32
    runner.prefill_runners = (SimpleNamespace(capacity=8192),)
    context = SimpleNamespace(global_is_decoding=lambda: decoding, dp_meta=DPMeta(dp_token_counts=counts),
                              cache_config=SimpleNamespace(max_prefill_token_num=budget))
    selected = runner.for_step(context)
    assert (selected.capacity if selected else None) == expected


def test_oversized_multimodal_span_falls_back_for_the_entire_group(monkeypatch):
    from lmdeploy.pytorch.long_context import get_long_context_chunk_capacity
    from lmdeploy.pytorch.models import glm5_next
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    budget = 4096
    seq = SimpleNamespace(prefill_input_shift=1, get_chunk_limit_multimodals=lambda: {
        'image': [SimpleNamespace(start=0, end=8193)]})
    span = get_long_context_chunk_capacity(seq, budget)
    assert span == 8193
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 128
    runner.prefill_runners = (SimpleNamespace(capacity=8192),)
    moe = Glm5NextMoE.__new__(Glm5NextMoE)
    torch.nn.Module.__init__(moe)
    moe.mega_moe = runner
    moe.experts = lambda hidden, weights, ids: hidden + 10
    moe.shared_experts = lambda hidden: hidden + 1
    moe._all_reduce_shared_experts = False
    counts = (4,) * 6 + (0, span)
    context = SimpleNamespace(global_is_decoding=lambda: False, dp_meta=DPMeta(dp_token_counts=counts),
                              cache_config=SimpleNamespace(max_prefill_token_num=budget))
    monkeypatch.setattr(glm5_next, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: context))
    for rows in counts:
        hidden = torch.zeros(rows, 1)
        torch.testing.assert_close(moe._forward_experts_impl(hidden, None, None), hidden + 11)


def test_calibrated_budget_is_returned_to_frontend_and_workers(monkeypatch):
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor, RayWorkerWrapper

    group = object()
    worker = SimpleNamespace(dist_ctx=SimpleNamespace(cpu_group=group))

    def all_reduce(value, op, group):
        assert group is worker.dist_ctx.cpu_group and op == torch.distributed.ReduceOp.MIN
        assert value.device.type == 'cpu' and value.item() == 4096
        value.fill_(2048)

    monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)

    submitted = []

    def rpc(method, args):
        if method == 'common_prefill_budget':
            return [RayWorkerWrapper.common_prefill_budget(worker, *args)]
        assert method == 'set_cache_config'
        submitted.append(tuple(config.max_prefill_token_num for config in args))

    host = SimpleNamespace(backend_config=SimpleNamespace(moe_backend='deepgemm_mega_moe'), collective_rpc=rpc)
    cache = SimpleNamespace(max_prefill_token_num=4096)
    draft = SimpleNamespace(max_prefill_token_num=4096)
    RayExecutor.set_cache_config(host, cache, draft)
    assert (cache.max_prefill_token_num, draft.max_prefill_token_num) == submitted[0] == (2048, 2048)


def test_mixed_step_can_use_small_exact_piecewise_shapes():
    model = SimpleNamespace(piecewise_cuda_graph_token_padding=False)
    runtime = StandardDecoderPiecewiseGraphRuntime(model, 32, exact_capture_tokens=(1, 2, 4, 8, 16, 64))
    context = SimpleNamespace(enable_microbatch=False, local_adapter_ids=None)
    assert runtime.get_capture_token_sizes() == [1, 2, 4, 8, 16, 32]
    descriptor = runtime.get_piecewise_graph_descriptor(context, {'input_ids': torch.empty(1, 8)})
    assert descriptor.token_bucket == 8
    assert runtime.get_piecewise_graph_descriptor(context, {'input_ids': torch.empty(1, 9)}) is None


@pytest.mark.parametrize('reduce_shared', [False, True])
def test_fallback_moe_reduces_only_the_shared_contribution(monkeypatch, reduce_shared):
    from lmdeploy.pytorch.models import deepseek_v2

    moe = deepseek_v2.DeepseekV2MoE.__new__(deepseek_v2.DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = lambda hidden, routed_experts: (None, None)
    moe.experts = lambda hidden, weights, ids: hidden + 10
    moe.shared_experts = lambda hidden: hidden + 1
    moe._all_reduce = False
    moe._all_reduce_shared_experts = reduce_shared
    moe._shared_expert_tp_group = object()
    groups = []

    def all_reduce(shared, group):
        groups.append(group)
        shared.mul_(2)

    monkeypatch.setattr(deepseek_v2.dist, 'all_reduce', all_reduce)
    hidden = torch.tensor([[[2.], [4.]]])
    actual = moe(hidden)
    expected = hidden + 10 + (hidden + 1) * (2 if reduce_shared else 1)
    torch.testing.assert_close(actual, expected)
    assert groups == ([moe._shared_expert_tp_group] if reduce_shared else [])


def test_megamoe_dummy_and_live_graph_padding_routes(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    interpreting = os.getenv('TRITON_INTERPRET') == '1'
    if not interpreting and not torch.cuda.is_available():
        pytest.skip('requires CUDA or TRITON_INTERPRET=1')
    device = 'cpu' if interpreting else 'cuda'
    rows, hidden_size, top_k = 3, 128, 8
    hidden = torch.ones(rows, hidden_size, dtype=torch.bfloat16, device=device)
    ids = torch.arange(top_k, device=device).repeat(rows, 1).int()
    weights = torch.ones(rows, top_k, device=device)
    runner = object.__new__(DeepGemmMegaMoE)
    runner.hidden_size, runner.top_k, runner.output_scale = hidden_size, top_k, 2.5
    runner.workspace = SimpleNamespace(
        x=torch.empty_like(hidden, dtype=torch.float8_e4m3fn), x_sf=torch.empty(rows, 1, device=device),
        shared_l1_acts=torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
        shared_l1_acts_sf=torch.empty(1, 128, device=device).T,
        topk_idx=torch.empty_like(ids), topk_weights=torch.empty_like(weights))
    ctx = SimpleNamespace(is_dummy=True, moe_valid_token_count=None, dp_meta=object())
    manager = SimpleNamespace(current_context=lambda: ctx)
    monkeypatch.setattr(mega_moe, 'get_step_ctx_manager', lambda: manager)

    def stage():
        runner.stage_inputs(hidden, weights, ids, 64)

    stage()
    assert (runner.workspace.topk_idx == -1).all() and (runner.workspace.topk_weights == 0).all()
    binder = object.__new__(CUDASingleGraphRunner)
    binder._ctx_mgr = manager
    binder.meta = SimpleNamespace(device=device)
    binder._moe_valid_token_count = None
    binder.model = SimpleNamespace(fill_buffers_cudagraph=lambda meta, **kwargs: kwargs,
                                   update_context_cudagraph=lambda meta, context: None)
    binder._bind_inputs(input_ids=ids[:1, :1])
    count = ctx.moe_valid_token_count
    stage()
    replay = stage
    if not interpreting:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stage()
        replay = graph.replay
    for n in (2, 0, 3):
        ctx.is_dummy = n == 0
        binder._bind_inputs(input_ids=ids[:max(1, n), :1])
        assert ctx.moe_valid_token_count is count and count.item() == n
        replay()
        assert torch.equal(runner.workspace.topk_idx[:n], ids[:n])
        assert torch.equal(runner.workspace.topk_weights[:n], weights[:n] * 2.5)
        assert (runner.workspace.topk_idx[n:] == -1).all() and (runner.workspace.topk_weights[n:] == 0).all()


def test_fused_runner_owns_shared_contribution(monkeypatch):
    from lmdeploy.pytorch.models import glm5_next

    moe = glm5_next.Glm5NextMoE.__new__(glm5_next.Glm5NextMoE)
    torch.nn.Module.__init__(moe)
    routed_weights, shared_weights = object(), object()
    monkeypatch.setattr(type(moe), 'mega_moe_weights', property(lambda self: routed_weights))
    monkeypatch.setattr(type(moe), 'mega_moe_shared_weights', property(lambda self: shared_weights))
    monkeypatch.setattr(glm5_next, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: None))

    def fused(hidden, weights, ids, experts, shared):
        assert experts is routed_weights and shared is shared_weights
        return hidden + 11

    fused.fuses_shared_expert = True
    moe.mega_moe = SimpleNamespace(for_step=lambda ctx: fused)
    moe.shared_experts = lambda hidden: pytest.fail('Shared output already included by the fused runner.')
    assert moe._forward_experts_impl(torch.tensor([0]), None, None).item() == 11


def test_deepep_prefill_projection_uses_interleaved_weight_and_original_scales():
    runner = object.__new__(Sm90MegaMoE)
    weight = torch.zeros((2, 256, 128), dtype=torch.float8_e4m3fn)
    scales = torch.tensor([[[2.], [7.]], [[3.], [9.]]])
    experts = SimpleNamespace(gate_up=SimpleNamespace(), impl=SimpleNamespace())
    inputs = torch.zeros(1, 128), torch.ones(1, 1)
    indices = torch.tensor([1])

    def gemm(x, w, dst, m_indices):
        assert x is inputs and w[0] is weight and w[1] is scales and m_indices is indices
        dst.fill_(2)

    runner._gemm_gate_up = gemm
    runner._interleaved_act = lambda x: x.view(1, 16, 2, 8)[:, :, 0].reshape(1, 128)
    runner.configure_experts(experts)
    assert experts.gate_up.gate_up_interleave == 8
    result = experts.impl.prefill_gate_up_projection(inputs, (weight, scales), indices)
    assert result.shape == (1, 128) and (result == 2).all()


@pytest.mark.parametrize(('prefill_limit', 'capacities'), [(8193, [144, 8193]), (64, [144])])
def test_model_workspace_build_uses_configured_limits(monkeypatch, prefill_limit, capacities):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    dist_config = SimpleNamespace(dp=8, ep=8, tp=1)
    ctx = SimpleNamespace(dist_config=dist_config, ep_gpu_group=object())
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(model_inputs.dist, 'get_ep_world_rank', lambda: (8, 0))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    model = SimpleNamespace(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=288,
                            num_experts_per_tok=8, n_shared_experts=1)
    quant = SimpleNamespace(quant_method='fp8', weight_block_size=(128, 128), scale_fmt=None)
    build = model_inputs.BuildModelContext(max_batch_size=33, num_spec_tokens=3, quant_config=quant,
                                          max_prefill_token_num=prefill_limit, moe_backend='deepgemm_mega_moe')
    allocated = []

    def allocate(capacity, group, config, *, adaptive_block_m=False):
        assert group is ctx.ep_gpu_group and config is model
        assert adaptive_block_m == bool(allocated)
        allocated.append(capacity)
        return SimpleNamespace(capacity=capacity, prefill_runners=())

    monkeypatch.setattr(mega_moe, 'DeepGemmMegaMoE', allocate)
    runner = mega_moe.build_sm90_mega_moe(model, torch.bfloat16, torch.device('cuda'), build)
    assert allocated == capacities
    assert [r.capacity for r in runner.prefill_runners] == capacities[1:]


def test_piecewise_expert_boundary_uses_logical_rows(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner import piecewise
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    execution = SimpleNamespace(raw_tokens=3)
    monkeypatch.setattr(piecewise, 'eager_boundary', lambda **kwargs: lambda fn: fn)
    monkeypatch.setattr(piecewise, 'get_piecewise_graph_execution', lambda: execution)
    layer = Glm5NextMoE.__new__(Glm5NextMoE)
    torch.nn.Module.__init__(layer)
    layer._piecewise_mega_forward = None
    # Return the tensors seen by the collective so the test can inspect the layout.
    layer._forward_experts_impl = lambda hidden, weights, ids: (hidden, weights, ids)
    layer.enable_piecewise_cuda_graph()
    hidden, weights, ids = torch.randn(8, 128), torch.randn(8, 8), torch.zeros(8, 8, dtype=torch.long)
    for n in (3, 1, 0):
        execution.raw_tokens = n
        result = layer._forward_experts(hidden, weights, ids)
        for raw, padded in zip(result, (hidden, weights, ids)):
            torch.testing.assert_close(raw, padded[:n])


def test_eager_warmup_uses_calibrated_prefill_budget(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    counts = []

    def make_inputs(batch):
        return SimpleNamespace(input_ids=torch.zeros(1, batch), dp_meta=SimpleNamespace(), build_dp_meta=counts.append)

    agent = SimpleNamespace(patched_model=SimpleNamespace(get_prefill_warmup_token_sizes=lambda: []),
                            cache_config=SimpleNamespace(max_batches=32, max_prefill_token_num=16),
                            backend_config=SimpleNamespace(moe_backend='deepgemm_mega_moe'),
                            dist_config=SimpleNamespace(dp=8, world_size=8),
                            _make_prefill_warmup_inputs=make_inputs, _forward_impl=lambda inputs: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    BaseModelAgent._warmup_prefill(agent)
    assert counts == [[16] * 8]


def test_flashinfer_preserves_separate_fc1_scales():
    from lmdeploy.pytorch.backends.cuda.moe.flashinfer_mega_moe import FlashInferMegaMoE

    runner = object.__new__(FlashInferMegaMoE)
    original = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    down = torch.ones(2, 2, 2)
    packed, down_scale = runner.prepare_scales(None, original, None, down)
    assert torch.equal(packed[:, ::2], original[:, :2])
    assert torch.equal(packed[:, 1::2], original[:, 2:])
    assert down_scale is down


def test_flashinfer_workspace_bucket_edges():
    from lmdeploy.pytorch.backends.cuda.moe.flashinfer_mega_moe import FlashInferMegaMoE

    runner = object.__new__(FlashInferMegaMoE)
    runner.capacity = 32
    runner.prefill_runners = tuple(SimpleNamespace(capacity=n) for n in (64, 256, 1024, 8192))
    for value in (0, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 8192, 8193):
        ctx = SimpleNamespace(global_is_decoding=lambda: False, dp_meta=DPMeta(dp_token_counts=(0, 4, value)),
                              cache_config=SimpleNamespace(max_prefill_token_num=8192))
        selected = runner.for_step(ctx)
        assert (selected.capacity if selected else None) == next(
            (size for size in (32, 64, 256, 1024, 8192) if size >= value), None)


def test_flashinfer_pull_clears_stale_routes(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import flashinfer_mega_moe

    interpreting = os.getenv('TRITON_INTERPRET') == '1'
    if not interpreting and not torch.cuda.is_available():
        pytest.skip('requires CUDA or TRITON_INTERPRET=1')
    device = 'cpu' if interpreting else 'cuda'
    runner = object.__new__(flashinfer_mega_moe.FlashInferMegaMoE)
    runner.capacity, runner.hidden_size, runner.top_k, runner.output_scale = 128, 128, 8, 2.5
    x = torch.ones(128, 128, dtype=torch.bfloat16, device=device)
    ids = torch.arange(8, device=device, dtype=torch.int32).expand(128, 8).contiguous()
    ws = runner.workspace = SimpleNamespace(x=torch.empty_like(x, dtype=torch.float8_e4m3fn),
                                            x_sf=torch.empty(128, 1, device=device), topk_idx=ids.clone(),
                                            topk_weights=torch.full_like(ids, 7., dtype=torch.float32))
    weights = torch.ones_like(ws.topk_weights)
    ctx = SimpleNamespace(is_dummy=False, moe_valid_token_count=None)
    manager = SimpleNamespace(current_context=lambda: ctx)
    monkeypatch.setattr(flashinfer_mega_moe, 'get_step_ctx_manager', lambda: manager)
    for rows, live, dummy in [(128, 128, False), (66, 66, False), (5, 3, False), (1, 0, True), (0, 0, False)]:
        ctx.is_dummy = dummy
        ctx.moe_valid_token_count = torch.tensor(live, device=device) if rows > live and not dummy else None
        runner.stage_inputs(x[:rows], weights[:rows], ids[:rows])
        assert torch.equal(ws.topk_idx[:live], ids[:live])
        assert (ws.topk_weights[:live] == 2.5).all()
        assert (ws.topk_idx[live:] == -1).all() and (ws.topk_weights[live:] == 0).all()


def test_flashinfer_initializes_deepep_before_the_first_pull_workspace(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher
    from lmdeploy.pytorch.backends.cuda.moe import flashinfer_mega_moe, mega_moe

    group = object()
    dist = SimpleNamespace(dist_config=SimpleNamespace(dp=8, ep=8, tp=1), ep_gpu_group=group)
    config = SimpleNamespace(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=288,
                             num_experts_per_tok=8, n_shared_experts=1)
    build = SimpleNamespace(quant_config=SimpleNamespace(quant_method='fp8', weight_block_size=(128, 128),
                                                         scale_fmt=None),
                            deep_ep_max_tokens_per_rank=32, max_prefill_token_num=512,
                            moe_backend='flashinfer_mega_moe')
    calls = []

    def reserve(ep_group, capacity, hidden, experts, hidden_bytes):
        assert ep_group is group and (capacity, hidden, experts, hidden_bytes) == (32, 4096, 288, 8192)
        calls.append('deepep')

    def pull(capacity, ep_group, model):
        assert ep_group is group and model is config and calls[0] == 'deepep'
        calls.append(capacity)
        return SimpleNamespace(capacity=capacity)

    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist))
    monkeypatch.setattr(token_dispatcher.DeepEPBuffer, 'get_buffer_common', staticmethod(reserve))
    monkeypatch.setattr(flashinfer_mega_moe, 'FlashInferMegaMoE', pull)
    mega_moe.build_sm90_mega_moe(config, torch.bfloat16, torch.device('cuda'), build)
    assert calls == ['deepep', 32, 64, 256, 512]
