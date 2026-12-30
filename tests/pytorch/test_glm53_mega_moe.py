# Copyright (c) OpenMMLab. All rights reserved.
import os
import weakref
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda.graph_runner.standard import StandardDecoderPiecewiseGraphRuntime
from lmdeploy.pytorch.backends.cuda.moe.mega_moe import Sm90MegaMoE
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.model_inputs import DPMeta
from lmdeploy.pytorch.nn.moe.blocked_fp8 import LinearWeightsBlockedF8


@pytest.mark.parametrize('backend', ['default', 'deepgemm_mega_moe'])
@pytest.mark.parametrize('size', [4, 8])
def test_sm90_mega_moe_backend_is_passed_to_the_model_builder(backend, size):
    cfg = PytorchEngineConfig(dp=size, ep=size, tp=1, moe_backend=backend)
    assert ConfigBuilder.build_backend_config(cfg).moe_backend == backend


def test_sm90_mega_moe_dp4_tp2_keeps_whole_routed_experts():
    cfg = PytorchEngineConfig(dp=4, ep=8, tp=2, moe_backend='deepgemm_mega_moe')
    dist = ConfigBuilder.build_dist_config(cfg)
    assert (dist.dp, dist.attn_tp, dist.ep, dist.moe_tp) == (4, 2, 8, 1)
    with pytest.raises(ValueError, match='moe_tp_size=1'):
        PytorchEngineConfig(dp=4, ep=8, tp=2, moe_tp_size=2, moe_backend='deepgemm_mega_moe')


@pytest.mark.parametrize('counts,expected', [
    ((8192,) * 8, 4096),
    ((3,) * 8, 2),
    ((1, 1, 0, 0, 0, 0, 0, 0), 1),
    ((8, 8, 3, 3, 1, 1, 0, 0), 2),
])
def test_mega_prefill_hint_uses_post_tp_row_counts(monkeypatch, counts, expected):
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    ctx = SimpleNamespace(dp_meta=DPMeta(dp_token_counts=counts))
    monkeypatch.setattr(mega_moe, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(
        current_context=lambda: SimpleNamespace(dist_config=SimpleNamespace(attn_tp=2))))
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 8192
    runner.adaptive_block_m = True
    assert runner._token_hint() == expected


@pytest.mark.parametrize('rows', [0, 1, 7, 8])
@pytest.mark.parametrize('rank', [0, 1])
def test_sm90_mega_moe_uses_ordinary_ep_token_partition(monkeypatch, rows, rank):
    """Exercise TP row ownership with a CPU provider/collective oracle."""
    from lmdeploy.pytorch.backends.cuda.moe import ep_utils

    group = object()
    context = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=2),
                              attn_tp_group=SimpleNamespace(rank=rank, gpu_group=group))
    monkeypatch.setattr(ep_utils, 'get_dist_manager',
                        lambda: SimpleNamespace(current_context=lambda: context))
    valid = max(0, rows - 1)
    monkeypatch.setattr(ep_utils, 'mask_invalid_tokens', lambda ids: ids[valid:].fill_(-1))
    hidden = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
    ids = torch.zeros((rows, 1), dtype=torch.int64)
    routing_weights = torch.ones((rows, 1))
    sizes = None if rows < 2 else [rows // 2 + rows % 2, rows // 2]
    staged = {}

    def stage(local_hidden, local_weights, local_ids, block):
        staged.update(hidden=local_hidden, weights=local_weights, ids=local_ids)

    def launch(result, *args, **kwargs):
        result[:staged['hidden'].shape[0]].copy_(staged['hidden'] + 10)

    def gather(outputs, local, *, group):
        assert group is context.attn_tp_group.gpu_group
        assert local.shape[0] == sizes[rank]
        for output, expected in zip(outputs, (hidden + 10).split(sizes, dim=0)):
            output.copy_(expected)

    monkeypatch.setattr(ep_utils.dist, 'all_gather', gather)
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 16
    runner.hidden_size = 2
    runner.adaptive_block_m = False
    runner.shared_block_m = 1
    runner.swiglu_limit = None
    runner.workspace = object()
    runner._token_hint = lambda: 16
    runner.stage_inputs = stage
    runner._launch = launch
    output = runner(hidden, routing_weights, ids, ((None, None), (None, None)), (None, None))
    torch.testing.assert_close(output, hidden + 10)
    expected = hidden if sizes is None else hidden.split(sizes, dim=0)[rank]
    torch.testing.assert_close(staged['hidden'], expected)
    if sizes is not None:
        expected_ids = torch.zeros_like(ids)
        expected_ids[valid:] = -1
        assert torch.equal(staged['ids'], expected_ids.split(sizes, dim=0)[rank])


@pytest.mark.parametrize('change', [
    dict(dp=1), dict(dp=3), dict(ep=4), dict(dp=2, ep=2), dict(tp=3), dict(attn_tp_size=2), dict(device_type='maca'),
])
def test_sm90_mega_moe_rejects_an_incompatible_topology(change):
    config = dict(dp=8, ep=8, tp=1, moe_backend='deepgemm_mega_moe') | change
    with pytest.raises(ValueError, match='DP . attention TP = EP'):
        PytorchEngineConfig(**config)


@pytest.mark.parametrize('size', [4, 8])
def test_sm90_mega_moe_requires_unsharded_routed_experts(size):
    with pytest.raises(ValueError, match='moe_tp_size=1'):
        PytorchEngineConfig(dp=size, ep=size, tp=1, moe_tp_size=2, moe_backend='deepgemm_mega_moe')
    cfg = PytorchEngineConfig(dp=size, ep=size, tp=1, mlp_tp_size=size, moe_tp_size=1,
                              moe_backend='deepgemm_mega_moe')
    assert ConfigBuilder.build_dist_config(cfg).mlp_tp == size


@pytest.mark.parametrize('backend', ['flashinfer_mega_moe', 'unknown'])
def test_unknown_moe_backend_raises(backend):
    with pytest.raises(ValueError, match='Unsupported PyTorch MoE backend'):
        PytorchEngineConfig(moe_backend=backend)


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


@pytest.mark.parametrize('size', [4, 8])
@pytest.mark.parametrize(('decoding', 'rows', 'last', 'budget', 'expected'), [
    (True, 8, 8, 8192, 32),
    (True, 32, 32, 16, 32),  # verify capacity is independent of prefill
    (False, 0, 32, 8192, 32),
    (False, 4, 33, 8192, 8192),
    (False, 8192, 8192, 8192, 8192),
    (False, 4, 4097, 4096, None),  # reduced after workspace allocation
    (False, 4, 17, 16, None),
    (False, None, None, 8192, None),
])
def test_common_workspace_selection(size, decoding, rows, last, budget, expected):
    counts = None if rows is None else (rows,) * (size - 1) + (last,)
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 32
    runner.prefill_runner = SimpleNamespace(capacity=8192)
    context = SimpleNamespace(global_is_decoding=lambda: decoding, dp_meta=DPMeta(dp_token_counts=counts),
                              cache_config=SimpleNamespace(max_prefill_token_num=budget))
    selected = runner.for_step(context)
    assert (selected.capacity if selected else None) == expected


def test_oversized_multimodal_span_falls_back_for_the_entire_group(monkeypatch):
    from lmdeploy.pytorch.long_context import get_long_context_chunk_capacity
    from lmdeploy.pytorch.models import glm5_next
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    budget = 4096
    seq = SimpleNamespace(_seq_meta=SimpleNamespace(enable_batch_invariant=False),
                          prefill_input_shift=1, get_chunk_limit_multimodals=lambda: {
        'image': [SimpleNamespace(start=0, end=8193)]})
    span = get_long_context_chunk_capacity(seq, budget)
    assert span == 8193
    runner = object.__new__(Sm90MegaMoE)
    runner.capacity = 128
    runner.prefill_runner = SimpleNamespace(capacity=8192)
    moe = Glm5NextMoE.__new__(Glm5NextMoE)
    torch.nn.Module.__init__(moe)
    moe.mega_moe = runner
    moe.experts = lambda hidden, weights, ids: hidden + 10
    moe.shared_experts = lambda hidden: hidden + 1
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


def test_fallback_forward_adds_the_shared_projection_once():
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    moe = Glm5NextMoE.__new__(Glm5NextMoE)
    torch.nn.Module.__init__(moe)
    moe.gate = lambda hidden, routed_experts: (None, None)
    moe.experts = lambda hidden, weights, ids: hidden + 10
    moe.shared_experts = lambda hidden: hidden + 1
    moe.mega_moe = None
    moe._piecewise_mega_forward = None
    moe._all_reduce = False
    moe._fp32_tp_reduce = False
    hidden = torch.tensor([[[2.], [4.]]])
    torch.testing.assert_close(moe(hidden), torch.tensor([[[15.], [19.]]]))


def test_megamoe_dummy_and_live_graph_padding_routes(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    interpreting = os.getenv('TRITON_INTERPRET') == '1'
    if not interpreting and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0)):
        pytest.skip('requires CUDA SM90 or TRITON_INTERPRET=1')
    device = 'cpu' if interpreting else 'cuda'
    rows, hidden_size, top_k = 3, 128, 8
    hidden = torch.ones(rows, hidden_size, dtype=torch.bfloat16, device=device)
    ids = torch.arange(top_k, device=device).repeat(rows, 1).int()
    weights = torch.ones(rows, top_k, device=device)
    runner = object.__new__(Sm90MegaMoE)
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


@pytest.mark.parametrize('fused, shared, projection', [
    (True, True, 'gate_proj'), (True, True, 'up_proj'), (True, True, 'gate_up_proj'), (True, True, 'down_proj'),
    (False, True, 'down_proj'), (True, False, 'o_proj'),
])
def test_load_shared_expert_adapter(tmp_path, fused, shared, projection):
    from peft import LoraConfig
    from safetensors.torch import save_file

    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration
    from lmdeploy.pytorch.models.patch import add_adapters

    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.ctx_mgr = None
    model.model = torch.nn.Module()
    model.model.mega_moe = object() if fused else None
    parent = model.model
    prefix = 'model.layers.0.mlp.shared_experts' if shared else 'model.layers.0.self_attn'
    for component in prefix.split('.')[1:]:
        child = torch.nn.Module()
        parent.add_module(component, child)
        parent = child
    linear = torch.nn.Linear(2, 2, bias=False)
    linear.colwise, linear.is_tp = True, False
    linear.lora_adapters = torch.nn.ModuleDict()
    # GLM packs the two checkpoint FC1 projections into a single module.
    parent.add_module('gate_up_proj' if projection in ('gate_proj', 'up_proj') else projection, linear)
    LoraConfig(r=1, lora_alpha=1, target_modules=[projection]).save_pretrained(tmp_path)
    key = f'base_model.model.{prefix}.{projection}'
    a, b = torch.ones(1, 2), torch.full((2, 1), 4.)
    save_file({f'{key}.lora_A.weight': a, f'{key}.lora_B.weight': b}, tmp_path / 'adapter_model.safetensors')
    if fused and shared:
        with pytest.raises(ValueError, match=r'cannot fuse shared-expert LoRA.*--moe-backend default'):
            add_adapters(model, {'adapter': str(tmp_path)}, dtype=torch.float32, device=torch.device('cpu'))
    else:
        add_adapters(model, {'adapter': str(tmp_path)}, dtype=torch.float32, device=torch.device('cpu'))
        adapter = linear.lora_adapters[projection]
        torch.testing.assert_close(torch.ones(1, 2) @ adapter.lora_A.T @ adapter.lora_B, torch.full((1, 2), 8.))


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


def test_symmetric_workspaces_release_all_views_and_restore_in_order(monkeypatch):
    events = []
    group = object()

    def allocate(kind):
        events.append(('allocate', kind))
        return SimpleNamespace(view=torch.empty(1), destroy=lambda: events.append(('destroy', kind)))

    decode, prefill = object.__new__(Sm90MegaMoE), object.__new__(Sm90MegaMoE)
    decode.group, decode.prefill_runner = group, prefill
    decode._allocate_workspace = lambda: allocate('decode')
    prefill._allocate_workspace = lambda: allocate('prefill')
    decode.workspace, prefill.workspace = decode._allocate_workspace(), prefill._allocate_workspace()
    views = [weakref.ref(runner.workspace.view) for runner in (decode, prefill)]
    events.clear()
    monkeypatch.setattr(torch.distributed, 'barrier', lambda group: events.append(('barrier', group)))

    decode.release_workspaces()
    assert events == [('barrier', group), ('destroy', 'decode'), ('destroy', 'prefill')]
    assert all(view() is None for view in views)
    assert decode.workspace is prefill.workspace is None
    events.clear()
    decode.restore_workspaces()
    decode.restore_workspaces()
    assert events == [('allocate', 'decode'), ('allocate', 'prefill')]
    assert decode.workspace is not None and prefill.workspace is not None


@pytest.mark.parametrize(('size', 'device', 'moe_tp'), [
    (2, 'cuda', 1), (4, None, 1), (4, 'cpu', 1), (4, 'cuda', 4),
])
def test_model_builder_rejects_invalid_topology_before_cuda(monkeypatch, size, device, moe_tp):
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    ctx = SimpleNamespace(dist_config=SimpleNamespace(dp=size, ep=size, tp=1, moe_tp=moe_tp))
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *_: pytest.fail('unexpected CUDA query'))
    with pytest.raises(ValueError, match='SM90 MegaMoE requires'):
        mega_moe.build_sm90_mega_moe(None, torch.bfloat16, device, None)


@pytest.mark.parametrize(('size', 'prefill_limit', 'capacities'), [
    (4, 8193, [160, 8193]), (4, 64, [160]), (4, 262144, [160, 261120]),
    (8, 8193, [144, 8193]), (8, 64, [144]), (8, 261120, [144, 261120]), (8, 262144, [144, 261120]),
])
@pytest.mark.parametrize('bi', [False, True])
def test_model_workspace_build_uses_configured_limits(monkeypatch, size, prefill_limit, capacities, bi):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe

    dist_config = SimpleNamespace(dp=size, ep=size, tp=1, moe_tp=1)
    ctx = SimpleNamespace(dist_config=dist_config, ep_gpu_group=object())
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(model_inputs.dist, 'get_ep_world_rank', lambda: (size, 0))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    model = SimpleNamespace(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=288,
                            num_experts_per_tok=8, n_shared_experts=1)
    quant = SimpleNamespace(quant_method='fp8', weight_block_size=(128, 128), scale_fmt=None)
    build = model_inputs.BuildModelContext(max_batch_size=33, num_spec_tokens=3, quant_config=quant,
                                          max_prefill_token_num=prefill_limit, moe_backend='deepgemm_mega_moe')
    build.enable_batch_invariant = bi
    allocated = []

    runner_type = Sm90MegaMoE

    def allocate(capacity, group, config, *, adaptive_block_m=False):
        assert group is ctx.ep_gpu_group and config is model
        assert adaptive_block_m == bool(allocated)
        allocated.append(capacity)
        runner = object.__new__(runner_type)
        runner.capacity, runner.prefill_runner = capacity, None
        return runner

    monkeypatch.setattr(mega_moe, 'Sm90MegaMoE', allocate)
    runner = mega_moe.build_sm90_mega_moe(model, torch.bfloat16, torch.device('cuda'), build)
    if bi:
        assert allocated == [max(capacities)]
        ctx = SimpleNamespace(global_is_decoding=lambda: False, dp_meta=None,
                              cache_config=SimpleNamespace(max_prefill_token_num=prefill_limit))
        limit = runner.capacity
        for rows in (1, min(prefill_limit, limit), limit):
            ctx.dp_meta = DPMeta(dp_token_counts=[0] * (size - 1) + [rows])
            assert runner.for_step(ctx) is runner
        for counts in (None, [limit + 1] + [0] * (size - 1)):
            ctx.dp_meta = DPMeta(dp_token_counts=counts)
            with pytest.raises(RuntimeError, match='Batch-invariant MegaMoE'):
                runner.for_step(ctx)
        return
    assert allocated == capacities
    assert build.max_prefill_token_num == prefill_limit
    if prefill_limit > capacities[-1]:
        # Rotate the single large prefill among EP ranks. Even a local
        # decode/dummy rank must select the same collective as its peers.
        for large_rank in range(size):
            counts = [4] * size
            ctx = SimpleNamespace(global_is_decoding=lambda: False, dp_meta=DPMeta(dp_token_counts=counts),
                                  cache_config=SimpleNamespace(max_prefill_token_num=prefill_limit))
            counts[large_rank] = capacities[-1]
            assert runner.for_step(ctx) is runner.prefill_runner
            counts[large_rank] += 1
            assert runner.for_step(ctx) is None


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


@pytest.mark.parametrize('size', [4, 8])
def test_eager_warmup_uses_calibrated_prefill_budget(monkeypatch, size):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    counts = []

    def make_inputs(batch):
        return SimpleNamespace(input_ids=torch.zeros(1, batch), dp_meta=SimpleNamespace(), build_dp_meta=counts.append)

    agent = SimpleNamespace(patched_model=SimpleNamespace(get_prefill_warmup_token_sizes=lambda: []),
                            cache_config=SimpleNamespace(max_batches=32, max_prefill_token_num=16),
                            backend_config=SimpleNamespace(moe_backend='deepgemm_mega_moe'),
                            dist_config=SimpleNamespace(dp=size, world_size=size),
                            _make_prefill_warmup_inputs=make_inputs, _forward_impl=lambda inputs: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    BaseModelAgent._warmup_prefill(agent)
    assert counts == [[16] * size]
