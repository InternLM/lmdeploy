# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.kernels.ascend.fused_moe import pack_w8a8_scales
from lmdeploy.pytorch.kernels.ascend.moe import _pack_quantized_rows, _unpack_quantized_rows, moe_prepare
from lmdeploy.pytorch.kernels.ascend.types import MoECommType


@pytest.mark.parametrize('rows', [0, 1, 7])
def test_prequant_scales_follow_permuted_tokens(rows):
    tokens = torch.arange(rows * 16, dtype=torch.int8).view(rows, 16)
    scales = torch.arange(rows, dtype=torch.float32) + 0.125
    order = torch.randperm(rows)
    payload = _pack_quantized_rows(tokens, scales)
    assert payload.shape == (rows, 20)
    actual, actual_scale = _unpack_quantized_rows(payload[order])
    assert torch.equal(actual, tokens[order])
    assert torch.equal(actual_scale, scales[order])


def test_packed_scales_keep_fp32_bits():
    x = torch.tensor([[0.1, 0.01], [0.25, 0.75]])
    for packed in pack_w8a8_scales(x, x):
        assert packed.dtype == torch.int64
        assert torch.equal(packed.int().view(torch.float32), x)


def test_singleton_padding_is_local_to_fused_dispatch():
    x = torch.arange(8).view(4, 2)
    mask = torch.tensor([True, True, True, False])
    for fused in (False, True):
        local, _, _, active, ids, _ = moe_prepare(x, mask, 0, 2, 2, 1, MoECommType.MC2, x, x, fused=fused)
        assert active.tolist() == [True, fused]
        assert torch.equal(local, x[[2, 2 if fused else 3]])
        assert torch.equal(ids, local)
    assert not mask[-1]


@pytest.mark.parametrize('returns_tuple', [False, True])
def test_fused_dispatch_uses_out(monkeypatch, returns_tuple):
    from lmdeploy.pytorch.kernels.ascend.moe import fused_moe_mc2_w8a8

    def dispatch(*, out, expert_token_nums, **kwargs):
        out.fill_(7)
        if returns_tuple:
            return out, expert_token_nums

    monkeypatch.setattr(torch.ops, '_C_ascend', SimpleNamespace(dispatch_ffn_combine=dispatch))
    x = torch.ones(2, 8)
    actual = fused_moe_mc2_w8a8(x, x, x, x, x, x, x.int(), 8, 0, 'ep', torch.ones(2, dtype=torch.bool))
    assert torch.equal(actual, torch.full_like(x, 7))


@pytest.mark.parametrize('mask,pad', [([True], 0), ([True], 3), ([True, False], 0), ([False, False], 0),
                                      ([True, True], 0)])
def test_fused_tp1_singleton(mask, pad):
    from lmdeploy.pytorch.kernels.ascend.moe import moe_finalize

    x = torch.arange(len(mask) * 4).view(len(mask), 4) + 1
    active = torch.tensor(mask)
    ids, probs = x.int(), x.float() / 10
    local, n, padded, live, routed, weights = moe_prepare(
        x, active, pad, 1, 8, 0, MoECommType.MC2, ids, probs, fused=True)
    if sum(mask) == 1:
        assert live.tolist() == [True, True] + [False] * (padded - 2)
        for tensor in (local, routed, weights):
            assert torch.equal(tensor[0], tensor[1])
    else:
        assert torch.equal(local, x)
        assert torch.equal(live, active)
    assert active.tolist() == mask
    assert moe_finalize(local, n, padded, 8, 1, None).shape == x.shape


def test_shared_expert_falls_back_without_custom_op(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend.prefill_shared_expert import shared_expert_w8a8

    monkeypatch.setattr(torch.ops, '_C_ascend', SimpleNamespace())
    assert shared_expert_w8a8(None, None, None, None, None, 0.0) is None


@pytest.mark.parametrize('mc2,dfc,mega,rows,expected', [
    (0, 0, 0, 8, 'ALLTOALL'),
    (1, 0, 0, 8, 'MC2'),
    (0, 1, 0, 8, 'DFC'),
    (0, 0, 1, 8, 'MEGA'),
    (0, 1, 1, 512, 'DFC'),
    (1, 1, 1, 8, 'MC2'),
    (1, 1, 1, 513, 'MEGA'),
    (0, 1, 0, 513, 'ALLTOALL'),
    (0, 0, 1, 1025, 'ALLTOALL'),
])
def test_glm_prefill_route(monkeypatch, mc2, dfc, mega, rows, expected):
    import sys

    from lmdeploy.pytorch.backends.ascend.op_backend import _select_glm_prefill_dispatch

    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '1')
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_MC2', str(mc2))
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_DFC', str(dfc))
    monkeypatch.setenv('LMDEPLOY_ASCEND_MEGA_MOE', 'cann' if mega else '')
    ops = SimpleNamespace(get_symm_buffer_for_mega_moe=object(), mega_moe=object())
    monkeypatch.setitem(sys.modules, 'cann_ops_transformer.ops', ops)
    assert _select_glm_prefill_dispatch(rows, 8).name == expected
    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '0')
    assert _select_glm_prefill_dispatch(rows, 8).name == ('MC2' if mc2 and rows <= 512 else 'ALLTOALL')


@pytest.mark.parametrize('route', ['MEGA', 'DFC'])
def test_mixed_experts_keep_remote_routes(monkeypatch, route):
    import sys
    from types import ModuleType

    from lmdeploy.pytorch.kernels.ascend.types import MoeMetadata

    monkeypatch.setitem(sys.modules, 'torch_npu', ModuleType('torch_npu'))
    from lmdeploy.pytorch.kernels.ascend import npu_ops

    calls = []

    def dispatch(name):
        def run(x, *args, **kwargs):
            calls.append(name)
            return torch.ones_like(x)
        return run

    for name in ('all2all', 'mega_w8a8', 'mc2_w8a8'):
        monkeypatch.setattr(npu_ops.moe, 'fused_moe_' + name, dispatch(name))
    meta = MoeMetadata(moe_comm_type=MoECommType[route], ep_size=8, x_active_mask=torch.tensor([True, False]))
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    ids = torch.arange(36, 44).expand(2, -1)
    args = (torch.ones_like(ids).float(), ids, 8, False, meta)
    npu_ops.fused_moe(x, x, x, *args)
    npu_ops.fused_moe_w8a8(x, x, x, x, x, *args)
    result = npu_ops.fused_moe_w8a8(x, x, x, x, x, *args, fused_scales=(x, x))
    assert calls == ['all2all', 'all2all', 'mc2_w8a8' if route == 'DFC' else 'mega_w8a8']
    assert meta.moe_comm_type == MoECommType[route]
    if route == 'DFC':
        assert not result[1].any()
        meta.x_active_mask = torch.ones(512, dtype=torch.bool)
        ids = torch.zeros(512, 17, dtype=torch.long)
        npu_ops.fused_moe_w8a8(x[:1].expand(512, -1), x, x, x, x, ids.float(), ids, 17, False, meta,
                               fused_scales=(x, x))
        assert calls[-1] == 'all2all'


@pytest.mark.parametrize('nn_layout', ['0', '1'])
def test_shared_expert_uses_logical_linear_layout(monkeypatch, nn_layout):
    from lmdeploy.pytorch.backends.ascend.qmodules import AscendLinearW8A8Impl
    from lmdeploy.pytorch.kernels.ascend import prefill_shared_expert as shared

    monkeypatch.setenv('DLINFER_LINEAR_USE_NN_LAYOUT', nn_layout)

    def layer(out_features, in_features):
        impl = AscendLinearW8A8Impl(in_features, out_features)
        w = torch.arange(out_features * in_features, dtype=torch.int8).reshape(out_features, in_features)
        w, scale, _ = impl.update_weights(w, torch.ones(out_features))
        return SimpleNamespace(weight=w, scale=scale, quant_dtype=torch.int8, bias=None, tp=1, lora_adapters={})

    x = SimpleNamespace(device=SimpleNamespace(type='npu'), dtype=torch.bfloat16, shape=(8, 16))
    gate, down = layer(12, 16), layer(16, 6)
    monkeypatch.setattr(shared, 'shared_expert_w8a8', lambda x, w1, s1, w2, s2, limit: (w1, w2))
    w1, w2 = shared.try_shared_expert_w8a8(x, gate, down, 0.0)
    assert torch.equal(w1, gate.weight.t())
    assert torch.equal(w2, down.weight.t())


def test_reload_packed_expert_weights(monkeypatch):
    import sys

    from lmdeploy.pytorch.backends.ascend import moe
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration
    from lmdeploy.pytorch.nn.moe.w8a8 import FusedMoEW8A8, LinearWeightsW8A8

    # Simulate the physical format only. Exercise the GLM and EP loaders,
    # backend transposes and post-load scale packing unchanged.
    nz = set()

    def cast(weight, fmt):
        if fmt == 29:
            nz.add(weight.data_ptr())
        else:
            assert fmt == 2
            nz.remove(weight.data_ptr())
        return weight

    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(npu_format_cast=cast))
    monkeypatch.setattr(moe, 'weights_in_fused_layout', lambda w: w.data_ptr() in nz)
    impl = moe.AscendFusedMoEW8A8Impl(1, 2)
    monkeypatch.setattr(impl, '_can_pack', lambda w: True)
    experts = FusedMoEW8A8.__new__(FusedMoEW8A8)
    torch.nn.Module.__init__(experts)
    experts.impl = impl
    experts.gate_up = LinearWeightsW8A8(1, 8, 8, 'gate_up', 'cpu', expert_list=[1])
    experts.down = LinearWeightsW8A8(1, 4, 8, 'down', 'cpu', expert_list=[1])
    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1, n_routed_experts=2, tie_word_embeddings=False)
    model.mlp = torch.nn.Module()
    model.mlp.experts = experts

    gate = torch.arange(32, dtype=torch.int8).reshape(4, 8)
    up, down = gate + 32, gate.t().contiguous()
    scale = torch.full((4, 1), 0.12345)

    def reload(tensors):
        model.load_weights([('mlp.experts.1.' + name, tensor) for name, tensor in tensors.items()])
        experts.update_weights()

    reload({'gate_proj.weight': gate, 'up_proj.weight': up, 'down_proj.weight': down,
            'gate_proj.scale': scale, 'up_proj.scale': scale, 'down_proj.scale': scale.repeat(2, 1)})
    assert torch.equal(experts.gate_up.weight[0], torch.cat((gate, up)).t())
    assert torch.equal(experts.down.weight[0], down.t())
    reload({'up_proj.weight': -up, 'down_proj.weight': -down, 'up_proj.scale': scale * 2})
    assert torch.equal(experts.gate_up.weight[0], torch.cat((gate, -up)).t())
    assert torch.equal(experts.down.weight[0], -down.t())
    scales = impl._fused_scales[0].int().view(torch.float32)
    assert torch.equal(scales, torch.cat((scale, scale * 2)).view(1, -1))
    reload({'gate_proj.weight': -gate})
    assert torch.equal(experts.gate_up.weight[0], torch.cat((-gate, -up)).t())
    assert torch.equal(experts.down.weight[0], -down.t())

    # Simulate offload and wakeup, including the square gate-up matrix.
    monkeypatch.setattr(impl, '_can_pack', lambda w: False)
    experts.cpu()
    assert impl._fused_scales is None and impl._fallback_scales is None
    assert torch.equal(experts.gate_up.weight[0], torch.cat((-gate, -up)))
    assert torch.equal(experts.down.weight[0], -down)
    assert experts.gate_up.scale.dtype == torch.float32
    monkeypatch.setattr(impl, '_can_pack', lambda w: True)
    experts.to('cpu')
    assert torch.equal(experts.gate_up.weight[0], torch.cat((-gate, -up)).t())
    assert torch.equal(experts.down.weight[0], -down.t())
    assert torch.equal(impl._fused_scales[0].int().view(torch.float32), scales)
    reload({'up_proj.weight': up})
    assert torch.equal(experts.gate_up.weight[0], torch.cat((-gate, up)).t())


def test_nz_packing_requires_internal_format_and_registered_op(monkeypatch):
    import sys

    from lmdeploy.pytorch.backends.ascend.moe import AscendFusedMoEW8A8Impl

    impl = AscendFusedMoEW8A8Impl(1, 8)
    impl.ep_size = 8
    weight = SimpleNamespace(device=SimpleNamespace(type='npu'))
    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '1')
    ops = SimpleNamespace()
    options = {'ALLOW_INTERNAL_FORMAT': b'enable'}
    monkeypatch.setattr(torch.ops, '_C_ascend', ops)
    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(_C=SimpleNamespace(_npu_getOption=options.get)))
    assert not impl._can_pack(weight)
    ops.dispatch_ffn_combine = object()
    assert impl._can_pack(weight)
    options['ALLOW_INTERNAL_FORMAT'] = b'disable'
    assert not impl._can_pack(weight)


def test_mega_workspace_lifetime(monkeypatch):
    import sys
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.ascend import graph_runner
    from lmdeploy.pytorch.kernels.ascend.moe import fused_moe_mega_w8a8
    from lmdeploy.pytorch.kernels.ascend.types import MoeMetadata

    allocations = []

    def allocate(group, experts, capacity, topk, *, intermediate_hidden, **kwargs):
        buffer = Mock()
        allocations.append((group, capacity, intermediate_hidden, buffer))
        return buffer

    ops = SimpleNamespace(get_symm_buffer_for_mega_moe=allocate, mega_moe=lambda x, *args, **kwargs: (x, None))
    monkeypatch.setenv('LMDEPLOY_ASCEND_MEGA_MOE', 'cann')
    monkeypatch.setitem(sys.modules, 'cann_ops_transformer.ops', ops)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda group: 8)
    npu = SimpleNamespace(graph_pool_handle=Mock(), synchronize=Mock(), empty_cache=Mock())
    monkeypatch.setattr(torch, 'npu', npu, raising=False)
    ctx = SimpleNamespace(global_is_decoding=lambda: False)
    monkeypatch.setattr(graph_runner, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    model = Mock(ctx_mgr=None)
    cfg = SimpleNamespace(max_batches=8, max_prefill_token_num=8192, num_gpu_blocks=32)
    runner = graph_runner.AscendGraphRunner(model, None, cfg, SimpleNamespace(eager_mode=True), 'cpu')

    def run(rows, group):
        ctx.moe_metadata = MoeMetadata(moe_comm_type=MoECommType.MEGA)
        runner()
        workspace = ctx.moe_metadata.mega_workspace
        x = torch.ones(rows, 8, dtype=torch.bfloat16)
        ids = torch.zeros(rows, 2, dtype=torch.int32)
        fused_moe_mega_w8a8(x, torch.empty(1, 8, 12), torch.empty(1, 12), torch.empty(1, 6, 8),
                            torch.empty(1, 8), ids.float(), ids, 8, group, 2, torch.ones(rows, dtype=torch.bool),
                            workspace=workspace)

    run(5, 'ep')
    run(8, 'ep')
    run(2, 'ep')
    assert len(allocations) == 1 and allocations[0][:3] == ('ep', 8, 6)
    run(9, 'ep')
    assert allocations[1][:3] == ('ep', 16, 6)
    allocations[0][-1].destroy.assert_called_once()
    run(2, 'other')
    assert allocations[2][:3] == ('other', 2, 6)
    allocations[1][-1].destroy.assert_called_once()
    runner.reset()
    runner.reset()
    allocations[2][-1].destroy.assert_called_once()
    run(2, 'other')
    assert len(allocations) == 4
    runner.reset()
    allocations[3][-1].destroy.assert_called_once()
    assert npu.synchronize.call_count == 4
