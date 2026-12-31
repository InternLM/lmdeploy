# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.kernels.ascend.fused_moe import pack_w8a8_scales
from lmdeploy.pytorch.kernels.ascend.moe import (
    _pack_quantized_rows,
    _unpack_quantized_rows,
    dfc_output_size,
    moe_prepare,
    prepare_dfc_inputs,
)
from lmdeploy.pytorch.kernels.ascend.types import MoECommType, MoeMetadata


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
        local, _, _, active, ids, weights = moe_prepare(x, mask, 0, 2, 2, 1, MoECommType.MC2, x, x)
        if fused:
            local, ids, weights, active = prepare_dfc_inputs(local, ids, weights, active)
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
        x, active, pad, 1, 8, 0, MoECommType.MC2, ids, probs)
    local, routed, weights, live = prepare_dfc_inputs(local, routed, weights, live)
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


@pytest.mark.parametrize('mc2,dfc,rows,expected', [
    (0, 0, 8, 'ALLTOALL'),
    (1, 0, 8, 'MC2'),
    (0, 1, 512, 'DFC'),
    (1, 1, 512, 'MC2'),
    (0, 1, 513, 'DFC'),
    (1, 1, 513, 'DFC'),
    (1, 1, 1024, 'DFC'),
])
def test_glm_prefill_route(monkeypatch, mc2, dfc, rows, expected):
    from lmdeploy.pytorch.backends.ascend.op_backend import _select_glm_prefill_dispatch

    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '1')
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_MC2', str(mc2))
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_DFC', str(dfc))
    assert _select_glm_prefill_dispatch(rows, 512).name == expected
    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '0')
    assert _select_glm_prefill_dispatch(rows, 512).name == ('MC2' if mc2 and rows <= 512 else 'ALLTOALL')


def test_dfc_mixed_experts_keep_remote_routes(monkeypatch):
    import sys
    from types import ModuleType


    monkeypatch.setitem(sys.modules, 'torch_npu', ModuleType('torch_npu'))
    from lmdeploy.pytorch.kernels.ascend import npu_ops

    calls = []

    def dispatch(name):
        def run(x, *args, **kwargs):
            calls.append(name)
            return torch.ones_like(x)
        return run

    for name in ('all2all', 'mc2_w8a8'):
        monkeypatch.setattr(npu_ops.moe, 'fused_moe_' + name, dispatch(name))
    meta = MoeMetadata(moe_comm_type=MoECommType.DFC, ep_size=8, x_active_mask=torch.tensor([True, False]))
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    ids = torch.arange(36, 44).expand(2, -1)
    args = (torch.ones_like(ids).float(), ids, 8, False, meta)
    npu_ops.fused_moe(x, x, x, *args)
    npu_ops.fused_moe_w8a8(x, x, x, x, x, *args)
    result = npu_ops.fused_moe_w8a8(x, x, x, x, x, *args, fused_scales=(x, x))
    assert calls == ['all2all', 'all2all', 'mc2_w8a8']
    assert meta.moe_comm_type == MoECommType.DFC
    assert not result[1].any()

    monkeypatch.setenv('HCCL_BUFFSIZE', '10')
    npu_ops.fused_moe_w8a8(x, x, x, x, x, *args, fused_scales=(x, x))
    assert calls[-1] == 'all2all'
    assert meta.moe_comm_type == MoECommType.DFC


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


@pytest.mark.parametrize('size,rank,tokens,maximum', [(8, 7, 1, 1), (4, 3, 13, 23), (4, 0, 23, 23), (2, 1, 7, 12)])
@pytest.mark.parametrize('route', [MoECommType.ALLTOALL, MoECommType.DFC, MoECommType.MC2])
def test_sp_layout_preserves_ep_and_dp_padding(size, rank, tokens, maximum, route):
    from lmdeploy.pytorch.models.glm5_next import _GlmSequenceParallel

    layout = _GlmSequenceParallel(tokens, size, rank, None)
    padded = ((maximum + size - 1) // size) * size
    mask = torch.ones(tokens, dtype=torch.bool) if route.uses_active_mask else None
    meta = MoeMetadata(tp_size=size, tp_rank=rank, ep_size=8, dp_size=8 // size, ep_group=object(),
                       pad_size=padded - tokens, moe_comm_type=route, x_active_mask=mask)
    local = layout.with_moe_metadata(meta).moe_metadata
    assert local.ep_group is meta.ep_group and local.ep_size == 8
    assert local.tp_size == 1 and local.tp_rank == 0 and meta.tp_size == size
    assert local.valid_rows == layout.valid_rows
    if mask is None:
        assert local.pad_size == 0 and local.x_active_mask is None
    else:
        assert local.x_active_mask.sum().item() == layout.valid_rows
        assert local.pad_size + layout.rows == padded // size
        assert meta.x_active_mask.all()


def test_dfc_window(monkeypatch):
    monkeypatch.setenv('HCCL_BUFFSIZE', '16')
    assert dfc_output_size(64, 8, 4096, 8) == 4096
    assert dfc_output_size(65, 8, 4096, 8) == 0
    monkeypatch.setenv('HCCL_BUFFSIZE', 'invalid')
    assert dfc_output_size(1, 8, 4096, 8) == 0


@pytest.mark.parametrize('ep', [2, 4, 8, 16])
def test_dfc_worst_receiver(monkeypatch, ep):
    monkeypatch.setenv('HCCL_BUFFSIZE', '512')
    rows = 65536 // (ep * 8)
    assert dfc_output_size(rows, 8, 4096, ep) == 65536
    assert dfc_output_size(rows + 1, 8, 4096, ep) == 0
    assert dfc_output_size(1, 8, 4096, ep) == 512


def test_mc2_zeroes_unwritten_padding(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend import moe

    x = torch.ones(3, 16)
    mask = torch.tensor([True, False, False])

    def combine(**kwargs):
        out = x.clone()
        out[~kwargs['x_active_mask']] = torch.nan
        return out

    ops = SimpleNamespace(npu_moe_distribute_dispatch_v2=lambda **kwargs: (x,) * 7,
                          npu_moe_distribute_combine_v2=combine)
    monkeypatch.setattr(torch.ops, 'npu', ops)
    monkeypatch.setattr(moe, 'apply_mlp', lambda *args, **kwargs: x)
    out = moe.fused_moe_mc2(x, x, x, x, x.int(), False, 4, 0, 'ep', mask)
    torch.testing.assert_close(out, x * mask[:, None])


def test_glm_mc2_window_and_sp_default(monkeypatch):
    from lmdeploy.pytorch.backends.ascend.op_backend import _glm_mc2_capacity, _select_glm_prefill_dispatch

    config = SimpleNamespace(hidden_size=4096, n_routed_experts=288)
    monkeypatch.setenv('HCCL_BUFFSIZE', '512')
    capacity = _glm_mc2_capacity(config)
    assert 0 < capacity < 512
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_SP', '1')
    monkeypatch.delenv('LMDEPLOY_ASCEND_PREFILL_MC2', raising=False)
    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '0')
    assert _select_glm_prefill_dispatch(capacity, capacity) == MoECommType.MC2
    assert _select_glm_prefill_dispatch(capacity + 1, capacity) == MoECommType.ALLTOALL
    monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_MOE', '1')
    monkeypatch.delenv('LMDEPLOY_ASCEND_PREFILL_DFC', raising=False)
    assert _select_glm_prefill_dispatch(capacity, capacity) == MoECommType.MC2
    assert _select_glm_prefill_dispatch(1024, capacity) == MoECommType.DFC
    monkeypatch.setenv('LMDEPLOY_ASCEND_PREFILL_DFC', '0')
    assert _select_glm_prefill_dispatch(1024, capacity) == MoECommType.ALLTOALL
    monkeypatch.setenv('HCCL_BUFFSIZE', '200')
    assert _glm_mc2_capacity(config) < capacity


def test_mc2_window_is_lazy_and_cached_per_group(monkeypatch):
    from lmdeploy.pytorch.backends.ascend import op_backend

    calls = []

    def get_name(rank, init_comm):
        calls.append((rank, init_comm))
        return str(len(calls))

    monkeypatch.setattr(op_backend.dist, 'get_rank', lambda group: 2)
    monkeypatch.setattr(op_backend.torch, 'device', lambda device: device)
    group = SimpleNamespace(_get_backend=lambda device: SimpleNamespace(get_hccl_comm_name=get_name))
    meta = op_backend.DistMeta(1, 4, 4, 2, 2, None, None, group)
    assert not calls
    assert meta.mc2_group_name == meta.mc2_group_name == '1'
    assert op_backend.DistMeta(1, 4, 4, 2, 2, None, None, group).mc2_group_name == '2'
    assert calls == [(2, True), (2, True)]


def test_hccl_ep_windows_are_separate_and_released(monkeypatch):
    from datetime import timedelta

    from lmdeploy.pytorch import distributed as dist_mod

    created, destroyed = [], []

    def new_group(ranks, **kwargs):
        group = object()
        created.append((list(ranks), group))
        return group

    monkeypatch.setattr(dist_mod.dist, 'new_group', new_group)
    monkeypatch.setattr(dist_mod.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist_mod.dist, 'destroy_process_group', destroyed.append)
    ctx = dist_mod.DistContext(rank=5, dp_rank=1, dist_config=SimpleNamespace(ep=4, world_size=8))
    dist_mod.DistContext._build_ep_group(ctx, timedelta(seconds=30), ccl_backend='hccl')
    assert ctx.ep_rank == 1
    assert ctx.ep_mc2_group is not ctx.ep_gpu_group
    assert [group for ranks, group in created if 5 in ranks] == [ctx.ep_gpu_group, ctx.ep_mc2_group]
    ctx.close()
    ctx.close()
    assert destroyed == [group for _, group in created]


@pytest.mark.parametrize('valid', [0, 1, 3])
def test_sp_a2a_quantizes_only_live_rows_before_topk(monkeypatch, valid):
    from lmdeploy.pytorch.kernels.ascend import moe

    monkeypatch.delenv('LMDEPLOY_ASCEND_A2A_PREQUANT', raising=False)
    monkeypatch.setattr(torch, 'npu', SimpleNamespace(current_device=lambda: 'cpu'), raising=False)
    monkeypatch.setattr(torch, 'histc', lambda x, bins, **kw: torch.bincount(x.flatten(), minlength=bins))
    calls = []

    def gather(out, counts, group):
        out.zero_()
        out[:counts.numel()].copy_(counts)

    def exchange(out, x, **kwargs):
        calls.append((x.shape, x.dtype))
        out.copy_(x)
        return SimpleNamespace(wait=lambda: None)

    def quantize(x, dst_type):
        assert x.shape == (valid, 8) and valid > 0
        return x.to(dst_type), torch.arange(valid).float() + 1

    def permute(tokens, indices, **kw):
        if indices.ndim == 2:
            tokens = tokens.repeat_interleave(indices.size(1), dim=0)
        return tokens, torch.arange(tokens.size(0))

    def unpermute(permuted_tokens, *args, **kw):
        return permuted_tokens[::2] if 'probs' in kw else permuted_tokens

    def mlp(x, *args, input_scale, model_dtype, **kw):
        assert input_scale.tolist() == (torch.arange(valid) + 1).repeat_interleave(2).tolist()
        return x.to(model_dtype)

    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', gather)
    monkeypatch.setattr(torch.distributed, 'all_to_all_single', exchange)
    monkeypatch.setattr(torch.ops.npu, 'npu_dynamic_quant', quantize, raising=False)
    monkeypatch.setattr(torch.ops.npu, 'npu_moe_token_permute', permute, raising=False)
    monkeypatch.setattr(torch.ops.npu, 'npu_moe_token_unpermute', unpermute, raising=False)
    monkeypatch.setattr(moe, 'apply_mlp_w8a8', mlp)
    x = torch.arange(24).reshape(3, 8).bfloat16()
    weights = torch.ones((2, 8, 8))
    ids = torch.tensor([[0, 1]]).expand(3, 2)
    out = moe.fused_moe_all2all(x, weights, weights, ids.float(), ids, False, 2, 0, None,
                               torch.arange(2).repeat(2), gate_up_scales=weights, down_scales=weights,
                               valid_rows=valid, prequant=True)
    assert calls == [((valid * 2, 12), torch.int8), ((valid * 2, 8), torch.bfloat16)]
    assert torch.equal(out[:valid], x[:valid])
    assert not out[valid:].any()
