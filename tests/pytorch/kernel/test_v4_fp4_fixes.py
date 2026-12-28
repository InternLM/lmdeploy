# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

_FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

def _first_accessible_dir(*paths: str | None) -> Path | None:
    """Return the first existing, traversable directory, ignoring OSError on
    unreadable parents."""
    for p in paths:
        if not p:
            continue
        try:
            if Path(p).is_dir():
                return Path(p)
        except OSError:  # py<=3.12: is_dir() raises on unreadable parents
            pass
    return None


_meta_root = os.environ.get('LMDEPLOY_DSV41_TEST_META')
_META_INFERENCE_DIR = _first_accessible_dir(
    f'{_meta_root}/inference' if _meta_root else None,
    '/work/scratch/meta/inference',
    '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta/inference',
)


def _load_meta_module(name: str):
    if _META_INFERENCE_DIR is None:
        pytest.skip('meta/inference reference directory not mounted')
    path = _META_INFERENCE_DIR / f'{name}.py'
    if not path.is_file():
        pytest.skip(f'{path} not found')
    spec = importlib.util.spec_from_file_location(f'_meta_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        pytest.skip(f'Cannot import {path}: {exc}')
    return mod


def _has_sm90_plus() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


def _pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    low = codes[..., 0::2].to(torch.uint8)
    high = codes[..., 1::2].to(torch.uint8)
    return (low | (high << 4)).view(torch.int8)


def _make_fp4_weight(E: int, N: int, K: int, device='cuda', exp_min=-4, exp_max=0):
    assert K % 32 == 0
    codes = torch.randint(0, 16, (E, N, K), dtype=torch.uint8, device=device)
    packed = _pack_fp4(codes).contiguous()
    exps = torch.randint(exp_min, exp_max + 1, (E, N, K // 32), device=device)
    scale = torch.pow(torch.full((), 2.0, device=device), exps).to(torch.float8_e8m0fnu)
    dense = _FP4_TABLE.to(device)[codes.long()] * scale.float().repeat_interleave(32, dim=-1)
    return dense, packed, scale


def _ref_v4_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    half = gate_up.size(-1) // 2
    gate = gate_up[..., :half].float()
    up = gate_up[..., half:].float()
    if limit > 0:
        gate = torch.clamp(gate, max=limit)
        up = torch.clamp(up, min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


@pytest.mark.parametrize(
    'world_size, dp, ep',
    [
        (4, 4, 4),  # DP4+EP4
        (4, 1, 4),  # TP4+EP4
        (8, 1, 8),  # TP8+EP8
        (8, 1, 4),  # TP8+EP4
        (8, 4, 4),  # DP4+TP2+EP4
        (8, 8, 4),  # DP8+EP4
        (8, 2, 8),  # DP2+TP4+EP8
    ],
)
def test_build_ep_group_uses_global_rank(monkeypatch, world_size, dp, ep):
    from lmdeploy.pytorch import distributed as dist_mod

    monkeypatch.setattr(dist_mod.dist, 'new_group', lambda ranks, timeout, backend: tuple(ranks))
    ranks_per_dp = world_size // dp
    expected_groups = [tuple(range(s, s + ep)) for s in range(0, world_size, ep)]

    for rank in range(world_size):
        dp_rank = rank // ranks_per_dp
        ctx = dist_mod.DistContext(
            rank=rank,
            dp_rank=dp_rank,
            dist_config=SimpleNamespace(ep=ep, world_size=world_size),
        )
        dist_mod.DistContext._build_ep_group(ctx, timedelta(seconds=10), ccl_backend='nccl')
        assert ctx.ep_gpu_groups == expected_groups
        assert ctx.ep_rank == rank % ep
        assert ctx.ep_gpu_group == expected_groups[rank // ep]
        assert rank in ctx.ep_gpu_group


def test_build_ep_group_noop_when_ep_le_1(monkeypatch):
    from lmdeploy.pytorch import distributed as dist_mod

    called = []
    monkeypatch.setattr(dist_mod.dist, 'new_group', lambda **kw: called.append(kw))
    ctx = dist_mod.DistContext(rank=0, dp_rank=0, dist_config=SimpleNamespace(ep=1, world_size=4))
    dist_mod.DistContext._build_ep_group(ctx, timedelta(seconds=10))
    assert called == []
    assert ctx.ep_gpu_group is None


def test_triton_v4_fp4_ep_caches_normal_and_low_latency(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4

    created_normal = []
    created_ll = []

    class FakeNormal:

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.act_group_size = kwargs['act_group_size']
            created_normal.append(self)

    class FakeLL:

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.act_group_size = kwargs['act_group_size']
            created_ll.append(self)

    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoENormal', FakeNormal)
    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoELowLatency', FakeLL)

    impl = v4_fp4.TritonFusedMoEV4FP4EPImpl.__new__(v4_fp4.TritonFusedMoEV4FP4EPImpl)
    impl.ep_size = 4
    impl.ep_group = object()
    impl.num_experts = 16
    impl.num_local_experts = 4
    impl.hidden_dim = 128
    impl.ffn_dim = 128
    impl.top_k = 2
    impl.swiglu_limit = 10.0
    impl.scale_fmt = 'ue8m0'
    impl.num_max_dispatch_tokens_per_rank = 64

    ll1 = impl.fusedmoe_build(True)
    ll2 = impl.fusedmoe_build(True)
    n1 = impl.fusedmoe_build(False)
    n2 = impl.fusedmoe_build(False)
    assert ll1 is ll2
    assert n1 is n2
    assert len(created_ll) == 1
    assert len(created_normal) == 1
    assert impl._moe_low_latency is ll1
    assert impl._moe_normal is n1

    # Class defaults remain untouched across separate instances.
    assert v4_fp4.TritonFusedMoEV4FP4EPImpl._moe_normal is None
    assert v4_fp4.TritonFusedMoEV4FP4EPImpl._moe_low_latency is None

    # Updating act_group_size propagates to cached dispatchers.
    impl.set_act_group_size(32)
    assert impl.act_group_size == 32
    assert ll1.act_group_size == 32
    assert n1.act_group_size == 32

    with pytest.raises(ValueError, match='act_group_size'):
        impl.set_act_group_size(64)


def test_v4_expert_raw_byte_copy_and_tp_update(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda layer_type: (1, 0))
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    all_bytes = torch.arange(256, dtype=torch.uint8)
    raw_u8 = all_bytes.reshape(1, 256).repeat(128, 1).contiguous()
    raw_i8 = raw_u8.view(torch.int8)
    raw_e8_u8 = all_bytes.reshape(16, 16).repeat(8, 1).contiguous()
    raw_e8 = raw_e8_u8.view(torch.float8_e8m0fnu)

    for cls, w_args in [
        (v4_fp4.V4ExpertWeights, (2, 512, 256, 0, 'gate_up', device)),
        (v4_fp4.V4ExpertTPWeights, (2, 512, 128, 'gate_up', device)),
    ]:
        mod = cls(*w_args)
        mod.weight.weight_loader(mod.weight, raw_i8, expert_id=0, shard_id='gate')
        mod.weight.weight_loader(mod.weight, raw_u8, expert_id=0, shard_id='up')
        if hasattr(torch, 'float4_e2m1fn_x2'):
            raw_f4 = raw_u8.view(torch.float4_e2m1fn_x2)
            mod.weight.weight_loader(mod.weight, raw_f4, expert_id=1, shard_id='gate')
            assert torch.equal(mod.weight.data[1, :128].cpu().view(torch.uint8), raw_u8)

        # All 256 byte patterns of float8_e8m0fnu (including 0xFF NaN) stay bit-exact.
        mod.scale.weight_loader(mod.scale, raw_e8, expert_id=0, shard_id='gate')
        mod.scale.weight_loader(mod.scale, raw_e8_u8, expert_id=0, shard_id='up')
        assert torch.equal(mod.weight.data[0, :128].cpu().view(torch.uint8), raw_u8)
        assert torch.equal(mod.weight.data[0, 128:].cpu().view(torch.uint8), raw_u8)
        assert torch.equal(mod.scale.data[0, :128].cpu().view(torch.uint8), raw_e8_u8)
        assert torch.equal(mod.scale.data[0, 128:].cpu().view(torch.uint8), raw_e8_u8)

        # Test all 256 E8M0 bytes on a larger K shape too.
        w_loader = mod.weight.weight_loader
        s_loader = mod.scale.weight_loader
        new_w = torch.zeros_like(mod.weight.data)
        new_s = torch.zeros_like(mod.scale.data)
        mod.update(new_w, new_s)
        assert isinstance(mod.weight, nn.Parameter)
        assert isinstance(mod.scale, nn.Parameter)
        assert not mod.weight.requires_grad and not mod.scale.requires_grad
        assert mod.weight.weight_loader == w_loader
        assert mod.scale.weight_loader == s_loader
        assert mod.weight.data_ptr() == new_w.data_ptr()
        assert mod.scale.data_ptr() == new_s.data_ptr()


def test_v4_expert_e8m0_all_256_bytes(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda layer_type: (1, 0))
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    all_bytes = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    mod = v4_fp4.V4ExpertWeights(1, 512, 16, 0, 'down', device)
    mod.scale.weight_loader(mod.scale, all_bytes.view(torch.float8_e8m0fnu), expert_id=0, shard_id='down')
    assert torch.equal(mod.scale.data[0].cpu().view(torch.uint8), all_bytes)


def test_fused_moe_v4_fp4_tp_update_weights_and_act_group_size(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    class FakeDistConfig:
        enable_eplb = False

        def get_tp_by_layer(self, layer_type):
            return 1, object()

    class FakeDistContext:
        dist_config = FakeDistConfig()
        moe_tp_group = SimpleNamespace(gpu_group=object())
        ep_gpu_group = None

    class FakeImpl:

        def __init__(self):
            self.act_group_size = None
            self.updated = False

        def set_act_group_size(self, g):
            self.act_group_size = g

        def update_weights(self, gu_w, gu_s, d_w, d_s):
            self.updated = True
            return gu_w.clone(), gu_s.clone(), d_w.clone(), d_s.clone()

    fake_impl = FakeImpl()
    monkeypatch.setattr(v4_fp4, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: FakeDistContext()))
    monkeypatch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (1, 0))
    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda *a, **kw: (1, 0))
    monkeypatch.setattr(v4_fp4, 'get_backend', lambda: SimpleNamespace(build_op=lambda spec, **kw: fake_impl))
    monkeypatch.setattr(
        v4_fp4,
        'get_build_model_context',
        lambda: SimpleNamespace(deep_ep_max_tokens_per_rank=128, enable_deterministic=False),
    )

    layer = v4_fp4.FusedMoEV4FP4(128, 128, num_experts=4, top_k=2, act_group_size=32, device=torch.device('cpu'))
    assert fake_impl.act_group_size == 32
    old_gu_ptr = layer.gate_up.weight.data_ptr()
    old_d_ptr = layer.down.weight.data_ptr()
    layer.update_weights()
    assert fake_impl.updated
    assert layer.gate_up.weight.data_ptr() != old_gu_ptr
    assert layer.down.weight.data_ptr() != old_d_ptr

    with pytest.raises(ValueError, match='act_group_size'):
        v4_fp4.FusedMoEV4FP4(128, 128, num_experts=4, top_k=2, act_group_size=64, device=torch.device('cpu'))


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_masked_gemm_passes_max_m_not_e_times_max_m(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.moe import v4_fp4_grouped_gemm as gg

    recorded = []
    orig_launcher = gg.fused_moe_v4_fp4_kernel_launcher

    def spy_launcher(*args, **kwargs):
        recorded.append((kwargs.get('num_tokens'), kwargs.get('routing_topk')))
        return orig_launcher(*args, **kwargs)

    monkeypatch.setattr(gg, 'fused_moe_v4_fp4_kernel_launcher', spy_launcher)

    E, max_m, K, N = 8, 32, 128, 128
    a = torch.zeros(E, max_m, K, dtype=torch.float8_e4m3fn, device='cuda')
    a_s = torch.ones(E, max_m, K // 128, dtype=torch.float32, device='cuda')
    b = torch.zeros(E, N, K // 2, dtype=torch.int8, device='cuda')
    b_s = torch.full((E, N, K // 32), 127, dtype=torch.uint8, device='cuda').view(torch.float8_e8m0fnu)
    d = torch.empty(E, max_m, N, dtype=torch.bfloat16, device='cuda')
    masked_m = torch.tensor([1, 0, 5, 3, 2, 0, 4, 1], dtype=torch.int32, device='cuda')

    gg.m_grouped_fp8_fp4_gemm_nt_masked((a, a_s), (b, b_s), d, masked_m, expected_m=4)
    assert len(recorded) == 1
    assert recorded[0][0] == max_m
    assert recorded[0][0] != E * max_m


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_ep_grouped_gemm_zero_cuda_syncs():
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4_grouped_gemm import (
        fused_moe_v4_fp4_ep_normal,
        m_grouped_fp8_fp4_gemm_nt_contiguous,
        m_grouped_fp8_fp4_gemm_nt_masked,
    )

    torch.manual_seed(7)
    E, M_valid, M_pad, K, N = 4, 48, 64, 256, 256
    x = torch.randn(M_pad, K, dtype=torch.bfloat16, device='cuda')
    xq, xs = quant_fp8(x, 128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    w1_dense, w1, w1s = _make_fp4_weight(E, N * 2, K)
    _, w2, w2s = _make_fp4_weight(E, K, N)

    # Contiguous layout with trailing -1 padding and one empty expert (expert 2).
    layout = torch.full((M_pad,), -1, dtype=torch.int32, device='cuda')
    layout[0:16] = 0
    layout[16:36] = 1
    layout[36:48] = 3
    out_c = torch.empty(M_pad, N * 2, dtype=torch.bfloat16, device='cuda')

    # Masked layout.
    max_m = 32
    am = torch.randn(E, max_m, K, dtype=torch.bfloat16, device='cuda')
    amq, ams = quant_fp8(am.view(-1, K), 128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    amq, ams = amq.view(E, max_m, K), ams.view(E, max_m, K // 128)
    masked_m = torch.tensor([10, 0, 17, 5], dtype=torch.int32, device='cuda')
    out_m = torch.empty(E, max_m, N * 2, dtype=torch.bfloat16, device='cuda')

    # EP normal inputs.
    recv_x = torch.randn(M_valid, K, dtype=torch.bfloat16, device='cuda')
    recv_counts = torch.tensor([16, 20, 0, 12], dtype=torch.int64, device='cuda')
    dummy_idx = torch.zeros(M_valid, 2, dtype=torch.int64, device='cuda')
    dummy_w = torch.ones(M_valid, 2, dtype=torch.float32, device='cuda')

    # Warmup so Triton JIT compilation happens outside sync guard.
    m_grouped_fp8_fp4_gemm_nt_contiguous((xq, xs), (w1, w1s), out_c, layout, is_gate_up=True)
    m_grouped_fp8_fp4_gemm_nt_masked((amq, ams), (w1, w1s), out_m, masked_m, expected_m=8, is_gate_up=True)
    fused_moe_v4_fp4_ep_normal(recv_x, dummy_idx, dummy_w, recv_counts, w1, w1s, w2, w2s, E, swiglu_limit=10.0)
    torch.cuda.synchronize()

    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode('error')
    try:
        m_grouped_fp8_fp4_gemm_nt_contiguous((xq, xs), (w1, w1s), out_c, layout, is_gate_up=True)
        m_grouped_fp8_fp4_gemm_nt_masked((amq, ams), (w1, w1s), out_m, masked_m, expected_m=8, is_gate_up=True)
        fused_moe_v4_fp4_ep_normal(recv_x, dummy_idx, dummy_w, recv_counts, w1, w1s, w2, w2s, E, swiglu_limit=10.0)
        # Empty inputs also succeed without syncing.
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (xq[:0], xs[:0]), (w1, w1s), out_c[:0], layout[:0], is_gate_up=True
        )
        m_grouped_fp8_fp4_gemm_nt_masked(
            (amq[:, :0], ams[:, :0]), (w1, w1s), out_m[:, :0], masked_m, expected_m=0, is_gate_up=True
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev)

    # Check contiguous padded output against reference for each expert slice.
    x_dq = xq.float() * xs.repeat_interleave(128, dim=-1)
    for start, end, e in [(0, 16, 0), (16, 36, 1), (36, 48, 3)]:
        ref = x_dq[start:end] @ w1_dense[e].T
        scale = ref.abs().max()
        torch.testing.assert_close(out_c[start:end].float() / scale, ref / scale, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_fp4_nibble_order_and_all_16_codes_vs_fp4_table():
    from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4_grouped_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous

    # Verify every single nibble code (0..15) in both low (even K) and high (odd K) positions,
    # multiplied by distinct E8M0 scales across columns and K-blocks.
    E, M, N, K = 1, 32, 128, 32
    a = torch.eye(32, dtype=torch.float32, device='cuda').to(torch.float8_e4m3fn)
    a_s = torch.ones((M, 1), dtype=torch.float32, device='cuda')

    codes = torch.zeros((E, N, K), dtype=torch.uint8, device='cuda')
    for k in range(K):
        codes[0, :16, k] = (torch.arange(16, device='cuda') + k) % 16
    packed = _pack_fp4(codes).contiguous()
    exps = torch.full((E, N, 1), 0, dtype=torch.int32, device='cuda')
    exps[0, :16, 0] = torch.arange(-3, 5, dtype=torch.int32, device='cuda').repeat(2)
    b_s = torch.pow(torch.full((), 2.0, device='cuda'), exps).to(torch.float8_e8m0fnu)

    out = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
    layout = torch.zeros(M, dtype=torch.int32, device='cuda')
    m_grouped_fp8_fp4_gemm_nt_contiguous((a, a_s), (packed, b_s), out, layout)

    ref = (_FP4_TABLE.to('cuda')[codes[0].long()] * b_s[0].float()).T.to(torch.bfloat16)
    torch.testing.assert_close(out[:, :16], ref[:, :16], atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_fp4_gemm_matches_meta_reference():
    convert_mod = _load_meta_module('convert')
    kernel_mod = _load_meta_module('kernel')
    torch.testing.assert_close(convert_mod.FP4_TABLE, _FP4_TABLE)

    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4_grouped_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous

    torch.manual_seed(11)
    M, N, K = 32, 128, 256
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    xq, xs = quant_fp8(x, 128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    _, packed, b_s = _make_fp4_weight(1, N, K)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        ref = kernel_mod.fp4_gemm(
            xq, xs, packed[0].view(torch.float4_e2m1fn_x2), b_s[0].float(),
            scale_dtype=torch.float32, act_block_size=128,
        )
    except Exception as exc:
        pytest.skip(f'meta fp4_gemm unavailable on this GPU/TileLang: {exc}')
    finally:
        torch.set_default_dtype(prev_dtype)

    out = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
    layout = torch.zeros(M, dtype=torch.int32, device='cuda')
    m_grouped_fp8_fp4_gemm_nt_contiguous((xq, xs), (packed, b_s), out, layout)
    scale = ref.abs().max()
    torch.testing.assert_close(out.float() / scale, ref.float() / scale, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@pytest.mark.parametrize('act_group_size', [32, 128])
@torch.inference_mode()
def test_swiglu_asymmetric_clamp_and_act_group_size(act_group_size):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4TPImpl
    from lmdeploy.pytorch.kernels.cuda.moe.v4_swiglu_quant import v4_swiglu_and_quant_fp8

    # Asymmetric clamp probe: gate=-20 must NOT be clamped to -10; gate=+20 clamps to +10;
    # up=-20 clamps to -10; up=+20 clamps to +10.
    hidden = 128
    gate = torch.zeros((4, hidden), dtype=torch.bfloat16, device='cuda')
    up = torch.zeros((4, hidden), dtype=torch.bfloat16, device='cuda')
    gate[0] = -20.0
    up[0] = 5.0
    gate[1] = 20.0
    up[1] = 20.0
    gate[2] = 20.0
    up[2] = -20.0
    gate[3] = -2.0
    up[3] = -20.0
    gate_up = torch.cat([gate, up], dim=-1)

    q, s = v4_swiglu_and_quant_fp8(gate_up, swiglu_limit=10.0, group_size=act_group_size)
    assert s.shape == (4, hidden // act_group_size)
    dq = q.float() * s.repeat_interleave(act_group_size, dim=-1)
    ref = _ref_v4_swiglu(gate_up, 10.0)
    # Row 0: silu(-20)*5 ~ -2e-7, whereas symmetric clamp silu(-10)*5 ~ -2.3e-3.
    assert dq[0].abs().max() < 1e-4
    torch.testing.assert_close(dq, ref, atol=2.0, rtol=0.1)

    # End-to-end TP impl with act_group_size=32 and 128 + swiglu_limit=10.0.
    torch.manual_seed(3)
    M, E, K, N, top_k = 16, 4, 256, 256, 2
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda') * 0.5
    w1_dense, w1, w1s = _make_fp4_weight(E, N * 2, K)
    w2_dense, w2, w2s = _make_fp4_weight(E, K, N)
    logits = torch.randn(M, E, device='cuda')
    topk_w, topk_ids = torch.softmax(logits, dim=-1).topk(top_k, dim=-1)

    impl = TritonFusedMoEV4FP4TPImpl(
        top_k=top_k, num_experts=E, hidden_dim=K, ffn_dim=N,
        expert_offset=0, swiglu_limit=10.0, act_group_size=act_group_size,
    )
    out = impl.forward(x, topk_w, topk_ids, w1, w1s, w2, w2s)

    ref_out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(M):
        for k_idx in range(top_k):
            e = topk_ids[t, k_idx].item()
            gu = x[t].float() @ w1_dense[e].T
            act = _ref_v4_swiglu(gu, 10.0)
            ref_out[t] += topk_w[t, k_idx] * (act @ w2_dense[e].T)
    scale = ref_out.abs().max()
    torch.testing.assert_close(out.float() / scale, ref_out / scale, atol=0.1, rtol=2e-2)


def test_v4_fp4_safe_import_without_e8m0(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    monkeypatch.delattr(torch, 'float8_e8m0fnu', raising=False)
    with pytest.raises(RuntimeError, match='float8_e8m0fnu'):
        v4_fp4.V4ExpertWeights(2, 128, 128, 0, 'down', torch.device('cpu'))


def test_triton_v4_fp4_ep_cpu_init_and_rebuild_after_deepep_destroy(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4

    # CPU/meta init (no CUDA) must not pre-allocate DeepEP buffers via fusedmoe_build.
    build_calls = []
    monkeypatch.setattr(td, 'use_deepep', True)
    monkeypatch.setattr(v4_fp4.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        v4_fp4.TritonFusedMoEV4FP4EPImpl,
        'fusedmoe_build',
        lambda self, low_latency_mode=False: build_calls.append(low_latency_mode),
    )
    impl_cpu = v4_fp4.TritonFusedMoEV4FP4EPImpl(
        ep_size=4, ep_group=object(), top_k=2, num_experts=8, num_local_experts=2,
        hidden_dim=128, ffn_dim=128,
    )
    assert build_calls == []
    assert impl_cpu._moe_low_latency is None and impl_cpu._moe_normal is None

    # Even on a GPU host (cuda.is_available() == True), explicit cpu/meta target device must NOT pre-allocate DeepEP.
    monkeypatch.setattr(v4_fp4.torch.cuda, 'is_available', lambda: True)
    for non_cuda_dev in ('cpu', 'meta', torch.device('cpu'), torch.device('meta')):
        build_calls.clear()
        impl_non_cuda = v4_fp4.TritonFusedMoEV4FP4EPImpl(
            ep_size=4, ep_group=object(), top_k=2, num_experts=8, num_local_experts=2,
            hidden_dim=128, ffn_dim=128, device=non_cuda_dev,
        )
        assert build_calls == []
        assert impl_non_cuda._moe_low_latency is None

    # Target device 'cuda:0' on a GPU host does pre-allocate.
    build_calls.clear()
    v4_fp4.TritonFusedMoEV4FP4EPImpl(
        ep_size=4, ep_group=object(), top_k=2, num_experts=8, num_local_experts=2,
        hidden_dim=128, ffn_dim=128, device='cuda:0',
    )
    assert build_calls == [True]

    # End-to-end target device propagation through _build_fused_moe_v4_fp4 for meta init on a GPU host.
    from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4_fp4

    build_calls.clear()
    spec = FusedMoEV4FP4BuildSpec(
        top_k=2, num_experts=8, hidden_dim=128, ffn_dim=128, expert_offset=0,
        swiglu_limit=0.0, scale_fmt='ue8m0', ep_size=4, ep_group=object(),
        num_max_dispatch_tokens_per_rank=64, enable_v41_mxfp4=False,
    )
    with nn_v4_fp4._v4_fp4_build_device_ctx(torch.device('meta')):
        impl_meta = v4_fp4._build_fused_moe_v4_fp4(spec)
    assert isinstance(impl_meta, v4_fp4.TritonFusedMoEV4FP4EPImpl)
    assert impl_meta.device == torch.device('meta')
    assert build_calls == []
    monkeypatch.undo()

    # After DeepEPBuffer.destroy(), cached _moe_normal / _moe_low_latency must be recreated.
    live = {'buf': SimpleNamespace(destroyed=False)}

    def _destroy_buf():
        live['buf'].destroyed = True

    live['buf'].destroy = _destroy_buf
    monkeypatch.setattr(td.DeepEPBuffer, '_buffer_common', live['buf'])
    monkeypatch.setattr(td.DeepEPBuffer, '_explicitly_destroy', True)

    created = {'normal': [], 'll': []}

    class FakeDispatcher:
        def __init__(self, buf):
            self._buf = buf

        def get_buffer(self):
            return self._buf

    class FakeNormal:
        def __init__(self, **kwargs):
            if td.DeepEPBuffer._buffer_common is None:
                b = SimpleNamespace(destroyed=False)
                b.destroy = lambda _b=b: setattr(_b, 'destroyed', True)
                td.DeepEPBuffer._buffer_common = b
            self.token_dispatcher = FakeDispatcher(td.DeepEPBuffer._buffer_common)
            self.act_group_size = kwargs['act_group_size']
            created['normal'].append(self)

    class FakeLL:
        def __init__(self, **kwargs):
            if td.DeepEPBuffer._buffer_common is None:
                b = SimpleNamespace(destroyed=False)
                b.destroy = lambda _b=b: setattr(_b, 'destroyed', True)
                td.DeepEPBuffer._buffer_common = b
            self.token_dispatcher = FakeDispatcher(td.DeepEPBuffer._buffer_common)
            self.act_group_size = kwargs['act_group_size']
            created['ll'].append(self)

    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoENormal', FakeNormal)
    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoELowLatency', FakeLL)

    impl = v4_fp4.TritonFusedMoEV4FP4EPImpl.__new__(v4_fp4.TritonFusedMoEV4FP4EPImpl)
    impl.ep_size = 4
    impl.ep_group = object()
    impl.num_experts = 16
    impl.num_local_experts = 4
    impl.hidden_dim = 128
    impl.ffn_dim = 128
    impl.top_k = 2
    impl.swiglu_limit = 10.0
    impl.scale_fmt = 'ue8m0'
    impl.num_max_dispatch_tokens_per_rank = 64
    impl._moe_normal = None
    impl._moe_low_latency = None
    impl._humming = None
    impl.act_group_size = 128

    n1 = impl.fusedmoe_build(False)
    ll1 = impl.fusedmoe_build(True)
    assert impl.fusedmoe_build(False) is n1
    assert impl.fusedmoe_build(True) is ll1
    assert len(created['normal']) == 1 and len(created['ll']) == 1

    assert td.DeepEPBuffer.destroy() is True
    assert td.DeepEPBuffer._buffer_common is None

    n2 = impl.fusedmoe_build(False)
    ll2 = impl.fusedmoe_build(True)
    assert n2 is not n1 and ll2 is not ll1
    assert n2.token_dispatcher.get_buffer() is td.DeepEPBuffer._buffer_common
    assert ll2.token_dispatcher.get_buffer() is td.DeepEPBuffer._buffer_common
    assert impl.fusedmoe_build(False) is n2
    assert impl.fusedmoe_build(True) is ll2


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_v4_fp4_ep_normal_scatter_gather_list_counts_and_multi_local(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4

    torch.manual_seed(17)
    num_local, hidden_dim, ffn_dim, top_k = 4, 1024, 256, 3
    num_tokens = 12
    w1_d, w1, w1s = _make_fp4_weight(num_local, ffn_dim * 2, hidden_dim)
    w2_d, w2, w2s = _make_fp4_weight(num_local, hidden_dim, ffn_dim)

    recv_x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    # Realistic unpermuted DeepEP normal output:
    # - token 0 hits 0 local experts (all -1)
    # - tokens 1..5 hit 2 local experts on the same rank (experts 0 & 2)
    # - tokens 6..11 hit 1..3 local experts (expert 1 stays empty -> 0 tokens)
    recv_topk_idx = torch.full((num_tokens, top_k), -1, dtype=torch.int64, device='cuda')
    recv_topk_idx[1:6, 0] = 0
    recv_topk_idx[1:6, 1] = 2
    recv_topk_idx[6:10, 0] = 3
    recv_topk_idx[6:10, 2] = 0
    recv_topk_idx[10:12, 0] = 2
    recv_topk_idx[10:12, 1] = 3
    recv_topk_idx[10:12, 2] = 0
    recv_topk_w = torch.rand(num_tokens, top_k, dtype=torch.float32, device='cuda') * 0.7 + 0.1
    counts_list = [int((recv_topk_idx == e).sum().item()) for e in range(num_local)]
    assert counts_list == [11, 0, 7, 6]

    class FakeDispatcher:
        def __init__(self, counts):
            self.counts = counts
            self.combined = None

        def dispatch(self, x, topk_idx, topk_weights, expert_list):
            return recv_x, recv_topk_idx, recv_topk_w, self.counts

        def combine(self, out):
            self.combined = out
            return out

    moe = v4_fp4.V4FP4FusedMoENormal.__new__(v4_fp4.V4FP4FusedMoENormal)
    moe.num_experts = num_local * 4
    moe.num_local_experts = num_local
    moe.top_k = top_k
    moe.swiglu_limit = 10.0
    moe.scale_fmt = 'ue8m0'
    moe.hidden_dim = hidden_dim
    moe.ffn_dim = ffn_dim
    moe.out_dtype = torch.bfloat16
    moe.act_group_size = 128
    moe.humming_state = None
    moe.token_dispatcher = FakeDispatcher(counts_list)

    out = moe.forward(recv_x, recv_topk_w, recv_topk_idx, w1, w1s, w2, w2s, expert_list=[4, 5, 6, 7])
    assert out.shape == (num_tokens, hidden_dim)
    assert out[0].abs().max().item() == 0.0  # all -1 routes stay exact zero

    ref = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device='cuda')
    for t in range(num_tokens):
        for k_idx in range(top_k):
            e = int(recv_topk_idx[t, k_idx].item())
            if e >= 0:
                gu = recv_x[t].float() @ w1_d[e].T
                act = _ref_v4_swiglu(gu, 10.0)
                ref[t] += recv_topk_w[t, k_idx] * (act @ w2_d[e].T)
    scale = ref.abs().max()
    torch.testing.assert_close(out.float() / scale, ref / scale, atol=0.1, rtol=2e-2)

    # all_tokens == 0 returns exact zeros cleanly without calling GEMM.
    moe.token_dispatcher = FakeDispatcher([0, 0, 0, 0])
    out_zero = moe.forward(recv_x, recv_topk_w, recv_topk_idx, w1, w1s, w2, w2s)
    assert out_zero.shape == (num_tokens, hidden_dim)
    assert out_zero.abs().max().item() == 0.0


def test_v4_fp4_loader_validates_before_mutation_and_rejects_non_raw_dtypes(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda layer='moe': (1, 0))

    # Both EP (V4ExpertWeights) and TP (V4ExpertTPWeights) must reject non-raw dtypes and bad shapes
    # BEFORE _prepare_for_write reallocates a repacked/transformed parameter.
    ep_mod = v4_fp4.V4ExpertWeights(2, 128, 256, expert_offset=4, weight_type='gate_up', device=torch.device('cpu'))
    tp_mod = v4_fp4.V4ExpertTPWeights(2, 128, 128, weight_type='gate_up', device=torch.device('cpu'))

    for mod, eid in ((ep_mod, 4), (tp_mod, 0)):
        sentinel_w = torch.full((2, 16, 16), 7, dtype=torch.uint8)
        sentinel_s = torch.full((2, 16, 2), 9, dtype=torch.uint8)
        mod.update(sentinel_w, sentinel_s, repacked=True)
        w_ptr, s_ptr = mod.weight.data_ptr(), mod.scale.data_ptr()

        # Non-raw float dtype rejected without touching storage or dirty state.
        bad_w_bf16 = torch.zeros((128, 64), dtype=torch.bfloat16)
        with pytest.raises(TypeError, match='MXFP4/E8M0'):
            mod.weight_loader(mod.weight, bad_w_bf16, expert_id=eid, shard_id='gate')
        assert mod.weight.data_ptr() == w_ptr and tuple(mod.weight.shape) == (2, 16, 16)
        assert mod._layout_reset is False and mod._has_dirty is False

        bad_s_f32 = torch.ones((128, 4), dtype=torch.float32)
        with pytest.raises(TypeError, match='MXFP4/E8M0'):
            mod.scale_loader(mod.scale, bad_s_f32, expert_id=eid, shard_id='gate')
        assert mod.scale.data_ptr() == s_ptr and tuple(mod.scale.shape) == (2, 16, 2)
        assert mod._layout_reset is False and mod._has_dirty is False

        # Wrong shape with raw dtype rejected without touching storage or dirty state.
        bad_w_shape = torch.zeros((64, 64), dtype=torch.int8)
        with pytest.raises(ValueError, match='Shape mismatch'):
            mod.weight_loader(mod.weight, bad_w_shape, expert_id=eid, shard_id='gate')
        assert mod.weight.data_ptr() == w_ptr and tuple(mod.weight.shape) == (2, 16, 16)
        assert mod._layout_reset is False and mod._has_dirty is False

        bad_s_shape = torch.zeros((64, 4), dtype=torch.uint8)
        with pytest.raises(ValueError, match='Shape mismatch'):
            mod.scale_loader(mod.scale, bad_s_shape, expert_id=eid, shard_id='gate')
        assert mod.scale.data_ptr() == s_ptr and tuple(mod.scale.shape) == (2, 16, 2)
        assert mod._layout_reset is False and mod._has_dirty is False

    # Out-of-range expert_id on V4ExpertTPWeights rejected before mutating storage.
    tp_w_ptr = tp_mod.weight.data_ptr()
    with pytest.raises(ValueError, match='out of range'):
        tp_mod.weight_loader(tp_mod.weight, torch.zeros((128, 64), dtype=torch.int8), expert_id=5, shard_id='gate')
    assert tp_mod.weight.data_ptr() == tp_w_ptr and tp_mod._layout_reset is False


def test_v4_fp4_ep_normal_zero_inits_expanded_x_padding(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4
    from lmdeploy.pytorch.kernels.cuda.moe import ep as ep_mod

    captured_expanded = []

    def fake_ep_scatter(recv_x, recv_topk_idx, counts, start_loc, expanded_x, m_indices, output_index):
        captured_expanded.append(expanded_x.clone())
        expanded_x[:2].copy_(recv_x)
        m_indices.fill_(0)
        output_index.zero_()

    def fake_gemm(expanded_x, *args, **kwargs):
        return expanded_x

    monkeypatch.setattr(ep_mod, 'ep_scatter', fake_ep_scatter)
    monkeypatch.setattr(v4_fp4, 'fused_moe_v4_fp4_ep_normal', fake_gemm)

    recv_x = torch.ones((2, 64), dtype=torch.bfloat16)
    recv_ids = torch.tensor([[0], [0]], dtype=torch.int64)
    recv_w = torch.ones((2, 1), dtype=torch.float32)

    class FakeDispatcher:
        def dispatch(self, x, ids, ws, expert_list=None):
            return recv_x, recv_ids, recv_w, [2, 0]

        def combine(self, out):
            return out

    moe = v4_fp4.V4FP4FusedMoENormal.__new__(v4_fp4.V4FP4FusedMoENormal)
    moe.num_experts = 2
    moe.num_local_experts = 2
    moe.top_k = 1
    moe.swiglu_limit = 0.0
    moe.scale_fmt = 'ue8m0'
    moe.hidden_dim = 64
    moe.ffn_dim = 64
    moe.out_dtype = torch.bfloat16
    moe.act_group_size = 128
    moe.humming_state = None
    moe.token_dispatcher = FakeDispatcher()

    out = moe.forward(recv_x, recv_w, recv_ids, None, None, None, None)
    assert out.shape == (2, 64)
    assert len(captured_expanded) == 1
    assert captured_expanded[0].shape == (128, 64)
    assert torch.all(captured_expanded[0] == 0)
