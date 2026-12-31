# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for C8d fused router, clamped SwiGLU, prefill mHC-5120, and
attention/indexer opts."""

from __future__ import annotations

import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention import v41 as v41_attn_mod
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import (
    fused_bf16_rms_scale,
    hc_mixes_prefill,
    split_hc_fn_bf16x2,
)
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v41_indexer import select_candidate_blocks
from lmdeploy.pytorch.kernels.cuda.v41_router import (
    try_v41_fused_gate_router,
    v41_dual_route_layouts,
    v41_fused_router,
    v41_moe_weighted_sum,
    v41_swiglu_clamp,
    warmup_v41_router_cuda,
)
from lmdeploy.pytorch.nn import rms_scale

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
requires_sm89 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)),
    reason='SM89+ FP8 (fp8e4nv) CUDA device required',
)


@contextmanager
def _no_cuda_sync():
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode('error')
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _ref_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 6,
    route_scale: float = 1.5,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = F.softplus(logits.float()).sqrt()
    b = bias.float()
    if image_mask is not None:
        assert bias_vl is not None
        b = torch.where(image_mask.reshape(-1, 1), bias_vl.float(), b)
    indices = (scores + b).topk(topk, dim=-1).indices
    weights = scores.gather(1, indices)
    if norm_topk_prob and topk > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    weights = weights * route_scale
    return weights, indices


# ---------------------------------------------------------------------------
# 1. v41_fused_router
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('num_experts,topk', [(128, 3), (384, 6), (384, 1), (512, 8)])
@pytest.mark.parametrize('num_tokens', [0, 1, 7, 32, 257])
@pytest.mark.parametrize('logits_dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('norm_topk_prob', [True, False])
def test_v41_fused_router_parity(num_experts: int, topk: int, num_tokens: int,
                                 logits_dtype: torch.dtype, norm_topk_prob: bool):
    torch.manual_seed(100 + num_experts + topk + num_tokens)
    logits = (torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda') * 2.0).to(logits_dtype)
    bias = torch.randn((num_experts, ), dtype=torch.float32, device='cuda') * 0.1

    got_w, got_i = v41_fused_router(
        logits, bias, topk=topk, routed_scaling_factor=1.5, norm_topk_prob=norm_topk_prob, eps=1e-20)
    assert got_w.shape == (num_tokens, topk) and got_w.dtype == torch.float32
    assert got_i.shape == (num_tokens, topk) and got_i.dtype == torch.int32
    if num_tokens == 0:
        return

    ref_w, ref_i = _ref_router(logits, bias, topk=topk, route_scale=1.5, norm_topk_prob=norm_topk_prob, eps=1e-20)
    assert torch.equal(got_i.to(torch.int64), ref_i)
    assert (got_w - ref_w).abs().max().item() <= 1e-6


def test_v41_fused_router_extremes_ties_vl_mask_and_routed_experts():
    torch.manual_seed(202)
    e = 384
    topk = 6
    # Extreme logits + exact ties at indices 5, 17, 100, 200, 300, 383.
    logits = torch.full((4, e), -100.0, dtype=torch.float32, device='cuda')
    logits[0, 0:10] = torch.tensor([-100.0, -20.0, 0.0, 19.99, 20.0, 20.01, 50.0, 100.0, 1.5, 2.5], device='cuda')
    logits[1, [5, 17, 100, 200, 300, 383]] = 5.0  # exact 6-way tie
    logits[1, 382] = 5.0  # 7-way tie: 383 must lose to lowest 6 indices
    logits[2] = torch.randn(e, device='cuda') * 3.0
    logits[3] = torch.randn(e, device='cuda') * 3.0

    bias = torch.zeros(e, dtype=torch.float32, device='cuda')
    bias_vl = torch.zeros(e, dtype=torch.float32, device='cuda')
    bias_vl[10:16] = 500.0  # forces VL tokens onto experts 10..15
    # Non-contiguous image_mask: rows 2 & 3 are VL, 0 & 1 are text.
    mask_2d = torch.tensor([[False, True], [False, False], [True, False], [True, True]], device='cuda')
    img_mask = mask_2d[:, 0]
    assert not img_mask.is_contiguous()

    for re_dtype in (torch.uint16, torch.int32, torch.int64):
        fill_val = 65535 if re_dtype == torch.uint16 else -1
        out_re = torch.full((4, 40, topk), fill_val, dtype=re_dtype, device='cuda')
        got_w, got_i = v41_fused_router(
            logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask,
            out_routed_experts=out_re, layer_id=17, ids_dtype=torch.int64)
        assert got_i.dtype == torch.int64
        ref_w, ref_i = _ref_router(logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask)
        assert torch.isfinite(got_w).all()
        assert torch.equal(got_i[[0, 2, 3]], ref_i[[0, 2, 3]])
        # CUDA torch.topk is unstable on ties; v41_fused_router deterministically breaks ties to lowest index.
        assert got_i[1].tolist() == [5, 17, 100, 200, 300, 382]
        assert set(got_i[1].tolist()) == set(ref_i[1].tolist())
        assert (got_w - ref_w).abs().max().item() <= 1e-6
        assert sorted(got_i[2].tolist()) == list(range(10, 16))
        assert torch.equal(out_re[:, 17, :].to(torch.int64), got_i)
        assert (out_re[:, :17, :] == fill_val).all() and (out_re[:, 18:, :] == fill_val).all()

    # Validation checks (incl. A07 pure-Python bounds/shape/device checks).
    with pytest.raises(ValueError):
        v41_fused_router(logits.unsqueeze(0), bias)
    with pytest.raises(ValueError):
        v41_fused_router(logits.cpu(), bias.cpu())
    with pytest.raises(ValueError):
        v41_fused_router(torch.zeros((2, 600), device='cuda'), torch.zeros(600, device='cuda'))
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, topk=9)
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, ids_dtype=torch.int16)
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias[:e - 1])
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias.cpu())
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, image_mask=img_mask)
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, bias_vl=bias_vl[:e - 1], image_mask=img_mask)
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, bias_vl=bias_vl.cpu(), image_mask=img_mask)
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, bias_vl=bias_vl, image_mask=img_mask[:2])
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, bias_vl=bias_vl, image_mask=img_mask.cpu())
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, out_routed_experts=torch.empty((2, 4, topk), dtype=torch.uint16, device='cuda'))
    with pytest.raises(ValueError):
        v41_fused_router(logits, bias, out_routed_experts=torch.empty((4, topk), dtype=torch.uint16, device='cuda'))
    with pytest.raises(ValueError):
        v41_fused_router(
            logits, bias, out_routed_experts=torch.empty((4, 4, topk - 1), dtype=torch.uint16, device='cuda'))
    with pytest.raises(ValueError):
        v41_fused_router(
            logits, bias, out_routed_experts=torch.empty((4, 4, topk), dtype=torch.uint16, device='cuda'), layer_id=-1)
    with pytest.raises(ValueError):
        v41_fused_router(
            logits, bias, out_routed_experts=torch.empty((4, 4, topk), dtype=torch.uint16, device='cuda'), layer_id=4)
    with pytest.raises(ValueError):
        v41_fused_router(
            logits, bias, out_routed_experts=torch.empty((4, 4, topk), dtype=torch.uint16, device='cpu'), layer_id=0)

    # Wider out_routed_experts trailing dim (>= topk) writes only [:topk] cleanly.
    wide_re = torch.full((4, 4, topk + 2), 65535, dtype=torch.uint16, device='cuda')
    _, wide_i = v41_fused_router(logits, bias, topk=topk, out_routed_experts=wide_re, layer_id=2)
    assert torch.equal(wide_re[:, 2, :topk].to(torch.int32), wide_i)
    assert (wide_re[:, 2, topk:] == 65535).all()


def test_v41_fused_router_cuda_graph_zero_sync():
    torch.manual_seed(250)
    t, e, topk = 8, 384, 6
    logits = torch.randn((t, e), dtype=torch.bfloat16, device='cuda')
    bias = torch.randn((e, ), dtype=torch.float32, device='cuda') * 0.1
    bias_vl = torch.randn((e, ), dtype=torch.float32, device='cuda') * 0.1
    img_mask = torch.tensor([True, False] * 4, device='cuda')
    out_re = torch.full((t, 4, topk), 65535, dtype=torch.uint16, device='cuda')

    for _ in range(2):
        v41_fused_router(logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask,
                         out_routed_experts=out_re, layer_id=2)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        v41_fused_router(logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask,
                         out_routed_experts=out_re, layer_id=2)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            gw, gi = v41_fused_router(logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask,
                                      out_routed_experts=out_re, layer_id=2)

    logits.copy_(torch.randn((t, e), dtype=torch.bfloat16, device='cuda'))
    img_mask.copy_(torch.tensor([False, True] * 4, device='cuda'))
    out_re.fill_(65535)
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    rw, ri = _ref_router(logits, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask)
    assert torch.equal(gi.to(torch.int64), ri)
    assert (gw - rw).abs().max().item() <= 1e-6
    assert torch.equal(out_re[:, 2, :].to(torch.int64), ri)


# ---------------------------------------------------------------------------
# 2. v41_swiglu_clamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('shape', [(0, 128), (1, 1152), (32, 576), (17, 4608), (2, 5, 100)])
@pytest.mark.parametrize('limit', [10.0, 2.5, 0.0, None])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_v41_swiglu_clamp_parity(shape: tuple[int, ...], limit: float | None, dtype: torch.dtype):
    torch.manual_seed(300 + len(shape) + shape[-1])
    x = (torch.randn(shape, dtype=torch.float32, device='cuda') * 12.0).to(dtype)
    got = v41_swiglu_clamp(x, limit=limit)
    assert got.shape == (*shape[:-1], shape[-1] // 2) and got.dtype == dtype
    if got.numel() == 0:
        return
    h = shape[-1] // 2
    gate = x[..., :h].float()
    up = x[..., h:].float()
    if limit is not None and limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    ref = (F.silu(gate) * up).to(dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(got.float(), ref.float(), atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 3. split_hc_fn_bf16x2, fused_bf16_rms_scale, hc_mixes_prefill
# ---------------------------------------------------------------------------


def test_split_hc_fn_bf16x2_and_fused_rms_scale():
    torch.manual_seed(400)
    for shape in ((24, 20480), (24, 4, 5120), (384, 5120)):
        w = torch.randn(shape, dtype=torch.float32, device='cuda') * 0.05
        hi, lo = split_hc_fn_bf16x2(w)
        assert hi.shape == shape and lo.shape == shape
        assert hi.dtype == torch.bfloat16 and lo.dtype == torch.bfloat16
        assert hi.is_contiguous() and lo.is_contiguous()
        assert (hi.float() + lo.float() - w).abs().max().item() < 1e-5

    for m in (0, 1, 7, 256):
        for d in (0, 16, 137, 20480):
            x = torch.randn((m, d), dtype=torch.bfloat16, device='cuda') * 0.5
            got = fused_bf16_rms_scale(x, eps=1e-20)
            assert got.shape == (m, 1) and got.dtype == torch.float32
            if m > 0 and d > 0:
                ref = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-20)
                assert (got - ref).abs().max().item() <= 1e-6
    # Non-contiguous + CPU check.
    xc = torch.randn((16, 512), dtype=torch.bfloat16)
    torch.testing.assert_close(
        fused_bf16_rms_scale(xc, eps=1e-20),
        torch.rsqrt(xc.float().square().mean(dim=-1, keepdim=True) + 1e-20),
        atol=1e-6,
        rtol=1e-6,
    )
    x_nc = xc.cuda().t().contiguous().t()
    assert x_nc.stride(-1) != 1
    assert (fused_bf16_rms_scale(x_nc) - fused_bf16_rms_scale(xc.cuda())).abs().max().item() <= 1e-6


@pytest.mark.parametrize('num_tokens,dim', [(0, 5120), (1, 5120), (129, 5120), (256, 5120),
                                            (1024, 5120), (4096, 5120), (33, 64), (17, 100)])
@pytest.mark.parametrize('lead_3d', [False, True])
def test_hc_mixes_prefill_parity(num_tokens: int, dim: int, lead_3d: bool):
    torch.manual_seed(500 + num_tokens + dim)
    hc = 4
    channels = hc * (2 + hc)
    lead = (1, num_tokens) if lead_3d else (num_tokens, )
    x = torch.randn((*lead, hc, dim), dtype=torch.bfloat16, device='cuda') * 0.5
    w = torch.randn((channels, hc * dim), dtype=torch.float32, device='cuda') * 0.02
    hi, lo = split_hc_fn_bf16x2(w)
    hc_scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device='cuda')
    hc_base = torch.randn((channels, ), dtype=torch.float32, device='cuda') * 0.1

    w_hi_in = hi.view(channels, hc, dim) if (dim == 5120 and num_tokens == 256) else hi
    w_lo_in = lo.view(channels, hc, dim) if (dim == 5120 and num_tokens == 256) else lo
    pre, post, comb = hc_mixes_prefill(x, w_hi_in, w_lo_in, hc_scale, hc_base, rms_norm_eps=1e-20, hc_eps=1e-6)
    assert pre.shape == (*lead, hc) and post.shape == (*lead, hc) and comb.shape == (*lead, hc, hc)
    if num_tokens == 0:
        return

    xf = x.reshape(1, num_tokens, hc * dim).float()
    mixes_ref = rms_scale(F.linear(xf, w), xf, eps=1e-20)
    r_pre, r_post, r_comb = hc_split_sinkhorn(mixes_ref, hc_scale, hc_base, hc, 20, 1e-6)
    assert (pre - r_pre.reshape_as(pre)).abs().max().item() <= 1e-5
    assert (post - r_post.reshape_as(post)).abs().max().item() <= 1e-5
    assert (comb - r_comb.reshape_as(comb)).abs().max().item() <= 1e-5


def test_hc_mixes_prefill_cuda_graph_zero_sync():
    torch.manual_seed(555)
    m, hc, dim = 256, 4, 5120
    x = torch.randn((1, m, hc, dim), dtype=torch.bfloat16, device='cuda') * 0.5
    w = torch.randn((24, hc * dim), dtype=torch.float32, device='cuda') * 0.02
    hi, lo = split_hc_fn_bf16x2(w)
    hc_scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device='cuda')
    hc_base = torch.randn((24, ), dtype=torch.float32, device='cuda') * 0.1

    for _ in range(2):
        hc_mixes_prefill(x, hi, lo, hc_scale, hc_base)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            gp, gpo, gc = hc_mixes_prefill(x, hi, lo, hc_scale, hc_base)

    x.copy_(torch.randn((1, m, hc, dim), dtype=torch.bfloat16, device='cuda') * 0.5)
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    rp, rpo, rc = hc_mixes_prefill(x, hi, lo, hc_scale, hc_base)
    assert torch.equal(gp, rp) and torch.equal(gpo, rpo) and torch.equal(gc, rc)


# ---------------------------------------------------------------------------
# 4. v41.py zero-copy decode window + comp-index cache & select_candidate_blocks
# ---------------------------------------------------------------------------


@requires_sm89
def test_v41_decode_zero_copy_window_and_comp_cache(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(600)
    w_size = 128
    bs = consts.V41_BLOCK_SIZE
    head_dim = 512
    packed_dim = consts.V4_PACKED_TOKEN_DIM
    num_slots = 16
    bsz = 3
    slot = torch.tensor([13, 2, -1], dtype=torch.long, device='cuda')
    kv_lens = [5, 130, 1]
    max_b = math.ceil(max(kv_lens) / bs)
    bo = torch.arange(bsz * max_b, dtype=torch.int32, device='cuda').view(bsz, max_b)

    win_cache = torch.zeros((num_slots, w_size, packed_dim), dtype=torch.float8_e4m3fn, device='cuda')
    # Poison unused slots (not 0, 2, 13) to ensure zero-copy extra_k_cache indexes only exact slots.
    for s_idx in range(num_slots):
        if s_idx not in (0, 2, 13):
            win_cache.view(torch.uint8)[s_idx].fill_(0x7F)
    slot0_before = win_cache[0].clone()

    comp_cache = torch.zeros((bsz * max_b, bs, packed_dim), dtype=torch.float8_e4m3fn, device='cuda')
    for s_i, kvl in enumerate(kv_lens[:2]):
        ckv = torch.randn((kvl, head_dim), dtype=torch.bfloat16, device='cuda') * 0.4
        fill_compressed_kv(ckv, None, torch.tensor([0, kvl], dtype=torch.int32, device='cuda'),
                           torch.tensor([kvl], dtype=torch.int32, device='cuda'),
                           bo[s_i:s_i + 1], 1, bs, kvl, fp8_cache=comp_cache, is_decoding=False)

    attn_meta = SimpleNamespace(
        is_decoding=True,
        block_offsets=bo,
        q_seqlens=torch.ones(bsz, dtype=torch.int32, device='cuda'),
        kv_seqlens=torch.tensor(kv_lens, dtype=torch.int32, device='cuda'),
        cu_seqlens_q=torch.arange(bsz + 1, dtype=torch.int32, device='cuda'),
        cu_seqlens_k=None,
    )
    step_ctx = SimpleNamespace(
        is_decoding=True,
        cache_config=SimpleNamespace(block_size=bs, num_gpu_blocks=bsz * max_b),
        max_kv_seqlen=max(kv_lens),
        max_q_seqlen=1,
        sum_kv_seqlen=sum(kv_lens),
    )
    meta = V41AttentionMetadata.from_step_context(
        attn_meta, step_ctx, window_size=w_size, slot=slot, ring_storage_capacity=win_cache.size(1))
    runner = V41AttentionRunner(head_dim=head_dim, scale=head_dim**-0.5, window_size=w_size, compress_ratio=1)

    q = torch.randn((bsz, 1, 16, head_dim), dtype=torch.bfloat16, device='cuda') * 0.4
    kv = torch.randn((bsz, 1, head_dim), dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.randn((16, ), dtype=torch.float32, device='cuda') * 0.2
    idx_out1 = V4IndexerOutput(
        indices_in_kvcache=torch.tensor([[0, 1, -1, -1], [0, 10, 64, 129], [-1, -1, -1, -1]],
                                        dtype=torch.int32, device='cuda'),
        topk_length=torch.tensor([2, 4, 0], dtype=torch.int32, device='cuda'),
    )
    idx_out2 = V4IndexerOutput(
        indices_in_kvcache=torch.tensor([[2, 3, -1, -1], [1, 20, 65, -1], [-1, -1, -1, -1]],
                                        dtype=torch.int32, device='cuda'),
        topk_length=torch.tensor([2, 3, 0], dtype=torch.int32, device='cuda'),
    )

    calls = 0
    orig_fn = v41_attn_mod.build_decode_compressed_sparse_indices

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(v41_attn_mod, 'build_decode_compressed_sparse_indices', _spy)
    for _ in range(5):
        out = runner(q, kv, sink, meta, win_cache, comp_cache, slot, index_out=idx_out1)
        assert torch.isfinite(out[0, :2]).all()
    assert calls == 1, f'expected 1 cached build across 5 layers sharing index_out, got {calls}'
    runner(q, kv, sink, meta, win_cache, comp_cache, slot, index_out=idx_out2)
    assert calls == 2
    assert torch.equal(win_cache[0], slot0_before), 'padded slot -1 corrupted slot 0'


@pytest.mark.parametrize('cl,width,topk_b', [
    (0, 20000, 2048),
    (8, 20000, 2048),
    (16384, 16384, 2048),  # num_blocks == topk_b (no-topk fast path)
    (16385, 16385, 2048),  # num_blocks == 2049 (sparse_index_topk path, pinned last)
    (20000, 20000, 2048),  # num_blocks == 2500 (sparse_index_topk path, pinned last)
])
def test_select_candidate_blocks_fast_paths_vs_cpu(cl: int, width: int, topk_b: int):
    logits = torch.arange(1, width + 1, dtype=torch.float32).unsqueeze(0)
    if cl > 0:
        last_b = (cl - 1) // 8
        logits[0, last_b * 8:cl] = -100.0  # force pin check
    if width >= 24:
        logits[0, 8:16] = float('-inf')  # all -inf block must be dropped
    cl_t = torch.tensor([cl], dtype=torch.int32)
    ref = select_candidate_blocks(logits, cl_t, topk_blocks=topk_b, block_size=8)
    got = select_candidate_blocks(logits.cuda(), cl_t.cuda(), topk_blocks=topk_b, block_size=8).cpu()
    assert got.shape == ref.shape and got.dtype == torch.int32
    ref_set = set(ref[0][ref[0] >= 0].tolist())
    got_set = set(got[0][got[0] >= 0].tolist())
    assert got_set == ref_set
    if cl > 0:
        assert (cl - 1) // 8 in got_set
    assert 1 not in got_set


# ---------------------------------------------------------------------------
# 5. Fused CUDA moe_align_block_size, fused gate router, and weighted_sum+shared
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('n,num_experts,ba,bb', [
    (6, 384, 16, 16),          # C=1 single-CTA
    (192, 384, 16, 32),        # C=32 dual single-CTA
    (384, 384, 16, 32),        # C=64 dual single-CTA
    (4096, 384, 72, 152),      # exact single-CTA upper boundary, non-pow2 Humming tiles
    (4097, 384, 72, 152),      # exact multi-CTA lower boundary
    (24576, 384, 152, 72),     # 4K prefill Target
    (49152, 384, 152, 72),     # 8K prefill Target
    (24576, 128, 72, 72),      # 8K prefill Draft (K=3)
    (5000, 512, 17, 33),       # max E=512 arbitrary odd block sizes
])
def test_v41_cuda_moe_align_block_size_parity(n: int, num_experts: int, ba: int, bb: int):
    torch.manual_seed(700 + n + num_experts)
    ids = torch.randint(-2, num_experts + 2, (n,), dtype=torch.int32, device='cuda')
    (sa, ea, na), (sb, eb, nb) = v41_dual_route_layouts(ids, num_experts, ba, bb)
    ids_cpu = ids.cpu().tolist()
    valid_set = {i for i, eid in enumerate(ids_cpu) if 0 <= eid < num_experts}
    for s_buf, e_buf, n_pad, blk in ((sa, ea, na, ba), (sb, eb, nb, bb)):
        npad = int(n_pad.item())
        assert npad % blk == 0
        assert (s_buf[npad:] == n).all().item()
        assert (e_buf[npad // blk:] == -1).all().item()
        s_list = s_buf[:npad].cpu().tolist()
        e_list = e_buf[:npad // blk].cpu().tolist()
        seen = set()
        for pos, flat_i in enumerate(s_list):
            if flat_i < n:
                assert flat_i not in seen
                assert ids_cpu[flat_i] == e_list[pos // blk]
                seen.add(flat_i)
            else:
                assert flat_i == n
        assert seen == valid_set


def test_v41_cuda_moe_align_cuda_graph_zero_sync():
    assert warmup_v41_router_cuda('cuda')
    for n, ba, bb in ((384, 16, 32), (24576, 152, 72)):
        ids = torch.randint(0, 384, (n,), dtype=torch.int32, device='cuda')
        v41_dual_route_layouts(ids, 384, ba, bb)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with _no_cuda_sync():
                (sa, ea, na), (sb, eb, nb) = v41_dual_route_layouts(ids, 384, ba, bb)
        ids.copy_(torch.randint(0, 384, (n,), dtype=torch.int32, device='cuda'))
        with _no_cuda_sync():
            g.replay()
        torch.cuda.synchronize()
        assert int(na.item()) > 0 and int(na.item()) % ba == 0
        assert int(nb.item()) > 0 and int(nb.item()) % bb == 0


@pytest.mark.parametrize('num_experts,hidden,topk', [
    (13, 64, 3),
    (128, 5120, 3),
    (384, 5120, 6),
    (384, 5120, 1),
    (512, 5120, 8),
])
@pytest.mark.parametrize('num_tokens', [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize('norm_topk_prob', [True, False])
def test_try_v41_fused_gate_router_parity(num_experts: int, hidden: int, topk: int,
                                          num_tokens: int, norm_topk_prob: bool):
    torch.manual_seed(800 + num_experts + hidden + topk + num_tokens)
    x = (torch.randn((num_tokens, hidden), dtype=torch.float32, device='cuda') * 0.25).to(torch.bfloat16)
    w = (torch.randn((num_experts, hidden), dtype=torch.float32, device='cuda') * 0.05).to(torch.bfloat16)
    bias = torch.randn((num_experts,), dtype=torch.float32, device='cuda') * 0.1
    res = try_v41_fused_gate_router(
        x, w, bias, topk=topk, routed_scaling_factor=1.5, norm_topk_prob=norm_topk_prob, eps=1e-20,
    )
    assert res is not None
    gw, gi = res
    assert gw.shape == (num_tokens, topk) and gw.dtype == torch.float32
    assert gi.shape == (num_tokens, topk) and gi.dtype == torch.int32
    rw, ri = _ref_router(
        F.linear(x.float(), w.float()), bias, topk=topk, route_scale=1.5, norm_topk_prob=norm_topk_prob, eps=1e-20,
    )
    assert torch.equal(gi.to(torch.int64), ri)
    assert (gw - rw).abs().max().item() <= 1e-5


def test_try_v41_fused_gate_router_ties_vl_mask_routed_experts_fallbacks_and_cg():
    assert warmup_v41_router_cuda('cuda')
    e, h, topk = 384, 5120, 6
    # Deterministic left-tie-breaking + VL mask + non-contiguous mask + out_routed_experts.
    x = torch.ones((4, h), dtype=torch.bfloat16, device='cuda')
    w = torch.zeros((e, h), dtype=torch.bfloat16, device='cuda')
    bias = torch.zeros(e, dtype=torch.float32, device='cuda')
    bias[[5, 17, 100, 200, 300, 382, 383]] = 5.0  # 7-way tie -> 383 loses
    bias_vl = torch.zeros(e, dtype=torch.float32, device='cuda')
    bias_vl[10:16] = 500.0
    mask_2d = torch.tensor([[False, True], [False, False], [True, False], [True, True]], device='cuda')
    img_mask = mask_2d[:, 0]
    assert not img_mask.is_contiguous()

    for re_dtype in (torch.uint16, torch.int32, torch.int64):
        fill_val = 65535 if re_dtype == torch.uint16 else -1
        out_re = torch.full((4, 8, topk), fill_val, dtype=re_dtype, device='cuda')
        res = try_v41_fused_gate_router(
            x, w, bias, topk=topk, bias_vl=bias_vl, image_mask=img_mask,
            out_routed_experts=out_re, layer_id=3, ids_dtype=torch.int64,
        )
        assert res is not None
        gw, gi = res
        assert gi.dtype == torch.int64
        assert gi[0].tolist() == [5, 17, 100, 200, 300, 382]
        assert gi[1].tolist() == [5, 17, 100, 200, 300, 382]
        assert gi[2].tolist() == [10, 11, 12, 13, 14, 15]
        assert gi[3].tolist() == [10, 11, 12, 13, 14, 15]
        assert torch.isfinite(gw).all()
        assert torch.equal(out_re[:, 3, :].to(torch.int64), gi)
        assert (out_re[:, :3, :] == fill_val).all() and (out_re[:, 4:, :] == fill_val).all()

    # Clean None fallbacks on out-of-range T / non-BF16 / CPU.
    assert try_v41_fused_gate_router(torch.empty((0, h), dtype=torch.bfloat16, device='cuda'), w, bias) is None
    assert try_v41_fused_gate_router(torch.randn((9, h), dtype=torch.bfloat16, device='cuda'), w, bias) is None
    assert try_v41_fused_gate_router(x.float(), w, bias) is None
    assert try_v41_fused_gate_router(x.cpu(), w.cpu(), bias.cpu()) is None

    # CUDA-graph capture + replay under zero-sync check across Target (E=384,K=6) & Draft (E=128,K=3), incl. T=6/8.
    for e_cg, k_cg, t_cg in ((384, 6, 2), (384, 6, 6), (384, 6, 8), (128, 3, 6)):
        torch.manual_seed(850 + e_cg + t_cg)
        xg = (torch.randn((t_cg, h), dtype=torch.float32, device='cuda') * 0.2).to(torch.bfloat16)
        wg = (torch.randn((e_cg, h), dtype=torch.float32, device='cuda') * 0.05).to(torch.bfloat16)
        bg = torch.randn((e_cg,), dtype=torch.float32, device='cuda') * 0.1
        out_re_g = torch.full((t_cg, 4, k_cg), 65535, dtype=torch.uint16, device='cuda')
        try_v41_fused_gate_router(xg, wg, bg, topk=k_cg, out_routed_experts=out_re_g, layer_id=1)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with _no_cuda_sync():
                cg_w, cg_i = try_v41_fused_gate_router(
                    xg, wg, bg, topk=k_cg, out_routed_experts=out_re_g, layer_id=1
                )
        xg.copy_((torch.randn((t_cg, h), dtype=torch.float32, device='cuda') * 0.2).to(torch.bfloat16))
        out_re_g.fill_(65535)
        with _no_cuda_sync():
            g.replay()
        torch.cuda.synchronize()
        rw, ri = _ref_router(F.linear(xg.float(), wg.float()), bg, topk=k_cg)
        assert torch.equal(cg_i.to(torch.int64), ri)
        assert (cg_w - rw).abs().max().item() <= 1e-5
        assert torch.equal(out_re_g[:, 1, :].to(torch.int64), ri)


def test_v41_moe_weighted_sum_fused_shared_out_and_cg():
    torch.manual_seed(900)
    t, k, h, e = 16, 6, 5120, 384
    x = torch.randn((t, k, h), dtype=torch.bfloat16, device='cuda') * 0.3
    w = torch.softmax(torch.randn((t, k), dtype=torch.float32, device='cuda'), dim=-1)
    ids = torch.randint(0, e, (t, k), dtype=torch.int32, device='cuda')
    ids[0, 1] = -1
    ids[4, 5] = e
    for sh_dtype in (torch.bfloat16, torch.float32):
        sh = torch.randn((t, h), dtype=sh_dtype, device='cuda') * 0.3
        out = v41_moe_weighted_sum(x, w, ids, e, shared_out=sh)
        valid = (ids >= 0) & (ids < e)
        ref = ((x.float() * (w * valid.float()).unsqueeze(-1)).sum(dim=1) + sh.float()).to(torch.bfloat16)
        assert out.dtype == torch.bfloat16 and out.shape == (t, h)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # Empty tokens & shape/device validation.
    empty_x = torch.empty((0, k, h), dtype=torch.bfloat16, device='cuda')
    empty_sh = torch.empty((0, h), dtype=torch.bfloat16, device='cuda')
    assert v41_moe_weighted_sum(
        empty_x, torch.empty((0, k), dtype=torch.float32, device='cuda'),
        torch.empty((0, k), dtype=torch.int32, device='cuda'), e, shared_out=empty_sh,
    ).shape == (0, h)
    with pytest.raises(ValueError):
        v41_moe_weighted_sum(x, w, ids, e, shared_out=torch.empty((t + 1, h), dtype=torch.bfloat16, device='cuda'))
    with pytest.raises(ValueError):
        v41_moe_weighted_sum(x, w, ids, e, shared_out=torch.empty((t, h), dtype=torch.bfloat16, device='cpu'))

    # CUDA-graph capture zero-sync.
    sh_cg = torch.randn((t, h), dtype=torch.bfloat16, device='cuda') * 0.3
    v41_moe_weighted_sum(x, w, ids, e, shared_out=sh_cg)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            out_cg = v41_moe_weighted_sum(x, w, ids, e, shared_out=sh_cg)
    sh_cg.copy_(torch.randn((t, h), dtype=torch.bfloat16, device='cuda') * 0.3)
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()
    out_ref = v41_moe_weighted_sum(x, w, ids, e, shared_out=sh_cg)
    assert torch.equal(out_cg, out_ref)


@pytest.mark.parametrize('slots', [1, 192, 512, 513, 4096])
def test_dual_layout_stable_slots_and_disjoint_storage(slots):
    from lmdeploy.pytorch.kernels.cuda.v41_router_cuda import try_moe_align_block_size_cuda

    ids = torch.randint(-1, 385, (slots,), device='cuda', dtype=torch.int32)
    ids[::7] = 5
    layouts = try_moe_align_block_size_cuda(ids, 384, 8, 16)
    assert layouts is not None
    views = [v for layout in layouts for v in layout]
    assert len({v.untyped_storage().data_ptr() for v in views}) == 1
    assert all(v.data_ptr() % 16 == 0 for v in views)
    assert all(a.data_ptr() + a.nbytes <= b.data_ptr() for a, b in zip(views, views[1:]))
    cpu_ids = ids.cpu()
    for block, (order, experts, count) in zip((8, 16), layouts):
        expected = []
        blocks = []
        for e in range(384):
            rows = (cpu_ids == e).nonzero().flatten().tolist()
            expected.extend(rows + [slots] * (-len(rows) % block))
            blocks.extend([e] * math.ceil(len(rows) / block))
        assert count.item() == len(expected)
        assert order.tolist() == expected + [slots] * (order.numel() - len(expected))
        assert experts.tolist() == blocks + [-1] * (experts.numel() - len(blocks))
    for _ in range(5):
        for prev, cur in zip(layouts, v41_dual_route_layouts(ids, 384, 8, 16)):
            assert all(torch.equal(a, b) for a, b in zip(prev, cur))


def test_dual_layout_sm90_32x6_latency():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('SM90 timing target')
    assert warmup_v41_router_cuda(torch.device('cuda'))
    ids = torch.randint(384, (32, 6), dtype=torch.int32, device='cuda')
    v41_dual_route_layouts(ids, 384, 8, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(128):
            v41_dual_route_layouts(ids, 384, 8, 16)
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 128)
    assert sorted(samples)[3] < 3.5, samples


@pytest.mark.parametrize('shared', [True, False])
def test_weighted_sum_uint4_vs_triton(monkeypatch, shared):
    from lmdeploy.pytorch.kernels.cuda import v41_router as router

    x = torch.randn((257, 6, 5120), device='cuda', dtype=torch.bfloat16)
    sh = torch.randn_like(x[:, 0]) if shared else None
    w = torch.rand((257, 6), device='cuda')
    ids = torch.randint(-1, 385, (257, 6), device='cuda', dtype=torch.int32)
    ids[0, :] = -1
    x[(ids < 0) | (ids >= 384)] = float('nan')
    got = torch.empty_like(x[:, 0].contiguous())
    assert router.try_weighted_sum_cuda(x, w, ids, sh, got, 384)
    monkeypatch.setattr(router, 'try_weighted_sum_cuda', lambda *args: False)
    ref = router.v41_moe_weighted_sum(x, w, ids, 384, shared_out=sh)
    assert torch.equal(got, ref)


@pytest.mark.parametrize('backend', ['deepgemm', 'router_gemm', 'triton'])
def test_hc_prenorm_backend_against_fp32(monkeypatch, backend):
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as mhc

    monkeypatch.setenv('LMDEPLOY_V41_MHC_PREFILL_BACKEND', backend)
    x = torch.randn((257, 4, 5120), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((24, 20480), device='cuda') / math.sqrt(20480)
    scale = torch.full((3,), 0.1, device='cuda')
    base = torch.randn(24, device='cuda')
    pre, post, comb = hc_mixes_prefill(x, *split_hc_fn_bf16x2(w), scale, base, hc_fn_f32=w)
    if backend == 'deepgemm' and not mhc._PRENORM_OPS.get((x.device, 20480)):
        pytest.skip('No validated DeepGEMM prenorm on this device')
    xf = x.flatten(1).float()
    mix = (xf.double() @ w.double().T).float() * torch.rsqrt(xf.square().mean(-1, keepdim=True))
    ref = hc_split_sinkhorn(mix.unsqueeze(0), scale, base, 4, 20, 1e-6)
    for got, want in zip((pre, post, comb), ref):
        torch.testing.assert_close(got, want.squeeze(0), rtol=0, atol=2e-4 if backend == 'deepgemm' else 1e-5)


def test_wqa_sp_uneven_tp8_local_projection(monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    group = object()
    ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=group))
    monkeypatch.setattr(mod, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    x = torch.randn((1, 2051, 128), dtype=torch.bfloat16, device='cuda')
    weight = torch.randn((64, 128), dtype=x.dtype, device='cuda')
    ref = F.linear(x, weight)
    padded = F.pad(ref[0], (0, 0, 0, 5))
    for rank in (0, 3, 7):
        layer = SimpleNamespace(attn_tp=8, attn_rank=rank, enable_deterministic=False, wqa_sp_min_tokens=2048,
                                wq_a_wkv=lambda t: F.linear(t, weight))

        def gather(dst, src, group, rank=rank):
            assert group is ctx.attn_tp_group.gpu_group
            assert torch.equal(src, padded.chunk(8)[rank])
            dst.copy_(padded)

        monkeypatch.setattr(mod.torch_dist, 'all_gather_into_tensor', gather)
        got = mod.V41Attention._project_q_kv(layer, x, SimpleNamespace(is_decoding=False))
        assert torch.equal(got, ref)


def test_indexer_pre_shard_interleaved_projections(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import v41_indexer as idx
    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    runner = idx.V41IndexerRunner()
    score = SimpleNamespace(max_k_seqlen=8192, block_offsets=torch.empty(259, 128), entries_per_block=64)
    meta = SimpleNamespace(is_decoding=False, get_ratio_meta=lambda _: SimpleNamespace(index_score_meta=score),
                           prefill_shared=SimpleNamespace(token_seq=torch.arange(259)))
    monkeypatch.setattr(idx, 'deep_gemm_prefill_mqa_supported', lambda *args: True)
    monkeypatch.setattr(idx, '_get_indexer_tp_shard_group', lambda: (8, 7, object()))
    x = torch.randn(1, 259, 32, device='cuda')
    qr = torch.randn(1, 259, 32 * 128, device='cuda')
    cos = torch.randn(259, 64, device='cuda')
    sin = torch.randn_like(cos)

    def rotary(_, q, c, s):
        assert torch.equal(c, cos[7::8]) and torch.equal(s, sin[7::8])
        assert q.shape[1] == 32

    class CheckRunner:
        get_prefill_tp_shard_spec = runner.get_prefill_tp_shard_spec

        def __call__(self, q, weights, *args, pre_sharded, **kwargs):
            assert pre_sharded and torch.equal(q.flatten(-2), qr[:, 7::8])
            assert torch.equal(weights, x[:, 7::8] * (128**-0.5 * 32**-0.5))
            return True, None

    monkeypatch.setattr(mod, '_apply_rotary_single_inplace', rotary)
    layer = SimpleNamespace(runner=CheckRunner(), n_heads=32, head_dim=128, rope_head_dim=64, owns_k=False,
                            uses_candidates=False, is_candidate_source=False, apply_rotary=None,
                            wq_b=torch.nn.Identity(), weights_proj=torch.nn.Identity())
    assert mod.V41Indexer.forward(layer, x, qr, None, None, meta, (cos, sin, None), None, None)
    score.max_k_seqlen = 512
    assert runner.get_prefill_tp_shard_spec(259, meta, x.device) is None


@requires_sm89
def test_block32_opt_in_large_m_matches_quantized_reference(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import Block32BF16DequantLinearBlockedF8Impl
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8

    monkeypatch.setenv('LMDEPLOY_V41_B32_FP8_MIN_TOKENS', '1024')
    op = Block32BF16DequantLinearBlockedF8Impl(256, 128, 32)
    x = torch.randn((1031, 256), dtype=torch.bfloat16, device='cuda')
    w = torch.randn((128, 256), device='cuda').to(torch.float8_e4m3fn)
    s = torch.exp2(torch.randint(-3, 0, (4, 8), device='cuda').float())
    got = op._gemm(x, w, s)
    xq, xs = quant_fp8(x, 32, scale_fmt='ue8m0')
    ref = F.linear(xq.float() * xs.repeat_interleave(32, 1), op._dequantize(w, s).float())
    torch.testing.assert_close(got.float(), ref, atol=0.005, rtol=0.005)


@pytest.mark.parametrize('aux', [False, True])
@pytest.mark.parametrize('tokens', [32, 33, 49, 192, 511, 512])
def test_prefill_inverse_rms_reuses_rounded_hc(monkeypatch, aux, tokens):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('SM90 BF16x2 path')
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as mhc

    monkeypatch.setenv('LMDEPLOY_V41_MHC_PREFILL_BACKEND', 'auto')
    x = torch.randn(1, tokens, 5120, device='cuda', dtype=torch.bfloat16)
    res = torch.randn(1, tokens, 4, 5120, device='cuda', dtype=x.dtype)
    pre, post = torch.rand(2, 1, tokens, 4, device='cuda')
    comb = torch.rand(1, tokens, 4, 4, device='cuda')
    kernel = mhc._hc_post_expand_rms_norm_kernel
    launches = []

    class LaunchSpy:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((kwargs['BLOCK_D'], kwargs['num_warps']))
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(mhc, '_hc_post_expand_rms_norm_kernel', LaunchSpy())
    result = mhc.hc_post_expand_rms_norm(x, res, post, comb, pre, torch.ones_like(x[0, 0]),
                                         return_aux_mean=aux, return_inv_rms=True)
    h, normed = result[:2]
    inv = result[-1]
    assert len(result) == 3 + int(aux)
    assert launches == ([(2048, 8)] if 32 < tokens < 512 else [(1024, 4)])
    assert normed.isfinite().all()
    ref = torch.rsqrt(h.float().reshape(tokens, -1).square().mean(-1, keepdim=True) + 1e-20)
    torch.testing.assert_close(inv, ref, atol=1e-6, rtol=1e-6)
    w = torch.randn((24, 20480), device='cuda') * .01
    hilo = torch.cat(mhc.split_hc_fn_bf16x2(w))
    scale = torch.full((3,), 0.05, device='cuda')
    base = torch.zeros(24, device='cuda')
    reference = mhc.hc_mixes_prefill(h, *hilo.chunk(2), scale, base)

    def fail(*args, **kwargs):
        raise AssertionError('Cached BF16x2 projection should not concatenate or reread h')

    projection = mhc._prefill_projection
    calls = []

    def project(*args):
        result = projection(*args)
        assert result is not None
        calls.append(result)
        return result

    monkeypatch.setattr(mhc, '_prefill_projection', project)
    monkeypatch.setattr(mhc, 'fused_bf16_rms_scale', fail)
    monkeypatch.setattr(torch, 'cat', fail)
    got = mhc.hc_mixes_prefill(h, *hilo.chunk(2), scale, base, hc_fn_hilo=hilo, inv_rms=inv)
    assert len(calls) == int(tokens > 32)
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-6)


@pytest.mark.parametrize('n', [4095, 4096, 4097])
def test_deterministic_layout_cta_boundary(n):
    ids = torch.arange(n, dtype=torch.int32, device='cuda').mul_(139).remainder_(512)
    ids[::3] = 511
    ids[::11] = -1
    slots = ids.cpu()
    for block, (order, experts, count) in zip((8, 16), v41_dual_route_layouts(ids, 512, 8, 16, deterministic=True)):
        expected, blocks = [], []
        for eid in range(512):
            matches = (slots == eid).nonzero().flatten().tolist()
            expected.extend(matches + [n] * (-len(matches) % block))
            blocks.extend([eid] * math.ceil(len(matches) / block))
        assert count.item() == len(expected)
        assert order.tolist() == expected + [n] * (order.numel() - len(expected))
        assert experts.tolist() == blocks + [-1] * (experts.numel() - len(blocks))


@pytest.mark.parametrize('h,offset', [(1024, 1), (1032, 0)])
def test_weighted_sum_rejects_invalid_shared_and_falls_back(h, offset):
    from lmdeploy.pytorch.kernels.cuda.v41_router_cuda import try_weighted_sum_cuda

    t, k = 128, 6
    x = torch.randn(t * k * h + offset, device='cuda', dtype=torch.bfloat16)[offset:].view(t, k, h)
    w = torch.rand(t, k, device='cuda') / 6
    ids = torch.randint(0, 512, (t, k), device='cuda', dtype=torch.int32)
    shared = torch.randn(t, h, device='cuda', dtype=torch.bfloat16)
    out = torch.empty_like(shared)
    assert not try_weighted_sum_cuda(x, w, ids, shared, out, 512)
    aligned = torch.empty(t, k, 1024, device='cuda', dtype=x.dtype)
    assert not try_weighted_sum_cuda(aligned, w, ids, shared[:1], aligned.new_empty(t, 1024), 512)
    got = v41_moe_weighted_sum(x, w, ids, 512, shared_out=shared)
    ref = (x.float() * w[..., None]).sum(1) + shared.float()
    torch.testing.assert_close(got.float(), ref, atol=2e-3, rtol=5e-3)


def test_indexer_tp_policy_frozen_and_errors_propagate(monkeypatch):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.kernels.cuda import v41_indexer as idx

    runner = idx.V41IndexerRunner()
    monkeypatch.setattr(idx.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(distributed, 'get_tp_world_rank', lambda kind: (2, 1))
    group = object()
    monkeypatch.setattr(distributed, 'get_tp_group', lambda *args: group)
    monkeypatch.setenv('LMDEPLOY_V41_INDEX_TP_SHARD', '0')
    runner._tp_shard_allowed = True
    assert runner._tp_spec() == (2, 1, group)
    runner._tp_shard_allowed = False
    monkeypatch.setenv('LMDEPLOY_V41_INDEX_TP_SHARD', '1')
    assert runner._tp_spec() == (1, 0, None)

    def fail(*args):
        raise RuntimeError('missing TP context')

    runner._tp_shard_allowed = None
    monkeypatch.setattr(distributed, 'get_tp_group', fail)
    with pytest.raises(RuntimeError, match='missing TP context'):
        runner._tp_spec()
