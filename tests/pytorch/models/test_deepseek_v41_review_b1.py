# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and CUDA regression tests for DeepSeek-V4.1 PR #5532 review Slice
B1."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
sm89 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)),
    reason='SM89+ FP8 (fp8e4nv) required',
)


# ---------------------------------------------------------------------------
# P0-1: TP8+EP8 & DP2+TP4+EP8 MegaMoE CUDA Graph Zeroing
# ---------------------------------------------------------------------------


def test_full_graph_bind_inputs_enables_moe_valid_token_count_for_ep(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner import full_graph as fg
    from lmdeploy.pytorch.backends.deepep_state import get_deepep_state

    deepep_state = get_deepep_state()
    monkeypatch.setattr(deepep_state, '_enabled', False)
    monkeypatch.setattr(fg, 'get_ep_world_rank', lambda: (8, 0))

    ctx = SimpleNamespace(dp_meta=None, is_dummy=True, moe_valid_token_count=None)
    model = SimpleNamespace(
        ctx_mgr=SimpleNamespace(current_context=lambda: ctx, backend_step_meta_plan=None),
        fill_buffers_cudagraph=lambda meta, **kw: kw,
        update_context_cudagraph=lambda meta, context: None,
    )
    runner = fg.CUDASingleGraphRunner.__new__(fg.CUDASingleGraphRunner)
    runner.model = model
    runner._ctx_mgr = model.ctx_mgr
    runner.meta = SimpleNamespace(max_batchs=8, max_tokens=8, device=torch.device('cpu'))
    runner._moe_valid_token_count = None

    # Warmup (is_dummy=True) allocates tensor filled with 0 without enabling DeepEP state.
    runner._bind_inputs(input_ids=torch.zeros((1, 8), dtype=torch.long))
    assert not deepep_state.enabled()
    assert ctx.moe_valid_token_count is not None
    assert int(ctx.moe_valid_token_count.item()) == 0
    buf = ctx.moe_valid_token_count

    # Replay (is_dummy=False) updates the same tensor in place to live token count.
    ctx.is_dummy = False
    runner._bind_inputs(input_ids=torch.zeros((1, 3), dtype=torch.long))
    assert ctx.moe_valid_token_count is buf
    assert int(ctx.moe_valid_token_count.item()) == 3


def test_mega_moe_split_path_never_freezes_dummy_when_valid_count_present(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mm

    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    fake_ws = SimpleNamespace(num_max_tokens_per_rank=128)
    fake_provider = SimpleNamespace(get_symm_buffer_for_mega_moe=lambda *a, **kw: fake_ws)
    cfg = mm.V41MegaMoEConfig(hidden_size=512, intermediate_size=256, num_experts=16, top_k=2)
    runner = mm.Sm90V41FP4MegaMoE(
        capacity=128,
        group=fake_group,
        config=cfg,
        dp_size=2,
        attn_tp=4,
        provider=fake_provider,
    )
    runner.workspace = fake_ws

    recorded = []

    def fake_run_chunk(hidden, topk_w, topk_i, l1, l2, *, token_hint, valid_count=None, is_dummy=False):
        recorded.append((hidden.shape[0], token_hint, valid_count, is_dummy))
        return torch.ones_like(hidden)

    monkeypatch.setattr(runner, '_run_chunk', fake_run_chunk)

    valid_t = torch.tensor(0, dtype=torch.int32)
    ctx = SimpleNamespace(
        moe_valid_token_count=valid_t,
        is_dummy=True,
        dp_meta=SimpleNamespace(dp_token_counts=[1, 1]),
        global_is_decoding=lambda: True,
    )
    monkeypatch.setattr(mm, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))

    h = torch.randn(8, 512, dtype=torch.bfloat16)
    w = torch.ones(8, 2, dtype=torch.float32)
    ids = torch.zeros(8, 2, dtype=torch.int32)

    # Split path (apply_valid_count=False) during graph warmup (is_dummy=True):
    # valid_count=None, is_dummy MUST be False because raw_valid_count is present.
    runner.forward(h, w, ids, (None, None), (None, None), apply_valid_count=False)
    assert recorded[-1] == (8, 128, None, False)

    # Unsplit path (apply_valid_count=True) during graph warmup:
    # valid_count=valid_t, is_dummy MUST be False.
    runner.forward(h[:2], w[:2], ids[:2], (None, None), (None, None), apply_valid_count=True)
    assert recorded[-1] == (2, 128, valid_t, False)

    # Eager dummy step (moe_valid_token_count is None, is_dummy=True): is_dummy remains True.
    ctx.moe_valid_token_count = None
    runner.forward(h[:2], w[:2], ids[:2], (None, None), (None, None), apply_valid_count=False)
    assert recorded[-1] == (2, 128, None, True)


def test_mega_moe_dp_max_rows_ep_never_shrinks_below_padded_rows(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mm

    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    # Small decode workspace capacity 16 so padded rows=24 forces chunking or prefill runner.
    decode_ws = SimpleNamespace(num_max_tokens_per_rank=16)
    prefill_ws = SimpleNamespace(num_max_tokens_per_rank=64)
    fake_provider = SimpleNamespace()
    cfg = mm.V41MegaMoEConfig(hidden_size=512, intermediate_size=256, num_experts=16, top_k=2)
    runner = mm.Sm90V41FP4MegaMoE(
        capacity=16,
        group=fake_group,
        config=cfg,
        dp_size=2,
        attn_tp=4,
        provider=fake_provider,
    )
    runner.workspace = decode_ws
    prefill = mm.Sm90V41FP4MegaMoE(
        capacity=64,
        group=fake_group,
        config=cfg,
        dp_size=2,
        attn_tp=4,
        provider=fake_provider,
    )
    prefill.workspace = prefill_ws
    runner.prefill_runner = prefill

    used_prefill = []

    def fake_prefill_chunk(hidden, *args, **kwargs):
        used_prefill.append(hidden.shape[0])
        return torch.zeros_like(hidden)

    monkeypatch.setattr(prefill, '_run_chunk', fake_prefill_chunk)
    ctx = SimpleNamespace(
        moe_valid_token_count=torch.tensor(2, dtype=torch.int32),
        is_dummy=False,
        dp_meta=SimpleNamespace(dp_token_counts=[2, 2]),
        global_is_decoding=lambda: True,
    )
    monkeypatch.setattr(mm, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))

    h = torch.randn(24, 512, dtype=torch.bfloat16)
    w = torch.ones(24, 2, dtype=torch.float32)
    ids = torch.zeros(24, 2, dtype=torch.int32)
    out = runner.forward(h, w, ids, (None, None), (None, None), apply_valid_count=False)
    assert out.shape == (24, 512)
    assert used_prefill == [24]


@sm89
def test_mega_moe_cuda_graph_warmup_and_replay_preserves_routed_tokens(monkeypatch):
    """Capture MegaMoE staging in a real CUDA graph during is_dummy=True
    warmup, then replay real tokens and verify routed expert weights/ids are
    not zeroed."""
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mm
    from lmdeploy.pytorch.kernels.cuda.moe.route_mask import mask_invalid_routes

    device = torch.device('cuda')
    rows, hidden_dim, top_k = 8, 512, 2
    ws = SimpleNamespace(
        num_max_tokens_per_rank=16,
        x=torch.empty((16, hidden_dim), dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.empty((16, hidden_dim // 128), dtype=torch.float32, device=device),
        topk_idx=torch.empty((16, top_k), dtype=torch.int32, device=device),
        topk_weights=torch.empty((16, top_k), dtype=torch.float32, device=device),
    )

    def fake_mega_moe(result, l1, l2, workspace, **kwargs):
        # Emulate routed expert contribution proportional to staged weights on valid expert ids.
        valid = workspace.topk_idx[:result.size(0)] >= 0
        scale = (workspace.topk_weights[:result.size(0)] * valid.float()).sum(dim=-1, keepdim=True)
        result.copy_(scale.to(result.dtype).expand_as(result))

    fake_provider = SimpleNamespace(fp8_fp4_mega_moe=fake_mega_moe)
    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    cfg = mm.V41MegaMoEConfig(hidden_size=hidden_dim, intermediate_size=256, num_experts=16, top_k=top_k)
    runner = mm.Sm90V41FP4MegaMoE(
        capacity=16, group=fake_group, config=cfg, dp_size=1, attn_tp=8, provider=fake_provider
    )
    runner.workspace = ws

    valid_count = torch.zeros((), dtype=torch.int32, device=device)
    ctx = SimpleNamespace(
        moe_valid_token_count=valid_count,
        is_dummy=True,
        dp_meta=None,
        global_is_decoding=lambda: True,
    )
    monkeypatch.setattr(mm, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))

    h_buf = torch.ones((rows, hidden_dim), dtype=torch.bfloat16, device=device)
    w_buf = torch.full((rows, top_k), 0.5, dtype=torch.float32, device=device)
    ids_buf = torch.tensor([[1, 2]] * rows, dtype=torch.int32, device=device)

    for apply_valid_count in (True, False):
        ctx.is_dummy = True
        valid_count.fill_(0)
        ids_work = ids_buf.clone()

        def step():
            cur_ids = ids_work.clone()
            if not apply_valid_count:
                mask_invalid_routes(cur_ids, valid_count)
            return runner.forward(
                h_buf, w_buf, cur_ids, (None, None), (None, None),
                total_rows=rows, max_rows_ep=rows, apply_valid_count=apply_valid_count,
            )

        # Warmup on side stream before graph capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warmup_out = step()
        torch.cuda.current_stream().wait_stream(stream)
        assert (warmup_out == 0).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        torch.cuda.current_stream().wait_stream(stream)

        # Replay with 3 valid tokens (is_dummy=False).
        ctx.is_dummy = False
        valid_count.fill_(3)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out[:3], torch.ones((3, hidden_dim), dtype=torch.bfloat16, device=device))
        assert (out[3:] == 0).all()


# ---------------------------------------------------------------------------
# P0-4: DP_TP CPU Engram without UVA Eager Fallback
# ---------------------------------------------------------------------------


def test_cuda_graph_runner_update_inputs_skips_sync_tp_size_when_model_rejects_graph():
    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner

    class _FakeDPMeta:
        def __init__(self):
            self.tp_sizes = [1, 3]
            self.synced = []

        def sync_tp_size(self, tp_size):
            self.synced.append(tp_size)
            self.tp_sizes = [tp_size, tp_size]

    def _make_inputs():
        return SimpleNamespace(
            global_is_decoding=lambda: True,
            dp_meta=_FakeDPMeta(),
            seq_length=torch.ones(1, dtype=torch.int32),
            input_ids=torch.zeros((1, 1), dtype=torch.long),
            packed_q_lengths=None,
        )

    runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner.backend_config = SimpleNamespace(eager_mode=False)
    runner.get_meta = lambda: SimpleNamespace(padding_batch_size=3)
    runner._get_capture_tokens = lambda n: 4

    # Model returns False -> dp_meta.tp_sizes stays untouched.
    runner.model = SimpleNamespace(can_use_decode_cuda_graph=lambda inputs: False)
    inputs_no_graph = _make_inputs()
    runner.update_inputs(inputs_no_graph)
    assert inputs_no_graph.dp_meta.synced == []
    assert inputs_no_graph.dp_meta.tp_sizes == [1, 3]

    # Model returns True -> dp_meta.sync_tp_size is called with bucket size 4.
    runner.model = SimpleNamespace(can_use_decode_cuda_graph=lambda inputs: True)
    inputs_with_graph = _make_inputs()
    runner.update_inputs(inputs_with_graph)
    assert inputs_with_graph.dp_meta.synced == [4]
    assert inputs_with_graph.dp_meta.tp_sizes == [4, 4]


# ---------------------------------------------------------------------------
# P0-6.1: v4_flatten_kv.py phys_block < 0 Guard
# ---------------------------------------------------------------------------


@sm89
def test_flatten_v4_kv_negative_phys_block_writes_zeros():
    from lmdeploy.pytorch.consts import V4_PACKED_TOKEN_DIM
    from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

    device = torch.device('cuda')
    block_size = 64
    window_size = 128
    win_cache = torch.zeros((1, 144, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)
    comp_cache = torch.zeros((2, block_size, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)
    # Fill block 1 with non-zero tokens.
    vals = torch.ones((block_size, 512), dtype=torch.bfloat16, device=device) * 2.0
    pack_window_tokens_fp8(
        vals,
        comp_cache,
        torch.ones((block_size,), dtype=torch.long, device=device),
        torch.arange(block_size, dtype=torch.long, device=device),
    )

    # Page 0 is trimmed (-1), page 1 is physical block 1.
    block_offsets = torch.tensor([[-1, 1]], dtype=torch.int32, device=device)
    kv_seqlens = torch.tensor([128], dtype=torch.int32, device=device)
    q_seqlens = torch.tensor([1], dtype=torch.int32, device=device)
    start_pos = torch.tensor([127], dtype=torch.long, device=device)
    raw_kv = torch.full((1, 512), 0.5, dtype=torch.bfloat16, device=device)
    slot = torch.tensor([0], dtype=torch.long, device=device)

    flat_kv, cu_k = flatten_v4_kv(
        win_cache,
        block_offsets,
        kv_seqlens,
        window_size=window_size,
        compress_ratio=1,
        total_kv_tokens=128 + 128,
        max_flat_kv_len=128 + 128,
        fp8_compressed_kv_cache=comp_cache,
        slot=slot,
        raw_kv=raw_kv,
        raw_kv_lens=q_seqlens,
        start_pos=start_pos,
    )
    assert int(cu_k[-1].item()) == 256
    # Compressed region starts at index 128 (127 prev_window + 1 raw_kv).
    # First 64 compressed rows (page 0 -> phys_block = -1) must be exact zeros.
    assert (flat_kv[128:192] == 0).all()
    # Next 64 compressed rows (page 1 -> phys_block = 1) must be ~2.0.
    torch.testing.assert_close(flat_kv[192:256, 0].float(), torch.full((64, 512), 2.0, device=device))


# ---------------------------------------------------------------------------
# P1-2: Deterministic SWA Prefill Current-Chunk FP8 Consistency
# ---------------------------------------------------------------------------


@sm89
@pytest.mark.parametrize('via_env', [False, True])
def test_deterministic_swa_prefill_chunked_128_plus_1_matches_unchunked_129(monkeypatch, via_env):
    from lmdeploy.pytorch.backends.cuda.attention.v41 import (
        V41AttentionMetadata,
        V41AttentionRunner,
        _quantize_dequantize_swa_kv_fp8,
    )
    from lmdeploy.pytorch.consts import (
        V4_FLASHMLA_D_NOPE,
        V4_FLASHMLA_D_ROPE,
        V4_FLASHMLA_NUM_TILES,
        V4_PACKED_TOKEN_DIM,
    )
    from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import _split_pack_window_views, pack_window_tokens_fp8

    if via_env:
        monkeypatch.setenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '1')
    else:
        monkeypatch.delenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', raising=False)

    torch.manual_seed(42)
    device = torch.device('cuda')
    q_all = torch.randn((1, 129, 8, 512), dtype=torch.bfloat16, device=device) * 0.3
    kv_all = torch.randn((129, 512), dtype=torch.bfloat16, device=device) * 0.5
    sink = torch.zeros((8,), dtype=torch.float32, device=device)
    slot = torch.tensor([0], dtype=torch.long, device=device)
    bo = torch.zeros((1, 3), dtype=torch.int32, device=device)

    # Verify _quantize_dequantize_swa_kv_fp8 matches pack_window_tokens_fp8 + flatten_v4_kv bit-for-bit
    # across zeros, sub-clamp, normal, and large magnitudes.
    edge_kv = torch.cat([
        torch.zeros((4, 512), dtype=torch.bfloat16, device=device),
        torch.randn((8, 512), dtype=torch.bfloat16, device=device) * 1e-5,
        kv_all[:32],
        torch.randn((8, 512), dtype=torch.bfloat16, device=device) * 100.0,
    ], dim=0)
    qdq_edge = _quantize_dequantize_swa_kv_fp8(edge_kv)
    n_edge = edge_kv.size(0)
    tmp_win = torch.zeros((1, 64, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)
    pack_window_tokens_fp8(
        edge_kv,
        tmp_win,
        torch.zeros((n_edge,), dtype=torch.long, device=device),
        torch.arange(n_edge, dtype=torch.long, device=device),
    )
    flat_edge, _ = flatten_v4_kv(
        tmp_win,
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.tensor([n_edge], dtype=torch.int32, device=device),
        window_size=64,
        compress_ratio=0,
        total_kv_tokens=n_edge,
        max_flat_kv_len=n_edge,
        slot=torch.tensor([0], dtype=torch.long, device=device),
    )
    assert torch.equal(qdq_edge.view(torch.uint16), flat_edge[:, 0].view(torch.uint16))

    captured_flat: list[torch.Tensor] = []

    def _make_meta(q_len: int, kv_len: int):
        q_t = torch.tensor([q_len], dtype=torch.int32, device=device)
        kv_t = torch.tensor([kv_len], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
        attn_m = SimpleNamespace(
            is_decoding=False, block_offsets=bo, q_seqlens=q_t, kv_seqlens=kv_t,
            cu_seqlens_q=cu_q, cu_seqlens_k=None,
        )
        step_ctx = SimpleNamespace(
            is_decoding=False,
            cache_config=SimpleNamespace(block_size=64, num_gpu_blocks=4),
            max_kv_seqlen=kv_len, max_q_seqlen=q_len, sum_kv_seqlen=kv_len,
        )
        return V41AttentionMetadata.from_step_context(
            attn_m, step_ctx, window_size=128, slot=slot, ring_storage_capacity=144
        )

    def _ref_flash_mla(q_flat, flat_kv, topk_indices, *, sm_scale, attn_sink, topk_length):
        captured_flat.append(flat_kv.clone())
        # Compute exact FP32 attention over selected flat_kv rows for the last query token.
        idx = topk_indices[-1, 0, :int(topk_length[-1].item())].long()
        keys = flat_kv[idx, 0].float()
        qf = q_flat[-1].float()
        logits = (qf @ keys.T) * sm_scale
        probs = torch.cat([logits, attn_sink.unsqueeze(-1)], dim=-1).softmax(dim=-1)[:, :-1]
        out = torch.zeros_like(q_flat)
        out[-1] = (probs @ keys).to(q_flat.dtype)
        return (out, None)

    runner = V41AttentionRunner(compress_ratio=0, deterministic=not via_env)
    runner.flash_mla = SimpleNamespace(flash_mla_sparse_fwd=_ref_flash_mla)

    # Unchunked 129
    ring_unchunked = torch.zeros((1, 144, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)
    out_unchunked = runner(q_all, kv_all, sink, _make_meta(129, 129), ring_unchunked, None, slot)

    # Chunked 128 + 1
    ring_chunked = torch.zeros((1, 144, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)
    runner(q_all[:, :128], kv_all[:128], sink, _make_meta(128, 128), ring_chunked, None, slot)
    out_chunked = runner(q_all[:, 128:], kv_all[128:], sink, _make_meta(1, 129), ring_chunked, None, slot)

    # Both the 128 SWA KV rows visible to token 128 and the output must be bit-identical!
    assert torch.equal(captured_flat[0][1:129], captured_flat[2][1:129])
    assert torch.equal(out_unchunked[:, -1], out_chunked[:, -1])
    # Verify payload (NoPE FP8), RoPE (BF16), and scale (UE8M0) regions separately via _split_pack_window_views.
    u_nope, u_rope, u_scale, _ = _split_pack_window_views(
        ring_unchunked, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES
    )
    c_nope, c_rope, c_scale, _ = _split_pack_window_views(
        ring_chunked, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES
    )
    assert torch.equal(u_nope.view(torch.uint8)[:, 1:129], c_nope.view(torch.uint8)[:, 1:129])
    assert torch.equal(u_rope.view(torch.uint16)[:, 1:129], c_rope.view(torch.uint16)[:, 1:129])
    assert torch.equal(u_scale[:, 1:129], c_scale[:, 1:129])


@cuda
def test_force_exact_swa_metadata_controls_paged_prefill_and_swa_fp8(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner

    monkeypatch.delenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_RATIO', raising=False)

    device = torch.device('cuda')
    runner = V41AttentionRunner(compress_ratio=1, deterministic=False)
    q_3d = torch.empty((1, 8, 512), dtype=torch.bfloat16, device=device)
    index_out = SimpleNamespace()

    base_meta = V41AttentionMetadata(
        is_decoding=False,
        block_offsets=torch.zeros((1, 64), dtype=torch.int32, device=device),
        kv_seqlens=torch.tensor([4096], dtype=torch.int32, device=device),
        q_seqlens=torch.tensor([1], dtype=torch.int32, device=device),
        max_kv_seqlen=4096,
        max_q_seqlen=1,
        block_size=64,
        sum_kv_seqlen=4096,
        sum_q_seqlen=1,
        start_pos=torch.tensor([4095], dtype=torch.long, device=device),
        force_exact_swa=False,
    )
    assert base_meta.force_exact_swa is False
    assert runner._should_use_paged_prefill(base_meta, q_3d, index_out) is True
    assert runner._deterministic_swa_fp8_enabled(base_meta) is False

    # force_exact_swa=True disables paged prefill and enables FP8 SWA even when deterministic=False.
    exact_meta = V41AttentionMetadata(
        is_decoding=False,
        block_offsets=base_meta.block_offsets,
        kv_seqlens=base_meta.kv_seqlens,
        q_seqlens=base_meta.q_seqlens,
        max_kv_seqlen=4096,
        max_q_seqlen=1,
        block_size=64,
        sum_kv_seqlen=4096,
        sum_q_seqlen=1,
        start_pos=base_meta.start_pos,
        force_exact_swa=True,
    )
    assert runner._should_use_paged_prefill(exact_meta, q_3d, index_out) is False
    assert runner._deterministic_swa_fp8_enabled(exact_meta) is True

    # Replay metadata built from exact_meta preserves force_exact_swa=True.
    replay_meta = V41AttentionMetadata.build_replay(
        exact_meta,
        kept_q_seqlens=torch.tensor([1], dtype=torch.int32, device=device),
        kv_floor=torch.tensor([4000], dtype=torch.long, device=device),
        slot=torch.tensor([0], dtype=torch.long, device=device),
        window_size=128,
        max_q_seqlen=1,
        sum_q_seqlen=1,
    )
    assert replay_meta.force_exact_swa is True
    assert runner._should_use_paged_prefill(replay_meta, q_3d, index_out) is False
    assert runner._deterministic_swa_fp8_enabled(replay_meta) is True

    # Exact/deterministic requirements take precedence over LMDEPLOY_V41_DETERMINISTIC_SWA_FP8=0,
    # while non-exact prefill still respects the env toggle.
    monkeypatch.setenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '0')
    assert runner._deterministic_swa_fp8_enabled(exact_meta) is True
    assert runner._deterministic_swa_fp8_enabled(base_meta) is False
    runner.deterministic = True
    assert runner._deterministic_swa_fp8_enabled(base_meta) is True
    runner.deterministic = False
    monkeypatch.setenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '1')
    assert runner._deterministic_swa_fp8_enabled(base_meta) is True


# ---------------------------------------------------------------------------
# P1-4: FP32 _filter_topp_sorted_/_filter_minp_sorted_, top_k=1 low-temp, FlashInferAllReduce
# ---------------------------------------------------------------------------


def test_filter_topp_and_minp_sorted_use_fp32_precision():
    from lmdeploy.pytorch.engine.logits_process import _filter_minp_sorted_, _filter_topp_sorted_

    # 16384 uniform BF16 logits: BF16 cumsum saturates early (~1/128 error), whereas FP32 keeps half.
    scores = torch.zeros((1, 16384), dtype=torch.bfloat16)
    top_p = torch.tensor([0.5], dtype=torch.float32)
    filtered = _filter_topp_sorted_(scores.clone(), top_p)
    kept = int(torch.isfinite(filtered[0]).sum().item())
    # Exact FP32 exclusive cumsum <= 0.5 keeps indices 0..8192 (8193 tokens).
    assert kept == 8193

    # min_p on BF16 logits where exp(-10) is representable in FP32 (~4.54e-5) without BF16 rounding drift.
    minp_scores = torch.tensor([[0.0, -5.0, -10.0]], dtype=torch.bfloat16)
    ref_probs = minp_scores.float().softmax(-1)
    # Threshold strictly between prob[1] and prob[2].
    thresh = ((ref_probs[0, 1] + ref_probs[0, 2]) / (2.0 * ref_probs[0, 0])).unsqueeze(0)
    out_minp = _filter_minp_sorted_(minp_scores.clone(), thresh)
    assert torch.isfinite(out_minp[0, 0]) and torch.isfinite(out_minp[0, 1]) and torch.isinf(out_minp[0, 2])


def test_logits_processor_protects_topk1_rows_from_low_temp_saturation():
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs

    # Pure greedy FP16 with tiny temperature: dividing in FP16 turns both 10.0 and 11.0 into +inf!
    fp16_logits = torch.tensor([[10.0, 11.0, 9.0]], dtype=torch.float16)
    greedy_inputs = SamplingInputs(
        temperature=torch.tensor([1e-5], dtype=torch.float32),
        max_top_k=1,
        has_greedy=True,
        max_num_logprobs=-1,
        batch_size=1,
    )
    proc = FusedLogitsProcessor(greedy_inputs)
    out_scores, _ = asyncio.run(proc(fp16_logits.clone()))
    assert proc.sampling(out_scores).item() == 1
    assert torch.isfinite(out_scores).all()

    # Pure greedy BF16 with extreme low temperature (1e-38 overflows BF16 division to +inf).
    bf16_logits = torch.tensor([[10.0, 10.0625, 9.0]], dtype=torch.bfloat16)
    bf16_inputs = SamplingInputs(
        temperature=torch.tensor([1e-38], dtype=torch.float32),
        max_top_k=1,
        has_greedy=True,
        max_num_logprobs=-1,
        batch_size=1,
    )
    proc_bf16 = FusedLogitsProcessor(bf16_inputs)
    out_bf16, _ = asyncio.run(proc_bf16(bf16_logits.clone()))
    assert proc_bf16.sampling(out_bf16).item() == 1

    # Mixed batch: row 0 greedy (top_k=1, tiny temp), row 1 stochastic (top_k=3, temp=0.5).
    mixed_logits = torch.tensor([[10.0, 11.0, 9.0], [2.0, 4.0, 1.0]], dtype=torch.float16)
    mixed_inputs = SamplingInputs(
        temperature=torch.tensor([1e-5, 0.5], dtype=torch.float32),
        top_k=torch.tensor([1, 3], dtype=torch.long),
        max_top_k=3,
        has_greedy=True,
        max_num_logprobs=-1,
        batch_size=2,
    )
    proc_mixed = FusedLogitsProcessor(mixed_inputs)
    out_mixed, _ = asyncio.run(proc_mixed(mixed_logits.clone()))
    assert out_mixed[0].argmax().item() == 1
    torch.testing.assert_close(out_mixed[0], mixed_logits[0].float())
    torch.testing.assert_close(out_mixed[1], mixed_logits[1].float() / 0.5)


def test_flashinfer_allreduce_fp32_acc_and_graph_capture_guard(monkeypatch):
    import sys

    from lmdeploy.pytorch.backends.cuda.comm import flashinfer_allreduce as module

    monkeypatch.setattr(module.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(module.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    calls = []

    def _ar_with_fp32(input, workspace, pattern, output=None, fp32_acc=False, **kwargs):
        calls.append({'pattern': pattern, 'fp32_acc': fp32_acc, **kwargs})
        return output if output is not None else input

    def _ar_without_fp32(input, workspace, pattern, output=None, **kwargs):
        calls.append({'pattern': pattern, 'has_fp32_kw': 'fp32_acc' in kwargs})
        return output if output is not None else input

    patterns = SimpleNamespace(kAllReduce=0, kARResidualRMSNorm=1)
    fake_cudart = SimpleNamespace(cudaSetDevice=lambda dev: None)
    fake_ws = Mock()
    create_ws = Mock(return_value=fake_ws)

    # 1. Signature with fp32_acc passes fp32_acc=True in both all_reduce_ and fused_all_reduce_residual_rms_norm.
    fake_comm = SimpleNamespace(
        allreduce_fusion=_ar_with_fp32,
        create_allreduce_fusion_workspace=create_ws,
        AllReduceFusionPattern=patterns,
    )
    fake_pkg = SimpleNamespace(comm=fake_comm)
    monkeypatch.setitem(sys.modules, 'flashinfer', fake_pkg)
    monkeypatch.setitem(sys.modules, 'flashinfer.comm', fake_comm)
    monkeypatch.setitem(sys.modules, 'flashinfer.comm.cuda_ipc', SimpleNamespace(cudart=fake_cudart))

    provider = module.FlashInferAllReduce('group')
    assert provider._initialize() is True
    assert provider._supports_fp32_acc is True

    # Graph capture before workspace creation must return None / False without allocating or disabling!
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    x = torch.ones(4, 128, dtype=torch.bfloat16)
    assert provider.all_reduce_(x) is False
    create_ws.assert_not_called()
    assert not provider._disabled

    # Outside capture: allocates workspace and passes fp32_acc=True for both paths.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    assert provider.all_reduce_(x) is True
    assert calls[-1]['fp32_acc'] is True
    res = torch.ones_like(x)
    w = torch.ones(128, dtype=torch.bfloat16)
    fused = provider.fused_all_reduce_residual_rms_norm(x, res, w, 1e-6)
    assert fused is not None
    assert calls[-1]['fp32_acc'] is True

    # Once workspace exists, graph capture still reuses it.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert provider.all_reduce_(x) is True
    create_ws.assert_called_once()

    # 2. Signature without fp32_acc omits fp32_acc.
    fake_comm_old = SimpleNamespace(
        allreduce_fusion=_ar_without_fp32,
        create_allreduce_fusion_workspace=Mock(return_value=Mock()),
        AllReduceFusionPattern=patterns,
    )
    fake_pkg.comm = fake_comm_old
    monkeypatch.setitem(sys.modules, 'flashinfer.comm', fake_comm_old)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    provider_old = module.FlashInferAllReduce('group')
    assert provider_old._initialize() is True
    assert provider_old._supports_fp32_acc is False
    assert provider_old.all_reduce_(x) is True
    assert calls[-1]['has_fp32_kw'] is False


# ---------------------------------------------------------------------------
# P1-9: Cross-Backend & Dtype Regressions
# ---------------------------------------------------------------------------


def test_ascend_hc_prepost_implements_split_sinkhorn_and_matches_default():
    from lmdeploy.pytorch.backends.ascend.hc_prepost import AscendHCPrePostImpl
    from lmdeploy.pytorch.backends.default.hc_prepost import DefaultHCPrePostImpl

    ascend = AscendHCPrePostImpl(4, 20, 1e-6)
    default = DefaultHCPrePostImpl(4, 20, 1e-6)

    torch.manual_seed(7)
    x = torch.randn(2, 3, 4, 16, dtype=torch.bfloat16)
    mixes = torch.randn(2, 3, 24, dtype=torch.bfloat16)
    scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32)
    base = torch.randn(24, dtype=torch.float32)

    a_pre, a_post, a_comb = ascend.split_sinkhorn(mixes, scale, base)
    d_pre, d_post, d_comb = default.split_sinkhorn(mixes, scale, base)
    torch.testing.assert_close(a_pre, d_pre)
    torch.testing.assert_close(a_post, d_post)
    torch.testing.assert_close(a_comb, d_comb)

    ay, apost, acomb = ascend.pre(x, mixes, scale, base, torch.bfloat16)
    dy, dpost, dcomb = default.pre(x, mixes, scale, base, torch.bfloat16)
    torch.testing.assert_close(ay, dy)
    torch.testing.assert_close(apost, dpost)
    torch.testing.assert_close(acomb, dcomb)


def test_dist_config_enable_deterministic_and_ray_executor_passes_model_config():
    import inspect

    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.backends.cuda.comm.policy import (
        get_cuda_communication_policy,
        requires_cuda_peer_visibility,
    )
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.engine.executor import ray_executor

    eng_cfg = PytorchEngineConfig(tp=8, enable_deterministic=True)
    dist_cfg = DistConfig.from_engine_config(eng_cfg)
    assert dist_cfg.enable_deterministic is True
    dist_cfg._v41_auto_flashinfer_allreduce = True
    assert get_cuda_communication_policy(dist_cfg, 'tp') is None

    v41_cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type='deepseek_v41'))
    dp8_det = DistConfig(tp=1, dp=8, ep=8, enable_deterministic=True)
    assert requires_cuda_peer_visibility(dp8_det, 'default', model_config=v41_cfg) is True  # auto Engram still allowed
    assert get_cuda_communication_policy(dp8_det, 'tp') is None

    src = inspect.getsource(ray_executor.RayExecutor.__init__)
    assert 'model_config=self.model_config' in src


def test_blocked_fp8_decode_ue8m0_uint8_and_missing_e8m0_dtype(monkeypatch):
    from lmdeploy.pytorch.nn.linear import blocked_fp8 as bfp8

    # Boundary UE8M0 codes: 0 -> 2^-127 (fp32 subnormal 0x00400000), 122 -> 2^-5, 127 -> 1.0, 255 -> NaN.
    edge_codes = torch.tensor([0, 122, 127, 255], dtype=torch.uint8)
    edge_decoded = bfp8._decode_scale_to_fp32(edge_codes, 'ue8m0')
    assert edge_decoded.dtype == torch.float32
    assert edge_decoded[0].item() == 2.0**-127
    assert int(edge_decoded[0].view(torch.int32).item()) == 0x00400000
    assert edge_decoded[1].item() == 0.03125
    assert edge_decoded[2].item() == 1.0
    assert torch.isnan(edge_decoded[3]) and not torch.isinf(edge_decoded[3])
    e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
    if e8m0_dtype is not None:
        native_decoded = bfp8._decode_scale_to_fp32(edge_codes.view(e8m0_dtype), 'ue8m0')
        torch.testing.assert_close(edge_decoded, native_decoded, rtol=0, atol=0, equal_nan=True)

    # UE8M0 code 122 = 2^(122-127) = 2^-5 = 0.03125 (NOT 122.0!).
    u8_scale = torch.full((2, 2), 122, dtype=torch.uint8)
    decoded = bfp8._decode_scale_to_fp32(u8_scale, 'ue8m0')
    torch.testing.assert_close(decoded, torch.full((2, 2), 0.03125, dtype=torch.float32))

    # Works identically (including boundary codes 0 and 255) even when torch.float8_e8m0fnu is absent.
    monkeypatch.delattr(torch, 'float8_e8m0fnu', raising=False)
    decoded_no_attr = bfp8._decode_scale_to_fp32(u8_scale, 'ue8m0')
    torch.testing.assert_close(decoded_no_attr, torch.full((2, 2), 0.03125, dtype=torch.float32))
    edge_no_attr = bfp8._decode_scale_to_fp32(edge_codes, 'ue8m0')
    assert edge_no_attr[0].item() == 2.0**-127
    assert edge_no_attr[1].item() == 0.03125
    assert edge_no_attr[2].item() == 1.0
    assert torch.isnan(edge_no_attr[3])

    # Exercise BlockedF8Linear, MergedBlockedF8Linear, and QKVBlockedF8Linear weight_loader directly.
    lin = bfp8.BlockedF8Linear.__new__(bfp8.BlockedF8Linear)
    lin.fp8_dtype = torch.float8_e4m3fn
    lin.scale_fmt = 'ue8m0'
    lin.is_tp = False
    param = torch.nn.Parameter(torch.empty((2, 2), dtype=torch.float32), requires_grad=False)
    lin.weight_loader(param, u8_scale)
    torch.testing.assert_close(param.data, torch.full((2, 2), 0.03125, dtype=torch.float32))

    merged = bfp8.MergedBlockedF8Linear.__new__(bfp8.MergedBlockedF8Linear)
    merged.fp8_dtype = torch.float8_e4m3fn
    merged.scale_fmt = 'ue8m0'
    merged.block_size = 128
    merged.all_out_features = [128, 128]
    merged.split_section = [128, 128]
    merged.scale_split_section = [1, 1]
    merged.out_names_map = {0: 0, 1: 1}
    merged.replicate = (False, False)
    merged.get_tp_world_rank = lambda: (1, 0)
    m_param = torch.nn.Parameter(torch.empty((2, 2), dtype=torch.float32), requires_grad=False)
    merged.__dict__['weight_scale_inv'] = m_param
    merged.weight_loader(m_param, torch.full((1, 2), 122, dtype=torch.uint8), 0)
    torch.testing.assert_close(m_param.data[0], torch.full((2,), 0.03125, dtype=torch.float32))

    qkv = bfp8.QKVBlockedF8Linear.__new__(bfp8.QKVBlockedF8Linear)
    qkv.fp8_dtype = torch.float8_e4m3fn
    qkv.scale_fmt = 'ue8m0'
    qkv.block_size = 128
    qkv.num_q_heads = 2
    qkv.num_kv_heads = 2
    qkv.head_size = 64
    qkv.head_size_v = 64
    qkv.num_replicate_kv_heads = 1
    qkv.all_out_features = [128, 128, 128]
    qkv.out_names_map = {'q': 0, 'k': 1, 'v': 2}
    qkv.get_tp_world_rank = lambda: (1, 0)
    q_param = torch.nn.Parameter(torch.empty((3, 2), dtype=torch.float32), requires_grad=False)
    q_param._weight_type = 'scales'
    qkv.weight_loader(q_param, torch.full((1, 2), 122, dtype=torch.uint8), 'q')
    torch.testing.assert_close(q_param.data[0], torch.full((2,), 0.03125, dtype=torch.float32))


def test_history_logits_supports_fp32_and_bf16():
    from lmdeploy.pytorch.messages import HistoryLogits

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        src = torch.randn((3, 17), dtype=dtype)
        hist = HistoryLogits()
        hist.set_torch_dtype(dtype)
        hist.append(src.view(torch.int16).numpy())
        got = hist.get_logits()
        assert got.dtype == dtype and got.shape == (3, 17)
        torch.testing.assert_close(got, src)


# ---------------------------------------------------------------------------
# P1-10: _FastCuteLauncher TLS/Device Context & Recipe drop_thinking=False Continuation
# ---------------------------------------------------------------------------


def test_fast_cute_launcher_binds_device_and_uses_thread_local_slots(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import v41_sparse_mla_cute as cute_mod

    if not cute_mod._HAS_CUTE:
        pytest.skip('cutlass.cute not installed')

    entered_devices = []

    @contextmanager
    def _fake_device(dev_idx):
        entered_devices.append(dev_idx)
        yield

    monkeypatch.setattr(torch.cuda, 'device', _fake_device)

    class _FakeArgs(ctypes.Structure):
        _fields_ = [('val', ctypes.c_int32)]

    seen_ptrs = []

    def _fake_capi(packed):
        seen_ptrs.append((threading.get_ident(), packed[0]))

    fake_exe = SimpleNamespace(capi_func=_fake_capi, _has_cuda_result=True, _kernel_ptrs=[1234])
    fake_compiled = SimpleNamespace(to=lambda arg: fake_exe)

    launcher = cute_mod._FastCuteLauncher(fake_compiled, _FakeArgs, device_index=3)
    assert entered_devices == [3]

    barrier = threading.Barrier(2)
    observed = {}

    def _worker(tag: int):
        a = launcher.args
        a.val = tag
        barrier.wait()
        # Other thread writing its own launcher.args must not clobber ours!
        observed[tag] = (a.val, ctypes.addressof(a))
        launcher.call()

    threads = [threading.Thread(target=_worker, args=(i,)) for i in (11, 22)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert observed[11][0] == 11 and observed[22][0] == 22
    assert observed[11][1] != observed[22][1]
    assert len({ptr for _, ptr in seen_ptrs}) == 2


def test_drop_thinking_false_open_reasoning_prefix_matches_recipe_stage(monkeypatch):
    from lmdeploy import deepseek_recipe_adapter as adapter
    from lmdeploy import deepseek_v41_encoding as v41
    from lmdeploy.model import DeepseekV41ChatTemplate

    tmpl = DeepseekV41ChatTemplate()
    user = {'role': 'user', 'content': 'Solve 2+2'}

    # 1. Open reasoning-only assistant prefix with drop_thinking=False must NOT emit </think>.
    for msg in (
        {'role': 'assistant', 'content': None, 'reasoning_content': 'step 1', 'wo_eos': True},
        {'role': 'assistant', 'content': '', 'reasoning': 'step 1', 'prefix': True},
        {'role': 'assistant', 'content': None, 'reasoning_content': 'step 1'},
    ):
        prompt = tmpl.messages2prompt([user, msg], thinking=True, drop_thinking=False)
        assert prompt.endswith('<｜Assistant｜><think>step 1'), repr(prompt)
        assert not prompt.endswith('</think>')

        if adapter.recipe is not None:
            task, continued = adapter.generation_tail([user, msg], {'thinking': True, 'drop_thinking': False})
            stage = adapter.thinking_stage(True, task, continued)
            assert stage == adapter.recipe.ThinkingInitialStage.ReasoningContinuation

    # 2. Completed reasoning-only turn (wo_eos=False) MUST close </think> + EOS.
    closed = tmpl.messages2prompt(
        [user, {'role': 'assistant', 'content': None, 'reasoning_content': 'step 1', 'wo_eos': False}],
        thinking=True,
        drop_thinking=False,
    )
    assert closed.endswith(f'<｜Assistant｜><think>step 1</think>{v41.eos_token}')

    # 3. Prefix with non-empty content MUST close </think> before content.
    with_content = tmpl.messages2prompt(
        [user, {'role': 'assistant', 'content': '4', 'reasoning_content': 'step 1', 'wo_eos': True}],
        thinking=True,
        drop_thinking=False,
    )
    assert with_content.endswith('<｜Assistant｜><think>step 1</think>4')

    # 4. Prefix with tool_calls MUST close </think> before tool calls.
    with_tools = tmpl.messages2prompt(
        [
            user,
            {
                'role': 'assistant',
                'content': None,
                'reasoning_content': 'step 1',
                'tool_calls': [{'type': 'function', 'function': {'name': 'calc', 'arguments': '{}'}}],
                'wo_eos': True,
            },
        ],
        thinking=True,
        drop_thinking=False,
    )
    assert '<think>step 1</think>\n\n<｜DSML｜ calls>' in with_tools


# ---------------------------------------------------------------------------
# P2-2 & P2-3: Batched pack_wo_a_mxfp8, DefaultOpsBackend, V41AttentionBuildSpec, v4_fp4 warning
# ---------------------------------------------------------------------------


def test_pack_wo_a_mxfp8_batched_matches_per_group():
    from lmdeploy.pytorch.kernels.cuda.v41_mxfp8_gemv import pack_mxfp8_weight, pack_wo_a_mxfp8

    torch.manual_seed(0)
    w = torch.randn((4, 64, 128), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    codes = torch.randint(120, 130, (4, 2, 4), dtype=torch.uint8)
    batched = pack_wo_a_mxfp8(w, codes)
    assert batched is not None
    pw, ps = batched
    for gi in range(4):
        ref_w, ref_s = pack_mxfp8_weight(w[gi], codes[gi])
        assert torch.equal(pw[gi], ref_w)
        assert torch.equal(ps[gi], ref_s)

    # Row-expanded scales [G, R, K//32] also work and reject mismatched rows.
    expanded = codes.repeat_interleave(32, dim=1)
    batched_exp = pack_wo_a_mxfp8(w, expanded)
    assert batched_exp is not None
    assert torch.equal(batched_exp[1], ps)
    bad_exp = expanded.clone()
    bad_exp[2, 1, 0] ^= 1
    assert pack_wo_a_mxfp8(w, bad_exp) is None


def test_default_v41_attention_decode_none_cu_q_and_index_out_none():
    from lmdeploy.pytorch.backends.attention import V41AttentionBuildSpec, V41AttentionMetadata
    from lmdeploy.pytorch.backends.cuda.op_backend import CudaOpsBackend
    from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend

    # Verify enable_deterministic propagates through both DefaultOpsBackend and CudaOpsBackend.
    spec = V41AttentionBuildSpec(head_dim=4, scale=1.0, window_size=2, compress_ratio=1, deterministic=False)
    det_default = DefaultOpsBackend.build_op(spec, enable_deterministic=True)
    det_cuda = CudaOpsBackend.build_op(spec, enable_deterministic=True)
    assert det_default.deterministic is True
    assert det_cuda.deterministic is True

    # Decode with cu_q_seqlens=None and index_out=None must read historical compressed KV!
    impl = DefaultOpsBackend.build_op(V41AttentionBuildSpec(head_dim=4, scale=1.0, window_size=1, compress_ratio=1))
    ring = torch.zeros((1, 2, 4), dtype=torch.float32)
    comp = torch.zeros((1, 4, 4), dtype=torch.float32)
    comp[0, 0] = torch.tensor([0.0, 10.0, 0.0, 0.0])  # strong historical compressed key
    comp[0, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0])
    meta = V41AttentionMetadata(
        is_decoding=True,
        cu_q_seqlens=None,
        q_seqlens=None,
        kv_seqlens=torch.tensor([2]),
        block_offsets=torch.tensor([[0]]),
        block_size=4,
    )
    q = torch.tensor([[[[0.0, 10.0, 0.0, 0.0]]]])
    kv = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    sink = torch.tensor([-100.0])
    out = impl(q, kv, sink, meta, ring, comp, torch.tensor([0]), index_out=None)
    # Historical compressed key [0, 10, 0, 0] dominates softmax -> output dim 1 is ~10.0!
    assert out[0, 0, 0, 1].item() > 9.5


def test_default_v41_compressor_per_block_amax_quantization():
    from lmdeploy.pytorch.backends.compressor import V41CompressorBuildSpec
    from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend

    comp = DefaultOpsBackend.build_op(V41CompressorBuildSpec(1, 128))
    # Block 0 has magnitude ~1.0, Block 1 has magnitude ~100.0.
    row_vec = torch.cat([torch.ones(64), torch.full((64,), 100.0)]).unsqueeze(0)
    kv_cache = torch.zeros((1, 2, 128), dtype=torch.float32)
    kv_scale_cache = torch.zeros((1, 2, 2), dtype=torch.float32)
    comp.fill_compressed_kv(
        row_vec,
        kv_cache,
        cu_q_seqlens=torch.tensor([0, 1]),
        kv_seqlens=torch.tensor([1]),
        block_offsets=torch.tensor([[0]]),
        compress_ratio=1,
        block_size=2,
        max_seqlen_q=1,
        kv_scale_cache=kv_scale_cache,
    )
    # Each 64-dim block must get its own distinct scale (block 1 scale >> block 0 scale).
    s0, s1 = kv_scale_cache[0, 0, 0].item(), kv_scale_cache[0, 0, 1].item()
    assert s1 > s0 * 32.0
    deq0 = kv_cache[0, 0, :64] * s0
    deq1 = kv_cache[0, 0, 64:] * s1
    torch.testing.assert_close(deq0, torch.ones(64))
    torch.testing.assert_close(deq1, torch.full((64,), 100.0))


def test_v4_fp4_warns_when_explicit_moe_backend_incompatible(monkeypatch, caplog):
    from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.nn.moe import v4_fp4

    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'mega_moe')
    monkeypatch.setattr(v4_fp4, 'get_backend', lambda: DefaultOpsBackend)
    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda *a, **kw: (1, 0))
    monkeypatch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (1, 0))
    fake_dist_ctx = SimpleNamespace(
        dist_config=DistConfig(tp=1, ep=1, dp=1),
        moe_tp_group=SimpleNamespace(gpu_group=None),
        ep_gpu_group=None,
    )
    monkeypatch.setattr(v4_fp4, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: fake_dist_ctx))
    monkeypatch.setattr(
        v4_fp4,
        'get_build_model_context',
        lambda: SimpleNamespace(
            enable_deterministic=False,
            deep_ep_max_tokens_per_rank=128,
            max_prefill_token_num=128,
        ),
    )

    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        with pytest.raises(RuntimeError):
            # DefaultOpsBackend doesn't implement FusedMoEV4FP4BuildSpec, but warning fires before fallback!
            v4_fp4.FusedMoEV4FP4(
                top_k=2,
                num_experts=8,
                hidden_dim=128,
                ffn_dim=128,
                enable_v41_mxfp4=True,
                device='cpu',
            )
    assert any("LMDEPLOY_V41_MOE_BACKEND='mega_moe' is incompatible with ep_size=1" in rec.message
               for rec in caplog.records)
