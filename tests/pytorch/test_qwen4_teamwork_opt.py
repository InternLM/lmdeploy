"""Unit and SM90 parity tests for Qwen4 H200 optimization invariants and Opus P0/P1 hardening."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.messages import GenerationConfig
from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
from lmdeploy.pytorch.block import LogicalTokenBlocks
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.kernels.cuda import qwen4_fast_topk, qwen4_gated_delta, qwen4_nvfp4_reader
from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import (
    _fill_decode_coordinates,
    expand_qsa_selection,
    store_qsa_nvfp4,
)
from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear, small_m_bf16_linear_argmax
from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import sparse_index_topk
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.models.qwen4 import (
    Qwen4MoeForConditionalGeneration,
    _pad_decode_graph_buffers_kernel,
)
from lmdeploy.pytorch.models.qwen4_hc import _has_no_global_hooks, _is_unhooked_module
from lmdeploy.pytorch.paging import Scheduler
from lmdeploy.pytorch.paging.block_trie import BlockTrie
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest
from lmdeploy.serve.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)
from lmdeploy.serve.parsers.reasoning_parser import ReasoningParser
from lmdeploy.serve.parsers.response_parser import BaseResponseParser
from lmdeploy.tokenizer import DetokenizeState, Tokenizer

_IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
_SM90_SKIP = pytest.mark.skipif(not _IS_SM90, reason='Requires SM90 GPU')
_QWEN4_TOK_CANDIDATES = (
    '/mnt/shared-storage-user/gpfs2-shared-public/huggingface/hub/'
    'models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c',
    '/checkpoints/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c',
)






def test_deferred_step_meta_is_qwen4_opt_in():
    assert getattr(Qwen4MoeForConditionalGeneration, 'supports_deferred_step_meta', False) is True
    dummy_other = SimpleNamespace()
    dummy_qwen4 = SimpleNamespace(supports_deferred_step_meta=True)
    runner_other = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner_other.model = dummy_other
    runner_qwen4 = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner_qwen4.model = dummy_qwen4
    assert runner_other.supports_deferred_step_meta is False
    assert runner_qwen4.supports_deferred_step_meta is True


def test_triton_decode_padding_kernels_do_not_specialize_batch_dims():
    pad_consts = {p.name for p in _pad_decode_graph_buffers_kernel.params if p.is_constexpr}
    coord_consts = {p.name for p in _fill_decode_coordinates.params if p.is_constexpr}
    assert 'real_batch' not in pad_consts
    assert 'max_batches' not in pad_consts
    assert 'BLOCK' in pad_consts
    assert 'REAL_BATCH' not in coord_consts
    assert 'OUT_BATCH' not in coord_consts
    assert {'PAGE_SIZE', 'RATIO', 'BLOCK'} <= coord_consts












def test_hook_helpers_detect_hooks_and_overrides():
    mod = nn.Linear(4, 4, bias=False)
    assert _has_no_global_hooks()
    assert _is_unhooked_module(mod, nn.Linear)
    handle = mod.register_forward_hook(lambda *args: None)
    assert not _is_unhooked_module(mod, nn.Linear)
    handle.remove()
    assert _is_unhooked_module(mod, nn.Linear)
    mod.forward = lambda x: x
    assert not _is_unhooked_module(mod, nn.Linear)




@_SM90_SKIP
def test_prefill_qkv_cuda_vs_triton_parity():
    torch.manual_seed(0)
    device = 'cuda'
    key_heads, value_heads = 16, 32
    channels = (2 * key_heads + value_heads) * 128
    for seq_lens in ([32], [1, 3, 61], [17, 48, 65]):
        rows = sum(seq_lens)
        x = torch.randn((rows, channels), device=device, dtype=torch.bfloat16)
        w = torch.randn((channels, 4), device=device, dtype=torch.bfloat16)
        conv = torch.randn((8, channels, 3), device=device, dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, *np.cumsum(seq_lens).tolist()], device=device, dtype=torch.int64)
        seq_idx = torch.repeat_interleave(
            torch.arange(len(seq_lens), device=device, dtype=torch.int32),
            torch.tensor(seq_lens, device=device, dtype=torch.int32),
        )
        source = torch.arange(len(seq_lens), device=device, dtype=torch.int64)

        with torch.no_grad():
            q_cuda, k_cuda, v_cuda = qwen4_gated_delta.prefill_qkv(
                x, w, conv, cu_seqlens, seq_idx, source, key_heads, value_heads
            )
        q_tri = x.new_empty((rows, key_heads, 128))
        k_tri = torch.empty_like(q_tri)
        v_tri = x.new_empty((rows, value_heads, 128))
        qwen4_gated_delta._prefill_qkv[(rows, 2 * key_heads + value_heads)](
            x, w, conv, cu_seqlens, seq_idx, source, q_tri, k_tri, v_tri,
            x.stride(0), *conv.stride(), conv.shape[0], key_heads, value_heads, num_warps=1,
        )
        torch.testing.assert_close(q_cuda, q_tri, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k_cuda, k_tri, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v_cuda, v_tri, rtol=1e-2, atol=1e-2)


@_SM90_SKIP
def test_prefill_qkv_runtime_compile_fallback(monkeypatch):
    def fail_compile():
        raise RuntimeError('nvcc not found')

    qwen4_gated_delta._get_prefill_qkv_cuda.cache_clear()
    monkeypatch.setattr(qwen4_gated_delta, '_compile_prefill_qkv_cuda', fail_compile)
    try:
        key_heads, value_heads = 16, 32
        channels = (2 * key_heads + value_heads) * 128
        x = torch.randn((32, channels), device='cuda', dtype=torch.bfloat16)
        w = torch.randn((channels, 4), device='cuda', dtype=torch.bfloat16)
        conv = torch.randn((4, channels, 3), device='cuda', dtype=torch.bfloat16)
        cu = torch.tensor([0, 32], device='cuda', dtype=torch.int64)
        seq_idx = torch.zeros(32, device='cuda', dtype=torch.int32)
        source = torch.tensor([1], device='cuda', dtype=torch.int64)
        with torch.no_grad():
            assert not qwen4_gated_delta.prefill_qkv_cuda_supported(
                x, w, conv, cu, seq_idx, source, key_heads, value_heads
            )
            q, k, v = qwen4_gated_delta.prefill_qkv(x, w, conv, cu, seq_idx, source, key_heads, value_heads)
        assert q.shape == (32, key_heads, 128) and k.shape == (32, key_heads, 128) and v.shape == (32, value_heads, 128)
    finally:
        qwen4_gated_delta._get_prefill_qkv_cuda.cache_clear()


@_SM90_SKIP
def test_qwen4_fast_topk_parity_ties_overflow_split_and_stale_flag():
    torch.manual_seed(7)
    device = 'cuda'
    topk = 512

    def _assert_topk_eq(got, ref, visible):
        for r in range(got.size(0)):
            n = min(int(visible[r]), topk)
            assert torch.equal(got[r, :n], ref[r, :n])

    # 1. Single-CTA path: short visible (<= 512), normal, and ties.
    scores_sc = torch.randn((4, 4096), device=device, dtype=torch.float32)
    scores_sc[2, :1200] = 1.5  # > 512 ties
    scores_sc[3, 100:700] = scores_sc[3, 100]  # cutoff ties
    vis_sc = torch.tensor([200, 1500, 3000, 4096], device=device, dtype=torch.int32)
    got_sc = qwen4_fast_topk.qsa_fast_topk(scores_sc, vis_sc, topk)
    ref_sc = sparse_index_topk(scores_sc, vis_sc, vis_sc, topk, deterministic=True)
    _assert_topk_eq(got_sc, ref_sc, vis_sc)

    # 2. Split path (> 16384): trigger tie overflow (> 1024 ties at cutoff), then verify N5 stale flag clear!
    scores_ov = torch.randn((2, 20480), device=device, dtype=torch.float32)
    scores_ov[:, :3000] = 2.0  # > 1024 ties -> overflow radix fallback
    vis_ov = torch.tensor([20000, 18000], device=device, dtype=torch.int32)
    got_ov = qwen4_fast_topk.qsa_fast_topk(scores_ov, vis_ov, topk)
    ref_ov = sparse_index_topk(scores_ov, vis_ov, vis_ov, topk, deterministic=True)
    _assert_topk_eq(got_ov, ref_ov, vis_ov)

    # Immediately reuse the same stream scratch with non-overflow & <= 512 rows (catches stale g_match[3]).
    scores_after = torch.randn((2, 20480), device=device, dtype=torch.float32)
    vis_after = torch.tensor([19000, 300], device=device, dtype=torch.int32)
    got_after = qwen4_fast_topk.qsa_fast_topk(scores_after, vis_after, topk)
    ref_after = sparse_index_topk(scores_after, vis_after, vis_after, topk, deterministic=True)
    _assert_topk_eq(got_after, ref_after, vis_after)

    # 3. Fused topk + expand parity vs expand_qsa_selection.
    pos = torch.tensor([19000 * 4 + 2, 300 * 4 + 1], device=device, dtype=torch.int32)
    got_exp = qwen4_fast_topk.qsa_fast_topk_and_expand(scores_after, vis_after, pos, topk, ratio=4, width=2051)
    ref_exp = expand_qsa_selection(pos, ref_after, topk, 4, 2051)
    for r in range(2):
        cnt = int(ref_exp[r, -1])
        assert int(got_exp[r, -1]) == cnt
        assert torch.equal(got_exp[r, :cnt], ref_exp[r, :cnt])


@_SM90_SKIP
def test_qwen4_fast_topk_runtime_compile_fallback(monkeypatch):
    qwen4_fast_topk._get_fast_topk_mod.cache_clear()
    monkeypatch.setattr(qwen4_fast_topk, '_compile_fast_topk', lambda: (_ for _ in ()).throw(RuntimeError('no nvcc')))
    try:
        scores = torch.randn((2, 1024), device='cuda', dtype=torch.float32)
        assert not qwen4_fast_topk.qsa_fast_topk_supported(scores, 512)
    finally:
        qwen4_fast_topk._get_fast_topk_mod.cache_clear()


@_SM90_SKIP
def test_nvfp4_pair_prefill_vs_flashinfer_reference():
    from flashinfer.sparse import qsa_sparse_paged_attention

    torch.manual_seed(11)
    device = 'cuda'
    page_size = 64
    num_blocks = 80
    # Two requests: req0 has pos 0..2053 (crosses 2048 dense->sparse boundary!), req1 has pos 0..17 (odd length).
    len0, len1 = 2054, 18
    rows = len0 + len1
    q = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16)
    k_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.2
    v_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.2

    k_cache = torch.zeros((num_blocks, page_size, 2, 144), device=device, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(2, 40)
    query_starts = torch.tensor([0, len0, rows], device=device, dtype=torch.int32)
    token_to_req = torch.cat([
        torch.zeros(len0, device=device, dtype=torch.int32),
        torch.ones(len1, device=device, dtype=torch.int32),
    ])
    positions = torch.cat([
        torch.arange(len0, device=device, dtype=torch.int32),
        torch.arange(len1, device=device, dtype=torch.int32),
    ])
    slots = block_table[token_to_req, positions // page_size] * page_size + positions % page_size
    store_qsa_nvfp4(k_cache, slots, k_raw)
    store_qsa_nvfp4(v_cache, slots, v_raw)

    # Deterministic group selection for sparse rows (pos >= 2048).
    groups = torch.arange(512, device=device, dtype=torch.int32).unsqueeze(0).expand(rows, 512).contiguous()

    out_cand = torch.empty_like(q)
    assert qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill_supported(
        q, k_cache, v_cache, gate, out_cand, block_table, token_to_req, 512, 4
    )
    qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill(
        q, k_cache, v_cache, query_starts, positions, groups, block_table, token_to_req, gate, out_cand, 0, rows, 512, 4
    )

    k_data, k_sf = k_cache.split((128, 16), dim=-1)
    v_data, v_sf = v_cache.split((128, 16), dim=-1)
    indices = expand_qsa_selection(positions, groups, 512, 4, 2051)
    out_ref = torch.empty_like(q)
    qsa_sparse_paged_attention(
        q, k_data, v_data, indices, block_table, token_to_req, True, out_ref, 1.0, 1.0,
        output_gate=gate, k_sf=k_sf.view(torch.float8_e4m3fn), v_sf=v_sf.view(torch.float8_e4m3fn), backend='default',
    )
    torch.testing.assert_close(out_cand, out_ref, rtol=2e-2, atol=2e-2)


@_SM90_SKIP
def test_nvfp4_decode_direct_vs_flashinfer_reference():
    from flashinfer.sparse import qsa_sparse_paged_attention

    torch.manual_seed(13)
    device = 'cuda'
    page_size = 64
    num_blocks = 80
    # Mix a long-KV decode row (pos >= 2048, multi-split MergeKernel) and a short-KV row.
    kv_lens = [2100, 128]
    rows = len(kv_lens)
    q = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((num_blocks, page_size, 2, 144), device=device, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(2, 40)

    for req_id, kv_len in enumerate(kv_lens):
        pos = torch.arange(kv_len, device=device, dtype=torch.int32)
        slots = block_table[req_id, pos // page_size] * page_size + pos % page_size
        store_qsa_nvfp4(k_cache, slots, torch.randn((kv_len, 2, 256), device=device, dtype=torch.bfloat16) * 0.2)
        store_qsa_nvfp4(v_cache, slots, torch.randn((kv_len, 2, 256), device=device, dtype=torch.bfloat16) * 0.2)

    positions = torch.tensor([kv_len - 1 for kv_len in kv_lens], device=device, dtype=torch.int32)
    token_to_req = torch.arange(rows, device=device, dtype=torch.int32)
    groups = torch.arange(512, device=device, dtype=torch.int32).unsqueeze(0).expand(rows, 512).contiguous()

    out_cand = torch.empty_like(q)
    assert qwen4_nvfp4_reader.read_qwen4_nvfp4_direct_supported(
        q, k_cache, v_cache, gate, out_cand, block_table, token_to_req, 512, 4
    )
    qwen4_nvfp4_reader.read_qwen4_nvfp4_decode_direct(
        q, k_cache, v_cache, groups, positions, block_table, token_to_req, gate, out_cand, 2051, 512, 4
    )

    k_data, k_sf = k_cache.split((128, 16), dim=-1)
    v_data, v_sf = v_cache.split((128, 16), dim=-1)
    indices = expand_qsa_selection(positions, groups, 512, 4, 2051)
    out_ref = torch.empty_like(q)
    qsa_sparse_paged_attention(
        q, k_data, v_data, indices, block_table, token_to_req, False, out_ref, 1.0, 1.0,
        output_gate=gate, k_sf=k_sf.view(torch.float8_e4m3fn), v_sf=v_sf.view(torch.float8_e4m3fn), backend='default',
    )
    torch.testing.assert_close(out_cand, out_ref, rtol=2e-2, atol=2e-2)


@_SM90_SKIP
def test_nvfp4_reader_runtime_compile_fallback(monkeypatch):
    qwen4_nvfp4_reader._get_reader_mod.cache_clear()
    monkeypatch.setattr(
        qwen4_nvfp4_reader, '_compile_reader', lambda: (_ for _ in ()).throw(RuntimeError('header mismatch'))
    )
    try:
        q = torch.empty((4, 16, 256), device='cuda', dtype=torch.bfloat16)
        cache = torch.empty((2, 64, 2, 144), device='cuda', dtype=torch.uint8)
        table = torch.zeros((1, 2), device='cuda', dtype=torch.int32)
        t2r = torch.zeros((4,), device='cuda', dtype=torch.int32)
        gate = torch.empty_like(q)
        out = torch.empty_like(q)
        assert not qwen4_nvfp4_reader.read_qwen4_nvfp4_direct_supported(
            q, cache, cache.clone(), gate, out, table, t2r, 512, 4
        )
        assert not qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill_supported(
            q, cache, cache.clone(), gate, out, table, t2r, 512, 4
        )
    finally:
        qwen4_nvfp4_reader._get_reader_mod.cache_clear()


@_SM90_SKIP
def test_small_m_bf16_linear_argmax_parity_and_ties():
    torch.manual_seed(19)
    device = 'cuda'
    k, n = 2048, 248320
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.05
    # Force exact ties across tile boundaries (tile size BN=128) and within a tile on row 0.
    w[500] = w[12]
    w[130] = w[12]

    for m in (1, 16, 17, 32, 33, 64):
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            got = small_m_bf16_linear_argmax(x, w)
            logits = small_m_bf16_linear(x, w)
            ref = logits.argmax(dim=-1)
        assert got is not None and ref is not None
        assert torch.equal(got, ref)
        if m > 1:
            cublas_logits = F.linear(x[1:], w)
            top2 = cublas_logits.float().topk(2, dim=-1).values
            clear = (top2[:, 0] - top2[:, 1]) > 0.25
            if clear.any():
                assert torch.equal(got[1:][clear], cublas_logits.argmax(dim=-1)[clear])










@_SM90_SKIP
def test_qwen4_moe_grid_swap_multirow_silu_and_shared_combine_parity():
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import (
        _get_sorted_idx_blocks,
        fused_moe_blocked_fp8_compact_kernel_launcher,
        fused_moe_blocked_fp8_ue8m0,
        silu_and_mul,
        silu_and_mul_quant_fp8_ue8m0,
        sum_and_shared_moe_combine,
    )

    torch.manual_seed(23)
    device = 'cuda'

    # 1. Multirow SiLU quant (M >= 4096) vs silu_and_mul + quant_fp8.
    gate_up = torch.randn((4096, 1024), device=device, dtype=torch.bfloat16) * 0.5
    q_fused, s_fused = silu_and_mul_quant_fp8_ue8m0(gate_up, dtype=torch.float8_e4m3fn, ue8m0_min_scale=1e-10)
    act_ref = silu_and_mul(gate_up, precise_silu=True)
    q_ref, s_ref = quant_fp8(
        act_ref, group_size=128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0', ue8m0_min_scale=1e-10
    )
    assert torch.equal(s_fused, s_ref)
    assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))

    # 2. M > 64 sum_and_shared_moe_combine vs FP32 reference.
    for m in (128, 4096):
        down = torch.randn((m, 8, 2048), device=device, dtype=torch.bfloat16) * 0.2
        shared = torch.randn((m, 2048), device=device, dtype=torch.bfloat16) * 0.2
        gate = torch.randn((m, 1), device=device, dtype=torch.bfloat16)
        got = sum_and_shared_moe_combine(down, shared, gate)
        ref = torch.addcmul(down.float().sum(dim=1).bfloat16().float(), shared.float(), gate.float().sigmoid())
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 3. GRID_SWAP (tokens > 768) bit-exactness vs non-swapped launcher.
    tokens = 1024
    hs = torch.randn((tokens, 2048), device=device, dtype=torch.bfloat16) * 0.2
    w13 = (torch.randn((256, 1024, 2048), device=device) * 0.05).to(torch.float8_e4m3fn)
    w2 = (torch.randn((256, 2048, 512), device=device) * 0.05).to(torch.float8_e4m3fn)
    s13 = torch.ones((256, 8, 16), device=device, dtype=torch.float32) * 0.1
    s2 = torch.ones((256, 16, 4), device=device, dtype=torch.float32) * 0.1
    topk_ids = torch.randint(0, 256, (tokens, 8), device=device, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((tokens, 8), device=device, dtype=torch.float32), dim=-1)

    got_routes = fused_moe_blocked_fp8_ue8m0(hs, w13, s13, w2, s2, topk_weights, topk_ids, return_routes=True)
    sorted_idx, _, exp_end, block_end, block_expert_ids, block_offsets = _get_sorted_idx_blocks(
        topk_ids, 256, 256, 0, 64)
    routing = dict(sorted_idx=sorted_idx, exp_end=exp_end, block_end=block_end,
                   block_expert_ids=block_expert_ids, block_offsets=block_offsets)
    a1, a1_scale = quant_fp8(hs, group_size=128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0', ue8m0_min_scale=1e-10)
    gu = hs.new_empty((tokens * 8, 1024))
    fused_moe_blocked_fp8_compact_kernel_launcher(
        a1, a1_scale, w13, s13, gu, **routing, top_k=8, reindex_a=True, reindex_c=False,
        group_scaled_accum=True, block_m=64, block_n=128, num_stages=4, transpose_mma=False,
    )
    a2, a2_scale = silu_and_mul_quant_fp8_ue8m0(gu, dtype=torch.float8_e4m3fn, ue8m0_min_scale=1e-10)
    ref_routes = hs.new_empty((tokens, 8, 2048))
    fused_moe_blocked_fp8_compact_kernel_launcher(
        a2, a2_scale, w2, s2, ref_routes, **routing, reindex_a=False, reindex_c=True,
        group_scaled_accum=True, routed_weights=topk_weights, grid_swap=False,
        block_m=64, block_n=128, num_stages=3, transpose_mma=False,
    )
    assert torch.equal(got_routes.view(torch.uint8), ref_routes.view(torch.uint8))


@_SM90_SKIP
def test_small_m_bf16_linear_all_qwen4_shapes_and_decode_recurrent():
    torch.manual_seed(29)
    device = 'cuda'

    # 1. All Qwen4 small_m_bf16_linear shapes across m values.
    shape_cases = [
        (12352, 2048, (1, 8, 16, 17, 32, 48, 64)),
        (11392, 2048, (1, 8, 16)),
        (2048, 512, (1, 8, 16, 17, 32, 33, 64)),
    ]
    for n, k, ms in shape_cases:
        w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.05
        for m in ms:
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.2
            with torch.no_grad():
                got = small_m_bf16_linear(x, w)
            assert got is not None
            ref = F.linear(x, w)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # Dead 4096x4096 split-K branch must remain absent so o_proj/out_proj keep F.linear bit-exactness.
    with torch.no_grad():
        assert small_m_bf16_linear(
            torch.randn((4, 4096), device=device, dtype=torch.bfloat16),
            torch.randn((4096, 4096), device=device, dtype=torch.bfloat16),
        ) is None

    # 2. GDN decode_recurrent parity across tokens=1..32.
    key_heads, value_heads = 16, 32
    channels = (2 * key_heads + value_heads) * 128
    for tokens in (1, 2, 3, 4, 8, 16, 24, 32):
        x = torch.randn((tokens, channels), device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn((tokens, value_heads), device=device, dtype=torch.bfloat16) * 0.1
        b = torch.randn((tokens, value_heads), device=device, dtype=torch.bfloat16) * 0.1
        a_log = torch.randn((value_heads,), device=device, dtype=torch.float32) * 0.5
        dt_bias = torch.randn((value_heads,), device=device, dtype=torch.float32) * 0.1
        state_batch = torch.randn((tokens + 2, value_heads, 128, 128), device=device, dtype=torch.float32) * 0.1
        state_ref = state_batch.clone()
        source = torch.arange(1, tokens + 1, device=device, dtype=torch.int64)
        dest = source.clone()

        out_batch = qwen4_gated_delta.decode_recurrent(
            x, a, b, a_log, dt_bias, state_batch, source, dest, key_heads, value_heads
        )
        outs_ref = []
        for r in range(tokens):
            outs_ref.append(qwen4_gated_delta.decode_recurrent(
                x[r:r + 1], a[r:r + 1], b[r:r + 1], a_log, dt_bias, state_ref,
                source[r:r + 1], dest[r:r + 1], key_heads, value_heads
            ))
        out_ref = torch.cat(outs_ref, dim=0)
        torch.testing.assert_close(out_batch, out_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(state_batch, state_ref, rtol=0.0, atol=0.0)


@_SM90_SKIP
def test_nvfp4_pair_sparse_random_groups_and_ragged_lengths_vs_flashinfer():
    from flashinfer.sparse import qsa_sparse_paged_attention

    torch.manual_seed(37)
    device = 'cuda'
    page_size = 64
    num_blocks = 120
    # Mix 3 requests crossing pos=2048 with ragged odd/even sparse lengths and distinct per-row groups.
    lens = [2063, 2055, 2102]
    rows = sum(lens)
    q = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16)
    k_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.2
    v_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.2

    k_cache = torch.zeros((num_blocks, page_size, 2, 144), device=device, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(3, 40)
    query_starts = torch.tensor([0, lens[0], lens[0] + lens[1], rows], device=device, dtype=torch.int32)
    token_to_req = torch.cat([
        torch.full((ln,), i, device=device, dtype=torch.int32) for i, ln in enumerate(lens)
    ])
    positions = torch.cat([torch.arange(ln, device=device, dtype=torch.int32) for ln in lens])
    slots = block_table[token_to_req, positions // page_size] * page_size + positions % page_size
    store_qsa_nvfp4(k_cache, slots, k_raw)
    store_qsa_nvfp4(v_cache, slots, v_raw)

    groups = torch.zeros((rows, 512), device=device, dtype=torch.int32)
    for r in range(rows):
        vis = int((positions[r] + 1) // 4)
        if vis >= 512:
            groups[r] = torch.randperm(vis, device=device, dtype=torch.int32)[:512]
        else:
            groups[r] = torch.arange(512, device=device, dtype=torch.int32)

    out_cand = torch.empty_like(q)
    assert qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill_supported(
        q, k_cache, v_cache, gate, out_cand, block_table, token_to_req, 512, 4
    )
    qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill(
        q, k_cache, v_cache, query_starts, positions, groups, block_table, token_to_req, gate, out_cand, 0, rows, 512, 4
    )

    k_data, k_sf = k_cache.split((128, 16), dim=-1)
    v_data, v_sf = v_cache.split((128, 16), dim=-1)
    indices = expand_qsa_selection(positions, groups, 512, 4, 2105)
    out_ref = torch.empty_like(q)
    qsa_sparse_paged_attention(
        q, k_data, v_data, indices, block_table, token_to_req, True, out_ref, 1.0, 1.0,
        output_gate=gate, k_sf=k_sf.view(torch.float8_e4m3fn), v_sf=v_sf.view(torch.float8_e4m3fn), backend='default',
    )
    torch.testing.assert_close(out_cand, out_ref, rtol=2e-2, atol=2e-2)

    # Decode direct reader parity vs FlashInfer across B=8, 16, 32.
    for b in (8, 16, 32):
        qd = torch.randn((b, 16, 256), device=device, dtype=torch.bfloat16) * 0.2
        gd = torch.randn((b, 16, 256), device=device, dtype=torch.bfloat16)
        btd = torch.arange(b * 40, device=device, dtype=torch.int32).view(b, 40) % num_blocks
        t2rd = torch.arange(b, device=device, dtype=torch.int32)
        posd = torch.full((b,), 2099, device=device, dtype=torch.int32)
        grpsd = torch.randint(0, 525, (b, 512), device=device, dtype=torch.int32)
        od = torch.empty_like(qd)
        qwen4_nvfp4_reader.read_qwen4_nvfp4_decode_direct(
            qd, k_cache, v_cache, grpsd, posd, btd, t2rd, gd, od, 2103, 512, 4
        )
        idx_d = expand_qsa_selection(posd, grpsd, 512, 4, 2103)
        ref_d = torch.empty_like(qd)
        qsa_sparse_paged_attention(
            qd, k_data, v_data, idx_d, btd, t2rd, False, ref_d, 1.0, 1.0,
            output_gate=gd, k_sf=k_sf.view(torch.float8_e4m3fn), v_sf=v_sf.view(torch.float8_e4m3fn), backend='default',
        )
        torch.testing.assert_close(od, ref_d, rtol=2e-2, atol=2e-2)


@_SM90_SKIP
def test_qwen4_hc_combine_norm_1cta_strided_z_and_up_gate_mix_parity():
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import try_sigmoid_rms_norm, try_sigmoid_rms_norm_strided_z
    from lmdeploy.pytorch.kernels.cuda.qwen4_hc import (
        _moe_hc_combine_norm_sm90,
        _moe_hc_combine_norm_sm90_1cta,
        try_hc_up_gate_mix_small_m,
    )

    torch.manual_seed(41)
    device = 'cuda'

    # 1. 1-CTA vs 4-CTA MoE HC combine-norm parity.
    tokens = 128
    res = torch.randn((1, tokens, 8192), device=device, dtype=torch.bfloat16) * 0.2
    down = torch.randn((tokens, 8, 2048), device=device, dtype=torch.bfloat16) * 0.2
    shared = torch.randn((tokens, 2048), device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn((tokens, 1), device=device, dtype=torch.bfloat16)
    inj = torch.randn((1, tokens, 4), device=device, dtype=torch.bfloat16)
    wt = torch.randn((8192,), device=device, dtype=torch.bfloat16) * 0.1
    out1, norm1 = torch.empty_like(res), torch.empty_like(res)
    out4, norm4 = torch.empty_like(res), torch.empty_like(res)
    _moe_hc_combine_norm_sm90_1cta[(tokens,)](res, down, shared, gate, inj, wt, out1, norm1, 4, 1, 8, 1e-6, num_warps=4)
    _moe_hc_combine_norm_sm90[(tokens * 4,)](res, down, shared, gate, inj, wt, out4, norm4, 4, 1, 8, 1e-6, num_warps=4)
    assert torch.equal(out1.view(torch.uint8), out4.view(torch.uint8))
    assert torch.equal(norm1.view(torch.uint8), norm4.view(torch.uint8))

    # 2. Strided-z gated RMSNorm parity vs contiguous reshape.
    core = torch.randn((128, 32, 128), device=device, dtype=torch.bfloat16) * 0.2
    z_full = torch.randn((1, 128, 12288), device=device, dtype=torch.bfloat16)
    z_strided = z_full[..., 8192:].unflatten(-1, (32, 128))
    nw = torch.randn((128,), device=device, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        got_z = try_sigmoid_rms_norm_strided_z(core.reshape(-1, 128), nw, z_strided[0], 1e-6, hopper_reference=True)
        ref_z = try_sigmoid_rms_norm(core.reshape(-1, 128), nw, z_strided.reshape(-1, 128).contiguous(), 1e-6,
                                     hopper_reference=True)
    assert got_z is not None and ref_z is not None
    assert torch.equal(got_z.view(torch.uint8), ref_z.view(torch.uint8))

    # 3. HcUpGateMixSmallM parity across row_groups_per_cta regimes (8, 24, 48).
    up_w = torch.randn((8192, 256), device=device, dtype=torch.bfloat16) * 0.05
    for m in (8, 24, 48):
        low = torch.randn((1, m, 256), device=device, dtype=torch.bfloat16) * 0.2
        xn = torch.randn((1, m, 8192), device=device, dtype=torch.bfloat16) * 0.2
        with torch.no_grad():
            got_mix = try_hc_up_gate_mix_small_m(low, xn, up_w, 4)
        assert got_mix is not None
        gates = F.linear(low.float(), up_w.float()).sigmoid().unflatten(-1, (4, 2048))
        ref_mix = (xn.float().unflatten(-1, (4, 2048)) * gates).mean(dim=-2).to(torch.bfloat16)
        torch.testing.assert_close(got_mix, ref_mix, rtol=1e-2, atol=1e-2)




@_SM90_SKIP
def test_small_m_bf16_linear_argmax_with_bad_and_stop_words_parity():
    torch.manual_seed(53)
    device = 'cuda'
    w = torch.randn((65536, 512), device=device, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        for m in (1, 8, 16, 32):
            x = torch.randn((m, 512), device=device, dtype=torch.bfloat16) * 0.2
            logits = F.linear(x, w).float()
            top_ids = torch.topk(logits, 4, dim=-1).indices
            bad_words = top_ids[:, :2].to(torch.long)
            bad_mask = torch.zeros((m, 2), device=device, dtype=torch.bool)
            bad_mask[:, 0] = True
            stop_words = top_ids[:, 2:4].to(torch.long)
            stop_mask = torch.ones((m, 2), device=device, dtype=torch.bool)
            ignore_eos = torch.full((m,), 5, device=device, dtype=torch.long)
            if m >= 2:
                ignore_eos[1] = 0

            got = small_m_bf16_linear_argmax(
                x, w, stop_words=stop_words, stop_mask=stop_mask, num_ignore_eos=ignore_eos,
                bad_words=bad_words, bad_mask=bad_mask,
            )
            assert got is not None
            ref_logits = logits.clone()
            for r in range(m):
                for c in range(2):
                    if bad_mask[r, c]:
                        ref_logits[r, bad_words[r, c]] = float('-inf')
                    if ignore_eos[r] > 0 and stop_mask[r, c]:
                        ref_logits[r, stop_words[r, c]] = float('-inf')
            ref = ref_logits.argmax(dim=-1)
            assert torch.equal(got, ref)


@_SM90_SKIP
def test_nvfp4_pair_sparse_trailing_group_local_dominance_vs_flashinfer():
    from flashinfer.sparse import qsa_sparse_paged_attention

    torch.manual_seed(61)
    device = 'cuda'
    page_size = 64
    num_blocks = 120
    # Exercise len % 4 in (1, 2, 3, 0) with >= 2*sm_count sparse rows so MultiPairSparseG8Kernel runs.
    lens = [2150, 2155, 2157]
    rows = sum(lens)
    q = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16) * 0.1
    gate = torch.randn((rows, 16, 256), device=device, dtype=torch.bfloat16)
    k_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.1
    v_raw = torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.2
    for tail in (
        lens[0] - 2, lens[0] - 1,
        lens[0] + lens[1] - 3, lens[0] + lens[1] - 2, lens[0] + lens[1] - 1,
        rows - 1,
    ):
        q[tail] = 0.35
        k_raw[tail] = 0.35
        v_raw[tail] = 1.5

    k_cache = torch.zeros((num_blocks, page_size, 2, 144), device=device, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(3, 40)
    query_starts = torch.tensor([0, lens[0], lens[0] + lens[1], rows], device=device, dtype=torch.int32)
    token_to_req = torch.cat([
        torch.full((ln,), i, device=device, dtype=torch.int32) for i, ln in enumerate(lens)
    ])
    positions = torch.cat([torch.arange(ln, device=device, dtype=torch.int32) for ln in lens])
    slots = block_table[token_to_req, positions // page_size] * page_size + positions % page_size
    store_qsa_nvfp4(k_cache, slots, k_raw)
    store_qsa_nvfp4(v_cache, slots, v_raw)

    groups = torch.zeros((rows, 512), device=device, dtype=torch.int32)
    for r in range(rows):
        groups[r] = torch.arange(512, device=device, dtype=torch.int32)

    out_cand = torch.empty_like(q)
    qwen4_nvfp4_reader.read_qwen4_nvfp4_pair_prefill(
        q, k_cache, v_cache, query_starts, positions, groups, block_table, token_to_req, gate, out_cand, 0, rows, 512, 4
    )
    k_data, k_sf = k_cache.split((128, 16), dim=-1)
    v_data, v_sf = v_cache.split((128, 16), dim=-1)
    indices = expand_qsa_selection(positions, groups, 512, 4, 2160)
    out_ref = torch.empty_like(q)
    qsa_sparse_paged_attention(
        q, k_data, v_data, indices, block_table, token_to_req, True, out_ref, 1.0, 1.0,
        output_gate=gate, k_sf=k_sf.view(torch.float8_e4m3fn), v_sf=v_sf.view(torch.float8_e4m3fn), backend='default',
    )
    torch.testing.assert_close(out_cand, out_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_fill_qwen4_decode_graph_inputs_fast_vs_slow_parity_and_aux_guard(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.compact_state import SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.compact_state import stage_compact_state_ids
    from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import fill_qsa_decode_coordinates
    from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import (
        fill_graph_common_inputs,
        fill_qwen4_decode_graph_inputs,
    )
    from lmdeploy.pytorch.models import qwen4 as qwen4_mod
    from lmdeploy.pytorch.models.qwen4 import Qwen4MoeForConditionalGeneration, _pad_decode_graph_buffers
    from lmdeploy.pytorch.models.qwen4_attention import Qwen4AttentionMetaBuilder

    torch.manual_seed(73)
    device = 'cuda'
    max_batches = 32
    max_blocks = 16
    page_size = 64
    ratio = 4
    pad_query_len = 1

    def _alloc_buffers(has_vis: bool, bank_width: int = 2, out_width: int = 1):
        input_buffers = dict(
            input_ids=torch.full((1, max_batches), 777, dtype=torch.int64, device=device),
            position_ids=torch.full((1, max_batches), 777, dtype=torch.int64, device=device),
            block_offsets=torch.full((max_batches, max_blocks), 777, dtype=torch.int32, device=device),
            qkv_lens=torch.full((3, max_batches), 777, dtype=torch.int32, device=device),
            cu_seqlens=torch.full((2, max_batches + 1), 777, dtype=torch.int32, device=device),
        )
        input_buffers['q_start_loc'] = input_buffers['qkv_lens'][0]
        input_buffers['q_seqlens'] = input_buffers['qkv_lens'][1]
        input_buffers['kv_seqlens'] = input_buffers['qkv_lens'][2]
        input_buffers['cu_seqlens_q'] = input_buffers['cu_seqlens'][0]
        input_buffers['cu_seqlens_k'] = input_buffers['cu_seqlens'][1]
        ssm_dest = SSMStateMetadata(
            state_ids=torch.full((max_batches, bank_width), 777, dtype=torch.int64, device=device),
            input_state_ids=torch.full((max_batches,), 777, dtype=torch.int64, device=device),
            output_state_ids=torch.full((max_batches, out_width), 777, dtype=torch.int64, device=device),
        )
        qsa_pos = torch.full((max_batches,), 777, dtype=torch.int32, device=device)
        qsa_slots = torch.full((max_batches,), 777, dtype=torch.int32, device=device)
        qsa_vis = torch.full((max_batches,), 777, dtype=torch.int32, device=device) if has_vis else None
        return input_buffers, ssm_dest, qsa_pos, qsa_slots, qsa_vis

    # 1. Exact fast-vs-slow buffer parity across B in {1, 5, 32} and visible_groups on/off.
    for has_vis in (True, False):
        for batch in (1, 5, 32):
            num_blocks = 12 if batch < 32 else max_blocks
            input_ids = torch.randint(10, 50000, (1, batch), dtype=torch.int64, device=device)
            position_ids = torch.randint(1, num_blocks * page_size, (1, batch), dtype=torch.int64, device=device)
            block_offsets = torch.randint(0, 200, (batch, num_blocks), dtype=torch.int32, device=device)
            q_start_loc = torch.arange(batch, dtype=torch.int32, device=device)
            q_seqlens = torch.ones((batch,), dtype=torch.int32, device=device)
            kv_seqlens = torch.randint(1, num_blocks * page_size + 1, (batch,), dtype=torch.int32, device=device)
            ssm_source = SSMStateMetadata(
                state_ids=torch.randint(0, 64, (batch, 2), dtype=torch.int64, device=device),
                input_state_ids=torch.randint(0, 64, (batch,), dtype=torch.int64, device=device),
                output_state_ids=torch.randint(0, 64, (batch, 1), dtype=torch.int64, device=device),
            )

            fast_bufs, fast_ssm, fast_pos, fast_slots, fast_vis = _alloc_buffers(has_vis)
            slow_bufs, slow_ssm, slow_pos, slow_slots, slow_vis = _alloc_buffers(has_vis)

            fill_qwen4_decode_graph_inputs(
                input_ids, position_ids, block_offsets, q_start_loc, q_seqlens, kv_seqlens,
                fast_bufs['input_ids'], fast_bufs['position_ids'], fast_bufs['block_offsets'],
                fast_bufs['qkv_lens'], fast_bufs['cu_seqlens'],
                ssm_source, fast_ssm, fast_pos, fast_slots, fast_vis,
                page_size, ratio, pad_query_len,
            )

            stage_compact_state_ids(ssm_source, slow_ssm)
            fill_graph_common_inputs(
                input_ids, position_ids, block_offsets, q_start_loc, q_seqlens, kv_seqlens,
                slow_bufs['input_ids'], slow_bufs['position_ids'], slow_bufs['block_offsets'],
                slow_bufs['qkv_lens'], slow_bufs['cu_seqlens'], pad_query_len,
            )
            if batch < max_batches:
                _pad_decode_graph_buffers(slow_bufs, batch, max_batches)
            fill_qsa_decode_coordinates(
                slow_bufs['block_offsets'], slow_bufs['qkv_lens'][2],
                slow_pos, slow_slots, page_size, slow_vis, ratio, real_batch=batch,
            )

            assert torch.equal(fast_bufs['input_ids'], slow_bufs['input_ids'])
            assert torch.equal(fast_bufs['position_ids'][:, :batch], slow_bufs['position_ids'][:, :batch])
            assert torch.equal(fast_bufs['block_offsets'], slow_bufs['block_offsets'])
            assert torch.equal(fast_bufs['qkv_lens'], slow_bufs['qkv_lens'])
            assert torch.equal(fast_bufs['cu_seqlens'], slow_bufs['cu_seqlens'])
            assert torch.equal(fast_ssm.state_ids, slow_ssm.state_ids)
            assert torch.equal(fast_ssm.input_state_ids, slow_ssm.input_state_ids)
            assert torch.equal(fast_ssm.output_state_ids, slow_ssm.output_state_ids)
            assert torch.equal(fast_pos, slow_pos)
            assert torch.equal(fast_slots, slow_slots)
            if has_vis:
                assert torch.equal(fast_vis, slow_vis)

    # 2. Out-of-bounds logical_page >= num_blocks must clamp cleanly to slot == -1 without OOB access.
    oob_bufs, oob_ssm, oob_pos, oob_slots, oob_vis = _alloc_buffers(True)
    fill_qwen4_decode_graph_inputs(
        torch.tensor([[42]], dtype=torch.int64, device=device),
        torch.tensor([[128]], dtype=torch.int64, device=device),
        torch.tensor([[3, 7]], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        torch.tensor([3 * page_size + 5], dtype=torch.int32, device=device),
        oob_bufs['input_ids'], oob_bufs['position_ids'], oob_bufs['block_offsets'],
        oob_bufs['qkv_lens'], oob_bufs['cu_seqlens'],
        SSMStateMetadata(
            torch.tensor([[1, 2]], dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([[2]], dtype=torch.int64, device=device),
        ),
        oob_ssm, oob_pos, oob_slots, oob_vis, page_size, ratio, pad_query_len,
    )
    assert int(oob_slots[0].item()) == -1
    assert torch.all(oob_slots[1:] == -1)

    # 3. Auxiliary runtime state (runtime_is_auxiliary=True) must bypass the fast path and call super().
    fast_calls = []
    super_calls = []
    monkeypatch.setattr(qwen4_mod, 'fill_qwen4_decode_graph_inputs', lambda *a, **kw: fast_calls.append(a))
    monkeypatch.setattr(
        qwen4_mod.CudaGraphMixin,
        'fill_buffers_cudagraph',
        lambda self, *a, **kw: (super_calls.append(a), {'state_ids': None, 'fallback': True})[1],
    )

    def _run_case(compact_meta):
        fast_calls.clear()
        super_calls.clear()
        q_seqlens = torch.ones((2,), dtype=torch.int32, device=device)
        kv_seqlens = torch.tensor([10, 20], dtype=torch.int32, device=device)
        block_offsets = torch.zeros((2, 4), dtype=torch.int32, device=device)
        attn_meta = SimpleNamespace(
            block_offsets=block_offsets,
            q_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
        )
        ctx = SimpleNamespace(
            max_kv_seqlen=20,
            ssm_state_meta=compact_meta,
            is_dummy=False,
            q_seqlens=q_seqlens,
            state_offsets=torch.tensor([0, 1], dtype=torch.int64, device=device),
        )
        bufs, ssm_dest, qsa_pos, qsa_slots, qsa_vis = _alloc_buffers(
            True, bank_width=compact_meta.state_ids.shape[1], out_width=compact_meta.output_state_ids.shape[1],
        )
        builder = object.__new__(Qwen4AttentionMetaBuilder)
        object.__setattr__(builder, 'ratio', ratio)
        step_plan = SimpleNamespace(
            attention_builders=(builder,),
            step_updaters=(SimpleNamespace(output_key='gated_delta', indexed_state=True),),
            _attach_attention_metadata=lambda m, b: None,
        )
        step_buffers = SimpleNamespace(
            attention_buffers=(SimpleNamespace(positions=qsa_pos, slots=qsa_slots, visible_groups=qsa_vis),),
        )
        graph_meta = SimpleNamespace(
            num_blocks=4,
            block_size=page_size,
            max_batchs=max_batches,
            use_mrope=False,
            needs_replayssm_force_flush=False,
            use_flash_mla=False,
            use_fa3_decoding=False,
            decode_query_len=1,
            ssm_state_id_buffers=ssm_dest,
            step_meta_plan=step_plan,
            step_meta_buffers=step_buffers,
            input_buffers=bufs,
        )
        model = object.__new__(Qwen4MoeForConditionalGeneration)
        model.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
        out = model.fill_buffers_cudagraph(
            graph_meta,
            torch.tensor([[1, 2]], dtype=torch.int64, device=device),
            torch.tensor([[9, 19]], dtype=torch.int64, device=device),
            None,
            attn_meta,
            None,
        )
        return out, len(fast_calls), len(super_calls)

    non_aux = SSMStateMetadata(
        state_ids=torch.tensor([[0, 1], [2, 3]], dtype=torch.int64, device=device),
        input_state_ids=torch.tensor([0, 2], dtype=torch.int64, device=device),
        output_state_ids=torch.tensor([[1], [3]], dtype=torch.int64, device=device),
    )
    _, n_fast, n_super = _run_case(non_aux)
    assert n_fast == 1 and n_super == 0

    aux_meta = SSMStateMetadata(
        state_ids=torch.empty((2, 0), dtype=torch.int64, device=device),
        input_state_ids=torch.tensor([-1, -1], dtype=torch.int64, device=device),
        output_state_ids=torch.tensor([[-1], [-1]], dtype=torch.int64, device=device),
    )
    assert aux_meta.runtime_is_auxiliary is True
    out_aux, n_fast_aux, n_super_aux = _run_case(aux_meta)
    assert n_fast_aux == 0 and n_super_aux == 1 and out_aux.get('fallback') is True
