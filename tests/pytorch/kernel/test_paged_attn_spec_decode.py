# Copyright (c) OpenMMLab. All rights reserved.
import math
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.kernels.cuda.fill_kv_cache import fill_kv_cache
from lmdeploy.pytorch.kernels.cuda.pagedattention import flash_attn_with_kvcache


def _ref_causal_paged_attn(
    q: torch.Tensor,
    k_full: list[torch.Tensor],
    v_full: list[torch.Tensor],
    seq_len_q: int,
    *,
    scale: float,
    causal: bool = True,
    window_size: int | None = None,
    sinks: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 reference attention for uniform multi-token decoding."""
    batch = len(k_full)
    num_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k_full[0].shape[1]
    group = num_heads // num_kv_heads
    q_b = q.float().view(batch, seq_len_q, num_heads, head_dim)
    outs = []
    for b in range(batch):
        kb = k_full[b].float().repeat_interleave(group, dim=1)  # [kv, H, D]
        vb = v_full[b].float().repeat_interleave(group, dim=1)
        kv_len = kb.shape[0]
        # [H, Q, K]
        scores = torch.einsum('qhd,khd->hqk', q_b[b], kb) * scale
        q_idx = torch.arange(seq_len_q, device=q.device)
        k_idx = torch.arange(kv_len, device=q.device)
        q_kv_end = (kv_len - seq_len_q + q_idx) if (causal and seq_len_q > 1) else torch.full_like(q_idx, kv_len - 1)
        mask = k_idx[None, :] <= q_kv_end[:, None]
        if window_size is not None and window_size > 0:
            min_loc = (q_kv_end - window_size).clamp(min=0)
            mask = mask & (k_idx[None, :] >= min_loc[:, None])
        scores = scores.masked_fill(~mask[None, :, :], float('-inf'))
        if alibi_slopes is not None:
            rel = (q_kv_end[:, None] + 1) - k_idx[None, :]
            scores = scores - rel.abs().float()[None, :, :] * alibi_slopes.float()[:, None, None]
        m = scores.amax(dim=-1, keepdim=True)
        m_safe = torch.where(m > float('-inf'), m, torch.zeros_like(m))
        p = torch.exp(scores - m_safe)
        denom = p.sum(dim=-1, keepdim=True)
        if sinks is not None:
            denom = denom + torch.exp(sinks.float()[:, None, None] - m_safe)
        probs = p / (denom + 1e-10)
        out_b = torch.einsum('hqk,khd->qhd', probs, vb)
        outs.append(out_b)
    return torch.cat(outs, dim=0).to(q.dtype)


def _pack_paged_kv(k_list, v_list, block_size, quant_policy=QuantPolicy.NONE):
    batch = len(k_list)
    num_kv_heads, head_dim = k_list[0].shape[1], k_list[0].shape[2]
    dtype = k_list[0].dtype
    device = k_list[0].device
    max_blocks = max((k.shape[0] + block_size - 1) // block_size for k in k_list) + 1
    total_blocks = batch * max_blocks
    page_table = torch.zeros((batch, max_blocks), dtype=torch.int32, device=device)
    perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
    for b in range(batch):
        page_table[b] = perm[b * max_blocks:(b + 1) * max_blocks]

    k_cat = torch.cat(k_list, dim=0)
    v_cat = torch.cat(v_list, dim=0)
    lens = torch.tensor([k.shape[0] for k in k_list], dtype=torch.int32, device=device)
    starts = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32, device=device), lens[:-1]]), dim=0)
    if quant_policy == QuantPolicy.NONE:
        k_cache = torch.zeros((total_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device)
        v_cache = torch.zeros_like(k_cache)
        k_sz = v_sz = None
    elif quant_policy == QuantPolicy.INT8:
        k_cache = torch.zeros((total_blocks, block_size, num_kv_heads, head_dim), dtype=torch.uint8, device=device)
        v_cache = torch.zeros_like(k_cache)
        k_sz = torch.zeros((total_blocks, block_size, num_kv_heads, 2), dtype=dtype, device=device)
        v_sz = torch.zeros_like(k_sz)
    elif quant_policy == QuantPolicy.INT4:
        k_cache = torch.zeros((total_blocks, block_size, num_kv_heads, head_dim // 2), dtype=torch.uint8, device=device)
        v_cache = torch.zeros_like(k_cache)
        k_sz = torch.zeros((total_blocks, block_size, num_kv_heads, 2), dtype=dtype, device=device)
        v_sz = torch.zeros_like(k_sz)
    else:
        raise ValueError(quant_policy)

    fill_kv_cache(
        k_cat,
        v_cat,
        k_cache,
        v_cache,
        q_start_loc=starts,
        q_seq_length=lens,
        kv_seq_length=lens,
        max_q_seq_length=int(lens.max().item()),
        block_offsets=page_table,
        k_scales_zeros=k_sz,
        v_scales_zeros=v_sz,
        quant_policy=quant_policy,
    )
    return k_cache, v_cache, k_sz, v_sz, page_table, lens


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('seq_len_q', [1, 2, 4, 6])
@pytest.mark.parametrize('head_dim', [64, 128, 256])
@pytest.mark.parametrize('num_heads,num_kv_heads', [(8, 8), (8, 2), (16, 2)])
@torch.inference_mode()
def test_paged_attention_spec_decode_causal(dtype, seq_len_q, head_dim, num_heads, num_kv_heads):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('bfloat16 not supported on this GPU')
    torch.manual_seed(42 + seq_len_q + head_dim)
    block_size = 64
    kv_lens = [seq_len_q, block_size - 1, block_size, block_size + 1, block_size + seq_len_q - 1, 517]
    kv_lens = [max(ln, seq_len_q) for ln in kv_lens]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=dtype) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=dtype) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=dtype) * 0.5
    k_cache, v_cache, _, _, page_table, cache_seqlens = _pack_paged_kv(k_list, v_list, block_size)

    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=seq_len_q,
        softmax_scale=scale,
        causal=True,
    )
    ref = _ref_causal_paged_attn(q, k_list, v_list, seq_len_q, scale=scale, causal=True)
    atol = 2e-3 if dtype == torch.float16 else 1.5e-2
    rtol = 2e-3 if dtype == torch.float16 else 1.5e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('window_size', [None, 16, 65])
@pytest.mark.parametrize('use_sinks', [False, True])
@pytest.mark.parametrize('use_alibi', [False, True])
@torch.inference_mode()
def test_paged_attention_spec_decode_window_sinks_alibi(window_size, use_sinks, use_alibi):
    torch.manual_seed(7)
    seq_len_q = 4
    num_heads, num_kv_heads, head_dim, block_size = 8, 2, 128, 64
    kv_lens = [4, 65, 200]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    sinks = torch.randn(num_heads, device='cuda', dtype=torch.float32) * 0.5 if use_sinks else None
    alibi = torch.linspace(0.01, 0.2, num_heads, device='cuda', dtype=torch.float32) if use_alibi else None
    k_cache, v_cache, _, _, page_table, cache_seqlens = _pack_paged_kv(k_list, v_list, block_size)

    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=seq_len_q,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        sinks=sinks,
        alibi_slopes=alibi,
    )
    ref = _ref_causal_paged_attn(
        q, k_list, v_list, seq_len_q, scale=scale, causal=True, window_size=window_size, sinks=sinks, alibi_slopes=alibi
    )
    torch.testing.assert_close(out, ref, atol=3e-3, rtol=3e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@torch.inference_mode()
def test_paged_attention_spec_decode_padded_short_kv_no_nan():
    """Padded CUDA-graph rows may have kv_seqlen < seq_len_q without producing NaN."""
    torch.manual_seed(11)
    seq_len_q = 4
    num_heads, num_kv_heads, head_dim, block_size = 8, 2, 128, 64
    kv_lens = [1, 2, 65]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    k_cache, v_cache, _, _, page_table, cache_seqlens = _pack_paged_kv(k_list, v_list, block_size)

    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True,
    )
    assert torch.isfinite(out).all()
    assert (out[:3] == 0).all()
    assert (out[4:6] == 0).all()
    ref = _ref_causal_paged_attn(q, k_list, v_list, seq_len_q, scale=scale, causal=True)
    # Valid last slot of each padded row and the full row 2 must match.
    torch.testing.assert_close(out[3], ref[3], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out[6:8], ref[6:8], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out[8:12], ref[8:12], atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@torch.inference_mode()
def test_paged_attention_empty_kv_and_all_masked_sinks_lse():
    """kv_seqlen=0 rows must return exact zeros without reading uninitialized scratch,
    and all-masked rows with sinks must return -inf LSE (never NaN).
    """
    torch.manual_seed(31)
    seq_len_q, num_heads, num_kv_heads, head_dim, block_size = 4, 8, 2, 128, 64
    k_list = [
        torch.empty(0, num_kv_heads, head_dim, device='cuda', dtype=torch.float16),
        torch.randn(1, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5,
        torch.randn(12, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5,
    ]
    v_list = [
        torch.empty(0, num_kv_heads, head_dim, device='cuda', dtype=torch.float16),
        torch.randn(1, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5,
        torch.randn(12, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5,
    ]
    q = torch.randn(3 * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    sinks = torch.randn(num_heads, device='cuda', dtype=torch.float32) * 0.5
    # Fill only non-empty rows into paged cache, keeping row 0 with cache_seqlen=0.
    k_cache, v_cache, _, _, page_table, _ = _pack_paged_kv(k_list[1:], v_list[1:], block_size)
    page_table = torch.cat([torch.zeros((1, page_table.size(1)), dtype=torch.int32, device='cuda'), page_table], dim=0)
    cache_seqlens = torch.tensor([0, 1, 12], dtype=torch.int32, device='cuda')

    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True, sinks=sinks,
    )
    assert torch.isfinite(out).all()
    assert (out[:4] == 0).all()
    assert (out[4:7] == 0).all()

    out_lse, lse = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True, sinks=sinks, return_lse=True,
    )
    assert torch.isfinite(out_lse).all()
    assert (lse[:4] == float('-inf')).all()
    assert (lse[4:7] == float('-inf')).all()
    assert torch.isfinite(lse[7:]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('quant_policy', [QuantPolicy.INT8, QuantPolicy.INT4])
@torch.inference_mode()
def test_paged_attention_spec_decode_quant_kv(quant_policy):
    torch.manual_seed(19)
    seq_len_q = 4
    num_heads, num_kv_heads, head_dim, block_size = 8, 2, 128, 64
    kv_lens = [4, 65, 193]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    k_cache, v_cache, k_sz, v_sz, page_table, cache_seqlens = _pack_paged_kv(
        k_list, v_list, block_size, quant_policy=quant_policy
    )

    scale = 1.0 / math.sqrt(head_dim)
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True,
        quant_policy=quant_policy, k_scales_zeros=k_sz, v_scales_zeros=v_sz,
    )
    ref = _ref_causal_paged_attn(q, k_list, v_list, seq_len_q, scale=scale, causal=True)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos > (0.999 if quant_policy == QuantPolicy.INT8 else 0.99)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@torch.inference_mode()
def test_paged_attention_sm75_subtile_head_dim_256(monkeypatch):
    """Simulate Turing SM75 (7, 5) sub-tiling (BLOCK=32, BLOCK_H=16) on block_size=64 pages."""
    from lmdeploy.pytorch.kernels.cuda import pagedattention

    orig_props = pagedattention.get_device_props

    def _sm75_props(idx):
        props = dict(orig_props(idx))
        props['compute_capability'] = (7, 5)
        return props

    monkeypatch.setattr(pagedattention, 'get_device_props', _sm75_props)
    torch.manual_seed(29)
    seq_len_q = 4
    # GQA 6:1 * seq_len_q=4 = 24 -> exercises TILES_PER_GROUP=2 with BLOCK_H=16.
    num_heads, num_kv_heads, head_dim, block_size = 24, 4, 256, 64
    kv_lens = [4, 31, 32, 33, 64, 65, 97, 259]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    k_cache, v_cache, _, _, page_table, cache_seqlens = _pack_paged_kv(k_list, v_list, block_size)

    scale = 1.0 / math.sqrt(head_dim)
    out = pagedattention.flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True,
    )
    ref = _ref_causal_paged_attn(q, k_list, v_list, seq_len_q, scale=scale, causal=True)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('cap', [(7, 0), (7, 5)])
@pytest.mark.parametrize('head_dim,block_size,quant_policy', [
    (128, 128, QuantPolicy.NONE),
    (256, 64, QuantPolicy.INT8),
    (256, 64, QuantPolicy.INT4),
])
@torch.inference_mode()
def test_paged_attention_pre_ampere_subtile_large_and_quant(monkeypatch, cap, head_dim, block_size, quant_policy):
    """Exercise SM70/SM75 sub-tiling on block_size=128 and head_dim=256 quantized KV."""
    from lmdeploy.pytorch.kernels.cuda import pagedattention

    orig_props = pagedattention.get_device_props
    monkeypatch.setattr(pagedattention, 'get_device_props', lambda idx: {**orig_props(idx), 'compute_capability': cap})
    torch.manual_seed(37 + head_dim)
    seq_len_q, num_heads, num_kv_heads = 4, 8, 2
    kv_lens = [4, 33, block_size - 1, block_size + 5, 2 * block_size + 11]
    k_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    v_list = [torch.randn(ln, num_kv_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5 for ln in kv_lens]
    q = torch.randn(len(kv_lens) * seq_len_q, num_heads, head_dim, device='cuda', dtype=torch.float16) * 0.5
    k_cache, v_cache, k_sz, v_sz, page_table, cache_seqlens = _pack_paged_kv(
        k_list, v_list, block_size, quant_policy=quant_policy
    )
    scale = 1.0 / math.sqrt(head_dim)
    out = pagedattention.flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table,
        max_seqlen_q=seq_len_q, softmax_scale=scale, causal=True,
        quant_policy=quant_policy, k_scales_zeros=k_sz, v_scales_zeros=v_sz,
    )
    ref = _ref_causal_paged_attn(q, k_list, v_list, seq_len_q, scale=scale, causal=True)
    assert torch.isfinite(out).all()
    if quant_policy == QuantPolicy.NONE:
        torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)
    else:
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > (0.999 if quant_policy == QuantPolicy.INT8 else 0.99)


def test_triton_spec_decode_fallback_gates(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import attention as cuda_attention
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionImpl, TritonAttentionMetadata
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import _make_graph_meta

    monkeypatch.setattr(cuda_attention, 'use_fa3', False)
    monkeypatch.setattr(cuda_attention, '_warned_triton_spec_decode', False)
    assert cuda_attention.use_fa3_for_speculative_decoding() is False

    impl = TritonAttentionImpl(num_heads=8, head_size=128, num_kv_heads=2, causal=True)
    q = torch.empty(12, 8, 128)
    meta = TritonAttentionMetadata(is_decoding=True, block_offsets=torch.empty(3, 2), kv_seqlens=torch.ones(3))
    assert impl._get_max_q_seqlen(q, meta) == 4

    model_cfg = SimpleNamespace(
        vocab_size=1024,
        use_mla_fp8_cache=False,
        use_flash_mla=False,
        mla_index_topk=None,
        model_paradigm='ar_spec',
        states_shapes=[],
        use_mrope=False,
        enable_replayssm=False,
        block_size=64,
    )
    ctx_mgr = SimpleNamespace(backend_step_meta_plan=None)
    gmeta = _make_graph_meta(
        model_cfg, ctx_mgr, max_batches=4, max_tokens=16, num_blocks=8,
        is_decoding=True, decode_query_len=4, device=torch.device('cpu'),
    )
    assert gmeta.use_fa3_decoding is False
