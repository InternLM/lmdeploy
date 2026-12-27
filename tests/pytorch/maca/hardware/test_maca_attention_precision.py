# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware precision tests for MACA PagedAttention & FlashAttention (causal
and noncausal)."""

import math

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.maca.attention import MacaAttentionImpl, MacaAttentionMetadata
from lmdeploy.pytorch.backends.maca.flash_attention import MacaFlashAttentionImpl


def _ref_attention_seq(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float) -> torch.Tensor:
    """Exact FP32 attention for one sequence: q [Tq, Hq, D], k/v [Tk, Hkv, D]."""
    tq, hq, d = q.shape
    tk, hkv, _ = k.shape
    rep = hq // hkv
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    # [Hq, Tq, Tk]
    scores = torch.einsum('qhd,khd->hqk', q.float(), k_rep.float()) * scale
    if causal:
        # Bottom-right causal alignment (prefix length = tk - tq)
        offset = tk - tq
        q_pos = torch.arange(tq, device=q.device)[:, None] + offset
        k_pos = torch.arange(tk, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float('-inf'))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum('hqk,khd->qhd', probs, v_rep.float())
    return out.to(q.dtype)


@pytest.mark.parametrize('head_dim', [128, 256])
@pytest.mark.parametrize('causal', [True, False])
def test_paged_attention_prefill_and_decode(head_dim, causal):
    torch.manual_seed(2026)
    num_heads, num_kv_heads = 16, 4
    block_size = 16
    num_blocks = 32
    scale = 1.0 / math.sqrt(head_dim)

    impl = MacaAttentionImpl(
        num_heads=num_heads,
        head_size=head_dim,
        scale=scale,
        num_kv_heads=num_kv_heads,
        v_head_size=head_dim,
        causal=causal,
    )
    k_cache = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)

    # Batch of 3 variable-length sequences
    seq_lens = [19, 7, 33]
    total_tokens = sum(seq_lens)
    q = torch.randn((total_tokens, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    k = torch.randn((total_tokens, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    v = torch.randn((total_tokens, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)

    q_seqlens = torch.tensor(seq_lens, device='cuda', dtype=torch.int32)
    cu_q = F.pad(q_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
    block_offsets = torch.tensor([
        [3, 5, 0],
        [7, 0, 0],
        [10, 12, 14],
    ], device='cuda', dtype=torch.int32)

    # 1. Fresh prefill (is_prefill_no_cache=True)
    meta_fresh = MacaAttentionMetadata(
        is_decoding=False,
        block_offsets=block_offsets,
        q_start_loc=cu_q[:-1],
        q_seqlens=q_seqlens,
        kv_start_loc=cu_q[:-1],
        kv_seqlens=q_seqlens,
        kv_flatten_size=total_tokens,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_q,
        max_q_seqlen=max(seq_lens),
        max_kv_seqlen=max(seq_lens),
        is_prefill_no_cache=True,
    )
    out_fresh = impl.forward(q, k, v, k_cache, v_cache, meta_fresh)

    ref_parts = []
    offset = 0
    for sl in seq_lens:
        ref_parts.append(
            _ref_attention_seq(q[offset:offset + sl], k[offset:offset + sl], v[offset:offset + sl], causal, scale)
        )
        offset += sl
    ref_fresh = torch.cat(ref_parts, dim=0)

    max_diff = (out_fresh.float() - ref_fresh.float()).abs().max().item()
    cos_sim = F.cosine_similarity(out_fresh.float().flatten(), ref_fresh.float().flatten(), dim=0).item()
    assert max_diff < 2.5e-2 and cos_sim > 0.9999, (
        f'fresh prefill ({head_dim}, causal={causal}): diff={max_diff}, cos={cos_sim}'
    )

    # 2. Cached / chunked prefill (append 5 tokens per seq, is_prefill_no_cache=False)
    append_lens = [5, 3, 6]
    append_total = sum(append_lens)
    q2 = torch.randn((append_total, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    k2 = torch.randn((append_total, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    v2 = torch.randn((append_total, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)

    q2_seqlens = torch.tensor(append_lens, device='cuda', dtype=torch.int32)
    kv2_seqlens = q_seqlens + q2_seqlens
    cu_q2 = F.pad(q2_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
    cu_k2 = F.pad(kv2_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
    meta_chunk = MacaAttentionMetadata(
        is_decoding=False,
        block_offsets=block_offsets,
        q_start_loc=cu_q2[:-1],
        q_seqlens=q2_seqlens,
        kv_start_loc=cu_k2[:-1],
        kv_seqlens=kv2_seqlens,
        kv_flatten_size=int(kv2_seqlens.sum().item()),
        cu_seqlens_q=cu_q2,
        cu_seqlens_k=cu_k2,
        max_q_seqlen=max(append_lens),
        max_kv_seqlen=int(kv2_seqlens.max().item()),
        is_prefill_no_cache=False,
    )
    out_chunk = impl.forward(q2, k2, v2, k_cache, v_cache, meta_chunk)

    ref_chunk_parts = []
    off1, off2 = 0, 0
    for sl1, sl2 in zip(seq_lens, append_lens):
        k_full = torch.cat([k[off1:off1 + sl1], k2[off2:off2 + sl2]], dim=0)
        v_full = torch.cat([v[off1:off1 + sl1], v2[off2:off2 + sl2]], dim=0)
        ref_chunk_parts.append(_ref_attention_seq(q2[off2:off2 + sl2], k_full, v_full, causal, scale))
        off1 += sl1
        off2 += sl2
    ref_chunk = torch.cat(ref_chunk_parts, dim=0)
    max_diff_c = (out_chunk.float() - ref_chunk.float()).abs().max().item()
    cos_sim_c = F.cosine_similarity(out_chunk.float().flatten(), ref_chunk.float().flatten(), dim=0).item()
    assert max_diff_c < 2.5e-2 and cos_sim_c > 0.9999, (
        f'chunked prefill ({head_dim}, causal={causal}): diff={max_diff_c}, cos={cos_sim_c}'
    )

    # 3. Single-token paged decode (causal=True)
    if causal:
        batch = len(seq_lens)
        q_dec = torch.randn((batch, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
        k_dec = torch.randn((batch, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
        v_dec = torch.randn((batch, num_kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
        q_dec_lens = torch.ones(batch, device='cuda', dtype=torch.int32)
        kv_dec_lens = kv2_seqlens + 1
        cu_qd = F.pad(q_dec_lens.cumsum(0, dtype=torch.int32), (1, 0))
        cu_kd = F.pad(kv_dec_lens.cumsum(0, dtype=torch.int32), (1, 0))
        meta_dec = MacaAttentionMetadata(
            is_decoding=True,
            block_offsets=block_offsets,
            q_start_loc=cu_qd[:-1],
            q_seqlens=q_dec_lens,
            kv_start_loc=None,
            kv_seqlens=kv_dec_lens,
            kv_flatten_size=None,
            cu_seqlens_q=cu_qd,
            cu_seqlens_k=cu_kd,
            max_q_seqlen=1,
            max_kv_seqlen=int(kv_dec_lens.max().item()),
            is_prefill_no_cache=False,
        )
        out_dec = impl.forward(q_dec, k_dec, v_dec, k_cache, v_cache, meta_dec)

        ref_dec_parts = []
        off1, off2 = 0, 0
        for b, (sl1, sl2) in enumerate(zip(seq_lens, append_lens)):
            k_full = torch.cat([k[off1:off1 + sl1], k2[off2:off2 + sl2], k_dec[b:b + 1]], dim=0)
            v_full = torch.cat([v[off1:off1 + sl1], v2[off2:off2 + sl2], v_dec[b:b + 1]], dim=0)
            ref_dec_parts.append(_ref_attention_seq(q_dec[b:b + 1], k_full, v_full, True, scale))
            off1 += sl1
            off2 += sl2
        ref_dec = torch.cat(ref_dec_parts, dim=0)
        max_diff_d = (out_dec.float() - ref_dec.float()).abs().max().item()
        cos_sim_d = F.cosine_similarity(out_dec.float().flatten(), ref_dec.float().flatten(), dim=0).item()
        assert max_diff_d < 2.5e-2 and cos_sim_d > 0.9999, f'decode ({head_dim}): diff={max_diff_d}, cos={cos_sim_d}'


def test_vision_flash_attention_noncausal():
    torch.manual_seed(11)
    num_heads, head_dim = 16, 72
    seqlens = torch.tensor([16, 24, 12], device='cuda', dtype=torch.int32)
    cu = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))
    total = int(seqlens.sum().item())
    q = torch.randn((total, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    impl = MacaFlashAttentionImpl(num_heads=num_heads, head_dim=head_dim, causal=False)
    out = impl.forward(q, k, v, cu[:-1], seqlens, cu[:-1], seqlens)

    scale = 1.0 / math.sqrt(head_dim)
    refs = []
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
        refs.append(_ref_attention_seq(q[s:e], k[s:e], v[s:e], causal=False, scale=scale))
    ref = torch.cat(refs, dim=0)
    assert (out.float() - ref.float()).abs().max().item() < 1.5e-2


def test_unequal_kv_prefix_view_zero_pad_allocation():
    """Verify prefix-view V reuse matches reference with zero KV-pool padding
    growth."""
    from lmdeploy.pytorch.kernels.maca.attention import flash_attention_fwd, paged_attention_fwd

    torch.manual_seed(17)
    k_dim, v_dim = 192, 128
    num_heads, num_kv_heads = 8, 1
    block_size = 16
    scale = 1.0 / math.sqrt(k_dim)

    # 1. Fresh prefill with prefix-view V = K[..., :v_dim]
    q_pre = torch.randn((10, num_heads, k_dim), device='cuda', dtype=torch.bfloat16)
    k_pre = torch.randn((10, num_kv_heads, k_dim), device='cuda', dtype=torch.bfloat16)
    v_pre = k_pre[..., :v_dim]
    cu = torch.tensor([0, 6, 10], device='cuda', dtype=torch.int32)
    out_pre = flash_attention_fwd(q_pre, k_pre, v_pre, cu, cu, 6, 6, softmax_scale=scale, causal=True)
    ref_pre = torch.cat([
        _ref_attention_seq(q_pre[:6], k_pre[:6], v_pre[:6], causal=True, scale=scale),
        _ref_attention_seq(q_pre[6:], k_pre[6:], v_pre[6:], causal=True, scale=scale),
    ], dim=0)
    assert out_pre.shape == (10, num_heads, v_dim)
    assert (out_pre.float() - ref_pre.float()).abs().max().item() < 2.5e-2

    # 2. Paged decode: verify exact match vs reference and zero pool-proportional allocation
    deltas = []
    for num_blocks in (256, 2048):
        k_cache = torch.randn((num_blocks, block_size, num_kv_heads, k_dim), device='cuda', dtype=torch.bfloat16)
        v_cache = k_cache[..., :v_dim]
        q_dec = torch.randn((2, num_heads, k_dim), device='cuda', dtype=torch.bfloat16)
        block_offsets = torch.tensor([[0, 1], [2, 3]], device='cuda', dtype=torch.int32)
        kv_seqlens = torch.tensor([19, 7], device='cuda', dtype=torch.int32)
        cu_q = torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32)
        cu_k = torch.tensor([0, 19, 26], device='cuda', dtype=torch.int32)

        # Warm up once
        _ = paged_attention_fwd(
            query=q_dec,
            key=None,
            value=None,
            k_cache=k_cache,
            v_cache=v_cache,
            block_offsets=block_offsets,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            kv_start_loc=None,
            kv_seqlens=kv_seqlens,
            max_q_seqlen=1,
            max_kv_seqlen=19,
            kv_flatten_size=0,
            is_decoding=True,
            is_prefill_no_cache=False,
            softmax_scale=scale,
            causal=True,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        out_dec = paged_attention_fwd(
            query=q_dec,
            key=None,
            value=None,
            k_cache=k_cache,
            v_cache=v_cache,
            block_offsets=block_offsets,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            kv_start_loc=None,
            kv_seqlens=kv_seqlens,
            max_q_seqlen=1,
            max_kv_seqlen=19,
            kv_flatten_size=0,
            is_decoding=True,
            is_prefill_no_cache=False,
            softmax_scale=scale,
            causal=True,
        )
        torch.cuda.synchronize()
        peak_extra = torch.cuda.max_memory_allocated() - base_mem
        deltas.append(peak_extra)

        k_seq0 = torch.cat([k_cache[0], k_cache[1, :3]], dim=0)
        k_seq1 = k_cache[2, :7]
        ref_dec = torch.cat([
            _ref_attention_seq(q_dec[0:1], k_seq0, k_seq0[..., :v_dim], causal=True, scale=scale),
            _ref_attention_seq(q_dec[1:2], k_seq1, k_seq1[..., :v_dim], causal=True, scale=scale),
        ], dim=0)
        assert out_dec.shape == (2, num_heads, v_dim)
        assert (out_dec.float() - ref_dec.float()).abs().max().item() < 2.5e-2
        del k_cache, v_cache

    # Full-cache padding at 2048 pages would add ~12 MiB; prefix-view reuse stays constant.
    assert abs(deltas[1] - deltas[0]) < 1024 * 1024, f'Unexpected pool-proportional allocation: {deltas}'
