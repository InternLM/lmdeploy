# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for DeepSeek-V4.1 Phase-2 unpadded CuTe sparse MLA, multi-token
verify, bidirectional draft mode, speculative rollback/checkpoint ordering, and
flushed mHC boundary fusions."""

from __future__ import annotations

import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention import v41 as v41_attn_mod
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import (
    SHIFTED_MHC_5120_DIM,
    SHIFTED_MHC_5120_HC,
    hc_post_expand_aux_mean,
    hc_post_expand_rms_norm,
)
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8
from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
from lmdeploy.pytorch.kernels.cuda.v41_indexer import V41IndexerRunner
from lmdeploy.pytorch.kernels.cuda.v41_sparse_mla_cute import (
    is_v41_sparse_mla_cute_available,
    v41_sparse_mla_cute,
    warmup_v41_sparse_mla_cute,
)
from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import (
    begin_v41_spec_transaction,
    commit_v41_spec_state,
    snapshot_window_slots_fp8,
)

BLOCK_SIZE = consts.V41_BLOCK_SIZE  # 64
HEAD_DIM = 512
INDEX_HEAD_DIM = 128
WINDOW_SIZE = 128
PACKED_DIM = 584

_HAS_CUDA = torch.cuda.is_available()
_IS_SM89_PLUS = _HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)
_IS_SM90_PLUS = _HAS_CUDA and torch.cuda.get_device_capability()[0] >= 9
_HAS_CUTE = _HAS_CUDA and is_v41_sparse_mla_cute_available()

requires_cuda = pytest.mark.skipif(not _HAS_CUDA, reason='CUDA device required')
requires_sm89 = pytest.mark.skipif(not _IS_SM89_PLUS, reason='SM89+ FP8 (fp8e4nv) CUDA device required')
requires_sm90 = pytest.mark.skipif(not _IS_SM90_PLUS, reason='SM90+ CUDA device required')
requires_cute = pytest.mark.skipif(not _HAS_CUTE, reason='cutlass.cute on SM80+ CUDA required')


@contextmanager
def _no_cuda_sync():
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode('error')
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _dequant_v4_cache_row(cache_3d: torch.Tensor, slot_idx: int) -> torch.Tensor:
    """Dequantize one row from ``[blocks, block_size, 584]`` V4 split FP8 cache
    to FP32 ``[512]``."""
    u8 = cache_3d.view(torch.uint8)
    blocks, block_size, _ = u8.shape
    blk = slot_idx // block_size
    row = slot_idx % block_size
    assert 0 <= blk < blocks
    flat = u8[blk].reshape(-1)
    vals = flat[:block_size * 576].view(block_size, 576)[row]
    scales = flat[block_size * 576:].view(block_size, 8)[row]

    nope_fp8 = vals[:448].view(torch.float8_e4m3fn).float().view(7, 64)
    sc_u8 = scales[:7].to(torch.int32)
    sc_f32 = torch.bitwise_left_shift(sc_u8, 23).view(torch.float32).unsqueeze(-1)
    nope = (nope_fp8 * sc_f32).reshape(448)
    rope = vals[448:].view(torch.bfloat16).float()
    return torch.cat([nope, rope], dim=0)


def _ref_sparse_mla_fp32(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    compressed_indices: torch.Tensor | None,
    compressed_lens: torch.Tensor | None,
    attn_sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 reference over V4 584 B split-layout FP8 caches +
    ``attn_sink``."""
    tokens, heads, dim = q.shape
    out = torch.zeros((tokens, heads, dim), dtype=torch.float32, device=q.device)
    swa_3d = swa_cache.squeeze(2) if swa_cache.dim() == 4 else swa_cache
    cmp_3d = (compressed_cache.squeeze(2) if compressed_cache is not None and compressed_cache.dim() == 4
              else compressed_cache)
    swa_i = swa_indices.squeeze(1) if swa_indices.dim() == 3 else swa_indices
    cmp_i = (compressed_indices.squeeze(1) if compressed_indices is not None and compressed_indices.dim() == 3
             else compressed_indices)

    for t in range(tokens):
        kv_rows: list[torch.Tensor] = []
        sl = min(max(int(swa_lens[t].item()), 0), swa_i.size(1))
        for j in range(sl):
            idx = int(swa_i[t, j].item())
            if idx >= 0:
                kv_rows.append(_dequant_v4_cache_row(swa_3d, idx))
        if cmp_3d is not None and cmp_i is not None and compressed_lens is not None:
            cl = min(max(int(compressed_lens[t].item()), 0), cmp_i.size(1))
            for j in range(cl):
                idx = int(cmp_i[t, j].item())
                if idx >= 0:
                    kv_rows.append(_dequant_v4_cache_row(cmp_3d, idx))
        if not kv_rows:
            continue
        k = torch.stack(kv_rows, dim=0)  # [N, 512]
        qt = q[t].float()  # [H, 512]
        logits = torch.matmul(qt, k.T) * scale  # [H, N]
        sink_col = attn_sink[:heads].float().unsqueeze(-1)  # [H, 1]
        full = torch.cat([logits, sink_col], dim=-1)
        # Handle +inf sink cleanly without inf - inf NaN.
        inf_sink = torch.isposinf(sink_col).squeeze(-1)
        m = full.max(dim=-1, keepdim=True).values
        probs = torch.exp(logits - m) / torch.exp(full - m).sum(dim=-1, keepdim=True)
        res = torch.matmul(probs, k)
        res[inf_sink] = 0.0
        out[t] = res
    return out.to(torch.bfloat16)


def _make_packed_v4_cache(num_blocks: int, block_size: int, seed: int, device: str = 'cuda') -> torch.Tensor:
    """Create a filled V4 584 B split-layout FP8 cache using
    ``pack_window_tokens_fp8``."""
    gen = torch.Generator(device=device).manual_seed(seed)
    cache = torch.zeros((num_blocks, block_size, PACKED_DIM), dtype=torch.float8_e4m3fn, device=device)
    total = num_blocks * block_size
    if total == 0:
        return cache
    raw = torch.randn((total, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
    slots = torch.arange(total, dtype=torch.int32, device=device) // block_size
    pos = torch.arange(total, dtype=torch.int32, device=device) % block_size
    pack_window_tokens_fp8(raw, cache, slots, pos)
    return cache


def _make_step_meta(
    q_seqlens: list[int],
    kv_seqlens: list[int],
    block_offsets: torch.Tensor,
    slot: torch.Tensor,
    *,
    is_decoding: bool,
    window_size: int = WINDOW_SIZE,
    ring_storage_capacity: int | None = None,
    bidirectional: bool = False,
    window_snapshot_fn=None,
    sum_q_seqlen: int | None = None,
    device: str = 'cuda',
) -> V41AttentionMetadata:
    q_t = torch.tensor(q_seqlens, dtype=torch.int32, device=device)
    kv_t = torch.tensor(kv_seqlens, dtype=torch.int32, device=device)
    cu_q = torch.zeros(len(q_seqlens) + 1, dtype=torch.int32, device=device)
    if q_seqlens:
        torch.cumsum(q_t, dim=0, out=cu_q[1:])
    attn_meta = SimpleNamespace(
        is_decoding=is_decoding,
        block_offsets=block_offsets,
        q_seqlens=q_t,
        kv_seqlens=kv_t,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=None,
    )
    max_blk = int(block_offsets.max().item()) if block_offsets.numel() > 0 else 0
    step_ctx = SimpleNamespace(
        is_decoding=is_decoding,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=max(max_blk + 2, 4)),
        max_kv_seqlen=max(kv_seqlens) if kv_seqlens else 0,
        max_q_seqlen=max(q_seqlens) if q_seqlens else 0,
        sum_kv_seqlen=sum(kv_seqlens),
        sum_q_seqlen=sum(q_seqlens) if sum_q_seqlen is None else sum_q_seqlen,
    )
    return V41AttentionMetadata.from_step_context(
        attn_meta,
        step_ctx,
        window_size=window_size,
        slot=slot,
        ring_storage_capacity=window_size if ring_storage_capacity is None else ring_storage_capacity,
        bidirectional=bidirectional,
        window_snapshot_fn=window_snapshot_fn,
    )


def _make_packed_index_cache(num_pages: int, epb: int, seed: int, device: str = 'cuda') -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    cache = torch.zeros((num_pages, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device=device)
    if num_pages == 0:
        return cache
    k_vals, k_scales = _get_v4_packed_index_cache_views(cache, INDEX_HEAD_DIM)
    raw = torch.randn((num_pages * epb, INDEX_HEAD_DIM), generator=gen, dtype=torch.bfloat16, device=device)
    k_fp8, k_sc = quant_fp8(raw, group_size=128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    k_vals.copy_(k_fp8.view(num_pages, epb, INDEX_HEAD_DIM))
    k_scales.squeeze(-1).copy_(k_sc.view(num_pages, epb))
    return cache


def _fill_compressed_for_seqs(
    kv_per_seq: list[torch.Tensor],
    block_offsets: torch.Tensor,
    ratio: int,
    device: str = 'cuda',
) -> torch.Tensor:
    """Populate a paged V4 584 B compressed KV cache from per-sequence BF16
    tokens."""
    epb = BLOCK_SIZE // ratio
    num_blocks = int(block_offsets.max().item()) + 2 if block_offsets.numel() > 0 else 2
    cache = torch.zeros((num_blocks, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device=device)
    flat_kv = torch.cat(kv_per_seq, dim=0)
    lens = [x.size(0) for x in kv_per_seq]
    cu_q = torch.tensor([0, *torch.cumsum(torch.tensor(lens), dim=0).tolist()], dtype=torch.int32, device=device)
    kv_l = torch.tensor(lens, dtype=torch.int32, device=device)
    fill_compressed_kv(
        flat_kv,
        kv_cache=None,
        cu_q_seqlens=cu_q,
        kv_seqlens=kv_l,
        block_offsets=block_offsets,
        compress_ratio=ratio,
        block_size=BLOCK_SIZE,
        max_seqlen_q=max(lens),
        fp8_cache=cache,
        is_decoding=False,
    )
    return cache


# ---------------------------------------------------------------------------
# 1. Unpadded CuTe Sparse MLA: parity, edge cases, bidirectional draft, CG
# ---------------------------------------------------------------------------


@requires_cute
@pytest.mark.parametrize('num_heads', [8, 16, 32, 64])
@pytest.mark.parametrize('has_compressed,epb', [(False, 64), (True, 64), (True, 32)])
@pytest.mark.parametrize('ring_cap', [128, 136, 144])
def test_v41_sparse_mla_cute_parity_vs_fp32_ref(num_heads: int, has_compressed: bool, epb: int, ring_cap: int):
    gen = torch.Generator(device='cuda').manual_seed(100 + num_heads + epb + ring_cap)
    tokens = 6
    swa_cache = _make_packed_v4_cache(4, ring_cap, seed=201 + ring_cap)
    q = torch.randn((tokens, num_heads, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.randn((num_heads, ), generator=gen, dtype=torch.float32, device='cuda') * 0.5

    swa_idx = torch.full((tokens, 128), -1, dtype=torch.int32, device='cuda')
    swa_lens_list = [128, 65, 17, 1, 0, 128]
    for t, sl in enumerate(swa_lens_list):
        if sl > 0:
            slot = t % 4
            swa_idx[t, :sl] = slot * ring_cap + (torch.arange(sl, dtype=torch.int32, device='cuda') + 5 * t) % ring_cap
    swa_lens = torch.tensor(swa_lens_list, dtype=torch.int32, device='cuda')

    if has_compressed:
        cmp_cache = _make_packed_v4_cache(8, epb, seed=301 + epb)
        cmp_idx = torch.full((tokens, 192), -1, dtype=torch.int32, device='cuda')
        cmp_lens_list = [160, 48, 0, 13, 0, 192]
        for t, cl in enumerate(cmp_lens_list):
            if cl > 0:
                perm = torch.randperm(8 * epb, generator=gen, device='cuda')[:cl].to(torch.int32)
                cmp_idx[t, :cl] = perm
        cmp_lens = torch.tensor(cmp_lens_list, dtype=torch.int32, device='cuda')
    else:
        cmp_cache = cmp_idx = cmp_lens = None

    scale = HEAD_DIM**-0.5
    ref = _ref_sparse_mla_fp32(q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale)

    for splits in (1, None, 4):
        got = v41_sparse_mla_cute(
            q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale, splits=splits)
        assert got.shape == q.shape and got.dtype == torch.bfloat16
        # Row 4 has swa_len == 0 and cmp_len == 0 -> exact zero.
        assert torch.equal(got[4], torch.zeros_like(got[4]))
        max_err = (got.float() - ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert max_err < 2.5e-2, f'h={num_heads}, splits={splits}, max_err={max_err}'
        assert cos > 0.9995, f'h={num_heads}, splits={splits}, cos={cos}'


@requires_cute
@pytest.mark.parametrize('splits', [1, 4])
def test_v41_sparse_mla_cute_edge_cases_sink_inf_zero_len_all_neg1(splits: int):
    num_heads = 8
    tokens = 4
    swa_cache = _make_packed_v4_cache(2, 128, seed=401)
    q = torch.randn((tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    swa_idx = torch.full((tokens, 128), -1, dtype=torch.int32, device='cuda')
    # Row 0: normal; Row 1: len == 0; Row 2: len == 32 but all indices == -1; Row 3: normal
    swa_idx[0, :32] = torch.arange(32, dtype=torch.int32, device='cuda')
    swa_idx[3, :16] = 128 + torch.arange(16, dtype=torch.int32, device='cuda')
    swa_lens = torch.tensor([32, 0, 32, 16], dtype=torch.int32, device='cuda')

    # Mix finite, +inf, and -inf sinks across heads.
    sink = torch.tensor([0.5, float('inf'), float('-inf'), -1.0, 2.0, float('inf'), 0.0, float('-inf')],
                        dtype=torch.float32, device='cuda')
    scale = HEAD_DIM**-0.5

    got = v41_sparse_mla_cute(q, swa_cache, swa_idx, swa_lens, None, None, None, sink, scale, splits=splits)
    ref = _ref_sparse_mla_fp32(q, swa_cache, swa_idx, swa_lens, None, None, None, sink, scale)

    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    assert torch.equal(got[1], torch.zeros_like(got[1]))  # len == 0
    assert torch.equal(got[2], torch.zeros_like(got[2]))  # all -1 slots
    assert torch.equal(got[:, 1], torch.zeros_like(got[:, 1]))  # +inf sink head 1
    assert torch.equal(got[:, 5], torch.zeros_like(got[:, 5]))  # +inf sink head 5
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # max_keys == 0 and tokens == 0 return cleanly without ZeroDivisionError.
    empty_idx = torch.empty((tokens, 0), dtype=torch.int32, device='cuda')
    zero_lens = torch.zeros((tokens, ), dtype=torch.int32, device='cuda')
    got_empty = v41_sparse_mla_cute(q, swa_cache, empty_idx, zero_lens, attn_sink=sink, scale=scale)
    assert torch.equal(got_empty, torch.zeros_like(q))

    q0 = torch.empty((0, num_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    got0 = v41_sparse_mla_cute(q0, swa_cache, swa_idx[:0], swa_lens[:0], attn_sink=sink, scale=scale)
    assert got0.shape == (0, num_heads, HEAD_DIM)


@requires_cute
def test_v41_sparse_mla_cute_bidirectional_draft_region_a_plus_region_b():
    """Verify Region A (128-row SWA) + Region B (6-row ephemeral draft KV)
    bidirectional attention."""
    bsz, draft_k, heads = 3, 6, 8
    tokens = bsz * draft_k
    region_a = _make_packed_v4_cache(bsz, 128, seed=501)
    region_b = _make_packed_v4_cache(bsz, draft_k, seed=502)

    gen = torch.Generator(device='cuda').manual_seed(503)
    q = torch.randn((tokens, heads, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.randn((heads, ), generator=gen, dtype=torch.float32, device='cuda') * 0.3

    swa_idx = torch.full((tokens, 128), -1, dtype=torch.int32, device='cuda')
    swa_lens = torch.empty((tokens, ), dtype=torch.int32, device='cuda')
    draft_idx = torch.empty((tokens, draft_k), dtype=torch.int32, device='cuda')
    draft_lens = torch.full((tokens, ), draft_k, dtype=torch.int32, device='cuda')
    win_lens = [128, 37, 0]
    for b in range(bsz):
        wl = win_lens[b]
        for j in range(draft_k):
            t = b * draft_k + j
            swa_lens[t] = wl
            if wl > 0:
                swa_idx[t, :wl] = b * 128 + torch.arange(wl, dtype=torch.int32, device='cuda')
            # Bidirectional: every draft token attends to ALL draft_k draft keys.
            draft_idx[t] = b * draft_k + torch.arange(draft_k, dtype=torch.int32, device='cuda')

    scale = HEAD_DIM**-0.5
    got = v41_sparse_mla_cute(q, region_a, swa_idx, swa_lens, region_b, draft_idx, draft_lens, sink, scale)
    ref = _ref_sparse_mla_fp32(q, region_a, swa_idx, swa_lens, region_b, draft_idx, draft_lens, sink, scale)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


@requires_cute
@pytest.mark.parametrize('num_heads', [8, 16])
@pytest.mark.parametrize('splits', [1, 4])
def test_v41_sparse_mla_cute_cuda_graph_zero_sync(num_heads: int, splits: int):
    warmup_v41_sparse_mla_cute('cuda', heads=(8, 16))
    tokens = 12
    swa_cache = _make_packed_v4_cache(4, 136, seed=601)
    cmp_cache = _make_packed_v4_cache(8, 64, seed=602)
    q = torch.randn((tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.randn((num_heads, ), dtype=torch.float32, device='cuda') * 0.3
    swa_idx = torch.arange(128, dtype=torch.int32, device='cuda').unsqueeze(0).expand(tokens, 128).contiguous()
    swa_lens = torch.full((tokens, ), 128, dtype=torch.int32, device='cuda')
    cmp_idx = torch.arange(128, dtype=torch.int32, device='cuda').unsqueeze(0).expand(tokens, 128).contiguous()
    cmp_lens = torch.full((tokens, ), 128, dtype=torch.int32, device='cuda')
    out = torch.empty_like(q)
    scale = HEAD_DIM**-0.5

    for _ in range(2):
        v41_sparse_mla_cute(q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale,
                            out=out, splits=splits)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            v41_sparse_mla_cute(q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale,
                                out=out, splits=splits)

    q.copy_(torch.randn_like(q) * 0.3)
    out.zero_()
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    ref = v41_sparse_mla_cute(q, swa_cache, swa_idx, swa_lens, cmp_cache, cmp_idx, cmp_lens, sink, scale,
                              splits=splits)
    assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# 2. V41AttentionRunner dispatch, multi-token verify (fixed & packed), draft
# ---------------------------------------------------------------------------


@requires_sm90
def test_v41_attention_runner_dispatch_policy(monkeypatch: pytest.MonkeyPatch):
    """h_q in {8, 16, 32} -> CuTe (unless disabled); h_q == 64 -> native
    FlashMLA."""
    calls = {'cute': 0, 'flash': 0}
    orig_cute = v41_attn_mod.v41_sparse_mla_cute

    def _spy_cute(*args, **kwargs):
        calls['cute'] += 1
        return orig_cute(*args, **kwargs)

    monkeypatch.setattr(v41_attn_mod, 'v41_sparse_mla_cute', _spy_cute)

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)
    orig_fm_fn = runner.flash_mla.flash_mla_with_kvcache

    def _spy_flash(*args, **kwargs):
        calls['flash'] += 1
        return orig_fm_fn(*args, **kwargs)

    monkeypatch.setattr(runner.flash_mla, 'flash_mla_with_kvcache', _spy_flash)

    bo = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    meta = _make_step_meta([1, 1], [96, 80], bo, slot, is_decoding=True)
    win = _make_packed_v4_cache(2, WINDOW_SIZE, seed=701)
    comp = _make_packed_v4_cache(4, BLOCK_SIZE, seed=702)
    kv = torch.randn((1, 2, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3

    for h in (8, 16, 32):
        q = torch.randn((1, 2, h, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
        sink = torch.zeros((h, ), dtype=torch.float32, device='cuda')
        calls['cute'] = calls['flash'] = 0
        out_cute = runner(q, kv, sink, meta, win.clone(), comp, slot)
        assert calls['cute'] == 1 and calls['flash'] == 0

        monkeypatch.setenv('LMDEPLOY_V41_UNPADDED_MLA', '0')
        calls['cute'] = calls['flash'] = 0
        out_fm = runner(q, kv, sink, meta, win.clone(), comp, slot)
        monkeypatch.delenv('LMDEPLOY_V41_UNPADDED_MLA', raising=False)
        assert calls['cute'] == 0 and calls['flash'] == 1
        torch.testing.assert_close(out_cute.float(), out_fm.float(), atol=2.5e-2, rtol=2.5e-2)

    # h_q == 64 (DP8) always uses native FlashMLA without head padding.
    q64 = torch.randn((1, 2, 64, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
    sink64 = torch.zeros((64, ), dtype=torch.float32, device='cuda')
    calls['cute'] = calls['flash'] = 0
    runner(q64, kv, sink64, meta, win.clone(), comp, slot)
    assert calls['cute'] == 0 and calls['flash'] == 1

    # Pareto token-count crossover: h_q=32 at T=32 uses FlashMLA unless forced; h_q=8 at T=192 uses CuTe.
    dev = torch.device('cuda')
    assert runner._should_use_cute(8, 192, dev)
    assert runner._should_use_cute(16, 64, dev)
    assert not runner._should_use_cute(16, 128, dev)
    assert runner._should_use_cute(32, 16, dev)
    assert not runner._should_use_cute(32, 32, dev)
    monkeypatch.setenv('LMDEPLOY_V41_UNPADDED_MLA', 'force')
    assert runner._should_use_cute(32, 192, dev)
    assert not runner._should_use_cute(64, 1, dev)
    monkeypatch.delenv('LMDEPLOY_V41_UNPADDED_MLA', raising=False)


@requires_sm90
@pytest.mark.parametrize('num_heads', [8, 16, 64])
@pytest.mark.parametrize('ratio', [0, 1, 2])
@pytest.mark.parametrize('ring_cap', [128, 136, 144])
def test_v41_decode_verify_matches_sequential_1tok_decode(num_heads: int, ratio: int, ring_cap: int):
    """Multi-token verify (both fixed s_q=6 and ragged q_lens, crossing 128
    wrap boundary, with padded slot=-1) matches sequential 1-token decode."""
    gen = torch.Generator(device='cuda').manual_seed(800 + num_heads + 17 * ratio + ring_cap)
    # Seq 0 starts at 125 (crosses 128 ring wrap during 6 verify tokens!),
    # Seq 1 starts at 30, Seq 2 is padded (slot = -1), Seq 3 starts at 195.
    start_lens = [125, 30, 0, 195]
    q_lens = [6, 4, 2, 6]
    kv_lens = [s + q for s, q in zip(start_lens, q_lens)]
    slots = [2, 0, -1, 1]
    bsz = len(q_lens)
    max_blocks = max(math.ceil(max(kv_lens) / BLOCK_SIZE), 1)
    bo = torch.arange(bsz * max_blocks, dtype=torch.int32, device='cuda').view(bsz, max_blocks)
    slot_t = torch.tensor(slots, dtype=torch.long, device='cuda')

    # Pre-populate prefix window & full compressed KV caches identically for verify and ref.
    prefix_kvs = [
        torch.randn((max(s, 0), HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
        for s in start_lens
    ]
    new_kvs = [
        torch.randn((ql, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
        for ql in q_lens
    ]
    new_qs = [
        torch.randn((ql, num_heads, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
        for ql in q_lens
    ]
    sink = torch.randn((num_heads, ), generator=gen, dtype=torch.float32, device='cuda') * 0.3

    win_init = torch.zeros((4, ring_cap, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    for b, (s, sid) in enumerate(zip(start_lens, slots)):
        if sid < 0 or s == 0:
            continue
        first = max(s - WINDOW_SIZE, 0)
        seg = prefix_kvs[b][first:s]
        pos = (torch.arange(first, s, dtype=torch.int32, device='cuda')) % ring_cap
        sl_v = torch.full((seg.size(0), ), sid, dtype=torch.int32, device='cuda')
        pack_window_tokens_fp8(seg, win_init, sl_v, pos)

    full_kvs = [torch.cat([p, n], dim=0) if s > 0 else n for p, n, s in zip(prefix_kvs, new_kvs, start_lens)]
    comp_cache = _fill_compressed_for_seqs(full_kvs, bo, ratio) if ratio > 0 else None

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=ratio)

    # 1) Multi-token decode verify in a single step (ragged q_lens = [6, 4, 2, 6]).
    win_verify = win_init.clone()
    meta_v = _make_step_meta(q_lens, kv_lens, bo, slot_t, is_decoding=True, ring_storage_capacity=ring_cap)
    q_cat = torch.cat(new_qs, dim=0).unsqueeze(0)
    kv_cat = torch.cat(new_kvs, dim=0).unsqueeze(0)
    out_v = runner(q_cat, kv_cat, sink, meta_v, win_verify, comp_cache, slot_t)

    # 2) Sequential 1-token decode reference per active sequence.
    win_seq = win_init.clone()
    ref_chunks: list[torch.Tensor] = []
    for b in range(bsz):
        sid = slots[b]
        if sid < 0:
            ref_chunks.append(torch.zeros((q_lens[b], num_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda'))
            continue
        seq_outs = []
        for step in range(q_lens[b]):
            cur_kv_len = start_lens[b] + step + 1
            meta_1 = _make_step_meta([1], [cur_kv_len], bo[b:b + 1], slot_t[b:b + 1], is_decoding=True,
                                     ring_storage_capacity=ring_cap)
            o1 = runner(
                new_qs[b][step:step + 1].unsqueeze(0),
                new_kvs[b][step:step + 1].unsqueeze(0),
                sink,
                meta_1,
                win_seq,
                comp_cache,
                slot_t[b:b + 1],
            )
            seq_outs.append(o1[0])
        ref_chunks.append(torch.cat(seq_outs, dim=0))
    out_ref = torch.cat(ref_chunks, dim=0).unsqueeze(0)

    # Compare every active sequence token-by-token AND final window cache bitwise!
    offset = 0
    for b, (ql, sid) in enumerate(zip(q_lens, slots)):
        slc_v = out_v[0, offset:offset + ql]
        slc_r = out_ref[0, offset:offset + ql]
        if sid < 0:
            if num_heads < 64:
                assert torch.equal(slc_v, torch.zeros_like(slc_v))
            else:
                assert not torch.isnan(slc_v).any()
        else:
            torch.testing.assert_close(slc_v.float(), slc_r.float(), atol=2e-2, rtol=2e-2)
        offset += ql

    assert torch.equal(win_verify.view(torch.uint8), win_seq.view(torch.uint8))


@requires_sm90
def test_v41_attention_runner_bidirectional_draft_preserves_region_a():
    """Runner bidirectional draft mode with ``write_window=False`` +
    ``extra_kv_cache``."""
    bsz, draft_k, heads = 2, 6, 8
    region_a = _make_packed_v4_cache(bsz, 128, seed=901)
    region_a_orig = region_a.view(torch.uint8).clone()
    region_b = _make_packed_v4_cache(bsz, draft_k, seed=902)

    q_lens = [draft_k, draft_k]
    kv_lens = [100, 128]  # Region A persisted lengths
    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    bo = torch.empty((bsz, 0), dtype=torch.int32, device='cuda')
    meta = _make_step_meta(q_lens, kv_lens, bo, slot, is_decoding=True, bidirectional=True)

    q = torch.randn((1, bsz * draft_k, heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    kv_dummy = torch.zeros((1, bsz * draft_k, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    sink = torch.randn((heads, ), dtype=torch.float32, device='cuda') * 0.3

    extra_idx = torch.stack([
        torch.arange(draft_k, dtype=torch.int32, device='cuda') + (t // draft_k) * draft_k
        for t in range(bsz * draft_k)
    ])
    extra_lens = torch.full((bsz * draft_k, ), draft_k, dtype=torch.int32, device='cuda')

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=0)
    out = runner(
        q,
        kv_dummy,
        sink,
        meta,
        region_a,
        None,
        slot,
        write_window=False,
        extra_kv_cache=region_b,
        extra_kv_indices=extra_idx,
        extra_kv_lens=extra_lens,
    )
    # Region A was NOT mutated.
    assert torch.equal(region_a.view(torch.uint8), region_a_orig)
    ref = _ref_sparse_mla_fp32(
        q[0],
        region_a,
        meta.decode_verify.window_indices,
        meta.decode_verify.window_topk_length,
        region_b,
        extra_idx,
        extra_lens,
        sink,
        HEAD_DIM**-0.5,
    )
    torch.testing.assert_close(out[0].float(), ref.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 3. Multi-token decode verify for c2_compress_and_update_state & V41IndexerRunner
# ---------------------------------------------------------------------------


@requires_cuda
def test_c2_compress_multi_token_decode_verify_bitwise_parity():
    """c2_compress_and_update_state with is_decoding=True, max_q > 1 matches
    sequential 1-tok decode."""
    gen = torch.Generator(device='cuda').manual_seed(1001)
    dim = HEAD_DIM
    start_pos = [0, 1, 7, 128, 3]
    q_lens = [6, 6, 3, 1, 5]
    slots = [0, 2, -1, 1, 3]
    kv_lens = [s + q for s, q in zip(start_pos, q_lens)]
    bsz = len(q_lens)

    state_init = torch.randn((4, 2, 2, dim), generator=gen, dtype=torch.float32, device='cuda')
    kvs = [torch.randn((ql, dim), generator=gen, dtype=torch.float32, device='cuda') for ql in q_lens]
    scs = [torch.randn((ql, dim), generator=gen, dtype=torch.float32, device='cuda') for ql in q_lens]

    bo = torch.zeros((bsz, 4), dtype=torch.int32, device='cuda')
    slot_t = torch.tensor(slots, dtype=torch.long, device='cuda')
    meta_v = _make_step_meta(q_lens, kv_lens, bo, slot_t, is_decoding=True)

    st_v = state_init.clone()
    cap_kv = torch.empty((sum(q_lens), dim), dtype=torch.float32, device='cuda')
    cap_sc = torch.empty((sum(q_lens), dim), dtype=torch.float32, device='cuda')
    out_v = c2_compress_and_update_state(
        torch.cat(kvs, dim=0),
        torch.cat(scs, dim=0),
        st_v,
        slot_t,
        meta_v,
        rollback_capture=(cap_kv, cap_sc),
    )
    assert torch.equal(cap_kv, torch.cat(kvs, dim=0))
    assert torch.equal(cap_sc, torch.cat(scs, dim=0))

    st_seq = state_init.clone()
    ref_outs = []
    for b in range(bsz):
        seq_o = []
        for j in range(q_lens[b]):
            meta_1 = _make_step_meta([1], [start_pos[b] + j + 1], bo[b:b + 1], slot_t[b:b + 1], is_decoding=True)
            o1 = c2_compress_and_update_state(kvs[b][j:j + 1], scs[b][j:j + 1], st_seq, slot_t[b:b + 1], meta_1)
            seq_o.append(o1)
        ref_outs.append(torch.cat(seq_o, dim=0))
    out_ref = torch.cat(ref_outs, dim=0)

    assert torch.equal(out_v, out_ref)
    assert torch.equal(st_v, st_seq)


@requires_sm90
@pytest.mark.parametrize('ratio,num_heads', [(1, 32), (2, 32), (2, 16)])
def test_v41_indexer_multi_token_decode_verify_parity(ratio: int, num_heads: int):
    """V41IndexerRunner handles is_decoding=True, max_q > 1 (both
    deep_gemm/WGMMA and Triton fallback)."""
    epb = BLOCK_SIZE // ratio
    q_lens = [6, 3, 1, 5]
    start_pos = [120, 62, 15, 250]
    kv_lens = [s + q for s, q in zip(start_pos, q_lens)]
    bsz = len(q_lens)
    max_blocks = math.ceil(max(kv_lens) / BLOCK_SIZE) + 1
    num_pages = bsz * max_blocks + 4

    idx_cache = _make_packed_index_cache(num_pages, epb, seed=1100 + ratio + num_heads)
    bo = torch.arange(bsz * max_blocks, dtype=torch.int32, device='cuda').view(bsz, max_blocks)
    slot = torch.arange(bsz, dtype=torch.long, device='cuda')

    gen = torch.Generator(device='cuda').manual_seed(1150 + ratio + num_heads)
    qs = [torch.randn((ql, num_heads, INDEX_HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda')
          for ql in q_lens]
    ws = [torch.randn((ql, num_heads), generator=gen, dtype=torch.float32, device='cuda') * 0.3 + 0.5
          for ql in q_lens]

    runner = V41IndexerRunner(index_topk=64, compress_ratio=ratio, num_heads=num_heads, deterministic=True)
    meta_v = _make_step_meta(q_lens, kv_lens, bo, slot, is_decoding=True)
    out_v, _ = runner(torch.cat(qs, dim=0).unsqueeze(0), torch.cat(ws, dim=0).unsqueeze(0), idx_cache, meta_v)

    ref_idx_list = []
    ref_len_list = []
    for b in range(bsz):
        for j in range(q_lens[b]):
            meta_1 = _make_step_meta([1], [start_pos[b] + j + 1], bo[b:b + 1], slot[b:b + 1], is_decoding=True)
            o1, _ = runner(qs[b][j:j + 1].unsqueeze(0), ws[b][j:j + 1].unsqueeze(0), idx_cache, meta_1)
            ref_idx_list.append(o1.indices_in_kvcache)
            ref_len_list.append(o1.topk_length)
    ref_idx = torch.cat(ref_idx_list, dim=0)
    ref_len = torch.cat(ref_len_list, dim=0)

    assert torch.equal(out_v.topk_length, ref_len)
    assert torch.equal(out_v.indices_in_kvcache, ref_idx)


# ---------------------------------------------------------------------------
# 4. Mandatory ordering & bitwise-exact rollback for a in 0..6 (+ CG)
# ---------------------------------------------------------------------------


@requires_sm90
def test_prefill_mandatory_flatten_snapshot_pack_ordering(monkeypatch: pytest.MonkeyPatch):
    """Enforce flatten_v4_kv -> snapshot_window_slots_fp8 ->
    pack_window_tokens_fp8 -> attention."""
    events: list[str] = []
    captured_snaps: list[tuple[torch.Tensor, torch.Tensor]] = []

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=0)
    orig_flatten = runner._flatten_v4_kv
    orig_pack = runner._pack_window_fp8
    orig_fwd = runner.flash_mla.flash_mla_sparse_fwd

    def _spy_flatten(*args, **kwargs):
        events.append('flatten')
        return orig_flatten(*args, **kwargs)

    def _spy_pack(*args, **kwargs):
        events.append('pack')
        return orig_pack(*args, **kwargs)

    def _spy_fwd(*args, **kwargs):
        events.append('attention')
        return orig_fwd(*args, **kwargs)

    runner._flatten_v4_kv = _spy_flatten
    runner._pack_window_fp8 = _spy_pack
    monkeypatch.setattr(runner.flash_mla, 'flash_mla_sparse_fwd', _spy_fwd)

    win_cache = _make_packed_v4_cache(2, WINDOW_SIZE, seed=1201)
    pre_chunk_bytes = win_cache.view(torch.uint8).clone()

    def _snapshot_hook(win_buf, slot_arg, meta_arg):
        events.append('snapshot')
        # Snapshot must observe the unmutated pre-chunk window state!
        assert torch.equal(win_buf.view(torch.uint8), pre_chunk_bytes)
        p, c = snapshot_window_slots_fp8(win_buf, slot_arg, torch.zeros_like(slot_arg), WINDOW_SIZE)
        captured_snaps.append((p, c))

    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    bo = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device='cuda')
    meta = _make_step_meta([8, 12], [72, 140], bo, slot, is_decoding=False, window_snapshot_fn=_snapshot_hook)

    q = torch.randn((1, 20, 8, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
    kv = torch.randn((1, 20, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
    sink = torch.zeros((8, ), dtype=torch.float32, device='cuda')

    runner(q, kv, sink, meta, win_cache, None, slot)
    assert events == ['flatten', 'snapshot', 'pack', 'attention']
    assert len(captured_snaps) == 1
    # Verify post-call window WAS mutated by pack, while snapshot holds pre-chunk state.
    assert not torch.equal(win_cache.view(torch.uint8), pre_chunk_bytes)
    snap_p, snap_c = captured_snaps[0]
    flat_pre = pre_chunk_bytes.view(2, -1)
    assert torch.equal(snap_p, flat_pre[:, :WINDOW_SIZE * 576].view(2, WINDOW_SIZE, 576))
    assert torch.equal(snap_c, flat_pre[:, WINDOW_SIZE * 576:].view(2, WINDOW_SIZE, 8))


@requires_sm89
@pytest.mark.parametrize('ring_cap', [128, 136, 144])
@pytest.mark.parametrize('accepted_all', [0, 1, 2, 3, 4, 5, 6])
def test_v41_spec_rollback_bitwise_exact_all_three_caches(ring_cap: int, accepted_all: int):
    """Rollback/commit of window_kv_fp8 (split [R*576|R*8] + wrap-around), r2
    state, and engram_history is bitwise identical to running only
    ``accepted_lengths`` steps."""
    gen = torch.Generator(device='cuda').manual_seed(1300 + ring_cap + 13 * accepted_all)
    num_win_layers = 4
    num_r2_layers = 3
    num_slots = 8
    hist_w = 3
    max_q = 6

    # Cover edge start_pos values: 0, 1, 2, 125 (wrap 128), 133 (wrap 136), padded slot -1, 255.
    start_pos_list = [0, 1, 2, 125, 133, 40, 255]
    q_lens_list = [6, 6, 6, 6, 6, 6, 6]
    slots_list = [0, 3, 5, 1, 6, -1, 2]
    bsz = len(start_pos_list)

    # Mix per-request accepted lengths on one batch while pinning each accepted_all value.
    accepted_list = [accepted_all if b % 2 == 0 else (accepted_all + b) % (max_q + 1) for b in range(bsz)]

    win_init = torch.randint(0, 256, (num_win_layers, num_slots, ring_cap, PACKED_DIM),
                             generator=gen, dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
    r2_init = torch.randn((num_r2_layers, num_slots, 2, 2, HEAD_DIM), generator=gen,
                          dtype=torch.float32, device='cuda')
    eng_init = torch.full((1, num_slots, hist_w), -1, dtype=torch.int32, device='cuda')
    for b, (sp, sid) in enumerate(zip(start_pos_list, slots_list)):
        if sid < 0:
            continue
        for k in range(hist_w):
            pos = sp - (hist_w - k)
            if pos >= 0:
                eng_init[0, sid, k] = 1000 * b + pos

    verify_kv_bf16 = [
        torch.randn((num_win_layers, max_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.5
        for _ in range(bsz)
    ]
    verify_r2_kv = torch.randn((num_r2_layers, bsz * max_q, HEAD_DIM), generator=gen,
                               dtype=torch.float32, device='cuda')
    verify_r2_sc = torch.randn((num_r2_layers, bsz * max_q, HEAD_DIM), generator=gen,
                               dtype=torch.float32, device='cuda')
    verify_eng_ids = torch.randint(1, 50000, (bsz * max_q, ), generator=gen, dtype=torch.int32, device='cuda')

    slot_t = torch.tensor(slots_list, dtype=torch.long, device='cuda')
    sp_t = torch.tensor(start_pos_list, dtype=torch.long, device='cuda')
    q_t = torch.tensor(q_lens_list, dtype=torch.int32, device='cuda')
    cu_q = torch.arange(bsz + 1, dtype=torch.int32, device='cuda') * max_q
    acc_t = torch.tensor(accepted_list, dtype=torch.int32, device='cuda')

    # --- Speculative transaction path ---
    win_spec = win_init.clone()
    r2_spec = r2_init.clone()
    eng_spec = eng_init.clone()

    tx = begin_v41_spec_transaction(
        slot_t,
        sp_t,
        max_q,
        cu_q_seqlens=cu_q,
        q_seqlens=q_t,
        total_tokens=bsz * max_q,
        window_state_fp8=win_spec,
        r2_state=r2_spec,
        engram_history=eng_spec,
    )

    # Simulate verify forward mutating all 3 caches for all max_q tokens.
    bo = torch.zeros((bsz, 8), dtype=torch.int32, device='cuda')
    meta_v = _make_step_meta(
        q_lens_list,
        [s + q for s, q in zip(start_pos_list, q_lens_list)],
        bo,
        slot_t,
        is_decoding=True,
        ring_storage_capacity=ring_cap,
    )
    for layer in range(num_win_layers):
        kv_l = torch.cat([verify_kv_bf16[b][layer] for b in range(bsz)], dim=0)
        pack_window_tokens_fp8(kv_l, win_spec[layer], meta_v.decode_verify.write_slot, meta_v.decode_verify.write_pos)
    for r2_l in range(num_r2_layers):
        c2_compress_and_update_state(
            verify_r2_kv[r2_l],
            verify_r2_sc[r2_l],
            r2_spec[r2_l],
            slot_t,
            meta_v,
            rollback_capture=tx.r2_layer_capture(r2_l),
        )
    # Corrupt engram history with full max_q speculative update before commit.
    eng_spec[0, slot_t[slot_t >= 0]] = -777

    commit_v41_spec_state(
        acc_t,
        tx,
        window_state_fp8=win_spec,
        r2_state=r2_spec,
        engram_history=eng_spec,
        verify_compressed_ids=verify_eng_ids,
        dead_token_id=-1,
    )

    # --- Ground truth: run ONLY accepted_list[b] sequential 1-token steps ---
    win_ref = win_init.clone()
    r2_ref = r2_init.clone()
    eng_ref = eng_init.clone()

    for b in range(bsz):
        sid = slots_list[b]
        if sid < 0:
            continue
        acc = accepted_list[b]
        sp = start_pos_list[b]
        for j in range(acc):
            abs_p = sp + j
            s1 = torch.tensor([sid], dtype=torch.long, device='cuda')
            p1 = torch.tensor([abs_p % ring_cap], dtype=torch.int32, device='cuda')
            for layer in range(num_win_layers):
                pack_window_tokens_fp8(verify_kv_bf16[b][layer, j:j + 1], win_ref[layer], s1, p1)
            meta_1 = _make_step_meta([1], [abs_p + 1], bo[b:b + 1], s1, is_decoding=True,
                                     ring_storage_capacity=ring_cap)
            tok_i = b * max_q + j
            for r2_l in range(num_r2_layers):
                c2_compress_and_update_state(
                    verify_r2_kv[r2_l, tok_i:tok_i + 1],
                    verify_r2_sc[r2_l, tok_i:tok_i + 1],
                    r2_ref[r2_l],
                    s1,
                    meta_1,
                )
            # Engram history 1-token shift.
            old = eng_ref[0, sid].clone()
            eng_ref[0, sid, :-1] = old[1:]
            eng_ref[0, sid, -1] = verify_eng_ids[tok_i]

    assert torch.equal(win_spec.view(torch.uint8), win_ref.view(torch.uint8))
    assert torch.equal(r2_spec, r2_ref)
    assert torch.equal(eng_spec, eng_ref)


@requires_cuda
def test_v41_spec_rollback_cuda_graph_zero_sync():
    """Begin + verify mutation + commit capture and replay inside a CUDA graph
    with zero sync."""
    bsz, max_q, ring_cap = 4, 6, 136
    num_win_l, num_r2_l, num_slots, hist_w = 2, 2, 6, 3
    win_buf = torch.zeros((num_win_l, num_slots, ring_cap, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    r2_buf = torch.zeros((num_r2_l, num_slots, 2, 2, HEAD_DIM), dtype=torch.float32, device='cuda')
    eng_buf = torch.full((1, num_slots, hist_w), -1, dtype=torch.int32, device='cuda')

    slot = torch.tensor([0, 2, -1, 4], dtype=torch.long, device='cuda')
    sp = torch.tensor([125, 10, 0, 133], dtype=torch.long, device='cuda')
    cu_q = torch.arange(bsz + 1, dtype=torch.int32, device='cuda') * max_q
    acc = torch.tensor([3, 0, 6, 5], dtype=torch.int32, device='cuda')
    v_eng = torch.arange(100, 100 + bsz * max_q, dtype=torch.int32, device='cuda')
    v_kv = torch.randn((num_r2_l, bsz * max_q, HEAD_DIM), dtype=torch.float32, device='cuda')
    v_sc = torch.randn((num_r2_l, bsz * max_q, HEAD_DIM), dtype=torch.float32, device='cuda')

    win_p_snap = torch.empty((num_win_l, bsz, max_q, 576), dtype=torch.uint8, device='cuda')
    win_c_snap = torch.empty((num_win_l, bsz, max_q, 8), dtype=torch.uint8, device='cuda')
    r2_before = torch.empty((num_r2_l, bsz, 2, 2, HEAD_DIM), dtype=torch.float32, device='cuda')
    eng_before = torch.empty((bsz, hist_w), dtype=torch.int32, device='cuda')

    def _run():
        tx = begin_v41_spec_transaction(
            slot,
            sp,
            max_q,
            cu_q_seqlens=cu_q,
            total_tokens=bsz * max_q,
            window_state_fp8=win_buf,
            r2_state=r2_buf,
            engram_history=eng_buf,
            window_payload_buf=win_p_snap,
            window_scales_buf=win_c_snap,
            r2_before_buf=r2_before,
            r2_verify_kv_buf=v_kv,
            r2_verify_score_buf=v_sc,
            engram_before_buf=eng_before,
        )
        commit_v41_spec_state(
            acc,
            tx,
            window_state_fp8=win_buf,
            r2_state=r2_buf,
            engram_history=eng_buf,
            verify_compressed_ids=v_eng,
        )

    for _ in range(2):
        _run()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            _run()

    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 5. Flushed mHC boundary fusions (hc_post_expand_rms_norm / _aux_mean)
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize('num_tokens', [1, 8, 64, 192])
@pytest.mark.parametrize('return_aux_mean', [False, True])
def test_hc_post_expand_rms_norm_and_aux_mean_parity(num_tokens: int, return_aux_mean: bool):
    gen = torch.Generator(device='cuda').manual_seed(1400 + num_tokens + int(return_aux_mean))
    dim = SHIFTED_MHC_5120_DIM
    hc = SHIFTED_MHC_5120_HC
    out = torch.randn((1, num_tokens, dim), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.5
    res = torch.randn((1, num_tokens, hc, dim), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.5
    post = 2.0 * torch.sigmoid(torch.randn((1, num_tokens, hc), generator=gen, dtype=torch.float32, device='cuda'))
    comb = torch.randn((1, num_tokens, hc, hc), generator=gen, dtype=torch.float32, device='cuda').softmax(dim=-1)
    pre = torch.sigmoid(torch.randn((1, num_tokens, hc), generator=gen, dtype=torch.float32, device='cuda')) + 1e-6
    nw = torch.randn((dim, ), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.2 + 1.0

    # Unfused reference
    ref_upd = hc_post_expand(out, res, post, comb, hc)
    ref_red = hc_pre_reduce(ref_upd, pre, hc, out_dtype=torch.bfloat16).float()
    ref_norm = (ref_red * torch.rsqrt(ref_red.pow(2).mean(dim=-1, keepdim=True) + 1e-20) * nw.float()).to(
        torch.bfloat16)
    ref_aux = ref_upd.float().mean(dim=-2).to(torch.bfloat16)

    got = hc_post_expand_rms_norm(out, res, post, comb, pre, nw, rms_norm_eps=1e-20, return_aux_mean=return_aux_mean)
    if return_aux_mean:
        g_upd, g_norm, g_aux = got
        torch.testing.assert_close(g_aux.float(), ref_aux.float(), atol=1e-2, rtol=1e-2)
    else:
        g_upd, g_norm = got
    torch.testing.assert_close(g_upd.float(), ref_upd.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(g_norm.float(), ref_norm.float(), atol=1e-2, rtol=1e-2)

    # Standalone fused hc_post_expand_aux_mean (within 1 BF16 ULP of fused norm kernel).
    g_upd2, g_aux2 = hc_post_expand_aux_mean(out, res, post, comb)
    abs_diff = (g_upd2.float() - g_upd.float()).abs()
    ai = g_upd2.contiguous().view(torch.uint16).to(torch.int32)
    bi = g_upd.contiguous().view(torch.uint16).to(torch.int32)
    ai = torch.where((ai & 0x8000) != 0, 0x8000 - ai, ai)
    bi = torch.where((bi & 0x8000) != 0, 0x8000 - bi, bi)
    ulp = torch.where(abs_diff <= 1e-6, torch.zeros(1, dtype=torch.int32, device=g_upd.device), (ai - bi).abs())
    assert int(ulp.max().item()) <= 1
    assert abs_diff.mean().item() < 1e-6
    torch.testing.assert_close(g_aux2.float(), ref_aux.float(), atol=1e-2, rtol=1e-2)


@requires_sm90
@pytest.mark.parametrize('num_heads', [8, 64])
def test_v41_attention_runner_verify_cuda_graph_zero_sync(num_heads: int):
    """V41AttentionRunner multi-token verify (s_q=6) captures & replays in CUDA
    Graph with 0 sync."""
    if num_heads < 64:
        warmup_v41_sparse_mla_cute('cuda', heads=(num_heads,))
    bsz, s_q, ring_cap = 4, 6, 136
    tokens = bsz * s_q
    q_lens = [s_q] * bsz
    kv_lens = [132, 64, 200, 128]
    slot = torch.tensor([0, 1, 2, -1], dtype=torch.long, device='cuda')
    bo = torch.arange(bsz * 4, dtype=torch.int32, device='cuda').view(bsz, 4)

    win = _make_packed_v4_cache(4, ring_cap, seed=1501 + num_heads)
    comp = _make_packed_v4_cache(bsz * 4, BLOCK_SIZE, seed=1502 + num_heads)
    q = torch.randn((1, tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
    kv = torch.randn((1, tokens, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.3
    sink = torch.randn((num_heads, ), dtype=torch.float32, device='cuda') * 0.3

    meta = _make_step_meta(q_lens, kv_lens, bo, slot, is_decoding=True, ring_storage_capacity=ring_cap)
    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)

    for _ in range(2):
        runner(q, kv, sink, meta, win, comp, slot)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            out_g = runner(q, kv, sink, meta, win, comp, slot)

    q.copy_(torch.randn_like(q) * 0.3)
    kv.copy_(torch.randn_like(kv) * 0.3)
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    ref = runner(q, kv, sink, meta, win, comp, slot)
    assert torch.equal(out_g, ref)


@requires_sm89
def test_v41_spec_rollback_packed_state_cache_layout():
    """PackedStateCacheLayout permuted [L, S, R, 584] views work in rollback,
    scratch copy, and CG."""
    from lmdeploy.pytorch.engine.cache_engine.layout import PackedStateCacheLayout
    from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec, LayerRowMap
    from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
    from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import copy_window_ring_to_scratch_fp8

    num_win_layers = 4
    num_r2_layers = 2
    num_slots = 8
    ring_cap = 136
    hist_w = 3
    dim = 64

    specs = (
        CacheTensorSpec(
            name='v41_window_kv_fp8',
            desc=CacheDesc(shape=[num_win_layers, ring_cap, PACKED_DIM], dtype=torch.float8_e4m3fn),
            layer_rows=LayerRowMap.build('v41_window_kv_fp8', range(num_win_layers)),
            store_cacheable=True,
        ),
        CacheTensorSpec(
            name='v41_compress_state_r2',
            desc=CacheDesc(shape=[num_r2_layers, 2, 2, dim], dtype=torch.float32),
            layer_rows=LayerRowMap.build('v41_compress_state_r2', range(num_r2_layers)),
            store_cacheable=True,
        ),
        CacheTensorSpec(
            name='v41_engram_history',
            desc=CacheDesc(shape=[1, hist_w], dtype=torch.int64),
            layer_rows=LayerRowMap.build('v41_engram_history', (0, )),
            store_cacheable=True,
        ),
    )
    alloc = PackedStateCacheLayout(specs).allocate(num_slots, device='cuda')
    win_packed, r2_packed, eng_packed = alloc.tensor_views

    # Confirm non-contiguous outer (L, S) layout matching --enable-prefix-caching StateCacheEngine.
    assert not win_packed.is_contiguous()
    assert win_packed.shape == (num_win_layers, num_slots, ring_cap, PACKED_DIM)
    assert win_packed.stride(2) == PACKED_DIM and win_packed.stride(3) == 1
    assert not r2_packed.is_contiguous() and not eng_packed.is_contiguous()

    gen = torch.Generator(device='cuda').manual_seed(2026)
    win_init_u8 = torch.randint(0, 256, win_packed.shape, generator=gen, dtype=torch.uint8, device='cuda')
    win_packed.view(torch.uint8).copy_(win_init_u8)
    r2_init = torch.randn(r2_packed.shape, generator=gen, dtype=torch.float32, device='cuda')
    r2_packed.copy_(r2_init)
    eng_init = torch.randint(0, 1000, eng_packed.shape, generator=gen, dtype=torch.int64, device='cuda')
    eng_packed.copy_(eng_init)

    # Also keep an independent contiguous copy as reference.
    win_contig = win_init_u8.view(torch.float8_e4m3fn).clone()
    r2_contig = r2_init.clone()
    eng_contig = eng_init.clone()

    slots = torch.tensor([0, 3, -1, 5], dtype=torch.long, device='cuda')
    start_pos = torch.tensor([133, 2, 10, 0], dtype=torch.long, device='cuda')
    accepted = torch.tensor([2, 0, 3, 6], dtype=torch.int32, device='cuda')
    max_q = 6
    bsz = slots.numel()

    tx_p = begin_v41_spec_transaction(
        slots, start_pos, max_q,
        window_state_fp8=win_packed, r2_state=r2_packed, engram_history=eng_packed,
    )
    tx_c = begin_v41_spec_transaction(
        slots, start_pos, max_q,
        window_state_fp8=win_contig, r2_state=r2_contig, engram_history=eng_contig,
    )
    valid_b = torch.tensor([0, 1, 3], dtype=torch.long, device='cuda')
    assert torch.equal(tx_p.window_payload_snap[:, valid_b], tx_c.window_payload_snap[:, valid_b])
    assert torch.equal(tx_p.window_scales_snap[:, valid_b], tx_c.window_scales_snap[:, valid_b])
    assert torch.equal(tx_p.r2_before_state[:, valid_b], tx_c.r2_before_state[:, valid_b])
    assert torch.equal(tx_p.engram_before_history[valid_b], tx_c.engram_before_history[valid_b])

    # Exercise 3D layer slice pack_window_tokens_fp8, scratch copy, and flatten_v4_kv on non-contiguous layout.
    kv_tok = torch.randn((bsz * max_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.3
    tok_slots = slots.repeat_interleave(max_q)
    tok_pos = (start_pos.unsqueeze(1) + torch.arange(max_q, device='cuda').unsqueeze(0)).reshape(-1) % ring_cap
    for l_idx in range(num_win_layers):
        sc_p_buf = torch.zeros((bsz, ring_cap, PACKED_DIM), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
        sc_c_buf = torch.zeros((bsz, ring_cap, PACKED_DIM), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
        sc_p = copy_window_ring_to_scratch_fp8(
            win_packed[l_idx], slots, start_pos, WINDOW_SIZE, ring_cap, out=sc_p_buf)
        sc_c = copy_window_ring_to_scratch_fp8(
            win_contig[l_idx], slots, start_pos, WINDOW_SIZE, ring_cap, out=sc_c_buf)
        assert torch.equal(sc_p.view(torch.uint8), sc_c.view(torch.uint8))
        pack_window_tokens_fp8(kv_tok, win_packed[l_idx], tok_slots, tok_pos)
        pack_window_tokens_fp8(kv_tok, win_contig[l_idx], tok_slots, tok_pos)

    bo = torch.zeros((bsz, 4), dtype=torch.int32, device='cuda')
    kv_l = (start_pos + max_q).to(torch.int32)
    q_l = torch.full((bsz, ), max_q, dtype=torch.int32, device='cuda')
    cu_q = torch.arange(bsz + 1, dtype=torch.int32, device='cuda') * max_q
    fk_p, cu_k_p = flatten_v4_kv(win_packed[0], bo, kv_l, WINDOW_SIZE, 0, bsz * (WINDOW_SIZE + max_q),
                                 WINDOW_SIZE + max_q, cu_q_seqlens=cu_q, slot=slots, raw_kv=kv_tok,
                                 raw_kv_lens=q_l, start_pos=start_pos)
    fk_c, cu_k_c = flatten_v4_kv(win_contig[0], bo, kv_l, WINDOW_SIZE, 0, bsz * (WINDOW_SIZE + max_q),
                                 WINDOW_SIZE + max_q, cu_q_seqlens=cu_q, slot=slots, raw_kv=kv_tok,
                                 raw_kv_lens=q_l, start_pos=start_pos)
    assert torch.equal(cu_k_p, cu_k_c)
    n_flat = int(cu_k_p[-1].item())
    assert torch.equal(fk_p[:n_flat].view(torch.uint16), fk_c[:n_flat].view(torch.uint16))

    # Commit/rollback must be bitwise identical across all 3 packed caches and CUDA-graph safe.
    v_kv = torch.randn((num_r2_layers, bsz * max_q, dim), generator=gen, dtype=torch.float32, device='cuda')
    v_sc = torch.randn((num_r2_layers, bsz * max_q, dim), generator=gen, dtype=torch.float32, device='cuda')
    v_ids = torch.randint(10, 500, (bsz * max_q, ), generator=gen, dtype=torch.int64, device='cuda')
    tx_p.r2_verify_kv.copy_(v_kv)
    tx_p.r2_verify_score.copy_(v_sc)
    tx_c.r2_verify_kv.copy_(v_kv)
    tx_c.r2_verify_score.copy_(v_sc)

    commit_v41_spec_state(
        accepted, tx_p,
        window_state_fp8=win_packed, r2_state=r2_packed, engram_history=eng_packed,
        verify_compressed_ids=v_ids,
    )
    commit_v41_spec_state(
        accepted, tx_c,
        window_state_fp8=win_contig, r2_state=r2_contig, engram_history=eng_contig,
        verify_compressed_ids=v_ids,
    )
    assert torch.equal(win_packed.view(torch.uint8), win_contig.view(torch.uint8))
    assert torch.equal(r2_packed, r2_contig)
    assert torch.equal(eng_packed, eng_contig)

    # Verify zero-sync CUDA graph capture of begin_v41_spec_transaction on PackedStateCacheLayout.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            tx_g = begin_v41_spec_transaction(
                slots, start_pos, max_q,
                window_state_fp8=win_packed, r2_state=r2_packed, engram_history=eng_packed,
                total_tokens=bsz * max_q,
            )
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()
    tx_ref = begin_v41_spec_transaction(
        slots, start_pos, max_q,
        window_state_fp8=win_packed, r2_state=r2_packed, engram_history=eng_packed,
        total_tokens=bsz * max_q,
    )
    assert torch.equal(tx_g.window_payload_snap[:, valid_b], tx_ref.window_payload_snap[:, valid_b])
    assert torch.equal(tx_g.window_scales_snap[:, valid_b], tx_ref.window_scales_snap[:, valid_b])
    assert torch.equal(tx_g.r2_before_state[:, valid_b], tx_ref.r2_before_state[:, valid_b])
    assert torch.equal(tx_g.engram_before_history[valid_b], tx_ref.engram_before_history[valid_b])


@requires_sm89
def test_dual_pack_window_and_tiled_scratch_copy_parity():
    """Fused dual-dst pack_window_tokens_fp8 and ROWS_PER_CTA=4 scratch copy
    match reference bitwise."""
    from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import copy_window_ring_to_scratch_fp8

    gen = torch.Generator(device='cuda').manual_seed(3030)
    num_tokens = 24
    kv = torch.randn((num_tokens, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.4
    dst1_fused = torch.zeros((8, 134, PACKED_DIM), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
    dst2_fused = torch.zeros((10, 128, PACKED_DIM), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
    dst1_ref = dst1_fused.clone()
    dst2_ref = dst2_fused.clone()

    # Mix valid slots, -1 padded slots, and independent valid/invalid combinations across dst1 vs dst2.
    slot1 = torch.tensor([0, 1, -1, 2, 3, -1] * 4, dtype=torch.int32, device='cuda')
    pos1 = torch.arange(num_tokens, dtype=torch.int32, device='cuda') % 134
    slot2 = torch.tensor([5, -1, 6, 7, -1, -1] * 4, dtype=torch.int32, device='cuda')
    pos2 = (torch.arange(num_tokens, dtype=torch.int32, device='cuda') + 120) % 128

    pack_window_tokens_fp8(kv, dst1_fused, slot1, pos1, dst2_cache=dst2_fused, slot2=slot2, positions2=pos2)
    pack_window_tokens_fp8(kv, dst1_ref, slot1, pos1)
    pack_window_tokens_fp8(kv, dst2_ref, slot2, pos2)
    assert torch.equal(dst1_fused.view(torch.uint8), dst1_ref.view(torch.uint8))
    assert torch.equal(dst2_fused.view(torch.uint8), dst2_ref.view(torch.uint8))

    # Exercise ROWS_PER_CTA=4 path (bsz >= 16) vs CPU reference across wrap-around and -1 slots.
    bsz = 20
    src_cap, dst_cap = 128, 134
    win_src = torch.randint(0, 256, (bsz + 2, src_cap, PACKED_DIM), generator=gen, dtype=torch.uint8,
                            device='cuda').view(torch.float8_e4m3fn)
    slots_b = torch.tensor([i if i % 5 != 2 else -1 for i in range(bsz)], dtype=torch.long, device='cuda')
    sp_b = torch.tensor([0, 1, 2, 125, 127, 128, 133, 255, 64, 199] * 2, dtype=torch.long, device='cuda')
    out_gpu = torch.zeros((bsz, dst_cap, PACKED_DIM), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
    copy_window_ring_to_scratch_fp8(win_src, slots_b, sp_b, WINDOW_SIZE, dst_cap, out=out_gpu)
    out_cpu = torch.zeros((bsz, dst_cap, PACKED_DIM), dtype=torch.uint8).view(torch.float8_e4m3fn)
    copy_window_ring_to_scratch_fp8(win_src.cpu(), slots_b.cpu(), sp_b.cpu(), WINDOW_SIZE, dst_cap, out=out_cpu)
    assert torch.equal(out_gpu.view(torch.uint8).cpu(), out_cpu.view(torch.uint8))
