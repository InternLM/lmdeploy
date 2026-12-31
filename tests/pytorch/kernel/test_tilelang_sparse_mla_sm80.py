# Copyright (c) OpenMMLab. All rights reserved.
"""SM80 (and newer) coverage for the TileLang SparseMLA kernels.

Covers PR-C3 (DESIGN §2.2):
1. the 576 kernel runs on SM80 with the adaptive ``num_stages`` choice and
   matches an FP32 reference,
2. the NoPE ``head_dim=512`` variant (GLM-5.3) matches the same reference,
3. a page-major strided ``as_strided`` KV storage with index mapping is
   bit-identical to contiguous storage,
4. ``TileLangSparseMLAImpl._decoding_sparse_bf16`` accepts a strided
   page-major cache (page stride > payload) without copying the pool.
"""
import pytest
import torch

pytest.importorskip('tilelang')

from lmdeploy.pytorch.kernels.cuda.tilelang_sparse_mla import (  # noqa: E402
    _HEAD_DIM,
    _NOPE_HEAD_DIM,
    _VALUE_DIM,
    _launch,
    _resolve_num_stages,
    tilelang_sparse_mla_forward,
)

DEVICE = 'cuda:0'


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip('TileLang SparseMLA kernels require CUDA')


def _reference(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor,
               head_dim: int) -> torch.Tensor:
    """FP32 masked softmax reference over selected KV rows."""
    scale = head_dim ** -0.5
    batch, seq_len, heads, dim = q.shape
    out = torch.empty(batch, seq_len, heads, _VALUE_DIM, dtype=torch.float32, device=q.device)
    for b in range(batch):
        for s in range(seq_len):
            idx = indices[b, s].long()
            valid = idx >= 0
            rows = kv[b, idx[valid].clamp_min(0), 0].float()
            scores = torch.einsum('hd,kd->hk', q[b, s].float(), rows) * scale
            scores = scores.masked_fill(~valid[None, :], float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            out[b, s] = torch.einsum('hk,kd->hd', probs, rows[:, :_VALUE_DIM])
    return out


def _make_inputs(heads, head_dim, topk, seq_len=1, batch=2, kv_len=None, seed=0):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    kv_len = kv_len or topk
    q = torch.randn(batch, seq_len, heads, head_dim, generator=gen,
                    dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    kv = torch.randn(batch, kv_len, 1, head_dim, generator=gen,
                     dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    indices = torch.stack([
        torch.randperm(kv_len, generator=gen, device=DEVICE)[:topk] for _ in range(batch)
    ]).to(torch.int32)[:, None, :]
    return q, kv, indices


def _assert_matches_reference(heads, head_dim, topk):
    _require_cuda()
    q, kv, indices = _make_inputs(heads, head_dim, topk)
    out = _launch(q, kv, indices[:, None], head_dim ** -0.5)
    ref = _reference(q, kv, indices, head_dim)
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=2e-2)


def test_num_stages_adaptive_on_sm80():
    """Stage choice follows the device shared-memory opt-in budget."""
    _require_cuda()
    major = torch.cuda.get_device_properties(0).major
    stages = _resolve_num_stages()
    if major < 9:
        # SM80: the measured 2-stage footprint (167,936 B) exceeds the
        # 166,912 B opt-in budget, so the kernel must fall back to 1 stage.
        assert stages == 1
    else:
        assert stages == 2


def test_head_dim_576_matches_reference_sm80():
    _assert_matches_reference(heads=16, head_dim=_HEAD_DIM, topk=128)


@pytest.mark.parametrize('heads', [16, 64])
def test_nope_head_dim_512_matches_reference(heads):
    _assert_matches_reference(heads=heads, head_dim=_NOPE_HEAD_DIM, topk=128)


def test_strided_page_major_storage_bit_identical():
    """Page-major strided storage with mapped indices == contiguous storage."""
    _require_cuda()
    heads, head_dim, topk = 16, _NOPE_HEAD_DIM, 128
    num_blocks, block_size, layers = 16, 64, 4
    batch = 2
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    q = torch.randn(batch, heads, head_dim, generator=gen,
                    dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    logical = torch.randint(0, num_blocks * block_size, (batch, topk),
                            generator=gen, dtype=torch.int64, device=DEVICE)
    logical[:, -8:] = -1
    b_ids = torch.stack([
        torch.randperm(num_blocks, generator=gen, device=DEVICE)[:num_blocks // 2]
        for _ in range(batch)
    ])
    block_offsets = torch.cat([b_ids, b_ids], dim=1)  # each request owns 2 pages
    pages = block_offsets.gather(1, (logical // block_size).clamp_min(0))
    rem = logical % block_size

    # Contiguous KV pool, flattened into a single batch (per-token KV rows).
    kv_contig = torch.randn(num_blocks, block_size, 1, head_dim, generator=gen,
                            dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    flat_contig = kv_contig.view(-1, 1, head_dim)
    idx_contig = (pages * block_size + rem).to(torch.int32)
    idx_contig = torch.where(logical < 0, torch.full_like(idx_contig, -1), idx_contig)
    out_contig = _launch(q[None], flat_contig[None], idx_contig[:, None, :][None],
                         head_dim ** -0.5)[0]

    # Page-major strided pool: pages stride by `layers` page payloads.
    page_stride = layers * block_size * head_dim
    buf = torch.randn(num_blocks * page_stride, generator=gen,
                      dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    kv_strided = torch.as_strided(buf, (num_blocks, block_size, 1, head_dim),
                                  (page_stride, head_dim, head_dim, 1))
    kv_strided.copy_(kv_contig)
    token_offsets = pages * page_stride + rem * head_dim
    index_stride = 64
    idx_strided = (token_offsets // index_stride).to(torch.int32)
    idx_strided = torch.where(logical < 0, torch.full_like(idx_strided, -1), idx_strided)
    last_token_offset = ((num_blocks - 1) * page_stride + (block_size - 1) * head_dim)
    storage_rows = last_token_offset // index_stride + 1
    storage_k = kv_strided.as_strided((storage_rows, 1, head_dim),
                                      (index_stride, head_dim, 1))
    out_strided = _launch(q[None], storage_k[None], idx_strided[:, None, :][None],
                          head_dim ** -0.5)[0]

    assert torch.equal(out_strided, out_contig)


def test_decoding_sparse_bf16_strided_cache_matches_contiguous(monkeypatch):
    """`_decoding_sparse_bf16` on a strided page-major cache: no raise, and
    bit-identical output to the equivalent contiguous run."""
    _require_cuda()
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import (
        FlashMLAIndexMapper,
        TileLangSparseMLAImpl,
    )

    heads, head_dim = 16, _NOPE_HEAD_DIM
    block_size, topk = 64, 128
    num_pages = 16
    layers = 3
    batch, query_len = 2, 1
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    impl = object.__new__(TileLangSparseMLAImpl)
    impl.scale = head_dim ** -0.5
    impl.index_mapper = FlashMLAIndexMapper()
    impl._tilelang_sparse_mla_forward = tilelang_sparse_mla_forward

    query = torch.randn(batch * query_len, heads, head_dim, generator=gen,
                        dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    nsa_indices = torch.stack([
        torch.randperm(num_pages * block_size, generator=gen, device=DEVICE)[:topk]
        for _ in range(batch * query_len)
    ]).to(torch.int32)
    nsa_indices[1, -8:] = -1
    block_offsets = torch.stack([
        torch.randperm(num_pages, generator=gen, device=DEVICE)[:num_pages] for _ in range(batch)
    ]).to(torch.int32)
    metadata = SimpleNamespace(
        is_decoding=True,
        q_seqlens=torch.full((batch, ), query_len, dtype=torch.int32, device=DEVICE),
        block_offsets=block_offsets,
    )

    # Contiguous cache.
    k_contig = torch.randn(num_pages, block_size, 1, head_dim, generator=gen,
                           dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    out_contig = impl._decoding_sparse_bf16(query, k_contig, nsa_indices, metadata)

    # Page-major strided cache (page stride > payload) over a shared buffer.
    page_stride = layers * block_size * head_dim
    buf = torch.randn(num_pages * page_stride, generator=gen,
                      dtype=torch.float32, device=DEVICE).to(torch.bfloat16)
    k_strided = torch.as_strided(buf, (num_pages, block_size, 1, head_dim),
                                 (page_stride, head_dim, head_dim, 1))
    # Copy the contiguous payload into the strided pages so both runs see
    # identical values.
    k_strided.copy_(k_contig)
    out_strided = impl._decoding_sparse_bf16(query, k_strided, nsa_indices, metadata)

    assert out_strided.shape == out_contig.shape
    assert torch.equal(out_strided, out_contig)
