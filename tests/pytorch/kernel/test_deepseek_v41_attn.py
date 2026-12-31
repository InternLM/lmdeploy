# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and parity tests for DeepSeek-V4.1 attention, compressor, and
indexer."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.kernels.cuda import v41_indexer as v41_indexer_mod
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
from lmdeploy.pytorch.kernels.cuda.v41_indexer import V41IndexerRunner, select_candidate_blocks

_HAS_CUDA_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
_HAS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
cuda_fp8 = pytest.mark.skipif(not _HAS_CUDA_FP8, reason='CUDA SM89+ required for Triton fp8e4nv kernels')
cuda_sm90 = pytest.mark.skipif(not _HAS_SM90, reason='CUDA SM90+ required for FlashMLA FP8 / Hopper kernels')

WINDOW_SIZE = 128
BLOCK_SIZE = consts.V41_BLOCK_SIZE
HEAD_DIM = 512
INDEX_HEAD_DIM = 128
PACKED_DIM = consts.V4_PACKED_TOKEN_DIM


def _make_step_meta(
    q_seqlens: list[int],
    kv_seqlens: list[int],
    block_offsets: torch.Tensor,
    slot: torch.Tensor,
    is_decoding: bool,
    window_size: int = WINDOW_SIZE,
    block_size: int = BLOCK_SIZE,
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
    step_ctx = SimpleNamespace(
        is_decoding=is_decoding,
        cache_config=SimpleNamespace(block_size=block_size, num_gpu_blocks=max(int(block_offsets.max().item()) + 2, 4)
                                     if block_offsets.numel() > 0 else 0),
        max_kv_seqlen=max(kv_seqlens) if kv_seqlens else 0,
        max_q_seqlen=max(q_seqlens) if q_seqlens else 0,
        sum_kv_seqlen=sum(kv_seqlens),
    )
    # These reference fixtures allocate legacy W-row caches.
    return V41AttentionMetadata.from_step_context(
        attn_meta, step_ctx, window_size=window_size, slot=slot, ring_storage_capacity=window_size)


def _dequant_v4_fp8_584(cache: torch.Tensor) -> torch.Tensor:
    """Dequantize [..., entries, 584] V4 FlashMLA FP8 layout to float32 [...,
    entries, 512]."""
    orig_prefix = cache.shape[:-2]
    entries = cache.size(-2)
    flat = cache.reshape(-1, entries * PACKED_DIM)
    nr_bytes = entries * 576
    nr = flat[:, :nr_bytes].view(-1, entries, 576)
    nope_fp8 = nr[:, :, :448].to(torch.float32).view(-1, entries, 7, 64)
    rope_bf16 = nr[:, :, 448:].view(torch.bfloat16).to(torch.float32)
    sc_u8 = flat[:, nr_bytes:].view(-1, entries, 8)[:, :, :7].view(torch.uint8).to(torch.int32)
    sc_f32 = (sc_u8 << 23).view(torch.float32).unsqueeze(-1)
    nope = (nope_fp8 * sc_f32).reshape(-1, entries, 448)
    out = torch.cat([nope, rope_bf16], dim=-1)
    return out.view(*orig_prefix, entries, 512)


def _ref_c2_pool(kv: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Exact reference matching meta/inference/model.py:Compressor
    (ratio=2)."""
    L = kv.size(0)
    n_pairs = L // 2
    if n_pairs == 0:
        return torch.empty((0, kv.size(1)), dtype=torch.bfloat16, device=kv.device)
    kv_p = kv[:2 * n_pairs].float().view(n_pairs, 2, -1)
    sc_p = score[:2 * n_pairs].float().view(n_pairs, 2, -1)
    pooled = (kv_p * sc_p.softmax(dim=1)).sum(dim=1)
    return pooled.to(torch.bfloat16)


def _ref_select_candidate_mask(logits: torch.Tensor, compress_lens: torch.Tensor | int,
                               topk_blocks: int, block_size: int) -> torch.Tensor:
    """Exact copy of meta/inference/model.py:select_candidate_blocks."""
    width = logits.size(-1)
    scores = F.pad(logits.float(), (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    if num_blocks == 0 or topk_blocks == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    last = (compress_lens - 1) // block_size
    blk = torch.arange(num_blocks, device=logits.device)
    scores = scores.masked_fill(blk == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _ref_sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
                     scale: float = HEAD_DIM**-0.5) -> torch.Tensor:
    """Single-query FP32 reference: q [H, D], kv [M, D], attn_sink [H] -> [H, D]."""
    qf = q.float()
    if kv.size(0) == 0:
        return torch.zeros_like(qf)
    kvf = kv.float()
    logits = (qf @ kvf.T) * scale
    logits_s = torch.cat([logits, attn_sink.float().unsqueeze(-1)], dim=-1)
    probs = logits_s.softmax(dim=-1)[:, :-1]
    return probs @ kvf


def _assert_left_packed(indices: torch.Tensor, lengths: torch.Tensor) -> None:
    """Assert every row has >= 0 in [:length] and -1 in [length:]."""
    for r in range(indices.size(0)):
        n = int(lengths[r].item())
        row = indices[r]
        assert (row[:n] >= 0).all(), f'row {r} has -1 before length {n}: {row[:n + 4]}'
        assert (row[n:] == -1).all(), f'row {r} has valid entry at/after length {n}: {row[max(0, n - 2):n + 8]}'


def _load_official_compressor_ref():
    """Load Compressor class from meta/inference/model.py if available."""
    meta_root = os.environ.get('LMDEPLOY_DSV41_TEST_META')
    for path in (
        f'{meta_root}/inference/model.py' if meta_root else None,
        '/work/scratch/meta/inference/model.py',
        '/work/artifacts/meta/inference/model.py',
        '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta/inference/model.py',
    ):
        if path and os.path.isfile(path):
            import sys
            inf_dir = os.path.dirname(path)
            inserted = inf_dir not in sys.path
            if inserted:
                sys.path.insert(0, inf_dir)
            # Pytest may register tests/pytorch/kernel (or similar) under 'kernel'.
            shadow_names = ('kernel', 'engram', 'vision', 'image_processor')
            saved = {k: sys.modules.pop(k) for k in shadow_names if k in sys.modules}
            spec = importlib.util.spec_from_file_location('_v41_meta_model_ref', path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
                return mod
            except Exception:
                sys.modules.pop(spec.name, None)
                return None
            finally:
                for k in shadow_names:
                    sys.modules.pop(k, None)
                sys.modules.update(saved)
                if inserted and inf_dir in sys.path:
                    sys.path.remove(inf_dir)
    return None


# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------


def test_v41_constants():
    assert consts.V41_BLOCK_SIZE == 64
    assert consts.V41_WINDOW_KV_CACHE_NAME == 'v41_window_kv_fp8'
    assert consts.V41_COMPRESSED_KV_R1_CACHE_NAME == 'v41_compressed_kv_r1_fp8'
    assert consts.V41_COMPRESSED_KV_R2_CACHE_NAME == 'v41_compressed_kv_r2_fp8'
    assert consts.V41_INDEX_KV_R1_CACHE_NAME == 'v41_index_kv_r1'
    assert consts.V41_INDEX_KV_R2_CACHE_NAME == 'v41_index_kv_r2'
    assert consts.V41_COMPRESS_STATE_R2_CACHE_NAME == 'v41_compress_state_r2'
    assert consts.V41_ENGRAM_HISTORY_CACHE_NAME == 'v41_engram_history'


# ---------------------------------------------------------------------------
# 2. fill_compressed_kv explicit is_decoding + r=1/r=2 addressing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('ratio', [1, 2])
@cuda_fp8
def test_fill_compressed_kv_explicit_is_decoding_t_eq_b(ratio: int):
    """When T == B (e.g. q_seqlens=[2, 0]), explicit is_decoding=False avoids
    misrouting."""
    torch.manual_seed(10 + ratio)
    epb = BLOCK_SIZE // ratio
    fp8_cache = torch.zeros((4, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    ckv = torch.randn((2, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    cu_q = torch.tensor([0, 2, 2], dtype=torch.int32, device='cuda')
    kv_lens = torch.tensor([2, 0], dtype=torch.int32, device='cuda')
    bo = torch.tensor([[3], [1]], dtype=torch.int32, device='cuda')

    fill_compressed_kv(
        ckv, None, cu_q, kv_lens, bo,
        compress_ratio=ratio, block_size=BLOCK_SIZE, max_seqlen_q=2,
        fp8_cache=fp8_cache, is_decoding=False,
    )
    deq = _dequant_v4_fp8_584(fp8_cache)
    if ratio == 1:
        assert torch.allclose(deq[3, 0, 448:], ckv[0, 448:].float(), atol=0, rtol=0)
        assert torch.allclose(deq[3, 1, 448:], ckv[1, 448:].float(), atol=0, rtol=0)
    else:
        assert torch.allclose(deq[3, 0, 448:], ckv[1, 448:].float(), atol=0, rtol=0)
    # Block 1 (seq 1 with seqlen=0) must remain untouched.
    assert (fp8_cache[1].view(torch.uint8) == 0).all()


@pytest.mark.parametrize('start_pos', [0, 1, 2, 3, 62, 63, 64, 65])
@cuda_fp8
def test_fill_compressed_kv_single_token_prefill_chunk_r2(start_pos: int):
    """1-token prefill chunk with is_decoding=False writes only on odd
    start_pos."""
    torch.manual_seed(100 + start_pos)
    epb = BLOCK_SIZE // 2  # 32
    fp8_cache = torch.zeros((4, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    idx_cache = torch.zeros((4, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    k_vals, k_scales = _get_v4_packed_index_cache_views(idx_cache, INDEX_HEAD_DIM)

    ckv = torch.randn((1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') + 2.0
    ik = torch.randn((1, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') + 2.0
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    kv_lens = torch.tensor([start_pos + 1], dtype=torch.int32, device='cuda')
    bo = torch.tensor([[2, 1]], dtype=torch.int32, device='cuda')

    fill_compressed_kv(ckv, None, cu_q, kv_lens, bo, 2, BLOCK_SIZE, 1, fp8_cache=fp8_cache, is_decoding=False)
    fill_compressed_kv(ik, k_vals, cu_q, kv_lens, bo, 2, BLOCK_SIZE, 1, kv_scale_cache=k_scales, is_decoding=False)

    if start_pos % 2 == 0:
        assert (fp8_cache.view(torch.uint8) == 0).all()
        assert (idx_cache == 0).all()
    else:
        p = start_pos // 2
        phys = int(bo[0, (p * 2) // BLOCK_SIZE].item())
        off = p % epb
        deq = _dequant_v4_fp8_584(fp8_cache)
        assert torch.allclose(deq[phys, off, 448:], ckv[0, 448:].float(), atol=0, rtol=0)
        assert k_scales[phys, off, 0].item() > 0


# ---------------------------------------------------------------------------
# 3. c2_compress_and_update_state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('length', [1, 2, 3, 7, 8, 9, 127, 128, 129, 255, 256, 257])
@cuda
def test_c2_compress_full_vs_chunked_vs_decode(length: int):
    torch.manual_seed(1000 + length)
    gen = torch.Generator(device='cpu').manual_seed(2000 + length)
    kv = torch.randn((length, HEAD_DIM), dtype=torch.float32, device='cuda') * 3.0
    score = torch.randn((length, HEAD_DIM), dtype=torch.float32, device='cuda') * 4.0
    ref = _ref_c2_pool(kv, score)
    n_pairs = length // 2
    slot = torch.tensor([1], dtype=torch.long, device='cuda')
    bo = torch.zeros((1, max(math.ceil(length / BLOCK_SIZE), 1)), dtype=torch.int32, device='cuda')

    # (a) Full prefill
    state_full = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    meta_full = _make_step_meta([length], [length], bo, slot, is_decoding=False)
    out_full = c2_compress_and_update_state(kv, score, state_full, slot, meta_full)
    assert out_full.dtype == torch.bfloat16
    assert out_full.shape == (length, HEAD_DIM)
    assert torch.isfinite(out_full).all()
    if n_pairs > 0:
        torch.testing.assert_close(out_full[1::2].float(), ref.float(), atol=0.05, rtol=1e-2)
    assert (out_full[0::2] == 0).all()

    # (b) Random odd-biased chunked prefill (including 1-token chunks with is_decoding=False)
    state_chk = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    chunks = []
    pos = 0
    while pos < length:
        c = int(torch.randint(1, 8, (1, ), generator=gen).item())
        c = min(c, length - pos)
        chunks.append((pos, c))
        pos += c
    emitted_chk = []
    for start, c in chunks:
        meta_c = _make_step_meta([c], [start + c], bo, slot, is_decoding=False)
        out_c = c2_compress_and_update_state(kv[start:start + c], score[start:start + c], state_chk, slot, meta_c)
        assert torch.isfinite(out_c).all()
        for i in range(c):
            if (start + i) % 2 == 1:
                emitted_chk.append(out_c[i])
            else:
                assert (out_c[i] == 0).all()
    assert len(emitted_chk) == n_pairs
    if n_pairs > 0:
        torch.testing.assert_close(torch.stack(emitted_chk, dim=0), out_full[1::2], atol=0, rtol=0)

    # (c) 1-token-at-a-time decode
    state_dec = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    emitted_dec = []
    for p in range(length):
        meta_d = _make_step_meta([1], [p + 1], bo, slot, is_decoding=True)
        out_d = c2_compress_and_update_state(kv[p:p + 1], score[p:p + 1], state_dec, slot, meta_d)
        if p % 2 == 1:
            emitted_dec.append(out_d[0])
        else:
            assert (out_d[0] == 0).all()
    assert len(emitted_dec) == n_pairs
    if n_pairs > 0:
        torch.testing.assert_close(torch.stack(emitted_dec, dim=0), out_full[1::2], atol=0, rtol=0)
    # Trailing state matches identically across full / chunked / decode
    torch.testing.assert_close(state_chk[1, :, (length - 1) & 1], state_full[1, :, (length - 1) & 1], atol=0, rtol=0)
    torch.testing.assert_close(state_dec[1, :, (length - 1) & 1], state_full[1, :, (length - 1) & 1], atol=0, rtol=0)


@cuda
def test_c2_compress_multiseq_ragged_and_padded_slot():
    torch.manual_seed(77)
    D = 512
    # 4 sequences: slot 2 (start=3, q=5), slot 0 (start=0, q=1), slot -1 (padded, q=2), slot 3 (start=4, q=0)
    starts = [3, 0, 1, 4]
    qs = [5, 1, 2, 0]
    kv_lens = [s + q for s, q in zip(starts, qs)]
    slots = torch.tensor([2, 0, -1, 3], dtype=torch.long, device='cuda')

    state = torch.zeros((4, 2, 2, D), dtype=torch.float32, device='cuda')
    # Seed seq 0's prior even token (pos 2) in slot 2
    prev_kv = torch.randn((D, ), dtype=torch.float32, device='cuda')
    prev_sc = torch.randn((D, ), dtype=torch.float32, device='cuda')
    state[2, 0, 0] = prev_kv
    state[2, 1, 0] = prev_sc

    # Build tokens
    seq0_kv = torch.randn((5, D), dtype=torch.float32, device='cuda')
    seq0_sc = torch.randn((5, D), dtype=torch.float32, device='cuda')
    seq1_kv = torch.randn((1, D), dtype=torch.float32, device='cuda')
    seq1_sc = torch.randn((1, D), dtype=torch.float32, device='cuda')
    pad_kv = torch.full((2, D), 999.0, dtype=torch.float32, device='cuda')
    pad_sc = torch.full((2, D), 999.0, dtype=torch.float32, device='cuda')

    kv = torch.cat([seq0_kv, seq1_kv, pad_kv], dim=0)
    sc = torch.cat([seq0_sc, seq1_sc, pad_sc], dim=0)
    bo = torch.zeros((4, 1), dtype=torch.int32, device='cuda')
    meta = _make_step_meta(qs, kv_lens, bo, slots, is_decoding=False)
    out = c2_compress_and_update_state(kv, sc, state, slots, meta)

    # Seq 0 spans abs pos 3,4,5,6,7 -> emits at local 0 (pair 2,3), 2 (pair 4,5), 4 (pair 6,7)
    full0_kv = torch.cat([prev_kv.unsqueeze(0), seq0_kv], dim=0)
    full0_sc = torch.cat([prev_sc.unsqueeze(0), seq0_sc], dim=0)
    ref0 = _ref_c2_pool(full0_kv, full0_sc)
    torch.testing.assert_close(out[0].float(), ref0[0].float(), atol=0.05, rtol=1e-2)
    torch.testing.assert_close(out[2].float(), ref0[1].float(), atol=0.05, rtol=1e-2)
    torch.testing.assert_close(out[4].float(), ref0[2].float(), atol=0.05, rtol=1e-2)
    assert (out[1] == 0).all() and (out[3] == 0).all()

    # Seq 1 (slot 0, start=0, q=1): must NOT be overwritten by padded row (slot=-1)!
    assert (out[5] == 0).all()
    torch.testing.assert_close(state[0, 0, 0], seq1_kv[0], atol=0, rtol=0)
    torch.testing.assert_close(state[0, 1, 0], seq1_sc[0], atol=0, rtol=0)
    assert (state[0, :, 1] == 0).all()
    # Padded row outputs stay zero
    assert (out[6:8] == 0).all()
    # Seq 3 (q=0) state untouched
    assert (state[3] == 0).all()


@cuda
def test_c2_compress_vs_official_meta_compressor():
    mod = _load_official_compressor_ref()
    if mod is None:
        pytest.skip('meta/inference/model.py not importable in this environment')
    torch.manual_seed(321)
    args = mod.ModelArgs(
        max_batch_size=1, max_seq_len=64, dim=64, head_dim=64, rope_head_dim=16,
        compress_ratios=(2, ), kv_source_layers=(0, ), index_source_layers=(0, ),
    )
    comp = mod.Compressor(args, layer_id=0).cuda().eval()
    comp.wkv.weight.data.normal_(0, 0.2)
    comp.wgate.weight.data.normal_(0, 0.2)
    comp.norm.weight.data.uniform_(0.5, 1.5)

    x = torch.randn((1, 15, 64), dtype=torch.bfloat16, device='cuda')
    ref_prefill = comp(x[:, :9], start_pos=0)  # [1, 4, 64]
    ref_dec = []
    for t in range(9, 15):
        y = comp(x[:, t:t + 1], start_pos=t)
        if y is not None:
            ref_dec.append(y)
    ref_all = torch.cat([ref_prefill, *ref_dec], dim=1)[0]  # [7, 64]

    # Run our kernel on chunks of [5, 4] then 6 decode steps, followed by comp.norm
    state = torch.zeros((1, 2, 2, 64), dtype=torch.float32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    bo = torch.zeros((1, 1), dtype=torch.int32, device='cuda')
    got = []
    for start, c, is_dec in [(0, 5, False), (5, 4, False)] + [(t, 1, True) for t in range(9, 15)]:
        xf = x[0, start:start + c].float()
        kv = comp.wkv(xf)
        sc = comp.wgate(xf)
        meta = _make_step_meta([c], [start + c], bo, slot, is_decoding=is_dec)
        out = c2_compress_and_update_state(kv, sc, state, slot, meta)
        out_norm = comp.norm(out)
        for i in range(c):
            if (start + i) % 2 == 1:
                got.append(out_norm[i])
    got_all = torch.stack(got, dim=0)
    torch.testing.assert_close(got_all.float(), ref_all.float(), atol=0.05, rtol=1e-2)


# ---------------------------------------------------------------------------
# 4. select_candidate_blocks (33-case matrix + pinning at 16385)
# ---------------------------------------------------------------------------


CANDIDATE_MATRIX = [
    # (compress_len, width, topk_blocks, block_size)
    (0, 0, 2048, 8),
    (0, 1, 2048, 8),
    (0, 8, 2048, 8),
    (0, 16, 4, 8),
    (1, 1, 2048, 8),
    (1, 8, 2048, 8),
    (1, 17, 2048, 8),
    (2, 8, 1, 8),
    (7, 7, 2048, 8),
    (7, 16, 1, 8),
    (8, 8, 2048, 8),
    (8, 16, 1, 8),
    (9, 9, 2048, 8),
    (9, 9, 1, 8),
    (9, 16, 1, 8),
    (15, 16, 1, 8),
    (16, 16, 2, 8),
    (17, 24, 2, 8),
    (24, 32, 2, 8),
    (25, 32, 2, 8),
    (63, 64, 4, 8),
    (64, 64, 4, 8),
    (65, 128, 4, 8),
    (128, 128, 8, 8),
    (129, 200, 8, 8),
    (512, 512, 16, 8),
    (513, 600, 16, 8),
    (16376, 16384, 2048, 8),
    (16383, 16384, 2048, 8),
    (16384, 16384, 2048, 8),
    (16385, 16385, 2048, 8),
    (16385, 16400, 2048, 8),
    (16393, 16400, 2048, 8),
]


@pytest.mark.parametrize('cl,width,topk_b,bs', CANDIDATE_MATRIX)
@cuda
def test_select_candidate_blocks_matrix(cl: int, width: int, topk_b: int, bs: int):
    assert len(CANDIDATE_MATRIX) == 33
    torch.manual_seed(cl * 31 + width)
    logits = torch.empty((1, width), dtype=torch.float32, device='cuda')
    if width > 0:
        # Strictly distinct positive scores in [1, width] so topk has no ties.
        logits[0] = torch.arange(1, width + 1, dtype=torch.float32, device='cuda')
        if cl > 0:
            # Make the newest entry the lowest score (-100) to force pin check.
            logits[0, cl - 1] = -100.0
            # Also push the entire newest block to -100 when testing pinning.
            last_blk = (cl - 1) // bs
            logits[0, last_blk * bs:cl] = -100.0
        if cl < width:
            # Put huge unmasked garbage past cl to verify causal masking.
            logits[0, cl:] = 1e9

    cl_t = torch.tensor([cl], dtype=torch.int32, device='cuda')
    got = select_candidate_blocks(logits, cl_t, topk_blocks=topk_b, block_size=bs)
    assert got.dtype == torch.int32
    expected_k = min(topk_b, math.ceil(width / bs))
    assert got.shape == (1, expected_k)

    # Reconstruct bool mask over [0, cl)
    mask_got = torch.zeros((1, width), dtype=torch.bool, device='cuda')
    valid_blks = got[0][got[0] >= 0].tolist()
    assert len(valid_blks) == len(set(valid_blks)), 'duplicate candidate block returned'
    for b in valid_blks:
        mask_got[0, b * bs:min((b + 1) * bs, width)] = True
    if cl < width:
        mask_got[0, cl:] = False

    masked_logits = logits.clone()
    if cl < width:
        masked_logits[0, cl:] = -torch.inf
    mask_ref = _ref_select_candidate_mask(masked_logits, cl_t.unsqueeze(-1), topk_b, bs)
    if cl < width:
        mask_ref[0, cl:] = False
    assert torch.equal(mask_got, mask_ref), f'mismatch for cl={cl}, width={width}, topk_b={topk_b}'

    if cl == 0:
        assert len(valid_blks) == 0
    else:
        last_blk = (cl - 1) // bs
        assert last_blk in valid_blks, f'last block {last_blk} not pinned for cl={cl}'
        assert len(valid_blks) <= topk_b
        assert int(mask_got.sum().item()) <= topk_b * bs


@cuda
def test_select_candidate_blocks_16385_exact_valid_count():
    cl = 16385
    width = 16385
    logits = torch.arange(width, dtype=torch.float32, device='cuda').unsqueeze(0) + 1.0
    logits[0, 16384] = -100.0  # block 2048 has single entry -100
    got = select_candidate_blocks(logits, torch.tensor([cl], device='cuda'), topk_blocks=2048, block_size=8)
    valid = got[0][got[0] >= 0]
    assert valid.numel() == 2048
    assert 2048 in valid.tolist()
    assert 0 not in valid.tolist()  # lowest full block evicted to make room for pinned 2048
    # 2047 full blocks * 8 + 1 entry in block 2048 = 16377
    total_valid_positions = sum(min((int(b) + 1) * 8, cl) - int(b) * 8 for b in valid.tolist())
    assert total_valid_positions == 16377


def test_select_candidate_blocks_cpu_and_all_neginf_blocks():
    logits = torch.full((2, 24), float('-inf'), dtype=torch.float32)
    logits[0, 1] = 5.0   # block 0 valid
    logits[0, 16] = 2.0  # block 2 valid (and last for cl=17)
    # block 1 all -inf -> must be dropped!
    cl = torch.tensor([17, 0], dtype=torch.int32)
    got_cpu = select_candidate_blocks(logits, cl, topk_blocks=8, block_size=8)
    if torch.cuda.is_available():
        got_gpu = select_candidate_blocks(logits.cuda(), cl.cuda(), topk_blocks=8, block_size=8).cpu()
        assert torch.equal(got_cpu, got_gpu)
    assert set(got_cpu[0][got_cpu[0] >= 0].tolist()) == {0, 2}
    assert (got_cpu[1] == -1).all()


# ---------------------------------------------------------------------------
# 5. V41IndexerRunner (r=1, r=2, two-level candidate source & consumer, chunked)
# ---------------------------------------------------------------------------


def _populate_index_cache(k_bf16: torch.Tensor, bo: torch.Tensor, ratio: int,
                          num_blocks: int) -> torch.Tensor:
    """Write logical compressed index keys [N, 128] into a 132 B packed uint8
    cache."""
    epb = BLOCK_SIZE // ratio
    idx_cache = torch.zeros((num_blocks, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device=k_bf16.device)
    k_vals, k_scales = _get_v4_packed_index_cache_views(idx_cache, INDEX_HEAD_DIM)
    N = k_bf16.size(0)
    raw_len = N * ratio
    ckv = torch.zeros((raw_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=k_bf16.device)
    ckv[ratio - 1::ratio] = k_bf16
    cu_q = torch.tensor([0, raw_len], dtype=torch.int32, device=k_bf16.device)
    kv_lens = torch.tensor([raw_len], dtype=torch.int32, device=k_bf16.device)
    fill_compressed_kv(ckv, k_vals, cu_q, kv_lens, bo, ratio, BLOCK_SIZE, raw_len,
                       kv_scale_cache=k_scales, is_decoding=False)
    return idx_cache


@pytest.mark.parametrize('ratio', [1, 2])
@pytest.mark.parametrize('num_heads', [32, 16, 8])
@cuda_fp8
def test_v41_indexer_prefill_and_decode_vs_ref(ratio: int, num_heads: int):
    torch.manual_seed(500 + ratio * 100 + num_heads)
    raw_len = 200 if ratio == 1 else 202
    n_comp = raw_len // ratio
    n_blks = math.ceil(raw_len / BLOCK_SIZE)
    bo_seq = torch.tensor([[3, 0, 2, 1][:n_blks]], dtype=torch.int32, device='cuda')

    # Construct distinct-score keys so top-k recall is unambiguous (and verifies NO Hadamard).
    k_bf16 = torch.randn((n_comp, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.1
    hot_positions = [0, 5, 31, 32, 63, 64, min(90, n_comp - 1)]
    for i, p in enumerate(hot_positions):
        k_bf16[p, :] = 0.0
        k_bf16[p, 0] = 4.0 + i * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio, num_blocks=5)

    q_len = 16
    q = torch.randn((1, q_len, num_heads, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.1
    q[:, :, :, 0] = 4.0
    w = torch.full((1, q_len, num_heads), 0.1, dtype=torch.float32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    meta_p = _make_step_meta([q_len], [raw_len], bo_seq, slot, is_decoding=False)
    runner = V41IndexerRunner(index_topk=4, compress_ratio=ratio, num_heads=num_heads, head_dim=INDEX_HEAD_DIM)
    out_p, cand_p = runner(q, w, idx_cache, meta_p)
    assert cand_p is None
    assert out_p.indices_in_kvcache.shape == (q_len, 4)
    _assert_left_packed(out_p.indices_in_kvcache, out_p.topk_length)
    # Last query sees all n_comp keys -> must pick the 4 hottest positions (not Hadamard-rotated!)
    expected_top4 = set(hot_positions[-4:])
    assert set(out_p.indices_in_kvcache[-1].tolist()) == expected_top4

    # Decode step (single token)
    meta_d = _make_step_meta([1], [raw_len], bo_seq, slot, is_decoding=True)
    out_d, _ = runner(q[:, -1:], w[:, -1:], idx_cache, meta_d)
    assert out_d.indices_in_kvcache.shape == (1, 4)
    assert set(out_d.indices_in_kvcache[0].tolist()) == expected_top4


@cuda_fp8
def test_v41_indexer_two_level_partial_newest_block_masking():
    """L20 source -> L24 consumer must mask future entries inside the partially
    filled newest block."""
    torch.manual_seed(900)
    # 130 raw tokens, r=1, 3 blocks of 64. Query is a 1-token prefill chunk at pos 12 (cl = 13).
    # Newest candidate block is block 1 (positions 8..15); positions 13, 14, 15 are FUTURE!
    raw_len = 13
    cap_len = 16
    bo_seq = torch.tensor([[1]], dtype=torch.int32, device='cuda')
    k_bf16 = torch.randn((cap_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.05
    # Put huge keys at future positions 13, 14, 15 (same candidate block 1 as pos 12!)
    k_bf16[13:16, 0] = 10.0
    # And put strong key at pos 10 (inside block 1, visible)
    k_bf16[10, 0] = 5.0
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio=1, num_blocks=2)

    # Also write raw_len=13 metadata while cache holds 16 entries
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    meta = _make_step_meta([1], [raw_len], bo_seq, slot, is_decoding=False)

    q = torch.zeros((1, 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    q[:, :, :, 0] = 4.0
    w = torch.full((1, 1, 32), 0.1, dtype=torch.float32, device='cuda')

    src = V41IndexerRunner(index_topk=512, compress_ratio=1, num_heads=32, head_dim=INDEX_HEAD_DIM,
                           is_candidate_source=True, candidate_topk_blocks=1, candidate_block_size=8)
    _, cand = src(q, w, idx_cache, meta)
    assert cand.shape == (1, 1)
    assert cand[0, 0].item() == 1  # pinned newest block (8..15)

    dst = V41IndexerRunner(index_topk=512, compress_ratio=1, num_heads=32, head_dim=INDEX_HEAD_DIM,
                           uses_candidates=True, candidate_topk_blocks=1, candidate_block_size=8)
    out_dst, cand_dst = dst(q, w, idx_cache, meta, candidate_blocks=cand)
    assert cand_dst is None
    _assert_left_packed(out_dst.indices_in_kvcache, out_dst.topk_length)
    valid = out_dst.indices_in_kvcache[0, :out_dst.topk_length[0]].tolist()
    # Must contain ONLY positions 8, 9, 10, 11, 12 (never 13, 14, 15 and never 0..7!)
    assert set(valid) == {8, 9, 10, 11, 12}
    assert out_dst.topk_length[0].item() == 5


@pytest.mark.parametrize('ratio', [1, 2])
@cuda_fp8
def test_v41_indexer_chunked_matches_unchunked(ratio: int):
    torch.manual_seed(1234 + ratio)
    raw_len = 256 if ratio == 1 else 512
    n_comp = raw_len // ratio
    n_blks = math.ceil(raw_len / BLOCK_SIZE)
    bo_seq = torch.arange(n_blks, dtype=torch.int32, device='cuda').unsqueeze(0).flip(1).contiguous()
    k_bf16 = torch.randn((n_comp, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio, num_blocks=n_blks)

    T = 20
    q = torch.randn((1, T, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.randn((1, T, 32), dtype=torch.float32, device='cuda') * 0.1
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    meta_full = _make_step_meta([T], [raw_len], bo_seq, slot, is_decoding=False)
    meta_chk = _make_step_meta([T], [raw_len], bo_seq, slot, is_decoding=False)

    src_full = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=True,
                                candidate_topk_blocks=8, candidate_block_size=8)
    src_chk = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=True,
                               candidate_topk_blocks=8, candidate_block_size=8,
                               max_score_bytes=n_comp * 4 * 3)  # 3 rows per chunk

    out_f, cand_f = src_full(q, w, idx_cache, meta_full)
    out_c, cand_c = src_chk(q, w, idx_cache, meta_chk)
    assert torch.equal(cand_f, cand_c)
    assert torch.equal(out_f.topk_length, out_c.topk_length)
    for r in range(T):
        assert set(out_f.indices_in_kvcache[r].tolist()) == set(out_c.indices_in_kvcache[r].tolist())

    # Consumer with cand_width (8*8=64) <= 512 and chunked
    dst_full = V41IndexerRunner(index_topk=16, compress_ratio=ratio, uses_candidates=True,
                                candidate_topk_blocks=8, candidate_block_size=8)
    dst_chk = V41IndexerRunner(index_topk=16, compress_ratio=ratio, uses_candidates=True,
                               candidate_topk_blocks=8, candidate_block_size=8,
                               max_score_bytes=n_comp * 4 * 3)
    df, _ = dst_full(q, w, idx_cache, meta_full, candidate_blocks=cand_f)
    dc, _ = dst_chk(q, w, idx_cache, meta_chk, candidate_blocks=cand_c)
    _assert_left_packed(df.indices_in_kvcache, df.topk_length)
    _assert_left_packed(dc.indices_in_kvcache, dc.topk_length)
    assert torch.equal(df.topk_length, dc.topk_length)
    for r in range(T):
        assert set(df.indices_in_kvcache[r].tolist()) == set(dc.indices_in_kvcache[r].tolist())


@cuda_fp8
def test_v41_indexer_consumer_sparse_topk_left_packed():
    """Exercise cand_width > 512 (sparse_index_topk path) with valid_count <
    512 and == 0."""
    torch.manual_seed(2025)
    raw_len = 1024
    n_blks = raw_len // BLOCK_SIZE
    bo = torch.arange(n_blks, dtype=torch.int32, device='cuda').unsqueeze(0).expand(2, -1).contiguous()
    k_bf16 = torch.randn((raw_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo[:1], ratio=1, num_blocks=n_blks)
    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    meta = _make_step_meta([1, 1], [raw_len, raw_len], bo, slot, is_decoding=True)
    q = torch.randn((1, 2, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.ones((1, 2, 32), dtype=torch.float32, device='cuda')

    # 80 candidate block slots -> cand_width = 640 > 512; row 0 has only 5 valid blocks (40 pos), row 1 has 0.
    cand = torch.full((2, 80), -1, dtype=torch.int32, device='cuda')
    cand[0, :5] = torch.tensor([1, 7, 15, 30, 127], dtype=torch.int32, device='cuda')
    dst = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True,
                           candidate_topk_blocks=80, candidate_block_size=8)
    out, _ = dst.forward(q, w, idx_cache, meta, candidate_blocks=cand)
    assert out.topk_length.tolist() == [40, 0]
    _assert_left_packed(out.indices_in_kvcache, out.topk_length)
    expected = {b * 8 + o for b in (1, 7, 15, 30, 127) for o in range(8)}
    assert set(out.indices_in_kvcache[0, :40].tolist()) == expected


@cuda_fp8
def test_v41_indexer_empty_compress_len_and_padded_decode():
    bo = torch.tensor([[0], [0]], dtype=torch.int32, device='cuda')
    idx_cache = torch.zeros((2, 32, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    slot = torch.tensor([0, -1], dtype=torch.long, device='cuda')
    # Seq 0 has raw_len=1, r=2 -> 0 compressed entries. Seq 1 is padded (slot=-1).
    meta = _make_step_meta([1, 1], [1, 10], bo, slot, is_decoding=True)
    q = torch.randn((1, 2, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.ones((1, 2, 32), dtype=torch.float32, device='cuda')
    runner = V41IndexerRunner(index_topk=512, compress_ratio=2, is_candidate_source=True)
    out, cand = runner(q, w, idx_cache, meta)
    assert (out.topk_length == 0).all()
    assert (out.indices_in_kvcache == -1).all()
    assert cand is None  # max_k_seqlen (32) <= candidate_topk_blocks * candidate_block_size (16384)

    runner_cand = V41IndexerRunner(index_topk=512, compress_ratio=2, is_candidate_source=True,
                                   candidate_topk_blocks=2, candidate_block_size=8)
    out_c, cand_c = runner_cand(q, w, idx_cache, meta)
    assert (out_c.topk_length == 0).all()
    assert (out_c.indices_in_kvcache == -1).all()
    assert cand_c is not None and (cand_c == -1).all()


# ---------------------------------------------------------------------------
# 6. V41AttentionRunner (r=0, r=1, r=2, prefill/chunked/1-tok/decode, no-dedup)
# ---------------------------------------------------------------------------


def _populate_main_kv_cache(ckv_bf16: torch.Tensor, bo: torch.Tensor, ratio: int,
                            num_blocks: int) -> torch.Tensor:
    """Write logical compressed KV [N, 512] into a 584 B V4 FP8 paged cache."""
    epb = BLOCK_SIZE // ratio
    cache = torch.zeros((num_blocks, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device=ckv_bf16.device)
    N = ckv_bf16.size(0)
    if N == 0:
        return cache
    raw_len = N * ratio
    buf = torch.zeros((raw_len, HEAD_DIM), dtype=torch.bfloat16, device=ckv_bf16.device)
    buf[ratio - 1::ratio] = ckv_bf16
    cu_q = torch.tensor([0, raw_len], dtype=torch.int32, device=ckv_bf16.device)
    kv_lens = torch.tensor([raw_len], dtype=torch.int32, device=ckv_bf16.device)
    fill_compressed_kv(buf, None, cu_q, kv_lens, bo, ratio, BLOCK_SIZE, raw_len,
                       fp8_cache=cache, is_decoding=False)
    return cache


def _read_logical_main_kv(cache: torch.Tensor, bo: torch.Tensor, n_comp: int, ratio: int) -> torch.Tensor:
    epb = BLOCK_SIZE // ratio
    deq = _dequant_v4_fp8_584(cache)
    rows = []
    for p in range(n_comp):
        phys = int(bo[0, (p * ratio) // BLOCK_SIZE].item())
        rows.append(deq[phys, p % epb])
    return torch.stack(rows, dim=0) if rows else torch.empty((0, HEAD_DIM), device=cache.device)


@pytest.mark.parametrize('ratio', [0, 1, 2])
@pytest.mark.parametrize('n_heads', [8, 16, 32, 64])
@cuda_sm90
def test_v41_attention_prefill_chunked_1tok_decode(ratio: int, n_heads: int):
    torch.manual_seed(3000 + ratio * 100 + n_heads)
    total_len = 140  # > WINDOW_SIZE (128) to exercise ring-buffer wraparound
    n_comp = total_len // ratio if ratio > 0 else 0
    n_blks = math.ceil(total_len / BLOCK_SIZE)
    bo = torch.tensor([[2, 0, 1]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    q_all = torch.randn((total_len, n_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_all = torch.randn((total_len, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    sink = torch.randn((n_heads, ), dtype=torch.float32, device='cuda') * 0.5
    ckv_all = (torch.randn((n_comp, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
               if ratio > 0 else torch.empty((0, HEAD_DIM), dtype=torch.bfloat16, device='cuda'))

    comp_cache = _populate_main_kv_cache(ckv_all, bo, ratio, num_blocks=n_blks) if ratio > 0 else None
    comp_deq = _read_logical_main_kv(comp_cache, bo, n_comp, ratio) if ratio > 0 else None
    win_cache = torch.zeros((2, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=ratio)

    # Sequence of steps: odd chunk 75, even chunk 60, 1-token prefill chunk (is_decoding=False), 4 decode steps
    steps = [
        (0, 75, False),
        (75, 60, False),
        (135, 1, False),  # 1-token prefill chunk!
        (136, 1, True),
        (137, 1, True),
        (138, 1, True),
        (139, 1, True),
    ]
    for start, c, is_dec in steps:
        meta = _make_step_meta([c], [start + c], bo, slot, is_decoding=is_dec)
        q_step = q_all[start:start + c].unsqueeze(0)
        kv_step = kv_all[start:start + c].unsqueeze(0)
        out = runner(q_step, kv_step, sink, meta, win_cache, comp_cache, slot, index_out=None)
        assert out.shape == (1, c, n_heads, HEAD_DIM)
        assert torch.isfinite(out).all()

        # Verify against FP32 reference on concat(swa_window, compressed_kv) + attn_sink (NO dedup)
        for i in range(c):
            pos = start + i
            w_start = max(0, pos - WINDOW_SIZE + 1)
            win_ref = kv_all[w_start:pos + 1].float()
            if ratio > 0:
                vis_c = (pos + 1) // ratio
                all_ref = torch.cat([win_ref, comp_deq[:vis_c]], dim=0)
            else:
                all_ref = win_ref
            ref = _ref_sparse_attn(q_all[pos], all_ref, sink)
            diff = (out[0, i].float() - ref).abs()
            # FP8 E4M3 quantization on window ring buffer (when pos >= 128 or decode) allows ~0.08 max
            assert diff.mean().item() < 0.015, (
                f'ratio={ratio} H={n_heads} pos={pos} is_dec={is_dec} mean diff {diff.mean().item()}')
            assert diff.max().item() < 0.12, (
                f'ratio={ratio} H={n_heads} pos={pos} is_dec={is_dec} max diff {diff.max().item()}')


@cuda_sm90
def test_v41_attention_r1_overlap_no_dedup():
    """For r=1, overlapping positions in window and compressed KV are BOTH kept
    in softmax."""
    torch.manual_seed(4242)
    L = 16
    bo = torch.tensor([[0]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    q = torch.randn((1, L, 64, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    # Distinct values in window vs compressed at identical positions 0..L-1 prove both enter softmax.
    kv_win = torch.randn((1, L, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_comp = kv_win[0].clone()  # Even when identical, weight doubles vs attn_sink!
    sink = torch.full((64, ), 3.0, dtype=torch.float32, device='cuda')

    comp_cache = _populate_main_kv_cache(kv_comp, bo, ratio=1, num_blocks=1)
    comp_deq = _read_logical_main_kv(comp_cache, bo, L, ratio=1)
    win_cache = torch.zeros((1, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    meta = _make_step_meta([L], [L], bo, slot, is_decoding=False)
    # Explicitly select all 0..L-1 via V4IndexerOutput
    idx = torch.full((L, 512), -1, dtype=torch.int32, device='cuda')
    lens = torch.arange(1, L + 1, dtype=torch.int32, device='cuda')
    for r in range(L):
        idx[r, :r + 1] = torch.arange(r + 1, dtype=torch.int32, device='cuda')
    index_out = V4IndexerOutput(indices_in_kvcache=idx, topk_length=lens)

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)
    out = runner(q, kv_win, sink, meta, win_cache, comp_cache, slot, index_out=index_out)

    # Compare last token against (a) no-dedup (2x copies + sink) vs (b) dedup (1x copy + sink)
    ref_nodedup = _ref_sparse_attn(q[0, -1], torch.cat([kv_win[0].float(), comp_deq], dim=0), sink)
    ref_dedup = _ref_sparse_attn(q[0, -1], kv_win[0].float(), sink)
    err_nodedup = (out[0, -1].float() - ref_nodedup).abs().mean().item()
    err_dedup = (out[0, -1].float() - ref_dedup).abs().mean().item()
    assert err_nodedup < 0.01
    assert err_dedup > 3.0 * err_nodedup, f'Expected no-dedup ({err_nodedup}) << dedup ({err_dedup})'

    # Also test decode with overlap
    q_d = torch.randn((1, 1, 64, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_d = torch.randn((1, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    comp_cache_d = _populate_main_kv_cache(torch.cat([kv_comp, kv_d[0]], dim=0), bo, ratio=1, num_blocks=1)
    comp_deq_d = _read_logical_main_kv(comp_cache_d, bo, L + 1, ratio=1)
    meta_d = _make_step_meta([1], [L + 1], bo, slot, is_decoding=True)
    idx_d = torch.full((1, 512), -1, dtype=torch.int32, device='cuda')
    idx_d[0, :L + 1] = torch.arange(L + 1, dtype=torch.int32, device='cuda')
    index_out_d = V4IndexerOutput(indices_in_kvcache=idx_d, topk_length=torch.tensor([L + 1], dtype=torch.int32,
                                                                                     device='cuda'))
    out_d = runner(q_d, kv_d, sink, meta_d, win_cache, comp_cache_d, slot, index_out=index_out_d)
    win_deq_d = _dequant_v4_fp8_584(win_cache)[0, :L + 1]
    ref_d_nodedup = _ref_sparse_attn(q_d[0, 0], torch.cat([win_deq_d, comp_deq_d], dim=0), sink)
    ref_d_dedup = _ref_sparse_attn(q_d[0, 0], win_deq_d, sink)
    err_d_nodedup = (out_d[0, 0].float() - ref_d_nodedup).abs().mean().item()
    err_d_dedup = (out_d[0, 0].float() - ref_d_dedup).abs().mean().item()
    assert err_d_nodedup < 0.01
    assert err_d_dedup > 3.0 * err_d_nodedup


@cuda_sm90
def test_v41_attention_padded_slot_does_not_corrupt_slot0():
    torch.manual_seed(555)
    win_cache = torch.zeros((2, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    bo = torch.zeros((2, 1), dtype=torch.int32, device='cuda')
    slot = torch.tensor([1, -1], dtype=torch.long, device='cuda')
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')
    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=0)

    # Seed slot 0 with sentinel pattern
    win_cache[0].view(torch.uint8).fill_(0x5A)

    # Prefill with padded row 1
    meta_p = _make_step_meta([3, 2], [3, 2], bo, slot, is_decoding=False)
    q_p = torch.randn((1, 5, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv_p = torch.randn((1, 5, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    runner(q_p, kv_p, sink, meta_p, win_cache, None, slot)
    assert (win_cache[0].view(torch.uint8) == 0x5A).all(), 'prefill padded row corrupted slot 0'

    # Decode with padded row 1
    meta_d = _make_step_meta([1, 1], [4, 1], bo, slot, is_decoding=True)
    q_d = torch.randn((1, 2, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv_d = torch.randn((1, 2, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    runner(q_d, kv_d, sink, meta_d, win_cache, None, slot)
    assert (win_cache[0].view(torch.uint8) == 0x5A).all(), 'decode padded row corrupted slot 0'


@cuda_sm90
def test_v41_end_to_end_two_level_indexer_into_attention():
    """Wire V41IndexerRunner (L20 -> L24) directly into V41AttentionRunner on
    prefill and decode."""
    torch.manual_seed(777)
    L = 192
    bo = torch.tensor([[2, 0, 1]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    k_idx = torch.randn((L, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_idx, bo, ratio=1, num_blocks=3)
    ckv = torch.randn((L, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    comp_cache = _populate_main_kv_cache(ckv, bo, ratio=1, num_blocks=3)
    win_cache = torch.zeros((1, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    src = V41IndexerRunner(index_topk=64, compress_ratio=1, is_candidate_source=True,
                           candidate_topk_blocks=12, candidate_block_size=8)
    dst = V41IndexerRunner(index_topk=64, compress_ratio=1, uses_candidates=True,
                           candidate_topk_blocks=12, candidate_block_size=8)
    attn = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)

    q_idx = torch.randn((1, L - 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w_idx = torch.randn((1, L - 1, 32), dtype=torch.float32, device='cuda') * 0.1
    q = torch.randn((1, L - 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((1, L - 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    sink = torch.randn((16, ), dtype=torch.float32, device='cuda') * 0.2

    meta_p = _make_step_meta([L - 1], [L - 1], bo, slot, is_decoding=False)
    out20, cand = src(q_idx, w_idx, idx_cache, meta_p)
    out24, _ = dst(q_idx, w_idx, idx_cache, meta_p, candidate_blocks=cand)
    _assert_left_packed(out20.indices_in_kvcache, out20.topk_length)
    _assert_left_packed(out24.indices_in_kvcache, out24.topk_length)
    y_p = attn(q, kv, sink, meta_p, win_cache, comp_cache, slot, index_out=out24)
    assert y_p.shape == (1, L - 1, 16, HEAD_DIM)
    assert torch.isfinite(y_p).all()

    # Decode token L - 1
    meta_d = _make_step_meta([1], [L], bo, slot, is_decoding=True)
    qi_d = torch.randn((1, 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    wi_d = torch.randn((1, 1, 32), dtype=torch.float32, device='cuda') * 0.1
    _, cand_d = src(qi_d, wi_d, idx_cache, meta_d)
    out24_d, _ = dst(qi_d, wi_d, idx_cache, meta_d, candidate_blocks=cand_d)
    _assert_left_packed(out24_d.indices_in_kvcache, out24_d.topk_length)
    y_d = attn(torch.randn((1, 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda'),
               torch.randn((1, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda'),
               sink, meta_d, win_cache, comp_cache, slot, index_out=out24_d)
    assert y_d.shape == (1, 1, 16, HEAD_DIM)
    assert torch.isfinite(y_d).all()


@pytest.mark.parametrize('ratio', [1, 2])
@cuda_sm90
def test_v41_decode_zero_cuda_sync(ratio: int):
    """After warmup, the full decode path triggers zero implicit CUDA-CPU
    syncs."""
    torch.manual_seed(999 + ratio)
    B = 4
    bo = torch.arange(B * 2, dtype=torch.int32, device='cuda').view(B, 2)
    slot = torch.arange(B, dtype=torch.long, device='cuda')
    q_t = torch.ones(B, dtype=torch.int32, device='cuda')
    kv_t = torch.tensor([17, 32, 64, 99], dtype=torch.int32, device='cuda')
    cu_q = torch.arange(B + 1, dtype=torch.int32, device='cuda')
    attn_meta = SimpleNamespace(is_decoding=True, block_offsets=bo, q_seqlens=q_t, kv_seqlens=kv_t,
                                cu_seqlens_q=cu_q, cu_seqlens_k=None)
    step_ctx = SimpleNamespace(
        is_decoding=True,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=B * 2),
        max_kv_seqlen=None,
        max_q_seqlen=1,
        sum_kv_seqlen=212,
    )

    epb = BLOCK_SIZE // ratio
    idx_cache = torch.zeros((B * 2, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    comp_cache = torch.zeros((B * 2, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    win_cache = torch.zeros((B, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    c2_state = torch.zeros((B, 2, 2, HEAD_DIM), dtype=torch.float32, device='cuda')

    kv_fp32 = torch.randn((B, HEAD_DIM), dtype=torch.float32, device='cuda')
    sc_fp32 = torch.randn((B, HEAD_DIM), dtype=torch.float32, device='cuda')
    q_idx = torch.randn((1, B, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w_idx = torch.ones((1, B, 32), dtype=torch.float32, device='cuda')
    q = torch.randn((1, B, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((1, B, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')

    idx_runner = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=(ratio == 1))
    dst_runner = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True) if ratio == 1 else None
    attn_runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE,
                                     compress_ratio=ratio)

    def _run_step():
        meta = V41AttentionMetadata.from_step_context(
            attn_meta, step_ctx, window_size=WINDOW_SIZE, slot=slot, ring_storage_capacity=win_cache.size(1))
        if ratio == 2:
            c2_compress_and_update_state(kv_fp32, sc_fp32, c2_state, slot, meta)
        idx_out, cand = idx_runner(q_idx, w_idx, idx_cache, meta)
        if dst_runner is not None:
            idx_out, _ = dst_runner(q_idx, w_idx, idx_cache, meta, candidate_blocks=cand)
        return attn_runner(q, kv, sink, meta, win_cache, comp_cache, slot, index_out=idx_out)

    # Warmup JIT compilations
    _run_step()
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode('error')
    try:
        _run_step()
    finally:
        torch.cuda.set_sync_debug_mode('default')


# ---------------------------------------------------------------------------
# 8. C12a: kv_floor & V41AttentionMetadata.build_replay (decoder SWA replay)
# ---------------------------------------------------------------------------


def _poison_fp8_window(win_cache: torch.Tensor, slot_idx: int, positions: list[int] | None = None) -> None:
    """Fill window_state_fp8 bytes with 0x7F (FP8 e4m3fn NaN + BF16 NaN)."""
    u8 = win_cache.view(torch.uint8)
    if positions is None:
        u8[slot_idx].fill_(0x7F)
    else:
        u8[slot_idx, positions] = 0x7F


def _pack_window_slice(kv: torch.Tensor, win_cache: torch.Tensor, slot_idx: int, start_abs: int) -> None:
    """Write ``kv [N, 512]`` into ``win_cache[slot_idx]`` at ``(start_abs + i)
    % W``."""
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

    n = kv.size(0)
    slots = torch.full((n, ), slot_idx, dtype=torch.long, device=kv.device)
    ring = (torch.arange(n, dtype=torch.long, device=kv.device) + start_abs) % win_cache.size(1)
    pack_window_tokens_fp8(kv, win_cache, slots, ring)


@pytest.mark.parametrize('ratio', [0, 1])
@pytest.mark.parametrize('floor_dtype', [torch.int32, torch.int64])
@cuda_fp8
def test_flatten_v4_kv_and_sparse_indices_kv_floor_poisoned_window(ratio: int, floor_dtype: torch.dtype):
    """Trimmed seq ignores NaN-poisoned window; untrimmed seq reads window;
    partial floor reads suffix."""
    from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
    from lmdeploy.pytorch.kernels.cuda.v4_sparse_indices import build_prefill_sparse_indices

    torch.manual_seed(1200 + ratio)
    W = WINDOW_SIZE
    # seq 0 (slot 2): trimmed q=300->128, start=372, kv=500, floor=372 -> prev=0
    # seq 1 (slot 0): untrimmed q=40, start=200, kv=240, floor=0 -> prev=128
    # seq 2 (slot 1): partial floor q=20, start=200, kv=220, floor=160 -> prev=40
    kept_q = [128, 40, 20]
    kv_lens = [500, 240, 220]
    starts = [372, 200, 200]
    floors = [372, 0, 160]
    prev_lens = [0, 128, 40]
    slot = torch.tensor([2, 0, 1], dtype=torch.long, device='cuda')

    win_cache = torch.zeros((3, W, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    _poison_fp8_window(win_cache, 2)  # entire slot 2 poisoned
    prev1 = torch.randn((128, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    _pack_window_slice(prev1, win_cache, 0, 200 - 128)
    _poison_fp8_window(win_cache, 1)  # poison all of slot 1, then overwrite valid suffix [160..199]
    prev2 = torch.randn((40, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    _pack_window_slice(prev2, win_cache, 1, 160)

    raw_list = [torch.randn((q, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5 for q in kept_q]
    raw_kv = torch.cat(raw_list, dim=0)

    max_blocks = math.ceil(max(kv_lens) / BLOCK_SIZE)
    bo = torch.zeros((3, max_blocks), dtype=torch.int32, device='cuda')
    comp_cache = None
    comp_deq: list[torch.Tensor] = []
    if ratio == 1:
        total_blks = 3 * max_blocks + 2
        comp_cache = torch.zeros((total_blks, BLOCK_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
        next_b = 0
        for s_i, kvl in enumerate(kv_lens):
            nb = math.ceil(kvl / BLOCK_SIZE)
            bo[s_i, :nb] = torch.arange(next_b, next_b + nb, dtype=torch.int32, device='cuda')
            ckv = torch.randn((kvl, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
            cu_one = torch.tensor([0, kvl], dtype=torch.int32, device='cuda')
            kv_one = torch.tensor([kvl], dtype=torch.int32, device='cuda')
            fill_compressed_kv(ckv, None, cu_one, kv_one, bo[s_i:s_i + 1], 1, BLOCK_SIZE, kvl,
                               fp8_cache=comp_cache, is_decoding=False)
            comp_deq.append(_dequant_v4_fp8_584(comp_cache[next_b:next_b + nb]).reshape(-1, HEAD_DIM)[:kvl])
            next_b += nb

    kv_t = torch.tensor(kv_lens, dtype=torch.int32, device='cuda')
    q_t = torch.tensor(kept_q, dtype=torch.int32, device='cuda')
    sp_t = torch.tensor(starts, dtype=torch.int32, device='cuda')
    fl_t = torch.tensor(floors, dtype=floor_dtype, device='cuda')
    expected_uncomp = [p + q for p, q in zip(prev_lens, kept_q)]
    expected_comp = [kvl if ratio == 1 else 0 for kvl in kv_lens]
    expected_flat = [u + c for u, c in zip(expected_uncomp, expected_comp)]
    total_toks = sum(expected_flat)
    max_flat = max(expected_flat)

    flat_kv, cu_k = flatten_v4_kv(
        win_cache, bo, kv_t, W, ratio, total_toks, max_flat,
        fp8_compressed_kv_cache=comp_cache, slot=slot, raw_kv=raw_kv, raw_kv_lens=q_t, start_pos=sp_t,
        kv_floor=fl_t,
    )
    assert torch.isfinite(flat_kv[:total_toks]).all(), 'poisoned window leaked into flat_kv'
    expected_cu = [0]
    for f in expected_flat:
        expected_cu.append(expected_cu[-1] + f)
    assert cu_k.tolist() == expected_cu

    flat_2d = flat_kv.squeeze(1)
    # seq 0: raw only (no prev_window)
    assert torch.equal(flat_2d[expected_cu[0]:expected_cu[0] + 128], raw_list[0])
    # seq 1: prev_window[0..127] + raw[0..39]
    s1 = expected_cu[1]
    torch.testing.assert_close(flat_2d[s1:s1 + 128].float(), prev1.float(), atol=0.1, rtol=0.1)
    assert torch.equal(flat_2d[s1 + 128:s1 + 168], raw_list[1])
    # seq 2: prev_window[0..39] (from [160..199]) + raw[0..19]
    s2 = expected_cu[2]
    torch.testing.assert_close(flat_2d[s2:s2 + 40].float(), prev2.float(), atol=0.1, rtol=0.1)
    assert torch.equal(flat_2d[s2 + 40:s2 + 60], raw_list[2])
    if ratio == 1:
        for s_i in range(3):
            c_start = expected_cu[s_i] + expected_uncomp[s_i]
            torch.testing.assert_close(
                flat_2d[c_start:c_start + expected_comp[s_i]].float(), comp_deq[s_i], atol=1e-2, rtol=1e-2)

    # Sparse indices check (prefix mode and topk mode).
    tok_seq = torch.cat([torch.full((q, ), i, dtype=torch.long, device='cuda') for i, q in enumerate(kept_q)])
    tok_pos = torch.cat([torch.arange(q, dtype=torch.long, device='cuda') for q in kept_q])
    uncomp_t = torch.tensor(expected_uncomp, dtype=torch.int32, device='cuda')
    comp_topk = None
    comp_w = max(expected_comp)
    if ratio == 1:
        comp_topk = torch.full((sum(kept_q), 4), -1, dtype=torch.int32, device='cuda')
        comp_topk[:, 0] = 0
        comp_topk[:, 1] = 15
        comp_w = 4
    idx, tlen = build_prefill_sparse_indices(
        sp_t, kv_t, tok_seq, tok_pos, cu_k, uncomp_t, W,
        compress_ratio=ratio, compress_topk=comp_topk, compress_width=comp_w, kv_floor=fl_t,
    )
    # seq 0 pos 0: only 1 visible window entry (raw[0] at cu=0).
    assert idx[0, 0, :2].tolist() == [0, -1]
    # seq 0 pos 127: 128 visible window entries [0..127].
    assert idx[127, 0, :W].tolist() == list(range(W))
    # seq 1 pos 0: 128 visible window entries [1..127] (prev) + [128] (raw[0]).
    r1 = 128
    assert idx[r1, 0, :W].tolist() == [s1 + 1 + j for j in range(W)]
    # seq 2 pos 0: 41 visible window entries [0..40] (40 prev + 1 raw).
    r2 = 128 + 40
    assert idx[r2, 0, :42].tolist() == [s2 + j for j in range(41)] + [-1]
    # seq 2 pos 19: 60 visible window entries [0..59].
    assert idx[r2 + 19, 0, :61].tolist() == [s2 + j for j in range(60)] + [-1]
    if ratio == 1:
        assert idx[0, 0, W:W + 3].tolist() == [128, 143, -1]
        assert idx[r1, 0, W:W + 3].tolist() == [s1 + 168, s1 + 183, -1]
        assert tlen[0].item() == min(W + 373, idx.size(-1))


@cuda_fp8
def test_kv_floor_zeros_matches_none():
    """kv_floor=zeros matches kv_floor=None bitwise for both kernels."""
    from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
    from lmdeploy.pytorch.kernels.cuda.v4_sparse_indices import build_prefill_sparse_indices

    torch.manual_seed(1210)
    W = WINDOW_SIZE
    win_cache = torch.zeros((2, W, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    _pack_window_slice(torch.randn((W, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5, win_cache, 0, 200)
    _pack_window_slice(torch.randn((50, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5, win_cache, 1, 0)
    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    kv_t = torch.tensor([340, 66], dtype=torch.int32, device='cuda')
    q_t = torch.tensor([12, 16], dtype=torch.int32, device='cuda')
    sp_t = torch.tensor([328, 50], dtype=torch.int32, device='cuda')
    raw_kv = torch.randn((28, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    bo = torch.zeros((2, 1), dtype=torch.int32, device='cuda')
    zeros = torch.zeros(2, dtype=torch.int64, device='cuda')

    f_none, cu_none = flatten_v4_kv(win_cache, bo, kv_t, W, 0, 406, 200,
                                    slot=slot, raw_kv=raw_kv, raw_kv_lens=q_t, start_pos=sp_t)
    f_zero, cu_zero = flatten_v4_kv(win_cache, bo, kv_t, W, 0, 406, 200,
                                    slot=slot, raw_kv=raw_kv, raw_kv_lens=q_t, start_pos=sp_t, kv_floor=zeros)
    assert torch.equal(cu_none, cu_zero)
    n = int(cu_none[-1].item())
    assert torch.equal(f_none[:n], f_zero[:n])

    tok_seq = torch.cat([torch.zeros(12, dtype=torch.long, device='cuda'),
                         torch.ones(16, dtype=torch.long, device='cuda')])
    tok_pos = torch.cat([torch.arange(12, dtype=torch.long, device='cuda'),
                         torch.arange(16, dtype=torch.long, device='cuda')])
    uncomp = torch.tensor([140, 66], dtype=torch.int32, device='cuda')
    i_none, l_none = build_prefill_sparse_indices(sp_t, kv_t, tok_seq, tok_pos, cu_none, uncomp, W)
    i_zero, l_zero = build_prefill_sparse_indices(sp_t, kv_t, tok_seq, tok_pos, cu_zero, uncomp, W, kv_floor=zeros)
    assert torch.equal(i_none, i_zero) and torch.equal(l_none, l_zero)


@pytest.mark.parametrize('ratio', [0, 1])
@cuda_sm90
def test_v41_build_replay_and_attention_ragged_poisoned_window(ratio: int):
    """V41AttentionMetadata.build_replay sizes flat KV via sum_uncomp, ignores
    poisoned window, and updates ring."""
    torch.manual_seed(1220 + ratio)
    W = WINDOW_SIZE
    orig_q = [256, 32, 16]
    kv_lens = [320, 200, 16]
    kept_q = [128, 32, 16]
    floors = [192, 0, 0]
    slot = torch.tensor([1, 0, 2], dtype=torch.long, device='cuda')

    max_blocks = math.ceil(max(kv_lens) / BLOCK_SIZE)
    bo = torch.arange(3 * max_blocks, dtype=torch.int32, device='cuda').view(3, max_blocks)
    full_meta = _make_step_meta(orig_q, kv_lens, bo, slot, is_decoding=False)
    orig_q_before = full_meta.q_seqlens.clone()

    kept_q_t = torch.tensor(kept_q, dtype=torch.int32, device='cuda')
    floor_t = torch.tensor(floors, dtype=torch.int64, device='cuda')
    replay_meta = V41AttentionMetadata.build_replay(full_meta, kept_q_t, floor_t, slot, window_size=W)
    replay_meta_host = V41AttentionMetadata.build_replay(
        full_meta, kept_q_t, floor_t, slot, window_size=W, max_q_seqlen=128, sum_uncompressed_kv=304)
    assert torch.equal(full_meta.q_seqlens, orig_q_before)
    assert full_meta.kv_floor is None
    assert replay_meta.max_q_seqlen == 128
    # sum_uncomp = 128 + (128 + 32) + 16 = 304 (strictly smaller than sum_kv = 536).
    # Without the host count, bound the workspace without a device reduction.
    upper = min(sum(kv_lens), sum(kept_q) + len(kept_q) * W)
    assert 304 <= replay_meta.get_ratio_meta(0).prefill.total_flat_kv_tokens == upper
    assert replay_meta_host.get_ratio_meta(0).prefill.total_flat_kv_tokens == 304
    assert replay_meta.get_ratio_meta(1).prefill.total_flat_kv_tokens == upper + sum(kv_lens)

    win_cache = torch.zeros((3, W, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    _poison_fp8_window(win_cache, 1)  # trimmed seq 0 poisoned
    prev1 = torch.randn((128, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    _pack_window_slice(prev1, win_cache, 0, 200 - 32 - 128)  # [40..167]
    win0_deq = _dequant_v4_fp8_584(win_cache[0])
    prev1_deq = win0_deq[(torch.arange(128, device='cuda') + 40) % W]

    comp_cache = None
    idx_out = None
    comp_deq_per_seq: list[torch.Tensor] = []
    total_kept = sum(kept_q)
    if ratio == 1:
        comp_cache = torch.zeros((3 * max_blocks, BLOCK_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
        for s_i, kvl in enumerate(kv_lens):
            ckv = torch.randn((kvl, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
            fill_compressed_kv(
                ckv, None, torch.tensor([0, kvl], dtype=torch.int32, device='cuda'),
                torch.tensor([kvl], dtype=torch.int32, device='cuda'),
                bo[s_i:s_i + 1], 1, BLOCK_SIZE, kvl, fp8_cache=comp_cache, is_decoding=False,
            )
            comp_deq_per_seq.append(
                _dequant_v4_fp8_584(comp_cache[bo[s_i].long()]).reshape(-1, HEAD_DIM)[:kvl])
        idx_k = torch.randn((max(kv_lens), INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
        idx_cache = torch.zeros((3 * max_blocks, BLOCK_SIZE, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
        kv_v, ks_v = _get_v4_packed_index_cache_views(idx_cache, INDEX_HEAD_DIM)
        for s_i, kvl in enumerate(kv_lens):
            fill_compressed_kv(
                idx_k[:kvl], kv_v, torch.tensor([0, kvl], dtype=torch.int32, device='cuda'),
                torch.tensor([kvl], dtype=torch.int32, device='cuda'),
                bo[s_i:s_i + 1], 1, BLOCK_SIZE, kvl, kv_scale_cache=ks_v, is_decoding=False,
            )
        src = V41IndexerRunner(index_topk=32, compress_ratio=1, is_candidate_source=True,
                               candidate_topk_blocks=16, candidate_block_size=8)
        dst = V41IndexerRunner(index_topk=32, compress_ratio=1, uses_candidates=True,
                               candidate_topk_blocks=16, candidate_block_size=8)
        qi = torch.randn((1, total_kept, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
        wi = torch.randn((1, total_kept, 32), dtype=torch.float32, device='cuda') * 0.1
        _, cand = src(qi, wi, idx_cache, replay_meta)
        idx_out, _ = dst(qi, wi, idx_cache, replay_meta, candidate_blocks=cand)
        _assert_left_packed(idx_out.indices_in_kvcache, idx_out.topk_length)

    q_kept = torch.randn((1, total_kept, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    kv_kept = torch.randn((1, total_kept, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.randn((16, ), dtype=torch.float32, device='cuda') * 0.2
    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=W, compress_ratio=ratio)

    out = runner(q_kept, kv_kept, sink, replay_meta, win_cache, comp_cache, slot, index_out=idx_out)
    assert out.shape == (1, total_kept, 16, HEAD_DIM)
    assert torch.isfinite(out).all(), 'poisoned window leaked into attention output'

    # Spot-check against exact FP32 reference (first & last kept row of each sequence).
    offsets = [0, 128, 160]
    for s_i, (off, kq, kvl) in enumerate(zip(offsets, kept_q, kv_lens)):
        for pos in (0, kq - 1):
            row = off + pos
            if s_i == 0:
                win_vis = kv_kept[0, off:off + pos + 1].float()
            elif s_i == 1:
                win_vis = torch.cat([prev1_deq[pos + 1:], kv_kept[0, off:off + pos + 1].float()], dim=0)
            else:
                win_vis = kv_kept[0, off:off + pos + 1].float()
            if ratio == 1:
                n_sel = int(idx_out.topk_length[row].item())
                sel = idx_out.indices_in_kvcache[row, :n_sel].long()
                assert (sel < (kvl - kq + pos + 1)).all()
                kv_vis = torch.cat([win_vis, comp_deq_per_seq[s_i][sel]], dim=0)
            else:
                kv_vis = win_vis
            ref = _ref_sparse_attn(q_kept[0, row], kv_vis, sink)
            torch.testing.assert_close(out[0, row].float(), ref, atol=0.05, rtol=0.05)

    # Ring buffer after replay: slot 1 fully overwritten with [192..319] (no NaN left), slot 0 has [72..199].
    win_deq = _dequant_v4_fp8_584(win_cache)
    slot1_deq = win_deq[1][(torch.arange(W, device='cuda') + 192) % W]
    assert torch.isfinite(slot1_deq).all()
    torch.testing.assert_close(slot1_deq, kv_kept[0, :128].float(), atol=0.1, rtol=0.1)
    slot0_old = win_deq[0][(torch.arange(96, device='cuda') + 72) % W]
    torch.testing.assert_close(slot0_old, prev1_deq[32:], atol=1e-4, rtol=1e-4)
    slot0_new = win_deq[0][(torch.arange(32, device='cuda') + 168) % W]
    torch.testing.assert_close(slot0_new, kv_kept[0, 128:160].float(), atol=0.1, rtol=0.1)

    # Subsequent decode step works cleanly with the updated ring buffers.
    dec_kv_lens = [321, 201, 17]
    max_b_d = math.ceil(max(dec_kv_lens) / BLOCK_SIZE)
    bo_d = torch.arange(3 * max_b_d, dtype=torch.int32, device='cuda').view(3, max_b_d)
    if ratio == 1 and max_b_d > max_blocks:
        comp_d = torch.zeros((3 * max_b_d, BLOCK_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
        for s_i in range(3):
            comp_d[bo_d[s_i, :max_blocks].long()] = comp_cache[bo[s_i].long()]
    else:
        comp_d = comp_cache
    dec_meta = _make_step_meta([1, 1, 1], dec_kv_lens, bo_d, slot, is_decoding=True)
    q_dec = torch.randn((3, 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    kv_dec = torch.randn((3, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    out_dec = runner(q_dec, kv_dec, sink, dec_meta, win_cache, comp_d, slot, index_out=None)
    assert torch.isfinite(out_dec).all()


@cuda_sm90
def test_v41_build_replay_multi_chunk_and_validation():
    """Multi-chunk 256+256+16 replay transitions cleanly to untrimmed tail
    chunk; invalid args raise ValueError."""
    torch.manual_seed(1250)
    W = WINDOW_SIZE
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    bo = torch.arange(9, dtype=torch.int32, device='cuda').view(1, 9)
    win_cache = torch.zeros((1, W, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    _poison_fp8_window(win_cache, 0)

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=W, compress_ratio=0)
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')
    kv_all = torch.randn((528, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4
    q_all = torch.randn((528, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.4

    # Chunk 1: [0..255] trimmed to [128..255]
    m1 = V41AttentionMetadata.build_replay(
        _make_step_meta([256], [256], bo, slot, False),
        torch.tensor([128], device='cuda'), torch.tensor([128], device='cuda'), slot, window_size=W)
    assert torch.isfinite(runner(q_all[128:256].unsqueeze(0), kv_all[128:256].unsqueeze(0),
                                 sink, m1, win_cache, None, slot)).all()

    # Chunk 2: [256..511] trimmed to [384..511]
    m2 = V41AttentionMetadata.build_replay(
        _make_step_meta([256], [512], bo, slot, False),
        torch.tensor([128], device='cuda'), torch.tensor([384], device='cuda'), slot, window_size=W)
    assert torch.isfinite(runner(q_all[384:512].unsqueeze(0), kv_all[384:512].unsqueeze(0),
                                 sink, m2, win_cache, None, slot)).all()
    prev2_deq = _dequant_v4_fp8_584(win_cache[0])[(torch.arange(W, device='cuda') + 384) % W]

    # Chunk 3 (untrimmed tail): [512..527], floor=0 -> reads [384..511] from win_cache!
    m3 = V41AttentionMetadata.build_replay(
        _make_step_meta([16], [528], bo, slot, False),
        torch.tensor([16], device='cuda'), torch.tensor([0], device='cuda'), slot, window_size=W)
    out3 = runner(q_all[512:528].unsqueeze(0), kv_all[512:528].unsqueeze(0), sink, m3, win_cache, None, slot)
    ref_last = _ref_sparse_attn(q_all[527], torch.cat([prev2_deq[16:], kv_all[512:528].float()], dim=0), sink)
    torch.testing.assert_close(out3[0, 15].float(), ref_last, atol=0.05, rtol=0.05)

    # Defensive kv_floor > start_pos clamps prev_window_len to 0 without error.
    m_over = V41AttentionMetadata.build_replay(
        _make_step_meta([16], [528], bo, slot, False),
        torch.tensor([16], device='cuda'), torch.tensor([999], device='cuda'), slot, window_size=W)
    assert m_over.prefill_shared.uncompressed_kv_lens.tolist() == [16]

    # Validation checks.
    dec_meta = _make_step_meta([1], [10], bo, slot, is_decoding=True)
    with pytest.raises(ValueError, match='prefill'):
        V41AttentionMetadata.build_replay(dec_meta, torch.tensor([1], device='cuda'),
                                          torch.tensor([0], device='cuda'), slot)
    pre_meta = _make_step_meta([16], [16], bo, slot, is_decoding=False)
    with pytest.raises(ValueError, match='window_size'):
        V41AttentionMetadata.build_replay(pre_meta, torch.tensor([16], device='cuda'),
                                          torch.tensor([0], device='cuda'), slot, window_size=0)
    with pytest.raises(ValueError, match='kept_q_seqlens'):
        V41AttentionMetadata.build_replay(pre_meta, torch.tensor([8, 8], device='cuda'),
                                          torch.tensor([0], device='cuda'), slot)
    with pytest.raises(ValueError, match='kv_floor'):
        V41AttentionMetadata.build_replay(pre_meta, torch.tensor([16], device='cuda'),
                                          torch.tensor([0, 0], device='cuda'), slot)


# ---------------------------------------------------------------------------
# 9. Phase-3 hardening: 64K+ grid-X & int64 flatten_v4_kv, tight sum_uncomp,
#    lazy flash_mla import, <=16K candidate bypass, deterministic top-k, out_dtype
# ---------------------------------------------------------------------------


@cuda_fp8
def test_flatten_v4_kv_grid_x_over_65535_and_int64_offsets():
    """Verify flatten_v4_kv handles max_flat_kv_len > 65535 (grid-X) and >2^31
    int64 output offsets."""
    torch.manual_seed(1400)
    W = WINDOW_SIZE
    bs = BLOCK_SIZE
    num_phys_blocks = 16

    # Populate compact physical block pool and window ring buffer with distinct FP8 tokens.
    pool_bf16 = torch.randn((num_phys_blocks * bs, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    comp_cache = torch.zeros((num_phys_blocks, bs, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    bo_init = torch.arange(num_phys_blocks, dtype=torch.int32, device='cuda').view(1, num_phys_blocks)
    fill_compressed_kv(
        pool_bf16,
        None,
        torch.tensor([0, num_phys_blocks * bs], dtype=torch.int32, device='cuda'),
        torch.tensor([num_phys_blocks * bs], dtype=torch.int32, device='cuda'),
        bo_init,
        1,
        bs,
        num_phys_blocks * bs,
        fp8_cache=comp_cache,
        is_decoding=False,
    )
    pool_deq = torch.cat([_dequant_v4_fp8_584(comp_cache[b]).to(torch.bfloat16) for b in range(num_phys_blocks)], dim=0)

    win_cache = torch.zeros((1, W, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    win_raw = torch.randn((W, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

    pack_window_tokens_fp8(
        win_raw,
        win_cache,
        torch.zeros((W, ), dtype=torch.long, device='cuda'),
        torch.arange(W, dtype=torch.long, device='cuda'),
    )
    win_deq = _dequant_v4_fp8_584(win_cache[0]).to(torch.bfloat16)

    # Part 1 (C01): max_flat_kv_len = 70129 > 65535 (CUDA grid-Y limit).
    kv_len = 70000
    q_len = 1
    start_pos = kv_len - q_len
    n_log_blks = math.ceil(kv_len / bs)
    bo_long = (torch.arange(n_log_blks, dtype=torch.int32, device='cuda') % num_phys_blocks).view(1, n_log_blks)
    raw_kv = torch.randn((q_len, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    flat_len = W + q_len + kv_len  # 70129 > 65535

    flat_kv, cu_k = flatten_v4_kv(
        win_cache,
        bo_long,
        torch.tensor([kv_len], dtype=torch.int32, device='cuda'),
        window_size=W,
        compress_ratio=1,
        total_kv_tokens=flat_len,
        max_flat_kv_len=flat_len,
        cu_q_seqlens=torch.tensor([0, q_len], dtype=torch.int32, device='cuda'),
        fp8_compressed_kv_cache=comp_cache,
        slot=slot,
        raw_kv=raw_kv,
        raw_kv_lens=torch.tensor([q_len], dtype=torch.int32, device='cuda'),
        start_pos=torch.tensor([start_pos], dtype=torch.long, device='cuda'),
    )
    assert cu_k.tolist() == [0, flat_len]
    # Check previous window, current raw_kv, and compressed tokens straddling 65535/65536 and tail.
    win_start = start_pos - W
    for t in (0, 63, 127):
        assert torch.equal(flat_kv[t, 0], win_deq[(win_start + t) % W])
    assert torch.equal(flat_kv[W, 0], raw_kv[0])
    for comp_pos in (0, 63, 64, 65400, 65534, 65535, 65536, 65537, 69999):
        phys_b = (comp_pos // bs) % num_phys_blocks
        off = comp_pos % bs
        assert torch.equal(flat_kv[W + q_len + comp_pos, 0], pool_deq[phys_b * bs + off])
    del flat_kv

    # Validate batch size > 65535 raises ValueError cleanly.
    with pytest.raises(ValueError, match='65535'):
        flatten_v4_kv(
            win_cache,
            torch.zeros((65536, 1), dtype=torch.int32, device='cuda'),
            torch.ones((65536, ), dtype=torch.int32, device='cuda'),
            window_size=W,
            compress_ratio=0,
            total_kv_tokens=65536,
            max_flat_kv_len=1,
        )

    # Part 2 (C02): out_row * stride_out_s > 2^31 - 1 (4,199,990 * 512 = 2,150,394,880).
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes >= 8 * (1024**3):
        hi_start = 4_199_990
        total_rows = hi_start + 10
        bo_2 = torch.tensor([[0], [1]], dtype=torch.int32, device='cuda')
        raw_2 = torch.randn((4, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
        cu_k_big = torch.tensor([0, hi_start, total_rows], dtype=torch.int32, device='cuda')
        flat_lens_big = torch.tensor([10, 10], dtype=torch.int32, device='cuda')
        flat_big, _ = flatten_v4_kv(
            win_cache,
            bo_2,
            torch.tensor([4, 4], dtype=torch.int32, device='cuda'),
            window_size=W,
            compress_ratio=1,
            total_kv_tokens=total_rows,
            max_flat_kv_len=10,
            cu_seqlens_k=cu_k_big,
            flat_kv_lens=flat_lens_big,
            cu_q_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32, device='cuda'),
            fp8_compressed_kv_cache=comp_cache,
            slot=torch.tensor([0, 0], dtype=torch.long, device='cuda'),
            raw_kv=raw_2,
            raw_kv_lens=torch.tensor([2, 2], dtype=torch.int32, device='cuda'),
            start_pos=torch.tensor([2, 2], dtype=torch.long, device='cuda'),
        )
        # Seq 0 writes [0..7] (2 prev_win + 2 raw + 4 comp); seq 1 writes [hi_start..hi_start+7].
        assert torch.equal(flat_big[0:2, 0], win_deq[0:2])
        assert torch.equal(flat_big[2:4, 0], raw_2[0:2])
        assert torch.equal(flat_big[4:8, 0], pool_deq[0:4])
        assert torch.equal(flat_big[hi_start:hi_start + 2, 0], win_deq[0:2])
        assert torch.equal(flat_big[hi_start + 2:hi_start + 4, 0], raw_2[2:4])
        assert torch.equal(flat_big[hi_start + 4:hi_start + 8, 0], pool_deq[bs:bs + 4])
        del flat_big
        torch.cuda.empty_cache()


@cuda_sm90
def test_v41_prefill_tight_sum_uncomp_lazy_flash_mla_and_cache_key(monkeypatch: pytest.MonkeyPatch):
    """Verify tight sum_uncomp upper bound (C06), lazy flash_mla import (A04),
    and (id, ratio) cache key."""
    bsz = 128
    kv_len = 32769
    q_lens = [1] * bsz
    kv_lens = [kv_len] * bsz
    bo = torch.zeros((bsz, 1), dtype=torch.int32, device='cuda')
    slot = torch.arange(bsz, dtype=torch.long, device='cuda')
    meta = _make_step_meta(q_lens, kv_lens, bo, slot, is_decoding=False)
    expected_uncomp = bsz * (1 + WINDOW_SIZE)  # 16,512 vs sum_kv = 4,194,432 (254x reduction)
    assert meta.get_ratio_meta(0).prefill.total_flat_kv_tokens == expected_uncomp
    assert meta.get_ratio_meta(1).prefill.total_flat_kv_tokens == expected_uncomp + sum(kv_lens)
    assert meta.get_ratio_meta(2).prefill.total_flat_kv_tokens == expected_uncomp + sum(kv_lens) // 2

    # Explicit step_ctx.sum_q_seqlen is respected when provided.
    attn_meta = SimpleNamespace(
        is_decoding=False,
        block_offsets=bo[:2],
        q_seqlens=torch.tensor([1, 10], dtype=torch.int32, device='cuda'),
        kv_seqlens=torch.tensor([1000, 1000], dtype=torch.int32, device='cuda'),
        cu_seqlens_q=torch.tensor([0, 1, 11], dtype=torch.int32, device='cuda'),
        cu_seqlens_k=None,
    )
    step_ctx = SimpleNamespace(
        is_decoding=False,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=4),
        max_kv_seqlen=1000,
        max_q_seqlen=10,
        sum_kv_seqlen=2000,
        sum_q_seqlen=11,
    )
    meta_rag = V41AttentionMetadata.from_step_context(attn_meta, step_ctx, window_size=WINDOW_SIZE, slot=slot[:2])
    assert meta_rag.get_ratio_meta(0).prefill.total_flat_kv_tokens == 11 + 2 * WINDOW_SIZE

    # N07: inconsistent sum_q_seqlen < actual token count must raise ValueError (never under-allocate flat_kv).
    step_ctx_bad = SimpleNamespace(
        is_decoding=False, input_ids=torch.empty(11, device=slot.device),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=4),
        max_kv_seqlen=1000,
        max_q_seqlen=10,
        sum_kv_seqlen=2000,
        sum_q_seqlen=5,
    )
    with pytest.raises(ValueError, match='Inconsistent sum_q_seqlen'):
        V41AttentionMetadata.from_step_context(attn_meta, step_ctx_bad, window_size=WINDOW_SIZE, slot=slot[:2])
    # Oversized sum_q_seqlen >= actual_q succeeds and still uses tight actual_q bound.
    step_ctx_hi = SimpleNamespace(
        is_decoding=False, input_ids=torch.empty(11, device=slot.device),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=4),
        max_kv_seqlen=1000,
        max_q_seqlen=10,
        sum_kv_seqlen=2000,
        sum_q_seqlen=20,
    )
    meta_hi = V41AttentionMetadata.from_step_context(attn_meta, step_ctx_hi, window_size=WINDOW_SIZE, slot=slot[:2])
    assert meta_hi.get_ratio_meta(0).prefill.total_flat_kv_tokens == 11 + 2 * WINDOW_SIZE
    # Direct callers can supply only a loose allocation bound. Never turn
    # that bound into indices for non-existent packed rows.
    del step_ctx_hi.input_ids
    direct = V41AttentionMetadata.from_step_context(attn_meta, step_ctx_hi, window_size=WINDOW_SIZE, slot=slot[:2])
    assert direct.sum_q_seqlen == direct.prefill_shared.token_seq.numel() == 11
    assert direct.prefill_shared.token_seq.max().item() == 1
    del step_ctx_bad.input_ids
    with pytest.raises(ValueError, match='Inconsistent sum_q_seqlen'):
        V41AttentionMetadata.from_step_context(attn_meta, step_ctx_bad, window_size=WINDOW_SIZE, slot=slot[:2])

    # A04: V41AttentionRunner.__init__ does not eagerly import flash_mla.
    monkeypatch.setitem(sys.modules, 'flash_mla', None)
    runner_lazy = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)
    assert runner_lazy._flash_mla is None

    # decode_comp_cache keys on (id(index_out), compress_ratio) so r=1 and r=2 never collide.
    monkeypatch.undo()
    bo_d = torch.tensor([[1, 0]], dtype=torch.int32, device='cuda')
    meta_d = _make_step_meta([1], [128], bo_d, slot[:1], is_decoding=True)
    win_c = torch.zeros((1, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    comp_r1 = torch.zeros((2, BLOCK_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    comp_r2 = torch.zeros((2, BLOCK_SIZE // 2, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    q_d = torch.randn((1, 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.2
    kv_d = torch.randn((1, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.2
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')
    shared_idx = V4IndexerOutput(
        indices_in_kvcache=torch.tensor([[0, 1, 31, 32]], dtype=torch.int32, device='cuda'),
        topk_length=torch.tensor([4], dtype=torch.int32, device='cuda'),
    )
    r1 = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)
    r2 = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=2)
    r1(q_d, kv_d, sink, meta_d, win_c, comp_r1, slot[:1], index_out=shared_idx)
    r2(q_d, kv_d, sink, meta_d, win_c, comp_r2, slot[:1], index_out=shared_idx)
    assert (id(shared_idx), 1) in meta_d.decode_comp_cache
    assert (id(shared_idx), 2) in meta_d.decode_comp_cache
    assert not torch.equal(
        meta_d.decode_comp_cache[(id(shared_idx), 1)][1],
        meta_d.decode_comp_cache[(id(shared_idx), 2)][1],
    )


@pytest.mark.parametrize('is_decoding', [False, True])
@cuda_fp8
def test_v41_indexer_candidate_bypass_parity_and_deterministic(
    is_decoding: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify <= cand_cap bypass skips candidate select/gather with exact
    parity, and deterministic=True propagates."""
    torch.manual_seed(1500 + int(is_decoding))
    raw_len = 1024
    n_blks = raw_len // BLOCK_SIZE
    bo = torch.arange(n_blks, dtype=torch.int32, device='cuda').unsqueeze(0).flip(1).contiguous()
    k_bf16 = torch.randn((raw_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo, ratio=1, num_blocks=n_blks)
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    if is_decoding:
        T = 1
        meta = _make_step_meta([1], [raw_len], bo, slot, is_decoding=True)
        q = torch.randn((1, 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
        w = torch.ones((1, 1, 32), dtype=torch.float32, device='cuda') * 0.1
    else:
        T = 6
        meta = _make_step_meta([T], [raw_len], bo, slot, is_decoding=False)
        q = torch.randn((1, T, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
        w = torch.ones((1, T, 32), dtype=torch.float32, device='cuda') * 0.1

    # 1. Bypass regime: max_k_seqlen (1024) <= cand_cap (2048 * 8 = 16384).
    src_bypass = V41IndexerRunner(index_topk=512, compress_ratio=1, is_candidate_source=True)
    dst_bypass = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True)
    orig_sel = v41_indexer_mod.select_candidate_blocks
    orig_gather = v41_indexer_mod._select_from_candidates

    def _forbid(*args, **kwargs):
        raise AssertionError('candidate selection/gather must be bypassed when max_k_seqlen <= cand_cap')

    monkeypatch.setattr(v41_indexer_mod, 'select_candidate_blocks', _forbid)
    monkeypatch.setattr(v41_indexer_mod, '_select_from_candidates', _forbid)
    out_src, cand = src_bypass(q, w, idx_cache, meta)
    assert cand is None
    out_dst, _ = dst_bypass(q, w, idx_cache, meta, candidate_blocks=cand)
    monkeypatch.undo()

    # Exact parity against explicit all-blocks candidate tensor.
    all_blks = torch.arange(raw_len // 8, dtype=torch.int32, device='cuda').unsqueeze(0).expand(T, -1).contiguous()
    out_explicit, _ = dst_bypass(q, w, idx_cache, meta, candidate_blocks=all_blks)
    assert torch.equal(out_dst.topk_length, out_explicit.topk_length)
    _assert_left_packed(out_dst.indices_in_kvcache, out_dst.topk_length)
    for r in range(T):
        k = int(out_dst.topk_length[r].item())
        assert set(out_dst.indices_in_kvcache[r, :k].tolist()) == set(out_explicit.indices_in_kvcache[r, :k].tolist())
        assert set(out_src.indices_in_kvcache[r, :k].tolist()) == set(out_dst.indices_in_kvcache[r, :k].tolist())

    # Also verify chunked bypass path (max_score_bytes forces 2 rows/chunk in prefill).
    if not is_decoding:
        src_chk = V41IndexerRunner(index_topk=512, compress_ratio=1, is_candidate_source=True,
                                   max_score_bytes=raw_len * 4 * 2)
        dst_chk = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True,
                                   max_score_bytes=raw_len * 4 * 2)
        _, cand_c = src_chk(q, w, idx_cache, meta)
        assert cand_c is None
        out_chk, _ = dst_chk(q, w, idx_cache, meta, candidate_blocks=None)
        assert torch.equal(out_chk.topk_length, out_dst.topk_length)
        for r in range(T):
            k = int(out_chk.topk_length[r].item())
            assert set(out_chk.indices_in_kvcache[r, :k].tolist()) == set(out_dst.indices_in_kvcache[r, :k].tolist())

    # 2. Above cand_cap: candidate_topk_blocks=64 -> cand_cap=512 < 1024.
    src_over = V41IndexerRunner(index_topk=512, compress_ratio=1, is_candidate_source=True,
                                candidate_topk_blocks=64, candidate_block_size=8)
    dst_over = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True,
                                candidate_topk_blocks=64, candidate_block_size=8)
    _, cand_over = src_over(q, w, idx_cache, meta)
    assert cand_over is not None and cand_over.shape == (T, 64)
    with pytest.raises(ValueError, match='candidate_blocks is required'):
        dst_over(q, w, idx_cache, meta, candidate_blocks=None)
    out_over, _ = dst_over(q, w, idx_cache, meta, candidate_blocks=cand_over)
    _assert_left_packed(out_over.indices_in_kvcache, out_over.topk_length)
    assert orig_sel is not None and orig_gather is not None

    # 3. Deterministic sparse_index_topk propagation (R13) & left-packing with interleaved -1 blocks.
    det_calls: list[bool] = []
    orig_topk = v41_indexer_mod.sparse_index_topk

    def _spy_topk(*args, **kwargs):
        det_calls.append(bool(kwargs.get('deterministic', False)))
        return orig_topk(*args, **kwargs)

    monkeypatch.setattr(v41_indexer_mod, 'sparse_index_topk', _spy_topk)
    det_runner = V41IndexerRunner(index_topk=512, compress_ratio=1, deterministic=True)
    # Tied zero keys exercise cutoff tie-breaking deterministically.
    q_tied = torch.zeros_like(q)
    out_det1, _ = det_runner(q_tied, w, idx_cache, meta)
    out_det2, _ = det_runner(q_tied, w, idx_cache, meta)
    assert det_calls and all(det_calls)
    assert torch.equal(out_det1.indices_in_kvcache, out_det2.indices_in_kvcache)
    assert torch.equal(out_det1.topk_length, out_det2.topk_length)
    _assert_left_packed(out_det1.indices_in_kvcache, out_det1.topk_length)

    # Interleaved invalid candidate blocks BEFORE valid blocks under deterministic=True must remain left-packed.
    det_dst = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True,
                               candidate_topk_blocks=80, candidate_block_size=8, deterministic=True)
    cb_interleaved = torch.full((T, 80), -1, dtype=torch.int32, device='cuda')
    cb_interleaved[:, 10] = 3
    cb_interleaved[:, 45] = 0
    cb_interleaved[:, 79] = 127
    det_calls.clear()
    out_inter, _ = det_dst(q_tied, w, idx_cache, meta, candidate_blocks=cb_interleaved)
    assert det_calls and all(det_calls)
    _assert_left_packed(out_inter.indices_in_kvcache, out_inter.topk_length)
    row_cls = meta.get_ratio_meta(1).index_score_meta.topk_seqlens.tolist()
    for r, cl_r in enumerate(row_cls):
        expected_pos = {b * 8 + o for b in (0, 3, 127) for o in range(8) if b * 8 + o < cl_r}
        assert out_inter.topk_length[r].item() == len(expected_pos)
        assert set(out_inter.indices_in_kvcache[r, :len(expected_pos)].tolist()) == expected_pos

    # select_candidate_blocks deterministic=True on > 2048 blocks.
    det_calls.clear()
    big_logits = torch.zeros((1, 20000), dtype=torch.float32, device='cuda')
    c_det1 = select_candidate_blocks(big_logits, 20000, topk_blocks=2048, block_size=8, deterministic=True)
    c_det2 = select_candidate_blocks(big_logits, 20000, topk_blocks=2048, block_size=8, deterministic=True)
    assert det_calls and all(det_calls)
    assert torch.equal(c_det1, c_det2)


@pytest.mark.parametrize('out_dtype', [torch.bfloat16, torch.float16, torch.float32])
@cuda
def test_c2_compress_out_dtype(out_dtype: torch.dtype):
    """Verify c2_compress_and_update_state honors configurable out_dtype
    (P3-2)."""
    torch.manual_seed(1600)
    L = 7
    D = HEAD_DIM
    kv = torch.randn((L, D), dtype=torch.float32, device='cuda') * 0.5
    sc = torch.randn((L, D), dtype=torch.float32, device='cuda') * 0.5
    bo = torch.zeros((1, 1), dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    state = torch.zeros((1, 2, 2, D), dtype=torch.float32, device='cuda')
    meta_p = _make_step_meta([L], [L], bo, slot, is_decoding=False)
    got_p = c2_compress_and_update_state(kv, sc, state, slot, meta_p, out_dtype=out_dtype)
    assert got_p.dtype == out_dtype
    for j in range(L // 2):
        w = torch.softmax(torch.stack([sc[2 * j], sc[2 * j + 1]], dim=0), dim=0)
        ref_pair = (kv[2 * j] * w[0] + kv[2 * j + 1] * w[1]).to(out_dtype)
        torch.testing.assert_close(got_p[2 * j + 1].float(), ref_pair.float(), atol=1e-3, rtol=1e-3)

    # Decode step completing pair (6, 7)
    kv7 = torch.randn((1, D), dtype=torch.float32, device='cuda') * 0.5
    sc7 = torch.randn((1, D), dtype=torch.float32, device='cuda') * 0.5
    meta_d = _make_step_meta([1], [L + 1], bo, slot, is_decoding=True)
    got_d = c2_compress_and_update_state(kv7, sc7, state, slot, meta_d, out_dtype=out_dtype)
    assert got_d.dtype == out_dtype
    w7 = torch.softmax(torch.stack([sc[6], sc7[0]], dim=0), dim=0)
    ref7 = (kv[6] * w7[0] + kv7[0] * w7[1]).to(out_dtype)
    torch.testing.assert_close(got_d[0].float(), ref7.float(), atol=1e-3, rtol=1e-3)

    with pytest.raises(ValueError, match='out_dtype'):
        c2_compress_and_update_state(kv, sc, state, slot, meta_p, out_dtype=torch.int32)


@pytest.mark.parametrize('ratio', [1, 2])
def test_prefill_index_k_cache_cpu(monkeypatch, ratio):
    from lmdeploy.pytorch.backends.compressor import V41CompressorBuildSpec
    from lmdeploy.pytorch.backends.cuda.op_backend import CudaOpsBackend
    from lmdeploy.pytorch.models.deepseek_v41 import model

    block_offsets = torch.zeros(1, 1, dtype=torch.int32)
    meta = V41AttentionMetadata(
        is_decoding=False, block_offsets=block_offsets, block_size=64, max_q_seqlen=1,
        kv_seqlens=torch.tensor([12]), sum_kv_seqlen=12, cu_q_seqlens=torch.tensor([0, 1]),
        prefill_shared=SimpleNamespace(token_seq=torch.tensor([0])))
    width = 12 // ratio
    meta.get_ratio_meta(ratio).index_score_meta = SimpleNamespace(
        block_offsets=block_offsets, context_lens=None, max_k_seqlen=width,
        topk_seqlens=torch.tensor([width], dtype=torch.int32))
    packed = torch.zeros((1, 64 // ratio, 1, 132), dtype=torch.uint8)
    q = torch.ones(1, 1, 128)
    gathers = []

    def gather(cache, *args, **kwargs):
        gathers.append(cache)
        return cache.clone(), torch.ones(width), torch.tensor([0, width], dtype=torch.int32)

    def score(q, keys, *args):
        # Make a stale hit visible in the selected indices.
        values = torch.arange(width, dtype=torch.float32).unsqueeze(0)
        return values if keys[0].sum() == 0 else -values

    monkeypatch.setattr(v41_indexer_mod, 'gather_paged_index_k', gather)
    monkeypatch.setattr(v41_indexer_mod, '_deep_gemm', SimpleNamespace(fp8_mqa_logits=score))
    monkeypatch.setattr(v41_indexer_mod, 'quant_fp8', lambda x, **kw: (x, torch.ones(1, 1)))
    monkeypatch.setattr(V41IndexerRunner, '_scoring_paths', lambda *args: (False, True))

    def run():
        runner = V41IndexerRunner(index_topk=3, compress_ratio=ratio, num_heads=1)
        return runner.forward(q, torch.ones(1, 1), packed, meta)[0].indices_in_kvcache

    first = run()
    assert first[0, 0] == width - 1 and torch.equal(first, run())
    assert len(gathers) == 1
    key = (id(packed), ratio)
    meta.prefill_index_k_cache[key] = (packed.clone(), *meta.prefill_index_k_cache[key][1:])
    assert torch.equal(first, run()) and len(gathers) == 2
    monkeypatch.setattr(model, '_apply_rotary_single_inplace', lambda *args: None)
    compressor = CudaOpsBackend.build_op(V41CompressorBuildSpec(ratio, 128))
    monkeypatch.setattr(compressor, 'fill_compressed_kv', lambda *a, **kw: packed.fill_(1))
    layer = SimpleNamespace(wk=torch.clone, k_norm=torch.clone, apply_rotary=None,
                            head_dim=128, rope_head_dim=64, compress_ratio=ratio, _compressor_impl=compressor)
    model.V41Indexer.write_k(layer, q[0], packed, meta, (None, None))
    assert key not in meta.prefill_index_k_cache
    assert run()[0, 0] == 0 and len(gathers) == 3


def test_v41_prefill_defers_page_table_expansion_256k_8k_cpu(monkeypatch):
    """Prefill metadata must defer expanding [T, max_blocks] until paged/Triton
    fallback accesses .block_offsets."""
    from dataclasses import replace
    from unittest.mock import Mock

    num_blocks = 4096  # 256K tokens at block_size=64
    kv_len = num_blocks * BLOCK_SIZE
    q_len = 8192
    seq_bo = torch.arange(num_blocks, dtype=torch.int32).view(1, num_blocks)
    slot = torch.tensor([0], dtype=torch.long)

    meta = _make_step_meta([q_len], [kv_len], seq_bo, slot, is_decoding=False, device='cpu')

    for ratio in (1, 2):
        score_meta = meta.get_ratio_meta(ratio).index_score_meta
        assert score_meta is not None
        assert score_meta._block_offsets is None
        assert score_meta.num_block_cols == num_blocks
        assert score_meta.seq_block_offsets is not None and score_meta.seq_block_offsets.shape == (1, num_blocks)
        assert score_meta.token_seq is not None and score_meta.token_seq.shape == (q_len,)
        # repr() and get_prefill_tp_shard_spec() must NOT trigger lazy materialization.
        assert 'materialized=False' in repr(score_meta)
        assert score_meta._block_offsets is None
        runner = V41IndexerRunner(index_topk=512, compress_ratio=ratio, num_heads=32, head_dim=INDEX_HEAD_DIM)
        assert runner.get_prefill_tp_shard_spec(q_len, meta, torch.device('cpu')) is None
        assert score_meta._block_offsets is None

    # Short-context bypass and contiguous prefill MQA path must NOT materialize _block_offsets.
    short_bo = torch.arange(4, dtype=torch.int32).view(1, 4)
    short_meta = _make_step_meta([8], [256], short_bo, slot, is_decoding=False, device='cpu')
    short_score = short_meta.get_ratio_meta(1).index_score_meta
    assert short_score._block_offsets is None
    q_short = torch.zeros((1, 8, 1, INDEX_HEAD_DIM), dtype=torch.bfloat16)
    w_short = torch.ones((1, 8, 1), dtype=torch.float32)
    idx_cache_short = torch.zeros((4, BLOCK_SIZE, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8)
    V41IndexerRunner(index_topk=512, compress_ratio=1, num_heads=1)(q_short, w_short, idx_cache_short, short_meta)
    assert short_score._block_offsets is None

    # Contiguous prefill MQA (index_topk < max_k_seqlen) also leaves _block_offsets unmaterialized.
    monkeypatch.setattr(
        v41_indexer_mod,
        'gather_paged_index_k',
        lambda cache, *a, **k: (
            torch.zeros((256, INDEX_HEAD_DIM), dtype=torch.bfloat16),
            torch.ones(256),
            torch.tensor([0, 256], dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        v41_indexer_mod,
        '_deep_gemm',
        SimpleNamespace(
            fp8_mqa_logits=lambda q_in, *a: torch.arange(256, dtype=torch.float32).expand(q_in.size(0), -1)
        ),
    )
    monkeypatch.setattr(v41_indexer_mod, 'quant_fp8', lambda x, **kw: (x, torch.ones(x.size(0), 1)))
    monkeypatch.setattr(V41IndexerRunner, '_scoring_paths', lambda *a: (False, True))
    for ratio in (1, 2):
        V41IndexerRunner(index_topk=3, compress_ratio=ratio, num_heads=1)(q_short, w_short, idx_cache_short, short_meta)
        assert short_meta.get_ratio_meta(ratio).index_score_meta._block_offsets is None

    # Fallback .block_offsets lazily materializes the exact [8192, 4096] int32 contiguous tensor and caches it.
    r1_score = meta.get_ratio_meta(1).index_score_meta
    r2_score = meta.get_ratio_meta(2).index_score_meta
    select = Mock(wraps=seq_bo.index_select)
    monkeypatch.setattr(seq_bo, 'index_select', select)
    expanded = r1_score.block_offsets
    assert r2_score.block_offsets is expanded
    select.assert_called_once()
    assert expanded.shape == (q_len, num_blocks)
    assert expanded.dtype == torch.int32
    assert expanded.is_contiguous()
    assert torch.equal(expanded, seq_bo.expand(q_len, num_blocks))
    assert r1_score._block_offsets is expanded
    assert r1_score.block_offsets is expanded

    # dataclasses.replace preserves materialized block_offsets seamlessly.
    replaced = replace(r1_score, max_k_seqlen=1024)
    assert replaced.max_k_seqlen == 1024
    assert replaced._block_offsets is expanded
    assert replaced.num_block_cols == num_blocks
