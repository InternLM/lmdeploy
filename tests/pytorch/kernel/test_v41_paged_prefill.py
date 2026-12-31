# Copyright (c) OpenMMLab. All rights reserved.
"""Compact SWA pages, causal indexing and V4.1 paged prefill dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.attention import v41
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.kernels.cuda import v4_pack_window as pack
from lmdeploy.pytorch.kernels.cuda import v4_sparse_indices as sparse

_HAS_CUDA_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
_HAS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
cuda_sm90 = pytest.mark.skipif(not _HAS_SM90, reason='CUDA SM90+ required for FlashMLA FP8 / Hopper kernels')


_KERNEL_DEVICES = ['cuda'] if torch.cuda.is_available() else ['cpu']


@pytest.fixture(params=_KERNEL_DEVICES)
def kernel_device(request):
    """Exercise the actual Triton programs on CUDA when available, else CPU
    interpreter."""
    if request.param == 'cpu':
        request.getfixturevalue('cpu_interpreter')
    elif not _HAS_CUDA_FP8:
        pytest.skip('Triton fp8e4nv requires SM89+')
    return request.param


@pytest.fixture
def cpu_interpreter(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip('Triton CPU interpreter globally patches triton.language and conflicts with CUDA JIT')
    from triton.runtime.interpreter import InterpretedFunction

    for module, names in (
        (pack.tl, ('max',)),
        (pack, ('_quantize_window_nope', '_pack_prefill_swa_fp8_kernel', '_pack_window_tokens_fp8_kernel')),
        (sparse, ('_build_prefill_swa_sparse_indices_kernel', '_build_decode_compressed_sparse_indices_kernel',
                  '_build_decode_verify_compressed_sparse_indices_kernel')),
    ):
        for name in names:
            kernel = getattr(module, name)
            if not isinstance(kernel, InterpretedFunction):
                monkeypatch.setattr(module, name, InterpretedFunction(kernel.fn))


def _page_bytes(cache):
    """Read the independent payload and scale partitions, excluding scale
    padding."""
    entries = cache.size(1)
    flat = cache.view(torch.uint8).reshape(cache.size(0), -1)
    payload = flat[:, :entries * 576].reshape(-1, entries, 576)
    scales = flat[:, entries * 576:].reshape(-1, entries, 8)
    return torch.cat((payload, scales[:, :, :7]), dim=-1)


@pytest.mark.parametrize('with_floor', [False, True])
def test_pack_and_index_ragged_swa(kernel_device, with_floor):
    device = kernel_device
    if device == 'cuda' and not _HAS_CUDA_FP8:
        pytest.skip('CUDA SM89+ required for Triton fp8e4nv kernels')
    starts = [0, 151, 259, 17]
    queries = [7, 68, 4, 2]
    slots = [2, 0, 1, -1]
    floors = [0, 135, 261, 0] if with_floor else [0] * len(starts)
    bases = [min(max(s - 128, f), s) for s, f in zip(starts, floors)]
    lengths = [s - base + q for s, base, q in zip(starts, bases, queries)]

    def vec(data, dtype=torch.long):
        return torch.tensor(data, dtype=dtype, device=device)

    def prefix(data):
        return vec([0, *data]).cumsum(0, dtype=torch.int32)

    slot, start, cu_q, cu_swa = vec(slots), vec(starts), prefix(queries), prefix(lengths)
    floor = vec(floors, torch.int32) if with_floor else None
    # Non-contiguous outer stride, wraparound at 144 and poisoned bytes before the floor.
    ring = torch.randint(256, (3, 2, 144, 584), dtype=torch.uint8, device=device)[:, 1]
    before = ring.clone()
    raw = torch.randn(sum(queries), 512, dtype=torch.bfloat16, device=device)
    npages = (sum(lengths) + 63) // 64
    buf = torch.full((npages + 1, 64, 1, 584), 173, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    got = pack.pack_prefill_swa_fp8(
        ring, raw, slot, start, cu_q, cu_swa, vec(lengths, torch.int32), 128, sum(lengths), max(lengths),
        kv_floor=floor, out=buf)
    assert got.data_ptr() == buf.data_ptr() and got.shape == (npages, 64, 1, 584)
    assert (buf[-1].view(torch.uint8) == 173).all() and torch.equal(before, ring)
    # Compare raw rows with the persistent-ring quantizer and historical rows byte for byte.
    ref = torch.zeros(1, sum(queries), 584, device=device, dtype=torch.float8_e4m3fn)
    pack.pack_window_tokens_fp8(raw, ref, vec([0] * len(raw)), torch.arange(len(raw), device=device))
    raw_rows, history = _page_bytes(ref)[0], _page_bytes(ring)
    expected = []
    seqs, positions, expected_indices, counts, padded = [], [], [], [], []
    for b, (s, q, sid, base) in enumerate(zip(starts, queries, slots, bases)):
        if sid >= 0:
            expected.append(history[sid, torch.arange(base, s, device=device) % 144])
        else:
            expected.append(history.new_zeros((s - base, 583)))
        expected.append(raw_rows[sum(queries[:b]):sum(queries[:b + 1])])
        for pos in range(q):
            first = max(s + pos - 127, floors[b])
            visible = [] if sid < 0 else [sum(lengths[:b]) + j - base for j in range(first, s + pos + 1)]
            seqs.append(b)
            positions.append(pos)
            counts.append(len(visible))
            padded.append(sid < 0)
            expected_indices.append(visible + [-1] * (128 - len(visible)))
    assert torch.equal(_page_bytes(got).flatten(0, 1)[:sum(lengths)], torch.cat(expected))
    # Additional invalid positions are distinct from a live row with zero visible keys.
    indices, cute, fm, mask = sparse.build_prefill_swa_sparse_indices(
        start, vec(queries), vec(seqs + [1, 1]), vec(positions + [-1, queries[1]]),
        slot, cu_swa, 128, kv_floor=floor)
    assert indices.shape == (sum(queries) + 2, 1, 128)
    assert torch.equal(indices[:, 0], vec(expected_indices + [[-1] * 128] * 2, torch.int32))
    assert torch.equal(cute, vec(counts + [0, 0], torch.int32))
    assert torch.equal(fm, cute.clamp_min(1))
    assert torch.equal(mask, vec(padded + [True, True], torch.bool))


@pytest.mark.parametrize('ratio', [1, 2])
def test_trimmed_compressed_pages(kernel_device, ratio):
    entries = 64 // ratio
    blocks = torch.tensor([[2, -1], [-1, 3]], dtype=torch.int32, device=kernel_device)
    cols = torch.tensor([[0, entries + 1, -1, entries * 2]] * 2, dtype=torch.int32, device=kernel_device)
    expected = torch.full((2, 1, 128), -1, dtype=torch.int32, device=kernel_device)
    expected[0, 0, 0] = 2 * entries
    expected[1, 0, 1] = 3 * entries + 1
    assert torch.equal(sparse.build_decode_compressed_sparse_indices(cols[:, None], blocks, 64, ratio), expected)
    seq = torch.tensor([1, 0, 1], device=kernel_device)
    result = sparse.build_decode_verify_compressed_sparse_indices(cols[seq], blocks, seq, 64, ratio)
    assert torch.equal(result, expected[seq])


def _prefill_meta(q_lens, starts, slots, floors=None, device='cpu'):
    kv_lens = [q + s for q, s in zip(q_lens, starts)]
    width = (max(kv_lens) + 63) // 64
    offsets = torch.arange(width * len(starts), dtype=torch.int32, device=device).flip(0).view(-1, width)
    cu_q = torch.tensor([0, *q_lens], device=device).cumsum(0, dtype=torch.int32)
    meta = V41AttentionMetadata(
        is_decoding=False, block_offsets=offsets, block_size=64, cu_q_seqlens=cu_q,
        kv_seqlens=torch.tensor(kv_lens, device=device, dtype=torch.int32),
        q_seqlens=torch.tensor(q_lens, device=device, dtype=torch.int32), start_pos=torch.tensor(starts, device=device),
        sum_q_seqlen=sum(q_lens), sum_kv_seqlen=sum(kv_lens), max_q_seqlen=max(q_lens),
        max_kv_seqlen=max(kv_lens), ring_storage_capacity=144)
    floor = None if floors is None else torch.tensor(floors, device=device)
    V41AttentionMetadata._precompute_prefill(meta, 128, slots, kv_floor=floor)
    return meta


def test_paged_prefill_policy_cpu(monkeypatch):
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_RATIO', raising=False)
    runner = V41AttentionRunner(compress_ratio=2)
    q = SimpleNamespace(is_cuda=True)
    index = object()
    meta = SimpleNamespace(max_kv_seqlen=4095, sum_kv_seqlen=4095, sum_q_seqlen=32, block_offsets=torch.empty(1, 1))
    assert not runner._should_use_paged_prefill(meta, q, index)
    # Resolving the normal flatten function on a short step must not pin the fallback.
    assert callable(runner._flatten_v4_kv)
    # High KV/Q ratio (4096 // 2 = 2048 >= 48 * 32 = 1536) enables paged prefill.
    meta.max_kv_seqlen = 4096
    meta.sum_kv_seqlen = 4096
    assert runner._should_use_paged_prefill(meta, q, index)
    # Full 8K chunk (8192 // 2 = 4096 < 48 * 8192) stays on flash_mla_sparse_fwd.
    meta.max_kv_seqlen = 8192
    meta.sum_kv_seqlen = 8192
    meta.sum_q_seqlen = 8192
    assert not runner._should_use_paged_prefill(meta, q, index)
    # 125K YOCO tail (128K // 2 = 64K >= 48 * 128) uses paged prefill.
    meta.max_kv_seqlen = 128000
    meta.sum_kv_seqlen = 128000
    meta.sum_q_seqlen = 128
    assert runner._should_use_paged_prefill(meta, q, index)
    for mode in ('0', 'FALSE', 'off', ' no '):
        monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', mode)
        assert not runner._should_use_paged_prefill(meta, q, index)
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '1')
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', '200000')
    assert not runner._should_use_paged_prefill(meta, q, index)
    meta.max_kv_seqlen = 200000
    meta.sum_kv_seqlen = 200000
    assert runner._should_use_paged_prefill(meta, q, index)
    assert not runner._should_use_paged_prefill(meta, torch.empty(1), index)
    assert not runner._should_use_paged_prefill(meta, q, None)
    for opts in (dict(compress_ratio=0), dict(compress_ratio=1, deterministic=True),
                 dict(compress_ratio=1, head_dim=64)):
        assert not V41AttentionRunner(**opts)._should_use_paged_prefill(meta, q, index)
    runner._flatten_v4_kv = object()
    assert not runner._should_use_paged_prefill(meta, q, index)
    runner._flatten_v4_kv = None
    meta.block_offsets = torch.empty(1, 0)
    assert not runner._should_use_paged_prefill(meta, q, index)


@pytest.mark.parametrize('static', [False, True])
def test_paged_prefill_order_reuse_and_schedule_cpu(cpu_interpreter, monkeypatch, static):
    from lmdeploy.pytorch.models.deepseek_v41.model import (
        DeepseekV41ForCausalLM,
        V41SharedStepState,
        _replay_meta_inputs,
        _static_replay_meta,
    )

    slots = torch.tensor([0, -1])
    meta = _prefill_meta([3, 1], [70, 0], slots, [68, 0])
    if static:
        meta = _static_replay_meta(meta, _replay_meta_inputs(meta), None)
        assert set(meta.ratio_meta) == {1}
        kwargs = dict(cut=20, h=torch.empty(1, 4, 4, 2), v41_meta=meta, aux_layers=(), use_fused_mhc=True,
                      shared_state=V41SharedStepState(main_kv=torch.empty(1), index_k=torch.empty(1)))
        monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', '0')
        monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '1')
        key = DeepseekV41ForCausalLM._build_replay_tail_graph_key(**kwargs)
        monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '0')
        assert key is not None and key != DeepseekV41ForCausalLM._build_replay_tail_graph_key(**kwargs)
    runner = V41AttentionRunner(compress_ratio=1)
    monkeypatch.setattr(runner, '_should_use_paged_prefill', lambda *args: True)
    q = torch.randn(1, 4, 8, 512, dtype=torch.bfloat16)
    kv = torch.randn(4, 512, dtype=torch.bfloat16)
    ring = torch.zeros(1, 144, 584, dtype=torch.float8_e4m3fn)
    comp = torch.zeros(4, 64, 584, dtype=torch.float8_e4m3fn)
    sink = torch.zeros(8)
    logical = torch.tensor([[64, 0]] * 4, dtype=torch.int32)
    idx = V4IndexerOutput(indices_in_kvcache=logical, topk_length=torch.tensor([2, 2, 2, 0], dtype=torch.int32))
    other = V4IndexerOutput(indices_in_kvcache=logical[:, :1], topk_length=torch.ones(4, dtype=torch.int32))
    calls, schedules = [], []

    def spy(name, fn):
        def call(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)
        return call

    for name in ('build_prefill_swa_sparse_indices', 'pack_prefill_swa_fp8',
                 'build_decode_verify_compressed_sparse_indices'):
        monkeypatch.setattr(v41, name, spy(name, getattr(v41, name)))
    runner._pack_window_fp8 = spy('write', pack.pack_window_tokens_fp8)
    meta.window_snapshot_fn = spy('snapshot', lambda *args: None)

    def flash(query, **kw):
        calls.append('flash')
        schedules.append(kw['tile_scheduler_metadata'])
        assert query.shape == (4, 1, 64, 512) and kw['k_cache'].shape == (4, 64, 1, 584)
        assert kw['k_cache'].data_ptr() == comp.data_ptr() and kw['extra_k_cache'] is meta.prefill_swa_fp8_buf
        assert kw['indices'][0, 0, 0] == 128 and kw['indices'][-1, 0, 0] == -1
        assert kw['topk_length'].tolist() == ([2, 2, 2, 1] if len(schedules) <= 4 else [1] * 4)
        assert kw['extra_topk_length'].tolist() == [3, 4, 5, 1]
        assert kw['extra_indices_in_kvcache'][2, 0, :5].tolist() == list(range(5))
        assert kw['is_fp8_kvcache'] and not kw['causal']
        return query, None

    runner.flash_mla = SimpleNamespace(get_mla_metadata=lambda: (object(), None), flash_mla_with_kvcache=flash)
    args = (q, kv, sink, meta, ring, comp, slots)
    assert torch.equal(runner(*args, index_out=idx), q)
    assert calls == ['build_prefill_swa_sparse_indices', 'pack_prefill_swa_fp8', 'snapshot', 'write',
                     'build_decode_verify_compressed_sparse_indices', 'flash']
    buf = meta.prefill_swa_fp8_buf
    assert meta.prefill_swa.swa_cu.tolist() == [0, 5, 6]
    if static:
        assert (meta.prefill_swa.total_swa_tokens, meta.prefill_swa.max_swa_len) == (260, 76)
    else:
        assert meta.prefill_swa.swa_cu is meta.ratio_meta[0].prefill.cu_seqlens_k
    for _ in range(3):
        calls.clear()
        runner(*args, index_out=idx, write_window=False)
        assert calls == ['pack_prefill_swa_fp8', 'snapshot', 'flash']
        assert meta.prefill_swa_fp8_buf is buf and schedules[-1] is schedules[0]
    runner(*args, index_out=other)
    assert schedules[-1] is not schedules[0] and len(meta.decode_comp_cache) == 2

    def cute(query, cache, indices, lengths, **kw):
        assert cache is buf and lengths.tolist() == [3, 4, 5, 0]
        assert kw['compressed_lens'].tolist() == [2, 2, 2, 0]
        assert kw['compressed_indices'] is meta.decode_comp_cache[(id(idx), 1)][1]
        return query

    monkeypatch.setattr(runner, '_should_use_cute', lambda *a, **kw: True)
    monkeypatch.setattr(v41, 'v41_sparse_mla_cute', cute)
    assert torch.equal(runner(*args, index_out=idx), q)


def _packed_pages(pages, entries, device='cuda'):
    result = torch.zeros(pages, entries, 584, device=device, dtype=torch.float8_e4m3fn)
    rows = torch.arange(pages * entries, device=device)
    values = torch.randn(len(rows), 512, device=device, dtype=torch.bfloat16) * 0.35
    pack.pack_window_tokens_fp8(values, result, rows // entries, rows % entries)
    return result


@pytest.mark.parametrize('ratio', [1, 2])
@pytest.mark.parametrize('floors', [None, [0, 67, 0]])
def test_paged_vs_flatten_selected_keys_cpu(cpu_interpreter, monkeypatch, ratio, floors):
    """Run both Triton layouts and compare their selected keys using FP32
    attention on CPU."""
    from triton.runtime.interpreter import InterpretedFunction

    from lmdeploy.pytorch.kernels.cuda import v4_flatten_kv as flat
    from tests.pytorch.kernel.test_deepseek_v41_attn import _dequant_v4_fp8_584, _ref_sparse_attn

    for module, name in ((flat, '_dequant_fp8_token'), (flat, '_flatten_v4_kv_kernel'),
                         (sparse, '_build_prefill_sparse_indices_kernel')):
        kernel = getattr(module, name)
        if not isinstance(kernel, InterpretedFunction):
            monkeypatch.setattr(module, name, InterpretedFunction(kernel.fn))
    torch.manual_seed(268)
    slots = torch.tensor([1, 0, -1])
    meta = _prefill_meta([3, 4, 1], [0, 69, 0], slots, floors)
    ring = _packed_pages(2, 144, 'cpu')
    if floors:
        nope, rope, _, _ = pack._split_pack_window_views(ring, 448, 64, 7)
        nope[0, :67].view(torch.uint8).fill_(127)
        rope[0, :67].fill_(float('nan'))
    comp = _packed_pages(6, 64 // ratio, 'cpu')
    lengths = meta.ratio_meta[ratio].index_score_meta.topk_seqlens
    logical = (lengths[:, None] - 1 - torch.arange(41, dtype=torch.int32)).clamp_min(-1)
    idx = V4IndexerOutput(indices_in_kvcache=logical, topk_length=lengths.clamp_max(41))
    q = torch.randn(1, 8, 8, 512, dtype=torch.bfloat16) * 0.4
    raw = torch.randn(8, 512, dtype=torch.bfloat16) * 0.35
    sink = torch.randn(8) * 0.2
    paged, legacy = [], []

    def select(cache, indices, lens):
        rows = [row[:length] for row, length in zip(indices[:, 0], lens)]
        return [cache[row[row >= 0].long()] for row in rows]

    def paged_mla(query, **kw):
        def read(cache, indices, lens):
            decoded = _dequant_v4_fp8_584(cache.squeeze(2)).reshape(-1, 512)
            return select(decoded, indices, lens)

        swa = read(kw['extra_k_cache'], kw['extra_indices_in_kvcache'], kw['extra_topk_length'])
        compressed = read(kw['k_cache'], kw['indices'], kw['topk_length'])
        paged.extend(torch.cat(pair) for pair in zip(swa, compressed))
        return query, None

    def flat_mla(query, kv, indices, **kw):
        legacy.extend(select(kv[:, 0].float(), indices, kw['topk_length']))
        return query, None

    runner = V41AttentionRunner(compress_ratio=ratio)
    runner.flash_mla = SimpleNamespace(get_mla_metadata=lambda: (object(), None),
                                       flash_mla_with_kvcache=paged_mla, flash_mla_sparse_fwd=flat_mla)
    runner(q, raw, sink, meta, ring.clone(), comp, slots, idx)
    monkeypatch.setattr(runner, '_should_use_paged_prefill', lambda *args: True)
    runner(q, raw, sink, meta, ring.clone(), comp, slots, idx)
    assert len(paged) == len(legacy) == 8 and paged[-1].shape == (0, 512)
    for i, (expected, actual) in enumerate(zip(legacy[:-1], paged[:-1])):
        n = idx.topk_length[i]
        if n:
            assert torch.equal(expected[-n:], actual[-n:])
        assert torch.equal(expected[:, 448:], actual[:, 448:])
        ref = _ref_sparse_attn(q[0, i], expected, sink)
        got = _ref_sparse_attn(q[0, i], actual, sink)
        assert torch.nn.functional.cosine_similarity(got, ref, dim=-1).min() > 0.995


@cuda_sm90
@pytest.mark.parametrize('ratio', [1, 2])
@pytest.mark.parametrize('heads', [8, 64])
@pytest.mark.parametrize('with_floor', [False, True])
def test_paged_prefill_vs_flatten_cuda(monkeypatch, ratio, heads, with_floor):
    """Cover initial, wrapped, trimmed and negative slots together on a
    shuffled page table."""
    from lmdeploy.pytorch.utils import forbid_cuda_sync

    if heads == 8 and not v41.is_v41_sparse_mla_cute_available(torch.device('cuda')):
        pytest.skip('Requires CuTe sparse MLA')
    torch.manual_seed(300 + ratio + heads)
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '1')
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', '1024')
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_RATIO', '0')
    monkeypatch.setenv('LMDEPLOY_V41_UNPADDED_MLA', 'force')
    q_lens = [7, 128, 17, 3]
    starts = [0, 1031, 259, 0]
    slots = torch.tensor([2, 0, 1, -1], device='cuda')
    floors = [0, 1031, 248, 0] if with_floor else None
    meta = _prefill_meta(q_lens, starts, slots, floors, 'cuda')
    ring = _packed_pages(3, 144)
    if with_floor:
        ring[0].view(torch.uint8).fill_(127)
        # Poison all but the 11 entries above the floor in the partial window.
        nope, rope, _, _ = pack._split_pack_window_views(ring, 448, 64, 7)
        old = torch.arange(131, 248, device='cuda') % 144
        nope[1].view(torch.uint8)[old] = 127
        rope[1, old] = float('nan')
    comp = _packed_pages(meta.block_offsets.numel(), 64 // ratio)
    if ratio == 2:
        comp = comp.unsqueeze(2)
    tokens = sum(q_lens)
    q = torch.randn(1, tokens, heads, 512, device='cuda', dtype=torch.bfloat16) * 0.35
    raw = torch.randn(tokens, 512, device='cuda', dtype=torch.bfloat16) * 0.35
    sink = torch.randn(heads, device='cuda') * 0.2
    lens = meta.ratio_meta[ratio].index_score_meta.topk_seqlens
    # Vary both the number and physical pages of selected causal keys.
    cols = torch.arange(512, device='cuda', dtype=torch.int32)
    logical = (lens[:, None] - 1 - cols).clamp_min(-1)
    idx = V4IndexerOutput(indices_in_kvcache=logical, topk_length=lens.clamp_max(512))
    legacy = V41AttentionRunner(compress_ratio=ratio, deterministic=True)
    runner = V41AttentionRunner(compress_ratio=ratio)
    assert runner._should_use_cute(heads, tokens, q.device) == (heads == 8)
    assert runner._should_use_paged_prefill(meta, q[0], idx)
    ref_ring = ring.clone()
    expected = legacy(q, raw, sink, meta, ref_ring, comp, slots, idx)
    assert meta.prefill_swa is None
    with forbid_cuda_sync():
        actual = runner(q, raw, sink, meta, ring, comp, slots, idx)
    assert torch.equal(ring.view(torch.uint8), ref_ring.view(torch.uint8))
    assert torch.isfinite(actual).all() and actual.shape == expected.shape
    # Legacy flatten includes raw queries on unallocated slots. The paged
    # path explicitly masks these rows, so compare only the live sequences.
    live = tokens - q_lens[-1]
    assert actual[:, live:].count_nonzero() == 0
    got, ref = actual[:, :live].float(), expected[:, :live].float()
    # Only the new raw NoPE rows incur an additional FP8 rounding.
    torch.testing.assert_close(got, ref, atol=0.04, rtol=0.05)
    assert torch.nn.functional.cosine_similarity(got, ref, dim=-1).min() > 0.995


@cuda_sm90
def test_paged_prefill_static_replay_cuda(monkeypatch):
    """A captured r1-only graph must rebuild SWA offsets, lengths and physical
    indices."""
    from lmdeploy.pytorch.models.deepseek_v41.model import _replay_meta_inputs, _static_replay_meta

    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '1')
    monkeypatch.setenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', '0')
    slots = torch.tensor([0, 1], device='cuda')
    live = _prefill_meta([3, 2], [130, 70], slots, [130, 70], 'cuda')
    inputs = _replay_meta_inputs(live)
    static = _static_replay_meta(live, inputs, None)
    runner = V41AttentionRunner(compress_ratio=1)
    ring = _packed_pages(2, 144)
    comp = _packed_pages(live.block_offsets.numel(), 64)
    q = torch.randn(1, 5, 64, 512, device='cuda', dtype=torch.bfloat16)
    raw = torch.randn(5, 512, device='cuda', dtype=torch.bfloat16)
    sink = torch.zeros(64, device='cuda')
    logical = torch.zeros(5, 128, device='cuda', dtype=torch.int32)
    idx = V4IndexerOutput(indices_in_kvcache=logical, topk_length=torch.ones(5, device='cuda', dtype=torch.int32))

    def run(meta):
        return runner(q, raw, sink, meta, ring, comp, slots, idx, write_window=False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(_static_replay_meta(live, inputs, None))
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = run(static)
    assert static.prefill_swa is not None
    for first_floor in (130, 20, 129):
        refreshed = _prefill_meta([3, 2], [130, 70], slots, [first_floor, 56], 'cuda')
        for name, value in _replay_meta_inputs(refreshed).items():
            inputs[name].copy_(value)
        logical[:, 0].fill_(first_floor % 64)
        raw.normal_()
        graph.replay()
        expected = run(refreshed)
        torch.testing.assert_close(out.float(), expected.float(), atol=0.005, rtol=0.01)
        assert static.prefill_swa.swa_cu[1] == 3 + 130 - first_floor


@cuda_sm90
@pytest.mark.parametrize('ratio', [1, 2])
def test_cross_layer_index_gather_cuda(monkeypatch, ratio):
    from lmdeploy.pytorch.backends import get_backend
    from lmdeploy.pytorch.backends.compressor import V41CompressorBuildSpec
    from lmdeploy.pytorch.backends.indexer import V41IndexerBuildSpec
    from lmdeploy.pytorch.kernels.cuda import v41_indexer as indexer
    from lmdeploy.pytorch.models.deepseek_v41 import model

    if not indexer.deep_gemm_prefill_mqa_supported(torch.device('cuda'), 32):
        pytest.skip('Requires DeepGEMM contiguous FP8 MQA')
    meta = _prefill_meta([128], [0], torch.tensor([0], device='cuda'), device='cuda')
    cache = torch.zeros(2, 64 // ratio, 1, 132, dtype=torch.uint8, device='cuda')
    q = torch.randn(1, 128, 32, 128, dtype=torch.bfloat16, device='cuda')
    weights = torch.ones(1, 128, 32, device='cuda')
    monkeypatch.setattr(model, '_apply_rotary_single_inplace', lambda *args: None)
    backend = get_backend()
    indexer_spec = V41IndexerBuildSpec(index_topk=16, compress_ratio=ratio, num_heads=32, head_dim=128)
    layer = SimpleNamespace(
        wk=torch.clone,
        k_norm=torch.clone,
        apply_rotary=None,
        head_dim=128,
        rope_head_dim=64,
        compress_ratio=ratio,
        _compressor_impl=backend.build_op(V41CompressorBuildSpec(ratio, 128)),
        runner=backend.build_op(indexer_spec),
    )
    gather = indexer.gather_paged_index_k
    calls = []

    def spy(*args, **kw):
        calls.append(gather(*args, **kw))
        return calls[-1]

    monkeypatch.setattr(indexer, 'gather_paged_index_k', spy)
    for i in range(2):
        keys = torch.randn(128, 128, device='cuda', dtype=torch.bfloat16)
        model.V41Indexer.write_k(layer, keys, cache, meta, (None, None))
        assert not meta.prefill_index_k_cache
        for _ in range(2):
            runner = backend.build_op(indexer_spec)
            runner(q, weights, cache, meta)
        assert len(calls) == i + 1
    assert not torch.equal(calls[0][0].view(torch.uint8), calls[1][0].view(torch.uint8))
