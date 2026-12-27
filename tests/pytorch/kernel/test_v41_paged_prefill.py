# Copyright (c) OpenMMLab. All rights reserved.
"""Compact SWA pages, causal indexing and V4.1 paged prefill dispatch."""

from __future__ import annotations

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import v4_pack_window as pack
from lmdeploy.pytorch.kernels.cuda import v4_sparse_indices as sparse

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(params=['cpu', pytest.param('cuda', marks=cuda)])
def kernel_device(request, monkeypatch):
    """Exercise the actual Triton programs on CPU as well as native CUDA."""
    if request.param == 'cpu':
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
    return request.param


def _page_bytes(cache):
    """Read the independent payload and scale partitions, excluding scale padding."""
    entries = cache.size(1)
    flat = cache.view(torch.uint8).reshape(cache.size(0), -1)
    payload = flat[:, :entries * 576].reshape(-1, entries, 576)
    scales = flat[:, entries * 576:].reshape(-1, entries, 8)
    return torch.cat((payload, scales[:, :, :7]), dim=-1)


@pytest.mark.parametrize('with_floor', [False, True])
def test_pack_and_index_ragged_swa(kernel_device, with_floor):
    device = kernel_device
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
