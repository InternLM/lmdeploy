# Copyright (c) OpenMMLab. All rights reserved.
from itertools import accumulate

import pytest
import torch


def make_metadata(history, lengths, page_size, device):
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3PagedAttentionMetadata

    totals = tuple(h + q for h, q in zip(history, lengths))
    columns = (max(totals) + page_size - 1) // page_size
    pages = torch.randperm(len(history) * columns, device=device, dtype=torch.int32).reshape(len(history), columns)
    cu = torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device=device)
    return FA3PagedAttentionMetadata(
        is_decoding=False, block_offsets=pages, q_start_loc=cu[:-1], cu_seqlens_q=cu,
        q_seqlens=torch.tensor(lengths, dtype=torch.int32, device=device),
        kv_seqlens=torch.tensor(totals, dtype=torch.int32, device=device), max_q_seqlen=max(lengths))


@pytest.mark.parametrize('lengths', [(3, 130, 11, 1, 3), (1, 1, 1, 1, 128)])
def test_grouped_prefill_rows(monkeypatch, lengths):
    from lmdeploy.pytorch.kernels.cuda import compact_mla

    history = (101, 51, 63, 0, 48)
    meta = make_metadata(history, lengths, 16, 'cpu')
    monkeypatch.setattr(compact_mla, '_supports_multi_query', lambda: True)
    groups = compact_mla.prepare_compact_prefill(meta, 16, history, lengths)
    packed = torch.arange(sum(lengths))
    seen = []
    offsets = tuple(accumulate(lengths, initial=0))
    for group in groups:
        rows = packed[group.rows].tolist()
        seen.extend(rows)
        requests = [i for i, start in enumerate(offsets[:-1]) if start in rows]
        assert rows == [row for i in requests for row in range(offsets[i], offsets[i + 1])]
        assert all((history[i] > 0 and lengths[i] <= 128) == (group.block_table is not None) for i in requests)
        torch.testing.assert_close(group.metadata.block_offsets, meta.block_offsets[requests])
        if group.block_table is not None:
            assert len(requests) * max(group.lengths) <= 2 * sum(group.lengths)
    assert sorted(seen) == list(range(sum(lengths)))
    monkeypatch.setattr(compact_mla, '_supports_multi_query', lambda: False)
    assert compact_mla.prepare_compact_prefill(meta, 16, history, lengths) is None


@pytest.mark.parametrize('page_size', [16, 64, 128])
@torch.inference_mode()
def test_ragged_append_causal_attention(page_size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP FlashMLA requires Hopper')
    pytest.importorskip('ncp_flash_mla')
    from lmdeploy.pytorch.kernels.cuda import compact_mla

    if not compact_mla._supports_multi_query():
        pytest.skip('NCP FlashMLA wheel lacks multi-query support')
    torch.manual_seed(581)
    device = 'cuda'
    history, lengths = (35, 0, 69), (3, 4, 7)
    meta = make_metadata(history, lengths, page_size, device)
    group, fallback = compact_mla.prepare_compact_prefill(meta, page_size, history, lengths)
    assert group.lengths == (3, 7) and fallback.history == (0,)
    assert group.padded_rows is not None and group.block_table.size(0) == 2
    heads, rank = 24, 512
    alloc = dict(dtype=torch.bfloat16, device=device)
    cache = torch.randn(meta.block_offsets.numel(), page_size, 1, 576, **alloc)
    scales = torch.rand(*cache.shape[:2], heads, device=device) + 0.5
    q = torch.randn(sum(lengths), heads, 256, **alloc)[group.rows]
    k_weight = torch.randn(heads, 192, rank, **alloc) / 16
    v_weight = torch.randn(heads, 256, rank, **alloc) / 16
    gain = torch.rand(192, device=device).bfloat16()
    out = compact_mla.compact_append(q, cache, scales, group, k_weight, v_weight, gain)
    qa = compact_mla._absorb_query(q, k_weight, gain).float()
    targets = []
    offset = 0
    for i, h, n in zip((0, 2), group.history, group.lengths):
        for t in range(n):
            positions = torch.arange(h + t + 1, device=device)
            page = meta.block_offsets[i, positions // page_size].long()
            rec = cache[page, positions % page_size, 0].float()
            sc = scales[page, positions % page_size]
            scores = (qa[offset + t, :, :rank] @ rec[:, :rank].T) * sc.T
            scores += qa[offset + t, :, rank:] @ rec[:, rank:].T
            latent = ((scores / 16).softmax(-1) @ rec[:, :rank]).to(q.dtype)
            targets.append(torch.bmm(latent[:, None, :], v_weight.transpose(1, 2))[:, 0])
        offset += n
    target = torch.stack(targets).float()
    error = (out.float() - target).norm(dim=-1) / target.norm(dim=-1)
    assert error.max().item() < 0.015


@pytest.mark.parametrize('capacity', [64, 1024])
@torch.inference_mode()
def test_long_prefill_with_shared_and_per_request_tiles(capacity):
    """Check joined causal FA3 and the multi-tile LSE merge against a full
    softmax."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP FlashMLA requires Hopper')
    pytest.importorskip('flash_attn_interface')
    from types import SimpleNamespace

    from lmdeploy.pytorch.kernels.cuda import compact_mla_prefill as prefill

    torch.manual_seed(1219)
    page = 16
    history, lengths = (91, 0, 49, 17), (13, 11, 131, 19)
    meta = make_metadata(history, lengths, page, 'cuda')
    alloc = dict(dtype=torch.bfloat16, device='cuda')
    pages = torch.randn(meta.block_offsets.numel(), page, 1, 576, **alloc)
    scales = torch.rand(*pages.shape[:2], 24, device='cuda') + 0.5
    weight = torch.randn(24 * 448, 512, **alloc) / 24
    gain = torch.rand(192, device='cuda').bfloat16() + 0.5
    w = SimpleNamespace(kv_up=weight, k_content_norm=gain)
    query = torch.randn(sum(lengths), 24, 256, **alloc)
    key, value = torch.randn_like(query), torch.randn_like(query)
    targets = []
    row = 0
    for i, (h, q) in enumerate(zip(history, lengths)):
        pos = torch.arange(h, device='cuda')
        block = meta.block_offsets[i, pos // page].long()
        rec = pages[block, pos % page, 0]
        raw = torch.nn.functional.linear(rec[:, :512], weight).view(h, 24, 448)
        kc, v = raw.split((192, 256), dim=-1)
        kc = (kc.float() * scales[block, pos % page, :, None] * gain).bfloat16()
        k = torch.cat((kc, rec[:, None, 512:].expand(-1, 24, -1)), dim=-1)
        sl = slice(row, row + q)
        k, v = torch.cat((k, key[sl])), torch.cat((v, value[sl]))
        logits = torch.einsum('qhd,khd->hqk', query[sl].float(), k.float()) / 16
        mask = torch.arange(h + q, device='cuda')[None, :] > h + torch.arange(q, device='cuda')[:, None]
        targets.append(torch.einsum('hqk,khd->qhd', logits.masked_fill(mask, -torch.inf).softmax(-1), v.float()))
        row += q
    reference = torch.cat(targets)
    expanded = prefill.prepare_expansion(meta, history, lengths, page, capacity=capacity)
    assert all(len(t.slots) <= capacity for t in expanded.tiles)
    assert (expanded.new_rows is None) == (capacity < sum(history) + sum(lengths))
    out = prefill.expanded_prefill(query, key, value, pages, scales, w, meta, expanded)
    err = (out.float() - reference).norm(dim=-1) / reference.norm(dim=-1)
    assert torch.isfinite(err).all() and err.max() < 0.012


def test_medium_append_dispatch(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import compact_mla

    monkeypatch.setattr(compact_mla, '_supports_multi_query', lambda: True)
    hs, qs = (32768, 8192, 16384, 0), (192, 160, 256, 11)
    for page, direct in [(16, []), (64, [160]), (128, [160])]:
        groups = compact_mla.prepare_compact_prefill(make_metadata(hs, qs, page, 'cpu'), page, hs, qs)
        assert [q for g in groups if g.block_table is not None for q in g.lengths] == direct
        assert all(g.expansion is not None for g in groups if g.block_table is None and any(g.history))
    hs, qs = (32768,), (192,)
    group, = compact_mla.prepare_compact_prefill(make_metadata(hs, qs, 64, 'cpu'), 64, hs, qs)
    assert group.block_table is not None and group.expansion is None


@pytest.mark.parametrize('page_size', [16, 128])
@torch.inference_mode()
def test_compact_decode_graph_rebinds_pages_and_skips_padding(page_size):
    """Replay the same graph with new physical pages, reordered rows and one
    padded lane."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP FlashMLA requires Hopper')
    flash_mla = pytest.importorskip('ncp_flash_mla')
    if not hasattr(flash_mla, 'prepare_ncp_decode_metadata'):
        pytest.skip('NCP FlashMLA wheel lacks prepared decode metadata')
    from lmdeploy.pytorch.kernels.cuda.compact_mla import (
        _absorb_query,
        append_compact_kv,
        decode_absorbed_query,
        prepare_compact_decode,
    )

    def compact_decode(q, kv, scale_pages, m, key_weight, value_weight, k_gain, decode_plan=None):
        absorbed = _absorb_query(q, key_weight, k_gain)
        return decode_absorbed_query(absorbed, kv, scale_pages, m, value_weight, decode_plan)

    torch.manual_seed(312)
    history = (page_size - 1, page_size + 1, 2 * page_size + 1, 0)
    meta = make_metadata(history, (1,) * 4, page_size, 'cuda')
    # As in FA3PagedAttentionMetadata, a padded decode row has one Q but no visible KV.
    meta.kv_seqlens[-1] = 0
    alloc = dict(device='cuda', dtype=torch.bfloat16)
    pages = torch.randn(meta.block_offsets.numel(), page_size, 1, 576, **alloc)
    scales = torch.rand(*pages.shape[:2], 24, device='cuda') + 0.5
    query = torch.randn(4, 24, 256, **alloc)
    records = torch.randn(4, 576, **alloc)
    norm = torch.rand(4, 24, device='cuda') + 0.5
    wk = torch.randn(24, 192, 512, **alloc) / 24
    wv = torch.randn(24, 256, 512, **alloc) / 24
    gain = torch.ones(192, **alloc)

    def step(kv, scale_pages):
        plan = prepare_compact_decode(meta, page_size)
        append_compact_kv(records, norm, kv, scale_pages, meta)
        return compact_decode(query, kv, scale_pages, meta, wk, wv, gain, plan)

    step(pages, scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = step(pages, scales)
    # Change both the table and sequence lengths in place, as bind_decode does.
    meta.block_offsets.copy_(meta.block_offsets.flip((0, 1)))
    meta.kv_seqlens.copy_(meta.kv_seqlens[[2, 0, 1, 3]])
    records.normal_()
    norm.uniform_(0.5, 1.5)
    expected_pages, expected_scales = pages.clone(), scales.clone()
    for i, total in enumerate(meta.kv_seqlens.tolist()):
        if total:
            pos = total - 1
            block = meta.block_offsets[i, pos // page_size]
            expected_pages[block, pos % page_size, 0] = records[i]
            expected_scales[block, pos % page_size] = norm[i]
    expected_out = compact_decode(query, expected_pages, expected_scales, meta, wk, wv, gain)
    graph.replay()
    torch.testing.assert_close(pages, expected_pages, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)
    torch.testing.assert_close(output, expected_out, rtol=0, atol=0)
    assert output[-1].count_nonzero() == 0


@torch.inference_mode()
def test_append_uses_runtime_page_table_stride():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP FlashMLA requires Hopper')
    from lmdeploy.pytorch.kernels.cuda.compact_mla import append_compact_kv

    page = 64
    history, lengths = (63, 75), (2, 1)
    meta = make_metadata(history, lengths, page, 'cuda')
    table = meta.block_offsets
    record = torch.randn(3, 576, dtype=torch.bfloat16, device='cuda')
    scale = torch.randn(3, 24, device='cuda')
    for padding in (3, 9):
        meta.block_offsets = torch.nn.functional.pad(table, (0, padding))[:, :table.size(1)]
        pages = record.new_zeros((table.numel(), page, 576))
        scales = scale.new_zeros((table.numel(), page, 24))
        append_compact_kv(record, scale, pages, scales, meta)
        index = torch.stack([table[0, 0], table[0, 1], table[1, 1]]).long()
        slots = torch.tensor([63, 0, 11], device='cuda')
        torch.testing.assert_close(pages[index, slots], record, rtol=0, atol=0)
        torch.testing.assert_close(scales[index, slots], scale, rtol=0, atol=0)
