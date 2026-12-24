# Copyright (c) OpenMMLab. All rights reserved.
"""Speculative decode windows share one page-table row per request."""
import pytest
import torch


def test_spec_window_rows_match_per_row_tables():
    pytest.importorskip('torch_npu')
    pytest.importorskip('cann_ops_transformer')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    from lmdeploy.pytorch.kernels.ascend.kpool_prefill import KPoolPrefill, select_bf16

    device = 'npu'
    width, pool_size, topk = 3, 4, 2048
    lengths = torch.tensor([2052, 2051], dtype=torch.int32, device=device)
    table = torch.arange(17, dtype=torch.int32, device=device).expand(2, -1).contiguous()
    cache = torch.zeros((17, 32, 1, 128), dtype=torch.bfloat16, device=device)
    keys = cache.view(-1, 128)
    keys[0, :2] = torch.tensor([2., 1.], device=device)
    keys[1, :2] = torch.tensor([4., -3.], device=device)
    keys[2:513, 0] = 3.5
    query = torch.zeros((6, 32, 128), dtype=torch.bfloat16, device=device)
    query[:, 0, 0] = query[:, 1, 1] = 1
    head_gate = torch.zeros((6, 32), dtype=torch.bfloat16, device=device)
    head_gate[:, :2] = 1

    wide = KPoolPrefill.build_decode(lengths, table, width, pool_size)
    per_row_lengths = (lengths[:, None] - torch.arange(width - 1, -1, -1, device=device)).flatten()
    flat = KPoolPrefill.build_decode(per_row_lengths, table.repeat_interleave(width, 0), 1, pool_size)
    wide_ids = select_bf16(query, head_gate, cache, wide, topk, pool_size, 128**-0.5).cpu()
    flat_ids = select_bf16(query, head_gate, cache, flat, topk, pool_size, 128**-0.5).cpu()
    torch.testing.assert_close(wide_ids.sort().values, flat_ids.sort().values)

    # The 513th candidate forces a selection on the third row. ReLU makes
    # pool 1 outrank pool 0; a head-reduced linear score picks pool 0.
    assert 0 not in wide_ids[2]
    assert 4 in wide_ids[2]
    assert torch.count_nonzero(wide_ids[2] >= 0).item() == topk


def test_spec_ring_update_matches_eager_loop():
    """The fused update reproduces the eager ring loop bitwise."""
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    from lmdeploy.pytorch.kernels.ascend.kpool_scores import (
        paged_kpool_update_npu,
    )
    from lmdeploy.pytorch.nn.kpool import (kpool_compress_bf16,
                                           kpool_decode_update,
                                           kpool_write_bf16_paged_cache_batched)

    dev = 'npu'
    batch, pool, hd, entries, blocks, bt_width, states = 6, 4, 128, 4, 32, 8, 8
    # row 2 closes a pool on step 0 (7 % 4 == 3), row 1 on step 1 (2 -> 3).
    hist = torch.tensor([5, 6, 7, 8, 4, 9], dtype=torch.int64, device=dev)
    # Row 1 is a graph padding row; no live request owns state 0.
    ids = torch.tensor([3, -1, 7, 2, 1, 5], dtype=torch.int64, device=dev)
    valid = ids >= 0
    safe = ids.clamp_min(0)

    for steps, ring in ((2, 2), (3, 3), (1, 0)):
        torch.manual_seed(steps * 10 + ring)
        key = torch.randn(batch * steps, hd, dtype=torch.bfloat16, device=dev)
        score = torch.randn_like(key)
        ape = torch.randn(pool, hd, dtype=torch.float32, device=dev)
        tail = torch.randn((states, ring, pool, hd) if ring else
                           (states, pool, hd),
                           dtype=torch.bfloat16, device=dev)
        tail_s = torch.randn_like(tail)
        cache = torch.randn(blocks, entries, 1, hd, dtype=torch.bfloat16,
                            device=dev)
        table = torch.randint(0, blocks, (batch, bt_width), dtype=torch.int64,
                              device=dev)

        # Eager reference: the loop _update_kpool_cache_npu keeps as fallback.
        ref_k, ref_s, ref_c = tail.clone(), tail_s.clone(), cache.clone()
        keys_3d, scores_3d = key.view(batch, steps, hd), score.view(
            batch, steps, hd)
        row_ids = torch.arange(batch, dtype=torch.int64, device=dev)
        for step in range(steps):
            if ring:
                step_k, step_s = ref_k[safe, (hist + step) % ring], ref_s[
                    safe, (hist + step) % ring]
                state_index = row_ids
            else:
                step_k, step_s = ref_k, ref_s
                state_index = ids
            update = kpool_decode_update(keys_3d[:, step], scores_3d[:, step],
                                         step_k, step_s, state_index,
                                         hist + step, pool)
            pooled = kpool_compress_bf16(update.closed_keys,
                                         update.closed_scores, ape)
            kpool_write_bf16_paged_cache_batched(
                ref_c, table, update.group_ids, pooled, pool,
                update.should_close & valid if ring else update.should_close)
            if ring:
                slot = (hist + step + 1) % ring
                ref_k[safe, slot] = torch.where(valid[:, None, None],
                                                update.next_tail_keys, step_k)
                ref_s[safe, slot] = torch.where(
                    valid[:, None, None], update.next_tail_scores, step_s)
            else:
                ref_k.index_copy_(0, update.safe_state_ids,
                                  update.next_tail_keys)
                ref_s.index_copy_(0, update.safe_state_ids,
                                  update.next_tail_scores)

        got_k, got_s, got_c = tail.clone(), tail_s.clone(), cache.clone()
        assert paged_kpool_update_npu(key, score, got_k, got_s, ids, hist,
                                      got_c, table, ape, steps, ring)
        # State 0 is the reserved padding slot: the eager ring copies one slot
        # over another there, the kernel skips it, and nothing reads it back.
        assert torch.equal(got_k[1:], ref_k[1:])
        assert torch.equal(got_s[1:], ref_s[1:])
        assert torch.equal(got_c, ref_c)
        assert torch.equal(got_k[0], tail[0])


@pytest.mark.parametrize('decode,multi,skip,width,backend,expected', [
    (True, False, False, 4, 'cann', True),
    (False, True, False, 4, 'cann', True),
    (False, False, False, 4, 'cann', False),
    (True, False, True, 4, 'cann', False),
    (True, False, False, 1, 'cann', False),
    (True, False, False, 4, '', False),
])
def test_mtp_decode_kpool_route(monkeypatch, decode, multi, skip, width, backend, expected):
    """Only the first four-token decode draft needs a fresh CANN selection."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMTPDecoderLayer

    monkeypatch.setenv('LMD_GLM53_DECODE_KPOOL', backend)
    monkeypatch.delenv('LMD_GLM53_PREFILL_KPOOL', raising=False)
    metadata = SimpleNamespace(is_decoding=decode, is_multi_token_decoding=multi,
                               q_seqlens=torch.tensor([width, width]),
                               kv_seqlens=torch.tensor([2052, 65]),
                               block_offsets=torch.arange(66).reshape(2, 33))
    hidden = SimpleNamespace(device=SimpleNamespace(type='npu'), size=lambda dim: 2 * width)
    attention = Mock(index_kpool=4, return_value=hidden)
    layer = SimpleNamespace(self_attn=attention, input_layernorm=lambda x: x,
                            post_attention_layernorm=lambda x, residual: (x, residual), mlp=lambda x: x)
    buffer = object()
    Glm5NextMTPDecoderLayer.forward(layer, hidden, None, None, metadata, buffer, skip)
    kwargs = attention.call_args.kwargs
    assert kwargs['topk_indices_buffer'] is buffer
    assert kwargs['skip_topk'] is skip
    step = kwargs['kpool_metadata']
    assert (step is not None) == expected
    if expected:
        assert step.update is None and step.dense_attention is None
        assert step.selection.visible.tolist() == [2049, 2050, 2051, 2052, 62, 63, 64, 65]


@pytest.mark.parametrize('backend,skip,query,kv,expected', [
    ('cann', False, [8192], [131072], True),
    ('cann', False, [5, 2], [2051, 66], True),
    ('cann', False, [1], [2049], True),
    ('cann', False, [2048], [2048], False),
    ('cann', True, [8192], [131072], False),
    ('cann', False, [4, 1], [4096, 1], False),
    ('cann', False, [4, 0], [4096, 0], False),
    ('', False, [8192], [131072], False),
])
def test_mtp_prefill_kpool_route(monkeypatch, backend, skip, query, kv, expected):
    """Seed prefill shares target selection, preserving the draft cache update."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMTPDecoderLayer

    monkeypatch.setenv('LMD_GLM53_PREFILL_KPOOL', backend)
    monkeypatch.delenv('LMD_GLM53_DECODE_KPOOL', raising=False)
    pages = (max(kv) + 63) // 64
    metadata = SimpleNamespace(is_decoding=False, max_kv_seq_len=max(kv),
                               q_seqlens=torch.tensor(query), kv_seqlens=torch.tensor(kv),
                               block_offsets=torch.arange(len(kv) * pages).view(len(kv), pages))
    hidden = SimpleNamespace(device=SimpleNamespace(type='npu'), size=lambda dim: sum(query))
    attention = Mock(index_kpool=4, index_topk=2048, return_value=hidden)
    layer = SimpleNamespace(self_attn=attention, input_layernorm=lambda x: x,
                            post_attention_layernorm=lambda x, residual: (x, residual), mlp=lambda x: x)
    buffer = object()
    Glm5NextMTPDecoderLayer.forward(layer, hidden, None, None, metadata, buffer, skip)
    kwargs = attention.call_args.kwargs
    assert kwargs['topk_indices_buffer'] is buffer and kwargs['skip_topk'] is skip
    step = kwargs['kpool_metadata']
    assert (step is not None) == expected
    if expected:
        assert step.update is None and step.dense_attention is None
        assert step.selection.visible.tolist() == [i for q, k in zip(query, kv) for i in range(k - q + 1, k + 1)]
        assert step.selection.pool_counts.tolist() == [k // 4 for k in kv]
        assert step.selection.tails.tolist() == [k % 4 for k in kv]
