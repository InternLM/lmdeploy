# Copyright (c) OpenMMLab. All rights reserved.
"""Speculative decode windows share one page-table row per request."""
import pytest
import torch


def test_spec_window_rows_match_per_row_tables():
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    torch.manual_seed(0)
    from lmdeploy.pytorch.kernels.dlinfer.kpool_scores import (
        paged_kpool_topk_bf16,
    )

    batch, width = 6, 3  # 6 requests, 3 query rows (1 draft + 2 accepted wait)
    rows, groups, head_dim, pools_per_block = batch * width, 300, 128, 4
    blocks = (groups + pools_per_block - 1) // pools_per_block
    pages = blocks * pools_per_block
    dev = 'npu'
    cache = torch.randn(pages, pools_per_block, 1, head_dim, device=dev,
                        dtype=torch.bfloat16)
    table = torch.stack([torch.randperm(blocks, device=dev)
                         for _ in range(batch)])
    qbar = torch.randn(rows, head_dim, device=dev, dtype=torch.float32)
    # Row j of request r sees the pools closed up to its own position.
    lens = torch.tensor([g - width + 1 + j
                         for g in (150, 200, 240, 180, 260, 220)
                         for j in range(width)], dtype=torch.int32, device=dev)

    wide = paged_kpool_topk_bf16(qbar, cache, lens, table, groups, 4,
                                 rows_per_req=width)
    flat = paged_kpool_topk_bf16(qbar, cache, lens,
                                 table.repeat_interleave(width, 0), groups, 4)
    assert wide is not None and flat is not None, 'Triton scorer declined'
    assert torch.equal(wide[1], flat[1])
    torch.testing.assert_close(wide[0], flat[0])

    # Reference: the same pools scored row by row on the host.
    for row in range(rows):
        closed = int(lens[row])
        pool_ids = torch.arange(closed, device=dev)
        block_ids = table[row // width][pool_ids // pools_per_block].to(
            torch.int64)
        keys = cache[block_ids, pool_ids % pools_per_block, 0].float()
        want = set(torch.topk(keys @ qbar[row], 4).indices.tolist())
        assert want == set(wide[1][row].tolist()), f'row {row}'

def test_spec_ring_update_matches_eager_loop():
    """The fused update reproduces the eager ring loop bitwise."""
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    from lmdeploy.pytorch.kernels.dlinfer.kpool_scores import (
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
