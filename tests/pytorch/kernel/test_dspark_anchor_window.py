# Copyright (c) OpenMMLab. All rights reserved.
"""Pinned GLM DSpark contract (Speculators b9c51bc): visible iff
max(0, anchor - W) <= key_position <= anchor + query_row."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('q_len', [1, 3, 8])
def test_anchor_window_paged_eager_and_graph(q_len):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('Requires SM90 paged FA3')
    pytest.importorskip('flash_attn_interface')
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl

    window, page, dim = 2048, 64, 64
    anchors = [window - 1, window, window + 1, 3075]
    batch, pages = len(anchors), 49
    g = torch.Generator(device='cuda').manual_seed(31)
    table = torch.randperm(batch * pages, device='cuda', generator=g).int().view(batch, pages)
    q = torch.randn(batch, q_len, 1, dim, generator=g, device='cuda', dtype=torch.bfloat16)
    shape = (batch * pages, page, 1, dim)
    k = torch.randn(shape, generator=g, device='cuda', dtype=q.dtype)
    v = torch.randn(shape, generator=g, device='cuda', dtype=q.dtype)
    # A one-token error in a 2k-token average can be invisible in bf16.
    # Amplify both sides of the cutoff and vary the sentinel value by position.
    q[..., 0] = 8
    for b, anchor in enumerate(anchors):
        for pos in {max(0, anchor-window-1), max(0, anchor-window), anchor+q_len-1}:
            phys = table[b, pos // page]
            k[phys, pos % page, :, 0] = 64
            v[phys, pos % page, :, 0] = (pos % 7) + 1

    lens = torch.tensor(anchors, device='cuda', dtype=torch.int32) + q_len
    meta = SimpleNamespace(kv_seqlens=lens, block_offsets=table)
    op = FA3Impl(1, dim, num_kv_heads=1, v_head_size=dim, sliding_window=(window, window))
    op.set_block_anchor_window(window)

    def run():
        return op._forward_decoding(q.flatten(0, 1), k, v, meta, q_len).reshape_as(q)

    def check(out, active):
        for b, a in enumerate(active):
            keys = k[table[b].long()].reshape(-1, dim).float()
            vals = v[table[b].long()].reshape(-1, dim).float()
            for j in range(q_len):
                sl = slice(max(0, a-window), a+j+1)
                weights = (keys[sl] @ q[b, j, 0].float() / dim**0.5).softmax(0)
                torch.testing.assert_close(out[b,j,0].float(), weights @ vals[sl], rtol=.018, atol=.012)

    check(run(), anchors)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static = run()
    # Fixed bucket, different actual histories: no captured host cutoff.
    lens.sub_(1)
    graph.replay()
    check(static, [a-1 for a in anchors])
