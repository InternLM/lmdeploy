# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic-length compact MLA decode: replay across sequence lengths in one graph."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.mla_attention import (  # noqa: E402
    batched_mla_attention_dynamic_decode,
)


def _reference(q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens,
               scale_factor, rank, qk_dim, v_dim, heads, page_size):
    q = q_all.float()
    q_scaled = q[..., :qk_dim] * gain.float()
    absorbed = torch.einsum('rhq,hqk->rhk', q_scaled, ckw.float())
    qa = torch.cat((absorbed, q[..., qk_dim:]), dim=-1)
    rows = q_all.shape[0]
    max_kv = max(int(kv_seqlens.max().item()), 1)
    pos = torch.arange(max_kv, device=q_all.device)
    row_ids = torch.arange(rows, device=q_all.device)[:, None]
    page_cols = torch.div(pos, page_size, rounding_mode='floor')[None, :]
    page_ids = blocks[row_ids, page_cols].long()
    slots = page_ids * page_size + (pos % page_size)[None, :]
    rec = pages_flat[slots].float()  # [rows, max_kv, rank+pos]
    sc = scales_flat[slots].transpose(1, 2)  # [rows, heads, max_kv]
    m1 = torch.einsum('rhk,rwk->rhw', qa[..., :rank], rec[..., :rank])
    m2 = torch.einsum('rhp,rwp->rhw', qa[..., rank:], rec[..., rank:])
    scores = (m1 * sc + m2) * scale_factor
    valid = pos[None, :] < kv_seqlens[:, None]
    scores = scores.masked_fill(~valid[:, None, :], -1e30)
    probs = torch.softmax(scores, dim=-1)
    latent = torch.einsum('rhw,rwk->rhk', probs, rec[..., :rank]).to(torch.bfloat16).float()
    out = torch.einsum('rhk,hkv->rhv', latent, vwt.float())
    return torch.where(kv_seqlens[:, None, None] > 0, out, torch.zeros_like(out))


def _inputs(rows=4, heads=2, rank=128, qk_dim=64, pos_dim=64, v_dim=64, page_size=64,
            page_cols=64, seed=11):
    torch.manual_seed(seed)
    q_all = (torch.randn((rows, heads, qk_dim + pos_dim)) * 0.1).to('npu').bfloat16()
    gain = torch.ones(qk_dim, dtype=torch.bfloat16, device='npu')
    ckw = (torch.randn((heads, qk_dim, rank)) * 0.1).to('npu').bfloat16()
    vwt = (torch.randn((heads, rank, v_dim)) * 0.1).to('npu').bfloat16()
    # Distinct page blocks per row so cross-row page-table corruption is visible.
    blocks = torch.empty((rows, page_cols), dtype=torch.int32, device='npu')
    for r in range(rows):
        blocks[r] = torch.arange(r * page_cols, (r + 1) * page_cols,
                                 dtype=torch.int32, device='npu')
    slots = rows * page_cols * page_size
    pages_flat = (torch.randn((slots, rank + pos_dim)) * 0.3).to('npu').bfloat16()
    scales_flat = (torch.rand((slots, heads)).to('npu').float() + 0.5)
    kv_seqlens = torch.tensor([33, 17, 1, 0], dtype=torch.int32, device='npu')
    return q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens


def test_dynamic_mla_decode_matches_reference_for_long_contexts():
    rows, heads, rank, qk_dim, pos_dim, v_dim = 4, 2, 128, 64, 64, 64
    page_size = 64
    q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens = _inputs(
        rows, heads, rank, qk_dim, pos_dim, v_dim, page_size=page_size)
    scale_factor = (qk_dim + pos_dim) ** -0.5
    for lengths in ([33, 17, 1, 0], [1025, 513, 129, 0], [4096, 2049, 1025, 0]):
        kv_seqlens.copy_(torch.tensor(lengths, dtype=torch.int32, device='npu'))
        out = batched_mla_attention_dynamic_decode(
            q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens,
            scale_factor, rank, qk_dim, v_dim, heads, torch.bfloat16,
            page_size=page_size)
        assert out.shape == (rows, heads, v_dim)
        assert torch.isfinite(out.float()).all()
        assert torch.equal(out[3], torch.zeros_like(out[3]))
        expected = _reference(q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat,
                              kv_seqlens, scale_factor, rank, qk_dim, v_dim, heads, page_size)
        torch.testing.assert_close(out.float(), expected, rtol=3e-2, atol=3e-2)


def test_dynamic_mla_decode_graph_replays_across_sequence_lengths():
    rows, heads, rank, qk_dim, pos_dim, v_dim = 4, 2, 128, 64, 64, 64
    page_size = 64
    q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens = _inputs(
        rows, heads, rank, qk_dim, pos_dim, v_dim, page_size=page_size, seed=23)
    scale_factor = (qk_dim + pos_dim) ** -0.5
    args = lambda: (q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens,
                    scale_factor, rank, qk_dim, v_dim, heads, torch.bfloat16)
    # Warm kernel compilation before capture.
    kv_seqlens.copy_(torch.tensor([33, 17, 1, 0], dtype=torch.int32, device='npu'))
    _ = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
    graph = torch.npu.NPUGraph()
    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        with torch.npu.graph(graph, auto_dispatch_capture=True, stream=side):
            out_graph = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
    torch.npu.current_stream().wait_stream(side)

    for lengths in ([4096, 2049, 1025, 0], [1025, 513, 129, 0], [257, 33, 1, 0]):
        kv_seqlens.copy_(torch.tensor(lengths, dtype=torch.int32, device='npu'))
        expected = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
        graph.replay()
        torch.npu.current_stream().synchronize()
        assert torch.equal(out_graph[3], torch.zeros_like(out_graph[3]))
        torch.testing.assert_close(out_graph.float(), expected.float(), rtol=1e-2, atol=1e-2)


def test_dynamic_mla_decode_graph_replay_reads_modified_tail_beyond_2048():
    """A captured dynamic-window graph must read modified KV slots past the
    legacy 2048 static read window; outputs must change and match eager."""
    rows, heads, rank, qk_dim, pos_dim, v_dim = 4, 2, 128, 64, 64, 64
    page_size = 64
    q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens = _inputs(
        rows, heads, rank, qk_dim, pos_dim, v_dim, page_size=page_size, page_cols=64, seed=31)
    scale_factor = (qk_dim + pos_dim) ** -0.5
    total_kv = 3072
    kv_seqlens.copy_(torch.full((rows,), total_kv, dtype=torch.int32, device='npu'))
    args = lambda: (q_all, gain, ckw, vwt, blocks, pages_flat, scales_flat, kv_seqlens,
                    scale_factor, rank, qk_dim, v_dim, heads, torch.bfloat16)
    _ = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
    graph = torch.npu.NPUGraph()
    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        with torch.npu.graph(graph, auto_dispatch_capture=True, stream=side):
            out_graph = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
    torch.npu.current_stream().wait_stream(side)
    before = out_graph.float().clone()
    torch.npu.synchronize()
    # Modify only KV positions >= 2048 (page columns >= 32): slots covered by
    # the tail half of the sequence.
    # Flat record slot = page_id * page_size + in_page_offset (ONE page_size).
    tail_slots = blocks[:, 32:].to(torch.long).unsqueeze(-1) * page_size + torch.arange(
        page_size, device='npu')
    flat = tail_slots.reshape(-1)
    assert int(flat.min()) >= 0 and int(flat.max()) < pages_flat.shape[0]
    pages_flat.index_fill_(0, flat, 0.0)
    graph.replay()
    torch.npu.current_stream().synchronize()
    after = out_graph.float().clone()
    assert not torch.equal(before, after)
    expected = batched_mla_attention_dynamic_decode(*args(), page_size=page_size)
    torch.testing.assert_close(after, expected.float(), rtol=1e-2, atol=1e-2)
