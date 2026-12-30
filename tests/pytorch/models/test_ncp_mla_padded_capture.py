# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for padded decode graphs entering batched Triton MLA."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.default import mla_projection as mp


def test_padded_decode_graph_capacity_enters_batched_mla_attention(monkeypatch):
    heads, qk_dim, pos_dim, v_dim, rank = 2, 4, 4, 4, 8
    capacity, live = 4, 3
    page_size, page_cols = 64, 32
    qk = qk_dim + pos_dim
    q_all = torch.zeros((capacity, heads, qk), dtype=torch.bfloat16)
    blocks = torch.zeros((capacity, page_cols), dtype=torch.int64)
    kv_seqlens = torch.tensor([33, 33, 33, 0], dtype=torch.int32)
    idx = torch.zeros((capacity, 2048), dtype=torch.int64)
    pages_flat = torch.zeros((64, rank + pos_dim), dtype=torch.bfloat16)
    scales_flat = torch.zeros((64, heads), dtype=torch.float32)
    weights = SimpleNamespace(
        k_content_norm=torch.ones(qk_dim, dtype=torch.float32),
        q_pos_norm=torch.zeros(pos_dim),
        q_content_norm=torch.zeros(qk_dim),
        q_up=torch.zeros((heads * qk, 8), dtype=torch.bfloat16),
        kv_norm=torch.zeros(rank),
        kv_up=torch.zeros((heads * (qk_dim + v_dim), rank), dtype=torch.bfloat16),
    )
    calls = []

    def fake_batched_mla(q_all, gain, key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, scale_factor, rank, qk_dim,
                         v_dim, heads, dtype):
        calls.append({'rows': q_all.shape[0], 'capacity': capacity, 'window': window})
        return torch.zeros((q_all.shape[0], heads, v_dim), dtype=dtype)

    monkeypatch.setattr(mp, 'batched_mla_attention', fake_batched_mla)
    monkeypatch.setattr(mp, '_HAS_FUSED_A', False)
    monkeypatch.setattr(mp, '_HAS_HEADINNER', False)
    monkeypatch.setattr(mp, '_HAS_SK_A', False)
    monkeypatch.setattr(mp, '_step_window_record_index', lambda *a, **k: idx)

    impl = mp.DefaultMLAProjectionImpl()
    out = impl._attend_compact_decode_triton(
        q_all, blocks, None, None, tuple([32] * live), weights, weights.kv_up[:heads * qk_dim, :],
        heads, qk_dim, v_dim, rank, torch.bfloat16, torch.device('cpu'), qk,
        page_size, capturing=True, kv_seqlens=kv_seqlens, idx=idx,
        pages_flat=pages_flat, scales_flat=scales_flat)
    assert out is not None
    assert out.shape == (capacity, heads, v_dim)
    assert calls and calls[0]['rows'] == capacity
    # Padding rows (kv_seqlens == 0) stay exactly zero.
    assert torch.equal(out[live:], torch.zeros_like(out[live:]))
