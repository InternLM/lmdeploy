# Copyright (c) OpenMMLab. All rights reserved.
"""MLA split-prefill replay, bucket-capacity projection, and index-cache lifetime."""
from types import SimpleNamespace

import torch

from lmdeploy.pytorch.backends.default import mla_projection
from lmdeploy.pytorch.models.ncp import layers


class _FakeProjection:

    def __init__(self):
        self.proj_inputs = []
        self.attend_inputs = []

    def forward_compact_projection(self, query, key, positions, inv_freq, factor, weights, ckw=None):
        cap = query.shape[0]
        self.proj_inputs.append((query.shape[0], key.shape[0], positions.shape[0]))
        return (torch.zeros((cap, 2, 3)), torch.zeros((cap, 4)), torch.zeros((cap, 2)))

    def forward_compact_page_attend(self, q_all, record_all, scale_new, positions, latent, scale,
                                    metadata, history_lengths, query_lengths, weights, ckw):
        self.attend_inputs.append((q_all.shape[0], record_all.shape[0], scale_new.shape[0],
                                   positions.shape[0]))
        return torch.zeros((q_all.shape[0], 2, 2))

    def project_output(self, hidden, weight, *, decoding=False):
        return torch.zeros((hidden.shape[0], 8))


def _make_split_attention():
    attn = object.__new__(layers.NCPMLAttention)
    attn.config = SimpleNamespace(hidden_size=8)
    attn.compact_cache = True
    attn.content_key_weight = torch.zeros(1)
    attn.mla_projection = _FakeProjection()
    attn.out_proj = SimpleNamespace(weight=torch.zeros(1))
    attn._projection_weights = lambda: None
    attn.get_kv_caches = lambda block_caches: (object(), object())
    def _page_attend(self_arg, q_all, record_all, scale_new, metadata, weights, latent, scale):
        out = attn._page_attend_eager(q_all, record_all, scale_new, metadata, weights, latent, scale)
        padded = out.new_zeros((self_arg._test_bucket, *out.shape[1:]))
        padded[:out.shape[0]] = out
        return padded

    attn._test_bucket = 16
    attn._page_attend = _page_attend
    attn._mla_split_enabled = lambda: True
    return attn


def test_split_mla_projection_is_bucket_capacity_and_slices_live_tokens(monkeypatch):
    """A 1024-style bucket plan captured with 1 live token must replay with 4
    live tokens (and vice versa) without changing the projection shapes."""
    attn = _make_split_attention()
    bucket = 16
    positions_buffer = torch.zeros(1024, dtype=torch.long)
    for raw_tokens in (1, 4, 4, 1):
        execution = SimpleNamespace(raw_tokens=raw_tokens, token_bucket=bucket)
        monkeypatch.setattr(layers, '_active_piecewise_execution', lambda exec=execution: exec)
        metadata = SimpleNamespace(
            positions_buffer=positions_buffer,
            positions=torch.arange(raw_tokens, dtype=torch.long),
            inv_freq=torch.zeros(4),
            attention_factor=1.0,
            attention=SimpleNamespace(is_decoding=False),
            history_lengths=(raw_tokens,),
            query_lengths=(raw_tokens,),
        )
        q = torch.zeros((bucket, 8))
        k = torch.zeros((bucket, 8))
        out = attn._forward_split(q, k, metadata, None)
        assert out.shape == (bucket, 8)
    # Projection always ran on bucket-capacity rows/positions; eager page
    # attention always consumed exactly the live token extent.
    assert attn.mla_projection.proj_inputs == [(bucket, bucket, bucket)] * 4
    assert attn.mla_projection.attend_inputs == [(1, 1, 1, 1), (4, 4, 4, 4),
                                                 (4, 4, 4, 4), (1, 1, 1, 1)]


def test_mla_index_cache_entries_released_with_graph_scope(monkeypatch):
    """Evicting one captured graph releases only its captured index buffers;
    other resident graphs keep theirs and warm entries are retained."""
    mla_projection.reset_index_state_caches()
    page_size, rows, width, shape = 64, 2, 128, (2, 4)
    blocks = torch.arange(rows * shape[1], dtype=torch.int64).reshape(shape)
    metadata_e, metadata_k = object(), object()
    try:
        with mla_projection.index_state_scope(('graph', 'evict')):
            idx_e = mla_projection._step_window_record_index(
                blocks, page_size, rows, width, metadata_e, capturing=True)
            assert idx_e is not None
        with mla_projection.index_state_scope(('graph', 'keep')):
            idx_k = mla_projection._step_window_record_index(
                blocks, page_size, rows, width, metadata_k, capturing=True)
            assert idx_k is not None
        # Warm (non-captured) entries must not be removed by a scope release.
        mla_projection._step_window_record_index(
            blocks, page_size, rows, width, object(), capturing=False)
        assert idx_e is not idx_k
        mla_projection.release_index_state_caches_for_scope(('graph', 'evict'))
        remaining = [state for slots in mla_projection._STEP_IDX_STATE_REGISTRY.values()
                     for state in slots]
        assert all(state.idx is not idx_e for state in remaining)
        assert any(state.idx is idx_k for state in remaining)
        assert any(not state.captured for state in remaining)

        # Cross-step E3a registry (NCP_IDX_CACHE path) uses the same scope
        # tag/release contract.
        monkeypatch.setattr(mla_projection, '_idx_cache_disabled', lambda: False)
        rec_blocks = torch.arange(rows * 4, dtype=torch.int64).reshape(rows, 4)
        positions = torch.zeros(rows, dtype=torch.long)
        rec_meta_e, rec_meta_k = object(), object()
        with mla_projection.index_state_scope(('graph', 'rec_evict')):
            idx_rec_e = mla_projection._decode_idx_state(
                rec_blocks, positions, page_size, [0] * rows, rec_meta_e,
                capturing=True, min_window=0)
            assert idx_rec_e is not None
        with mla_projection.index_state_scope(('graph', 'rec_keep')):
            idx_rec_k = mla_projection._decode_idx_state(
                rec_blocks, positions, page_size, [5] * rows, rec_meta_k,
                capturing=True, min_window=0)
            assert idx_rec_k is not None
        assert idx_rec_e is not idx_rec_k
        mla_projection.release_index_state_caches_for_scope(('graph', 'rec_evict'))
        remaining_rec = [state for slots in mla_projection._IDX_STATE_REGISTRY.values()
                         for state in slots]
        assert all(state.idx is not idx_rec_e for state in remaining_rec)
        assert any(state.idx is idx_rec_k for state in remaining_rec)
    finally:
        mla_projection.reset_index_state_caches()
