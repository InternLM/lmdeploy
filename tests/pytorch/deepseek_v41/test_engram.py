# Copyright (c) OpenMMLab. All rights reserved.
"""Engram hashes must survive prefill chunk boundaries and image spans."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.models.deepseek_v41 import engram


def test_small_prime_selection_skips_used_buckets_without_sympy():
    assert engram.find_next_prime(0, set()) == 2
    assert engram.find_next_prime(17, {19}) == 23


def _state(monkeypatch):
    args = SimpleNamespace(
        engram_layer_ids=(1, 14),
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_vocab_size=17,
        engram_num_embeddings=(1000, 1000),
        engram_head_dim=2,
        engram_compressed_vocab_size=16,
        engram_pad_id=0,
    )
    monkeypatch.setattr(engram, 'build_compressed_token_map', lambda tokenizer: (list(range(16)), 16))
    layout = engram.EngramLayout.from_args(args)
    return engram.NgramHashState(args, layout, tokenizer=None)


def test_chunked_hashes_match_full_prefill(monkeypatch):
    state = _state(monkeypatch)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    full = state(ids)
    first = state(ids[:, :2])
    second = state(ids[:, 2:], history_ids=torch.tensor([[-1, 1, 2]]))
    assert torch.equal(torch.cat((first, second), dim=1), full)


def test_image_boundary_stops_lookback_across_chunks(monkeypatch):
    state = _state(monkeypatch)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    mask = torch.tensor([[True, False, True, True, True]])
    full = state(ids, token_mask=mask)
    second = state(ids[:, 2:],
                   history_ids=torch.tensor([[-1, 1, 2]]),
                   token_mask=mask[:, 2:],
                   history_mask=torch.tensor([[False, True, False]]))
    assert torch.equal(second, full[:, 2:])
