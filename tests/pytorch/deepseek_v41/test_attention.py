# Copyright (c) OpenMMLab. All rights reserved.
"""Small causal execution checks for the V4.1 attention composition."""

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.models.deepseek_v41.attention import V41Attention, V41AttentionRuntime
from lmdeploy.pytorch.models.deepseek_v41.compression import CompressedGroupState


def _config():
    return SimpleNamespace(hidden_size=4, q_lora_rank=4, head_dim=4,
                           qk_rope_head_dim=2, o_groups=2, o_lora_rank=2,
                           num_attention_heads=2, sliding_window=2,
                           rms_norm_eps=1e-6, quantization_config=None,
                           index_n_heads=2, index_head_dim=4, index_topk=2,
                           candidate_topk_blocks=2, candidate_block_size=2)


def _make(ratio):
    topo = SimpleNamespace(compress_ratio=ratio, owns_kv=bool(ratio),
                           owns_index=bool(ratio), kv_source=0,
                           candidate_source=None)
    attention = V41Attention(_config(), topo, 0, dtype=torch.float32, device='cpu')
    requests = collect_block_cache_requests(attention,
                                            BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    caches = {request.name: torch.zeros(1, 2, *request.shape) for request in requests}
    with torch.no_grad():
        for param in attention.parameters():
            param.fill_(0.1)
    return attention, caches


def _forward(attention, cache, values, positions, state=None, state_ids=None):
    n = len(positions)
    pos = torch.tensor(positions, dtype=torch.long)
    group_cos = group_sin = None
    if attention.ratio:
        emitted = [p for p in positions if (p + 1) % attention.ratio == 0]
        if emitted:
            group_cos = torch.ones(len(emitted), 1)
            group_sin = torch.zeros(len(emitted), 1)
    if state_ids is None:
        state_ids = torch.zeros(n, dtype=torch.long)
    return attention(values, pos, torch.zeros(n, dtype=torch.long),
                     state_ids, cache,
                     torch.tensor([[0, 1]]), 4, V41AttentionRuntime(),
                     torch.ones(n, 1), torch.zeros(n, 1),
                     group_cos, group_sin, state)


@torch.no_grad()
def test_ratio_two_dummy_warmup_keeps_live_state():
    attention, cache = _make(2)
    partial_cache = torch.randn(1, 4, 4)
    before = partial_cache.clone()
    state = CompressedGroupState.from_cache_tensor(partial_cache, 2)
    output = _forward(attention, cache, torch.randn(3, 4), [0, 1, 2], state,
                      state_ids=torch.full((3,), -1, dtype=torch.long))
    assert torch.isfinite(output).all()
    torch.testing.assert_close(partial_cache, before)


def test_sliding_attention_is_causal_across_prefill_chunking():
    values = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.],
                           [0., 0., 1., 0.]])
    single, single_cache = _make(0)
    chunked, chunked_cache = _make(0)
    with torch.no_grad():
        result = _forward(single, single_cache, values, [0, 1, 2])
        first = _forward(chunked, chunked_cache, values[:2], [0, 1])
        last = _forward(chunked, chunked_cache, values[2:], [2])
    torch.testing.assert_close(result, torch.cat((first, last)), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('ratio', [1, 2])
@torch.no_grad()
def test_shared_compressed_attention_preserves_chunking(ratio):
    values = torch.randn(4, 4)
    whole, whole_cache = _make(ratio)
    chunks, chunk_cache = _make(ratio)
    state_whole = CompressedGroupState(1, ratio, 4) if ratio == 2 else None
    state_chunks = CompressedGroupState(1, ratio, 4) if ratio == 2 else None
    full = _forward(whole, whole_cache, values, [0, 1, 2, 3], state_whole)
    part1 = _forward(chunks, chunk_cache, values[:3], [0, 1, 2], state_chunks)
    part2 = _forward(chunks, chunk_cache, values[3:], [3], state_chunks)
    torch.testing.assert_close(full, torch.cat((part1, part2)), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_downstream_layer_reads_published_kv_and_selected_positions():
    config = _config()
    source_topo = SimpleNamespace(compress_ratio=1, owns_kv=True,
                                  owns_index=True, kv_source=0, candidate_source=None)
    reuse_topo = SimpleNamespace(compress_ratio=1, owns_kv=False,
                                 owns_index=False, kv_source=0, candidate_source=None)
    source = V41Attention(config, source_topo, 0, dtype=torch.float32, device='cpu')
    reuse = V41Attention(config, reuse_topo, 1, dtype=torch.float32, device='cpu')
    model = torch.nn.ModuleList([source, reuse])
    requests = collect_block_cache_requests(model,
                                            BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    counts = {}
    for request in requests:
        counts[request.name] = counts.get(request.name, 0) + 1
    caches = {request.name: torch.zeros(counts[request.name], 2, *request.shape)
              for request in requests}
    for param in model.parameters():
        param.fill_(0.1)
    x = torch.randn(2, 4)
    positions = torch.tensor([0, 1])
    seq_ids = torch.zeros(2, dtype=torch.long)
    runtime = V41AttentionRuntime()
    kwargs = dict(positions=positions, seq_ids=seq_ids, state_ids=seq_ids,
                  cache_view=caches, block_offsets=torch.tensor([[0, 1]]),
                  block_size=4, runtime=runtime,
                  cos=torch.ones(2, 1), sin=torch.zeros(2, 1))
    source(x, group_cos=torch.ones(2, 1), group_sin=torch.zeros(2, 1), **kwargs)
    assert runtime.kv_sources[0] is source.compressed_cache
    assert runtime.selected.shape == (2, 2)
    result = reuse(x, **kwargs)
    assert result.shape == (2, 4)
