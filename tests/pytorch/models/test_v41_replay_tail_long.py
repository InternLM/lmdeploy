# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.models.deepseek_v41 import model as v41
from lmdeploy.pytorch.utils import forbid_cuda_sync
from tests.pytorch.models.test_deepseek_v41_model import _gate2_cpu_model, _gate2_replay_meta


def _model(monkeypatch, session_len=262144):
    monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '262144')
    model = _gate2_cpu_model()
    model.args.index_topk = 512
    model.args.window_size = 128
    model.args.candidate_topk_blocks = 2048
    model.args.candidate_block_size = 8
    model.args.max_position_embeddings = 1048576
    model.set_cache_config(ConfigBuilder.build_cache_config(PytorchEngineConfig(max_batch_size=1,
                                                                                session_len=session_len)))
    return model


def test_warmup_limit_includes_last_live_bucket(monkeypatch):
    model = _model(monkeypatch)
    assert model._replay_tail_warmup_targets() == (2048, 4096, 8704, 16384, 32767, 33280, 65536, 131072, 262144)
    model.set_session_len(91008)
    assert model._replay_tail_warmup_targets()[-1] == 131072
    model.set_session_len(None)
    model.set_cache_config(SimpleNamespace(session_len=8192))
    assert model._replay_tail_warmup_targets() == (2048, 4096, 8704)
    model.set_cache_config(SimpleNamespace(max_session_len=32768))
    assert model._replay_tail_warmup_targets()[-1] == 33280
    model.set_cache_config(None)
    model.args.max_position_embeddings = 131072
    assert model._replay_tail_warmup_targets()[-1] == 131072
    monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '65536')
    assert model._replay_tail_warmup_targets()[-1] == 65536
    monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '0')
    assert not model._replay_tail_warmup_targets()


def _meta(q, kv):
    meta = _gate2_replay_meta([q], [kv - q])
    pages = (kv + 63) // 64
    # Real pages are nonzero. Simulate a wider scheduler table with a poisoned suffix.
    meta.block_offsets = torch.arange(1, pages + 4, dtype=torch.int32)[None]
    meta.block_offsets[:, pages:] = 999999
    return V41AttentionMetadata.build_replay(meta, meta.q_seqlens, meta.start_pos, torch.tensor([3]),
                                             max_q_seqlen=q, sum_q_seqlen=q, sum_uncompressed_kv=q)


def _step(q, kv, caches, shared):
    rotary = tuple(torch.ones(q, 64) for _ in range(3))
    if q > 128:
        shared = replace(shared, internal_win_save=(torch.ones(q, dtype=torch.long), torch.arange(q)))
    return dict(cut=20, h=torch.ones(1, q, 4, 5120, dtype=torch.bfloat16),
                pre_mix=torch.ones(1, q, 4), pre_attn_in=torch.ones(1, q, 5120, dtype=torch.bfloat16),
                v41_meta=_meta(q, kv), safe_state_ids=torch.tensor([3]), caches=caches, shared_state=shared,
                rotary_pos_emb_plain=rotary, rotary_pos_emb_compress=rotary, aux_layers=(37, 38, 39),
                use_fused_mhc=False, write_window=q != 1)


def test_primed_static_storage_and_long_replay(monkeypatch):
    """Run the production capture loop on CPU, replacing only CUDA graph
    execution and the transformer."""
    model = _model(monkeypatch)
    for name in ('LMDEPLOY_V41_PAGED_PREFILL_MLA', 'LMDEPLOY_V41_PAGED_PREFILL_MIN_KV',
                 'LMDEPLOY_V41_PAGED_PREFILL_MIN_RATIO'):
        monkeypatch.delenv(name, raising=False)
    window = torch.empty(1)
    caches = SimpleNamespace(block_caches={}, state_cache=lambda *args: window)
    shared = v41.V41SharedStepState(main_kv=torch.empty(1), index_k=torch.empty(1))
    monkeypatch.setattr(model, '_can_capture_replay_tail_cudagraph', lambda **kwargs: True)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'graph_pool_handle', object)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Mock)
    monkeypatch.setattr(torch.cuda, 'graph', lambda *args, **kw: nullcontext())

    def run(h, **kwargs):
        return h[:, :, 0], h[:, :, 1:].flatten(2)

    monkeypatch.setattr(model, '_run_replay_tail_eager', run)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, 'synchronize', lambda *args: None)
        model._warmup_replay_tail(**_step(128, 1536, caches, shared))
    entries = {key[2]: entry for key, entry in model._replay_tail_graphs.items()}
    assert len(entries) == 25 < v41._V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES
    assert {bucket.kv for bucket in entries if bucket.q == 1} == set(model._replay_tail_warmup_targets()[2:])
    # Count unique allocations across all 25 graphs, including the three auxiliary hidden layers.
    allocations = {}
    for entry in entries.values():
        for tensor in (*entry.inputs.values(), *entry.outputs.values()):
            storage = tensor.untyped_storage()
            allocations[storage.data_ptr()] = storage.nbytes()
    print('Total replay static I/O bytes:', sum(allocations.values()))
    assert sum(allocations.values()) < 25_000_000
    for q, kv in ((128, 262144), (1, 91008), (129, 200000), (192, 131072), (128, 65537), (132, 131073)):
        kwargs = _step(q, kv, caches, shared)
        bucket = v41._V41ReplayBucket.select(model.args, kwargs['v41_meta'])
        entry = entries[bucket]
        calls = entry.graph.replay.call_count
        with forbid_cuda_sync(guard_all_tensors=True):
            hidden, aux = model._maybe_run_replay_tail_cudagraph(**kwargs)
        assert entry.graph.replay.call_count == calls + 1
        assert hidden.shape == (1, q, 5120) and aux.shape == (1, q, 15360)
        assert len(model._replay_tail_graphs) == 25
        inputs = entry.inputs
        assert inputs['kv_seqlens'][0] == kv and inputs['r1_flat_lens'][0] == kv + q
        assert inputs['r1_idx_topk_seqlens'][q - 1] == kv
        pages = (kv + 63) // 64
        for name in ('block_offsets', 'r1_idx_block_offsets'):
            table = inputs[name]
            assert table.is_contiguous() and table.size(1) == bucket.kv // 64
            assert (table[:, pages:] == -1).all()
            assert table[0, pages - 1] == pages
            assert (table <= pages).all()
        if q > 128:
            assert inputs['block_offsets'][1, 0] == 1
            assert inputs['kv_seqlens'][1] == 192 - q
            assert (inputs['r1_idx_block_offsets'][q:, 0] == 1).all()
            assert not inputs['r1_idx_topk_seqlens'][q:].any()
            assert (inputs['pw_slot'][q:] == -1).all()
        # The merged paged attention backend uses the bucket shape for dispatch.
        if hasattr(V41AttentionRunner, 'paged_prefill_enabled'):
            assert V41AttentionRunner.paged_prefill_enabled(bucket.kv, bucket.q)
    assert v41._V41ReplayBucket.select(model.args, _meta(128, 262145)) is None
    model._clear_replay_tail_graphs(retire=True)
    assert not model._replay_tail_graphs and len(model._retired_replay_pools) == 1
    model._clear_replay_tail_graphs(synchronized=True)
    assert not model._retired_replay_pools


def test_reject_short_page_table(monkeypatch):
    meta = _meta(128, 91008)
    bucket = v41._V41ReplayBucket.select(_model(monkeypatch).args, meta)
    live = v41._replay_meta_inputs(meta)
    live['block_offsets'] = live['block_offsets'][:, :1]
    with pytest.raises(ValueError, match='Incomplete replay page table'):
        bucket.copy_inputs(live, meta.max_kv_seqlen)


@pytest.mark.parametrize('length,capacity', [(91008, 131072), (200003, 262144), (262144, 262144)])
def test_long_candidate_selection_excludes_poisoned_suffix(length, capacity):
    from lmdeploy.pytorch.kernels.cuda.v41_indexer import select_candidate_blocks

    scores = torch.arange(capacity, dtype=torch.float32).repeat(3, 1)
    visible = torch.tensor([length, length - 127, 0], dtype=torch.int32)
    scores[torch.arange(capacity)[None] >= visible[:, None]] = torch.inf
    blocks = select_candidate_blocks(scores, visible, topk_blocks=2048, block_size=8)
    for row, end in zip(blocks[:2], visible[:2].tolist()):
        last = (end - 1) // 8
        assert row.max() == last and row.min() == last - 2047
        assert torch.all((row * 8 // 64) < (end + 63) // 64)
    assert (blocks[-1] == -1).all()
