# Copyright (c) OpenMMLab. All rights reserved.
import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41 import dspark, dspark_av


def test_warmup_masks_cache_and_reuses_context_graphs(monkeypatch):
    model = dspark.DeepseekV41DSparkModel.__new__(dspark.DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.dtype = torch.float32
    model.args = SimpleNamespace(dim=4, vocab_size=32)
    model.target_layer_ids = (0,)
    model.dspark_draft_query_len = model.dspark_num_speculative_tokens = 5
    model.draft_sample_method = 'probabilistic'
    model.enable_deterministic = False
    model._ctx_mat_graphs = {}
    model._ctx_mat_graph_pool = model._ctx_mat_bufs = None
    model._are_weights_materialized = lambda: True
    model.sample_proposal = Mock()
    states = (torch.empty(2),)
    model._context_window_states = lambda engine: states
    bufs = model._ensure_ctx_mat_bufs(torch.device('cpu'), model.dtype)
    bufs['slot'].fill_(1)
    model._ensure_ctx_mat_bufs = lambda dev, dtype: bufs
    calls = []

    def capture(hidden, positions, slots, ring, windows):
        assert len(windows) == 1
        assert (slots == -1).all() and (ring == -1).all()
        calls.append(hidden.size(0))

    model._run_context_kv_proj_and_pack = capture
    monkeypatch.setattr(torch.cuda, 'graph_pool_handle', object)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Mock)
    monkeypatch.setattr(torch.cuda, 'graph', lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(dspark, 'get_tp_world_rank', lambda layer: (8, 0))
    reject = Mock()
    monkeypatch.setattr(dspark_av, 'warmup_dspark_rejection', reject)
    zeros = torch.zeros
    monkeypatch.setattr(torch, 'zeros', lambda *args, device=None, **kwargs: zeros(*args, **kwargs))
    model.warmup_decode(None, torch.device('cuda'))
    assert model.sample_proposal.call_count == 3
    reject.assert_called_once_with(torch.device('cuda'), 5, 32, True)
    assert sorted(calls) == sorted(dspark._CTX_MAT_GRAPH_BUCKETS * 2)
    calls.clear()
    for n in range(1, 769):
        model._replay_context_graph(model._ctx_mat_bucket(n), bufs, states)
    assert calls == []
    assert len(model._ctx_mat_graphs) == len(dspark._CTX_MAT_GRAPH_BUCKETS)
    model._replay_context_graph(8, bufs, (torch.empty(2),))
    assert calls == [8, 8]


def test_rejection_warmup_paths(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl

    kernel = importlib.import_module('lmdeploy.pytorch.kernels.cuda.multinomial_sampling')
    monkeypatch.setattr(kernel, 'multinomial_sampling', Mock())
    monkeypatch.setattr(CudaRejectionSamplingImpl, 'forward_greedy', Mock())
    mock = Mock()
    monkeypatch.setattr(CudaRejectionSamplingImpl, 'forward', mock)
    dspark_av.warmup_dspark_rejection('cpu', 5, 16, True)
    modes = set()
    for call in mock.call_args_list:
        rows = call.kwargs['target_row_map']
        probs = call.kwargs['target_probs_precomputed']
        if rows is not None:
            assert rows.stride() == (6, 1)
            assert rows.max() < probs.size(0)
        modes.add((rows is None, call.kwargs['is_greedy'] is None))
    assert len(modes) == 4


@pytest.mark.parametrize('batch', [1, 3, 6, 12, 32, 63, 64])
def test_target_decode_keys_cover_live_budget_multiples(monkeypatch, batch):
    from lmdeploy.pytorch.backends.cuda.graph_runner import runner as mod
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    ctx = SimpleNamespace(global_is_decoding=lambda: True, enable_microbatch=False, dp_meta=None)
    target = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    target.args = SimpleNamespace(max_position_embeddings=262144)
    target._cache_config = SimpleNamespace(block_size=64, num_gpu_blocks=4096)
    target._session_len = 262144
    target.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    runner = mod.CUDAGraphRunner.__new__(mod.CUDAGraphRunner)
    runner.model = target
    runner.ctx_mgr = target.ctx_mgr
    runner.cache_config = SimpleNamespace(cudagraph_capture_batch_sizes=None, max_batches=64)
    runner.get_meta = lambda: SimpleNamespace(padding_batch_size=None)
    monkeypatch.setattr(mod, 'get_step_ctx_manager', lambda: target.ctx_mgr)
    monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '262144')

    def key(n, avg, **kwargs):
        ctx.max_q_seqlen = 1 if avg == 1 else 6
        return runner.get_graph_key(torch.empty(1, n * avg), None, [], SimpleNamespace(q_seqlens=torch.empty(n)),
                                    None, **kwargs)

    for avg in range(1, 7):
        cap = runner._get_capture_tokens(batch)
        warm = {key(cap, avg, **cfg) for cfg in target.get_decode_warmup_variants()}
        for blocks in (1, 73, 255, 512, 513, 2100, 4096):
            ctx.block_offsets = torch.empty(batch, blocks)
            assert key(batch, avg) in warm
