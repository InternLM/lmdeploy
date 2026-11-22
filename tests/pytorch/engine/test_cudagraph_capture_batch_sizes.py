# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda.graph_runner import CUDAGraphRunner
from lmdeploy.pytorch.backends.cuda.graph_runner.decode_cache import DecodeGraphCachePolicy
from lmdeploy.pytorch.backends.graph_runner import GraphRunnerMeta
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


def _cache_config(max_batches=8, cudagraph_capture_batch_sizes=None):
    return CacheConfig(max_batches=max_batches,
                       block_size=64,
                       num_cpu_blocks=0,
                       num_gpu_blocks=1,
                       cudagraph_capture_batch_sizes=cudagraph_capture_batch_sizes)


def test_custom_capture_batch_sizes_include_max_batch_size():
    engine_config = PytorchEngineConfig(max_batch_size=8, cudagraph_capture_batch_sizes=[4, 1, 4, 16])

    engine_config = ConfigBuilder.update_engine_config(engine_config)

    assert engine_config.cudagraph_capture_batch_sizes == [1, 4, 8]


def test_cache_config_normalizes_capture_batch_sizes():
    cache_config = _cache_config(max_batches=8, cudagraph_capture_batch_sizes=[4, 1, 4, 16])

    assert cache_config.cudagraph_capture_batch_sizes == [1, 4, 8]


@pytest.mark.parametrize('sizes', [[], [0], [-1], [1.5], ['1'], [16]])
def test_invalid_capture_batch_sizes_raise(sizes):
    with pytest.raises(AssertionError):
        _cache_config(max_batches=8, cudagraph_capture_batch_sizes=sizes)


def test_capture_batch_size_miss_raises():
    engine_config = PytorchEngineConfig(max_batch_size=8, cudagraph_capture_batch_sizes=[1, 4])
    engine_config = ConfigBuilder.update_engine_config(engine_config)
    runner = object.__new__(CUDAGraphRunner)
    runner.cache_config = ConfigBuilder.build_cache_config(engine_config)

    assert runner._get_capture_tokens(5) == 8
    with pytest.raises(AssertionError):
        runner._get_capture_tokens(9)


def test_graph_runner_defensively_normalizes_capture_batch_sizes():
    cache_config = _cache_config(max_batches=8, cudagraph_capture_batch_sizes=[1, 8])
    cache_config.cudagraph_capture_batch_sizes = [4, 1, 4, 16]
    runner = object.__new__(CUDAGraphRunner)
    runner.cache_config = cache_config

    assert runner.get_capture_batch_sizes() == [1, 4, 8]


def test_graph_runner_reset_clears_padding_batch_size(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner import runner as cuda_graph_runner

    runner = object.__new__(CUDAGraphRunner)
    runner._runner_meta = GraphRunnerMeta(padding_batch_size=1)
    runner._full_graph_runners = {'stale': object()}
    runner._decode_cache = DecodeGraphCachePolicy(2, 2)
    runner._decode_cache.captured(('stale',), False)
    new_pool = object()
    monkeypatch.setattr(torch.cuda, 'graph_pool_handle', lambda: new_pool)
    resets = []
    runner._stage_graphs = (SimpleNamespace(reset=lambda: resets.append(True)),)
    runner._piecewise_graph_manager = None
    monkeypatch.setattr(cuda_graph_runner.get_deepep_state(), 'enabled', lambda: False)

    runner.reset()

    assert runner.get_meta().padding_batch_size is None
    assert runner._full_graph_runners == {}
    assert runner._full_graph_pool_handle is new_pool
    assert runner._decode_cache.admit(('new',), 2, False) == (False, None)
    assert runner._decode_cache.admit(('new',), 2, False) == (False, None)
    assert resets == [True]
    runner._stage_graphs = (SimpleNamespace(get_capture_token_sizes=lambda: [4, 16]),)
    assert runner.get_prefill_warmup_token_sizes() == [4, 16]


def test_model_context_kwarg_does_not_collide_with_graph_routing(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner import runner as cuda_graph_runner

    step_context = SimpleNamespace(global_is_decoding=lambda: False)
    runner = object.__new__(CUDAGraphRunner)
    runner.ctx_mgr = SimpleNamespace(current_context=lambda: step_context)
    runner.enable_graph = lambda **kwargs: False
    runner._piecewise_graph_manager = None
    runner._stage_graphs = None
    monkeypatch.setattr(cuda_graph_runner.get_deepep_state(), 'enabled', lambda: False)

    model_context = object()
    runner._forward_eager = lambda **kwargs: kwargs['context']
    output = runner(
        attn_metadata=SimpleNamespace(block_offsets=torch.zeros(1, 1, dtype=torch.int32)),
        context=model_context,
    )

    assert output is model_context


def test_decode_graph_replacement_protects_warmup_and_recent_hits():
    policy = DecodeGraphCachePolicy(capacity=2, min_uses=2)
    warm, old, new = (1,), (2,), (3,)
    assert policy.admit(warm, 0, True) == (True, None)
    policy.captured(warm, True)
    assert policy.admit(old, 1, False) == (False, None)
    assert policy.admit(old, 1, False) == (True, None)
    policy.captured(old, False)
    assert policy.admit(new, 2, False) == (False, None)
    policy.hit(old)
    assert policy.admit(new, 2, False) == (False, None)
    assert policy.admit(new, 2, False) == (True, old)
    policy.evicted(old)
    policy.captured(new, False)
    policy.hit(warm)
    assert policy.admit(old, 2, False) == (False, None)
    assert policy.admit(old, 2, False) == (True, new)


def test_decode_graph_unrelated_misses_age_out_old_candidates():
    policy = DecodeGraphCachePolicy(capacity=2, min_uses=2)
    for key in ((1,), (2,), (3,), (1,)):
        assert policy.admit(key, 0, False) == (False, None)
    assert policy.admit((1,), 0, False) == (True, None)
