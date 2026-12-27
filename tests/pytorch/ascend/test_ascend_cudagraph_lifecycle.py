# Copyright (c) 2026, DeepLink. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from lmdeploy.pytorch.backends.ascend.graph_runner import (
    AscendGraphRunner,
    _get_capture_batch_size_impl,
)
from lmdeploy.pytorch.backends.graph_runner import GraphRunnerMeta


def test_capture_size_generation_is_pure():
    _get_capture_batch_size_impl.cache_clear()
    first = _get_capture_batch_size_impl(33)
    _get_capture_batch_size_impl.cache_clear()
    second = _get_capture_batch_size_impl(33)

    assert first == second
    assert first[-1] == 33


def test_reset_preserves_configured_capture_sizes(monkeypatch):
    runner = object.__new__(AscendGraphRunner)
    runner._runner_meta = GraphRunnerMeta(padding_batch_size=16)
    runner._runner_map = {}
    runner.graph_pool_handle = object()
    runner.cache_config = SimpleNamespace(
        max_batches=32,
        cudagraph_capture_batch_sizes=[1, 4, 16, 32],
    )
    monkeypatch.setattr(torch, 'npu', SimpleNamespace(empty_cache=lambda: None), raising=False)

    before_reset = runner.get_capture_batch_sizes().copy()
    runner.reset()
    after_reset = runner.get_capture_batch_sizes().copy()

    assert runner.get_meta().padding_batch_size is None
    assert runner.graph_pool_handle is None
    assert before_reset == after_reset == [1, 4, 16, 32]


def test_call_returns_capture_output_instead_of_replaying(monkeypatch):
    import lmdeploy.pytorch.backends.ascend.graph_runner as graph_runner_mod

    runner = object.__new__(AscendGraphRunner)
    runner._runner_map = {}
    runner.graph_pool_handle = object()
    runner.num_blocks = 1
    runner.model_config = object()
    runner.device = 'cpu'
    runner.is_mla = False
    runner.model = SimpleNamespace(get_cudagraph_extra_key=lambda **kw: (4096, False))
    runner.enable_graph = lambda **kw: True
    runner.get_graph_key = lambda **kw: (8, True, False, 1)

    failed_graph = Mock()
    failed_graph.capture.side_effect = RuntimeError('capture failed')
    graph = Mock()
    graph.capture.return_value = 'warmup_output'
    graph.forward.return_value = 'graph_output'
    monkeypatch.setattr(graph_runner_mod, 'AscendSingleGraphRunner', Mock(side_effect=[failed_graph, graph]))
    context = SimpleNamespace(global_is_decoding=lambda: True)
    monkeypatch.setattr(graph_runner_mod, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(current_context=lambda: context))

    # A failed capture must leave the key available for a retry.
    with pytest.raises(RuntimeError, match='capture failed'):
        runner()
    assert not runner._runner_map

    assert runner() == 'warmup_output'
    assert graph.method_calls == [call.capture()]

    assert runner() == 'graph_output'
    assert graph.method_calls == [call.capture(), call.forward()]
