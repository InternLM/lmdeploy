# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA graph statistics must match the eager AV estimator through refits."""
import pytest
import torch

from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator


def test_cpu_estimator_capture_is_a_noop():
    fit = AcceptanceEstimator(7, 'cpu')
    fit.capture_updates(16)
    assert fit.steps == 0 and not fit.stats.any()
    assert not fit._feedback_graphs


def test_av_captures_only_two_feedback_variants_per_batch(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    estimator = AcceptanceEstimator(7, 'cpu')
    # Count capture attempts without requiring a device. The CUDA test
    # below checks actual replay and prediction ownership.
    capture = Mock()
    monkeypatch.setattr(torch.Tensor, 'is_cuda', True)
    monkeypatch.setattr(torch.cuda, 'Stream', Mock())
    monkeypatch.setattr(torch.cuda, 'current_stream', Mock())
    monkeypatch.setattr(torch.cuda, 'stream', nullcontext)
    monkeypatch.setattr(torch.cuda, 'graph', nullcontext)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', capture)
    estimator.capture_updates(3)
    assert capture.call_count == 6
    assert set(estimator._feedback_graphs) == {(b, refit) for b in range(1, 4) for refit in (False, True)}
    assert not estimator.stats.any()


def test_agent_reset_releases_av_graphs_and_cached_device_layouts():
    import weakref
    from contextlib import nullcontext
    from types import SimpleNamespace

    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.spec_decode.packed_verification import PackedVerification

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.patched_model = agent.memdecode_agent = None
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    agent.spec_agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.spec_agent.draft_context = nullcontext
    agent.spec_agent.proposer = SimpleNamespace(model=None)
    policy = agent.spec_agent.packed_verification = PackedVerification(8)
    policy.estimator = AcceptanceEstimator(7, 'cpu')
    policy.estimator._feedback_graphs[1, False] = torch.ones(1)
    policy.step = 42
    refs = [weakref.ref(policy.estimator._feedback_graphs[1, False]),
            weakref.ref(policy.static_layout(torch.tensor([8]), 7).verified)]
    assert all(ref() is not None for ref in refs)
    agent.reset_graph_runner()
    agent.reset_graph_runner()
    assert all(ref() is None for ref in refs)
    assert policy.estimator is None and not policy._static_layouts and policy.step == 0
    assert policy.static_layout(torch.tensor([8]), 7).verified.tolist() == [7]


def test_feedback_preserves_stopping_censorship_and_refit_cadence():
    torch.manual_seed(93)
    expected, actual = (AcceptanceEstimator(7, 'cpu') for _ in range(2))
    for step in range(211):
        batch = 1 + step % 5
        features = torch.randn(batch, 7)
        following = torch.randn_like(features)
        verified = torch.arange(batch).remainder(8)
        accepted = torch.minimum((torch.arange(batch) * 3).remainder(8), verified)
        stopped = torch.arange(batch).remainder(2).bool()
        stop_pos = torch.arange(batch).remainder(3) - 1
        admitted = torch.where(stopped, torch.minimum(verified, stop_pos+1), verified)
        expected.step(features, expected.predict(features), admitted, accepted)
        prediction = actual.feedback(features, actual.predict(features), verified, 7-accepted,
                                     stopped, stop_pos, following)
        assert actual.steps == expected.steps
        for field in ('stats', 'slope', 'bias'):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
        torch.testing.assert_close(prediction, expected.predict(following), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs require a GPU')
@torch.inference_mode()
def test_av_feedback_without_next_prediction_uses_eager_statistics():
    torch.manual_seed(2931)
    eager, graph = (AcceptanceEstimator(7, 'cuda') for _ in range(2))
    graph.capture_updates(16)
    assert not hasattr(graph, '_update_graphs')
    torch.testing.assert_close(graph.stats, eager.stats, rtol=0, atol=0)
    for step in range(211):
        batch = (1, 3, 7, 16, 5)[step % 5]
        features = torch.randn(batch, 7, device='cuda') * 2
        features[0, step % 7] = float('nan')
        verified = torch.arange(batch, device='cuda').remainder(8)
        accepted = torch.minimum((torch.arange(batch, device='cuda') * 3).remainder(8), verified)
        # Inputs vary and rows reorder between steps. Each model sees its own
        # previously fitted probability, with the same semantic observations.
        a, b = eager.predict(features), graph.predict(features)
        eager.step(features, a, verified, accepted)
        stopped = torch.zeros_like(verified, dtype=torch.bool)
        assert graph.feedback(features, b, verified, 7 - accepted, stopped, verified) is None
        assert eager.steps == graph.steps
        for field in ('stats', 'slope', 'bias'):
            torch.testing.assert_close(getattr(graph, field), getattr(eager, field), rtol=0, atol=0)
        torch.testing.assert_close(graph.predict(features), eager.predict(features), rtol=0, atol=0)
    # Prefill/no-observation steps preserve cadence without replaying stale rows.
    for _ in range(100):
        eager.step()
        graph.step()
    for field in ('stats', 'slope', 'bias'):
        torch.testing.assert_close(getattr(graph, field), getattr(eager, field), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs require a GPU')
@torch.inference_mode()
def test_av_feedback_graph_matches_eager_and_owns_request_predictions():
    torch.manual_seed(2937)
    eager, graph = (AcceptanceEstimator(7, 'cuda') for _ in range(2))
    graph.capture_updates(16)
    assert set(graph._feedback_graphs) == {(batch, refit) for batch in range(1,17) for refit in (False, True)}
    for field in ('stats', 'slope', 'bias'):
        torch.testing.assert_close(getattr(graph, field), getattr(eager, field), rtol=0, atol=0)
    saved = {}
    for step in range(221):
        if step == 99:
            # The first refit is crossed by prefill; the second by feedback.
            eager.step()
            graph.step()
            assert eager.steps == graph.steps == 0
        batch = (1, 3, 7, 16, 5)[step % 5]
        features = torch.randn(batch, 7, device='cuda') * 2
        features[0, step % 7] = float('nan')
        following = torch.randn_like(features)
        verified = torch.arange(batch, device='cuda').remainder(8)
        accepted = torch.minimum((torch.arange(batch, device='cuda') * 3).remainder(8), verified)
        stopped = torch.arange(batch, device='cuda').remainder(3) == 0
        stop_pos = torch.arange(batch, device='cuda').remainder(4) - 1
        admitted = torch.where(stopped, torch.minimum(verified, stop_pos+1), verified)
        a, b = eager.predict(features), graph.predict(features)
        eager.step(features, a, admitted, accepted)
        result = graph.feedback(features, b, verified, 7-accepted, stopped, stop_pos, following)
        assert eager.steps == graph.steps
        for field in ('stats', 'slope', 'bias'):
            torch.testing.assert_close(getattr(graph, field), getattr(eager, field), rtol=0, atol=0)
        torch.testing.assert_close(result, eager.predict(following), rtol=0, atol=0)
        for previous, snapshot in saved.values():
            torch.testing.assert_close(previous, snapshot, rtol=0, atol=0)
        saved.setdefault(batch, (result, result.clone()))
