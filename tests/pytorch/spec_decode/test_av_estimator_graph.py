# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA graph statistics must match the eager AV estimator through refits."""
import pytest
import torch

from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator


def test_cpu_estimator_capture_is_a_noop():
    fit = AcceptanceEstimator(7, 'cpu')
    fit.capture_updates(16)
    assert not fit._update_graphs and fit.steps == 0 and not fit.stats.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs require a GPU')
@torch.inference_mode()
def test_av_estimator_graph_matches_eager_reordering_and_refits():
    torch.manual_seed(2931)
    eager, graph = (AcceptanceEstimator(7, 'cuda') for _ in range(2))
    graph.capture_updates(16)
    assert set(graph._update_graphs) == set(range(1, 17))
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
        graph.step(features, b, verified, accepted)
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
