# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.mark.parametrize('spec', [0, 1, 5])
@pytest.mark.parametrize('vocab', [1, 17, 257])
def test_request_noise_matches_integer_reference(spec, vocab):
    from lmdeploy.pytorch.backends.rejection_sampling import reference_rejection_noise
    from lmdeploy.pytorch.kernels.cuda.sampling_rng import rejection_noise
    seeds = torch.tensor([0, 1, 7, 7 + 2**32], device='cuda')
    positions = torch.tensor([0, 4096, 2**32 + 7, 2**32 + 7], device='cuda')
    uniform, inv_q = rejection_noise(seeds, positions, spec, vocab)
    expected_u, expected_q = reference_rejection_noise(seeds.cpu(), positions.cpu(), spec, vocab)
    assert torch.equal(uniform.cpu(), expected_u)
    assert torch.equal(inv_q.cpu(), expected_q)
    assert torch.equal(uniform[2], uniform[3]) and torch.equal(inv_q[2], inv_q[3])
    assert torch.isfinite(inv_q).all() and (inv_q > 0).all()
    if spec:
        assert (uniform > 0).all() and (uniform <= 1).all()


def test_request_noise_graph_identity_is_dynamic():
    from lmdeploy.pytorch.kernels.cuda.sampling_rng import rejection_noise
    seeds = torch.tensor([111, 222], device='cuda')
    positions = torch.tensor([4096, 8192], device='cuda')
    for _ in range(3):
        rejection_noise(seeds, positions, 5, 257)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = rejection_noise(seeds, positions, 5, 257)
    graph.replay()
    old = [x.clone() for x in captured]
    graph.replay()
    assert all(torch.equal(x, y) for x, y in zip(captured, old))
    seeds.add_(9)
    positions.add_(3)
    graph.replay()
    eager = rejection_noise(seeds, positions, 5, 257)
    assert all(torch.equal(x, y) for x, y in zip(captured, eager))
