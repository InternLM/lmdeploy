import pytest
import torch

from lmdeploy.pytorch.kernels.cuda.rejection_sampling import scatter_draft_probs


@pytest.mark.parametrize('batch', [1, 2, 8, 64])
@pytest.mark.parametrize('spec', [0, 1, 5])
@pytest.mark.parametrize('vocab', [257, 154880])
def test_scatter_draft_probs(batch, spec, vocab):
    rows = batch * (spec + 1)
    ids = torch.randperm(vocab, device='cuda').repeat(rows, 1)
    probs = torch.zeros((rows, vocab), device='cuda')
    # Include sparse and dense rows, exact zeros, and different bonus values.
    probs[:, :129] = torch.rand((rows, 129), device='cuda')
    probs[::2] = torch.rand((len(probs[::2]), vocab), device='cuda')
    reference = torch.zeros_like(probs).scatter_(1, ids, probs)
    reference = reference.view(batch, spec + 1, vocab)[:, :-1].contiguous()
    actual = scatter_draft_probs(probs, ids, spec + 1)
    assert actual.is_contiguous()
    assert torch.equal(actual, reference)


def test_scatter_draft_probs_dynamic_graph():
    probs = torch.rand((12, 257), device='cuda')
    ids = torch.randperm(257, device='cuda').repeat(12, 1)
    for _ in range(3):
        scatter_draft_probs(probs, ids, 6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = scatter_draft_probs(probs, ids, 6)
    for sparse in [True, False]:
        probs.copy_(torch.rand_like(probs))
        if sparse:
            probs[:, 7:] = 0
        ids.copy_(ids.roll(11, 1))
        graph.replay()
        expected = torch.zeros_like(probs).scatter_(1, ids, probs).view(2, 6, 257)[:, :-1]
        assert torch.equal(out, expected)
