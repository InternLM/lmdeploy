# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.mark.parametrize('vocab', [1, 127, 128, 129, 257, 8192, 154880])
def test_probability_scan_fixed_across_batch(vocab):
    from lmdeploy.pytorch.kernels.cuda.fixed_cumsum import fixed_probability_cumsum

    x = torch.rand(1, vocab, device='cuda', generator=torch.Generator(device='cuda').manual_seed(113))
    x /= x.sum(-1, keepdim=True)
    expected = fixed_probability_cumsum(x)
    # FP32 tree accuracy is distinct from zero-tolerance batch invariance.
    torch.testing.assert_close(expected, x.double().cumsum(-1).float(), rtol=2e-6, atol=2e-7)
    for batch in [2, 8, 32, 64]:
        actual = fixed_probability_cumsum(x.repeat(batch, 1))
        assert all(torch.equal(expected[0], actual[i]) for i in [0, batch // 2, batch - 1])


@pytest.mark.parametrize('vocab', [257, 154880])
def test_top_p_boundary_is_batch_invariant(monkeypatch, vocab):
    from lmdeploy.pytorch.backends.cuda import batch_invariant
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
    from lmdeploy.pytorch.kernels.cuda.fixed_cumsum import fixed_probability_cumsum

    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    x = torch.randn(1, vocab, device='cuda', generator=torch.Generator(device='cuda').manual_seed(23))
    scores = x.sort(dim=-1, descending=True, stable=True).values
    probs = scores.softmax(-1)
    boundary = fixed_probability_cumsum(probs)[0, vocab // 2] - probs[0, vocab // 2]
    for shift in [-1, 0, 1]:
        value = torch.nextafter(boundary, torch.tensor(float('inf') if shift > 0 else -float('inf'), device='cuda'))
        value = boundary if shift == 0 else value
        reference = FusedLogitsProcessor(SamplingInputs(batch_size=1, max_top_k=0, top_p=value[None])).get_probs(x)
        for batch in [2, 8, 64]:
            top_p = torch.ones(batch, device='cuda')
            top_p[batch - 1] = value
            actual = FusedLogitsProcessor(SamplingInputs(batch_size=batch, max_top_k=0, top_p=top_p)).get_probs(
                x.repeat(batch, 1)
            )
            assert all(torch.equal(a[0], b[-1]) for a, b in zip(reference, actual))


def test_fixed_scan_graph_dynamic_values():
    from lmdeploy.pytorch.kernels.cuda.fixed_cumsum import fixed_probability_cumsum

    x = torch.rand(2, 8192, device='cuda')
    for _ in range(3):
        fixed_probability_cumsum(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fixed_probability_cumsum(x)
    graph.replay()
    x.add_(0.01)
    graph.replay()
    assert torch.equal(captured, fixed_probability_cumsum(x))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('top_k', [1, 7, 127, 128, 129, 257, 154880])
def test_bounded_top_p_matches_full_scan(monkeypatch, dtype, top_k):
    from lmdeploy.pytorch.backends.cuda import batch_invariant
    from lmdeploy.pytorch.engine.logits_process import _filter_topp_sorted_
    from lmdeploy.pytorch.kernels.cuda.fixed_cumsum import fixed_probability_cumsum

    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    vocab = 154880
    x = torch.randn(8, vocab, device='cuda', dtype=dtype,
                    generator=torch.Generator(device='cuda').manual_seed(905))
    x = x.sort(dim=-1, descending=True, stable=True).values
    ks = torch.tensor([1, min(7, top_k), top_k, top_k, top_k, top_k, top_k, top_k], device='cuda')
    x.masked_fill_(torch.arange(vocab, device='cuda')[None] >= ks[:, None], -float('inf'))
    x[6].fill_(-float('inf'))
    x[7, 0] = float('nan')
    probs = x.softmax(-1, dtype=torch.float32)
    cdf = fixed_probability_cumsum(probs)
    boundary = cdf[2, min(top_k - 1, 3)] - probs[2, min(top_k - 1, 3)]
    topp = torch.tensor([0., 1., .9, .9, .9, .9, .9, .9], device='cuda')
    topp[2:5] = torch.stack([torch.nextafter(boundary, boundary.new_tensor(-float('inf'))), boundary,
                             torch.nextafter(boundary, boundary.new_tensor(float('inf')))])
    # Strided rows match bonus/selected sampling inputs; preserve the helper's full-width return contract.
    storage = torch.empty(16, vocab, device='cuda', dtype=dtype)
    actual = storage[::2]
    actual.copy_(x)
    result = _filter_topp_sorted_(actual, topp, max_top_k=top_k)
    expected = _filter_topp_sorted_(x.clone(), topp)
    assert result is actual and result.shape == expected.shape
    assert torch.equal(result.contiguous().view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(result.softmax(-1, dtype=torch.float32).view(torch.uint8),
                       expected.softmax(-1, dtype=torch.float32).view(torch.uint8))
    # Prefix scan retains the exact original tree, including partial 128-element tiles.
    prefix = fixed_probability_cumsum(probs[:, :top_k].contiguous())
    assert torch.equal(prefix.view(torch.uint8), cdf[:, :top_k].contiguous().view(torch.uint8))


def test_bounded_top_p_graph_and_mixed_batch(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs, _filter_topp_sorted_

    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    x = torch.randn(1, 154880, device='cuda', dtype=torch.bfloat16)
    reference = FusedLogitsProcessor(SamplingInputs(batch_size=1, max_top_k=129,
        top_k=torch.tensor([129], device='cuda'), top_p=torch.tensor([.9], device='cuda'))).get_probs(x)
    for batch in [2, 8, 32, 64]:
        top_k = torch.full((batch,), 7, device='cuda', dtype=torch.long)
        top_k[-1] = 129
        processor = FusedLogitsProcessor(SamplingInputs(batch_size=batch, max_top_k=129,
            top_k=top_k, top_p=torch.full((batch,), .9, device='cuda')))
        actual = processor.get_probs(x.repeat(batch, 1))
        assert all(torch.equal(a[0], b[-1]) for a, b in zip(reference, actual))
    scores = x.repeat(2, 1).sort(descending=True, stable=True).values
    scores[:, 129:] = -float('inf')
    topp = torch.full((2,), .9, device='cuda')
    for _ in range(3):
        _filter_topp_sorted_(scores.clone(), topp, max_top_k=129)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = _filter_topp_sorted_(scores.clone(), topp, max_top_k=129)
    graph.replay()
    topp.fill_(.7)
    graph.replay()
    assert torch.equal(output, _filter_topp_sorted_(scores.clone(), topp))
