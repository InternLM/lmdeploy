# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.models.ncp.sampling import NCPLogitsProcessor


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason='NCP sampling requires CUDA')
@pytest.mark.parametrize(
    ('batch', 'kept', 'expected'),
    [(1, [17, 66], [66]), (8, [3, 17], [3, 3, 3, 17, 17, 3, 3, 3])],
)
def test_seeded_ncp_top_p_boundary(batch, kept, expected):
    """Keep LMDeploy's top-p tie handling and use V2 draws on the kept IDs."""
    from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p
    device = 'cuda'
    scores = torch.full((batch, 256), -20, dtype=torch.bfloat16, device=device)
    scores[:, [3, 17, 66, 110, 182]] = scores.new_tensor(
        [32., 32., 32., 30., 29.])
    rows = torch.arange(batch, device=device)
    inputs = SamplingInputs(temperature=torch.full((batch, ),
                                                   0.6,
                                                   device=device),
                            random_seeds=42 + rows + (rows % 2) * (1 << 32),
                            random_offsets=torch.full_like(rows, 513),
                            max_top_k=0,
                            top_p=torch.full((batch, ), 0.6, device=device),
                            logits_processors=[None] * batch,
                            max_num_logprobs=-1)
    proc = NCPLogitsProcessor(inputs)
    processed, _ = asyncio.run(proc(scores))
    assert processed.dtype == torch.float32
    assert processed[0, 3].item() == pytest.approx(53.33333206)
    mask = filter_top_k_top_p(processed.clone(), None, inputs.top_p).isfinite()
    assert mask[0].nonzero().flatten().tolist() == kept
    assert proc.sampling(processed).tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
def test_gumbel_uses_request_seed_position_and_token_id():
    """Check V2 draws with high seed bits and a partial tile."""
    from lmdeploy.pytorch.kernels.cuda.ncp.sampling import sample_gumbel

    seeds = torch.tensor([0, 42, 42 + 2**32, 2**63 - 1, -1, -2**63, 42], device='cuda')
    lengths = torch.tensor([1, 513, 513, 65536, 65536, 65537, 514], device='cuda')
    expected = torch.tensor([887, 3712, 80, 797, 699, 1264, 2306], device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        logits = torch.zeros((len(seeds), 4099), device='cuda')
        assert torch.equal(sample_gumbel(logits, seeds, lengths), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = sample_gumbel(logits, seeds, lengths)
        seeds.copy_(seeds.flip(0))
        lengths.copy_(lengths.flip(0))
        graph.replay()
        assert torch.equal(result, expected.flip(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
def test_raw_logprobs_independent_of_batch_sampling():
    row = torch.tensor([1., -1., 2., 3., -2., 4.], dtype=torch.bfloat16, device='cuda')
    scores = torch.stack([row, row.flip(0)])
    mixed_tokens = []
    for ks, raw, seeds in [([1, 1], scores, [15, 19]), ([1, 3], scores, [15, 19]), ([3, 1], scores.flip(0), [19, 15])]:
        top_k = torch.tensor(ks, device='cuda')
        inputs = SamplingInputs(top_k=top_k, max_top_k=max(ks), has_greedy=True,
                                random_seeds=torch.tensor(seeds, device='cuda'),
                                random_offsets=torch.zeros_like(top_k),
                                logits_processors=[None, None], max_num_logprobs=1)
        proc = NCPLogitsProcessor(inputs, logprobs_mode='raw_logprobs')
        processed, logprobs = asyncio.run(proc(raw.clone()))
        ids = proc.sampling(processed)
        values, indices = proc.compute_logprobs(logprobs, ids)
        expected = raw.float().log_softmax(-1).gather(-1, indices.long())
        torch.testing.assert_close(values, expected, atol=0, rtol=0)
        assert ids[ks.index(1)].item() == 5
        if 3 in ks:
            mixed_tokens.append(ids[ks.index(3)].item())
    assert mixed_tokens[0] == mixed_tokens[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
def test_sampling_tables_require_warmup(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.ncp import topk_topp

    logits = torch.randn(8, 1024, device='cuda', dtype=torch.float32)
    top_k = torch.full((8, ), 16, device='cuda', dtype=torch.int32)
    monkeypatch.setattr(topk_topp, '_TRITON_TABLE_CACHE', {})
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    with pytest.raises(RuntimeError, match='before CUDA graph capture'):
        topk_topp.apply_top_k_top_p_triton(logits, top_k, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
def test_sampling_graph_survives_other_agent_cache_release():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.kernels.cuda.ncp.topk_topp import apply_top_k_top_p_triton

    other = object.__new__(BaseModelAgent)
    other.shutdown_kv_connector = lambda: None
    other.reset_graph_runner = lambda: None
    other.spec_agent = SimpleNamespace(cache_engine=None)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        logits = torch.randn(16, 32768, device='cuda', dtype=torch.float32)
        top_k = torch.full((16, ), 16, device='cuda', dtype=torch.int32)
        next_logits = torch.randn_like(logits)
        expected = apply_top_k_top_p_triton(next_logits.clone(), top_k, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = apply_top_k_top_p_triton(logits.clone(), top_k, None)
        graph.replay()
        stream.synchronize()
        other._release_runtime_caches()

        # Reuse any freed storage on the capture stream before replaying with fresh logits.
        sentinels = [torch.full_like(logits, 1234.) for _ in range(8)]
        logits.copy_(next_logits)
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert all(torch.all(tensor == 1234.) for tensor in sentinels)


def test_ncp_logits_processor_dispatches_via_backend_on_cpu(monkeypatch):
    from lmdeploy.pytorch.backends.ncp_sampling import (
        NCPSamplingBuildSpec,
        NCPSamplingImpl,
        filter_top_k_top_p_sort,
    )
    from lmdeploy.pytorch.models.ncp import sampling as ncp_sampling

    calls = []

    class FakeSampler(NCPSamplingImpl):
        def apply_temperature(self, scores, temperature):
            calls.append('temp')
            return scores / temperature[:, None]

        def filter_top_k_top_p(self, scores, k, p):
            calls.append('filter')
            return filter_top_k_top_p_sort(scores, k, p)

        def sample_gumbel(self, scores, seeds, offsets):
            calls.append('gumbel')
            return scores.argmax(-1)

    class FakeBackend:
        @staticmethod
        def build_op(spec):
            assert isinstance(spec, NCPSamplingBuildSpec)
            return FakeSampler()

    ncp_sampling._sampler_for_backend.cache_clear()
    monkeypatch.setattr(ncp_sampling, 'get_backend', lambda: FakeBackend)
    try:
        inputs = SamplingInputs(
            temperature=torch.tensor([0.5]),
            top_k=torch.tensor([2]),
            top_p=torch.tensor([0.9]),
            max_top_k=2,
            random_seeds=torch.tensor([7]),
            random_offsets=torch.tensor([1]),
            logits_processors=[None],
            max_num_logprobs=-1,
        )
        proc = NCPLogitsProcessor(inputs)
        scores = torch.tensor([[1.0, 3.0, 2.0, -5.0]], dtype=torch.bfloat16)
        processed, _ = asyncio.run(proc(scores))
        assert proc.sampling(processed).tolist() == [1]
        assert calls == ['temp', 'filter', 'gumbel']
    finally:
        ncp_sampling._sampler_for_backend.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
def test_large_vocab_ncp_sampling_replay():
    """Check both outlier paths and a cross-tile top-k tie."""
    from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p, sample_gumbel

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        block = 8192
        vocab = 8 * block + 3
        scores = torch.full((8, vocab + 5), 0.25, device='cuda')[:, :vocab]
        # The first tile has a large variance on even rows. Its initial
        # cutoff is too high, but every tile still has a finite maximum.
        scores[::2, :block:2] = -8.
        scores[::2, 1:block:2] = 8.
        cols = torch.tensor([block + 7, 2 * block + 17, 3 * block, 7 * block, vocab - 1], device='cuda')
        scores[:, cols] = scores.new_tensor([10., 11., 12., 13., 14.])
        # Top-k alone must break the tie in vocabulary order.
        scores[0, cols[1:4]] = 12.
        scores[1, cols[1:4]] = 12.
        k = torch.tensor([3, 3, 4, 4, 3, 3, 5, 5], device='cuda')
        p = scores.new_tensor([1., 1., .8, .8, .93, .93, .95, .95])
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[:2, cols[[1, 2, 4]]] = True
        mask[2:4, cols[-2:]] = True
        mask[4:, cols[-3:]] = True

        def run():
            return filter_top_k_top_p(scores, k, p)

        initial = scores.clone()
        torch.testing.assert_close(run(), initial.masked_fill(~mask, -torch.inf), rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run()
        # Swap broad and narrow distributions within each pair on replay.
        for updated in (initial.view(4, 2, -1).flip(1).view_as(initial), initial):
            scores.copy_(updated)
            graph.replay()
            torch.testing.assert_close(result, updated.masked_fill(~mask, -torch.inf), rtol=0, atol=0)
        assert result.data_ptr() == scores.data_ptr()

        # Every row has zero or one possible draw. Include the final partial tile.
        scores.fill_(-torch.inf)
        scores[1:, -1] = 2.
        selected = sample_gumbel(scores, k, torch.ones_like(k))
        assert selected.tolist() == [0] + [vocab - 1] * 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NCP sampling requires CUDA')
@pytest.mark.parametrize('batch,vocab', [(2, 8192), (7, 65539)])
def test_small_batch_top_p_scan_replay(batch, vocab):
    """Check PyTorch top-p cutoffs at ties and exact CDF boundaries."""
    from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        generator = torch.Generator(device='cuda').manual_seed(372)
        scores = torch.randn((batch, vocab + 3), generator=generator, device='cuda')[:, :vocab]
        k = torch.tensor([19, vocab, 1, 128, 2049, 200, 511], device='cuda')[:batch]
        p = torch.empty((batch, 2), device='cuda')[:, 1].fill_(.95)

        def run():
            return filter_top_k_top_p(scores, k, p)

        original = scores.clone()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
        # Tie the top-k threshold across tiles and keep one unbounded row.
        for x in (original, original.round(), original.bfloat16().float()):
            ordered, ids = x.sort(dim=-1)
            threshold = ordered.gather(1, vocab - k[:, None])
            ordered.masked_fill_(ordered < threshold, -torch.inf)
            cdf = ordered.softmax(-1).cumsum(-1)
            boundary = (1. - cdf[:, -3]).clamp(0., 1.)
            for cutoff in (boundary, torch.nextafter(boundary, torch.ones_like(boundary))):
                p.copy_(cutoff)
                mask = cdf <= (1. - p[:, None])
                mask[:, -1] = False
                expected = torch.empty_like(x).scatter_(1, ids, ordered.masked_fill(mask, -torch.inf))
                scores.copy_(x)
                torch.testing.assert_close(run(), expected, rtol=0, atol=0)
                scores.copy_(x)
                graph.replay()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
