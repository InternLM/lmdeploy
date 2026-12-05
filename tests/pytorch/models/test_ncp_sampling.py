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
    [(1, [17, 66], [66]), (8, [3, 17], [17, 3, 17, 3, 17, 3, 17, 17])],
)
def test_seeded_ncp_top_p_boundary(batch, kept, expected):
    """Pinned outputs from vLLM-NCP df58d359 on H200, including a tie at the
    cutoff."""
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
