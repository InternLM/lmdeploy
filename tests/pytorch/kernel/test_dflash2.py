# Copyright (c) OpenMMLab. All rights reserved.
"""Actual CUDA operator gates, distinct from CPU math fixtures."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl
from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector, DFlash2SelectorGraph, DFlashGroupedConv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.mark.parametrize('length', [2, 3, 8])
@pytest.mark.parametrize('window', [3, 17])
@torch.inference_mode()
def test_noncausal_paged_fa3_matches_mask_oracle(length, window):
    # Heterogeneous histories straddle a physical page boundary. Query slots
    # see future slots, but NOT a key at exactly distance W.
    torch.manual_seed(19)
    head_dim, heads, page = 128, 2, 64
    histories = [15, 65]
    lengths = torch.tensor([h + length for h in histories], device='cuda', dtype=torch.int32)
    offsets = torch.tensor([[1, 0], [2, 3]], device='cuda', dtype=torch.int32)
    q = torch.randn(2 * length, heads, head_dim, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(4, page, heads, head_dim, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    metadata = TritonAttentionMetadata(is_decoding=True, block_offsets=offsets,
                                      q_start_loc=torch.arange(2, device='cuda', dtype=torch.int32) * length,
                                      q_seqlens=torch.full((2,), length, device='cuda', dtype=torch.int32),
                                      kv_seqlens=lengths, max_q_seqlen=length, max_kv_seqlen=max(histories) + length,
                                      quant_policy=0)
    impl = FA3Impl(heads, head_dim, num_kv_heads=heads, causal=False, sliding_window=(window - 1, window - 1))
    expected = []
    for b, history in enumerate(histories):
        keys = k[offsets[b].long()].reshape(-1, heads, head_dim)[:history + length]
        values = v[offsets[b].long()].reshape(-1, heads, head_dim)[:history + length]
        queries = q.reshape(2, length, heads, head_dim)[b]
        qp = history + torch.arange(length, device='cuda')[:, None]
        kp = torch.arange(history + length, device='cuda')[None]
        mask = (kp - qp).abs() < window
        scores = torch.einsum('qhd,khd->hqk', queries.float(), keys.float()) / head_dim**0.5
        scores.masked_fill_(~mask, -torch.inf)
        expected.append(torch.einsum('hqk,khd->qhd', scores.softmax(-1), values.float()))
    expected = torch.cat(expected)
    # Decode uses the true FA3 paged path, not a mocked backend.
    actual = impl._forward_decoding(q, k, v, metadata, max_q_seqlen=length)
    torch.testing.assert_close(actual.reshape_as(expected).float(), expected, rtol=0.02, atol=0.015)


@pytest.mark.parametrize('top_k', [1, 4])
@torch.inference_mode()
def test_convolution_selector_graph_replay_changes_inputs(top_k):
    cfg = SimpleNamespace(hidden_size=32, vocab_size=11, dflash_config={'selector_rank': 8, 'selector_top_k': top_k})
    conv = DFlashGroupedConv(32, 2, 4, dtype=torch.bfloat16, device='cuda')
    selector = CandidateSelector(cfg, dtype=torch.bfloat16, device='cuda')
    for p in (*conv.parameters(), *selector.parameters()):
        p.normal_(std=0.1)
    x = torch.randn(3, 8, 32, device='cuda', dtype=torch.bfloat16)
    logits = torch.randn(3, 7, 11, device='cuda', dtype=torch.bfloat16)
    anchors = torch.tensor([0, 3, 5], device='cuda')
    temperatures = torch.ones(3, device='cuda')
    greedy = torch.ones(3, device='cuda', dtype=torch.bool)

    def run():
        y, kernel = conv.prepare(x)
        y = conv.finish(y * 0.5, kernel)
        return selector.select(y[:, 1:], logits, anchors, temperatures, greedy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        x.normal_()
        anchors.add_(1).remainder_(11)
        graph.replay()
        eager = run()
        for actual, reference in zip(captured, eager):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    selector_graph = DFlash2SelectorGraph(selector, 4, 7, 32, 11, torch.bfloat16, torch.bfloat16, 'cuda')
    selector_graph.capture()
    retained = None
    for batch in (3, 1, 2, 3):
        logits.normal_()
        actual = selector_graph.replay(x[:batch, 1:], logits[:batch], anchors[:batch],
                                       temperatures[:batch], greedy[:batch])
        reference = selector.select(x[:batch, 1:], logits[:batch], anchors[:batch],
                                    temperatures[:batch], greedy[:batch])
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        if retained is not None:
            torch.testing.assert_close(retained[0], retained[1], rtol=0, atol=0)
        retained = actual[0], actual[0].clone()
        anchors.add_(2).remainder_(11)
    greedy[1:] = False
    seeds = torch.tensor([17, 31, 47], device='cuda')
    offsets = torch.tensor([7, 13, 19], device='cuda')
    sampled = selector_graph.replay(x[:, 1:], logits, anchors, temperatures, greedy, seeds, offsets)
    reference = selector.select(x[:, 1:], logits, anchors, temperatures, greedy, seeds, offsets)
    for actual, expected in zip(sampled, reference):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(sampled[2].sum(-1), torch.ones(3, 7, device='cuda'))
    assert (sampled[2] * (sampled[1] == sampled[0][:, :, None])).sum(-1).min() > 0


@torch.inference_mode()
def test_conditional_dense_q_recovers_target_joint_100k():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    torch.manual_seed(52)
    n, vocab = 100000, 5
    p0 = torch.tensor([.05, .15, .4, .4, 0.0], device='cuda')
    p1 = torch.tensor([[.1, .2, .3, .4, 0], [.5, .1, .2, .2, 0],
                       [.2, .6, .1, .1, 0], [.4, .3, .2, .1, 0], [.25, .25, .25, .25, 0]], device='cuda')
    q0 = torch.tensor([.8, 0., .2, 0., 0.], device='cuda')
    q1 = torch.tensor([[0., .8, .2, 0., 0.], [.1, 0., 0., .9, 0.],
                       [0., 0., .3, .2, .5], [.1, .9, 0., 0., 0.], [.5, 0., .5, 0., 0.]], device='cuda')
    draft0 = torch.multinomial(q0.expand(n, -1), 1).squeeze(1)
    draft1 = torch.multinomial(q1[draft0], 1).squeeze(1)
    draft = torch.stack([draft0, draft1], 1)
    q = torch.stack([q0.expand(n, -1), q1[draft0]], 1).contiguous()
    p = torch.stack([p0.expand(n, -1), p1[draft0], p0.expand(n, -1)], 1)
    sampling = SamplingInputs(batch_size=n, max_top_k=0, random_seeds=torch.arange(n, device='cuda'),
                              random_offsets=torch.zeros(n, device='cuda', dtype=torch.long))
    out, rejected, _ = RejectionSampler('cuda')(p.log(), draft, _expand_sampling_inputs(sampling, 3), draft_probs=q)
    # If the first proposal is rejected, continue with one serial target draw.
    second_serial = torch.multinomial(p1[out[:, 0]], 1).squeeze(1)
    second = torch.where(rejected == 2, second_serial, out[:, 1])
    counts = torch.bincount(out[:, 0] * vocab + second, minlength=vocab * vocab).reshape(vocab, vocab)
    expected = p0[:, None] * p1
    frequency = counts.float() / n
    tolerance = 5 * (expected * (1 - expected) / n).sqrt() + 1 / n
    assert ((frequency - expected).abs() <= tolerance).all(), (frequency, expected)
    assert (counts[expected == 0] == 0).all()
    assert set(rejected.cpu().tolist()) == {0, 1, 2}
    # Exact enumeration of acceptance plus residual recovery for every predecessor.
    for target, proposal in [(p0, q0), *zip(p1, q1)]:
        accepted_mass = torch.minimum(target, proposal)
        residual = (target - proposal).clamp_min(0)
        recovered = accepted_mass + (1 - accepted_mass.sum()) * residual / residual.sum()
        torch.testing.assert_close(recovered, target, rtol=1e-5, atol=1e-6)
