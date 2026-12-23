# Copyright (c) OpenMMLab. All rights reserved.
"""Replay a single packed target block with fresh admissions and poisoned
padding."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.compact_state import SSMStateMetadata
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.spec_decode.packed_verification import PackedState, VerificationLayout, allocate_prefixes
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA replay requires a GPU')


@torch.inference_mode()
def test_cuda_packed_recurrent_and_raw_kpool_replay():
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl
    from lmdeploy.pytorch.kernels.cuda.kpool import update_raw_kpool

    torch.manual_seed(173)
    batch, width, heads, physical = 4, 8, 8, 20
    channels = heads * 128 * 3
    dtype = torch.bfloat16

    def random(*shape):
        return torch.randn(*shape, device='cuda', dtype=dtype) / 8

    def ids(*values):
        return torch.tensor(values, device='cuda', dtype=torch.long)

    q = ids(8, 6, 4, 0)
    kv = ids(*([0] * physical))
    slots = ids(1, 2, 3, -1)
    outputs = (4 + torch.arange(batch*width, device='cuda')).view(batch, width)
    bank = SSMStateMetadata(outputs, slots, outputs)
    state = torch.randn(4 + batch*width, heads, 128, 128, device='cuda') / 16
    conv = random(4 + batch*width, channels, 3)
    initial = (conv.clone(), state.clone())
    key, score = (random(physical, 128) for _ in range(2))
    raw = [random(5, width+3, 128) for _ in range(2)]
    raw_initial = [t.clone() for t in raw]
    x = [random(1, physical, size) for size in (channels, heads*128, heads)]
    weight = random(channels, 4)
    a_log, bias = torch.zeros(heads, device='cuda'), torch.randn(heads * 128, device='cuda')
    impl = CudaKdaImpl(indexed_state=True)
    table = torch.zeros((physical, 2), device='cuda', dtype=torch.int32)
    attention = SimpleNamespace(kv_seqlens=kv, block_offsets=table)

    def step(projections, ids_meta, conv, state):
        metadata = SimpleNamespace(ssm_state_meta=ids_meta, is_decoding=True)
        return impl.forward(*projections, weight, None, a_log, bias, conv, state, metadata, heads, 128, -5.)

    def forward():
        pack, active = PackedState.build(physical, q, attention, bank)
        projections = [t.index_select(1, pack.expand) for t in x]
        out = step(projections, active, conv, state)
        k, s, lengths, ends, offsets, _ = pack.kpool_inputs(key, score)
        update_raw_kpool(k, s, *raw, slots, lengths, ends, offsets, 4)
        return out.index_select(1, pack.compact)

    def prepare(lengths):
        q.copy_(ids(*lengths))
        history = (63, 130, 5, 0)
        logical = sum(lengths)
        kv[:logical].copy_(ids(*(h + j + 1 for h, n in zip(history, lengths) for j in range(n))))
        kv[logical:].zero_()
        for t in x:
            t.normal_(std=.15)
            t[:, logical:] = torch.nan
        for t, old in zip([conv, state, *raw], [*initial, *raw_initial]):
            t.copy_(old)
        return logical

    prepare([8, 6, 4, 0])
    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        captured = forward()
    for lengths in ([8, 6, 4, 0], [1, 8, 7, 0], [1, 1, 1, 0], [8, 8, 4, 0], [2, 3, 8, 0]):
        logical = prepare(lengths)
        graph.replay()
        ref_conv, ref_state = (t.clone() for t in initial)
        expected = []
        ref_raw = [t.clone() for t in raw_initial]
        offset = 0
        for i, length in enumerate(lengths):
            if not length:
                continue
            span = slice(offset, offset+length)
            row_ids = SSMStateMetadata(outputs[i:i+1], slots[i:i+1], outputs[i:i+1, :length])
            row = step([v[:, span] for v in x], row_ids, ref_conv, ref_state)
            expected.append(row)
            update_raw_kpool(key[span], score[span], *ref_raw, slots[i:i+1], q[i:i+1],
                             kv[offset+length-1:offset+length], ids(0), 4)
            offset += length
        torch.testing.assert_close(captured[:, :logical], torch.cat(expected, 1), rtol=0, atol=0)
        for value, ref in zip([conv, state, *raw], [ref_conv, ref_state, *ref_raw]):
            torch.testing.assert_close(value, ref, rtol=0, atol=0)
        print('CUDA graph replay', lengths, 'logical', logical, 'physical', physical, 'replays', 1)


@torch.inference_mode()
def test_cuda_packed_greedy_sampler():
    verified = torch.tensor([7, 5, 3, 0], device='cuda')
    layout = VerificationLayout.build(verified, 8, 19)
    ids = torch.arange(1, 33, device='cuda').view(4, 8)
    drafts = ids[:, :-1].clone()
    drafts[1, 0] = 0
    drafts[2, 1] = 0
    logits = torch.nn.functional.one_hot(ids.flatten()[layout.flat_indices], 33).float()
    result = RejectionSampler('cuda')(logits, drafts, SimpleNamespace(max_top_k=1), layout=layout)
    output, rejected, last = result
    assert rejected.tolist() == [0, 7, 6, 7]
    assert last.tolist() == [8, 9, 18, 25]
    assert output.ge(0).sum(-1).tolist() == [8, 1, 2, 1]
    assert output[output >= 0].tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 25]
    probs = torch.tensor([[1.]*7, [1.]*5 + [.1]*2, [1.]*3 + [.01]*4], device='cuda')
    caps = torch.full((3,), 7, device='cuda', dtype=torch.long)
    assert allocate_prefixes(probs, caps, 15).tolist() == [7, 5, 3]


@pytest.mark.parametrize('mixed', [False, True])
@torch.inference_mode()
def test_cuda_packed_random_sampler_matches_dense(mixed):
    torch.manual_seed(482)
    lengths = torch.arange(8, device='cuda')
    layout = VerificationLayout.build(lengths, 8, 36)
    sampler = RejectionSampler('cuda')
    top_k = torch.where(lengths % 2 == 0, 1, 0) if mixed else None
    request = SamplingInputs(batch_size=8, max_top_k=0, has_greedy=mixed, top_k=top_k,
                             random_seeds=lengths + 71, random_offsets=lengths * 19)
    dense = _expand_sampling_inputs(request, 8)
    dense.random_offsets = dense.random_offsets.clone()
    dense.random_offsets[7::8] = request.random_offsets + lengths
    bonus_policy = replace(request, random_offsets=request.random_offsets + lengths)
    packed = _expand_sampling_inputs(request, 8, layout)
    for iteration in range(8):
        drafts = torch.randint(128, (8, 7), device='cuda')
        q = torch.nn.functional.one_hot(drafts, 128).float()
        logits = torch.randn(8, 8, 128, device='cuda')
        logits[:, :iteration] = q[:, :iteration].log()
        real = logits.flatten(0, 1).index_select(0, layout.flat_indices)
        result = sampler(real[layout.restore], drafts, dense, q)
        bonus = FusedLogitsProcessor(bonus_policy).sampling(logits[torch.arange(8, device='cuda'), lengths])
        expected = sampler._truncate(result, lengths, bonus)
        actual = sampler.forward_packed(real, drafts, packed, q, layout=layout, request_inputs=request)
        torch.testing.assert_close(actual, expected)
