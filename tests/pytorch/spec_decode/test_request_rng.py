# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.strategies.ar.step_inputs import step_sampling_delta


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_rejection_rng_survives_rebatching_and_unrelated_sampling(device):
    if device == 'cuda':
        if not torch.cuda.is_available():
            pytest.skip('requires CUDA')
        from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl
        sampler = CudaRejectionSamplingImpl()
    else:
        sampler = DefaultRejectionSamplingImpl()
    torch.manual_seed(7)
    logits = torch.randn(16, 5, 127, device=device)
    drafts = torch.randint(127, (16, 5), device=device)
    bonus = torch.arange(16, device=device)
    seeds = torch.arange(16, device=device) * 100003 + 42
    offsets = torch.arange(16, device=device) + 32769

    def sample(rows):
        return sampler.forward(logits[rows], drafts[rows], bonus[rows], is_greedy=None,
                               random_seeds=seeds[rows], random_offsets=offsets[rows])

    expected = sample(slice(None))
    torch.rand(4096, device=device)
    order = torch.arange(15, -1, -1, device=device)
    for actual, wanted in zip(sample(order), expected):
        torch.testing.assert_close(actual, wanted[order], rtol=0, atol=0)
    for actual, wanted in zip(sample(slice(4, 5)), expected):
        torch.testing.assert_close(actual, wanted[4:5], rtol=0, atol=0)


def test_request_rng_preserves_target_distribution():
    sampler = DefaultRejectionSamplingImpl()
    n = 12000
    probabilities = torch.tensor([0.2, 0.3, 0.5])
    output, _, _ = sampler.forward(probabilities.log().expand(n, 1, 3).contiguous(),
                                   torch.zeros(n, 1, dtype=torch.long), torch.zeros(n, dtype=torch.long),
                                   is_greedy=None, random_seeds=torch.arange(n),
                                   random_offsets=torch.full((n,), 65))
    observed = output[:, 0].bincount(minlength=3).float() / n
    torch.testing.assert_close(observed, probabilities, atol=0.015, rtol=0)


def test_sampling_progress_counts_accepted_outputs_not_verification_steps():
    delta = SamplingInputsDelta(num_ignore_eos=torch.tensor([5, 5]),
                                random_offsets=torch.tensor([65, 65]))
    step_sampling_delta(delta, torch.tensor([10, 11]), random_offset_step=torch.tensor([6, 2]))
    assert delta.random_offsets.tolist() == [71, 67]
    assert delta.num_ignore_eos.tolist() == [-1, 3]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('transition', ['merge_prefill', 'step_decode'])
def test_spec_history_contains_only_committed_tokens_after_merge_and_reindex(device, transition):
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs, _apply_custom_logits_processors
    from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
    from lmdeploy.pytorch.strategies.ar.sampling import _gather_all_ids
    from lmdeploy.pytorch.strategies.ar.step_inputs import merge_sampling_delta, reindex_sampling_delta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
        ARSpecExtraInputs,
        ARSpecExtraOutputs,
        ARSpecStoppingCriteria,
    )
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    if device == 'cuda':
        if not torch.cuda.is_available():
            pytest.skip('requires CUDA')
        from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl
        sampler = CudaRejectionSamplingImpl()
    else:
        sampler = DefaultRejectionSamplingImpl()
    drafts = torch.tensor([[0, 2]] * 3, device=device)
    output_ids, rejected, last = sampler.forward_greedy(
        torch.tensor([[9, 2, 9], [0, 9, 9], [0, 2, 9]], device=device), drafts)
    assert rejected.tolist() == [2, 1, 0]
    seen = []

    def processor(history, scores):
        seen.append(history.tolist())
        # Extra padding would change the selected token, not just the observed history.
        scores[history.numel()] = 100
        return scores

    histories = [[1, 2], [3], [4, 0, 5]]
    seqs = [SimpleNamespace(num_valid_ids=len(ids), valid_ids=np.array(ids)) for ids in histories]
    sampling = SamplingInputs(logits_processors=[[processor]] * 3,
                              num_ignore_eos=torch.full((3,), 5), random_offsets=torch.full((3,), 10))
    sampling.history_lengths = torch.zeros(3, dtype=torch.long)
    sampling.all_ids = _gather_all_ids(seqs, sampling)
    sampling = sampling.to_device(device)
    inputs = ModelInputs(input_ids=torch.zeros((1, 9), dtype=torch.long, device=device),
                         seq_length=torch.full((3,), 3, device=device),
                         history_lengths=torch.tensor([2, 1, 3], device=device),
                         block_offsets=torch.zeros((3, 2), dtype=torch.long, device=device),
                         is_decoding=True, num_ignored_history=torch.zeros(3, dtype=torch.long, device=device),
                         max_q_seqlen=3, max_kv_seqlen=6, sum_kv_seqlen=15)
    extra = ARSpecExtraInputs(output_token_ids=output_ids, num_rejected_tokens=rejected,
                              output_draft_token_ids=drafts)
    stopping = ARSpecStoppingCriteria(num_appendable_ids=torch.full((3,), 20, device=device))
    steps = ARSpecStepInputs(_num_spec_tokens=2)
    getattr(steps, transition)(inputs, extra, stopping, sampling.get_delta(), last, None,
                              ARSpecExtraOutputs(draft_token_ids=drafts))
    sampling.update_delta(steps.sampling_delta)
    scores = _apply_custom_logits_processors(sampling.logits_processors, sampling.all_ids,
                                             torch.zeros((3, 16), device=device))
    expected = [[1, 2, 9], [3, 0, 9], [4, 0, 5, 0, 2, 9]]
    assert seen == expected
    assert scores.argmax(-1).tolist() == [3, 3, 6]
    assert sampling.random_offsets.tolist() == [11, 12, 13]
    assert sampling.num_ignore_eos.tolist() == [4, 3, 2]

    other = SamplingInputsDelta(num_ignore_eos=torch.tensor([0], device=device),
                                random_offsets=torch.tensor([0], device=device),
                                history_start=torch.zeros(1, dtype=torch.long, device=device))
    merged = merge_sampling_delta(steps.sampling_delta, other)
    indices = torch.tensor([3, 2, 0], device=device)
    delta = ModelInputsDelta(indices=indices, indice_cpu=np.array([3, 2, 0]),
                             block_offsets=inputs.block_offsets, max_q_seqlen=3,
                             max_kv_seqlen=6, sum_kv_seqlen=15)
    reordered = reindex_sampling_delta(merged, delta)
    seen.clear()
    # The worker delta carries only missing outputs; full history comes from the scheduler snapshot.
    fresh = SamplingInputs(all_ids=torch.tensor([[-1, 0, 6], [4, 0, 5], [-1, 1, 2]], device=device),
                           history_lengths=torch.zeros(3, dtype=torch.long, device=device))
    fresh.update_delta(reordered)
    scores = _apply_custom_logits_processors([[processor]] * 3, fresh.all_ids,
                                             torch.zeros((3, 16), device=device))
    assert seen == [[0, 6], expected[2], expected[0]]
    assert scores.argmax(-1).tolist() == [2, 6, 3]
