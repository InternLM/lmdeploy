# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputs, SamplingInputsDelta, _process_repetition_penalty_
from lmdeploy.pytorch.messages import SamplingParam, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy, _gather_generated_ids
from lmdeploy.pytorch.strategies.ar.sequence import SchedulerSequenceDefault
from lmdeploy.pytorch.strategies.ar.step_inputs import merge_sampling_delta, step_sampling_delta


def delta(ids):
    count = ids.size(0)
    return SamplingInputsDelta(torch.zeros(count, dtype=torch.long), torch.ones(count, dtype=torch.long), ids)


@pytest.mark.parametrize('empty_first', [True, False])
def test_finished_long_requests_do_not_pad_new_request_history(empty_first):
    # Reindex removes every old request but retains the tensor's history width.
    finished = delta(torch.zeros((0, 5120), dtype=torch.long))
    fresh = delta(torch.arange(4097)[None])
    left, right = (finished, fresh) if empty_first else (fresh, finished)
    merged = merge_sampling_delta(left, right, 0)
    assert torch.equal(merged.all_ids, fresh.all_ids)
    advanced = step_sampling_delta(merged, torch.tensor([220]))
    assert advanced.all_ids.tolist() == [list(range(4097)) + [220]]


def test_merged_histories_use_same_left_padding_as_scheduler():
    old = delta(torch.tensor([[11, 12, 13]]))
    fresh = delta(torch.tensor([[21, 22]]))
    merged = merge_sampling_delta(old, fresh, -1)
    assert merged.all_ids.tolist() == [[11, 12, 13], [-1, 21, 22]]
    advanced = step_sampling_delta(merged, torch.tensor([14, 23]))
    assert advanced.all_ids.tolist() == [[11, 12, 13, 14], [-1, 21, 22, 23]]


def _sequence(index, penalty, generated):
    seq = SchedulerSequenceDefault(index, SimpleNamespace(session_id=index, seq_meta=SequenceMeta(block_size=64)),
                                   sampling_param=SamplingParam(repetition_penalty=penalty))
    seq.update_token_ids([91, 92])
    seq.update_token_ids(generated, mode=UpdateTokenMode.PREFILL)
    return seq


def test_repetition_penalty_preserves_membership_and_original_padding():
    # The longest history now has the fewest distinct tokens. It must not
    # acquire a penalty for the pad token when the other rows are packed.
    full = _sequence(1, 1.05, [1, 2] * 1024)
    short = _sequence(2, 0.8, [3, 4, 5, 6] * 256)
    empty = _sequence(3, 1.1, [])
    fresh = _sequence(4, 1.0, [6, 7])
    full.update_token_ids([8], mode=UpdateTokenMode.DECODE)
    full.set_step(512)
    seqs = [short, empty, fresh, full]
    penalty = torch.tensor([s.sampling_param.repetition_penalty for s in seqs])
    compact = _gather_generated_ids(0, seqs, SamplingInputs(repetition_penalty=penalty))
    assert compact.shape == (4, 5)
    assert set(compact[-1]) == {1, 2, 8}
    assert set(compact[0]) == {0, 3, 4, 5, 6}
    reference = np.zeros((4, 2049), dtype=np.int64)
    for i, seq in enumerate(seqs):
        if seq.num_new_tokens:
            reference[i, -seq.num_new_tokens:] = seq.generated_ids
    scores = torch.arange(-20, 20, dtype=torch.float32).reshape(4, 10)
    actual = _process_repetition_penalty_(scores.clone(), torch.from_numpy(compact), penalty)
    expected = _process_repetition_penalty_(scores.clone(), torch.from_numpy(reference), penalty)
    assert torch.equal(actual, expected)
    ngram = SamplingInputs(repetition_penalty=penalty, max_repetition_ngram_size=3)
    assert np.array_equal(_gather_generated_ids(0, seqs, ngram), reference)


def test_repetition_history_is_turn_local_and_lazy():
    seq = _sequence(1, 1.05, [3] * 1023)
    assert seq.repetition_history is None
    sample = SamplingInputs(repetition_penalty=torch.tensor([1.05]))
    seq.update_token_ids([4], mode=UpdateTokenMode.DECODE)
    assert _gather_generated_ids(0, [seq], sample).tolist() == [[3, 4]]
    seq.cleanup()
    assert seq.repetition_history is None
    seq.update_token_ids([5], mode=UpdateTokenMode.DECODE)
    assert _gather_generated_ids(0, [seq], sample).tolist() == [[3, 4, 5]]
    seq.update_token_ids([9])
    seq.update_token_ids([6], mode=UpdateTokenMode.PREFILL)
    assert _gather_generated_ids(0, [seq], sample).tolist() == [[6]]
    assert _sequence(2, 1.0, [2] * 2048).repetition_history is None


@pytest.mark.parametrize('length', [0, 5, 1024])
@pytest.mark.parametrize('ngram', [0, 3])
def test_prefetched_history_uses_worker_token_after_reordering(length, ngram):
    # After reordering, the first request advances, the second has been
    # held, and the last row is new prefill. The pending token belongs only
    # to the first row, including at the dense-to-compact transition.
    first = _sequence(0, 1.05, [2] * length)
    held = _sequence(1, 0.8, [3] * (length + 1))
    new = _sequence(2, 1.05, [])
    first.output_pending = True
    penalty = torch.tensor([1.05, .8, 1.05])
    sampling = SamplingInputs(repetition_penalty=penalty, max_repetition_ngram_size=ngram)
    sampling.generated_ids_cpu = _gather_generated_ids(0, [first, held, new], sampling)
    sampling = sampling.to_device('cpu')
    sampling.bind_history(torch.tensor([[9, 3, 91, 92]]))
    reference = torch.tensor([[2] * length + [9], [3] * (length + 1), [0] * (length + 1)])
    if ngram:
        assert torch.equal(sampling.generated_ids, reference)
    scores = torch.arange(-15, 15, dtype=torch.float32).view(3, 10)
    actual = _process_repetition_penalty_(scores.clone(), sampling.generated_ids, penalty)
    expected = _process_repetition_penalty_(scores.clone(), reference, penalty)
    assert torch.equal(actual, expected)


def test_min_new_tokens_at_prefetch_boundary():
    # At the same host position, only the advancing row can emit EOS next.
    seqs = [_sequence(i, 1.05, [3, 4]) for i in range(2)]
    for seq in seqs:
        seq.sampling_param.min_new_tokens = 3
        seq.sampling_param.stop_words = [8]
    seqs[0].output_pending = True
    inputs = ARSamplingStrategy(pad_token_id=0).make_sampling_inputs(seqs)
    assert inputs.bad_mask.tolist() == [[False], [True]]
    assert inputs.bad_words[1].tolist() == [8]


def _prompt_strategy():
    from lmdeploy.pytorch.models.ncp.sampling import NCPLogitsProcessor
    from lmdeploy.pytorch.strategies.ar import ARStrategyFactory

    cfg = SimpleNamespace(logits_processor_cls=NCPLogitsProcessor, bos_token_id=0)
    return ARStrategyFactory(cfg).build_sampling_strategy()


def test_prompt_penalty_matches_unique_membership():
    from lmdeploy.pytorch.models.ncp.sampling import NCPLogitsProcessor

    # Token 91 occurs in both prompt and output. Token 0 is real for
    # one request and would be padding for another.
    seqs = [_sequence(0, 1.05, [0, 4, 91, 4]), _sequence(1, 0.8, []), _sequence(2, 1., [4])]
    inputs = _prompt_strategy().make_sampling_inputs(seqs).to_device('cpu')
    assert inputs.generated_ids is None
    assert inputs.all_ids is None
    assert set(inputs.repetition_ids[1].tolist()) == {91, 92}
    logits = torch.arange(-64, 64, dtype=torch.bfloat16).repeat(3, 1)
    expected = logits.float()
    for row, seq in enumerate(seqs):
        ids = torch.unique(torch.from_numpy(seq.valid_ids).long())
        penalty = inputs.repetition_penalty[row]
        values = expected[row, ids]
        expected[row, ids] = values * torch.where(values > 0, 1. / penalty, penalty)
    processor = NCPLogitsProcessor(inputs, logprobs_mode='raw_logits')
    actual, _ = asyncio.run(processor(logits))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual[1, 0] == -64

    # The default AR strategy keeps its historical output-only contract.
    regular = ARSamplingStrategy(pad_token_id=0).make_sampling_inputs(seqs).to_device('cpu')
    assert regular.repetition_ids is None
    assert regular.generated_ids[0].tolist() == [0, 4, 91, 4]


@pytest.mark.parametrize('ngram', [0, 3])
def test_prompt_penalty_pending_mixed_rows_and_resume(ngram):
    strategy = _prompt_strategy()
    first = _sequence(0, 1.2, [3, 3, 3, 4])
    held = _sequence(1, 1.2, [1, 5])
    fresh = _sequence(2, 1.05, [])
    first.output_pending = True
    first.sampling_param.repetition_ngram_size = ngram
    inputs = strategy.make_sampling_inputs([held, first, fresh]).to_device('cpu')
    inputs.bind_history(torch.tensor([[5, 6, 91, 92]]))
    assert [set(row) for row in inputs.repetition_ids.tolist()] == [
        {91, 92, 1, 5}, {91, 92, 3, 4, 6}, {91, 92}]
    if ngram:
        assert inputs.generated_ids[1].tolist() == [3, 3, 3, 4, 6]
    else:
        assert inputs.generated_ids is None

    first.output_pending = False
    first.update_token_ids([6], mode=UpdateTokenMode.DECODE)
    first.cleanup()
    first.update_token_ids([7, 7, 7])
    resumed = strategy.make_sampling_inputs([first])
    assert set(resumed.repetition_ids[0].tolist()) == {3, 4, 6, 7, 91, 92}


def test_prompt_penalty_compacts_long_history():
    seq = _sequence(0, 1.2, [])
    seq.update_token_ids([4, 5] * 1024)
    strategy = _prompt_strategy()
    first = strategy.make_sampling_inputs([seq])
    assert first.repetition_ids.shape == (1, 4)
    seq.set_step(64)
    seq.update_token_ids([7], mode=UpdateTokenMode.DECODE)
    seq.update_token_ids([4], mode=UpdateTokenMode.DECODE)
    assert strategy.make_sampling_inputs([seq]).repetition_ids.tolist() == [[91, 92, 4, 5, 7]]
    seq.cleanup()
    assert seq.repetition_history is None
    # A session can resume with penalties disabled.
    seq.sampling_param.repetition_penalty = 1.
    seq.update_token_ids([8])
    assert strategy.make_sampling_inputs([seq]).repetition_ids is None
    assert seq.repetition_history is None
