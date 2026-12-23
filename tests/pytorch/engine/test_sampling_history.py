# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputs, _apply_custom_logits_processors
from lmdeploy.pytorch.strategies.ar.step_inputs import (
    merge_sampling_delta,
    reindex_sampling_delta,
    step_sampling_delta,
)


def snapshot(histories, prompts):
    def pack(rows):
        width = max(map(len, rows))
        return torch.tensor([[-1] * (width - len(row)) + row for row in rows], dtype=torch.long)

    combined = [p + h for p, h in zip(prompts, histories)]
    zeros = torch.zeros(len(prompts), dtype=torch.long)
    return SamplingInputs(generated_ids=pack(histories), history_lengths=torch.tensor(list(map(len, histories))),
                          all_ids=pack(combined), all_lengths=torch.tensor(list(map(len, combined))),
                          random_offsets=zeros.clone(), num_ignore_eos=zeros)


def callback_rows(inputs):
    rows = []

    def record(ids, scores):
        rows.append(ids.tolist())
        return scores

    _apply_custom_logits_processors([[record]] * len(inputs.all_ids), inputs.all_ids,
                                    torch.zeros((len(inputs.all_ids), 1)), inputs.all_lengths)
    return rows


@pytest.mark.parametrize('host', [[], [0], [0, 7], [0, 7, 8]])
def test_only_unseen_worker_outputs_are_appended(host):
    prompt = [0, -17, 102]
    # Tentative trailing token was rejected; first output is a genuine 0.
    delta = step_sampling_delta(snapshot([[]], [prompt]).get_delta(), torch.tensor([8]),
                                random_offset_step=3, emitted=torch.tensor([[0, 7, 8, -1]]))
    inputs = snapshot([host], [prompt])
    inputs.update_delta(delta)
    assert inputs.history_lengths.tolist() == [3]
    assert inputs.generated_ids[0, -3:].tolist() == [0, 7, 8]
    assert callback_rows(inputs) == [prompt + [0, 7, 8]]


def test_history_tracks_rows_on_merge_finish_and_reuse():
    plain = SamplingInputs(num_ignore_eos=torch.tensor([0]), random_offsets=torch.tensor([0])).get_delta()
    active = step_sampling_delta(snapshot([[20]], [[0, 5]]).get_delta(), torch.tensor([31]))
    batch = merge_sampling_delta(plain, active)
    new = step_sampling_delta(snapshot([[]], [[42]]).get_delta(), torch.tensor([9]))
    batch = merge_sampling_delta(batch, new)
    # Drop the first row, reorder the others as the next decode batch.
    batch = reindex_sampling_delta(batch, SimpleNamespace(indices=torch.tensor([2, 1])))
    inputs = snapshot([[], [20, 31]], [[42], [0, 5]])
    inputs.update_delta(batch)
    assert callback_rows(inputs) == [[42, 9], [0, 5, 20, 31]]
    for t in range(100):
        # Finish the old row; admit a fresh request. No previous row's history is carried.
        active = step_sampling_delta(snapshot([[]], [[t]]).get_delta(), torch.tensor([7]))
        batch = merge_sampling_delta(batch, active)
        batch = reindex_sampling_delta(batch, SimpleNamespace(indices=torch.tensor([-1])))
        inputs = snapshot([[]], [[t]])
        inputs.update_delta(batch)
        assert callback_rows(inputs) == [[t, 7]]
        assert inputs.generated_ids.shape == (1, 1) and batch.emitted.numel() == 1


def test_tentative_draft_history_is_position_local():
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs
    base = snapshot([[0, 7], [5]], [[0, 1], [2, 3, 4]])
    base.batch_size = 2
    draft = torch.tensor([[8, 9], [6, 0]])
    expanded = _expand_sampling_inputs(base, 3)
    j = torch.arange(3).repeat(2)
    expanded.append_history(draft.repeat_interleave(3, dim=0), torch.zeros_like(j), j)
    expected = [[0, 1, 0, 7], [0, 1, 0, 7, 8], [0, 1, 0, 7, 8, 9],
                [2, 3, 4, 5], [2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 0]]
    assert callback_rows(expanded) == expected
    assert callback_rows(base) == [expected[0], expected[3]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA rejection sampler')
@pytest.mark.parametrize('draft,penalty,expected', [([7], 2., [7, 8]), ([7, 7], 2., [7, 8]),
                                                  ([7, 8, 7], 2., [7, 8, 7, 7]),
                                                  ([9, 7, 7], 2., [7]), ([7, 7, 7], 1., [7, 7, 7, 7])])
def test_real_rejection_sampler_uses_serial_history(draft, penalty, expected):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    spec = object.__new__(SpecModelAgent)
    spec.num_spec_tokens = len(draft)
    spec.specdecode_config = SimpleNamespace(model_config=None)
    spec.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    spec.guided_helper = Mock()
    spec.guided_helper.get_processors.return_value = {}
    spec.guided_helper.accept_rejection_sampled_tokens = AsyncMock()
    spec.rejection_sampler = RejectionSampler('cuda')
    z = torch.full((len(draft) + 1, 64), -20., device='cuda')
    z[:, 7], z[:, 8] = 10., 9.
    inputs = SamplingInputs(batch_size=1, max_top_k=1, max_num_logprobs=-1, logits_processors=[[]],
                            generated_ids=torch.tensor([[17]], device='cuda'),
                            repetition_penalty=torch.tensor([penalty], device='cuda'))
    meta = SimpleNamespace(seq_length=torch.tensor([len(draft) + 1], device='cuda'), is_dummy=False, is_decoding=True)
    extra = ARSpecExtraInputs(target_logits=z, output_draft_token_ids=torch.tensor([draft], device='cuda'))
    out = asyncio.run(spec._rejection_sampling(meta, extra, inputs))
    assert [t for t in out.output_token_ids[0].tolist() if t >= 0] == expected
    assert inputs.generated_ids.tolist() == [[17]]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_threshold_selector_matches_stable_reference(dtype):
    from lmdeploy.pytorch.engine.logits_process import _threshold_top_logprobs
    row = torch.tensor([0., -0., -float('inf'), 7., 7., 7., -1., float('nan'), float('inf')], dtype=dtype)
    data = row.repeat(35, 30)
    data[2] = -float('inf')
    scores = data[:, ::2]
    for k in (2, 5, 10):
        vals, ids = _threshold_top_logprobs(scores, k)
        expected = scores.argsort(dim=-1, descending=True, stable=True)[:, :k]
        assert torch.equal(ids, expected)
        expected_values = scores.gather(1, expected)
        assert torch.equal(vals.contiguous().view(torch.uint8), expected_values.contiguous().view(torch.uint8))


def test_callback_lengths_read_back_only_once_and_only_if_needed():
    from unittest.mock import Mock

    lengths = Mock()
    lengths.tolist.return_value = [1, 2, 1]
    ids = torch.tensor([[0, 7], [-17, 8], [0, 9]])
    scores = torch.zeros(3, 4)
    _apply_custom_logits_processors([[], [], []], ids, scores, lengths)
    lengths.tolist.assert_not_called()
    rows = []

    def collect(row, values):
        rows.append(row.tolist())
        return values

    _apply_custom_logits_processors([[], [collect], [collect]], ids, scores, lengths)
    lengths.tolist.assert_called_once_with()
    assert rows == [[-17, 8], [9]]
