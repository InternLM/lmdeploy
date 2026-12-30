# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for shared AR prefill state/keep-mask handling."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputs, SequenceInfo
from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy, ARStoppingCriteria
from lmdeploy.pytorch.strategies.ar.model_inputs import select_prefill_model_inputs
from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs, merge_sampling_delta


class _FakeStateMeta:

    def __init__(self, state_ids, output_state_ids, input_state_ids=None):
        self.state_ids = state_ids.long()
        self.output_state_ids = output_state_ids.long()
        self.input_state_ids = (torch.full((len(state_ids), ), -1, dtype=torch.long)
                                if input_state_ids is None else input_state_ids.long())
        self.partial_bank = False

    @property
    def runtime_is_auxiliary(self):
        return False

    def index_select(self, indices):
        return _FakeStateMeta(self.state_ids[indices], self.output_state_ids[indices],
                              self.input_state_ids[indices])


class _FakeCursor:

    def __init__(self):
        self.calls = []

    def advance(self, state, request_ids, consumed, width=None):
        self.calls.append((request_ids.clone(), consumed.clone(), width))
        width = 1 if width is None else width
        out = torch.where(consumed.bool()[:, None],
                          request_ids[:, None] + 1,
                          torch.full((len(request_ids), width), -1, dtype=torch.long))
        return _FakeStateMeta(state.state_ids.clone(), out,
                              torch.full((len(request_ids), ), -1, dtype=torch.long))


def _prefill_inputs(counts, state_offsets):
    batch = len(counts)
    total = sum(counts)
    state_ids = torch.tensor([[10 + i] for i in range(batch)], dtype=torch.long)
    return ModelInputs(
        input_ids=torch.arange(total, dtype=torch.long)[None],
        seq_length=torch.tensor(counts, dtype=torch.long),
        history_lengths=torch.zeros(batch, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(batch, dtype=torch.long),
        max_q_seqlen=max(counts),
        max_kv_seqlen=max(counts),
        sum_kv_seqlen=total,
        state_offsets=torch.tensor(state_offsets, dtype=torch.long),
        ssm_state_meta=_FakeStateMeta(state_ids, torch.full((batch, 1), -1, dtype=torch.long)),
        prefill_seq_lengths=tuple(int(count) for count in counts),
        prefill_history_lengths=(0,) * batch,
    )


def _sampling_delta(batch):
    return SamplingInputsDelta(
        num_ignore_eos=torch.full((batch, ), 4, dtype=torch.long),
        random_offsets=torch.zeros(batch, dtype=torch.long),
        all_ids=None,
    )


def _run_merge(counts, state_offsets, keep_mask):
    cursor = _FakeCursor()
    steps = ARStepInputs(ssm_state_cursor=cursor)
    inputs = _prefill_inputs(counts, state_offsets)
    batch = len(counts)
    stopping = ARStoppingCriteria(num_appendable_ids=torch.tensor([4 if keep else 0 for keep in keep_mask]),
                                  prefill_keep_mask=None if all(keep_mask) else tuple(keep_mask))
    next_tokens = torch.arange(batch, dtype=torch.long)
    steps.merge_prefill(inputs, None, stopping, _sampling_delta(batch), next_tokens,
                        None, None)
    return cursor, steps


def test_merge_prefill_advances_ssm_cursor_for_all_rows_and_drops_scoring_rows():
    cursor, steps = _run_merge([3, 5], [5, 7], (True, False))
    assert len(cursor.calls) == 1
    request_ids, consumed, width = cursor.calls[0]
    # Cursor commits every completed prefill row exactly once, including the
    # max_new_tokens == 0 scoring row that is dropped from decode state.
    assert request_ids.tolist() == [5, 7]
    assert consumed.tolist() == [1, 1]
    assert width == 1
    # Kept decode row carries the advanced state output; dropped row is absent.
    assert steps.model_inputs.seq_length.tolist() == [1]
    assert steps.model_inputs.state_offsets.tolist() == [5]
    assert steps.model_inputs.ssm_state_meta.output_state_ids.tolist() == [[6]]


def test_merge_prefill_advances_cursor_even_when_all_rows_are_scoring_only():
    cursor, steps = _run_merge([3, 5], [5, 7], (False, False))
    assert len(cursor.calls) == 1
    assert cursor.calls[0][0].tolist() == [5, 7]
    assert steps.model_inputs is None


def test_merge_prefill_all_keep_advances_once_with_host_mask_none():
    cursor, steps = _run_merge([3, 5], [5, 7], (True, True))
    assert len(cursor.calls) == 1
    assert cursor.calls[0][0].tolist() == [5, 7]
    assert steps.model_inputs.seq_length.tolist() == [1, 1]
    assert steps.model_inputs.ssm_state_meta.output_state_ids.tolist() == [[6], [8]]


def test_stopping_criteria_builds_host_keep_mask_without_d2h_device_readback():
    strategy = ARModelAgentStrategy()
    seqs = [SimpleNamespace(sampling_param=SimpleNamespace(max_new_tokens=8), num_new_tokens=0),
            SimpleNamespace(sampling_param=SimpleNamespace(max_new_tokens=8), num_new_tokens=0)]
    crit = strategy.make_stopping_criteria(seqs)
    assert crit.prefill_keep_mask is None

    seqs[1].sampling_param.max_new_tokens = 0
    crit = strategy.make_stopping_criteria(seqs)
    assert crit.prefill_keep_mask == (True, False)
    assert isinstance(crit.prefill_keep_mask, tuple)
    # Step propagates the host tuple instead of building a device mask.
    stopped, stop_pos, new_crit = crit.step(torch.zeros(2, dtype=torch.long), None,
                                            inputs=SimpleNamespace(is_decoding=False))
    assert new_crit.prefill_keep_mask == (True, False)
    assert isinstance(new_crit.prefill_keep_mask, tuple)
    assert stopped.tolist() == [False, True]


def test_merge_sampling_delta_shape_guard_is_silent(capsys):
    delta = SamplingInputsDelta(
        num_ignore_eos=torch.zeros(1, dtype=torch.long),
        random_offsets=torch.zeros(1, dtype=torch.long),
        all_ids=torch.zeros((1, 1), dtype=torch.long),
    )
    other = SamplingInputsDelta(
        num_ignore_eos=torch.zeros(1, dtype=torch.long),
        random_offsets=torch.zeros(1, dtype=torch.long),
        all_ids=torch.zeros((1, 100_001), dtype=torch.long),
    )
    merged = merge_sampling_delta(delta, other, 0)
    assert merged.all_ids.shape == (2, 100_001)
    assert capsys.readouterr().out == ''


def test_select_prefill_model_inputs_uses_host_metadata_without_device_readback():
    inputs = ModelInputs(
        input_ids=torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long),
        seq_length=torch.tensor([3, 5], dtype=torch.long),
        history_lengths=torch.tensor([7, 9], dtype=torch.long),
        block_offsets=torch.zeros((2, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=5,
        max_kv_seqlen=16,
        sum_kv_seqlen=24,
        prefill_seq_lengths=(3, 5),
        prefill_history_lengths=(7, 9),
    )
    selected = select_prefill_model_inputs(inputs, [1])
    assert selected.input_ids.tolist() == [[3, 4, 5, 6, 7]]
    assert selected.seq_length.tolist() == [5]
    assert selected.history_lengths.tolist() == [9]
    assert selected.prefill_seq_lengths == (5,)
    assert selected.prefill_history_lengths == (9,)
    assert selected.max_q_seqlen == 5 and selected.max_kv_seqlen == 14 and selected.sum_kv_seqlen == 14


def test_select_prefill_model_inputs_rejects_device_readback_without_host_metadata():
    inputs = ModelInputs(
        input_ids=torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long),
        seq_length=torch.tensor([2, 3], dtype=torch.long),
        history_lengths=torch.zeros(2, dtype=torch.long),
        block_offsets=torch.zeros((2, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=3,
        max_kv_seqlen=3,
        sum_kv_seqlen=5,
    ).clone(seq_length=torch.empty(2, dtype=torch.long, device='meta'),
            prefill_seq_lengths=None, prefill_history_lengths=None)
    with pytest.raises(ValueError, match='host seq_lengths metadata'):
        select_prefill_model_inputs(inputs, [0])


def test_select_prefill_model_inputs_mixed_host_sources_and_validation():
    info = SequenceInfo(history_lengths=(11, 13), query_lengths=(2, 4),
                        prompt_lengths=(9, 9), state_ids=(1, 2))
    inputs = ModelInputs(
        input_ids=torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long),
        seq_length=torch.tensor([2, 4], dtype=torch.long),
        history_lengths=torch.tensor([11, 13], dtype=torch.long),
        block_offsets=torch.zeros((2, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=4,
        max_kv_seqlen=17,
        sum_kv_seqlen=30,
        sequence_info=info,
        # Only one host field present: history falls back independently to SequenceInfo.
        prefill_seq_lengths=(2, 4),
        prefill_history_lengths=None,
    ).clone(history_lengths=torch.empty(2, dtype=torch.long, device='meta'))
    selected = select_prefill_model_inputs(inputs, [1])
    assert selected.input_ids.tolist() == [[2, 3, 4, 5]]
    assert selected.prefill_seq_lengths == (4,)
    assert selected.prefill_history_lengths == (13,)
    assert selected.sequence_info.history_lengths == (13,)

    # Explicit history source and mismatched host lengths must be validated.
    from_seq = select_prefill_model_inputs(
        inputs.clone(history_lengths=torch.tensor([11, 13], dtype=torch.long)), [0],
        history_lengths=(21, 23))
    assert from_seq.prefill_history_lengths == (21,)
    assert from_seq.max_kv_seqlen == 23
    with pytest.raises(ValueError, match='must match the batch size'):
        select_prefill_model_inputs(inputs, [0], seq_lengths=(2, 4, 6))
    # Missing both host history sources on a device tensor must fail cleanly.
    with pytest.raises(ValueError, match='host history_lengths metadata'):
        select_prefill_model_inputs(
            inputs.clone(sequence_info=None, prefill_seq_lengths=(2, 4),
                         prefill_history_lengths=None), [0])
