# Copyright (c) OpenMMLab. All rights reserved.
"""Tests that max_new_tokens=0 prefills stay in sync with worker step_inputs."""

from types import SimpleNamespace

import numpy as np
import torch

from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam


def _make_seq(seq_id: int, max_new_tokens: int, status: MessageStatus = MessageStatus.RUNNING):
    return SimpleNamespace(
        seq_id=seq_id,
        status=status,
        sampling_param=SamplingParam(max_new_tokens=max_new_tokens),
        num_all_ids=8,
        num_ignored_history=0,
    )


def _make_inputs(*, is_dummy: bool = False, is_decoding: bool = False, is_chunk: bool = False, scoring: bool = False):
    return SimpleNamespace(
        is_dummy=is_dummy,
        is_decoding=is_decoding,
        is_chunk=is_chunk,
        logits_indices=torch.tensor([0]) if scoring else None,
        seq_logit_length=torch.tensor([1]) if scoring else None,
    )


def _make_maker(sched_calls: list | None = None):
    maker = object.__new__(InputsMakerAsync)
    maker.running_seqs = []
    maker.config = SimpleNamespace(
        role=EngineRole.Hybrid,
        window_size=-1,
        interleaved_prefill_tokens=0,
        max_prefill_token_num=4096,
    )
    maker.long_context_chunker = SimpleNamespace(enabled=lambda: False)
    maker.engine_strategy = SimpleNamespace(
        get_num_decode_tokens=lambda: 1,
        get_num_required_tokens=lambda: 1,
        get_prealloc_size=lambda _is_dec: 0,
    )
    maker.executor = SimpleNamespace(device_type='cuda')
    maker._map_to_kernel_block_offsets = lambda x: x

    def _schedule_running(seqs, **_kw):
        if sched_calls is not None:
            sched_calls.append([s.seq_id for s in seqs])
        return [s.status == MessageStatus.RUNNING for s in seqs]

    maker.scheduler = SimpleNamespace(
        schedule_running=_schedule_running,
        get_block_tables=lambda seqs: [np.array([0], dtype=np.int32) for _ in seqs],
    )
    return maker


def test_zero_token_non_scoring_prefill_stays_tracked_and_drops_on_next_prefill():
    """output_logits='all' (max_new_tokens=0) must emit an empty reindex delta before the next prefill."""
    sched_calls = []
    maker = _make_maker(sched_calls)
    seq_zero = _make_seq(1, max_new_tokens=0)
    maker.update_running_seqs([seq_zero], _make_inputs(scoring=False))
    assert maker.running_seqs == [seq_zero]

    # Decode prefetch must neither allocate/schedule seq_zero nor preempt it.
    delta, valid, invalid = maker.create_model_inputs_delta()
    assert delta is None
    assert valid == []
    assert invalid == []
    assert sched_calls == []

    # busy_prefill_budget ignores finishing max_new_tokens=0 requests.
    maker.config.interleaved_prefill_tokens = 2048
    assert maker.busy_prefill_budget() is None

    # Next prefill emits a delta with empty indice_cpu so worker step_inputs drops seq_zero.
    delta_v, valid_v, invalid_v = maker.create_model_inputs_delta_valid_only()
    assert delta_v is not None
    assert np.array_equal(delta_v.indice_cpu, np.array([], dtype=np.int64))
    assert valid_v == []
    assert invalid_v == [seq_zero]


def test_scoring_input_logprobs_prefill_not_added_to_running_seqs():
    """Scoring-only input-logprob prefills return before merge_prefill and stay out of running_seqs."""
    maker = _make_maker()
    seq_score = _make_seq(1, max_new_tokens=0)
    maker.update_running_seqs([seq_score], _make_inputs(scoring=True))
    assert maker.running_seqs == []


def test_mixed_prefill_batch_keeps_index_alignment_without_preempting_zero_token():
    """In [seq_zero, seq_gen], decode delta picks index 1 (seq_gen) and never preempts seq_zero."""
    sched_calls = []
    maker = _make_maker(sched_calls)
    seq_zero = _make_seq(1, max_new_tokens=0)
    seq_gen = _make_seq(2, max_new_tokens=64)
    maker.update_running_seqs([seq_zero, seq_gen], _make_inputs(scoring=False))
    assert [s.seq_id for s in maker.running_seqs] == [1, 2]

    delta, valid, invalid = maker.create_model_inputs_delta()
    assert sched_calls == [[2]]
    assert delta is not None
    assert delta.indice_cpu.tolist() == [1]
    assert valid == [seq_gen]
    assert invalid == []
