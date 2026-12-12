# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.engine.logits_process import SamplingInputs, SamplingInputsDelta
from lmdeploy.pytorch.messages import SamplingParam, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, SequenceInfo
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy, ARStoppingCriteria
from lmdeploy.pytorch.strategies.ar.model_inputs import get_model_inputs_next_decoding, merge_model_inputs
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs


def make_maker(max_batches=4, budget=16, blocks=32, enabled=True, prefix=False):
    cache = CacheConfig(max_batches, 16, 0, blocks, max_prefill_token_num=budget,
                        num_state_caches=max_batches + 1 + int(prefix), states_shapes=[((1,), torch.float32)],
                        enable_prefix_caching=prefix, prefix_cache_save_prompt_tail=prefix)
    config = SchedulerConfig(max_batches, max_session_len=256, max_request_output_len=64, prefill_interval=1)
    scheduler = Scheduler(config, cache, SequenceMeta(16, strategy=ARSequenceStrategy()))
    maker = InputsMakerAsync(SimpleNamespace(device_type='cuda'), scheduler, scheduler.state_checkpoints,
                              SimpleNamespace(num_adapters=lambda: 0), AREngineStrategy(config, cache),
                              ARSamplingStrategy(0), ARModelAgentStrategy(),
                              InputsMakerConfig(max_batches, budget, cache.role, 16, 16, -1, prefix, 0,
                                                 is_ssm=True, requires_sequence_info=True,
                                                 enable_mixed_prefill=enabled))
    return maker


def add(maker, session_id, count):
    return maker.scheduler.add_session(session_id).add_sequence(
        list(range(100, 100 + count)), sampling_param=SamplingParam(max_new_tokens=20))


def start_decode(maker, count=2):
    seqs = [add(maker, i, i + 2) for i in range(count)]
    payload = maker._make_forward_inputs(True)
    maker.scheduler.activate_seqs(seqs)
    maker.update_running_seqs(payload['running'], payload['inputs'])
    for seq in seqs:
        seq.update_token_ids(torch.tensor([91]), mode=UpdateTokenMode.PREFILL)
    return seqs


def inputs(histories, queries, slots):
    info = SequenceInfo(tuple(histories), tuple(queries), tuple(max(h, q) for h, q in zip(histories, queries)),
                        tuple(slots))
    return ModelInputs(input_ids=torch.arange(sum(queries))[None], seq_length=torch.tensor(queries),
                       history_lengths=torch.tensor(histories), block_offsets=torch.tensor(slots)[:, None],
                       is_decoding=all(q == 1 for q in queries), num_ignored_history=torch.zeros(len(slots)).long(),
                       max_q_seqlen=max(queries), max_kv_seqlen=max(h + q for h, q in zip(histories, queries)),
                       sum_kv_seqlen=sum(histories) + sum(queries), state_offsets=torch.tensor(slots),
                       sequence_info=info, model_metas=[{'slot': s} for s in slots])


def test_admission_reserves_decode_tokens_before_new_prefills():
    maker = make_maker()
    old = start_decode(maker)
    new = add(maker, 2, 14)
    waiting = add(maker, 3, 1)
    payload = maker._make_forward_inputs(True)
    assert payload['running'] == old + [new]
    assert payload['inputs'].num_decode_requests == 2
    assert payload['inputs'].input_ids.numel() + 2 == 16
    assert waiting in maker.scheduler.waiting
    maker.update_running_seqs(payload['running'], payload['inputs'])
    assert maker.running_seqs == old + [new]
    assert len({id(s) for s in maker.running_seqs}) == 3


def test_cancel_selection_composes_with_worker_order_and_reuses_slot():
    maker = make_maker()
    old = start_decode(maker, 3)
    slot = old[1].logical_state
    maker.scheduler.end_session(1)
    new = add(maker, 3, 3)
    payload = maker._make_forward_inputs(True)
    assert payload['running'] == [old[0], old[2], new]
    assert payload['delta'].indice_cpu.tolist() == [0, 2]
    assert payload['inputs'].num_decode_requests == 2
    assert new.logical_state == slot
    for sid in (0, 2, 3):
        maker.scheduler.end_session(sid)
    assert maker.scheduler.state_manager.get_num_free() == 4
    assert maker.scheduler.block_manager.get_num_free_gpu_blocks() == 32


def test_whole_budget_prefill_and_nonfinal_chunk_keep_exclusive_lane():
    for count in (16, 35):
        maker = make_maker()
        start_decode(maker)
        new = add(maker, 2, count)
        payload = maker._make_forward_inputs(True)
        assert payload['running'] == [new]
        assert payload['inputs'].num_decode_requests == 0
        assert payload['inputs'].input_ids.numel() == 16
        assert payload['inputs'].is_chunk == (count > 16)


def test_final_long_chunk_joins_retained_decode():
    maker = make_maker()
    old = start_decode(maker)
    new = add(maker, 2, 19)
    first = maker._make_forward_inputs(True)
    maker.scheduler.activate_seqs([new])
    maker.update_running_seqs(first['running'], first['inputs'])
    final = maker._make_forward_inputs(True)
    assert final['inputs'].is_last_chunk
    assert final['inputs'].seq_length.tolist() == [3]
    assert final['inputs'].num_decode_requests == 2
    assert final['running'] == old + [new]


@pytest.mark.parametrize('disabled', ['capability', 'scoring', 'logits', 'connector'])
def test_unconnected_modes_keep_existing_prefill_path(disabled, monkeypatch):
    maker = make_maker()
    start_decode(maker)
    new = add(maker, 2, 3)
    if disabled == 'capability':
        maker.config.enable_mixed_prefill = False
    elif disabled == 'scoring':
        new.sampling_param.logprob_start_len = 0
        new.sampling_param.num_logprobs = 0
        new.sampling_param.max_new_tokens = 0
    elif disabled == 'logits':
        new.sampling_param.out_logits = True
    else:
        monkeypatch.setattr(maker.scheduler, 'has_kv_connector', lambda: True)
    payload = maker._make_forward_inputs(True)
    assert payload['inputs'].num_decode_requests == 0
    assert payload['running'] == [new]


def test_mixed_worker_reorders_and_advances_exactly_once():
    old = inputs([63, 66], [1, 1], [2, 5])
    old.input_ids = torch.tensor([[91, 92]])
    step = ARStepInputs(model_inputs=old, stopping_criteria=ARStoppingCriteria(torch.tensor([7, 9])),
                        sampling_delta=SamplingInputsDelta(torch.tensor([2, 4]), torch.tensor([63, 66]),
                                                           torch.tensor([[8, 91], [9, 92]])))
    delta = ModelInputsDelta(indices=torch.tensor([1, 0]), indice_cpu=np.array([1, 0]), block_offsets=None,
                             max_q_seqlen=1, max_kv_seqlen=67, sum_kv_seqlen=131, num_ignored_history=None)
    step.reindex(delta)
    fresh = inputs([0, 0], [3, 7], [1, 4])
    fresh.num_decode_requests = 2
    sampling = SamplingInputs(num_ignore_eos=torch.tensor([99, 99, 5, 6]),
                               random_offsets=torch.tensor([99, 99, 3, 7]),
                               all_ids=torch.tensor([[99, 99], [99, 99], [20, 21], [30, 31]]))
    merged, stop = step.prepare_mixed(fresh, ARStoppingCriteria(torch.tensor([99, 99, 8, 10])), sampling)
    assert not merged.is_decoding and merged.num_decode_requests == 2
    assert merged.input_ids[0, :2].tolist() == [92, 91]
    assert merged.sequence_info.state_ids == (5, 2, 1, 4)
    assert merged.seq_length.tolist() == [1, 1, 3, 7]
    assert merged.history_lengths.tolist() == [66, 63, 0, 0]
    assert stop.num_appendable_ids.tolist() == [9, 7, 8, 10]
    assert sampling.num_ignore_eos.tolist() == [4, 2, 5, 6]
    assert sampling.random_offsets.tolist() == [66, 63, 3, 7]
    assert sampling.all_ids.tolist() == [[9, 92], [8, 91], [20, 21], [30, 31]]
    token = torch.tensor([101, 102, 103, 104])
    _, _, stop = stop.step(token, None)
    step.finish_mixed(merged, None, stop, sampling.get_delta(), token, merged.model_metas, None)
    next_inputs = step.model_inputs
    assert next_inputs.sequence_info.history_lengths == (67, 64, 3, 7)
    assert next_inputs.seq_length.tolist() == [1] * 4
    assert next_inputs.sum_kv_seqlen == 67 + 64 + 3 + 7 + 4
    assert next_inputs.num_decode_requests == 0 and next_inputs.is_decoding
    assert step.stopping_criteria.num_appendable_ids.tolist() == [8, 6, 7, 9]
    assert step.sampling_delta.random_offsets.tolist() == [67, 64, 4, 8]
    assert next_inputs.state_offsets.tolist() == [5, 2, 1, 4]


def test_mixed_worker_rejects_partial_chunk_and_wrong_retained_count():
    old = inputs([65], [1], [1])
    fresh = inputs([0], [8], [2])
    fresh.is_chunk = True
    with pytest.raises(ValueError, match='final text-generation'):
        merge_model_inputs(old, fresh, mixed=True)
    fresh.is_chunk = False
    fresh.num_decode_requests = 2
    with pytest.raises(ValueError, match='count'):
        ARStepInputs(model_inputs=old).prepare_mixed(fresh, None, None)


def test_variable_query_next_decode_has_exact_total_kv_length():
    batch = inputs([0, 65, 8], [66, 1, 3], [1, 2, 3])
    next_inputs = get_model_inputs_next_decoding(batch, torch.tensor([1, 2, 3]), 1, None)
    assert next_inputs.sum_kv_seqlen == sum([67, 67, 12])


def test_decode_capacity_rejection_is_removed_before_mixed_merge():
    maker = make_maker(blocks=4)
    old = start_decode(maker)
    for seq in old:
        while seq.num_all_ids < 16:
            seq.update_token_ids(torch.tensor([91]), mode=UpdateTokenMode.DECODE)
    new = add(maker, 2, 3)
    payload = maker._make_forward_inputs(True)
    assert payload['running'] == [old[1], new]
    assert payload['delta'].indice_cpu.tolist() == [1]
    assert payload['inputs'].num_decode_requests == 1
    assert old[0] in maker.scheduler.waiting
    # Eviction makes the request reclaimable; the allocator resets its history
    # only when another owner actually reclaims those pages and state.
    old[0].state.release_paging_resources()
    assert old[0].num_history_ids == 0
    maker.update_running_seqs(payload['running'], payload['inputs'])
    assert maker.running_seqs == [old[1], new]


def test_host_updates_use_each_requests_actual_execution_mode(monkeypatch):
    maker = make_maker()
    old = start_decode(maker)
    new = add(maker, 2, 3)
    payload = maker._make_forward_inputs(True)
    maker.scheduler.activate_seqs([new])
    modes = []
    for seq in payload['running']:
        original = seq.update_token_ids
        def update(*args, _original=original, **kwargs):
            modes.append(kwargs['mode'])
            return _original(*args, **kwargs)
        monkeypatch.setattr(seq, 'update_token_ids', update)
    out = SimpleNamespace(next_token_ids=torch.tensor([12, 13, 14]), stopped=torch.tensor([False] * 3),
                          model_metas=None, all_routed_experts=None)
    ARSequenceStrategy().update_running(payload['running'], out, payload['inputs'], payload['delta'])
    assert modes == [UpdateTokenMode.DECODE, UpdateTokenMode.DECODE, UpdateTokenMode.PREFILL]
    assert [seq.num_new_tokens for seq in old + [new]] == [2, 2, 1]

def test_session_append_checks_window_before_changing_stopped_sequence():
    from unittest.mock import Mock

    from lmdeploy.messages import ResponseType
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.engine import Engine

    maker = make_maker(max_batches=1)
    engine = object.__new__(Engine)
    engine.scheduler = maker.scheduler
    engine.max_session_len = 8
    engine.specdecode_config = None
    engine.executor = SimpleNamespace(model_config=SimpleNamespace(model_paradigm='ar', enable_replayssm=False))
    engine.engine_config = SimpleNamespace(role=EngineRole.Hybrid)
    engine._response = Mock()
    seq = start_decode(maker, 1)[0]
    engine.scheduler.stop_session(seq.session_id)
    previous = seq.all_ids.copy()
    previous_status, sampling = seq.status, seq.sampling_param
    space = engine.max_session_len - seq.num_valid_ids

    def append(count):
        request = SimpleNamespace(data=dict(session_id=seq.session_id, token_ids=[3] * count, adapter_name=None,
                                            sampling_param=SamplingParam(max_new_tokens=1)), resp=object())
        engine._on_add_message([request])
        return request.resp

    rejected = append(space + 1)
    engine._response.assert_called_once_with(rejected, ResponseType.INPUT_LENGTH_ERROR)
    np.testing.assert_array_equal(seq.all_ids, previous)
    assert seq.status == previous_status and seq.sampling_param is sampling
    engine._response.reset_mock()
    append(space)
    engine._response.assert_not_called()
    assert seq.num_valid_ids == engine.max_session_len and seq.sampling_param.max_new_tokens == 0


def test_mixed_prefill_keeps_restore_on_matched_request():
    maker = make_maker(budget=64, prefix=True)
    scheduler = maker.scheduler
    producer = add(maker, 10, 20)
    first = maker._make_forward_inputs(True)
    assert first['inputs'].sequence_info.query_lengths == (19,)
    source = producer.prefix_cache.pending_save.slot
    scheduler.state_checkpoints.finish_forward_dispatch([producer], has_save_plan=True)
    scheduler.state_checkpoints.unpin_saves([producer])
    scheduler.end_session(10)
    # Simulate completion of the exclusive producer wave before adding readers.
    maker.long_context_chunker.clear()
    active = start_decode(maker, count=1)
    hit = add(maker, 11, 20)
    miss = add(maker, 12, 5)
    payload = maker._make_forward_inputs(True)
    retained, *prefills = payload['running']
    assert retained is active[0] and {seq.session_id for seq in prefills} == {hit.session_id, miss.session_id}
    assert payload['inputs'].num_decode_requests == 1
    assert payload['inputs'].sequence_info.history_lengths == tuple(19 if seq is hit else 0 for seq in prefills)
    carrier = payload['cache_inputs']
    assert carrier.state_restore_plan == ((source,), (hit.logical_state,))
    assert carrier.kv_restore_plan.shape == (2, 1)
    scheduler.state_checkpoints.finish_forward_dispatch(
        payload['running'], has_save_plan=carrier.state_save_plan is not None)
    scheduler.state_checkpoints.unpin_saves(payload['running'])
    for seq in payload['running']:
        scheduler.end_session(seq.session_id)
    scheduler.reset_cache_after_worker_drain()
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0


def test_deferred_decode_preserves_pending_sample_and_cache_position():
    old = inputs([31, 52, 25], [1, 1, 1], [13, 7, 19])
    step = ARStepInputs(model_inputs=old, stopping_criteria=ARStoppingCriteria(torch.tensor([6, 10, 3])),
                        sampling_delta=SamplingInputsDelta(torch.tensor([2, 5, 8]), torch.tensor([51, 70, 16]),
                                                            torch.tensor([[41], [42], [43]])))
    delta = ModelInputsDelta(indices=torch.tensor([2, 0]), indice_cpu=np.array([2, 0]), block_offsets=None,
                             max_q_seqlen=1, max_kv_seqlen=32, sum_kv_seqlen=58,
                             held_indices_cpu=np.array([1]), held_indices=torch.tensor([1]))
    step.apply_delta(delta)
    assert step.model_inputs.sequence_info.state_ids == (19, 13)
    stop = ARStoppingCriteria(step.stopping_criteria.num_appendable_ids - 1)
    step.step_decode(step.model_inputs, None, stop, step.sampling_delta, torch.tensor([101, 102]), None, None)
    assert step.model_inputs.sequence_info.state_ids == (19, 13, 7)
    assert step.model_inputs.sequence_info.history_lengths == (26, 32, 52)
    assert step.model_inputs.input_ids.tolist() == [[101, 102, 1]]
    assert step.stopping_criteria.num_appendable_ids.tolist() == [2, 5, 10]
    assert step.sampling_delta.random_offsets.tolist() == [17, 52, 70]
    assert step.sampling_delta.num_ignore_eos.tolist() == [7, 1, 5]
    assert step.sampling_delta.all_ids.tolist() == [[43, 101], [41, 102], [0, 42]]


@pytest.mark.parametrize(('options', 'speculative'), [
    ({}, False),
    ({'repetition_ngram_size': 3}, False),
    ({'logits_processors': [object()]}, False),
    ({'response_format': {'type': 'json_object'}}, False),
    ({}, True),
])
def test_stream_ownership_does_not_cross_turns(options, speculative):
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.engine import Engine

    maker = make_maker(max_batches=1)
    engine = object.__new__(Engine)
    engine.scheduler = maker.scheduler
    engine.max_session_len = 80
    engine.specdecode_config = SimpleNamespace(method='mtp') if speculative else None
    engine.executor = SimpleNamespace(model_config=SimpleNamespace(model_paradigm='ar', enable_replayssm=False))
    engine.engine_config = SimpleNamespace(role=EngineRole.Hybrid)
    session = maker.scheduler.add_session(13)
    param = SamplingParam(max_new_tokens=12, stop_words=[42], **options)
    req = SimpleNamespace(data=dict(session_id=13, token_ids=[1, 2], adapter_name=None, sampling_param=param,
                                    ends_with_request=True), resp=object())
    engine._on_add_message([req])
    seq = next(iter(session.sequences.values()))
    assert seq.ends_with_request == (not options and not speculative)
    maker.scheduler.stop_session(13)
    engine._on_add_message([req])
    assert not seq.ends_with_request
