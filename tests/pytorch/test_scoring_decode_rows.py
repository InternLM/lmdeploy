# Copyright (c) OpenMMLab. All rights reserved.
"""Scoring rows (max_new_tokens == 0) never join the decode loop, so the
worker's retained rows always match the scheduler's running list."""
import asyncio
import contextlib
from types import SimpleNamespace

import numpy as np
import torch

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, decode_row_selection
from lmdeploy.pytorch.strategies.ar.model_agent import ARExtraInputs, ARStoppingCriteria
from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs, decode_row_delta
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecExtraOutputs,
    ARSpecStoppingCriteria,
)
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMExtraInputs, DLLMExtraOutputs, DLLMStoppingCriteria
from lmdeploy.pytorch.strategies.dllm.step_inputs import DLLMStepInputs


def _prefill(lengths, decodes):
    """Packed prefill batch; row i has history 100*i and its own meta."""
    rows = len(lengths)
    kv = torch.arange(rows) * 100 + torch.tensor(lengths)
    decode_indices, decode_indice_cpu = decode_row_selection([12 if decode else 0 for decode in decodes])
    return ModelInputs(
        input_ids=torch.arange(sum(lengths))[None],
        seq_length=torch.tensor(lengths),
        history_lengths=torch.arange(rows) * 100,
        block_offsets=torch.arange(rows * 4).reshape(rows, 4),
        is_decoding=False,
        num_ignored_history=torch.zeros(rows, dtype=torch.long),
        max_q_seqlen=max(lengths),
        max_kv_seqlen=int(kv.max()),
        sum_kv_seqlen=int(kv.sum()),
        model_metas=[{'row': i} for i in range(rows)],
        decode_indices=decode_indices,
        decode_indice_cpu=decode_indice_cpu,
    )


def _sampling(num_ignore_eos):
    return SamplingInputsDelta(num_ignore_eos=torch.tensor(num_ignore_eos),
                               random_offsets=torch.zeros(len(num_ignore_eos), dtype=torch.long))


def _ar_stopping(num_appendable):
    return ARStoppingCriteria(num_appendable_ids=torch.tensor(num_appendable))


def _decode_delta(rows):
    """Decode delta for a running list that keeps `rows` of the worker
    state."""
    return ModelInputsDelta(indices=torch.tensor(rows, dtype=torch.long),
                            block_offsets=torch.zeros(len(rows), 4, dtype=torch.long),
                            indice_cpu=np.array(rows, dtype=np.int64),
                            max_q_seqlen=1,
                            max_kv_seqlen=1000,
                            sum_kv_seqlen=1000 * len(rows))


def _merge_ar(steps, inputs, next_token_ids, num_appendable):
    steps.merge_prefill(inputs, ARExtraInputs(), _ar_stopping(num_appendable), _sampling(num_appendable),
                        torch.tensor(next_token_ids), inputs.model_metas, None)


def test_ar_scoring_then_generation_keeps_the_generation_row():
    steps = ARStepInputs()
    # Generation X finishes; the scheduler drops its stopped row with the
    # next prefill and its running list becomes empty.
    _merge_ar(steps, _prefill([4], [True]), [7], [12])
    steps.reindex(_decode_delta([]))
    assert steps.model_inputs.seq_length.numel() == 0

    # Scoring S arrives alone and is not registered by the scheduler.
    _merge_ar(steps, _prefill([5], [False]), [9], [0])
    assert steps.model_inputs.seq_length.numel() == 0
    assert steps.stopping_criteria.num_appendable_ids.numel() == 0

    # Generation G arrives while the running list is empty: no host delta.
    _merge_ar(steps, _prefill([6], [True]), [11], [12])
    steps.apply_delta(_decode_delta([0]))
    assert steps.model_inputs.history_lengths.tolist() == [6]
    assert steps.model_inputs.input_ids.tolist() == [[11]]
    assert steps.model_inputs.model_metas == [{'row': 0}]
    assert steps.stopping_criteria.num_appendable_ids.tolist() == [12]
    assert steps.sampling_delta.num_ignore_eos.tolist() == [11]


def test_ar_consecutive_scoring_retains_no_rows():
    steps = ARStepInputs()
    for tokens in (5, 7):
        _merge_ar(steps, _prefill([tokens], [False]), [tokens], [0])
        assert steps.model_inputs.seq_length.numel() == 0
        assert steps.stopping_criteria.num_appendable_ids.numel() == 0
        assert steps.sampling_delta.num_ignore_eos.numel() == 0


def test_ar_mixed_prefill_keeps_running_and_generation_rows():
    steps = ARStepInputs()
    _merge_ar(steps, _prefill([4], [True]), [7], [12])
    # R is still running, so the host sends this prefill without a delta.
    _merge_ar(steps, _prefill([5, 6], [False, True]), [9, 11], [0, 12])
    steps.apply_delta(_decode_delta([0, 1]))
    assert steps.model_inputs.history_lengths.tolist() == [4, 106]
    assert steps.model_inputs.input_ids.tolist() == [[7, 11]]
    assert steps.model_inputs.model_metas == [{'row': 0}, {'row': 1}]
    assert steps.stopping_criteria.num_appendable_ids.tolist() == [12, 12]
    assert steps.sampling_delta.num_ignore_eos.tolist() == [11, 11]


def test_ar_keeps_every_row_when_all_decode():
    inputs = _prefill([4, 1], [True, True])
    assert inputs.decode_indices is None
    steps = ARStepInputs()
    _merge_ar(steps, inputs, [7, 9], [1, 12])
    # A max_new_tokens=1 request stays until the scheduler drops it.
    assert steps.model_inputs.history_lengths.tolist() == [4, 101]
    steps.apply_delta(_decode_delta([1]))
    assert steps.model_inputs.history_lengths.tolist() == [101]


def test_arspec_mixed_prefill_keeps_generation_rows():
    steps = ARSpecStepInputs(_num_spec_tokens=2)
    drafts = torch.tensor([[1, 2], [3, 4]])
    inputs = _prefill([5, 6], [False, True])
    steps.merge_prefill(
        inputs,
        ARSpecExtraInputs(output_draft_token_ids=drafts, num_rejected_tokens=torch.zeros(2, dtype=torch.long)),
        ARSpecStoppingCriteria(num_appendable_ids=torch.tensor([0, 12])),
        _sampling([0, 12]),
        torch.tensor([9, 11]),
        inputs.model_metas,
        ARSpecExtraOutputs(draft_token_ids=drafts),
    )
    assert steps.model_inputs.input_ids.tolist() == [[11, 3, 4]]
    assert steps.model_inputs.history_lengths.tolist() == [106]
    assert steps.model_inputs.model_metas == [{'row': 1}]
    assert steps.extra_inputs.output_draft_token_ids.tolist() == [[3, 4]]
    assert steps.stopping_criteria.num_appendable_ids.tolist() == [12]
    assert steps.sampling_delta.num_ignore_eos.tolist() == [11]


def test_dllm_mixed_prefill_keeps_generation_rows():
    block = 4
    steps = DLLMStepInputs(_block_size=block, _dllm_mask_token=0)
    mask = torch.full((2 * block, ), consts.DLLM_UNMASKED, dtype=torch.long)
    steps.merge_prefill(
        _prefill([5, 6], [False, True]),
        DLLMExtraInputs(dllm_mask=mask),
        DLLMStoppingCriteria(num_appendable_ids=torch.tensor([0, 12]), output_start_pos=torch.tensor([5, 6])),
        SamplingInputsDelta(num_ignore_eos=torch.arange(8), random_offsets=torch.arange(8)),
        torch.arange(8),
        None,
        DLLMExtraOutputs(dllm_mask=mask),
    )
    assert steps.model_inputs.input_ids.tolist() == [[4, 5, 6, 7]]
    assert steps.model_inputs.history_lengths.tolist() == [102]
    assert steps.extra_inputs.dllm_mask.tolist() == [consts.DLLM_UNMASKED] * block
    assert steps.stopping_criteria.num_appendable_ids.tolist() == [12]
    assert steps.sampling_delta.num_ignore_eos.tolist() == [0, 1, 2, 3]
    assert steps.sampling_delta.random_offsets.tolist() == [5, 6, 7, 8]


def test_decode_selection_rides_to_device():
    inputs = _prefill([5, 6], [False, True]).to_device('cpu')

    keep = decode_row_delta(inputs)

    assert keep.indices.tolist() == [1]
    assert keep.indice_cpu.tolist() == [1]
    assert decode_row_delta(_prefill([5, 6], [True, True])) is None


def test_async_step_forwards_host_decode_selection_to_merge_prefill(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import agent as module

    dist_context = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    monkeypatch.setattr(module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist_context))
    agent = module.BaseModelAgent.__new__(module.BaseModelAgent)
    agent.rank = 0
    agent.need_output = True
    agent.dist_ctx = dist_context
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = agent.ssm_state_cursor = None
    agent.cache_config = SimpleNamespace(role=module.EngineRole.Hybrid)
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.spec_agent = SimpleNamespace(
        cache_engine=None,
        is_enabled=lambda: False,
        get_proposal_method=lambda: None,
        packed_verification=None,
        num_spec_tokens=0,
        async_model_forward=lambda inputs, extra_inputs, sampling_inputs: _async_value(extra_inputs),
        post_broadcast=lambda *_: contextlib.nullcontext(),
    )
    agent.step_inputs = ARStepInputs()
    agent.agent_strategy = SimpleNamespace(
        slice_extra_inputs=lambda extra, *_: extra,
        slice_outputs=lambda logits, seq_length: logits[seq_length.cumsum(-1) - 1],
        make_extra_outputs=lambda extra: None,
    )
    agent._prev_chunk_output = None
    outputs = []
    agent._push_output = outputs.append

    async def forward(inputs, return_logits, cache_inputs=None):
        return {'logits': torch.zeros(1, inputs.input_ids.numel(), 8), 'model_metas': inputs.model_metas}

    async def sample(last_logits, inputs, extra_inputs, sampling_inputs):
        next_token_ids = torch.zeros(inputs.seq_length.numel(), dtype=torch.long)
        return next_token_ids, None, next_token_ids, extra_inputs

    agent._async_model_forward = forward
    agent.async_sampling_logits = sample
    sampling_inputs = SimpleNamespace(stop_words=None, get_delta=lambda: _sampling([0, 12]))

    inputs = _prefill([5, 6], [False, True])
    asyncio.run(
        agent._async_step(inputs,
                          extra_inputs=ARExtraInputs(),
                          sampling_inputs=sampling_inputs,
                          stopping_criteria=_ar_stopping([0, 12])))

    assert len(outputs) == 1
    # The reply still carries every row; only the decode state drops S.
    assert outputs[0].next_token_ids.tolist() == [0, 0]
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [106]
    assert agent.step_inputs.model_inputs.model_metas == [{'row': 1}]
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.tolist() == [11]


async def _async_value(value):
    return value
