# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import pickle
from collections import deque
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pybase64
import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
from lmdeploy.serve.openai.protocol import UpdateParamsRequest
from lmdeploy.utils import FlattenedTensorBucket


@pytest.mark.parametrize('history_len', [0, 7])
@pytest.mark.parametrize('num_spec_tokens', [0, 1, 3])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is not available'))])
def test_prefill_conv_short_chunks_keep_their_own_history(monkeypatch, history_len, num_spec_tokens, device):
    import torch.nn.functional as F

    from lmdeploy.pytorch.backends import gated_delta_rule as meta_module
    from lmdeploy.pytorch.backends.cuda.causal_conv1d import CausalConv1dTilelangImpl
    from lmdeploy.pytorch.backends.cuda.utils import has_tilelang

    lengths = (1, 2, 3, 8)
    width, channels = 4, 8
    histories = [torch.arange((history_len + length) * channels, dtype=torch.float32,
                             device=device).reshape(-1, channels) / 100 + index
                 for index, length in enumerate(lengths)]
    weight = torch.arange(channels * width, dtype=torch.float32, device=device).reshape(channels, width) / 100
    state_ids = torch.tensor([3, 1, 4, 2], device=device)
    state_len = width + num_spec_tokens
    state = torch.full((5, channels, state_len), -100., device=device)
    for slot, history in zip((3, 1, 4, 2), histories):
        if history_len:
            offsets = torch.arange(history_len - width, history_len, device=device)
            if num_spec_tokens:
                state[slot, :, offsets % state_len] = history[:history_len][-width:].T
            else:
                state[slot] = history[:history_len][-width:].T
    q_lengths = torch.tensor(lengths, device=device)
    cu_seqlens = torch.cat((q_lengths.new_zeros(1), q_lengths.cumsum(0)))
    monkeypatch.setattr(meta_module, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(build_ctx=SimpleNamespace(num_spec_tokens=num_spec_tokens)))
    meta = meta_module.GatedDeltaMeta(sum(lengths), width, state_ids, SimpleNamespace(
        is_decoding=False, cu_seqlens_q=cu_seqlens, q_seqlens=q_lengths, kv_seqlens=q_lengths + history_len))
    x = torch.cat([history[history_len:] for history in histories])[None]

    def reference_conv(x, weight, bias, seq_idx, initial_states, return_final_states, activation):
        outputs = []
        start = 0
        for index, length in enumerate(lengths):
            values = torch.cat((initial_states[index], x[0, :, start:start + length]), dim=-1)
            outputs.append(F.conv1d(values[None], weight[:, None], groups=channels))
            start += length
        return torch.cat(outputs, dim=-1)

    if device == 'cuda':
        if not has_tilelang():
            pytest.skip('TileLang is not available')
        impl = CausalConv1dTilelangImpl()
    else:
        impl = object.__new__(CausalConv1dTilelangImpl)
        impl.conv1d_fn = reference_conv
    output = impl._prefill(x, weight, None, state, meta, None)
    expected_outputs = []
    for slot, history, length in zip((3, 1, 4, 2), histories, lengths):
        padded = F.pad(history.T, (width - 1, 0))
        expected_outputs.append(F.conv1d(padded[None], weight[:, None], groups=channels)[..., -length:])
        if num_spec_tokens:
            offsets = torch.arange(history_len + length - width, history_len + length, device=device)
            actual_state = state[slot, :, offsets % state_len]
        else:
            actual_state = state[slot]
        torch.testing.assert_close(actual_state, padded[:, -width:])
    torch.testing.assert_close(output, torch.cat(expected_outputs, dim=-1).transpose(1, 2))


async def _async_value(value):
    return value


def _input_logprob_model_inputs(input_ids, indices):
    size = len(input_ids)
    return ModelInputs(input_ids=torch.tensor([input_ids]),
                       seq_length=torch.tensor([size]),
                       history_lengths=torch.tensor([0]),
                       block_offsets=torch.zeros((1, 1), dtype=torch.long),
                       is_decoding=False,
                       num_ignored_history=torch.tensor([0]),
                       max_q_seqlen=size,
                       max_kv_seqlen=size,
                       sum_kv_seqlen=size,
                       logits_indices=None if indices is None else torch.tensor(indices, dtype=torch.long),
                       seq_logit_length=None if indices is None else torch.tensor([len(indices)]))


def test_get_input_logits_projects_only_selected_rows():
    vocab_size = 8
    hidden = torch.arange(18, dtype=torch.float32).reshape(1, 6, 3)
    inputs = _input_logprob_model_inputs([0, 1, 2, 3, 4, 5], [0, 1, 3, 4])
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_config = SimpleNamespace(vocab_size=vocab_size)
    calls = []

    def get_logits(values):
        calls.append(values.shape[1])
        torch.testing.assert_close(values[0], hidden[0, [0, 1, 3, 4]])
        return torch.arange(values.shape[1] * vocab_size, dtype=torch.float32).reshape(
            1, values.shape[1], vocab_size)

    agent.get_logits = get_logits
    output = agent._get_input_logits(hidden, inputs)

    assert calls == [4]
    assert output.shape == (4, vocab_size)


def test_prefill_input_logprobs_helper_is_semantic():
    agent = BaseModelAgent.__new__(BaseModelAgent)
    inputs = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    assert agent._is_prefill_input_logprobs(inputs)

    missing_lengths = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    missing_lengths.seq_logit_length = None
    assert not agent._is_prefill_input_logprobs(missing_lengths)

    decode = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    decode.is_decoding = True
    assert not agent._is_prefill_input_logprobs(decode)

    dummy = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    dummy.is_dummy = True
    assert not agent._is_prefill_input_logprobs(dummy)

    ordinary = _input_logprob_model_inputs([0, 1, 2], None)
    assert not agent._is_prefill_input_logprobs(ordinary)


@pytest.mark.parametrize('return_logits', [False, True])
def test_async_forward_returns_only_input_logits_without_sampling_policy(
        return_logits):
    vocab_size = 8
    hidden = torch.arange(9, dtype=torch.float32).reshape(1, 3, 3)
    inputs = _input_logprob_model_inputs([0, 1, 2], [1, 2])
    calls = []
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_config = SimpleNamespace(vocab_size=vocab_size)

    async def async_forward(_inputs, **kwargs):
        return {'hidden_states': [hidden]}

    def get_logits(values):
        calls.append(values.shape[1])
        return torch.zeros((1, values.shape[1], vocab_size))

    agent.async_forward = async_forward
    agent.get_logits = get_logits
    agent._postprocess_forward_output = lambda output, _inputs: output
    agent.spec_agent = SimpleNamespace(
        update_main_model_outputs=lambda *_: pytest.fail('scoring path must not enter speculative processing'))

    output = asyncio.run(agent._async_model_forward(inputs, return_logits=return_logits))

    assert calls == [2]
    assert 'input_logits' not in output
    assert output['logits'].shape == (2, vocab_size)


def test_async_forward_requires_complete_prefill_input_logprob_metadata():
    vocab_size = 8
    hidden = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3)
    inputs = _input_logprob_model_inputs([0, 1, 2, 3, 4], [0, 1])
    inputs.seq_logit_length = None
    calls = []
    agent = BaseModelAgent.__new__(BaseModelAgent)

    async def async_forward(_inputs, **kwargs):
        return {'hidden_states': [hidden]}

    def get_logits(values):
        calls.append(values.shape[1])
        return torch.zeros((1, values.shape[1], vocab_size))

    agent.async_forward = async_forward
    agent.get_logits = get_logits
    agent._postprocess_forward_output = lambda output, _inputs: output
    agent.spec_agent = SimpleNamespace(
        is_enabled=lambda: False,
        update_main_model_outputs=lambda output, _inputs:
        (output.pop('hidden_states')[0], output))

    output = asyncio.run(agent._async_model_forward(inputs, return_logits=False))

    assert calls == [5]
    assert 'input_logits' not in output
    assert output['logits'].shape == (1, 5, vocab_size)


def test_async_forward_disabled_path_keeps_one_sampling_projection():
    vocab_size = 8
    hidden = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3)
    inputs = _input_logprob_model_inputs([0, 1, 2, 3, 4], None)
    calls = []
    agent = BaseModelAgent.__new__(BaseModelAgent)

    async def async_forward(_inputs, **kwargs):
        return {'hidden_states': [hidden]}

    def get_logits(values):
        calls.append(values.shape[1])
        return torch.zeros((1, values.shape[1], vocab_size))

    agent.async_forward = async_forward
    agent.get_logits = get_logits
    agent._postprocess_forward_output = lambda output, _inputs: output
    agent.spec_agent = SimpleNamespace(
        is_enabled=lambda: False,
        update_main_model_outputs=lambda output, _inputs: (output.pop('hidden_states')[0], output))

    output = asyncio.run(agent._async_model_forward(inputs, return_logits=False))

    assert calls == [5]
    assert 'input_logits' not in output


@pytest.mark.parametrize('return_routed_experts', [False, True])
def test_scoring_step_keeps_requested_routed_experts(monkeypatch, return_routed_experts):
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    dist_context = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist_context))
    inputs = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    routes = torch.arange(6).reshape(3, 1, 2)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.spec_agent = SimpleNamespace(packed_verification=None)
    agent.rank = 0
    agent.need_output = True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = agent.ssm_state_cursor = None
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    agent._prepare_inputs_prefill = lambda inputs, _: inputs

    async def forward(inputs, **kwargs):
        return {'logits': torch.zeros(2, 3), 'all_routed_experts': routes}

    outputs = []
    agent._async_model_forward = forward
    agent._push_output = outputs.append
    sampling_inputs = SimpleNamespace(max_num_logprobs=0, logprob_extra_token_ids=None)
    asyncio.run(agent._async_step(inputs, sampling_inputs=sampling_inputs, return_routed_experts=return_routed_experts))

    output, = outputs
    assert output.logprobs.indices.flatten().tolist() == [1, 2]
    assert output.all_routed_experts is (routes if return_routed_experts else None)


@pytest.mark.parametrize('mode', ['raw_logits', 'raw_logprobs'])
@pytest.mark.parametrize('num_logprobs', [0, 1, 2])
def test_input_compaction_matches_shared_reference(mode, num_logprobs):
    inputs = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    input_logits = torch.tensor([[0.1, 0.2, 0.3, 0.4], [1.0, 0.5, -0.5, -1.0]])
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode=mode)

    outputs = agent._get_outputs_with_logprobs(input_logits, inputs, num_logprobs, model_metas=[{'meta': 1}])
    compact = outputs.logprobs

    reference = input_logits.log_softmax(-1) if mode == 'raw_logprobs' else input_logits
    targets = torch.tensor([1, 2])
    torch.testing.assert_close(compact.vals[:, 0], reference.gather(-1, targets[:, None])[:, 0])
    assert compact.indices[:, 0].tolist() == targets.tolist()
    assert compact.vals.shape == (2, num_logprobs + 1)
    assert outputs.next_token_ids.tolist() == [0]
    assert outputs.stopped.tolist() == [True]
    assert outputs.stop_pos.tolist() == [-1]
    assert outputs.model_metas == [{'meta': 1}]


def test_input_compaction_reuses_previous_chunk_last_logit_for_cross_chunk_target():
    first_inputs = _input_logprob_model_inputs([0, 1, 2], [0, 1, 2])
    first_inputs.is_chunk = True
    first_inputs.is_first_chunk = True
    first_inputs.is_last_chunk = False
    first_logits = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    agent._prev_chunk_last_logit = None

    first_outputs = agent._get_outputs_with_logprobs(first_logits, first_inputs, 0, model_metas=None)
    assert first_outputs.logprobs.indices[:, 0].tolist() == [1, 2]
    torch.testing.assert_close(agent._prev_chunk_last_logit, first_logits[-1:])

    final_inputs = _input_logprob_model_inputs([3, 4, 5], [0, 1])
    final_inputs.is_chunk = True
    final_inputs.is_first_chunk = False
    final_inputs.is_last_chunk = True
    final_logits = torch.arange(100, 116, dtype=torch.float32).reshape(2, 8)

    outputs = agent._get_outputs_with_logprobs(final_logits, final_inputs, 0, model_metas=None)
    compact = outputs.logprobs

    expected_logits = torch.cat([first_logits[-1:], final_logits], dim=0)
    assert compact.indices[:, 0].tolist() == [3, 4, 5]
    torch.testing.assert_close(compact.vals[:, 0], expected_logits.gather(-1, compact.indices.long())[:, 0])
    assert agent._prev_chunk_last_logit is None


def test_input_compaction_accepts_empty_pre_boundary_chunk():
    inputs = _input_logprob_model_inputs([0, 1, 2], [])
    inputs.is_chunk = True
    inputs.is_first_chunk = True
    inputs.is_last_chunk = False
    input_logits = torch.empty((0, 8))
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    agent._prev_chunk_last_logit = None

    outputs = agent._get_outputs_with_logprobs(input_logits, inputs, 2, model_metas=None)

    assert outputs.logprobs.vals.shape == (0, 3)
    assert outputs.logprobs.indices.shape == (0, 3)
    assert agent._prev_chunk_last_logit is None


def test_input_logprobs_append_requested_token_ids():
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    inputs = _input_logprob_model_inputs([5, 1, 2, 3], [0, 1, 2])
    logits = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    output = agent._get_outputs_with_logprobs(logits, inputs, 0, None, logprob_extra_token_ids=torch.tensor([4, 6]))
    # columns: [target, *requested ids]
    torch.testing.assert_close(output.logprobs.indices, torch.tensor([[1, 4, 6], [2, 4, 6], [3, 4, 6]],
                                                                     dtype=torch.int32))
    torch.testing.assert_close(output.logprobs.vals, logits.gather(-1, output.logprobs.indices.long()))


def test_dp_dummy_skips_input_compaction_without_sampling_inputs():
    inputs = _input_logprob_model_inputs([0], None)
    inputs.is_dummy = True
    generated = SimpleNamespace(next_token_ids=torch.tensor([0]),
                                output_token_ids=torch.tensor([[0]]),
                                logprobs=None)

    async def spec_sampling(_inputs, _extra, _sampling):
        return generated

    async def spec_forward(_inputs, extra, _sampling):
        return extra

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: True,
                                       async_sampling_logits=spec_sampling,
                                       async_model_forward=spec_forward)

    result = asyncio.run(
        agent._step_postprocess_with_output(last_logits=torch.zeros((1, 8)),
                                            logits=torch.zeros((1, 8)),
                                            inputs=inputs,
                                            sampling_inputs=None,
                                            stopping_criteria=None,
                                            model_metas=None,
                                            need_broadcast_next=False))

    assert result[-2] is generated.next_token_ids


def test_mtp_sampling_still_delegates_generated_rows():
    generated = SimpleNamespace(next_token_ids=torch.tensor([5]),
                                output_token_ids=torch.tensor([[5, 6]]),
                                logprobs='spec-generated')

    async def spec_sampling(_inputs, _extra, _sampling):
        return generated

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: True,
                                       async_sampling_logits=spec_sampling)
    result = asyncio.run(
        agent.async_sampling_logits(torch.zeros((1, 8)),
                                    _input_logprob_model_inputs([0, 1, 2], [0, 1]),
                                    SimpleNamespace(), SamplingInputs(max_num_logprobs=0)))

    assert result[0] is generated.next_token_ids
    assert result[1] == 'spec-generated'
    assert result[2] is generated.output_token_ids


def test_mtp_replayssm_commit_uses_rejection_count_not_stop_position(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.kernels.cuda import gated_delta_replayssm_spec

    calls = []

    def commit(cursor, state_offsets, seq_length, rejected, buffer_len, tmax):
        calls.append((cursor, state_offsets, seq_length, rejected, buffer_len,
                      tmax))

    monkeypatch.setattr(gated_delta_replayssm_spec,
                        'commit_gdn_replayssm_spec_cursor', commit)
    cursor = object()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_config = SimpleNamespace(enable_replayssm=True, model_paradigm='ar_spec',
                                         replayssm_buffer_len=8)
    agent.state_cache_engine = SimpleNamespace(
        named_state_caches={'gdn_replay_cursor': cursor})
    agent.spec_agent = SimpleNamespace(num_spec_tokens=3)
    inputs = SimpleNamespace(is_decoding=True,
                             is_dummy=False,
                             state_offsets=torch.tensor([2, 4]),
                             seq_length=torch.tensor([4, 4]))
    rejected = torch.tensor([0, 3])

    for stop_pos in (torch.tensor([-1, -1]), torch.tensor([0, 2])):
        extra_inputs = SimpleNamespace(num_rejected_tokens=rejected,
                                       stop_pos=stop_pos)
        agent._commit_mtp_replayssm(inputs, extra_inputs)

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert calls[0][-2:] == (8, 4)


def test_mtp_replayssm_commit_precedes_stop_processing_with_output():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    events = []
    next_token_ids = torch.tensor([5])
    output_token_ids = torch.tensor([[5, 6]])
    extra_inputs = SimpleNamespace(num_rejected_tokens=torch.tensor([1]))
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.dist_ctx = object()
    agent.async_sampling_logits = lambda *_args, **_kwargs: _async_value(
        (next_token_ids, None, output_token_ids, extra_inputs))
    agent._broadcast_next_token = lambda *_args, **_kwargs: nullcontext()
    agent._commit_mtp_replayssm = lambda *_args: events.append('commit')
    agent.agent_strategy = SimpleNamespace(
        make_extra_outputs=lambda _extra: None)
    agent.spec_agent = SimpleNamespace(
        async_model_forward=lambda *_args: _async_value(extra_inputs),
        post_broadcast=lambda *_args: nullcontext(),
        is_enabled=lambda: True)

    class _Stopping:

        def step(self, *_args, **_kwargs):
            events.append('stop')
            return torch.tensor([True]), torch.tensor([0]), self

    asyncio.run(
        agent._step_postprocess_with_output(
            last_logits=torch.zeros((1, 8)),
            logits=torch.zeros((1, 8)),
            inputs=SimpleNamespace(is_dummy=False,
                                   is_decoding=True,
                                   is_chunk=False),
            sampling_inputs=SimpleNamespace(stop_words=None),
            stopping_criteria=_Stopping(),
            model_metas=None,
            need_broadcast_next=False,
            extra_inputs=extra_inputs))

    assert events == ['commit', 'stop']


def test_mtp_replayssm_commit_runs_on_no_output_follower():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    events = []
    next_token_ids = torch.tensor([5])
    extra_inputs = SimpleNamespace(num_rejected_tokens=torch.tensor([1]),
                                   next_token_ids=next_token_ids)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 1
    agent.dist_ctx = object()
    agent._broadcast_next_token = lambda *_args, **_kwargs: nullcontext()
    agent._commit_mtp_replayssm = lambda *_args: events.append('commit')
    agent.agent_strategy = SimpleNamespace(
        make_dummy_next_token=lambda *_args: (next_token_ids, extra_inputs),
        make_extra_outputs=lambda _extra: None)
    agent.spec_agent = SimpleNamespace(
        async_model_forward=lambda *_args: _async_value(extra_inputs),
        post_broadcast=lambda *_args: nullcontext(),
        is_enabled=lambda: True)

    result = asyncio.run(
        agent._step_postprocess_without_output(
            inputs=SimpleNamespace(is_dummy=False),
            last_logits=torch.zeros((1, 8)),
            extra_inputs=extra_inputs,
            sampling_inputs=SimpleNamespace(),
            need_broadcast_next=True))

    assert events == ['commit']
    assert result[1] is next_token_ids


def test_ordinary_non_final_chunk_keeps_upstream_generated_logprob_row(monkeypatch):
    import lmdeploy.pytorch.engine.model_agent.agent as agent_module

    class _Processor:

        def __init__(self, *args, **kwargs):
            pass

        async def __call__(self, logits, *, apply_custom_processors):
            assert not apply_custom_processors
            return logits, logits

        def sampling(self, logits):
            return torch.tensor([3])

        async def accept_guided_tokens(self, token_ids):
            pass

        def compute_logprobs(self, raw_logprobs, token_ids):
            indices = token_ids[:, None]
            return raw_logprobs.gather(-1, indices), indices.to(torch.int32)

    monkeypatch.setattr(agent_module, 'FusedLogitsProcessor', _Processor)
    inputs = _input_logprob_model_inputs([0, 1, 2], [0, 1])
    inputs.is_chunk = True
    inputs.is_last_chunk = False
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    agent.guided_decoding_manager = None
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: False)
    agent.agent_strategy = SimpleNamespace(post_sampling=lambda _i, _l, ids, extra: (ids, extra))

    result = asyncio.run(
        agent.async_sampling_logits(torch.zeros((1, 8)), inputs, SimpleNamespace(),
                                    SamplingInputs(max_num_logprobs=0)))

    assert result[1] is not None


@pytest.fixture
def event_loop():
    try:
        old_loop = asyncio.get_event_loop()
    except RuntimeError:
        old_loop = None
    new_loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(new_loop)
        yield new_loop
    finally:
        pending = asyncio.all_tasks(new_loop)
        for task in pending:
            task.cancel()
        if pending:
            new_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        new_loop.run_until_complete(new_loop.shutdown_asyncgens())
        new_loop.stop()
        new_loop.close()
        asyncio.set_event_loop(old_loop)


def _make_agent_with_queues():
    """Create a minimal BaseModelAgent-like object with internal queues."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    # Bypass __init__ — we only need the queues.
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent._pre_in_que = asyncio.Queue()
    agent._in_que = asyncio.Queue()
    agent._out_que = asyncio.Queue()
    return agent


def test_prepare_inputs_prefill_keeps_chunk_model_metas_across_interleaved_prefill():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.ssm_state_cursor = None
    prev_output = {'model_metas': [{'chunk': 1}]}
    agent._prev_chunk_output = prev_output

    normal_prefill = SimpleNamespace(ssm_state_meta=None, ssm_prefill_meta=None,
                                     ssm_source_state_ids=None, is_chunk=False,
                                     is_first_chunk=False,
                                     is_last_chunk=False,
                                     model_metas=[{
                                         'normal': 1
                                     }])

    agent._prepare_inputs_prefill(normal_prefill, delta=None)

    assert agent._prev_chunk_output is prev_output
    assert normal_prefill.model_metas == [{'normal': 1}]

    middle_chunk = SimpleNamespace(is_chunk=True, is_first_chunk=False, is_last_chunk=False,
                                   model_metas=None, ssm_state_meta=None, ssm_prefill_meta=None,
                                     ssm_source_state_ids=None)

    agent._prepare_inputs_prefill(middle_chunk, delta=None)

    assert middle_chunk.model_metas == [{'chunk': 1}]
    assert agent._prev_chunk_output is prev_output


def test_prepare_inputs_prefill_final_chunk_consumes_chunk_model_metas():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.ssm_state_cursor = None
    agent._prev_chunk_output = {'model_metas': [{'chunk': 1}]}
    final_chunk = SimpleNamespace(is_chunk=True, is_first_chunk=False, is_last_chunk=True,
                                  model_metas=None, ssm_state_meta=None, ssm_prefill_meta=None,
                                     ssm_source_state_ids=None)

    agent._prepare_inputs_prefill(final_chunk, delta=None)

    assert final_chunk.model_metas == [{'chunk': 1}]
    assert agent._prev_chunk_output is None


def test_prepare_inputs_prefill_skips_delta_without_decode_state():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.ssm_state_cursor = None
    agent._prev_chunk_output = None
    reindexed = []
    agent.step_inputs = SimpleNamespace(model_inputs=None, reindex=reindexed.append)
    inputs = SimpleNamespace(is_chunk=False, is_first_chunk=False, is_last_chunk=False,
                             ssm_state_meta=None, ssm_prefill_meta=None, ssm_source_state_ids=None)

    delta = object()
    agent._prepare_inputs_prefill(inputs, delta=delta)
    assert reindexed == []

    agent.step_inputs.model_inputs = object()
    agent._prepare_inputs_prefill(inputs, delta=delta)
    assert reindexed == [delta]


def test_model_agent_reset_runtime_state_discards_decode_and_chunk_carry():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    events = []
    old_step_inputs = object()
    new_step_inputs = object()

    class _StrategyFactory:

        def build_step_inputs(self):
            events.append('build_step_inputs')
            return new_step_inputs

    class _SpecAgent:

        def reset_runtime_state(self):
            events.append('reset_spec')

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.strategy_factory = _StrategyFactory()
    agent.spec_agent = _SpecAgent()
    agent.step_inputs = old_step_inputs
    agent.ssm_state_cursor = object()
    agent._prev_chunk_output = {'model_metas': [object()]}
    agent._prev_chunk_last_logit = object()

    agent.reset_runtime_state()

    assert agent.step_inputs is new_step_inputs
    assert agent.ssm_state_cursor is None
    assert agent._prev_chunk_output is None
    assert agent._prev_chunk_last_logit is None
    assert events == ['build_step_inputs', 'reset_spec']


@pytest.mark.parametrize('graph_wrapped', [False, True])
def test_model_agent_builds_and_retains_worker_local_cache_plans(graph_wrapped):
    from lmdeploy.pytorch.config import CacheConfig, ModelConfig
    from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    request = BlockCacheRequest('operator_cache', (64, 3), torch.float16)

    class _CacheRequester(torch.nn.Module):

        def get_block_cache_requests(self, context):
            assert context.geometry.logical_block_size == 128
            assert context.geometry.kernel_block_size == 64
            return (request, )

        def bind_block_cache(self, binding: BlockCacheBinding):
            assert binding.cache_name == 'operator_cache'
            self.cache_binding = binding

    class _PatchedModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.requesters = torch.nn.ModuleList([_CacheRequester(), _CacheRequester()])

    class _GraphRunner:

        def __init__(self, model):
            self.model = model

        def get_model(self):
            return self.model

    model_config = ModelConfig(hidden_size=16,
                               num_layers=4,
                               num_attention_heads=2,
                               num_key_value_heads=2,
                               bos_token_id=1,
                               eos_token_id=[2],
                               head_dim=8,
                               use_standard_kv_cache=False)
    cache_config = CacheConfig(max_batches=1,
                               block_size=128,
                               kernel_block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.dist_config = SimpleNamespace(attn_tp=1)
    patched_model = _PatchedModel()
    agent.patched_model = _GraphRunner(patched_model) if graph_wrapped else patched_model
    agent.model_config = model_config
    agent.spec_agent = SimpleNamespace(build_cache_plan=lambda config: 128)
    agent.memdecode_agent = SimpleNamespace(build_cache_plan=lambda config: 64)

    sizes = agent.build_cache_plans(cache_config, spec_cache_config=object())

    assert sizes == (2048, 128, 64)
    assert agent._cache_plan_block_nbytes == (2048, 128)
    assert tuple(spec.name for spec in agent.block_cache_plan.tensor_specs) == ('operator_cache', )
    assert agent.block_cache_plan.tensor_specs[0].consumer_rows == (0, 1)
    assert [requester.cache_binding.consumer_row for requester in patched_model.requesters] == [0, 1]


def test_spec_model_agent_collects_cache_requests_from_graph_runner():
    from lmdeploy.pytorch.config import CacheConfig, ModelConfig
    from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    request = BlockCacheRequest('draft_cache', (64, 3), torch.float16)

    class _CacheRequester(torch.nn.Module):

        def get_block_cache_requests(self, context):
            return (request, )

        def bind_block_cache(self, binding: BlockCacheBinding):
            self.cache_binding = binding

    class _DraftModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.requester = _CacheRequester()

    class _GraphRunner:

        def __init__(self, model):
            self.model = model

        def get_model(self):
            return self.model

    model_config = ModelConfig(hidden_size=16,
                               num_layers=1,
                               num_attention_heads=2,
                               num_key_value_heads=2,
                               bos_token_id=1,
                               eos_token_id=[2],
                               head_dim=8,
                               use_standard_kv_cache=False)
    cache_config = CacheConfig(max_batches=1,
                               block_size=128,
                               kernel_block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0)
    draft_model = _DraftModel()
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.draft_context = nullcontext
    agent.draft_dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1))
    agent.proposer = SimpleNamespace(model=_GraphRunner(draft_model))
    agent.model_config = model_config

    block_nbytes = agent.build_cache_plan(cache_config)

    assert block_nbytes == 1024
    assert tuple(spec.name for spec in agent.block_cache_plan.tensor_specs) == ('draft_cache', )
    assert draft_model.requester.cache_binding.consumer_row == 0


def test_build_spec_agent_allows_guided_spec_followers_without_proposer():
    from lmdeploy.pytorch.config import BackendConfig, DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.spec_decode import build_spec_agent

    guided_manager = object()
    specdecode_config = SpecDecodeConfig(
        model='draft-model',
        method='deepseek_mtp',
        dist_config=DistConfig(),
        num_speculative_tokens=3,
    )
    spec_agent = build_spec_agent(
        specdecode_config,
        backend_config=BackendConfig(),
        dist_ctx=DistContext(rank=1, dist_config=DistConfig(tp=2)),
        inputs_strategy=None,
        agent_strategy=None,
        misc_config=None,
        device='cpu',
        guided_decoding_manager=guided_manager,
    )
    assert spec_agent.is_enabled()
    assert spec_agent.proposer is None
    assert not hasattr(spec_agent, 'rejection_sampler')
    assert not hasattr(spec_agent, 'guided_helper')


def test_build_spec_agent_shares_guided_helper_with_proposer(monkeypatch):
    import lmdeploy.pytorch.spec_decode.spec_agent as spec_agent_mod
    from lmdeploy.pytorch.config import BackendConfig, DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.spec_decode import build_spec_agent

    guided_manager = object()
    proposer = SimpleNamespace(guided_helper=None)
    rejection_sampler = object()
    monkeypatch.setattr(spec_agent_mod, 'build_specdecode_proposer', lambda *args, **kwargs: proposer)
    monkeypatch.setattr(spec_agent_mod, 'RejectionSampler', lambda *args: rejection_sampler)
    inputs_strategy = SimpleNamespace(create_make_dummy_meta=lambda model_config: None)
    specdecode_config = SpecDecodeConfig(
        model='draft-model',
        method='deepseek_mtp',
        dist_config=DistConfig(),
        num_speculative_tokens=3,
    )

    spec_agent = build_spec_agent(
        specdecode_config,
        backend_config=BackendConfig(),
        dist_ctx=DistContext(rank=0, dist_config=DistConfig(tp=2)),
        inputs_strategy=inputs_strategy,
        agent_strategy=None,
        misc_config=None,
        device='cpu',
        guided_decoding_manager=guided_manager,
    )

    assert spec_agent.proposer is proposer
    assert spec_agent.rejection_sampler is rejection_sampler
    assert spec_agent.guided_helper.manager is guided_manager
    assert proposer.guided_helper is spec_agent.guided_helper

def _make_minimal_build_agent(target_layer_ids, mask_token_id=99):
    from lmdeploy.pytorch.config import BackendConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

    spec_agent = SimpleNamespace(
        _enabled=True,
        is_enabled=lambda: True,
        method='dflash',
        specdecode_config=SimpleNamespace(target_layer_ids=target_layer_ids, mask_token_id=mask_token_id),
        num_spec_tokens=15,
    )
    spec_agent.build_model_context = lambda: BaseSpecModelAgent.build_model_context(spec_agent)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_path = 'target-model'
    agent.adapters = None
    agent.device = torch.device('cpu')
    agent.rank = 0
    agent.backend_config = BackendConfig()
    agent.model_config = SimpleNamespace(
        custom_module_map=None,
        quant_config=None,
        fp32_lm_head=False,
        state_cache_is_indexed=False,
        tie_word_embeddings=False,
        enable_replayssm=False,
        replayssm_buffer_len=16,
    )
    agent.misc_config = SimpleNamespace(
        enable_return_routed_experts=False,
        language_model_only=False,
        dllm_config=None,
        empty_init=True,
    )
    agent.need_output = False
    agent.strategy_factory = None
    agent.cache_config = SimpleNamespace(max_batches=4, kv_transfer_config=None, max_prefill_token_num=8192)
    agent.spec_agent = spec_agent
    return agent


def test_model_agent_dflash_layers_flow_through_build_context(monkeypatch):
    import lmdeploy.pytorch.engine.model_agent.agent as agent_mod

    agent = _make_minimal_build_agent(target_layer_ids=(1, 3, 5))
    captured = {}
    patched_model = object()

    def build_patched_model(model_config, device=None, build_model_ctx=None):
        captured['model_config'] = model_config
        captured['device'] = device
        captured['build_model_ctx'] = build_model_ctx
        return patched_model

    monkeypatch.setattr(agent_mod, 'build_patched_model', build_patched_model)

    agent._build_model()

    assert captured['model_config'] is agent.model_config
    assert captured['device'] == torch.device('cpu')
    spec_model_ctx = captured['build_model_ctx'].spec_model_ctx
    assert spec_model_ctx.target_aux_hidden_state_layers == (1, 3, 5)
    assert spec_model_ctx.speculative_mask_token_id == 99
    assert agent.patched_model is patched_model
    assert agent.build_model_ctx is captured['build_model_ctx']


def test_spec_agent_build_model_context_is_capability_based():
    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.method = 'qwen3_5_mtp'
    agent.specdecode_config = SimpleNamespace(target_layer_ids=None, mask_token_id=None)

    assert agent.build_model_context() == SpecModelBuildContext()

    # Model-build capabilities are propagated independently of the algorithm
    # name. Algorithm-specific parsing and validation happen upstream.
    agent.specdecode_config = SimpleNamespace(target_layer_ids=(2, 4), mask_token_id=99)
    assert agent.build_model_context() == SpecModelBuildContext(
        target_aux_hidden_state_layers=(2, 4), speculative_mask_token_id=99)

    agent.specdecode_config = None
    assert agent.build_model_context() == SpecModelBuildContext()


@pytest.mark.parametrize(
    ('is_dummy', 'expected_events'),
    [
        pytest.param(False, [
            'build_context',
            'kv_restore',
            'state_restore',
            'update_model_metas',
            'prepare_inputs',
            'model_forward',
            'kv_save',
            'state_save',
        ], id='real-forward'),
        pytest.param(True, [
            'build_context',
            'update_model_metas',
            'prepare_inputs',
            'model_forward',
        ], id='dummy-forward'),
    ],
)
def test_model_forward_orders_kv_and_state_checkpoint_copies(monkeypatch, is_dummy, expected_events):
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    events = []
    copy_calls = []
    restore_plan = torch.tensor([[1], [2]])
    save_plan = torch.tensor([[3], [4]])

    class _ContextManager:

        def build_context(self, **kwargs):
            events.append('build_context')
            return SimpleNamespace(q_seqlens=torch.tensor([1]),
                                   position_ids=torch.tensor([0]),
                                   is_model_meta_updated=False)

        def context(self, context):
            return nullcontext()

    class _Model:
        ctx_mgr = _ContextManager()

        def update_model_metas(self, **kwargs):
            events.append('update_model_metas')
            return []

        def prepare_inputs_for_generation(self, **kwargs):
            events.append('prepare_inputs')
            return {}

        def __call__(self, **kwargs):
            events.append('model_forward')
            return {'hidden_states': torch.tensor([0])}

    class _CacheEngine:
        routed_experts_cache = None
        cache_config = SimpleNamespace(quant_policy=0)
        gpu_cache = object()
        block_caches = {}

        def copy_logical_blocks(self, plan):
            copy_calls.append(('kv', plan))
            events.append('kv_restore' if plan is restore_plan else 'kv_save')

    class _StateCacheEngine:
        compact_plan = None
        state_caches = object()
        named_state_caches = {}

        def copy_slots(self, src, dst, *, checkpoint_only=False):
            assert checkpoint_only
            copy_calls.append(('state', src, dst))
            events.append('state_restore' if src == (5, ) else 'state_save')

    inputs = SimpleNamespace(
        is_dummy=is_dummy,
        ssm_state_meta=None, ssm_prefill_meta=None,
                                     ssm_source_state_ids=None,
        state_offsets=None,
        seq_length=torch.tensor([1]),
    )
    cache_inputs = CacheCheckpointInputs(
        kv_restore_plan=restore_plan,
        kv_save_plan=save_plan,
        state_restore_plan=((5, ), (6, )),
        state_save_plan=((7, ), (8, )),
    )

    monkeypatch.setattr(agent_module, 'step_ctx_manager', lambda ctx_mgr: nullcontext())
    monkeypatch.setattr(agent_module.torch.cuda, 'stream', lambda stream: nullcontext())

    agent_module.model_forward(_Model(),
                               inputs,
                               SimpleNamespace(enable_replayssm=False),
                               _CacheEngine(),
                               _StateCacheEngine(),
                               stream=object(),
                               cache_inputs=cache_inputs)

    assert events == expected_events
    if is_dummy:
        assert copy_calls == []
    else:
        assert copy_calls[0][0] == 'kv'
        assert copy_calls[0][1] is restore_plan
        assert copy_calls[1] == ('state', (5, ), (6, ))
        assert copy_calls[2][0] == 'kv'
        assert copy_calls[2][1] is save_plan
        assert copy_calls[3] == ('state', (7, ), (8, ))


def test_model_forward_r3_ignores_cuda_graph_padding(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.kernels.cuda import routed_experts as routed_module

    inputs = SimpleNamespace(
        is_dummy=False, ssm_state_meta=None, ssm_prefill_meta=None,
        seq_length=torch.ones(3, dtype=torch.long),
        history_lengths=torch.tensor([7, 15, 23]),
        block_offsets=torch.tensor([[0], [1], [2]]),
        max_q_seqlen=1,
    )
    context = SimpleNamespace(q_seqlens=inputs.seq_length,
                              q_start_loc=torch.arange(3), position_ids=torch.zeros(3),
                              is_model_meta_updated=False)
    routes = torch.zeros((3, 2, 3), dtype=torch.uint16)
    cache = torch.zeros((3, 64, 2, 3), dtype=torch.uint16)

    class Model:
        ctx_mgr = SimpleNamespace(build_context=lambda **kwargs: context,
                                  context=lambda ctx: nullcontext())

        def update_model_metas(self, **kwargs):
            return []

        def prepare_inputs_for_generation(self, **kwargs):
            return {}

        def __call__(self, **kwargs):
            # CUDA graph replay rewrites the context to the padded batch.
            context.q_seqlens = torch.ones(4, dtype=torch.long)
            context.q_start_loc = torch.arange(4)
            return {'all_routed_experts': routes}

    calls = []

    def scatter(actual_routes, actual_cache, starts, lengths, history, blocks, max_q, page_size):
        assert actual_routes is routes and actual_cache is cache
        assert lengths is inputs.seq_length
        assert lengths.numel() == history.numel() == blocks.shape[0] == 3
        torch.testing.assert_close(starts[:3], torch.arange(3))
        calls.append((max_q, page_size))

    monkeypatch.setattr(agent_module, 'step_ctx_manager', lambda ctx_mgr: nullcontext())
    monkeypatch.setattr(agent_module.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(routed_module, 'scatter_routed_experts', scatter)
    agent_module.model_forward(
        Model(), inputs, object(),
        SimpleNamespace(routed_experts_cache=cache, cache_config=SimpleNamespace(quant_policy=0, kernel_block_size=64),
                        gpu_cache=(), block_caches={}),
        SimpleNamespace(compact_plan=None, state_caches=(), named_state_caches={}),
        stream=object())
    assert calls == [(1, 64)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_model_forward_cudagraph_checkpoint_publish_restore_and_continue():
    """Exercise the production graph/model-agent/save ordering as one path."""
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.backends.gated_delta_rule import build_gated_delta_replay_state
    from lmdeploy.pytorch.consts import (
        GDN_CONV_STATE_CACHE_NAME,
        GDN_REPLAY_CHECKPOINT_CACHE_NAME,
        GDN_REPLAY_CURSOR_CACHE_NAME,
        GDN_REPLAY_D_CACHE_NAME,
        GDN_REPLAY_G_CACHE_NAME,
        GDN_REPLAY_K_CACHE_NAME,
    )
    from lmdeploy.pytorch.engine.cache_engine.state import StateCacheEngine
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent.agent import model_forward
    from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import (
        fused_recurrent_gdn_replayssm_decode,
    )
    from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin

    batch, slots, h, hv, kdim, vdim, length = 1, 4, 1, 2, 32, 48, 8
    device = torch.device('cuda')
    named_caches = {
        GDN_CONV_STATE_CACHE_NAME:
        torch.empty(1, slots, 0, device=device),
        GDN_REPLAY_CHECKPOINT_CACHE_NAME:
        torch.zeros(1, slots, hv, vdim, kdim,
                    dtype=torch.bfloat16, device=device),
        GDN_REPLAY_D_CACHE_NAME:
        torch.zeros(1, slots, hv, length, vdim,
                    dtype=torch.bfloat16, device=device),
        GDN_REPLAY_K_CACHE_NAME:
        torch.zeros(1, slots, h, length, kdim,
                    dtype=torch.bfloat16, device=device),
        GDN_REPLAY_G_CACHE_NAME:
        torch.zeros(1, slots, hv, length,
                    dtype=torch.float32, device=device),
        GDN_REPLAY_CURSOR_CACHE_NAME:
        torch.zeros(slots, 3, dtype=torch.int32, device=device),
    }

    class _ContextManager:

        def __init__(self):
            self._context = None
            self.backend_step_meta_plan = None

        def current_context(self):
            return self._context

        @contextmanager
        def context(self, context):
            previous = self._context
            self._context = context
            try:
                yield self
            finally:
                self._context = previous

        def build_context(self, inputs, **kwargs):
            q_seqlens = inputs.seq_length
            kv_seqlens = inputs.seq_length + inputs.history_lengths
            context = SimpleNamespace(
                input_ids=inputs.input_ids,
                q_seqlens=q_seqlens,
                kv_seqlens=kv_seqlens,
                q_start_loc=torch.zeros(batch, dtype=torch.long, device=device),
                block_offsets=inputs.block_offsets,
                position_ids=inputs.history_lengths[None],
                state_offsets=inputs.state_offsets,
                is_decoding=True,
                is_model_meta_updated=False,
                local_adapter_ids=None,
                enable_microbatch=False,
                ssm_state_meta=None,
                packed_q_lengths=None,
                dp_meta=None,
            )
            context.attn_metadata = SimpleNamespace(
                block_offsets=context.block_offsets,
                q_start_loc=context.q_start_loc,
                q_seqlens=q_seqlens,
                kv_seqlens=kv_seqlens,
            )
            context.global_is_decoding = lambda: True
            return context

    q_buf = torch.empty(batch, 1, h, kdim,
                        dtype=torch.bfloat16, device=device)
    k_buf = torch.empty_like(q_buf)
    v_buf = torch.empty(batch, 1, hv, vdim,
                        dtype=torch.bfloat16, device=device)
    g_buf = torch.empty(batch, 1, hv, dtype=torch.float32, device=device)
    beta_buf = torch.empty(batch, 1, hv,
                           dtype=torch.bfloat16, device=device)

    class _ToyReplayModel(torch.nn.Module, CudaGraphMixin):

        def __init__(self, ctx_mgr):
            super().__init__()
            self.ctx_mgr = ctx_mgr

        def prepare_inputs_for_generation(self, past_key_values, context, **kwargs):
            replay_state = build_gated_delta_replay_state(
                context.named_state_caches, 0, length, 1,
                context.replayssm_force_flush)
            return dict(input_ids=context.input_ids,
                        position_ids=context.position_ids,
                        past_key_values=[replay_state],
                        attn_metadata=context.attn_metadata,
                        state_ids=context.state_offsets,
                        inputs_embeds=None)

        def update_model_metas(self, **kwargs):
            return []

        def forward(self, input_ids, position_ids, past_key_values,
                    attn_metadata, **kwargs):
            del input_ids, position_ids, attn_metadata, kwargs
            replay_state = past_key_values[0]
            output, _ = fused_recurrent_gdn_replayssm_decode(
                q_buf, k_buf, v_buf, g_buf, beta_buf,
                replay_state.checkpoint, replay_state.d_ring,
                replay_state.k_ring, replay_state.g_ring,
                replay_state.cursor.packed_cursor,
                self.ctx_mgr.current_context().state_offsets,
                force_flush=replay_state.force_flush)
            return {'hidden_states': output}

    model_config = SimpleNamespace(
        vocab_size=32,
        use_mla_fp8_cache=False,
        use_flash_mla=False,
        mla_index_topk=None,
        model_paradigm='ar',
        states_shapes=[((1, ), torch.float32)],
        use_mrope=False,
        enable_replayssm=True,
        replayssm_buffer_len=length,
        block_size=16,
    )
    ctx_mgr = _ContextManager()
    toy_model = _ToyReplayModel(ctx_mgr)

    class _GraphModel:

        def __init__(self):
            self.ctx_mgr = ctx_mgr
            self.runner = None

        def update_model_metas(self, **kwargs):
            return toy_model.update_model_metas(**kwargs)

        def prepare_inputs_for_generation(self, **kwargs):
            return toy_model.prepare_inputs_for_generation(**kwargs)

        def __call__(self, **kwargs):
            if self.runner is None:
                self.runner = CUDASingleGraphRunner(
                    toy_model,
                    max_batches=batch,
                    max_tokens=batch,
                    num_blocks=1,
                    is_decoding=True,
                    decode_query_len=1,
                    pool=torch.cuda.graph_pool_handle(),
                    model_config=model_config,
                    device=device,
                    model_forward=toy_model)
                return self.runner.capture(**kwargs)
            return self.runner.forward(**kwargs)

    class _CacheEngine:
        cache_config = SimpleNamespace(quant_policy=0)
        routed_experts_cache = None
        gpu_cache = []
        block_caches = {}

        def copy_logical_blocks(self, plan):
            raise AssertionError('KV copies are not used in this regression')

    copy_events = []

    class _RecordingStateCacheEngine(StateCacheEngine):
        def copy_slots(self, sources, destinations, *, checkpoint_only=False):
            assert checkpoint_only
            super().copy_slots(sources, destinations, checkpoint_only=checkpoint_only)
            for source, destination in zip(sources, destinations):
                copy_events.append((source, destination,
                                    named_caches[GDN_REPLAY_CURSOR_CACHE_NAME]
                                    [source, 0].item()))

    graph_model = _GraphModel()
    cache_engine = _CacheEngine()
    state_cache_engine = _RecordingStateCacheEngine.__new__(
        _RecordingStateCacheEngine)
    state_cache_engine.compact_plan = None
    state_cache_engine.cache_config = SimpleNamespace(num_state_caches=slots)
    state_cache_engine._cache_tensors = list(named_caches.values())
    state_cache_engine._slot_tensors = tuple(
        (cache, 0 if name == GDN_REPLAY_CURSOR_CACHE_NAME else 1)
        for name, cache in named_caches.items())
    state_cache_engine._checkpoint_slot_tensors = state_cache_engine._slot_tensors
    state_cache_engine._named_state_caches = named_caches
    forward_stream = torch.cuda.Stream()
    reference = torch.zeros(batch, hv, vdim, kdim,
                            dtype=torch.bfloat16, device=device)

    def make_save_inputs(source: int, destination: int):
        # Exercise the low-level graph/carrier contract. Production indexed AR
        # publication is covered by test_compact_inputs_maker and test_replayssm_indexed.
        return CacheCheckpointInputs(
            state_save_plan=((source,), (destination,)),
            replayssm_force_flush=torch.tensor([True], dtype=torch.bool),
        ).to_device(device)

    def make_inputs(state_id: int, *, dummy: bool = False):
        return ModelInputs(
            input_ids=torch.zeros((1, 1), dtype=torch.long, device=device),
            seq_length=torch.ones(batch, dtype=torch.long, device=device),
            history_lengths=torch.zeros(batch, dtype=torch.long, device=device),
            block_offsets=torch.zeros((batch, 1), dtype=torch.int32, device=device),
            is_decoding=True,
            num_ignored_history=torch.zeros(batch, dtype=torch.long, device=device),
            max_q_seqlen=1,
            max_kv_seqlen=1,
            sum_kv_seqlen=1,
            is_dummy=dummy,
            state_offsets=torch.tensor([state_id], dtype=torch.long, device=device),
        )

    # Production captures decode graphs during dummy warmup with no save plan.
    model_forward(graph_model, make_inputs(-1, dummy=True), model_config,
                  cache_engine, state_cache_engine, stream=forward_stream)
    forward_stream.synchronize()

    def run_step(seed: int, state_id: int,
                 cache_inputs: CacheCheckpointInputs | None = None):
        generator = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn(q_buf.shape, generator=generator,
                        dtype=q_buf.dtype, device=device)
        k = torch.randn(k_buf.shape, generator=generator,
                        dtype=k_buf.dtype, device=device)
        v = torch.randn(v_buf.shape, generator=generator,
                        dtype=v_buf.dtype, device=device)
        g = -torch.rand(g_buf.shape, generator=generator,
                        dtype=g_buf.dtype, device=device) * 0.2
        beta = torch.sigmoid(torch.randn(beta_buf.shape, generator=generator,
                                         dtype=beta_buf.dtype, device=device))
        q_buf.copy_(q)
        k_buf.copy_(k)
        v_buf.copy_(v)
        g_buf.copy_(g)
        beta_buf.copy_(beta)
        expected, _ = fused_recurrent_gated_delta_rule(
            q.repeat_interleave(hv // h, dim=2),
            k.repeat_interleave(hv // h, dim=2),
            v,
            g=g,
            beta=beta,
            initial_state=reference,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            state_indices=torch.zeros(batch, dtype=torch.long, device=device),
            transpose_state_layout=True)
        forward_stream.wait_stream(torch.cuda.current_stream())
        output = model_forward(graph_model, make_inputs(state_id), model_config,
                               cache_engine, state_cache_engine,
                               stream=forward_stream,
                               cache_inputs=cache_inputs)
        forward_stream.synchronize()
        torch.testing.assert_close(output['hidden_states'], expected,
                                   atol=3e-2, rtol=3e-2)

    for step in range(3):
        run_step(2100 + step, 0)
    run_step(
        2103,
        0,
        make_save_inputs(0, 1))

    assert copy_events[-1] == (0, 1, 0)
    torch.testing.assert_close(
        named_caches[GDN_REPLAY_CHECKPOINT_CACHE_NAME][0, 1], reference[0],
        atol=5e-2, rtol=5e-2)

    # Restore the published tuple into a new runtime slot, then continue and
    # publish once more. The graph is reused; no recapture occurs.
    run_step(2104, 2,
             CacheCheckpointInputs(state_restore_plan=((1, ), (2, ))))
    run_step(
        2105,
        2,
        make_save_inputs(2, 3))

    assert copy_events[-2] == (1, 2, 0)
    assert copy_events[-1] == (2, 3, 0)
    assert len(graph_model.runner.meta.output_buffers) > 0
    torch.testing.assert_close(
        named_caches[GDN_REPLAY_CHECKPOINT_CACHE_NAME][0, 3], reference[0],
        atol=5e-2, rtol=5e-2)


def test_inputs_preprocess_transfers_cache_inputs_and_keeps_host_ref(monkeypatch, event_loop):
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    calls = []
    device_cache_inputs = object()

    class _HostCacheInputs:

        def to_device(self, device, non_blocking=False):
            calls.append((device, non_blocking))
            return device_cache_inputs

    class _Event:

        def record(self):
            calls.append('record')

    model_agent = _make_agent_with_queues()
    model_agent.out_stream = object()
    host_cache_inputs = _HostCacheInputs()
    monkeypatch.setattr(agent_module.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(agent_module.torch.cuda, 'Event', _Event)

    task = event_loop.create_task(model_agent._async_loop_inputs_preprocess())
    model_agent._pre_in_que.put_nowait({'cache_inputs': host_cache_inputs})
    forward_inputs = event_loop.run_until_complete(asyncio.wait_for(model_agent._in_que.get(), timeout=1))
    task.cancel()
    event_loop.run_until_complete(asyncio.gather(task, return_exceptions=True))

    transfer = forward_inputs.pop(agent_module._H2D_TRANSFER_KEY)
    assert calls == [('cuda', True), 'record']
    assert forward_inputs['cache_inputs'] is device_cache_inputs
    assert transfer.refs['cache_inputs'] is host_cache_inputs


def test_record_forward_input_stream_uses_payload_protocol():
    from lmdeploy.pytorch.engine.model_agent.agent import _record_forward_input_stream

    recorded = []

    class _CudaTensor(torch.Tensor):

        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.empty(1), False)

        @property
        def is_cuda(self):
            return True

        def record_stream(self, stream):
            recorded.append(('tensor', id(self), stream))

    class _Payload:

        def record_stream(self, stream):
            recorded.append(('payload', id(self), stream))

    stream = object()
    tensor = _CudaTensor()
    nested_tensor = _CudaTensor()
    payload = _Payload()
    cache_payload = _Payload()
    forward_inputs = {
        'inputs': payload,
        'delta': tensor,
        'cache_inputs': cache_payload,
        'unowned_container': {'tensor': nested_tensor},
    }

    _record_forward_input_stream(forward_inputs, stream)

    assert recorded == [
        ('payload', id(payload), stream),
        ('tensor', id(tensor), stream),
        ('payload', id(cache_payload), stream),
    ]


def test_record_forward_input_stream_requires_payload_protocol():
    from lmdeploy.pytorch.engine.model_agent.agent import _record_forward_input_stream

    with pytest.raises(TypeError, match=r"H2D input 'sampling_inputs'.*record_stream"):
        _record_forward_input_stream({'sampling_inputs': object()}, object())


def test_strategy_inputs_record_stream_tensor_fields():
    from lmdeploy.pytorch.engine.model_agent.agent import _record_forward_input_stream
    from lmdeploy.pytorch.strategies.ar.model_agent import ARStoppingCriteria
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    recorded = []

    class _CudaTensor(torch.Tensor):

        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.empty(1), False)

        @property
        def is_cuda(self):
            return True

        def record_stream(self, stream):
            recorded.append((id(self), stream))

    stream = object()
    extra_tensor = _CudaTensor()
    stopping_tensor = _CudaTensor()
    extra_inputs = ARSpecExtraInputs(target_logits=extra_tensor)
    stopping_criteria = ARStoppingCriteria(num_appendable_ids=stopping_tensor)

    _record_forward_input_stream(
        {
            'extra_inputs': extra_inputs,
            'stopping_criteria': stopping_criteria,
        }, stream)

    assert recorded == [
        (id(stopping_tensor), stream),
        (id(extra_tensor), stream),
    ]


def test_background_records_h2d_inputs_after_wait_and_before_forward(monkeypatch, event_loop):
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    events = []
    transfer = SimpleNamespace(event=object())
    forward_done = asyncio.Event()

    class _Stream:

        def wait_event(self, event):
            assert event is transfer.event
            events.append('wait')

    class _InputMaker:

        def __init__(self):
            self.sent = False

        async def get(self):
            if not self.sent:
                self.sent = True
                return {
                    agent_module._H2D_TRANSFER_KEY: transfer,
                    'inputs': 'device-inputs',
                }
            await asyncio.Future()

        def step(self):
            events.append('step')

    model_agent = _make_agent_with_queues()
    model_agent.stream = _Stream()
    model_agent.all_context = nullcontext
    model_agent._keep_h2d_transfer = lambda item: events.append('keep')
    model_agent._release_completed_h2d_transfers = lambda: None

    async def _async_step(**forward_inputs):
        assert forward_inputs == {'inputs': 'device-inputs'}
        events.append('forward')
        forward_done.set()

    model_agent._async_step = _async_step
    monkeypatch.setattr(agent_module, 'build_inputs_maker', lambda agent: _InputMaker())
    monkeypatch.setattr(agent_module.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(agent_module, '_record_forward_input_stream',
                        lambda inputs, stream: events.append('record'))

    task = event_loop.create_task(model_agent._async_loop_background())
    event_loop.run_until_complete(asyncio.wait_for(forward_done.wait(), timeout=1))
    assert not task.done()
    task.cancel()
    event_loop.run_until_complete(asyncio.gather(task, return_exceptions=True))

    assert events == ['keep', 'wait', 'record', 'forward', 'step']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA allocator')
def test_record_forward_input_stream_defers_origin_stream_reuse():
    from lmdeploy.pytorch.engine.model_agent.agent import _record_forward_input_stream

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    h2d_stream = torch.cuda.Stream()
    forward_stream = torch.cuda.Stream()
    h2d_event = torch.cuda.Event()
    numel = 1024 * 1024

    with torch.cuda.stream(h2d_stream):
        tensor = torch.full((numel, ), 7, dtype=torch.uint8, device='cuda')
        h2d_event.record()
    original_ptr = tensor.data_ptr()

    forward_stream.wait_event(h2d_event)
    _record_forward_input_stream({'delta': tensor}, forward_stream)
    with torch.cuda.stream(forward_stream):
        observed = torch.empty_like(tensor)
        torch.cuda._sleep(10_000_000)
        observed.copy_(tensor)

    del tensor
    with torch.cuda.stream(h2d_stream):
        replacement = torch.zeros((numel, ), dtype=torch.uint8, device='cuda')

    # A delayed host may reach this check after the consumer has finished;
    # reusing its storage is then safe. Only pending work must pin the input.
    if not forward_stream.query():
        assert replacement.data_ptr() != original_ptr
    forward_stream.synchronize()
    h2d_stream.synchronize()
    assert torch.all(observed == 7)


def test_async_model_forward_preserves_cache_inputs_through_forward_impl():
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    model_inputs = SimpleNamespace(
        is_dummy=False, is_decoding=False, logits_indices=None, seq_logit_length=None)
    cache_inputs = CacheCheckpointInputs(kv_restore_plan=torch.tensor([[1], [2]]))
    hidden_states = torch.ones(1, 1, 2)
    seen = []

    class _SpecAgent:

        def update_main_model_outputs(self, output, inputs):
            assert inputs is model_inputs
            return output['hidden_states'], output

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.memdecode_agent = None
    agent.spec_agent = _SpecAgent()
    agent._forward_impl = lambda inputs, cache_inputs=None, **_kwargs: (
        seen.append((inputs, cache_inputs)) or {
            'hidden_states': hidden_states
        })
    agent.get_logits = lambda hidden: hidden

    output = asyncio.run(agent._async_model_forward(model_inputs, return_logits=True, cache_inputs=cache_inputs))

    assert seen == [(model_inputs, cache_inputs)]
    assert output['logits'] is hidden_states


def test_non_spec_follower_postprocess_has_no_rejection_counts():
    from contextlib import nullcontext

    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    next_token = torch.tensor([7])
    extra = SimpleNamespace()

    class _AgentStrategy:

        def make_dummy_next_token(self, inputs, logits, extra_inputs):
            return next_token, extra_inputs

        def make_extra_outputs(self, extra_inputs):
            return 'extra-output'

    class _SpecAgent:

        async def async_model_forward(self, inputs, extra_inputs,
                                      sampling_inputs):
            return extra_inputs

        def post_broadcast(self, *args, **kwargs):
            return nullcontext()

        def is_enabled(self):
            return False

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 1
    agent.dist_ctx = None
    agent.agent_strategy = _AgentStrategy()
    agent.spec_agent = _SpecAgent()
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent._broadcast_next_token = lambda *args, **kwargs: nullcontext()
    inputs = SimpleNamespace(is_dummy=False)

    result = asyncio.run(agent._step_postprocess_without_output(
        inputs, torch.ones(1, 2), extra, None, need_broadcast_next=True))

    assert result == (inputs, next_token, extra, 'extra-output')


class TestDrainQueues:

    def test_drain_empty_queues(self):
        """Draining empty queues should be a no-op."""
        agent = _make_agent_with_queues()
        agent._drain_queues()
        assert agent._pre_in_que.empty()
        assert agent._in_que.empty()
        assert agent._out_que.empty()

    def test_drain_removes_all_items(self):
        """All items in every queue should be discarded."""
        agent = _make_agent_with_queues()
        for i in range(5):
            agent._pre_in_que.put_nowait(f'pre_{i}')
            agent._in_que.put_nowait(f'in_{i}')
            agent._out_que.put_nowait(f'out_{i}')

        agent._drain_queues()

        assert agent._pre_in_que.empty()
        assert agent._in_que.empty()
        assert agent._out_que.empty()

    def test_drain_skips_none_queues(self):
        """Queues that are None (before start()) should be skipped."""
        agent = _make_agent_with_queues()
        agent._pre_in_que = None
        agent._in_que = None
        # _out_que is still a real queue with items
        agent._out_que.put_nowait('stale')

        agent._drain_queues()

        assert agent._out_que.empty()

    def test_drain_prevents_stale_output_after_sleep(self):
        """Stale outputs left in _out_que before sleep must not be returned by
        get_output_async after wakeup.

        This is the exact bug scenario: a prefetch forward completes
        while the engine loop is draining for sleep. The output is put
        into _out_que but never consumed. After wakeup, a new forward
        runs, and get_output_async would return the stale output
        (paired with wrong model_inputs), causing a split size error.
        """
        agent = _make_agent_with_queues()

        # Simulate stale forward data left in queues from before sleep
        agent._pre_in_que.put_nowait('stale_inputs')
        agent._in_que.put_nowait('stale_inputs_cuda')
        agent._out_que.put_nowait('stale_output')

        # Sleep drains the queues
        agent._drain_queues()

        # After wakeup, a new forward is sent
        agent._pre_in_que.put_nowait('new_inputs')

        # The stale output must be gone — only new data should exist
        assert agent._out_que.empty()
        assert agent._pre_in_que.qsize() == 1
        assert agent._pre_in_que.get_nowait() == 'new_inputs'

    def test_get_output_async_returns_new_output_after_drain(self, event_loop):
        """After drain, get_output_async should only return fresh outputs.

        We use a simple wrapper that reads from _out_que directly, since the real get_output_async expects (output,
        cuda_event) tuples which require a GPU.
        """

        async def _read_queue(q):
            return await asyncio.wait_for(q.get(), timeout=1.0)

        agent = _make_agent_with_queues()

        # Stale output from before sleep
        agent._out_que.put_nowait('stale')

        # Drain (simulates sleep)
        agent._drain_queues()

        # Fresh output from post-wakeup forward
        agent._out_que.put_nowait('fresh')

        result = event_loop.run_until_complete(_read_queue(agent._out_que))
        assert result == 'fresh'

    def test_drain_only_removes_current_items(self):
        """Items added after drain should not be affected."""
        agent = _make_agent_with_queues()
        agent._out_que.put_nowait('old')

        agent._drain_queues()

        agent._out_que.put_nowait('new')
        assert agent._out_que.qsize() == 1
        assert agent._out_que.get_nowait() == 'new'


class TestDPForwardInputsMaker:

    @pytest.mark.parametrize('num_spec_tokens', [0, 3])
    @pytest.mark.parametrize('compact', [False, True])
    def test_dummy_uses_current_metadata_after_kv_wakeup(self, monkeypatch, num_spec_tokens, compact):
        from lmdeploy.pytorch.disagg.config import EngineRole
        from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
        from lmdeploy.pytorch.strategies.ar.model_inputs import ARModelInputsStrategy
        from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy

        strategy = (ARSpecModelInputsStrategy(num_spec_tokens) if num_spec_tokens else ARModelInputsStrategy())
        config = SimpleNamespace(states_shapes=[(1,)], use_mrope=False, vocab_size=16)
        agent = SimpleNamespace(model_config=config,
                                cache_config=SimpleNamespace(role=EngineRole.Hybrid, max_batches=8),
                                inputs_strategy=strategy, device='cpu',
                                _pre_in_que=asyncio.Queue(), _in_que=asyncio.Queue(),
                                dist_ctx=SimpleNamespace(dist_config=SimpleNamespace(enable_microbatch=False)),
                                spec_agent=Mock())
        agent.spec_agent.is_enabled.return_value = bool(num_spec_tokens)
        BaseModelAgent.set_model_config(agent, config)
        monkeypatch.setattr(torch.cuda, 'Event', Mock(return_value=Mock()))
        maker = DPForwardInputsMaker(agent)
        assert maker._make_dummy_forward_inputs()['inputs'].ssm_state_meta is None
        extra = Mock(wraps=strategy.make_dummy_extra_inputs)
        monkeypatch.setattr(strategy, 'make_dummy_extra_inputs', extra)

        for _ in range(2):
            old_meta = agent.make_dummy_meta
            # KV wakeup replaces metadata; cache construction then binds the bank width.
            BaseModelAgent.set_model_config(agent, config)
            assert agent.make_dummy_meta is not old_meta
            agent.make_dummy_meta.compact_bank_width = num_spec_tokens + 1 if compact else 0
            forward = maker._make_dummy_forward_inputs()
            inputs = forward['inputs']
            assert inputs.is_dummy
            assert (inputs.ssm_state_meta is not None) == compact
            assert extra.call_args.kwargs['meta'] is agent.make_dummy_meta
            assert forward['return_logits'] == bool(num_spec_tokens)


    @staticmethod
    def _make_ready_event():

        class _ReadyEvent:

            def query(self):
                return True

        return _ReadyEvent()

    @staticmethod
    def _make_maker(is_sleeping=False, dummy_forward_inputs=None):
        from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker

        maker = DPForwardInputsMaker.__new__(DPForwardInputsMaker)
        maker.model_agent = SimpleNamespace(state=SimpleNamespace(is_sleeping=is_sleeping))
        maker._pre_in_que = asyncio.Queue()
        maker._in_que = asyncio.Queue()
        maker._ready_event = TestDPForwardInputsMaker._make_ready_event()

        maker.dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1), attn_tp_group=None)

        def _make_dummy_forward_inputs():
            if dummy_forward_inputs is not None:
                return dummy_forward_inputs
            raise AssertionError('pending real input must not be replaced with a dummy')

        maker._make_dummy_forward_inputs = _make_dummy_forward_inputs
        return maker

    def test_get_waits_for_queued_preprocess_input(self):
        async def _run():
            maker = self._make_maker()
            maker._pre_in_que.put_nowait({'inputs': 'queued'})

            task = asyncio.create_task(maker.get())
            await asyncio.sleep(0.01)
            assert not task.done()

            real_inputs = {'inputs': 'real'}
            maker._pre_in_que.get_nowait()
            maker._in_que.put_nowait(real_inputs)

            assert await asyncio.wait_for(task, timeout=1.0) is real_inputs

        asyncio.run(_run())

    def test_get_yields_for_worker_forward_rpc_before_dummy(self):

        async def _run():
            maker = self._make_maker()
            real_inputs = {'inputs': 'real'}

            async def _enqueue_after_model_agent_yields():
                await asyncio.sleep(0)
                maker._pre_in_que.put_nowait({'inputs': 'queued'})
                await asyncio.sleep(0)
                maker._pre_in_que.get_nowait()
                maker._in_que.put_nowait(real_inputs)

            enqueue_task = asyncio.create_task(_enqueue_after_model_agent_yields())

            assert await asyncio.wait_for(maker.get(), timeout=1.0) is real_inputs
            await asyncio.wait_for(enqueue_task, timeout=1.0)

        asyncio.run(_run())

    def test_get_uses_dummy_for_sleeping_preprocess_queue(self):
        async def _run():
            dummy_inputs = {'inputs': 'sleep_dummy'}
            maker = self._make_maker(is_sleeping=True, dummy_forward_inputs=dummy_inputs)
            maker._pre_in_que.put_nowait({'inputs': 'stale'})

            assert await asyncio.wait_for(maker.get(), timeout=1.0) is dummy_inputs
            assert maker._pre_in_que.qsize() == 1
            assert maker._in_que.qsize() == 0

        asyncio.run(_run())

    def test_get_uses_dummy_for_sleeping_ready_queue(self):
        async def _run():
            dummy_inputs = {'inputs': 'sleep_dummy'}
            maker = self._make_maker(is_sleeping=True, dummy_forward_inputs=dummy_inputs)
            maker._in_que.put_nowait({'inputs': 'stale_ready'})

            assert await asyncio.wait_for(maker.get(), timeout=1.0) is dummy_inputs
            assert maker._pre_in_que.qsize() == 0
            assert maker._in_que.qsize() == 1

        asyncio.run(_run())

    @pytest.mark.parametrize('sleeping', [(True, False), (False, True), (True, True), (False, False)])
    def test_sleep_transition_keeps_attention_tp_collective_order(self, monkeypatch, sleeping):
        from lmdeploy.pytorch.engine.model_agent import inputs_maker as module

        async def _run():
            pending = []
            calls = []
            group = object()

            def all_reduce(value, op, group, async_op):
                assert group is makers[0].dist_ctx.attn_tp_group.cpu_group
                assert op == module.dist.ReduceOp.SUM and async_op
                future = asyncio.get_running_loop().create_future()
                calls.append(value.tolist())
                pending.append((value, future))
                if len(pending) == 2:
                    total = sum(x for x, _ in pending)
                    for output, ready in pending:
                        output.copy_(total)
                        ready.set_result(None)
                    pending.clear()
                return SimpleNamespace(get_future=lambda: SimpleNamespace(done=future.done, wait=future.result))

            monkeypatch.setattr(module.dist, 'all_reduce', all_reduce)
            dummy = {'inputs': 'sleep_dummy'}
            makers = [self._make_maker(is_sleeping=state, dummy_forward_inputs=dummy) for state in sleeping]
            real = {'inputs': 'real'}
            for maker in makers:
                maker.dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=2),
                                                 attn_tp_group=SimpleNamespace(cpu_group=group))
            # Rank 1 already has ready data while rank 0 is still waiting for
            # its forward RPC. A sleeping peer must neither skip TP agreement
            # nor force the awake rank to wait for stale local input.
            makers[1]._in_que.put_nowait(real)
            tasks = [asyncio.create_task(m.get()) for m in makers]
            if not any(sleeping):
                while len(calls) < 2:
                    await asyncio.sleep(0)
                makers[0]._in_que.put_nowait(real)
            result = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
            assert len(calls) == 2
            assert result == ([dummy, dummy] if any(sleeping) else [real, real])
            assert makers[1]._in_que.qsize() == int(sleeping[1])

        asyncio.run(asyncio.wait_for(_run(), timeout=2.0))

    def test_get_attaches_dummy_inputs_to_connector_only_step(self):
        async def _run():
            metadata = object()
            cache_inputs = None
            connector_inputs = {
                'inputs': None,
                'delta': None,
                'extra_inputs': None,
                'return_logits': False,
                'kv_connector_metadata': metadata,
                'cache_inputs': cache_inputs,
            }
            dummy_inputs = {
                'inputs': 'connector_dummy',
                'extra_inputs': 'dummy_extra',
                'return_logits': True,
            }
            maker = self._make_maker(dummy_forward_inputs=dummy_inputs)
            maker._in_que.put_nowait(connector_inputs)

            result = await asyncio.wait_for(maker.get(), timeout=1.0)

            assert result is connector_inputs
            assert result['inputs'] == 'connector_dummy'
            assert result['extra_inputs'] == 'dummy_extra'
            assert result['return_logits'] is True
            assert result['kv_connector_metadata'] is metadata
            assert result['cache_inputs'] is cache_inputs

        asyncio.run(_run())


class TestDPForwardMeta:

    def test_field_names_follow_enabled_features(self):
        from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta

        assert DPForwardMeta.field_names(is_spec_enabled=False, is_microbatch_enabled=False) == (
            'is_decoding',
            'is_dummy',
            'num_tokens',
            'is_sleeping',
            'batch_size',
            'max_kv_seqlen',
        )
        assert DPForwardMeta.field_names(is_spec_enabled=True, is_microbatch_enabled=False) == (
            'is_decoding',
            'is_dummy',
            'num_tokens',
            'is_sleeping',
            'batch_size',
            'max_kv_seqlen',
            'draft_num_tokens',
        )
        assert DPForwardMeta.field_names(is_spec_enabled=False, is_microbatch_enabled=True) == (
            'is_decoding',
            'is_dummy',
            'num_tokens',
            'is_sleeping',
            'batch_size',
            'max_kv_seqlen',
            'enable_microbatch',
        )

    def test_values_omit_disabled_optional_fields(self):
        from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta

        meta = DPForwardMeta(is_decoding=True,
                             is_dummy=False,
                             num_tokens=8,
                             is_sleeping=True,
                             batch_size=2,
                             max_kv_seqlen=2051,
                             draft_num_tokens=7,
                             enable_microbatch=True)

        assert meta.values(is_spec_enabled=False, is_microbatch_enabled=False) == [1, 0, 8, 1, 2, 2051]
        assert meta.values(is_spec_enabled=True, is_microbatch_enabled=False) == [1, 0, 8, 1, 2, 2051, 7]
        assert meta.values(is_spec_enabled=False, is_microbatch_enabled=True) == [1, 0, 8, 1, 2, 2051, 1]
        assert meta.values(is_spec_enabled=True, is_microbatch_enabled=True) == [1, 0, 8, 1, 2, 2051, 7, 1]

    def test_gathered_meta_deserializes_named_columns(self):
        from lmdeploy.pytorch.engine.model_agent.dp_utils import GatheredDPForwardMeta

        values = torch.tensor([
            [1, 0, 8, 0, 2, 2051, 7, 1],
            [1, 0, 6, 1, 3, 2052, 6, 1],
        ])
        gathered = GatheredDPForwardMeta.from_values(values, is_spec_enabled=True, is_microbatch_enabled=True)

        assert gathered.global_is_decoding is True
        assert gathered.is_all_dummy is False
        assert gathered.is_all_sleeping is False
        assert gathered.all_num_tokens == [8, 6]
        assert gathered.all_batch_sizes == [2, 3]
        assert gathered.all_draft_num_tokens == [7, 6]
        assert int(gathered.max_kv_seqlen.max()) == 2052
        assert gathered.global_enable_microbatch is True

    def test_gathered_meta_supports_base_schema(self):
        from lmdeploy.pytorch.engine.model_agent.dp_utils import GatheredDPForwardMeta

        values = torch.tensor([
            [1, 1, 4, 1, 2, 0],
            [0, 1, 5, 1, 1, 0],
        ])
        gathered = GatheredDPForwardMeta.from_values(values, is_spec_enabled=False, is_microbatch_enabled=False)

        assert gathered.global_is_decoding is False
        assert gathered.is_all_dummy is True
        assert gathered.is_all_sleeping is True
        assert gathered.all_num_tokens == [4, 5]
        assert gathered.all_batch_sizes == [2, 1]
        assert gathered.draft_num_tokens is None
        assert gathered.enable_microbatch is None


class TestResetGraphRunner:

    def test_model_agent_reset_graph_runner_uses_all_context(self):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        events = []

        class _PatchedModel:

            def reset(self):
                events.append('main_reset')

        class _SpecAgent:

            def reset_graph_runner(self):
                events.append('spec_reset')

        class _MemDecodeAgent:

            def reset_graph_runner(self):
                events.append('memdecode_reset')

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(compact_state_capacity=None, kv_transfer_config=None)
        agent.patched_model = _PatchedModel()
        agent.spec_agent = _SpecAgent()
        agent.memdecode_agent = _MemDecodeAgent()
        agent._prev_chunk_output = {'model_metas': object()}
        agent._prev_chunk_last_logit = torch.ones(1, 2)

        @contextmanager
        def _all_context():
            events.append('enter_all_context')
            yield
            events.append('exit_all_context')

        agent.all_context = _all_context

        agent.reset_graph_runner()

        assert events == [
            'enter_all_context',
            'main_reset',
            'spec_reset',
            'memdecode_reset',
            'exit_all_context',
        ]
        assert agent._prev_chunk_output is None
        assert agent._prev_chunk_last_logit is None

    @pytest.mark.parametrize(
        'is_sleeping,prefill_token_sizes,expected_warmup',
        [
            (False, [512], True),
            (False, [], False),
            (True, [512], False),
        ],
        ids=['awake-piecewise', 'awake-without-piecewise', 'sleeping-piecewise'],
    )
    def test_completed_distributed_update_refreshes_awake_piecewise_graphs(
            self, monkeypatch, is_sleeping, prefill_token_sizes, expected_warmup):
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromDistributedRequest

        events = []
        model = object()
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(compact_state_capacity=None, kv_transfer_config=None)
        agent.model_config = SimpleNamespace(
            quant_config=SimpleNamespace(quant_method=None, group_size=None, load_normalize=lambda: False))
        agent._ct_normalize_state = None
        agent._gptq_normalize_state = None
        agent._model_update_group = {'update': object()}
        agent.patched_model = SimpleNamespace(
            get_model=lambda: model,
            get_prefill_warmup_token_sizes=lambda: prefill_token_sizes,
        )
        agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
        agent.spec_agent._enabled = False
        agent.state = SimpleNamespace(is_sleeping=is_sleeping)
        agent.all_context = nullcontext
        agent.reset_graph_runner = lambda: events.append('reset')
        agent.warmup = lambda: events.append('warmup')

        monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('synchronize'))
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('empty_cache'))
        monkeypatch.setattr(
            'lmdeploy.pytorch.engine.model_agent.agent.process_weights_after_loading',
            lambda updated_model: events.append(('finalize', updated_model)),
        )

        request = UpdateWeightsFromDistributedRequest(
            names=[],
            dtypes=[],
            shapes=[],
            group_name='update',
            finished=True,
        )
        result = agent.update_weights_from_distributed(request)

        expected = [('finalize', model), 'synchronize', 'reset']
        if expected_warmup:
            expected.append('warmup')
        expected.append('empty_cache')
        assert result == (True, 'Succeeded to update parameter online.')
        assert events == expected

    def test_spec_agent_reset_graph_runner_uses_draft_context(self):
        from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

        events = []

        class _Model:

            def reset(self):
                events.append('reset')

        agent = SpecModelAgent.__new__(SpecModelAgent)
        agent.packed_verification = None
        agent.proposer = type('Proposer', (), {'model': _Model()})()

        @contextmanager
        def _draft_context():
            events.append('enter_draft_context')
            yield
            events.append('exit_draft_context')

        agent.draft_context = _draft_context

        agent.reset_graph_runner()

        assert events == [
            'enter_draft_context',
            'reset',
            'exit_draft_context',
        ]


class TestModelAgentWakeup:

    @staticmethod
    def _make_level2_agent(rebuilt_block_nbytes, compact=False):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        events = []
        cache_config = object()
        spec_cache_config = object()

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(0, device='meta'))

        class _GraphRunner:

            def __init__(self, model):
                self.model = model

            def get_model(self):
                return self.model

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = None
        agent.patched_model = _GraphRunner(_Model())
        agent.spec_agent = SimpleNamespace(get_model=lambda: None, cache_config=spec_cache_config)
        agent.cache_config = cache_config
        agent.misc_config = SimpleNamespace(empty_init=False)
        agent._cache_plan_block_nbytes = (256, 128)

        def _build_model():
            events.append('build_model')
            agent.patched_model = _Model()

        def _build_cache_plans(received_cache_config, received_spec_cache_config):
            events.append(('build_cache_plans', received_cache_config, received_spec_cache_config))
            agent._cache_plan_block_nbytes = rebuilt_block_nbytes
            target_nbytes, spec_nbytes = rebuilt_block_nbytes
            return (target_nbytes, spec_nbytes, 0, 4096) if compact else (target_nbytes, spec_nbytes, 0)

        agent.build_model = _build_model
        agent.build_cache_plans = _build_cache_plans
        agent.build_graph_runner = lambda: events.append('build_graph_runner')
        return agent, events, cache_config, spec_cache_config

    @pytest.mark.parametrize('compact', [False, True])
    def test_level2_wakeup_rebuilds_cache_plans_before_graph_runner(self, compact):
        agent, events, cache_config, spec_cache_config = self._make_level2_agent((256, 128), compact=compact)

        agent.wakeup(['weights'])

        assert events == [
            'build_model',
            ('build_cache_plans', cache_config, spec_cache_config),
            'build_graph_runner',
        ]
        assert agent.misc_config.empty_init is False

    @pytest.mark.parametrize('tags', [None, ['weights', 'kv_cache'], ['kv_cache', 'weights']])
    def test_pending_shared_commit_rejects_level2_wakeup_before_rebuilding(self, tags):
        agent, events, _, _ = self._make_level2_agent((256, 128))
        agent._rl_store_needs_commit = True

        with pytest.raises(RuntimeError, match='successful full weight commit'):
            agent.wakeup(tags)

        assert not events
        assert next(agent.patched_model.get_model().parameters()).is_meta
        agent.wakeup(['weights'])
        assert events.count('build_model') == 1
        assert agent._rl_store_needs_commit

    def test_level2_wakeup_rejects_changed_cache_block_sizes(self):
        agent, events, _, _ = self._make_level2_agent((512, 128))

        with pytest.raises(RuntimeError, match=r'expected target/draft \(256, 128\), got \(512, 128\)'):
            agent.wakeup(['weights'])

        assert 'build_graph_runner' not in events
        assert agent.misc_config.empty_init is False

    @pytest.mark.parametrize('dp', [1, 2])
    @pytest.mark.parametrize('pageable_offload', [False, True])
    def test_sleep_clears_middle_chunk_carryover_state(self, event_loop, monkeypatch, pageable_offload, dp):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState
        from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

        events = []

        class _Moveable:

            def __init__(self, name):
                self.name = name

            def to(self, *args, **kwargs):
                assert torch.is_inference_mode_enabled()
                events.append((self.name, 'to', args, kwargs))
                return self

            def modules(self):
                # The sleep release walk probes modules for TM hooks.
                return iter(())

        class _PatchedModel:

            def __init__(self):
                self.model = _Moveable('main_model')

            def reset(self):
                events.append('main_reset')

            def get_model(self):
                return self.model

        class _SpecGraphRunner:

            def __init__(self):
                self.model = _Moveable('spec_model')

            def reset(self):
                events.append('spec_reset')

            def get_model(self):
                return self.model

        class _StrategyFactory:

            def build_step_inputs(self):
                events.append('build_step_inputs')
                return {'fresh': 'step_inputs'}

        spec_agent = SpecModelAgent.__new__(SpecModelAgent)
        spec_agent.packed_verification = None
        spec_agent.proposer = type('Proposer', (), {'model': _SpecGraphRunner()})()
        spec_agent.proposer.model.model.prefer_pageable_cpu_offload = pageable_offload
        spec_agent.cache_engine = object()

        @contextmanager
        def _draft_context():
            events.append('enter_draft_context')
            yield
            events.append('exit_draft_context')

        spec_agent.draft_context = _draft_context

        model_agent = BaseModelAgent.__new__(BaseModelAgent)
        model_agent.state = SleepWakeupState()
        model_agent.dist_config = SimpleNamespace(dp=dp)
        model_agent.memdecode_agent = None
        model_agent.kv_connector = None
        model_agent.pd_runtime = None
        model_agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        model_agent.cache_engine = object()
        model_agent.state_cache_engine = object()
        model_agent.patched_model = _PatchedModel()
        model_agent.spec_agent = spec_agent
        model_agent.strategy_factory = _StrategyFactory()
        model_agent.step_inputs = {'stale': 'step_inputs'}
        model_agent._prev_chunk_output = {'model_metas': object()}
        model_agent._prev_chunk_last_logit = torch.ones(1, 2)
        model_agent._pre_in_que = asyncio.Queue()
        model_agent._in_que = asyncio.Queue()
        model_agent._out_que = asyncio.Queue()
        model_agent._pending_h2d_transfers = deque()
        model_agent._pre_in_que.put_nowait('stale_middle_chunk_input')
        model_agent._in_que.put_nowait('stale_middle_chunk_cuda_input')
        model_agent._out_que.put_nowait('stale_middle_chunk_output')
        model_agent._update_params_ipc_tensor = object()
        model_agent._update_params_ipc_event = object()

        @contextmanager
        def _all_context():
            events.append('enter_all_context')
            yield
            events.append('exit_all_context')

        model_agent.all_context = _all_context
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('cuda_synchronize'))
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('cuda_empty_cache'))

        task = event_loop.create_task(model_agent.sleep(level=1))
        if dp > 1:
            event_loop.run_until_complete(asyncio.sleep(0))
            assert model_agent.state.is_sleeping and not task.done()
            assert not torch.is_inference_mode_enabled()
            model_agent.state.to_sleep.set()
        event_loop.run_until_complete(task)
        assert not torch.is_inference_mode_enabled()

        assert model_agent._prev_chunk_output is None
        assert model_agent._prev_chunk_last_logit is None
        assert model_agent.step_inputs == {'fresh': 'step_inputs'}
        assert model_agent.cache_engine is None
        assert model_agent.state_cache_engine is None
        assert spec_agent.cache_engine is None
        assert model_agent._pre_in_que.empty()
        assert model_agent._in_que.empty()
        assert model_agent._out_que.empty()
        assert model_agent._update_params_ipc_tensor is None
        assert model_agent._update_params_ipc_event is None
        assert 'main_reset' in events
        assert 'spec_reset' in events
        assert 'build_step_inputs' in events
        moves = [event for event in events if isinstance(event, tuple) and len(event) == 4 and event[1] == 'to']
        assert len(moves) == 2
        assert all(event[3] == dict(device='cpu', non_blocking=not pageable_offload) for event in moves)

    def test_sleep_wakeup_wires_tm_release_around_the_model_move(self, event_loop, monkeypatch):
        """TM layers release before ``Module.to`` on sleep and re-pack after it
        on wakeup.

        The packed native handle cannot move with the model, so it must be freed while every engine stream is quiet
        (after the graph runner reset, before the move) and re-packed only once the parameters are back on the device.
        """
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState

        events = []

        class _TmLayer:

            def sleep_release(self, level):
                events.append(('layer_sleep_release', level))

            def sleep_wakeup(self):
                events.append('layer_sleep_wakeup')

        class _Moveable:

            def __init__(self, name, layer=None):
                self.name = name
                self._layer = layer

            def to(self, *args, **kwargs):
                events.append((self.name, 'to'))
                return self

            def modules(self):
                return iter(() if self._layer is None else (self._layer, ))

            def parameters(self):
                # wakeup() reads the device of the first parameter.
                return iter([SimpleNamespace(device=SimpleNamespace(type='cpu'))])

        layer = _TmLayer()
        spec_layer = _TmLayer()

        class _PatchedModel:

            def __init__(self):
                self.model = _Moveable('main_model', layer)

            def reset(self):
                events.append('main_reset')

            def get_model(self):
                return self.model

        model_agent = BaseModelAgent.__new__(BaseModelAgent)
        model_agent.state = SleepWakeupState()
        model_agent.dist_config = SimpleNamespace(dp=1)
        model_agent.memdecode_agent = None
        model_agent.kv_connector = None
        model_agent.pd_runtime = None
        model_agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        model_agent.cache_engine = object()
        model_agent.state_cache_engine = object()
        model_agent.patched_model = _PatchedModel()
        model_agent.spec_agent = SimpleNamespace(
            get_model=lambda: _Moveable('spec_model', spec_layer),
            reset_graph_runner=lambda: events.append('spec_reset'),
            cache_engine=None)
        model_agent.strategy_factory = SimpleNamespace(build_step_inputs=lambda: {})
        model_agent.reset_runtime_state = lambda: events.append('reset_runtime_state')
        model_agent.step_inputs = {'stale': 'step_inputs'}
        model_agent._prev_chunk_output = None
        model_agent._prev_chunk_last_logit = None
        model_agent._pre_in_que = asyncio.Queue()
        model_agent._in_que = asyncio.Queue()
        model_agent._out_que = asyncio.Queue()
        model_agent._pending_h2d_transfers = deque()
        model_agent._update_params_ipc_tensor = None
        model_agent._update_params_ipc_event = None

        @contextmanager
        def _all_context():
            yield

        model_agent.all_context = _all_context
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)

        event_loop.run_until_complete(model_agent.sleep(level=1))
        assert events.index(('layer_sleep_release', 1)) < events.index(('main_model', 'to'))
        assert events.index(('layer_sleep_release', 1)) < events.index(('spec_model', 'to'))

        events.clear()
        model_agent.wakeup(tags=['weights'])
        assert events.index(('main_model', 'to')) < events.index('layer_sleep_wakeup')
        assert events.index(('spec_model', 'to')) < events.index('layer_sleep_wakeup')

    @pytest.mark.parametrize('empty_init', [False, True])
    def test_dp_kv_cache_wakeup_warms_before_releasing_forward_task(self, empty_init):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState

        events = []

        model_agent = BaseModelAgent.__new__(BaseModelAgent)
        model_agent.state = SleepWakeupState(is_sleeping=True)
        if empty_init:
            model_agent.state.to_sleep.set()
        model_agent.dist_config = SimpleNamespace(dp=2)
        model_agent.memdecode_agent = None
        model_agent.patched_model = SimpleNamespace(get_model=lambda: object())
        model_agent.build_cache_engine = lambda: events.append('build_cache_engine')

        def _warmup():
            events.append(('warmup', model_agent.state.is_sleeping, model_agent.state.to_wakeup.is_set()))

        model_agent.warmup = _warmup

        model_agent.wakeup(['kv_cache'])

        assert model_agent.state.is_sleeping is False
        assert not model_agent.state.to_sleep.is_set()
        assert model_agent.state.to_wakeup.is_set()
        assert events == [
            'build_cache_engine',
            ('warmup', True, False),
        ]


class TestCheckpointEngineWeightUpdate:

    @staticmethod
    def _make_agent(events):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        class _Module:

            def update_weights(self):
                events.append('module_update_weights')

        class _Model:

            def parameters(self):
                yield SimpleNamespace(device=torch.device('cuda'))

            def load_weights(self, weights):
                events.append(('load_weights', [name for name, _ in weights]))

            def named_modules(self):
                return [('', self), ('linear', _Module())]

        class _PatchedModel:

            def __init__(self):
                self.model = _Model()

            def get_model(self):
                return self.model

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(compact_state_capacity=None, kv_transfer_config=None)
        agent.model_config = SimpleNamespace(
            quant_config=SimpleNamespace(quant_method=None, group_size=None, load_normalize=lambda: False))
        agent._ct_normalize_state = None
        agent._gptq_normalize_state = None
        agent.patched_model = _PatchedModel()
        agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
        agent.spec_agent._enabled = False
        agent.memdecode_agent = None
        agent._checkpoint_engine_zmq_ctx = None
        agent.state = SimpleNamespace(is_sleeping=True)

        @contextmanager
        def _all_context():
            yield

        agent.all_context = _all_context
        agent.reset_graph_runner = lambda: events.append('reset_graph_runner')
        return agent

    @pytest.mark.parametrize('store,version,fail', [
        (False, None, None), (True, None, None), (True, 'step-42', None),
        (True, 'step-42', 'no-callback'), (True, 'step-42', 'empty-bucket'),
        (True, 'step-42', 'transfer'), (True, 'step-42', 'last-bucket'), (True, 'step-42', 'graph'),
    ])
    @pytest.mark.parametrize('shared', [False, True])
    def test_update_receives_buckets_and_finalizes_once(self, monkeypatch, store, version, fail, shared):
        from lmdeploy.pytorch.engine.model_agent import agent as agent_module
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

        events = []
        agent = self._make_agent(events)

        extra = {'rl_weight_versioning': True, 'rl_share_across_engines': shared, 'weight_version': 'previous'}
        if store:
            agent.cache_config.kv_transfer_config = SimpleNamespace(kv_connector='MooncakeStoreConnector',
                                                                    kv_connector_extra_config=extra)
            agent.kv_connector = None
            agent.dist_config = SimpleNamespace(world_size=1)
            agent.dist_ctx = SimpleNamespace(rank=0)
        context = object()
        agent._checkpoint_engine_zmq_ctx = context

        def _update_weights_from_ipc(zmq_ctx, zmq_handle, device_id, *, run, post_hook):
            events.append(('receiver', zmq_ctx.context if store else zmq_ctx, zmq_handle, device_id))
            if fail == 'no-callback':
                return
            if fail == 'empty-bucket':
                run([])
                return
            if fail == 'last-bucket':
                # CE 0.4.2 may consume a final bucket error while closing its socket.
                agent.patched_model.model.load_weights = Mock(side_effect=RuntimeError('injected last-bucket failure'))
                with pytest.raises(RuntimeError, match='injected'):
                    run([('model.weight', torch.ones(1))])
            else:
                run([('model.weight', torch.ones(1))])
            if store:
                assert not agent.can_reuse_weight_version('previous')
            if fail == 'transfer':
                raise RuntimeError('injected transfer failure after a bucket')
            if fail == 'graph':
                agent.reset_graph_runner = Mock(side_effect=RuntimeError('injected graph failure'))
            if post_hook is not None:
                post_hook()

        modules = {
            'checkpoint_engine.worker': SimpleNamespace(update_weights_from_ipc=_update_weights_from_ipc),
        }
        monkeypatch.setattr(agent_module.importlib, 'import_module', lambda name: modules[name])
        monkeypatch.setattr(agent_module.ModelWeightLoader, '_rename_weights_iterator',
                            staticmethod(lambda weights, _model: iter(weights)))
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
        monkeypatch.setattr(torch.cuda, 'get_device_properties',
                            lambda _device: SimpleNamespace(uuid='device-uuid'))
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('synchronize'))
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('empty_cache'))
        request = UpdateWeightsFromIPCRequest(
            zmq_handles={'GPU-device-uuid': 'ipc://checkpoint-engine.sock'}, weight_version=version)

        # A CE refresh supersedes any unfinished distributed update.
        agent._pending_weight_group = 'old-group'
        success, message = agent.update_weights_from_ipc(request)
        if store:
            assert agent._pending_weight_group is None
        if fail:
            reason = 'received no tensors' if fail in ('no-callback', 'empty-bucket') else f'injected {fail} failure'
            assert not success and reason in message
            assert not agent.can_reuse_weight_version(version)
            assert extra['weight_version'] == 'previous'
            assert agent.can_reuse_weight_version('previous') == (fail in ('no-callback', 'empty-bucket'))
            assert ('module_update_weights' in events) == (fail == 'graph')
            return
        if store:
            committed = extra['weight_version']
            assert committed == version if version is not None else committed not in (None, '', 'previous')
            assert agent.can_reuse_weight_version(committed)

        assert success is True
        assert message == 'Succeeded to update weights from checkpoint-engine IPC.'
        assert agent._checkpoint_engine_zmq_ctx is context
        assert events == [
            ('receiver', context, 'ipc://checkpoint-engine.sock', 1),
            ('load_weights', ['model.weight']),
            'module_update_weights',
            'synchronize',
            'reset_graph_runner',
            'empty_cache',
        ]

    def test_rejected_update_does_not_load_weights(self, monkeypatch):
        from lmdeploy.pytorch.engine.model_agent import agent as agent_module
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

        events = []
        agent = self._make_agent(events)
        agent._checkpoint_engine_zmq_ctx = object()

        def _update_weights_from_ipc(_ctx, _handle, device_id, *, run, post_hook):
            run([('model.weight', torch.ones(1))])

        modules = {
            'checkpoint_engine.worker': SimpleNamespace(update_weights_from_ipc=_update_weights_from_ipc),
        }
        monkeypatch.setattr(agent_module.importlib, 'import_module', lambda name: modules[name])
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
        monkeypatch.setattr(torch.cuda, 'get_device_properties',
                            lambda _device: SimpleNamespace(uuid='device-uuid'))
        request = UpdateWeightsFromIPCRequest(
            zmq_handles={'GPU-device-uuid': 'ipc://checkpoint-engine.sock'})

        success, message = agent.update_weights_from_ipc(request, 'engine is awake')

        assert success is False
        assert 'engine is awake' in message
        assert not any(isinstance(event, tuple) and event[0] == 'load_weights' for event in events)

    def test_skipped_llama_weights_cannot_recover_partial_update(self, monkeypatch):
        from transformers import LlamaConfig

        from lmdeploy.pytorch.models.llama import LlamaForCausalLM

        config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2)
        model = LlamaForCausalLM(config, ctx_mgr=None, dtype=torch.float32, device=torch.device('cpu'))
        agent = self._make_agent([])
        agent.patched_model.model = model
        agent._update_params_ipc_event = None
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

        def update(weights):
            bucket = FlattenedTensorBucket(named_tensors=weights)
            agent._update_params_ipc_tensor = bucket.get_flattened_tensor()
            payload = pybase64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
            agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload,
                                                    load_format='flattened_bucket', finished=True))

        norm = model.model.norm.weight
        with pytest.raises(KeyError, match='missing'):
            update([('model.norm.weight', torch.zeros_like(norm)), ('missing', torch.ones(1))])
        assert agent.has_dirty_weight_update() and not norm.count_nonzero()
        with pytest.raises(RuntimeError, match='reload'):
            update([('model.layers.0.self_attn.rotary_emb.inv_freq', torch.ones(4))])
        assert agent.has_dirty_weight_update() and not getattr(agent, '_update_params_pending', False)
        update([('model.norm.weight', torch.ones_like(norm))])
        assert not agent.has_dirty_weight_update() and torch.all(norm == 1)


class TestMemDecodeModelAgentLifecycle:

    def _make_agent(self, enabled=True):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState

        events = []

        class _MemDecodeAgent:

            def release(self):
                events.append('memdecode_release')

            def reset_graph_runner(self):
                events.append('memdecode_reset')

        class _SpecAgent:

            def reset_graph_runner(self):
                pass

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = _MemDecodeAgent() if enabled else None
        agent.spec_agent = _SpecAgent()
        agent.state = SleepWakeupState()
        agent.dist_config = SimpleNamespace(dp=1)
        agent.patched_model = object()
        agent.kv_connector = None
        agent.pd_runtime = None
        agent.cache_engine = object()
        agent.state_cache_engine = object()
        agent._checkpoint_engine_zmq_ctx = None

        @contextmanager
        def _all_context():
            yield

        agent.all_context = _all_context
        return agent, events

    def test_sleep_raises_when_memdecode_enabled(self, event_loop):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        agent, _ = self._make_agent(enabled=True)

        with pytest.raises(NotImplementedError, match='MemDecode sleep/wakeup is not supported yet.'):
            event_loop.run_until_complete(BaseModelAgent.sleep(agent))

    def test_wakeup_raises_when_memdecode_enabled(self):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        agent, _ = self._make_agent(enabled=True)

        with pytest.raises(NotImplementedError, match='MemDecode sleep/wakeup is not supported yet.'):
            BaseModelAgent.wakeup(agent)

    def test_release_releases_memdecode_and_clears_base_resources(self, monkeypatch):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        agent, events = self._make_agent(enabled=True)
        agent.cache_config = SimpleNamespace(compact_state_capacity=None, kv_transfer_config=None)

        BaseModelAgent.release(agent)

        assert events == ['memdecode_reset', 'memdecode_release']
        assert agent.patched_model is None
        assert agent.cache_engine is None
        assert agent.state_cache_engine is None

    def test_async_model_forward_memdecode_fuses_sliced_logits(self, event_loop):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        calls = []
        base_hidden = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
        memory_hidden = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6)
        inputs = SimpleNamespace(
            seq_length=torch.tensor([2, 3]),
            is_chunk=False,
            is_dummy=False,
            is_decoding=False,
            logits_indices=None,
            seq_logit_length=None,
        )

        class _MemDecodeAgent:

            async def fuse_with_base(self, inputs, base_output, base_logits, postprocess_output):
                calls.append(('fuse_inputs', inputs))
                calls.append(('fuse_base_hidden_shape', tuple(base_output['hidden_states'].shape)))
                calls.append(('fuse_base_logits_shape', tuple(base_logits.shape)))
                memory_output = {
                    'hidden_states': memory_hidden.clone(),
                    'seq_length': inputs.seq_length,
                }
                memory_output = postprocess_output(memory_output, inputs)
                calls.append(('fuse_memory_hidden_shape', tuple(memory_output['hidden_states'].shape)))
                fused = base_logits + memory_output['hidden_states'].sum(dim=-1, keepdim=True)
                base_output['logits'] = fused
                return base_output

        class _Strategy:

            def slice_outputs(self, hidden_states, seq_length):
                indices = seq_length.cumsum(0) - 1
                return hidden_states[indices]

        async def _base_forward(forward_inputs, cache_inputs=None, **_kwargs):
            assert cache_inputs is None
            calls.append(('base_forward', forward_inputs))
            return {'hidden_states': base_hidden.clone(), 'seq_length': forward_inputs.seq_length}

        def _base_logits(hidden_states):
            calls.append(('base_logits_shape', tuple(hidden_states.shape)))
            return hidden_states.sum(dim=-1, keepdim=True)

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = _MemDecodeAgent()
        agent.agent_strategy = _Strategy()
        agent.async_forward = _base_forward
        agent.get_logits = _base_logits

        output = event_loop.run_until_complete(BaseModelAgent._async_model_forward(agent, inputs, return_logits=False))

        assert calls == [
            ('base_forward', inputs),
            ('base_logits_shape', (1, 2, 4)),
            ('fuse_inputs', inputs),
            ('fuse_base_hidden_shape', (1, 2, 4)),
            ('fuse_base_logits_shape', (1, 2, 1)),
            ('fuse_memory_hidden_shape', (1, 2, 6)),
        ]
        assert torch.equal(output['logits'], torch.tensor([[[73.], [229.]]]))
        assert 'all_routed_experts' not in output

    def test_async_model_forward_memdecode_rejects_returned_logits(self, event_loop):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        class _MemDecodeAgent:
            pass

        async def _base_forward(_inputs):
            raise AssertionError('base forward should not run')

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = _MemDecodeAgent()
        agent.async_forward = _base_forward
        inputs = SimpleNamespace()

        with pytest.raises(RuntimeError, match='MemDecode does not support returned prompt logits yet.'):
            event_loop.run_until_complete(BaseModelAgent._async_model_forward(agent, inputs, return_logits=True))

    def test_async_step_swaps_memdecode_cache_with_base_cache(self, event_loop, monkeypatch):
        import lmdeploy.pytorch.engine.model_agent.agent as agent_module
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        calls = []
        swap_in_map = {1: 2}
        swap_out_map = {3: 4}

        class _StopAfterSwap(Exception):
            pass

        class _MemDecodeAgent:

            cache_engine = 'memory_cache'

        class _DistManager:

            def current_context(self):
                return SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))

        def _cache_swapping(cache_engine, swap_in_map=None, swap_out_map=None):
            calls.append((cache_engine, swap_in_map, swap_out_map))

        async def _async_model_forward(_inputs, return_logits, cache_inputs=None):
            assert cache_inputs is None
            raise _StopAfterSwap

        monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: _DistManager())
        monkeypatch.setattr(agent_module, 'cache_swapping', _cache_swapping)

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.spec_agent = SimpleNamespace(packed_verification=None)
        agent.rank = 0
        agent.kv_connector = None
        agent.cache_engine = 'base_cache'
        agent.memdecode_agent = _MemDecodeAgent()
        agent._async_model_forward = _async_model_forward
        inputs = SimpleNamespace(is_dummy=True,
                                 is_decoding=False,
                                 input_ids=torch.tensor([1, 2]),
                                 seq_length=torch.tensor([2]),
                                 is_chunk=False,
                                 is_first_chunk=False,
                                 is_last_chunk=False,
                                 dp_meta=None)

        with pytest.raises(_StopAfterSwap):
            event_loop.run_until_complete(
                BaseModelAgent._async_step(agent,
                                           inputs,
                                           swap_in_map=swap_in_map,
                                           swap_out_map=swap_out_map,
                                           return_logits=False))

        assert calls == [
            ('base_cache', swap_in_map, swap_out_map),
            ('memory_cache', swap_in_map, swap_out_map),
        ]


@pytest.fixture(params=['flat', 'null_llm', 'nested', 'mirrored'])
def weight_update_agent(request):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = SimpleNamespace(compact_state_capacity=None, kv_transfer_config=None)
    # The main model carries no ct quantization: _ct_normalize declines and
    # update streams normalize with the default single-call contract.
    agent.model_config = SimpleNamespace(
        quant_config=SimpleNamespace(quant_method=None, group_size=None, load_normalize=lambda: False))
    agent._ct_normalize_state = None
    config = SimpleNamespace(num_hidden_layers=5, num_nextn_predict_layers=2)
    # Follower ranks have the draft config but no local proposer.
    agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.spec_agent._enabled = True
    agent.spec_agent.method = 'deepseek_mtp'
    agent.spec_agent.proposer = None
    agent.spec_agent.model_config = SimpleNamespace(hf_config=config, num_layers=2)
    if request.param == 'null_llm':
        agent.spec_agent.model_config.llm_config = None
    elif request.param in ('nested', 'mirrored'):
        agent.spec_agent.model_config.llm_config = config
        # A wrapper can omit language fields or contain stale mirrored values.
        agent.spec_agent.model_config.hf_config = (
            SimpleNamespace(text_config=config) if request.param == 'nested'
            else SimpleNamespace(num_hidden_layers=99, num_nextn_predict_layers=1))
    return agent


@pytest.mark.parametrize('method,enabled,indices', [
    ('deepseek_mtp', True, [2, 3]), ('qwen3_5_mtp', True, [6]),
    ('deepseek_mtp', False, []), ('eagle', True, []),
])
@pytest.mark.parametrize('prefix', ['model.layers.', 'model.language_model.layers.'])
def test_split_updated_weights(weight_update_agent, method, enabled, indices, prefix):
    agent = weight_update_agent
    agent.spec_agent.method = method
    agent.spec_agent._enabled = enabled
    names = ['model.embed_tokens.weight', 'model.layers.4.input_layernorm.weight',
             'model.layers.5.eh_proj.weight', 'model.layers.6.shared_head.norm.weight',
             'model.layers.50.eh_proj.weight', 'model.layers.7.eh_proj.weight', 'mtp.fc.weight', 'lm_head.weight']
    names = [name.replace('model.layers.', prefix) for name in names]
    weights = [(name, torch.zeros(1)) for name in names]
    main, draft = agent._split_updated_weights(weights)
    assert [n for n, _ in draft] == [names[i] for i in indices]
    assert [n for n, _ in main] == [n for i, n in enumerate(names) if i not in indices]
    assert all(t is dict(weights)[n] for n, t in main + draft)


@pytest.mark.parametrize('entry', ['update_params', 'shared_bucket_loader'])
@pytest.mark.parametrize('prefix', ['model.layers.', 'model.language_model.layers.'])
@pytest.mark.parametrize('bucket_kind', ['mixed', 'main_only', 'draft_only', 'empty'])
def test_update_routes_before_renaming(weight_update_agent, monkeypatch, entry, prefix, bucket_kind):
    agent = weight_update_agent
    loaded = {'main': [], 'draft': []}

    def model(tag):
        return SimpleNamespace(rename_weight=lambda n: 'renamed.' + n,
                               load_weights=lambda weights: loaded[tag].extend(weights))

    main, draft = model('main'), model('draft')
    agent.patched_model = SimpleNamespace(get_model=lambda: main)
    agent.spec_agent.get_model = lambda: draft
    expected = {'main': [('lm_head.weight', torch.tensor([1.]))],
                'draft': [(f'{prefix}5.enorm.weight', torch.tensor([2.]))]}
    if bucket_kind in ('draft_only', 'empty'):
        expected['main'] = []
    if bucket_kind in ('main_only', 'empty'):
        expected['draft'] = []
    weights = expected['main'] + expected['draft']
    if entry == 'update_params':
        bucket = FlattenedTensorBucket(named_tensors=weights)
        agent.all_context = nullcontext
        agent._update_params_ipc_tensor = bucket.get_flattened_tensor() if weights else None
        agent._update_params_ipc_event = Mock()
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        payload = pybase64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
        agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload,
                                                load_format='flattened_bucket', finished=False))
        assert agent._update_params_ipc_event.record.call_count == sum(bool(v) for v in expected.values())
    else:
        # NCCL and checkpoint-engine IPC use this upstream shared loader.
        agent._load_updated_weight_bucket(weights, 'test')
    for tag, expected_weights in expected.items():
        assert len(loaded[tag]) == len(expected_weights)
        for (actual_name, actual_tensor), (name, tensor) in zip(loaded[tag], expected_weights):
            assert actual_name == 'renamed.' + name
            torch.testing.assert_close(actual_tensor, tensor)


@pytest.mark.parametrize('failure', [None, 'finalize', 'synchronize'])
def test_update_params_keeps_ipc_handles_until_finalization_ends(weight_update_agent, monkeypatch, failure):
    agent = weight_update_agent
    agent.all_context = nullcontext
    main, draft = object(), object()
    agent.patched_model = SimpleNamespace(get_model=lambda: main)
    agent.spec_agent.get_model = lambda: draft
    agent._update_params_ipc_event = event = object()
    agent._update_params_ipc_tensor = tensor = object()
    calls = []

    def record(step, target=None):
        assert agent._update_params_ipc_event is event
        assert agent._update_params_ipc_tensor is tensor
        calls.append((step, target))
        if step == failure:
            raise RuntimeError(f'{step} failed')

    monkeypatch.setattr('lmdeploy.pytorch.engine.model_agent.agent.process_weights_after_loading',
                        lambda target: record('finalize', target))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: record('synchronize'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    payload = pybase64.b64encode(pickle.dumps([])).decode()
    request = UpdateParamsRequest(serialized_named_tensors=payload, finished=True)
    if failure:
        with pytest.raises(RuntimeError, match=f'{failure} failed'):
            agent.update_params(request)
    else:
        agent.update_params(request)
        assert calls == [('finalize', main), ('synchronize', None), ('finalize', draft), ('synchronize', None)]
    assert agent._update_params_ipc_event is None
    assert agent._update_params_ipc_tensor is None


def test_ct_draft_normalizes_with_its_own_config(weight_update_agent):
    """An unquantized main must not decide the draft's route: a group-128 ct
    draft stages and normalizes through its own destination config, while the
    main stream passes through untouched (review of #5159: the draft previously
    received raw ``weight_packed``/``weight_scale``)."""
    agent = weight_update_agent
    agent.spec_agent.model_config.quant_config = SimpleNamespace(quant_method='compressed-tensors',
                                                                 group_size=128,
                                                                 load_normalize=lambda: True)
    main = [('model.layers.0.weight', torch.zeros(1))]
    draft = [('model.layers.0.self_attn.o_proj.weight_packed', torch.zeros(8, 1))]
    target = SimpleNamespace(rename_weight=lambda n: n)
    assert agent._renamed_update_weights(main, target, 'main') == main
    # A bucket holding only weight_packed stages: the module completes when
    # a later draft bucket carries weight_scale.
    assert agent._renamed_update_weights(draft, target, 'draft') == []
    # The draft stream staged under its own tag; the main stream never
    # touched the staging.
    assert list(agent._ct_normalize_state.keys()) == ['draft']
    assert 'model.layers.0.self_attn.o_proj.' in agent._ct_normalize_state['draft']['staged']


def test_failed_finalize_abandons_staging(weight_update_agent):
    """A finalize failure must not leave the staging armed: the same
    receiver's next update starts from a clean slate instead of failing on
    stale buckets forever (review of #5159: the retry hit Duplicate
    compressed-tensors key)."""
    agent = weight_update_agent
    agent._ct_normalize_state = {'draft': {'staged': {'model.layers.0.mlp.down_proj': {}}, 'converted': {}}}
    with pytest.raises(ValueError, match='Incomplete compressed-tensors shards'):
        agent._finalize_updated_modules()
    assert agent._ct_normalize_state is None


def test_replayssm_validates_bound_worker_device_before_model_build(monkeypatch):
    checked = []
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: checked.append(device) or (8, 0))
    agent = SimpleNamespace(model_path='unused', adapters=None, device=torch.device('cuda:3'),
                            model_config=SimpleNamespace(enable_replayssm=True))
    with pytest.raises(ValueError, match='every worker.*SM80'):
        BaseModelAgent._build_model(agent)
    assert checked == [torch.device('cuda:3')]


@pytest.mark.parametrize('good_first', [False, True])
def test_checkpoint_engine_final_extraction_failure_never_commits(monkeypatch, good_first):
    """CE 0.4.2 may finish normally after sending a final bucket error."""
    from concurrent.futures import ThreadPoolExecutor

    import zmq

    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    worker = pytest.importorskip('checkpoint_engine.worker')
    events = []
    agent = TestCheckpointEngineWeightUpdate._make_agent(events)
    extra = {'rl_weight_versioning': True, 'rl_share_across_engines': False, 'weight_version': 'v1'}
    agent.cache_config.kv_transfer_config = SimpleNamespace(kv_connector='MooncakeStoreConnector',
                                                            kv_connector_extra_config=extra)
    agent.dist_config = SimpleNamespace(world_size=1)
    agent.kv_connector = None
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='test'))
    monkeypatch.setattr(worker, '_rebuild_ipc', lambda *_: torch.zeros(4, dtype=torch.uint8))
    monkeypatch.setattr(worker, 'DeviceManager', lambda: SimpleNamespace(device_module=Mock()))
    endpoint = 'inproc://ce-final-extraction-error'
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as ps, ThreadPoolExecutor(max_workers=1) as pool:
        # Bound both sides so a broken handshake fails rather than hanging CI.
        ctx.setsockopt(zmq.RCVTIMEO, 5000)
        ps.setsockopt(zmq.RCVTIMEO, 5000)
        ps.bind(endpoint)
        agent._checkpoint_engine_zmq_ctx = ctx
        request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-test': endpoint}, weight_version='v2')
        result = pool.submit(agent.update_weights_from_ipc, request)
        ps.send_pyobj(())
        assert ps.recv() == b''
        desc = dict(name='weight', dtype=torch.float32, offset=0, shape=[1])
        if good_first:
            ps.send_pyobj([desc])
            assert ps.recv() == b''
        ps.send_pyobj([dict(desc, shape=[2])])  # 8 bytes requested from a 4-byte IPC buffer.
        assert b'RuntimeError' in ps.recv()
        for _ in range(2):  # 0.4.2 PS ignores that last error, releases, then finalizes.
            ps.send_pyobj(None)
            assert ps.recv() == b''
        ok, message = result.result(timeout=5)
    assert not ok and 'shape' in message
    assert events.count(('load_weights', ['weight'])) == int(good_first)
    assert 'module_update_weights' not in events
    assert extra['weight_version'] == 'v1'
    assert agent.can_reuse_weight_version('v1') == (not good_first) and not agent.can_reuse_weight_version('v2')


def test_update_params_waits_ipc_event_before_clone_and_refreshes_graphs(monkeypatch):
    """R05 & R06: wait producer IPC event before cloning bucket, call
    begin_weight_update, refresh graphs on finish."""
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest

    events: list[str] = []

    class _FakeEvent:

        def wait(self):
            events.append('event_wait')

        def record(self):
            events.append('event_record')

    class _FakeTensor:

        def clone(self):
            events.append('tensor_clone')
            return torch.zeros(4, dtype=torch.float32)

    def _rebuild_tensor(*_args):
        events.append('tensor_rebuild')
        return _FakeTensor()

    class _Target:

        def begin_weight_update(self):
            events.append('begin_weight_update')

        def load_weights(self, weights):
            events.append(f'load:{[k for k, _ in weights]}')

    target = _Target()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0))
    agent.dist_config = SimpleNamespace(world_size=1)
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.kv_connector = None
    agent.all_context = nullcontext
    agent._update_params_ipc_tensor = None
    agent._update_params_ipc_event = None
    agent.patched_model = SimpleNamespace(get_model=lambda: target)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    agent._split_updated_weights = lambda w: (w, [])
    agent._refresh_updated_graphs = lambda: events.append('refresh_graphs')

    bucket = FlattenedTensorBucket(named_tensors=[('w', torch.ones(4, dtype=torch.float32))])
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('cuda_sync'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda.Event, 'from_ipc_handle', lambda **_: _FakeEvent(), raising=False)
    monkeypatch.setattr(agent_mod, 'process_weights_after_loading', lambda m: events.append('finalize'))
    monkeypatch.setattr(agent_mod, 'ForkingPickler', SimpleNamespace(loads=lambda _: {
        'metadata': bucket.metadata,
        'flattened_tensor': (_rebuild_tensor, [0] * 7),
        'event_ipc_handle': b'fake-ipc-handle',
        'require_clone': True,
    }))
    monkeypatch.setattr(agent_mod.pybase64, 'b64decode', lambda x: x)

    req = UpdateParamsRequest(serialized_named_tensors='ignored', load_format='flattened_bucket', finished=True)
    agent.update_params(req)

    assert events.index('event_wait') < events.index('tensor_rebuild') < events.index('tensor_clone')
    assert events.index('begin_weight_update') < events.index("load:['w']")
    assert events.index('finalize') < events.index('refresh_graphs')
    assert agent._update_params_ipc_tensor is None and agent._update_params_ipc_event is None


def test_release_prefers_on_release_and_build_model_propagates_global_r3(monkeypatch):
    """R12 & persistent shm release: release() prefers on_release(),
    _build_model sets global R3 & ext ctx."""
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod

    events: list = []

    class _Releasable:

        def on_release(self):
            events.append('on_release')

        def on_sleep(self, level: int):
            events.append(('on_sleep', level))

    class _SleepOnly:

        def on_sleep(self, level: int):
            events.append(('spec_on_sleep', level))

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent._shutdown_kv_connector = lambda: None
    agent._close_pd_runtime = lambda: None
    agent.reset_graph_runner = lambda: None
    agent._checkpoint_engine_zmq_ctx = None
    agent.memdecode_agent = None
    agent.patched_model = SimpleNamespace(get_model=lambda: _Releasable())
    agent.spec_agent = SimpleNamespace(get_model=lambda: _SleepOnly(), cache_engine=None)
    agent.cache_config = SimpleNamespace(compact_state_capacity=None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    agent.release()
    assert events == ['on_release', ('spec_on_sleep', 2)]

    # _build_model propagates any_rank_r3=True even when need_output=False, and saves ext_ctx on empty_init=True.
    captured: dict = {}

    class _DummyModel:

        def set_external_weights_context(self, ctx):
            captured['ext_ctx'] = ctx

        def set_global_return_routed_experts(self, enabled):
            captured['global_r3'] = enabled

    monkeypatch.setattr(agent_mod, 'build_patched_model', lambda *a, **k: _DummyModel())
    monkeypatch.setattr(agent_mod, 'get_runai_model_uri', lambda p: f's3://uri/{p}')
    b_agent = BaseModelAgent.__new__(BaseModelAgent)
    b_agent.model_path = '/ckpt/v41'
    b_agent.adapters = None
    b_agent.device = 'cpu'
    b_agent.rank = 1
    b_agent.need_output = False
    b_agent.model_config = SimpleNamespace(
        enable_replayssm=False,
        custom_module_map=None,
        hf_config=SimpleNamespace(model_type='deepseek_v41'),
        state_cache_is_indexed=False,
        quant_config=None,
        fp32_lm_head=False,
        tie_word_embeddings=False,
        replayssm_buffer_len=16,
    )
    b_agent.cache_config = SimpleNamespace(kv_transfer_config=None, max_batches=4, max_prefill_token_num=128)
    b_agent.misc_config = SimpleNamespace(
        enable_return_routed_experts=True,
        language_model_only=False,
        dllm_config=None,
        empty_init=True,
    )
    b_agent.backend_config = SimpleNamespace(
        moe_backend='default',
        enable_deterministic=False,
        model_loader_extra_config={'concurrency': 8},
    )
    b_agent.strategy_factory = None
    b_agent.spec_agent = SimpleNamespace(build_model_context=lambda: None, num_spec_tokens=0)

    b_agent._build_model()
    assert b_agent.build_model_ctx.enable_return_routed_experts is False
    assert captured['global_r3'] is True
    assert captured['ext_ctx'] == {
        'model_path': '/ckpt/v41',
        'runai_uri': 's3://uri//ckpt/v41',
        'runai_config': {'concurrency': 8},
    }


def test_empty_init_build_model_preloads_external_weights_and_propagates_cache_config(tmp_path, monkeypatch):
    """C04 / N01 / C05: empty_init pre-loads external weights before KV sizing
    & forwards cache_config."""
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod

    ckpt_dir = tmp_path / 'v41_ckpt'
    ckpt_dir.mkdir()
    (ckpt_dir / 'model.safetensors.index.json').write_text('{}')
    empty_dir = tmp_path / 'config_only'
    empty_dir.mkdir()

    events: list = []

    class _DummyModel:

        def set_external_weights_context(self, ctx):
            events.append(('ext_ctx', ctx['model_path']))

        def set_global_return_routed_experts(self, enabled):
            events.append(('r3', enabled))

        def set_cache_config(self, cache_cfg):
            events.append(('cache_cfg', getattr(cache_cfg, 'num_gpu_blocks', None)))

        def load_external_weights(self, model_path, runai_uri=None, device=None, runai_config=None):
            events.append(('load_ext', model_path, runai_uri, device, runai_config))

    def _make_agent(model_path, *, in_level2=False):
        a = BaseModelAgent.__new__(BaseModelAgent)
        a.model_path = str(model_path)
        a.adapters = None
        a.device = 'cpu'
        a.rank = 0
        a.need_output = True
        a._in_level2_wakeup_rebuild = in_level2
        a.model_config = SimpleNamespace(
            enable_replayssm=False,
            custom_module_map=None,
            hf_config=SimpleNamespace(model_type='deepseek_v41'),
            state_cache_is_indexed=False,
            quant_config=None,
            fp32_lm_head=False,
            tie_word_embeddings=False,
            replayssm_buffer_len=16,
        )
        a.cache_config = SimpleNamespace(
            kv_transfer_config=None, max_batches=4, max_prefill_token_num=128, num_gpu_blocks=0
        )
        a.misc_config = SimpleNamespace(
            enable_return_routed_experts=False,
            language_model_only=False,
            dllm_config=None,
            empty_init=True,
        )
        a.backend_config = SimpleNamespace(
            moe_backend='default',
            enable_deterministic=False,
            model_loader_extra_config={'concurrency': 4},
        )
        a.strategy_factory = None
        a.spec_agent = SimpleNamespace(
            build_model_context=lambda: None,
            num_spec_tokens=0,
            set_cache_config=lambda _c: None,
            build_graph_runner=lambda: None,
        )
        a.memdecode_agent = None
        a.all_context = nullcontext
        return a

    monkeypatch.setattr(agent_mod, 'build_patched_model', lambda *a, **k: _DummyModel())
    monkeypatch.setattr(agent_mod, 'get_runai_model_uri', lambda _p: None)
    monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '1')

    # 1. Initial empty_init=True with safetensors index pre-loads external weights right inside _build_model.
    a1 = _make_agent(ckpt_dir)
    a1._build_model()
    assert ('load_ext', str(ckpt_dir), None, 'cpu', {'concurrency': 4}) in events
    assert ('cache_cfg', 0) in events

    # set_cache_config and build_graph_runner forward updated num_gpu_blocks to the model.
    events.clear()
    updated_cc = SimpleNamespace(kv_transfer_config=None, num_gpu_blocks=512, block_size=64)
    a1.set_cache_config(updated_cc)
    assert events == [('cache_cfg', 512)]

    events.clear()
    monkeypatch.setattr(
        agent_mod,
        'get_backend',
        lambda: SimpleNamespace(
            build_graph_runner=lambda model, **_kw: SimpleNamespace(get_model=lambda: model)
        ),
    )
    a1.build_graph_runner()
    assert events == [('cache_cfg', 512)]

    # 2. LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT=0 skips pre-load.
    events.clear()
    monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '0')
    _make_agent(ckpt_dir)._build_model()
    assert not any(e[0] == 'load_ext' for e in events)

    # 3. Level-2 wakeup rebuild flag skips _build_model pre-load so _rebuild_models_after_level2_sleep owns reload.
    events.clear()
    monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '1')
    _make_agent(ckpt_dir, in_level2=True)._build_model()
    assert not any(e[0] == 'load_ext' for e in events)

    # 4. Config-only directory without shards/runai_uri skips pre-load cleanly.
    events.clear()
    _make_agent(empty_dir)._build_model()
    assert not any(e[0] == 'load_ext' for e in events)


def test_update_params_require_clone_does_not_cache_ipc_tensor(monkeypatch):
    """R06: require_clone=True must not cache private clone for metadata-only follow-up buckets."""
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest

    loaded: list[torch.Tensor] = []

    class _Target:

        def begin_weight_update(self):
            pass

        def load_weights(self, weights):
            for _, t in weights:
                loaded.append(t.clone())

    def _make_agent():
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0))
        agent.dist_config = SimpleNamespace(world_size=1)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.all_context = nullcontext
        agent._update_params_ipc_tensor = None
        agent._update_params_ipc_event = None
        agent.patched_model = SimpleNamespace(get_model=lambda: _Target())
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent._split_updated_weights = lambda w: (w, [])
        agent._refresh_updated_graphs = lambda: None
        return agent

    shared_buf = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    bucket = FlattenedTensorBucket(named_tensors=[('w', shared_buf)])
    flat = bucket.get_flattened_tensor()
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(agent_mod, 'process_weights_after_loading', lambda _m: None)
    monkeypatch.setattr(agent_mod.pybase64, 'b64decode', lambda x: x)

    def _rebuild(*_args):
        return flat

    # require_clone=True does NOT cache _update_params_ipc_tensor; metadata-only follow-up raises ValueError.
    agent = _make_agent()
    monkeypatch.setattr(agent_mod, 'ForkingPickler', SimpleNamespace(loads=lambda _: {
        'metadata': bucket.metadata,
        'flattened_tensor': (_rebuild, [0] * 7),
        'require_clone': True,
    }))
    agent.update_params(UpdateParamsRequest(serialized_named_tensors='b1', load_format='flattened_bucket',
                                            finished=False))
    assert agent._update_params_ipc_tensor is None
    assert len(loaded) == 1 and torch.equal(loaded[0], shared_buf)

    monkeypatch.setattr(agent_mod, 'ForkingPickler', SimpleNamespace(loads=lambda _: {
        'metadata': bucket.metadata,
    }))
    with pytest.raises(ValueError, match='no cached ipc tensor is available'):
        agent.update_params(UpdateParamsRequest(serialized_named_tensors='b2', load_format='flattened_bucket',
                                                finished=False))

    # require_clone=False caches the live shared IPC buffer and serves a follow-up metadata-only bucket.
    loaded.clear()
    agent2 = _make_agent()
    monkeypatch.setattr(agent_mod, 'ForkingPickler', SimpleNamespace(loads=lambda _: {
        'metadata': bucket.metadata,
        'flattened_tensor': (_rebuild, [0] * 7),
        'require_clone': False,
    }))
    agent2.update_params(UpdateParamsRequest(serialized_named_tensors='b1', load_format='flattened_bucket',
                                             finished=False))
    assert agent2._update_params_ipc_tensor is flat
    monkeypatch.setattr(agent_mod, 'ForkingPickler', SimpleNamespace(loads=lambda _: {
        'metadata': bucket.metadata,
    }))
    agent2.update_params(UpdateParamsRequest(serialized_named_tensors='b2', load_format='flattened_bucket',
                                             finished=True))
    assert len(loaded) == 2 and agent2._update_params_ipc_tensor is None


def _exercise_finalize_failure_skips_collective_graph_reset(rank, rendezvous):
    """N01 / R08: rank-1 finalization failure must stop rank-0 from entering
    collective graph reset."""
    import base64
    import pickle
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest, UpdateWeightsFromIPCRequest

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    try:
        transfer = KVTransferConfig(
            kv_connector='MooncakeStoreConnector',
            kv_role='kv_both',
            kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'v0'},
        )
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=transfer)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2, dp=1)
        agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._update_params_ipc_tensor = None
        agent._update_params_ipc_event = None
        agent._checkpoint_engine_zmq_ctx = object()
        model = torch.nn.Linear(1, 1, bias=False)
        model.load_weights = lambda weights: model.load_state_dict(dict(weights))
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent._split_updated_weights = lambda weights: (weights, [])

        reset_calls = 0

        def _collective_reset():
            nonlocal reset_calls
            reset_calls += 1
            # Mirrors DeepEPBuffer.destroy() barrier: deadlocks if only rank 0 enters.
            dist.barrier(group=dist.group.WORLD)

        agent.reset_graph_runner = _collective_reset

        def _fail_rank1(_target):
            if rank == 1:
                raise RuntimeError('missing weights on rank 1')

        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(agent_mod, 'process_weights_after_loading', _fail_rank1),
        ):
            # 1. _finalize_updated_weights (used by distributed updates)
            with pytest.raises(RuntimeError, match='rank 1: RuntimeError: missing weights on rank 1'):
                agent._finalize_updated_weights(weight_version='v1')
            assert reset_calls == 0

            # 2. update_params(finished=True)
            agent._weight_update_dirty = False
            payload = base64.b64encode(pickle.dumps([])).decode()
            req = UpdateParamsRequest(serialized_named_tensors=payload, finished=True, weight_version='v2')
            with pytest.raises(RuntimeError, match='rank 1: RuntimeError: missing weights on rank 1'):
                agent.update_params(req)
            assert reset_calls == 0

            # 3. update_weights_from_ipc
            ipc_req = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0', 'GPU-1': 'ep1'}, weight_version='v3')
            fake_worker = SimpleNamespace(
                update_weights_from_ipc=lambda _ctx, _h, *, device_id, run, post_hook: run(
                    [('weight', torch.ones(1, 1))]
                )
            )
            with (
                patch.object(agent_mod.importlib, 'import_module', return_value=fake_worker),
                patch.object(torch.cuda, 'current_device', return_value=rank),
                patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank)),
            ):
                ok, msg = agent.update_weights_from_ipc(ipc_req)
            assert not ok and 'rank 1: RuntimeError: missing weights on rank 1' in msg
            assert reset_calls == 0

        # 4. When all ranks succeed, both ranks enter the collective graph reset and commit.
        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(agent_mod, 'process_weights_after_loading', lambda _t: None),
        ):
            agent._finalize_updated_weights(weight_version='v4')
            assert reset_calls == 1
            assert transfer.kv_connector_extra_config['weight_version'] == 'v4'
    finally:
        dist.destroy_process_group()


def test_multi_rank_finalize_error_skips_collective_graph_refresh(tmp_path):
    """N01 / R08: 2-rank Gloo test ensuring finalize errors never deadlock
    against collective graph resets."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_finalize_failure_skips_collective_graph_reset,
        args=((tmp_path / 'gloo_n01').as_uri(),),
        nprocs=2,
    )


def _exercise_non_store_finalize_error_skips_collective_graph_reset(rank, rendezvous):
    """R08 / R03: non-Store multi-rank error vote stops healthy peer from
    entering DeepEP barrier & calls abort."""
    import base64
    import pickle
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest, UpdateWeightsFromIPCRequest

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2, dp=1)
        agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._update_params_ipc_tensor = None
        agent._update_params_ipc_event = None
        agent._checkpoint_engine_zmq_ctx = object()

        aborts = 0

        class _AbortableModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1, 1))

            def load_weights(self, weights):
                for _k, v in weights:
                    self.weight.data.copy_(v)

            def abort_weight_update(self):
                nonlocal aborts
                aborts += 1

        model = _AbortableModel()
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent._split_updated_weights = lambda weights: (weights, [])

        reset_calls = 0

        def _collective_reset():
            nonlocal reset_calls
            reset_calls += 1
            dist.barrier(group=dist.group.WORLD)

        agent.reset_graph_runner = _collective_reset

        def _fail_rank1(_target):
            if rank == 1:
                raise RuntimeError('non-store finalize failure on rank 1')

        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(agent_mod, 'process_weights_after_loading', _fail_rank1),
        ):
            # 1. _finalize_updated_weights without Mooncake Store versioning.
            with pytest.raises(RuntimeError, match='non-store finalize failure on rank 1'):
                agent._finalize_updated_weights()
            assert reset_calls == 0 and aborts == 1

            # 2. update_params(finished=True) without Mooncake Store versioning.
            agent._weight_update_dirty = False
            payload = base64.b64encode(pickle.dumps([])).decode()
            req = UpdateParamsRequest(serialized_named_tensors=payload, finished=True)
            with pytest.raises(RuntimeError, match='non-store finalize failure on rank 1'):
                agent.update_params(req)
            assert reset_calls == 0 and aborts == 2

            # 3. update_weights_from_ipc without Mooncake Store versioning (rank 1 missing ZMQ handle).
            ipc_req = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0'})
            fake_worker = SimpleNamespace(
                update_weights_from_ipc=lambda _ctx, _h, *, device_id, run, post_hook: run(
                    [('weight', torch.ones(1, 1))]
                )
            )
            with (
                patch.object(agent_mod.importlib, 'import_module', return_value=fake_worker),
                patch.object(torch.cuda, 'current_device', return_value=rank),
                patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank)),
            ):
                ok, msg = agent.update_weights_from_ipc(ipc_req)
            assert not ok and 'No checkpoint-engine ZMQ handle' in msg
            assert reset_calls == 0 and aborts == 3

        # 4. When both ranks succeed, both enter collective graph reset cleanly without aborting.
        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(agent_mod, 'process_weights_after_loading', lambda _t: None),
        ):
            agent._finalize_updated_weights()
            assert reset_calls == 1 and aborts == 3
    finally:
        dist.destroy_process_group()


def test_non_store_multi_rank_finalize_error_skips_collective_graph_reset(tmp_path):
    """R08 / R03: non-Store 2-rank Gloo test for deadlock-free error voting and
    abort_weight_update."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_non_store_finalize_error_skips_collective_graph_reset,
        args=((tmp_path / 'gloo_r08').as_uri(),),
        nprocs=2,
    )


def test_mid_bucket_failure_calls_abort_weight_update():
    """R03: mid-bucket load error (finished=False) immediately aborts online weight update state."""
    events: list[str] = []

    class _FailTarget:

        def begin_weight_update(self):
            events.append('begin')

        def load_weights(self, _weights):
            events.append('load')
            raise ValueError('bad tensor in bucket 1')

        def abort_weight_update(self):
            events.append('abort')

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.kv_connector = None
    agent.patched_model = SimpleNamespace(get_model=lambda: _FailTarget())
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    agent._split_updated_weights = lambda w: (w, [])

    with pytest.raises(ValueError, match='bad tensor in bucket 1'):
        agent._load_updated_weight_bucket([('w', torch.ones(1))], 'test_op')
    assert events == ['begin', 'load', 'abort']


def _exercise_two_group_load_failure_before_tp_finalize(rank, rendezvous):
    """P1-S1-2 + P2-1: separate world vs TP CPU groups must vote load errors
    before TP finalize & call commit."""
    import base64
    import pickle
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import (
        UpdateParamsRequest,
        UpdateWeightsFromDistributedRequest,
        UpdateWeightsFromIPCRequest,
    )

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    tp_pg = dist.new_group(backend='gloo')
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2, dp=1)
        agent.dist_ctx = SimpleNamespace(
            rank=rank,
            cpu_group=dist.group.WORLD,
            tp_group=SimpleNamespace(rank=rank, cpu_group=tp_pg),
            attn_tp_group=SimpleNamespace(rank=rank, cpu_group=tp_pg),
        )
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._update_params_ipc_tensor = None
        agent._update_params_ipc_event = None
        agent._checkpoint_engine_zmq_ctx = object()
        agent._model_update_group = {'g': object()}
        agent._pending_weight_group = None

        aborts = 0
        commits = 0
        tp_finalizes = 0

        class _TrackedModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1, 1))

            def load_weights(self, weights):
                for _k, v in weights:
                    self.weight.data.copy_(v)

            def abort_weight_update(self):
                nonlocal aborts
                aborts += 1

            def commit_weight_update(self):
                nonlocal commits
                commits += 1

        model = _TrackedModel()
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent._split_updated_weights = lambda weights: (weights, [])
        agent.reset_graph_runner = lambda: dist.barrier(group=dist.group.WORLD)

        def _tp_collective_finalize(_target):
            nonlocal tp_finalizes
            tp_finalizes += 1
            # Emulates DeepSeek-V4.1 _sync_distributed_capabilities on attn_tp_group.cpu_group.
            # If only rank 0 entered finalize while rank 1 jumped to dist.group.WORLD, this deadlocks!
            out = [None, None]
            dist.all_gather_object(out, rank, group=tp_pg)
            assert out == [0, 1]

        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(torch.cuda, 'current_device', return_value=rank),
            patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank)),
            patch.object(agent_mod, 'process_weights_after_loading', _tp_collective_finalize),
        ):
            # 1. update_params(finished=True): rank 1 fails deserialization; rank 0 must NOT enter tp_pg.
            good_payload = base64.b64encode(pickle.dumps([])).decode()
            bad_payload = 'not-valid-base64!!!'
            req = UpdateParamsRequest(serialized_named_tensors=[good_payload, bad_payload], finished=True)
            with pytest.raises(Exception):
                agent.update_params(req)
            assert tp_finalizes == 0 and commits == 0

            # 2. update_weights_from_ipc(defer_finalize=True): rank 1 missing handle; rank 0 must NOT enter tp_pg.
            ipc_fail = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0'})
            fake_worker = SimpleNamespace(
                update_weights_from_ipc=lambda _ctx, _h, *, device_id, run, post_hook: run(
                    [('weight', torch.ones(1, 1))]
                )
            )
            with patch.object(agent_mod.importlib, 'import_module', return_value=fake_worker):
                ok, msg = agent.update_weights_from_ipc(ipc_fail)
            assert not ok and 'No checkpoint-engine ZMQ handle' in msg
            assert tp_finalizes == 0 and commits == 0 and aborts == 1

            # 3. update_weights_from_distributed(finished=True): rank 1 rejects; rank 0 must NOT enter tp_pg.
            agent._weight_update_dirty = False
            dist_req = UpdateWeightsFromDistributedRequest(
                names=[], shapes=[], dtypes=[], group_name='g', finished=True,
            )
            ok, msg = agent.update_weights_from_distributed(
                dist_req, reject_reason='rank 1 load failed' if rank == 1 else None
            )
            assert not ok and 'rank 1 load failed' in msg
            assert tp_finalizes == 0 and commits == 0

            # 4. Success paths for all 3 methods: both ranks run tp_pg finalize and call commit_weight_update().
            agent._weight_update_dirty = False
            req_ok = UpdateParamsRequest(serialized_named_tensors=[good_payload, good_payload], finished=True)
            agent.update_params(req_ok)
            assert tp_finalizes == 1 and commits == 1

            ipc_ok = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0', 'GPU-1': 'ep1'})
            with patch.object(agent_mod.importlib, 'import_module', return_value=fake_worker):
                ok, _ = agent.update_weights_from_ipc(ipc_ok)
            assert ok and tp_finalizes == 2 and commits == 2

            ok, _ = agent.update_weights_from_distributed(dist_req)
            assert ok and tp_finalizes == 3 and commits == 3
    finally:
        dist.destroy_process_group()


def test_p1_s1_2_two_group_load_failure_votes_before_tp_finalize_and_commits(tmp_path):
    """P1-S1-2 + P2-1: 2-rank Gloo test with distinct world/TP groups verifying
    no deadlock + commit hook."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_two_group_load_failure_before_tp_finalize,
        args=((tmp_path / 'gloo_p1_s1_2').as_uri(),),
        nprocs=2,
    )


def _exercise_non_store_graph_refresh_failure_skips_commit(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2, dp=1)
        agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        aborts = 0
        commits = 0

        class _Model(torch.nn.Module):
            def abort_weight_update(self):
                nonlocal aborts
                aborts += 1

            def commit_weight_update(self):
                nonlocal commits
                commits += 1

        model = _Model()
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)

        def _fail_refresh_rank1():
            if rank == 1:
                raise RuntimeError('rank 1 graph reset boom')

        agent.reset_graph_runner = _fail_refresh_rank1
        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(agent_mod, 'process_weights_after_loading', lambda _t: None),
        ):
            with pytest.raises(RuntimeError, match='rank 1 graph reset boom'):
                agent._finalize_updated_weights()
        assert commits == 0 and aborts == 1
    finally:
        dist.destroy_process_group()


def test_p1_s1_b_non_store_graph_refresh_failure_skips_commit_on_all_ranks(tmp_path):
    """P1-S1-B: unversioned multi-rank graph-refresh error must abort all ranks and never commit peers."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_non_store_graph_refresh_failure_skips_commit,
        args=((tmp_path / 'gloo_p1_s1_b').as_uri(),),
        nprocs=2,
    )


def test_p1_s1_dp_sleep_does_not_deadlock_on_step_idle():
    """P1-S1-DP-SLEEP: DP>1 sleep() must not circular-deadlock waiting for _step_idle while parked on to_wakeup."""
    from unittest.mock import patch

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod

    async def _run():
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank = 0
        agent.dist_config = DistConfig(dp=2, ep=2)
        agent.dist_ctx = SimpleNamespace(rank=0, cpu_group=None, dist_config=agent.dist_config)
        agent.state = SimpleNamespace(
            is_sleeping=False,
            to_sleep=asyncio.Event(),
            to_wakeup=asyncio.Event(),
        )
        agent._step_idle = asyncio.Event()
        agent._step_idle.set()
        agent._postprocess_task = None
        agent.memdecode_agent = None
        agent.kv_connector = None
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.cache_engine = None
        agent.pd_runtime = None
        agent.state_cache_engine = None
        agent.shutdown_kv_connector = lambda: None
        agent._close_pd_runtime = lambda: None
        agent._advance_rl_store_weight_version = lambda **kw: None
        agent.reset_graph_runner = lambda: None
        agent.reset_runtime_state = lambda: None
        agent._pending_weight_group = None
        model = SimpleNamespace(
            to=lambda **k: None,
            on_sleep=lambda level: None,
            # The TurboMind sleep-release walk probes modules for hooks.
            modules=lambda: iter(()),
        )
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None, on_sleep=lambda level: None)
        agent.all_context = nullcontext

        async def _prepare_dp_v1(_inputs):
            while not agent.state.is_sleeping:
                await asyncio.sleep(0.005)
            return None, True

        agent._prepare_dp_v1 = _prepare_dp_v1
        dummy_inputs = SimpleNamespace(is_dummy=True, is_decoding=True, ssm_state_meta=None)

        async def _step_loop():
            agent._step_idle.clear()
            try:
                await agent._async_step(inputs=dummy_inputs)
            finally:
                agent._step_idle.set()

        with (
            get_dist_manager().context(agent.dist_ctx),
            patch.object(agent_mod, 'start_kv_connector_save', lambda *a, **k: None),
            patch.object(agent_mod, 'finish_kv_connector_step', lambda *a, **k: None),
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
            patch.object(agent_mod.dist, 'barrier', lambda *a, **k: None),
        ):
            loop_task = asyncio.create_task(_step_loop())
            await asyncio.sleep(0.01)
            await asyncio.wait_for(agent.sleep(level=1), timeout=5.0)
            assert not agent.state.to_sleep.is_set() and agent._step_idle.is_set()
            agent.state.to_wakeup.set()
            await asyncio.wait_for(loop_task, timeout=5.0)

    asyncio.run(_run())


@pytest.mark.parametrize('use_early', [False, True])
def test_av_budget_copies_exact_eos_and_length_limits_before_draft(use_early):
    from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence, PackedBatch
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecStoppingCriteria

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.dist_ctx = object()
    tokens = torch.tensor([[3, 2, 9], [7, 8, -1], [9, -1, -1]])
    next_ids = torch.tensor([9, 8, 9])
    inputs = SimpleNamespace(is_decoding=True, is_dummy=False)
    prior = torch.full((3, 2), .8)
    caps = torch.tensor([12, 1, 7])
    extra = SimpleNamespace(num_rejected_tokens=torch.tensor([0, 1, 2]), output_token_ids=tokens,
                            draft_confidence=DraftConfidence.publish(prior, caps, 1))
    plan = PackedBatch(SimpleNamespace(step=2), inputs, extra, 0, 0, None, layout=object())
    agent.async_sampling_logits = lambda *_args: _async_value((next_ids, None, tokens, extra))
    agent._broadcast_next_token = lambda *_args, **_kwargs: nullcontext()
    agent._commit_mtp_replayssm = lambda *_args: None
    agent.agent_strategy = SimpleNamespace(make_extra_outputs=lambda _extra: None)

    async def propose(*_args):
        assert (plan.staged_budget is not None) == use_early
        if use_early:
            packet, _ = plan.staged_budget
            assert packet[:, 2].tolist() == [0, 0, 2]
            assert torch.equal(packet[:, :2], prior)
        return extra

    agent.spec_agent = SimpleNamespace(async_model_forward=propose, post_broadcast=lambda *_args: nullcontext(),
                                       is_enabled=lambda: True)
    result = asyncio.run(
        agent._step_postprocess_with_output(last_logits=None, logits=None, inputs=inputs,
                                            sampling_inputs=SimpleNamespace(stop_words=torch.tensor([[2], [2], [2]])),
                                            stopping_criteria=ARSpecStoppingCriteria(num_appendable_ids=caps),
                                            model_metas=None, need_broadcast_next=False,
                                            packed_plan=plan if use_early else None))
    assert result[-1].stopped.tolist() == [True, True, False]
    assert result[-1].stop_pos.tolist() == [1, 0, -1]
    assert result[2].num_appendable_ids.tolist() == [0, -1, 6]

@pytest.mark.parametrize('finished', [False, True])
@pytest.mark.parametrize('prefix', ['model.layers.', 'model.language_model.layers.'])
def test_update_params_finalizes_weights_only_on_finished_bucket(weight_update_agent, monkeypatch, finished, prefix):
    """A finished update bucket finalizes weights; a partial bucket does not.

    TurboMind repacking closes the native allocations that captured CUDA
    graphs reference, so the final bucket must run
    ``_finalize_updated_weights`` (which resets the graph runner) before
    inference resumes.
    """
    agent = weight_update_agent

    def model(tag):
        return SimpleNamespace(rename_weight=lambda n: 'renamed.' + n,
                               load_weights=lambda weights: None)

    finalize_calls = []
    agent.patched_model = SimpleNamespace(get_model=lambda: model('main'))
    agent.spec_agent.get_model = lambda: model('draft')
    agent._finalize_updated_weights = lambda *args, **kwargs: finalize_calls.append('finalize')
    bucket = FlattenedTensorBucket(
        named_tensors=[(f'{prefix}5.enorm.weight', torch.tensor([2.]))])
    agent.all_context = nullcontext
    agent._update_params_ipc_tensor = bucket.get_flattened_tensor()
    agent._update_params_ipc_event = Mock()
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    payload = pybase64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
    agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload,
                                            load_format='flattened_bucket', finished=finished))
    assert finalize_calls == (['finalize'] if finished else [])
    if finished:
        # IPC plumbing resets with the finalized weights.
        assert agent._update_params_ipc_event is None
        assert agent._update_params_ipc_tensor is None
    else:
        assert agent._update_params_ipc_event.record.call_count == 1
