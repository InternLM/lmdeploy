# Copyright (c) OpenMMLab. All rights reserved.
"""GLM prefill checkpoint tests for Ascend."""

from types import SimpleNamespace

import pytest
import torch


def test_ascend_checkpoint_plan():
    from lmdeploy.pytorch.backends.ascend.kda_checkpoint import bind_checkpoints
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs

    rows = ((0, 1, 4096, 2048), (1, 2, 128, 64))
    save = ((1, 3, 1), (6, 7, 8))
    carrier = CacheCheckpointInputs(ascend_kda_checkpoints=rows, state_save_plan=save).to_device('cpu')
    assert bind_checkpoints(carrier.ascend_kda_checkpoints, carrier.state_save_plan, 10) == {0: (2048, 4096, (6, 8))}
    for invalid in [((1,), (1,)), ((1, 2), (6, 6)), ((1,), (10,))]:
        with pytest.raises(ValueError):
            bind_checkpoints(rows, invalid, 10)
    with pytest.raises(ValueError):
        bind_checkpoints(((0, 1, 64, 3),), save, 10)


@pytest.mark.parametrize(
    'stride,history,length,expected_end,step',
    [
        (0, 0, 5113, 4096, 0),
        (64, 0, 5113, 5113, 4096),
        (64, 114688, 6976, 121664, 120832),
        (64, 4096, 1017, 5113, 0),
        (64, 1, 5112, 4096, 4096),
        (64, 0, 4096, 4096, 2048),
    ],
)
def test_ascend_kda_checkpoints_planner(stride, history, length, expected_end, step):
    from lmdeploy.pytorch.long_context import plan_long_context_chunk

    meta = SimpleNamespace(
        prefill_save_alignment=2048,
        prefill_save_last_only=True,
        compact_prefill_checkpoint_stride=stride,
        prefix_cache_token_lookahead=1,
        store_checkpoint_interval=0,
        enable_prefix_caching=True,
    )
    seq = SimpleNamespace(
        _seq_meta=meta,
        num_token_ids=length,
        num_history_ids=history,
        input_end_pos=history + length,
        prefill_input_shift=1,
        get_input_multimodals=lambda: {},
        prefix_cache=SimpleNamespace(multimodal_spans=[]),
        history_embeddings=SimpleNamespace(embeddings=[]),
    )
    plan = plan_long_context_chunk(seq, 8192)
    assert (plan.chunk_end, plan.checkpoint_step) == (expected_end, step)


def test_mixed_ic_copy_plan():
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent.agent import _save_cache_checkpoint

    copies = []
    state = SimpleNamespace(
        copy_slots=lambda s, d, checkpoint_only: copies.append((tuple(s), tuple(d), checkpoint_only))
    )
    inputs = SimpleNamespace(is_dummy=False)
    plan = ((1, 3, 1), (6, 7, 8))
    cache = CacheCheckpointInputs(ascend_kda_checkpoints=((0, 1, 4096, 2048),), state_save_plan=plan)
    _save_cache_checkpoint(inputs, cache, None, state)
    assert copies == [((3,), (7,), True)]
    _save_cache_checkpoint(inputs, CacheCheckpointInputs(state_save_plan=plan), None, state)
    assert copies[-1] == (*plan, True)


@pytest.mark.parametrize('ring', [False, True])
def test_ascend_kda_checkpoints_packed_cpu(ring):
    from lmdeploy.pytorch.backends.ascend.kda_checkpoint import checkpoint_prefill

    def run(tensors, carry, lengths):
        (x,) = tensors
        assert lengths == [0, x.size(1)]
        out = x.cumsum(1) + carry.reshape(1, 1, 1)
        return out, out[:, -1].reshape(1, 1, 1, 1)

    raw = torch.arange(1, 210, dtype=torch.float32).reshape(1, -1, 1)
    init = torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1)
    cu = [0, 66, 78, 209]
    jobs = {0: (64, 2112, (3, 4)), 2: (128, 128, (5,))}
    conv = torch.full((6, 7 if ring else 4, 1), -1.0)
    state = torch.full((6, 4, 1, 1, 1) if ring else (6, 1, 1, 1), -1.0)
    out, final = checkpoint_prefill(run, (raw,), init, cu, jobs, raw, conv, state)
    for row, (start, end) in enumerate(zip(cu, cu[1:])):
        ref = raw[:, start:end].cumsum(1) + row
        assert torch.equal(out[:, start:end], ref)
        assert final[row].item() == ref[0, -1].item()
        if row not in jobs:
            continue
        count, step, dest = jobs[row]
        for dst in dest:
            captured = state[dst, step % 4] if ring else state[dst]
            assert captured.item() == ref[0, count - 1].item()
            width = 4 if ring else 3
            for pos in range(width):
                idx = (step - width + pos) % 7 if ring else pos
                assert conv[dst, idx] == raw[0, start + count - width + pos]
    assert torch.all(state[:3] == -1) and torch.all(conv[:3] == -1)


def test_internal_boundary_local_and_store():
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.ascend.kda_checkpoint import bind_checkpoints
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync

    meta = SimpleNamespace(
        prefill_save_alignment=2048,
        prefill_save_last_only=True,
        compact_prefill_checkpoint_stride=64,
        prefix_cache_token_lookahead=1,
        store_checkpoint_interval=0,
        enable_prefix_caching=True,
    )
    seq = SimpleNamespace(
        _seq_meta=meta,
        num_token_ids=2180,
        num_history_ids=2048,
        num_valid_ids=4228,
        input_end_pos=4228,
        prefill_input_shift=1,
        logprob_start_pos=-1,
        logical_state=1,
        get_input_multimodals=lambda: {},
        prefix_cache=SimpleNamespace(multimodal_spans=[]),
        history_embeddings=SimpleNamespace(embeddings=[]),
    )
    maker = SimpleNamespace(
        _ssm_prefix_cache_enabled=lambda: True,
        compact_state_manager=None,
        spec_decoding=True,
        _prepare_prefill_cache_restore=Mock(return_value=(None, None)),
        _prepare_prefill_cache_save=Mock(return_value=(None, None)),
    )
    # Store can reserve a destination after the local reservation was declined.
    carrier = InputsMakerAsync._prepare_prefill_cache_inputs(maker, [seq])
    maker._prepare_prefill_cache_save.assert_called_once_with([seq], (4096,))
    assert carrier.ascend_kda_checkpoints == ((0, 1, 4096, 2048),)
    assert bind_checkpoints(carrier.ascend_kda_checkpoints, ((1,), (3,)), 4) == {0: (2048, 4096, (3,))}
    # Input-logprob batches skip MTP and cannot publish this snapshot.
    seq.logprob_start_pos = 0
    assert InputsMakerAsync._prepare_prefill_cache_inputs(maker, [seq]) is None


@pytest.mark.parametrize('ring', [False, True])
def test_kda_forward_saves_raw_history_and_keeps_fp32_carry(ring):
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl

    # Exercise the actual prefill path, replacing only the NPU operators.
    op = AscendKdaImpl.__new__(AscendKdaImpl)
    op.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x + 1)
    calls = []

    def chunk(q, k, v, gate, beta, scale, **kwargs):
        calls.append(kwargs['cu_seqlens'])
        initial = kwargs['initial_state']
        assert initial.dtype == torch.float32
        value = q.float().cumsum(1) + initial
        return value, value[:, -1:], None

    op.chunk_kda_fwd = chunk
    x = torch.arange(66 * 3, dtype=torch.float32).reshape(1, 66, 3)
    state = torch.zeros((3, 4, 1, 1, 1) if ring else (3, 1, 1, 1))
    conv = torch.full((3, 7 if ring else 4, 3), -1.0)
    ids = torch.tensor([0])
    meta = SimpleNamespace(
        is_decoding=False,
        is_multi_token_decoding=False,
        state_ids=ids,
        cache_seqlens=ids,
        q_seqlens=ids + 66,
        cu_seqlens=torch.tensor([0, 66]),
        ascend_kda_checkpoints={0: (64, 64, (1, 2))},
    )
    bias = torch.zeros(1)
    out = op.forward(x, x[:, :, :1], x[:, :, :1], None, None, bias, bias, conv, state, meta, 1, 1, -5.0)
    ref = (x[0, :, 0] + 1).cumsum(0)
    assert calls == [[0, 64], [0, 2]]
    torch.testing.assert_close(out.flatten(), ref)
    assert (state[0, 2] if ring else state[0]).item() == ref[-1]
    for dst in (1, 2):
        assert (state[dst, 0] if ring else state[dst]).item() == ref[63]
        for i in range(4 if ring else 3):
            pos = 60 + i if ring else 61 + i
            torch.testing.assert_close(conv[dst, pos % 7 if ring else i], x[0, pos])


def test_checkpoint_eligibility(monkeypatch):
    from lmdeploy.pytorch.backends.ascend.kda_checkpoint import supports_checkpoints
    from lmdeploy.pytorch.consts import GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE

    cache = SimpleNamespace(
        enable_prefix_caching=True, enable_replayssm=False, prefill_save_alignment=2048, compact_state_capacity=None
    )
    specs = [
        SimpleNamespace(name=name, prefix_checkpoint=True) for name in (GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE)
    ]
    model = SimpleNamespace(state_cache_specs=specs)
    monkeypatch.delenv('LMDEPLOY_ASCEND_KDA_PREFILL_CHECKPOINT', raising=False)
    assert not supports_checkpoints(cache, model)
    monkeypatch.setenv('LMDEPLOY_ASCEND_KDA_PREFILL_CHECKPOINT', '1')
    assert supports_checkpoints(cache, model)
    for field, value in [
        ('enable_prefix_caching', False),
        ('enable_replayssm', True),
        ('compact_state_capacity', object()),
        ('prefill_save_alignment', 100),
    ]:
        other = SimpleNamespace(**{**vars(cache), field: value})
        assert not supports_checkpoints(other, model)
    specs.append(SimpleNamespace(name='other', prefix_checkpoint=True))
    assert not supports_checkpoints(cache, model)


def test_connector_hashes_saved_boundary():
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.inputs_maker import _ForwardInputsTask

    cache = CacheCheckpointInputs(ascend_kda_checkpoints=((0, 1, 4096, 2048),))
    task = SimpleNamespace(maker=SimpleNamespace(spec_decoding=False), result=SimpleNamespace(cache_inputs=cache))
    inputs = SimpleNamespace(history_lengths=torch.tensor([2048, 0]), seq_length=torch.tensor([2180, 128]))
    assert _ForwardInputsTask._get_connector_token_lens(task, inputs) == (4096, 128)
    task.result.cache_inputs = None
    assert _ForwardInputsTask._get_connector_token_lens(task, inputs) == (4228, 128)
