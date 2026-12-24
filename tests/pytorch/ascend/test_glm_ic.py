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
    carrier = CacheCheckpointInputs(ascend_ic=rows, state_save_plan=save).to_device('cpu')
    assert bind_checkpoints(carrier.ascend_ic, carrier.state_save_plan, 10) == {0: (2048, 4096, (6, 8))}
    for invalid in [((1,), (1,)), ((1, 2), (6, 6)), ((1,), (10,))]:
        with pytest.raises(ValueError):
            bind_checkpoints(rows, invalid, 10)
    with pytest.raises(ValueError):
        bind_checkpoints(((0, 1, 64, 3),), save, 10)


@pytest.mark.parametrize('prefix,tail,history', [(64, 1, 0), (128, 31, 2048), (2048, 452, 102400),
                                                (4096, 37, 8192), (6144, 2048, 16384)])
@torch.inference_mode()
def test_ascend_kda_checkpoint(monkeypatch, prefix, tail, history):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires 910C')
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl

    monkeypatch.setenv('LMD_GLM53_PACKED_PREFILL_CONV', '1')
    torch.manual_seed(34)
    op = AscendKdaImpl()
    h, d, n = 8, 128, prefix + tail
    dev = 'npu'

    def rand(*dims):
        return torch.randn(*dims, device=dev, dtype=torch.bfloat16)

    x, gate, beta = rand(1, n, 3*h*d), rand(1, n, h*d), rand(1, n, h)
    weight = torch.randn(3*h*d, 4, device=dev, dtype=torch.float32) * .1
    a = torch.zeros(h, device=dev, dtype=torch.float32)
    bias = torch.full((h*d,), -3., device=dev, dtype=torch.float32)
    conv = rand(5, 7, 3*h*d)
    state = torch.randn(5, 4, h, d, d, device=dev, dtype=torch.float32) * .01
    c, s = conv.clone(), state.clone()

    def run(start, length, slot, ckpt, cs, ss):
        begin = history + start
        end = begin + length
        ids = torch.tensor([slot], device=dev, dtype=torch.int32)
        conv_read = torch.arange(begin-3, begin, device=dev)[None] % 7
        conv_write = torch.arange(end-4, end, device=dev)[None] % 7
        meta = SimpleNamespace(
            is_decoding=False, is_multi_token_decoding=False, ascend_ic=ckpt,
            conv_state_indices=ids, state_ids_i64=ids.long(), state_ids=ids,
            cu_seqlens=torch.tensor([0, length], device=dev, dtype=torch.int32),
            cache_seqlens=ids*0+begin, has_initial_state=(ids*0+begin)>0,
            spec_conv_offsets=(conv_read, conv_write),
            spec_state_offsets=(ids*0+begin%4, ids*0+end%4))
        data = [z[:, start:start+length].contiguous() for z in (x, gate, beta)]
        return op.forward(*data, weight, None, a, bias, cs, ss, meta, h, d, -5.)

    step = history + prefix
    ref1 = run(0, prefix, 1, None, conv, state)
    actual = run(0, n, 1, {0: (prefix, step, (2, 3))}, c, s)
    for dst in (2, 3):
        assert torch.equal(s[dst, step%4], state[1, step%4])
        for pos in range(step-4, step):
            assert torch.equal(c[dst, pos%7], conv[1, pos%7])
    ref2 = run(prefix, tail, 1, None, conv, state)
    resume = run(prefix, tail, 2, None, c, s)
    assert torch.equal(ref2, resume)
    assert torch.equal(state[1, (history+n)%4], s[2, (history+n)%4])
    torch.testing.assert_close(actual, torch.cat([ref1, ref2], 1), rtol=.02, atol=.002)
    torch.testing.assert_close(s[1, (history+n)%4], state[1, (history+n)%4], rtol=.01, atol=.001)


@pytest.mark.parametrize('stride,history,length,expected_end,step', [
    (0, 0, 5113, 4096, 0),
    (64, 0, 5113, 5113, 4096),
    (64, 114688, 6976, 121664, 120832),
    (64, 4096, 1017, 5113, 0),
    (64, 1, 5112, 4096, 4096),
    (64, 0, 4096, 4096, 2048),
])
def test_ascend_ic_planner(stride, history, length, expected_end, step):
    from lmdeploy.pytorch.long_context import plan_long_context_chunk

    meta = SimpleNamespace(prefill_save_alignment=2048, prefill_save_last_only=True,
                           compact_prefill_checkpoint_stride=stride, prefix_cache_token_lookahead=1)
    seq = SimpleNamespace(_seq_meta=meta, num_token_ids=length, num_history_ids=history,
                          input_end_pos=history + length, prefill_input_shift=1,
                          get_input_multimodals=lambda: {},
                          prefix_cache=SimpleNamespace(multimodal_spans=[]),
                          history_embeddings=SimpleNamespace(embeddings=[]))
    plan = plan_long_context_chunk(seq, 8192)
    assert (plan.chunk_end, plan.checkpoint_step) == (expected_end, step)


def test_mixed_ic_copy_plan():
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent.agent import _save_cache_checkpoint

    copies = []
    state = SimpleNamespace(copy_slots=lambda s, d, checkpoint_only: copies.append((tuple(s), tuple(d), checkpoint_only)))
    inputs = SimpleNamespace(is_dummy=False)
    plan = ((1, 3, 1), (6, 7, 8))
    cache = CacheCheckpointInputs(ascend_ic=((0, 1, 4096, 2048),), state_save_plan=plan)
    _save_cache_checkpoint(inputs, cache, None, state)
    assert copies == [((3,), (7,), True)]
    _save_cache_checkpoint(inputs, CacheCheckpointInputs(state_save_plan=plan), None, state)
    assert copies[-1] == (*plan, True)


@pytest.mark.parametrize('ring', [False, True])
def test_ascend_ic_packed_cpu(ring):
    from lmdeploy.pytorch.backends.ascend.kda_checkpoint import checkpoint_prefill

    def run(tensors, carry, lengths):
        x, = tensors
        assert lengths == [0, x.size(1)]
        out = x.cumsum(1) + carry.reshape(1, 1, 1)
        return out, out[:, -1].reshape(1, 1, 1, 1)

    raw = torch.arange(1, 210, dtype=torch.float32).reshape(1, -1, 1)
    init = torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1)
    cu = [0, 66, 78, 209]
    jobs = {0: (64, 2112, (3, 4)), 2: (128, 128, (5,))}
    conv = torch.full((6, 7 if ring else 3, 1), -1.)
    state = torch.full((6, 4, 1, 1, 1) if ring else (6, 1, 1, 1), -1.)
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
