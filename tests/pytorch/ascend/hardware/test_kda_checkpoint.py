# Copyright (c) OpenMMLab. All rights reserved.
"""GLM prefill checkpoint tests for Ascend."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    'prefix,tail,history', [(64, 1, 0), (128, 31, 2048), (2048, 452, 102400), (4096, 37, 8192), (6144, 2048, 16384)]
)
@torch.inference_mode()
def test_ascend_kda_checkpoint(prefix, tail, history):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires 910C')
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl

    torch.manual_seed(34)
    op = AscendKdaImpl()
    h, d, n = 8, 128, prefix + tail
    dev = 'npu'

    def rand(*dims):
        return torch.randn(*dims, device=dev, dtype=torch.bfloat16)

    x, gate, beta = rand(1, n, 3 * h * d), rand(1, n, h * d), rand(1, n, h)
    weight = torch.randn(3 * h * d, 4, device=dev, dtype=torch.float32) * 0.1
    a = torch.zeros(h, device=dev, dtype=torch.float32)
    bias = torch.full((h * d,), -3.0, device=dev, dtype=torch.float32)
    conv = rand(5, 7, 3 * h * d)
    state = torch.randn(5, 4, h, d, d, device=dev, dtype=torch.float32) * 0.01
    c, s = conv.clone(), state.clone()

    def run(start, length, slot, ckpt, cs, ss):
        begin = history + start
        end = begin + length
        ids = torch.tensor([slot], device=dev, dtype=torch.int32)
        conv_read = torch.arange(begin - 3, begin, device=dev)[None] % 7
        conv_write = torch.arange(end - 4, end, device=dev)[None] % 7
        meta = SimpleNamespace(
            is_decoding=False,
            is_multi_token_decoding=False,
            ascend_kda_checkpoints=ckpt,
            conv_state_indices=ids,
            state_ids=ids,
            q_seqlens=ids * 0 + length,
            cu_seqlens=torch.tensor([0, length], device=dev, dtype=torch.int32),
            cache_seqlens=ids * 0 + begin,
            has_initial_state=(ids * 0 + begin) > 0,
            spec_conv_offsets=(conv_read, conv_write),
            spec_state_offsets=(ids * 0 + begin % 4, ids * 0 + end % 4),
        )
        data = [z[:, start : start + length].contiguous() for z in (x, gate, beta)]
        return op.forward(*data, weight, None, a, bias, cs, ss, meta, h, d, -5.0)

    step = history + prefix
    ref1 = run(0, prefix, 1, None, conv, state)
    actual = run(0, n, 1, {0: (prefix, step, (2, 3))}, c, s)
    for dst in (2, 3):
        assert torch.equal(s[dst, step % 4], state[1, step % 4])
        for pos in range(step - 4, step):
            assert torch.equal(c[dst, pos % 7], conv[1, pos % 7])
    ref2 = run(prefix, tail, 1, None, conv, state)
    resume = run(prefix, tail, 2, None, c, s)
    assert torch.equal(ref2, resume)
    assert torch.equal(state[1, (history + n) % 4], s[2, (history + n) % 4])
    torch.testing.assert_close(actual, torch.cat([ref1, ref2], 1), rtol=0.02, atol=0.002)
    torch.testing.assert_close(s[1, (history + n) % 4], state[1, (history + n) % 4], rtol=0.01, atol=0.001)
