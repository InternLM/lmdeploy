# Copyright (c) OpenMMLab. All rights reserved.
from pathlib import Path

import pytest
import torch


@pytest.fixture
def recovery():
    from lmdeploy.pytorch.kernels.ascend.ascendc import fused_recovery as op
    if not Path(op.__file__).with_name('librecover.so').is_file():
        pytest.skip('build fused_recovery on 910C before running this test')
    if not torch.npu.get_device_name(0).startswith('Ascend910_93'):
        pytest.skip('requires 910C')
    return op


def tensors(rows):
    gen = torch.Generator().manual_seed(822)
    probs = torch.zeros((3 * rows, 154880))
    probs[::3].uniform_(generator=gen)
    probs[1::3, ::257] = 0.25
    probs[2::3, [0, 1, 63, 64, 2559, 2560, 154879]] = 0.125
    draft = probs.argmax(dim=1).int()
    probs /= probs.sum(1, keepdim=True)
    rejected = torch.arange(rows, dtype=torch.int32) % 4 - 1
    seeds = torch.randint(-2**62, 2**62, (4 * rows,), generator=gen)
    offsets = torch.randint(0, 2**39, (4 * rows,), generator=gen)
    return probs.npu(), draft.npu(), rejected.npu(), seeds.npu()[::4], offsets.npu()[::4]


def reference(p, d, r, s, o):
    from lmdeploy.pytorch.kernels.default.random import rejection_uniform
    rows = torch.arange(len(r), device=r.device)
    pos = r.clamp_min(0)
    idx = rows * 3 + pos
    probs = p[idx].clone()
    probs[rows, d[idx].long()] = 0.
    u = rejection_uniform(s[:, None], (o + pos)[:, None],
                          torch.arange(p.shape[1], device=r.device), 2, dtype=torch.float32)
    winner = (probs * (-torch.log1p(-u)).reciprocal()).argmax(1)
    cols = torch.arange(4, device=r.device)
    return torch.where(cols == r[:, None], winner[:, None], -9).int()


@pytest.mark.parametrize('rows', [1, 16, 24, 25, 32, 33, 36, 37, 48])
def test_recover_graph(recovery, rows):
    args = tensors(rows)
    p, d, r, s, o = args
    out = torch.full((rows, 4), -9, dtype=torch.int32, device=p.device)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        assert recovery.try_recover(*args, out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out.fill_(-9)
        assert recovery.try_recover(*args, out)
    for step in range(4):
        r.copy_((torch.arange(rows, device=r.device, dtype=r.dtype) + step) % 4 - 1)
        o.add_(17)
        expected = reference(*args)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(out, expected)


def test_recover_dispatch(recovery, monkeypatch):
    from lmdeploy.pytorch.backends.ascend.rejection_sampling import AscendRejectionSamplingImpl
    p, d, r, s, o = tensors(32)
    logits = p.log().view(32, 3, -1)
    impl = AscendRejectionSamplingImpl()
    called = []
    original = recovery.try_recover

    def checked(*args):
        called.append(original(*args))
        return called[-1]

    monkeypatch.setattr(recovery, 'try_recover', checked)
    monkeypatch.setenv('DLINFER_ASCEND_REJECT_SAMPLE_USE_TRITON', '1')
    monkeypatch.setenv('LMDEPLOY_ASCEND_PHILOX', '1')

    def run(flag):
        monkeypatch.setenv('LMDEPLOY_ASCEND_FUSED_RECOVERY', flag)
        return impl.forward(logits, d.view(32, 3).long(), r.long() + 1, is_greedy=None,
                            random_seeds=s, random_offsets=o)

    ref, new = run('0'), run('1')
    assert called == [True]
    assert all(torch.equal(x, y) for x, y in zip(ref, new))
    assert not original(p, d, r, s, o, torch.empty((32, 3), device=p.device, dtype=torch.int32))
