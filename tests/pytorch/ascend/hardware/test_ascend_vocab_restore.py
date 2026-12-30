# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.mark.parametrize('rows', [1, 49, 192])
def test_restore_nonprefix(rows):
    """Compare with scatter, including holes, all-kept and all-masked words."""
    from lmdeploy.pytorch.kernels.ascend.ascendc.vocab_restore import try_restore

    logits = torch.randn((rows, 154880), device='npu').round_()
    logits[0, 0] = torch.nan
    logits[0, 1] = -0.0
    logits[0, 2] = torch.inf
    before = logits.clone()
    scores, ids = logits.sort(1, descending=True)
    scores[::3, 1::3] = -torch.inf
    scores[1::3, :] = -torch.inf
    actual = try_restore(logits, ids, scores)
    if actual is None:
        pytest.skip('requires the 910C vocab_restore library')
    expected = torch.full_like(logits, -torch.inf).scatter_(1, ids, scores)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(logits.view(torch.int32), before.view(torch.int32))


def test_vocab_restore_graph(monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
    from lmdeploy.pytorch.kernels.ascend.ascendc.vocab_restore import _launcher

    x = torch.randn((16, 154880), device='npu')
    if _launcher(x.device) is None:
        pytest.skip('requires the 910C vocab_restore library')
    monkeypatch.setattr(envs, 'ascend_vocab_restore', 'ascendc')
    monkeypatch.setattr(envs, 'ascend_vocab_mask_sort', True)
    p = torch.full((16,), .95, device='npu')
    proc = FusedLogitsProcessor(SamplingInputs(max_top_k=0, top_p=p))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            proc.filter_logits(x)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = proc.filter_logits(x)

    monkeypatch.setattr(envs, 'ascend_vocab_mask_sort', False)
    for mass in (.95, .01, .99999, 1.):
        x.normal_(0., 8.)
        x[:, ::2] = -torch.inf
        p.fill_(mass)
        expected = proc.filter_logits(x)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
