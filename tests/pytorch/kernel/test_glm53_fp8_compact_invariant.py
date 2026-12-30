# Copyright (c) OpenMMLab. All rights reserved.
"""Same-MMA compact scheduling must match the original invariant path."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                                reason='GLM-5.3 BI requires Hopper')


@pytest.fixture(scope='module')
def weights():
    torch.manual_seed(555)
    e, h, f = 288, 4096, 512
    w1 = torch.randn(e, 2 * f, h, device='cuda').to(torch.float8_e4m3fn)
    w2 = torch.randn(e, h, f, device='cuda').to(torch.float8_e4m3fn)
    s1 = torch.rand(e, 2 * f // 128, h // 128, device='cuda') / 32
    s2 = torch.rand(e, h // 128, f // 128, device='cuda') / 16
    return w1, s1, w2, s2


def byte_equal(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('rows', [128, 129, 384, 2048])
@torch.inference_mode()
def test_compact_same_mma_graph_and_target_rows(monkeypatch, weights, rows):
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.kernels.cuda.moe import blocked_fp8 as mod
    from lmdeploy.pytorch.models.glm5_next import _GLM53_COMPACT_FP8_MOE_ACT

    w1, s1, w2, s2 = weights
    x = torch.randn(rows, 4096, device='cuda', dtype=torch.bfloat16) / 8
    q, scale = quant_fp8(x, 128, dtype=torch.float8_e4m3fn)
    ids = torch.rand(rows, 288, device='cuda').topk(8, dim=-1).indices
    scores = torch.rand(rows, 8, device='cuda')
    scores /= scores.sum(-1, keepdim=True)

    def run(q=q, scale=scale, ids=ids, scores=scores):
        return mod.fused_moe_blocked_fp8(
            q, scale, w1, s1, w2, s2, scores, ids, 8, out_dtype=torch.bfloat16,
            output_scale=2.5, fp32_acc=True, batch_invariant=True, act_func=_GLM53_COMPACT_FP8_MOE_ACT)

    calls = []
    original = mod.fused_moe_blocked_fp8_compact_kernel_launcher

    def compact(*args, **kwargs):
        calls.append((kwargs['block_m'], kwargs['block_n'], kwargs.get('transpose_mma', False)))
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mod, 'fused_moe_blocked_fp8_compact_kernel_launcher', compact)
        actual = run()
    assert calls == ([(64, 128, False)] * 2 if rows > 128 else [])
    with monkeypatch.context() as patch:
        patch.setattr(mod, '_supports_compact_blocked_fp8_moe', lambda *a, **kw: False)
        byte_equal(actual, run())
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            actual = run()
        for step in range(4):
            x.normal_()
            x[-1] *= 100
            new_q, new_scale = quant_fp8(x, 128, dtype=torch.float8_e4m3fn)
            q.copy_(new_q)
            scale.copy_(new_scale)
            new_ids = (torch.arange(8, device='cuda').expand_as(ids) if step % 2 else
                       torch.rand(rows, 288, device='cuda').topk(8, dim=-1).indices)
            ids.copy_(new_ids)
            scores.uniform_()
            scores /= scores.sum(-1, keepdim=True)
            graph.replay()
            with monkeypatch.context() as patch:
                patch.setattr(mod, '_supports_compact_blocked_fp8_moe', lambda *a, **kw: False)
                byte_equal(actual, run())
                for pos in [0, rows // 2, rows - 1]:
                    byte_equal(actual[pos:pos + 1], run(q[pos:pos + 1], scale[pos:pos + 1],
                                                       ids[pos:pos + 1], scores[pos:pos + 1]))
    finally:
        graph.reset()
