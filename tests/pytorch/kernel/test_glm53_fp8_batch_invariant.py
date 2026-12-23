# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                                reason='GLM-5.3 BI requires Hopper')


def exact(a, b):
    assert torch.equal(a, b), (a.float() - b.float()).abs().max().item()


@pytest.mark.parametrize('rows', [2, 16, 32, 33, 128, 129, 256, 257, 1025])
@pytest.mark.parametrize('n', [1024, 6144, 24576])
@torch.inference_mode()
def test_fp8_linear_batch_rows(monkeypatch, rows, n):
    from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _build_linear_blocked_f8
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    torch.manual_seed(11)
    k = 4096
    op = _build_linear_blocked_f8(LinearBlockedF8BuildSpec(k, n, 128, False, torch.bfloat16, torch.float8_e4m3fn, None))
    w = torch.randn(n, k, device='cuda').to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, k // 128, device='cuda') / 32
    x = torch.randn(rows, k, dtype=torch.bfloat16, device='cuda')
    y = op.forward(x, w, s)
    for pos in {0, rows // 2, rows - 1}:
        exact(y[pos:pos + 1], op.forward(x[pos:pos + 1], w, s))


@pytest.mark.parametrize('rows', [2, 16, 32, 33, 128, 129, 256, 257, 1025])
@pytest.mark.parametrize('experts', [32, 288])
@torch.inference_mode()
def test_fp8_moe_batch_rows(monkeypatch, rows, experts):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.moe.blocked_fp8 import TritonFusedMoEBlockedF8Impl
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    torch.manual_seed(12)
    hidden, ffn, topk = 4096, 512, 8
    op = TritonFusedMoEBlockedF8Impl(topk, experts, out_dtype=torch.bfloat16, output_scale=2.5, fp32_acc=True)
    w1 = torch.randn(experts, ffn * 2, hidden, device='cuda').to(torch.float8_e4m3fn)
    w2 = torch.randn(experts, hidden, ffn, device='cuda').to(torch.float8_e4m3fn)
    s1 = torch.rand(experts, ffn * 2 // 128, hidden // 128, device='cuda') / 32
    s2 = torch.rand(experts, hidden // 128, ffn // 128, device='cuda') / 16
    x = torch.randn(rows, hidden, device='cuda', dtype=torch.bfloat16) / 8
    x[-1] *= 100  # Exercise the GLM activation clamp as well as its linear region.
    ids = torch.rand(rows, experts, device='cuda').topk(topk, dim=-1).indices
    weights = torch.rand(rows, topk, device='cuda')
    weights /= weights.sum(-1, keepdim=True)

    from lmdeploy.pytorch.models.glm5_next import _GLM53_COMPACT_FP8_MOE_ACT

    def run(x, ids, weights):
        return op.forward(x, weights, ids, w1, s1, w2, s2, act_func=_GLM53_COMPACT_FP8_MOE_ACT)

    y = run(x, ids, weights)
    for pos in {0, rows // 2, rows - 1}:
        exact(y[pos:pos + 1], run(x[pos:pos + 1], ids[pos:pos + 1], weights[pos:pos + 1]))
