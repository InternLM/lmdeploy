# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason='CUDA required')


@pytest.mark.parametrize('n', [0, 1, 17])
def test_ordered_expert_slots(n):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import accumulate_expert_slot_, gather_expert_slot
    torch.manual_seed(815)
    h, k = 129, 8
    experts = torch.randn((max(n * k, 1), h),
                          device='cuda',
                          dtype=torch.bfloat16)
    indices = torch.arange(n * k, device='cuda').reshape(n, k)
    ids = indices.clone()
    ids[:, 2] = -1
    indices[:, 2] = -1
    weights = torch.rand((n, k), device='cuda')
    weights[:, 2] = float('nan')
    out = torch.empty((n, h), device='cuda', dtype=torch.bfloat16)
    acc = torch.zeros((n, h), device='cuda')
    ref = acc.clone()
    for slot in range(k):
        gather_expert_slot(experts, indices, ids, slot, out)
        expected = experts[indices[:, slot].clamp_min(0)].clone()
        expected[ids[:, slot] < 0] = 0
        assert torch.equal(out, expected)
        accumulate_expert_slot_(acc, out, ids, weights, slot, 2.5)
        # BF16 value times FP32 weight fits exactly in FP64; one FP32 rounding models FMA.
        weight = weights[:, slot] * 2.5
        updated = (expected.double() * weight[:, None].double() +
                   ref.double()).float()
        ref = torch.where(ids[:, slot, None] >= 0, updated, ref)
        assert torch.equal(acc, ref)


@pytest.mark.parametrize('magnitude', [0., 1e-7, 1.])
@pytest.mark.parametrize('n', [0, 1, 17])
def test_ll_input_quantization(n, magnitude):
    if n and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('Triton E4M3 conversion requires SM89 or newer')
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import per_token_group_quant_fp8
    torch.manual_seed(815)
    x = (torch.randn((n * 2, 4096), device='cuda') * magnitude).bfloat16()[::2]
    q, scales = per_token_group_quant_fp8(x, 128, match_deepep_ll=True)
    groups = x.cpu().float().reshape(n, 32, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-4)
    inv = (448. / amax.double()).float()
    expected = (groups * inv[..., None]).clamp(-448,
                                               448).to(torch.float8_e4m3fn)
    assert torch.equal(q.cpu().float().reshape(n, 32, 128), expected.float())
    assert torch.equal(scales.cpu(), amax * (1. / 448.))


@pytest.mark.parametrize('n,h', [(0, 257), (1, 257), (8, 257), (64, 4096),
                                 (256, 4096), (2048, 4096)])
@pytest.mark.parametrize('strided', [False, True])
def test_local_bitexact(n, h, strided):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import (
        accumulate_expert_slot_,
        gather_expert_slot,
        pack_expert_slots,
        reduce_expert_slots,
    )
    torch.manual_seed(71)
    k = 8
    e = torch.randn((max(2, 2 * n), h), device='cuda', dtype=torch.bfloat16)
    indices = torch.randint(-1,
                            e.size(0), (n, k * (2 if strided else 1)),
                            device='cuda')
    ids = torch.randint(-1, 288, indices.shape, device='cuda')
    weights = torch.randn(ids.shape, device='cuda', dtype=torch.float32)
    if strided:
        indices = indices[:, ::2]
        ids = ids[:, ::2]
        weights = weights[:, ::2]
    old = []
    acc = torch.zeros((n, h), device='cuda', dtype=torch.float32)
    for slot in range(k):
        tmp = e.new_empty((n, h))
        gather_expert_slot(e, indices, ids, slot, tmp)
        old.append(tmp)
        accumulate_expert_slot_(acc, tmp, ids, weights, slot, 2.5)
    packed = pack_expert_slots(e, indices, ids)
    assert torch.equal(packed.view(n, k, h), torch.stack(old, 1))
    assert torch.equal(
        reduce_expert_slots(packed, ids, weights, 2.5, torch.bfloat16),
        acc.to(torch.bfloat16))


@pytest.mark.parametrize('n', [8, 64])
def test_graph_replay(n):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import (
        accumulate_expert_slot_,
        gather_expert_slot,
        pack_expert_slots,
        reduce_expert_slots,
    )
    h, k = 4096, 8
    e = torch.randn((n * k, h), device='cuda', dtype=torch.bfloat16)
    indices = torch.arange(n * k, device='cuda').view(n, k)
    ids = indices.clone()
    weights = torch.rand((n, k), device='cuda')
    for _ in range(2):
        reduce_expert_slots(pack_expert_slots(e, indices, ids), ids, weights,
                            2.5, torch.bfloat16)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = reduce_expert_slots(pack_expert_slots(e, indices, ids), ids,
                                     weights, 2.5, torch.bfloat16)
    for _ in range(3):
        e.normal_()
        weights.uniform_()
        ids[:, 2] = -1
        graph.replay()
        acc = torch.zeros((n, h), device='cuda', dtype=torch.float32)
        for slot in range(k):
            tmp = e.new_empty((n, h))
            gather_expert_slot(e, indices, ids, slot, tmp)
            accumulate_expert_slot_(acc, tmp, ids, weights, slot, 2.5)
        assert torch.equal(result, acc.bfloat16())
