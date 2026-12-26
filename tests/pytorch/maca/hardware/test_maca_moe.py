# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware precision tests for MACA FusedMoE and SoftmaxTopK (Qwen3.5-35B-A3B
geometry + EP)."""

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.maca.moe import MacaFusedMoEImpl, MacaSoftmaxTopKImpl


def _ref_fused_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool = False,
    expert_offset: int = 0,
    output_scale: float = 1.0,
) -> torch.Tensor:
    num_tokens, hidden = x.shape
    local_e = w1.size(0)
    tw = topk_weights.float()
    if renormalize:
        tw = tw / tw.sum(dim=-1, keepdim=True)
    tw = tw * output_scale

    out = torch.zeros((num_tokens, hidden), device=x.device, dtype=torch.float32)
    for t in range(num_tokens):
        xt = x[t].float()
        for k in range(topk_ids.size(1)):
            e = int(topk_ids[t, k].item()) - expert_offset
            if 0 <= e < local_e:
                gu = F.linear(xt, w1[e].float())
                g, u = gu.chunk(2, dim=-1)
                h = F.silu(g) * u
                out[t] += tw[t, k] * F.linear(h, w2[e].float())
    return out.to(x.dtype)


@pytest.mark.parametrize('num_tokens,num_experts,top_k,hidden,inter', [
    (4, 256, 8, 512, 256),   # Decode batch with Qwen3.5-35B-A3B 256 experts / top-8
    (37, 64, 8, 256, 128),   # Prefill batch
])
@pytest.mark.parametrize('id_dtype', [torch.int64, torch.int32])
@pytest.mark.parametrize('renormalize', [False, True])
def test_fused_moe_tp_precision(num_tokens, num_experts, top_k, hidden, inter, id_dtype, renormalize):
    torch.manual_seed(55)
    x = torch.randn((num_tokens, hidden), device='cuda', dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, 2 * inter, hidden), device='cuda', dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), device='cuda', dtype=torch.bfloat16) * 0.05
    router_logits = torch.randn((num_tokens, num_experts), device='cuda', dtype=torch.bfloat16)

    router = MacaSoftmaxTopKImpl(top_k=top_k)
    topk_weights, topk_ids = router.forward(router_logits)
    assert topk_weights.shape == (num_tokens, top_k)
    assert topk_ids.shape == (num_tokens, top_k)
    topk_ids = topk_ids.to(id_dtype)

    # Check router vs PyTorch reference (allowing tie-order swaps on equal BF16 logits)
    ref_probs = torch.softmax(router_logits.float(), dim=-1)
    ref_w, ref_i = torch.topk(ref_probs, k=top_k, dim=-1)
    assert (topk_weights.float() - ref_w.float()).abs().max().item() < 1e-5
    gathered_ref_w = ref_probs.gather(-1, topk_ids.to(torch.int64))
    assert (topk_weights.float() - gathered_ref_w).abs().max().item() < 1e-5

    # Also verify exact expert ID order when router logits have no ties.
    distinct_logits = router_logits.float() + torch.arange(num_experts, device='cuda', dtype=torch.float32) * 1e-4
    dw, di = router.forward(distinct_logits)
    ref_dw, ref_di = torch.topk(torch.softmax(distinct_logits, dim=-1), k=top_k, dim=-1)
    assert (dw.float() - ref_dw.float()).abs().max().item() < 1e-5
    assert torch.equal(di.to(torch.int64), ref_di)

    impl = MacaFusedMoEImpl(top_k=top_k, num_experts=num_experts, renormalize=renormalize)
    out = impl.forward(x, topk_weights, topk_ids, w1, w2)
    ref = _ref_fused_moe(x, w1, w2, topk_weights, topk_ids, renormalize=renormalize)

    cos_sim = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert cos_sim > 0.999 and max_diff < 2e-2, f'fused_moe cos={cos_sim}, max_diff={max_diff}'


def test_fused_moe_ep_slice_precision():
    torch.manual_seed(88)
    num_tokens, total_experts, local_experts, top_k = 16, 128, 32, 8
    expert_offset = 64
    hidden, inter = 256, 128

    x = torch.randn((num_tokens, hidden), device='cuda', dtype=torch.bfloat16) * 0.2
    w1_local = torch.randn((local_experts, 2 * inter, hidden), device='cuda', dtype=torch.bfloat16) * 0.05
    w2_local = torch.randn((local_experts, hidden, inter), device='cuda', dtype=torch.bfloat16) * 0.05
    logits = torch.randn((num_tokens, total_experts), device='cuda', dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, k=top_k, dim=-1)

    impl = MacaFusedMoEImpl(top_k=top_k, num_experts=total_experts, renormalize=True, fp32_acc=True)
    expert_list = list(range(expert_offset, expert_offset + local_experts))
    out = impl.forward(x, topk_weights, topk_ids, w1_local, w2_local, expert_list=expert_list)
    ref = _ref_fused_moe(x, w1_local, w2_local, topk_weights, topk_ids, renormalize=True, expert_offset=expert_offset)

    cos_sim = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert cos_sim > 0.999 and max_diff < 2e-2, f'EP fused_moe cos={cos_sim}, max_diff={max_diff}'

    # Verify custom act_func receiving full [M*topk, 2*inter] tensor (LMDeploy contract)
    def _custom_silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
        g, u = gate_up.chunk(2, dim=-1)
        return F.silu(g) * u

    out_act = impl.forward(
        x,
        topk_weights,
        topk_ids,
        w1_local,
        w2_local,
        expert_list=expert_list,
        act_func=_custom_silu_mul,
    )
    torch.testing.assert_close(out_act, out, atol=1e-2, rtol=1e-2)


def test_fused_moe_fallback_cudagraph_dynamic_replay(monkeypatch):
    """Verify the pure-PyTorch moe_align_block_size fallback captures in
    CUDAGraph and replays accurately with changed routing when mcoplib is
    unavailable."""
    import importlib

    fused_moe_mod = importlib.import_module('lmdeploy.pytorch.kernels.maca.fused_moe')
    monkeypatch.setattr(fused_moe_mod, 'has_mcoplib', lambda: False)

    torch.manual_seed(91)
    num_tokens, num_experts, top_k, hidden, inter = 4, 8, 2, 128, 64
    x = torch.randn((num_tokens, hidden), device='cuda', dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, 2 * inter, hidden), device='cuda', dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), device='cuda', dtype=torch.bfloat16) * 0.05
    topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], device='cuda', dtype=torch.int32)
    topk_weights = torch.full((num_tokens, top_k), 0.5, device='cuda', dtype=torch.float32)

    impl = MacaFusedMoEImpl(top_k=top_k, num_experts=num_experts, renormalize=False, fp32_acc=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _ = impl.forward(x, topk_weights, topk_ids, w1, w2)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_buf = impl.forward(x, topk_weights, topk_ids, w1, w2)

    # Mutate routing in-place (skewed experts + different weights) and replay
    new_ids = torch.tensor([[7, 0], [7, 7], [3, 7], [0, 3]], device='cuda', dtype=torch.int32)
    new_weights = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.8, 0.2], [0.5, 0.5]], device='cuda', dtype=torch.float32)
    topk_ids.copy_(new_ids)
    topk_weights.copy_(new_weights)
    graph.replay()
    torch.cuda.synchronize()

    ref = _ref_fused_moe(x, w1, w2, new_weights, new_ids, renormalize=False)
    cos_sim = F.cosine_similarity(out_buf.float().flatten(), ref.float().flatten(), dim=0).item()
    max_diff = (out_buf.float() - ref.float()).abs().max().item()
    assert cos_sim > 0.999 and max_diff < 2e-2, f'fallback CG replay cos={cos_sim}, max_diff={max_diff}'
