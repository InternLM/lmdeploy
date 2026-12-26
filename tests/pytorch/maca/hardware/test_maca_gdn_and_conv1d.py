# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware precision tests for MACA CausalConv1d and GatedDeltaRule (prefill +
decode + pad_slot=-1)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.maca.causal_conv1d import MacaCausalConv1dImpl
from lmdeploy.pytorch.backends.maca.gated_delta_rule import MacaGatedDeltaRuleImpl


def _ref_causal_conv1d_seq(
    x_dt: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    init_state: torch.Tensor,
):
    """Reference conv1d for one sequence: x_dt [D, T], weight [D, W], init_state [D, W-1]."""
    dim, width = weight.shape
    x_cat = torch.cat([init_state.float(), x_dt.float()], dim=-1)
    bias_f32 = None if bias is None else bias.float()
    out = F.conv1d(x_cat.unsqueeze(0), weight.float().unsqueeze(1), bias_f32, groups=dim).squeeze(0)
    out = F.silu(out).to(x_dt.dtype)
    final_state = x_cat[:, -(width - 1):].to(x_dt.dtype)
    return out, final_state


def test_causal_conv1d_varlen_short_prefill_and_padded_decode():
    torch.manual_seed(31)
    dim, width, num_slots = 256, 4, 8
    weight = torch.randn((dim, 1, width), device='cuda', dtype=torch.bfloat16) * 0.2
    conv_state = torch.randn((num_slots, dim, width), device='cuda', dtype=torch.bfloat16)
    conv_state_ref = conv_state.clone()
    impl = MacaCausalConv1dImpl()

    # Prefill batch of 3 sequences:
    # seq0: fresh len=9 (slot 2)
    # seq1: resumed short prefill len=2 < width-1=3 (slot 5) -> must preserve prior history!
    # seq2: fresh short prefill len=1 (slot 1)
    lens = [9, 2, 1]
    cu = torch.tensor([0, 9, 11, 12], device='cuda', dtype=torch.int32)
    x = torch.randn((1, sum(lens), dim), device='cuda', dtype=torch.bfloat16)
    has_init = torch.tensor([False, True, False], device='cuda', dtype=torch.bool)
    state_ids = torch.tensor([2, 5, 1], device='cuda', dtype=torch.int32)

    meta_pre = SimpleNamespace(
        is_decoding=False,
        is_multi_token_decoding=False,
        cu_seqlens=cu,
        has_initial_state=has_init,
        conv_state_indices=state_ids,
        spec_conv_offsets=None,
        cache_seqlens=None,
    )
    out_pre = impl.forward(x, weight, None, conv_state, meta_pre, activation='silu')

    ref_outs = []
    for s, e, slot, hi in zip([0, 9, 11], [9, 11, 12], [2, 5, 1], [False, True, False]):
        if hi:
            init_s = conv_state_ref[slot, :, -(width - 1):]
        else:
            init_s = torch.zeros((dim, width - 1), device='cuda', dtype=torch.bfloat16)
        ro, rs = _ref_causal_conv1d_seq(x[0, s:e].t(), weight[:, 0], None, init_s)
        ref_outs.append(ro.t())
        conv_state_ref[slot, :, -(width - 1):] = rs
    ref_pre = torch.cat(ref_outs, dim=0).unsqueeze(0)
    assert (out_pre.float() - ref_pre.float()).abs().max().item() < 2e-2
    # Untouched slot 0 must stay exact
    torch.testing.assert_close(conv_state[0], conv_state_ref[0], atol=0.0, rtol=0.0)

    # 4 decode steps with padded batch size 4 -> 2 real slots [2, 5] + 2 padded slots [-1, -1]
    pad_slot_snapshot = conv_state[0].clone()
    dec_state_ids = torch.tensor([2, 5, -1, -1], device='cuda', dtype=torch.int32)
    meta_dec = SimpleNamespace(
        is_decoding=True,
        is_multi_token_decoding=False,
        cu_seqlens=torch.arange(5, device='cuda', dtype=torch.int32),
        has_initial_state=None,
        conv_state_indices=dec_state_ids,
        spec_conv_offsets=None,
        cache_seqlens=None,
    )
    for _ in range(4):
        x_dec = torch.randn((1, 4, dim), device='cuda', dtype=torch.bfloat16)
        out_dec = impl.forward(x_dec, weight, None, conv_state, meta_dec, activation='silu')
        # Padded outputs must be exact zeros (no NaN/garbage)
        assert torch.all(out_dec[0, 2:] == 0)
        # Slot 0 must NEVER be touched by -1 padded rows
        torch.testing.assert_close(conv_state[0], pad_slot_snapshot, atol=0.0, rtol=0.0)
        for b, slot in enumerate([2, 5]):
            hist = conv_state_ref[slot, :, -(width - 1):]
            ro, rs = _ref_causal_conv1d_seq(x_dec[0, b:b + 1].t(), weight[:, 0], None, hist)
            conv_state_ref[slot, :, -(width - 1):] = rs
            assert (out_dec[0, b].float() - ro[:, 0].float()).abs().max().item() < 2e-2


def test_causal_conv1d_ring_wraparound_and_width1():
    """Verify ring modulo wraparound at small cache_seqlens=1 and width=1
    safety."""
    from lmdeploy.pytorch.kernels.maca.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    dim, state_len = 64, 5
    state = torch.zeros((2, dim, state_len), device='cuda', dtype=torch.float32)
    state[0, :, 0] = 2.0  # position 0 history
    w = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device='cuda', dtype=torch.float32).expand(dim, 4).contiguous()
    x = torch.full((1, dim), 5.0, device='cuda', dtype=torch.float32)
    out = causal_conv1d_update(
        x,
        state,
        w,
        activation=None,
        conv_state_indices=torch.tensor([0], device='cuda', dtype=torch.int32),
        cache_seqlens=torch.tensor([1], device='cuda', dtype=torch.int32),
    )
    # Expected: 0*1 + 0*2 + state[0]*3 + x*4 = 2*3 + 5*4 = 26.0
    torch.testing.assert_close(out, torch.full_like(out, 26.0), atol=1e-4, rtol=1e-4)

    # width=1 must not crash or touch conv_states with -0: slice
    w1 = torch.ones((dim, 1), device='cuda', dtype=torch.bfloat16)
    x1 = torch.randn((dim, 4), device='cuda', dtype=torch.bfloat16)
    out1 = causal_conv1d_fn(
        x1,
        w1,
        activation='silu',
        conv_states=state.to(torch.bfloat16),
        cache_indices=torch.tensor([0], device='cuda', dtype=torch.int32),
    )
    torch.testing.assert_close(out1, F.silu(x1), atol=2e-2, rtol=2e-2)


def test_causal_conv1d_fp16_activations_with_bf16_conv_state():
    """Verify fp16 activations with default bf16 conv_state across prefill and
    decode."""
    from lmdeploy.pytorch.kernels.maca.causal_conv1d import causal_conv1d_update

    torch.manual_seed(43)
    dim, width, num_slots = 256, 4, 6
    weight = torch.randn((dim, 1, width), device='cuda', dtype=torch.float16) * 0.2
    bias = torch.randn((dim, ), device='cuda', dtype=torch.float16) * 0.05
    conv_state = torch.randn((num_slots, dim, width), device='cuda', dtype=torch.bfloat16)
    conv_state_ref = conv_state.clone()
    impl = MacaCausalConv1dImpl()

    # Varlen prefill (fresh + resumed) with fp16 x and bf16 conv_state
    cu = torch.tensor([0, 6, 8], device='cuda', dtype=torch.int32)
    x_pre = torch.randn((1, 8, dim), device='cuda', dtype=torch.float16)
    has_init = torch.tensor([False, True], device='cuda', dtype=torch.bool)
    state_ids = torch.tensor([1, 3], device='cuda', dtype=torch.int32)
    meta_pre = SimpleNamespace(
        is_decoding=False,
        is_multi_token_decoding=False,
        cu_seqlens=cu,
        has_initial_state=has_init,
        conv_state_indices=state_ids,
        spec_conv_offsets=None,
        cache_seqlens=None,
    )
    out_pre = impl.forward(x_pre, weight, bias, conv_state, meta_pre, activation='silu')
    assert out_pre.dtype == torch.float16
    assert conv_state.dtype == torch.bfloat16

    ref_outs = []
    for s, e, slot, hi in zip([0, 6], [6, 8], [1, 3], [False, True]):
        init_s = conv_state_ref[slot, :, -(width - 1):] if hi else torch.zeros(
            (dim, width - 1), device='cuda', dtype=torch.bfloat16)
        ro, rs = _ref_causal_conv1d_seq(x_pre[0, s:e].t(), weight[:, 0], bias, init_s)
        ref_outs.append(ro.t())
        conv_state_ref[slot, :, -(width - 1):] = rs.to(torch.bfloat16)
    ref_pre = torch.cat(ref_outs, dim=0).unsqueeze(0)
    assert (out_pre.float() - ref_pre.float()).abs().max().item() < 2e-2

    # Single-token decode steps (q_len=1) with padded slot -1
    slot0_snapshot = conv_state[0].clone()
    dec_ids = torch.tensor([1, 3, -1], device='cuda', dtype=torch.int32)
    meta_dec = SimpleNamespace(
        is_decoding=True,
        is_multi_token_decoding=False,
        cu_seqlens=torch.arange(4, device='cuda', dtype=torch.int32),
        has_initial_state=None,
        conv_state_indices=dec_ids,
        spec_conv_offsets=None,
        cache_seqlens=None,
    )
    for _ in range(3):
        x_dec = torch.randn((1, 3, dim), device='cuda', dtype=torch.float16)
        out_dec = impl.forward(x_dec, weight, bias, conv_state, meta_dec, activation='silu')
        assert out_dec.dtype == torch.float16
        assert torch.all(out_dec[0, 2] == 0)
        torch.testing.assert_close(conv_state[0], slot0_snapshot, atol=0.0, rtol=0.0)
        for b, slot in enumerate([1, 3]):
            hist = conv_state_ref[slot, :, -(width - 1):]
            ro, rs = _ref_causal_conv1d_seq(x_dec[0, b:b + 1].t(), weight[:, 0], bias, hist)
            conv_state_ref[slot, :, -(width - 1):] = rs.to(torch.bfloat16)
            assert (out_dec[0, b].float() - ro[:, 0].float()).abs().max().item() < 2e-2

    # Multi-token decode (q_len=2) with fp16 x and bf16 conv_state
    x_multi = torch.randn((1, 6, dim), device='cuda', dtype=torch.float16)
    meta_multi = SimpleNamespace(
        is_decoding=False,
        is_multi_token_decoding=True,
        cu_seqlens=torch.tensor([0, 2, 4, 6], device='cuda', dtype=torch.int32),
        has_initial_state=None,
        conv_state_indices=dec_ids,
        spec_conv_offsets=None,
        cache_seqlens=None,
    )
    out_multi = impl.forward(x_multi, weight, bias, conv_state, meta_multi, activation='silu')
    assert out_multi.dtype == torch.float16
    assert torch.all(out_multi[0, 4:6] == 0)
    for b, slot in enumerate([1, 3]):
        hist = conv_state_ref[slot, :, -(width - 1):]
        ro, rs = _ref_causal_conv1d_seq(x_multi[0, 2 * b:2 * b + 2].t(), weight[:, 0], bias, hist)
        conv_state_ref[slot, :, -(width - 1):] = rs.to(torch.bfloat16)
        assert (out_multi[0, 2 * b:2 * b + 2].float() - ro.t().float()).abs().max().item() < 2e-2

    # Ring-buffer decode with fp16 x and bf16 conv_state
    ring_state = torch.zeros((2, dim, 5), device='cuda', dtype=torch.bfloat16)
    ring_state[0, :, 0] = 2.0
    w_ring = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device='cuda', dtype=torch.float16).expand(dim, 4).contiguous()
    x_ring = torch.full((1, dim), 5.0, device='cuda', dtype=torch.float16)
    out_ring = causal_conv1d_update(
        x_ring,
        ring_state,
        w_ring,
        activation=None,
        conv_state_indices=torch.tensor([0], device='cuda', dtype=torch.int32),
        cache_seqlens=torch.tensor([1], device='cuda', dtype=torch.int32),
    )
    assert out_ring.dtype == torch.float16
    torch.testing.assert_close(out_ring, torch.full_like(out_ring, 26.0), atol=5e-2, rtol=1e-2)


def _ref_gdn_step_fp32(q, k, v, a, b, dt_bias, a_log_exp, state):
    """Exact FP32 sequential Gated Delta Rule step for one sequence [T, H, K],
    [T, HV, V]."""
    seq_t, h_k, k_dim = q.shape
    h_v = v.shape[1]
    kv_ratio = h_v // h_k
    scale = k_dim**-0.5
    h = state.clone().float()  # [HV, K, V]
    outs = []
    for t in range(seq_t):
        qt = q[t].float().repeat_interleave(kv_ratio, dim=0)
        kt = k[t].float().repeat_interleave(kv_ratio, dim=0)
        vt = v[t].float()
        qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * scale
        kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
        gt = a_log_exp.float() * F.softplus(a[t].float() + dt_bias.float())
        bt = torch.sigmoid(b[t].float())
        h = h * torch.exp(gt)[:, None, None]
        v_pred = torch.einsum('hkv,hk->hv', h, kt)
        v_delta = (vt - v_pred) * bt[:, None]
        h = h + torch.einsum('hk,hv->hkv', kt, v_delta)
        ot = torch.einsum('hkv,hk->hv', h, qt)
        outs.append(ot)
    return torch.stack(outs, dim=0).to(v.dtype), h


@pytest.mark.parametrize('h_k,h_v,k_dim,v_dim', [
    (4, 8, 128, 128),  # Qwen3.5 GVA layout
    (2, 4, 64, 128),   # Asymmetric K != V to catch any [HV, K, V] vs [HV, V, K] transpose bugs
])
def test_gated_delta_rule_prefill_decode_and_padding(h_k, h_v, k_dim, v_dim):
    torch.manual_seed(77)
    num_slots = 6
    recurrent_state = torch.randn((num_slots, h_v, k_dim, v_dim), device='cuda', dtype=torch.float32) * 0.1
    state_ref = recurrent_state.clone()

    a_log_exp = -torch.exp(torch.randn(h_v, device='cuda', dtype=torch.float32) * 0.2 - 1.0)
    dt_bias = torch.randn(h_v, device='cuda', dtype=torch.float32) * 0.1

    impl = MacaGatedDeltaRuleImpl()

    # Packed varlen prefill: seq0 fresh (len=17, slot=2), seq1 resumed (len=11, slot=4)
    lens = [17, 11]
    total_t = sum(lens)
    cu = torch.tensor([0, 17, 28], device='cuda', dtype=torch.int32)
    q = torch.randn((1, total_t, h_k, k_dim), device='cuda', dtype=torch.bfloat16)
    k = torch.randn((1, total_t, h_k, k_dim), device='cuda', dtype=torch.bfloat16)
    v = torch.randn((1, total_t, h_v, v_dim), device='cuda', dtype=torch.bfloat16)
    a = torch.randn((1, total_t, h_v), device='cuda', dtype=torch.bfloat16) * 0.3
    b = torch.randn((1, total_t, h_v), device='cuda', dtype=torch.bfloat16) * 0.3

    state_ids = torch.tensor([2, 4], device='cuda', dtype=torch.int64)
    has_init = torch.tensor([False, True], device='cuda', dtype=torch.bool)
    meta_pre = SimpleNamespace(
        is_decoding=False,
        is_multi_token_decoding=False,
        cu_seqlens=cu,
        has_initial_state=has_init,
        is_init=~has_init,
        state_ids=state_ids,
        origin_state_ids=state_ids,
        valid_state=state_ids >= 0,
        spec_state_offsets=None,
    )
    out_pre = impl.forward(q, k, v, b, a, dt_bias, a_log_exp, recurrent_state, meta_pre, h_v // h_k, True)

    ref_outs = []
    for (s, e, slot, hi) in [(0, 17, 2, False), (17, 28, 4, True)]:
        init_h = state_ref[slot] if hi else torch.zeros_like(state_ref[slot])
        ro, rh = _ref_gdn_step_fp32(q[0, s:e], k[0, s:e], v[0, s:e], a[0, s:e], b[0, s:e], dt_bias, a_log_exp, init_h)
        ref_outs.append(ro)
        state_ref[slot] = rh
    ref_pre = torch.cat(ref_outs, dim=0).unsqueeze(0)

    assert (out_pre.float() - ref_pre.float()).abs().max().item() < 2e-2
    assert (recurrent_state[2] - state_ref[2]).abs().max().item() < 2e-2
    assert (recurrent_state[4] - state_ref[4]).abs().max().item() < 2e-2

    # 8 single-token decode steps with CUDAGraph-style padded slots [2, 4, -1, -1]
    slot0_before = recurrent_state[0].clone()
    dec_ids = torch.tensor([2, 4, -1, -1], device='cuda', dtype=torch.int64)
    meta_dec = SimpleNamespace(
        is_decoding=True,
        is_multi_token_decoding=False,
        cu_seqlens=torch.arange(5, device='cuda', dtype=torch.int32),
        has_initial_state=None,
        is_init=None,
        state_ids=dec_ids.clamp(0),
        origin_state_ids=dec_ids,
        valid_state=dec_ids >= 0,
        spec_state_offsets=None,
    )
    for _ in range(8):
        qd = torch.randn((1, 4, h_k, k_dim), device='cuda', dtype=torch.bfloat16)
        kd = torch.randn((1, 4, h_k, k_dim), device='cuda', dtype=torch.bfloat16)
        vd = torch.randn((1, 4, h_v, v_dim), device='cuda', dtype=torch.bfloat16)
        ad = torch.randn((1, 4, h_v), device='cuda', dtype=torch.bfloat16) * 0.3
        bd = torch.randn((1, 4, h_v), device='cuda', dtype=torch.bfloat16) * 0.3
        out_dec = impl.forward(qd, kd, vd, bd, ad, dt_bias, a_log_exp, recurrent_state, meta_dec, h_v // h_k, True)

        # Padded outputs must be zero and slot 0 untouched
        assert torch.all(out_dec[0, 2:] == 0)
        torch.testing.assert_close(recurrent_state[0], slot0_before, atol=0.0, rtol=0.0)

        for idx_b, slot in enumerate([2, 4]):
            ro, rh = _ref_gdn_step_fp32(
                qd[0, idx_b:idx_b + 1], kd[0, idx_b:idx_b + 1], vd[0, idx_b:idx_b + 1],
                ad[0, idx_b:idx_b + 1], bd[0, idx_b:idx_b + 1], dt_bias, a_log_exp, state_ref[slot],
            )
            state_ref[slot] = rh
            assert (out_dec[0, idx_b:idx_b + 1].float() - ro.float()).abs().max().item() < 2e-2
    assert (recurrent_state[2] - state_ref[2]).abs().max().item() < 2.5e-2
    assert (recurrent_state[4] - state_ref[4]).abs().max().item() < 2.5e-2
