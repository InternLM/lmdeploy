# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang (FLA MIT License)
# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA Gated Delta Rule prefill (FLA) and CUDAGraph-safe decode
kernels.

Uses:
- `fla.ops.gated_delta_rule.chunk_gated_delta_rule` for prefill (GVA-native,
  preserves real first-token decay gate `g`, FP32 recurrent state `[HV, K, V]`).
- Pure-Triton `fused_sigmoid_gating_delta_rule_update` for CUDAGraph-safe
  decode (and multi-token decode) with `int64` state indexing, `idx < 0`
  padded-row skipping, and `num_stages=1` state-write protection.
"""

import torch
import triton
import triton.language as tl


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    scale: float | None = None,
):
    """Run FLA chunk_gated_delta_rule on MACA."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    if scale is not None:
        kwargs['scale'] = scale
    return _fla_chunk_gdr(**kwargs)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0_source'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def _fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_A_LOG_EXP: tl.constexpr,
):
    """CUDAGraph-safe decode kernel fusing sigmoid gating + delta rule
    update."""
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all_tokens = T
        seq_t = eos - bos
    else:
        bos = i_n.to(tl.int64) * T
        all_tokens = B * T
        seq_t = T

    if seq_t <= 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    idx = tl.full((), -1, dtype=tl.int64)
    if USE_INITIAL_STATE:
        idx = tl.load(h0_indices + i_n).to(tl.int64)
        if idx >= 0:
            state_stride = tl.full((), HV * K * V, dtype=tl.int64)
            head_off = tl.full((), i_hv * K * V, dtype=tl.int64)
            p_h0 = h0_source + idx * state_stride + head_off + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
        else:
            # Padded CUDAGraph slot: write zeros to output and do not touch state pool.
            p_o_pad = o + ((i_k.to(tl.int64) * all_tokens + bos) * HV + i_hv) * V + o_v
            zeros_o = tl.zeros([BV], dtype=tl.float32).to(o.dtype.element_ty)
            for i in range(0, seq_t):
                tl.store(p_o_pad + i * HV * V, zeros_o, mask=mask_v)
            return

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_b = b + bos * HV + i_hv
    p_a = a + bos * HV + i_hv
    p_o = o + ((i_k.to(tl.int64) * all_tokens + bos) * HV + i_hv) * V + o_v

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    neg_exp_A_log = b_A_log if USE_A_LOG_EXP else -tl.exp(b_A_log)

    for i in range(0, seq_t):
        b_q = tl.load(p_q + i * H * K, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k + i * H * K, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v + i * HV * V, mask=mask_v, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + i * HV).to(tl.float32)
        b_a = tl.load(p_a + i * HV).to(tl.float32)

        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        exp_bx = tl.exp(tl.minimum(beta_x, softplus_threshold))
        softplus_x = tl.where(
            beta_x > softplus_threshold,
            x,
            tl.where(beta_x < -15.0, (1.0 / softplus_beta) * exp_bx, (1.0 / softplus_beta) * tl.log(1.0 + exp_bx)),
        )
        b_g = neg_exp_A_log * softplus_x
        b_beta = tl.sigmoid(b_b)

        if USE_QK_L2NORM_IN_KERNEL:
            # Match FLA l2norm eps=1e-6 inside sqrt (`rsqrt(sum(x^2) + eps)`).
            b_q = b_q * tl.math.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.math.rsqrt(tl.sum(b_k * b_k) + 1e-6)

        b_q = b_q * scale
        b_h = b_h * tl.exp(b_g)
        b_v = b_v - tl.sum(b_h * b_k[:, None], 0)
        b_v = b_v * b_beta
        b_h = b_h + b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o + i * HV * V, b_o.to(o.dtype.element_ty), mask=mask_v)

    if USE_INITIAL_STATE and idx >= 0:
        state_stride = tl.full((), HV * K * V, dtype=tl.int64)
        head_off = tl.full((), i_hv * K * V, dtype=tl.int64)
        p_ht = h0_source + idx * state_stride + head_off + o_k[:, None].to(tl.int64) * V + o_v[None, :]
        tl.store(p_ht, b_h.to(h0_source.dtype.element_ty), mask=mask_h)


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor | None,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    a_log_exp: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run CUDAGraph-safe fused decode gated delta rule update on MACA."""
    use_a_log_exp = a_log_exp is not None
    a_log_param = a_log_exp if use_a_log_exp else A_log
    assert a_log_param is not None, 'Either A_log or a_log_exp must be provided.'
    batch, seq_t, num_k_heads, head_k = k.shape
    num_v_heads, head_v = v.shape[2], v.shape[3]
    num_seqs = batch if cu_seqlens is None else (cu_seqlens.numel() - 1)

    bk = triton.next_power_of_2(head_k)
    bv = min(triton.next_power_of_2(head_v), 64)
    nk = triton.cdiv(head_k, bk)
    nv = triton.cdiv(head_v, bv)
    assert nk == 1, f'NK > 1 is not supported (got head_k={head_k})'

    if scale is None:
        scale = head_k**-0.5

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    idx_c = initial_state_indices.contiguous()
    src_c = initial_state_source
    assert src_c.is_contiguous(), 'recurrent_state pool must be contiguous for in-place update'
    cu_c = cu_seqlens.contiguous() if cu_seqlens is not None else None

    o = q_c.new_empty(nk, *v_c.shape)
    if num_seqs == 0 or seq_t == 0:
        return o.squeeze(0)

    grid = (nk, nv, num_seqs * num_v_heads)
    with torch.cuda.device(q_c.device):
        _fused_sigmoid_gating_delta_rule_update_kernel[grid](
            A_log=a_log_param.contiguous(),
            a=a_c,
            dt_bias=dt_bias.contiguous(),
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            q=q_c,
            k=k_c,
            v=v_c,
            b=b_c,
            o=o,
            h0_source=src_c,
            h0_indices=idx_c,
            cu_seqlens=cu_c,
            scale=scale,
            T=seq_t,
            B=batch,
            H=num_k_heads,
            HV=num_v_heads,
            K=head_k,
            V=head_v,
            BK=bk,
            BV=bv,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            USE_A_LOG_EXP=use_a_log_exp,
            num_warps=2,
            num_stages=1,
        )
    return o.squeeze(0)
