# Copyright (c) OpenMMLab. All rights reserved.
"""Packed short GDN recurrence with a single persistent state write per
request."""
import triton
import triton.language as tl


@triton.jit
def _gated_delta_append_kernel(
    X, Alpha, Beta, ALog, Bias, State, Starts, InputSlots, OutputSlots, MarkSlots, MarkEnds, Out,
    SX: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr, SS: tl.constexpr, SH: tl.constexpr, SV: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr, EXPORT: tl.constexpr,
):
    seq = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // (HV // H)
    vi = tl.program_id(2) * BV + tl.arange(0, BV)
    ki = tl.arange(0, K)
    state_off = hv * SH + vi[:, None] * SV + ki[None, :]
    src = tl.load(InputSlots + seq)
    dest = tl.load(OutputSlots + seq)
    state = tl.load(State + src * SS + state_off, mask=src > 0, other=0).to(tl.float32)
    neg_a = -tl.exp(tl.load(ALog + hv).to(tl.float32))
    bias = tl.load(Bias + hv).to(tl.float32)
    begin = tl.load(Starts + seq)
    end = tl.load(Starts + seq + 1)
    if EXPORT:
        mark = tl.load(MarkSlots + seq)
        boundary = begin + tl.load(MarkEnds + seq)
    for row in range(begin, end):
        x = X + row * SX
        q = tl.load(x + hk * K + ki).to(tl.float32)
        k = tl.load(x + H * K + hk * K + ki).to(tl.float32)
        v = tl.load(x + 2 * H * K + hv * V + vi).to(tl.float32)
        q = (q * tl.rsqrt(tl.sum(q * q, 0) + 1.e-6)).to(tl.bfloat16).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, 0) + 1.e-6)).to(tl.bfloat16).to(tl.float32)
        alpha = tl.load(Alpha + row * SA + hv).to(tl.float32) + bias
        softplus = tl.where(alpha > 20., alpha, tl.log(1. + tl.exp(-tl.abs(alpha))) + tl.maximum(alpha, 0.))
        beta = tl.sigmoid(tl.load(Beta + row * SB + hv).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        state *= tl.exp(neg_a * softplus)
        delta = (v - tl.sum(state * k[None, :], 1)) * beta
        state += delta[:, None] * k[None, :]
        if EXPORT:
            if (mark > 0) & (row + 1 == boundary):
                tl.store(State + mark * SS + state_off, state)
        out = tl.sum(state * q[None, :], 1) * (K ** -0.5)
        tl.store(Out + (row * HV + hv) * V + vi, out)
    tl.store(State + dest * SS + state_off, state)


def recurrent_append(x, alpha, beta, a_log, dt_bias, state, plan, spec):
    """Advance packed sequences from BF16 or FP32 [slot, head, V, K] state.

    The loop keeps S in FP32. A checkpoint writes a copy of S without changing the accumulator used for the remaining
    tokens.
    """
    h, hv = spec.num_key_heads, spec.num_value_heads
    k, v = spec.key_head_dim, spec.value_head_dim
    out = x.new_empty((x.size(0), hv, v))
    cp = plan.checkpoint
    mark = None if cp is None else cp.ids
    offsets = None if cp is None else cp.offsets
    _gated_delta_append_kernel[(len(plan.starts), hv, v // 8)](
        x, alpha, beta, a_log, dt_bias, state, plan.cu_seqlens, plan.input_slots, plan.state_ids, mark, offsets, out,
        x.stride(0), alpha.stride(0), beta.stride(0), *state.stride()[:3], h, hv, k, v, 8, mark is not None,
        num_warps=4)
    return out
