# Copyright (c) OpenMMLab. All rights reserved.
"""Fused GDN decode front-end: depthwise conv + silu + unit-l2 (+ GVA
head expansion) in one triton kernel.

Replaces, inside ``backends/default/gated_delta_chunk.py::_decode_capturing``
(triton state-io branch), the PyTorch conv front-end chain (window cat,
fp32 cast + broadcast mul + sum, silu, bf16 cast, unit-l2, GVA
expand+reshape, shifted-history materialization: ~14 small kernels/layer)
by ONE kernel over grid (R, NK + NV):

- program (r, i < NK): depthwise conv of q-head ``i`` and k-head ``i`` (the
  two KD-channel blocks at channel offsets i*KD and (NK+i)*KD), silu, bf16
  rounding (the eager materialization boundary), unit-l2 per head and the
  GVA expansion stores of query/key into the ``ratio`` replicated
  value-head slots; also writes the shifted conv history rows.
- program (r, j): value head ``j`` at channel offset (2NK+j)*VD: conv + silu
  + bf16 rounding (no l2), value store, shifted history store.

Memory layout: all loads are contiguous unit-stride vectors. The conv
weight is passed pre-transposed ``[4, C]`` fp32 (one ``t().contiguous()``
per weight refresh, amortized by the fp32 weight precache) and the history
``[C, 3]`` rows are loaded as one KD*3 vector per head with the three tap
columns recovered by exact masked sums (adding zeros is exact in fp32, so
the recovered values equal the original bf16 upcasts).

Numerics contract vs the eager chain (op-level verified on A3, see the
candidate test):
- conv: fp32 left-to-right sum of the four products, same op order as the
  4-column expression the eager ``sum(-1)`` was proven bit-exact against;
- silu: x * sigmoid(x) in fp32, one bf16 round at the end (the eager
  ``F.silu(acc).to(bf16)`` boundary);
- unit-l2: bf16 conv output upcast to fp32 (exact), fp32 sum of squares +
  rsqrt + scale, one bf16 round (measured bit-exact vs the aclnn chain on
  A3 for q/k);
- new history rows are verbatim bf16 copies of (h1, h2, raw) — bit-exact.

Graph capture safe: static grid, no host-dependent control flow.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['eps'])
def gdn_conv_silu_norm_kernel(
    hist_ptr,   # [R, C, 3] bf16 gathered conv history
    raw_ptr,    # [R, C] bf16
    wt_ptr,     # [4, C] fp32 conv weight, PRE-TRANSPOSED
    qe_ptr,     # [R, NV, KD] bf16 out (GVA-expanded query)
    ke_ptr,     # [R, NV, KD] bf16 out (GVA-expanded key)
    ve_ptr,     # [R, NV, VD] bf16 out (value)
    nh_ptr,     # [R, C, 3] bf16 out (shifted history, contiguous)
    eps,
    C: tl.constexpr,     # total conv channels (2*NK*KD + NV*VD)
    KD: tl.constexpr,    # key head dim
    VD: tl.constexpr,    # value head dim
    RATIO: tl.constexpr,  # NV // NK (GVA expansion factor)
    NK: tl.constexpr,    # key heads
    NV: tl.constexpr,    # value heads
):
    r = tl.program_id(0)
    pid = tl.program_id(1)
    r64 = r.to(tl.int64)
    t3 = tl.arange(0, 3)
    if pid < NK:
        # q head ``pid`` + k head ``NK + pid``: conv+silu+unit_l2 each.
        offs = tl.arange(0, KD)
        q_off = pid * KD + offs               # channel indices, q head
        k_off = (NK + pid) * KD + offs        # channel indices, k head
        # history taps: contiguous [KD, 3] block per head, columns recovered
        # by exact masked sums (x + 0 + 0 == x in fp32/bf16 adds).
        qh = tl.reshape(tl.load(hist_ptr + r64 * C * 3 + q_off[:, None] * 3 + t3[None, :]),
                        (KD, 3)).to(tl.float32)
        kh = tl.reshape(tl.load(hist_ptr + r64 * C * 3 + k_off[:, None] * 3 + t3[None, :]),
                        (KD, 3)).to(tl.float32)
        sel = t3[None, :]
        qh0 = tl.sum(tl.where(sel == 0, qh, 0.0), axis=1)
        qh1 = tl.sum(tl.where(sel == 1, qh, 0.0), axis=1)
        qh2 = tl.sum(tl.where(sel == 2, qh, 0.0), axis=1)
        kh0 = tl.sum(tl.where(sel == 0, kh, 0.0), axis=1)
        kh1 = tl.sum(tl.where(sel == 1, kh, 0.0), axis=1)
        kh2 = tl.sum(tl.where(sel == 2, kh, 0.0), axis=1)
        rq = tl.load(raw_ptr + r64 * C + q_off).to(tl.float32)
        rk = tl.load(raw_ptr + r64 * C + k_off).to(tl.float32)
        wq0 = tl.load(wt_ptr + 0 * C + q_off)
        wq1 = tl.load(wt_ptr + 1 * C + q_off)
        wq2 = tl.load(wt_ptr + 2 * C + q_off)
        wq3 = tl.load(wt_ptr + 3 * C + q_off)
        wk0 = tl.load(wt_ptr + 0 * C + k_off)
        wk1 = tl.load(wt_ptr + 1 * C + k_off)
        wk2 = tl.load(wt_ptr + 2 * C + k_off)
        wk3 = tl.load(wt_ptr + 3 * C + k_off)
        # pairwise 4-tap accumulation matches torch (w*x).sum(-1)
        accq = (qh0 * wq0 + qh1 * wq1) + (qh2 * wq2 + rq * wq3)
        acck = (kh0 * wk0 + kh1 * wk1) + (kh2 * wk2 + rk * wk3)
        # bf16 materialization boundary (eager: F.silu(acc).to(bf16)), then
        # exact fp32 upcast for the l2 reduction.
        cq = (accq * tl.sigmoid(accq)).to(tl.bfloat16).to(tl.float32)
        ck = (acck * tl.sigmoid(acck)).to(tl.bfloat16).to(tl.float32)
        qo = (cq * tl.rsqrt(tl.sum(cq * cq, axis=0) + eps)).to(tl.bfloat16)
        ko = (ck * tl.rsqrt(tl.sum(ck * ck, axis=0) + eps)).to(tl.bfloat16)
        # GVA expansion: value-head slots [i*RATIO + j] replicate head i.
        vrow = r64 * NV * KD
        for j in tl.static_range(RATIO):
            dst = vrow + (pid * RATIO + j) * KD + offs
            tl.store(qe_ptr + dst, qo)
            tl.store(ke_ptr + dst, ko)
        # shifted history rows (verbatim bf16: h0/h1/h2 are exact fp32
        # upcasts of bf16 values, so the round-trip .to(bf16) is verbatim).
        tl.store(nh_ptr + r64 * C * 3 + q_off * 3 + 0, qh1.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + q_off * 3 + 1, qh2.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + q_off * 3 + 2, rq.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + k_off * 3 + 0, kh1.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + k_off * 3 + 1, kh2.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + k_off * 3 + 2, rk.to(tl.bfloat16))
    else:
        j = pid - NK
        offs = tl.arange(0, VD)
        v_off = (2 * NK + j) * VD + offs      # channel indices, v head
        vh = tl.reshape(tl.load(hist_ptr + r64 * C * 3 + v_off[:, None] * 3 + t3[None, :]),
                        (VD, 3)).to(tl.float32)
        sel = t3[None, :]
        vh0 = tl.sum(tl.where(sel == 0, vh, 0.0), axis=1)
        vh1 = tl.sum(tl.where(sel == 1, vh, 0.0), axis=1)
        vh2 = tl.sum(tl.where(sel == 2, vh, 0.0), axis=1)
        rv = tl.load(raw_ptr + r64 * C + v_off).to(tl.float32)
        acc = (vh0 * tl.load(wt_ptr + 0 * C + v_off)
               + vh1 * tl.load(wt_ptr + 1 * C + v_off)) \
            + (vh2 * tl.load(wt_ptr + 2 * C + v_off)
               + rv * tl.load(wt_ptr + 3 * C + v_off))
        vo = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
        tl.store(ve_ptr + r64 * NV * VD + j * VD + offs, vo)
        tl.store(nh_ptr + r64 * C * 3 + v_off * 3 + 0, vh1.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + v_off * 3 + 1, vh2.to(tl.bfloat16))
        tl.store(nh_ptr + r64 * C * 3 + v_off * 3 + 2, rv.to(tl.bfloat16))


def gdn_conv_silu_norm(history: torch.Tensor, raw: torch.Tensor,
                       conv_weight_t_f32: torch.Tensor, nk: int, kd: int,
                       nv: int, vd: int, eps: float):
    """Fused decode conv front-end (see module docstring).

    ``history``: [R, C, 3] bf16; ``raw``: [R, C] bf16;
    ``conv_weight_t_f32``: [4, C] fp32 (pre-transposed conv weight, from the
    fp32 weight precache). Returns
    (query_e [R, NV, KD] bf16, key_e [R, NV, KD] bf16,
     value [R, NV, VD] bf16, new_history [R, C, 3] bf16 contiguous).
    """
    rows, channels, _ = history.shape
    assert vd == kd, 'gdn_conv_silu_norm assumes square head dims (NCP)'
    query_e = torch.empty((rows, nv, kd), dtype=torch.bfloat16, device=history.device)
    key_e = torch.empty_like(query_e)
    value = torch.empty((rows, nv, vd), dtype=torch.bfloat16, device=history.device)
    new_history = torch.empty_like(history)
    grid = (rows, nk + nv)
    gdn_conv_silu_norm_kernel[grid](
        history, raw, conv_weight_t_f32, query_e, key_e, value, new_history,
        float(eps), C=channels, KD=kd, VD=vd, RATIO=nv // nk, NK=nk, NV=nv,
        num_warps=4)
    return query_e, key_e, value, new_history
