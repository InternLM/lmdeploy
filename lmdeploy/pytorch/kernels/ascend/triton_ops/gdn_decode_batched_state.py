# Copyright (c) OpenMMLab. All rights reserved.
"""Fused GDN decode layer kernel: conv front-end + recurrent state update.

Replaces, inside ``backends/default/gated_delta_chunk.py::_decode_capturing``
when ``NCP_GDN_BATCHED_STATE_KERNEL=1``, the whole per-layer decode chain:

    conv gather (triton masked gather / torch index)
    window cat + fp32 broadcast mul/sum + silu + bf16 round
    unit_l2 on q/k + GVA expand/reshape (+ fp32 casts)
    g_t = exp(decay_g), core buffer alloc + cast
    recurrent state two-pass fused math kernel (state read twice + write)
    conv history contiguous() + masked scatter

by ONE triton kernel per layer, grid (R, NK): program (r, qh) owns the q/k
head pair ``qh`` (unique reader/writer of those conv channels) and loops over
its ``RATIO`` replicated value heads:

- conv history lives in [slots, C, 3] (tap-minor). Stride-3 element access is
  scalarized on Ascend (~1GB/s), so every 128-channel head block is loaded as
  ONE contiguous 4*HEAD-element masked block (the first 3*HEAD elements are
  the dense channel*tap layout) and de-interleaved in registers with
  ``tl.gather``; shifted-history write-back is re-interleaved with
  ``tl.gather`` and stored as one dense masked block. Measured ~25x faster
  than the stride-3 access pattern.
- q/k conv + silu + bf16 round + unit_l2 computed once from the dense conv
  block (slot 0 reads as zeros), then the shifted q/k history (h1, h2, raw)
  is written back;
- for each value head h in [qh*RATIO, qh*RATIO+RATIO): value conv for the
  head is computed tile-wise in V blocks of BV from the dense block held in
  registers; the recurrent state row [V, K] is streamed ONCE per tile
  (read bf16 -> fp32, prediction / delta / recurrent_new / core, store bf16)
  and updated in place. Slot-0 rows skip every state read/write and
  reproduce the baseline garbage core;
- ``core`` is written directly as bf16 into ``core_rows`` (same single
  fp32->bf16 round as the baseline ``core.to(q.dtype)``).

Compared with the previous triton state-io + gdn_decode_fused chain this
halves recurrent-state read traffic (one stream instead of two) and removes
~10 small kernels per layer (gather, cast, cat, sum, silu, unit_l2, expand,
contiguous, scatter, core cast).

Numerics contract (matches the existing triton state-io branch):
- conv: fp32 left-to-right 4-tap sum, silu in fp32, one bf16 round;
- unit_l2: bf16 conv output -> fp32 -> sum of squares + rsqrt + scale ->
  one bf16 round (exact bf16 round-trip into the fp32 math);
- value: silu -> one bf16 round -> exact fp32 upcast;
- recurrent math: per-element op order (rec*g, key*delta, rn*q) identical
  to the baseline chain; single-pass reduction order over K differs from
  torch's at ~1e-6 relative fp32 (declared tolerance, same as
  ``gdn_decode_fused``).

Graph capture safe: grid depends only on static shapes, slot decisions are
resolved in-device, no host syncs.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['row_stride', 'conv_stride', 'query_scale', 'eps'])
def gdn_decode_batched_state_kernel(
    state_ptr,    # [slots, H, V, K] bf16 recurrent state bank (in-place)
    conv_ptr,     # [slots, C, 3] bf16 conv history bank (in-place)
    idx_ptr,      # [R] slot ids (0 = dummy row)
    raw_ptr,      # [R, C] bf16 projected qkv input
    wt_ptr,       # [4, C] fp32 conv weight, PRE-TRANSPOSED
    g_ptr,        # [R, H] fp32 decay gate (exp)
    beta_ptr,     # [R, H] fp32 beta
    core_ptr,     # [R, H, V] bf16 out
    row_stride,
    conv_stride,
    query_scale,
    eps,
    H: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    NK: tl.constexpr,
    RATIO: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
):
    r = tl.program_id(0)
    qh = tl.program_id(1)
    r64 = r.to(tl.int64)
    slot = tl.load(idx_ptr + r)
    slot64 = slot.to(tl.int64)
    valid = slot != 0
    ar_k = tl.arange(0, K)
    ar_bv = tl.arange(0, BV)
    BLK: tl.constexpr = 4 * K  # K == V; dense channel*3 block padded to pow2
    ar_bl = tl.arange(0, BLK)
    ch_all = ar_bl // 3
    tp_all = ar_bl % 3
    ch_safe = tl.minimum(ch_all, K - 1)
    dense_mask_k = (ar_bl < 3 * K) & valid
    raw_row = raw_ptr + r64 * C
    hb = conv_ptr + slot64 * conv_stride

    q_off = qh * K + ar_k
    k_off = (NK + qh) * K + ar_k
    q_off3 = q_off * 3
    k_off3 = k_off * 3
    idx0 = ar_k * 3

    # ---- q head: dense history load -> gather taps -> conv -> silu(bf16) ----
    qflat = tl.load(hb + qh * (3 * K) + ar_bl, mask=dense_mask_k, other=0.0)
    q0 = tl.gather(qflat, idx0, axis=0).to(tl.float32)
    q1b = tl.gather(qflat, idx0 + 1, axis=0)
    q2b = tl.gather(qflat, idx0 + 2, axis=0)
    q1 = q1b.to(tl.float32)
    q2 = q2b.to(tl.float32)
    rq = tl.load(raw_row + q_off).to(tl.float32)
    accq = (q0 * tl.load(wt_ptr + q_off) + q1 * tl.load(wt_ptr + C + q_off)) \
        + (q2 * tl.load(wt_ptr + 2 * C + q_off) + rq * tl.load(wt_ptr + 3 * C + q_off))
    cq = (accq * tl.sigmoid(accq)).to(tl.bfloat16).to(tl.float32)
    qo = (cq * tl.rsqrt(tl.sum(cq * cq, axis=0) + eps)).to(tl.bfloat16)
    qf = qo.to(tl.float32)

    # ---- k head: dense history load -> gather taps -> conv -> silu(bf16) ----
    kbase = (NK + qh) * (3 * K)
    kflat = tl.load(hb + kbase + ar_bl, mask=dense_mask_k, other=0.0)
    k0 = tl.gather(kflat, idx0, axis=0).to(tl.float32)
    k1b = tl.gather(kflat, idx0 + 1, axis=0)
    k2b = tl.gather(kflat, idx0 + 2, axis=0)
    k1 = k1b.to(tl.float32)
    k2 = k2b.to(tl.float32)
    rk = tl.load(raw_row + k_off).to(tl.float32)
    acck = (k0 * tl.load(wt_ptr + k_off) + k1 * tl.load(wt_ptr + C + k_off)) \
        + (k2 * tl.load(wt_ptr + 2 * C + k_off) + rk * tl.load(wt_ptr + 3 * C + k_off))
    ck = (acck * tl.sigmoid(acck)).to(tl.bfloat16).to(tl.float32)
    ko = (ck * tl.rsqrt(tl.sum(ck * ck, axis=0) + eps)).to(tl.bfloat16)
    kf = ko.to(tl.float32)

    # ---- q/k shifted-history write-back (dense re-interleaved store) ----
    if valid:
        rqb = tl.load(raw_row + q_off)
        rkb = tl.load(raw_row + k_off)
        q1h = tl.gather(q1b, ch_safe, axis=0)
        q2h = tl.gather(q2b, ch_safe, axis=0)
        rqh = tl.gather(rqb, ch_safe, axis=0)
        qout = tl.where(tp_all == 0, q1h, tl.where(tp_all == 1, q2h, rqh))
        tl.store(hb + qh * (3 * K) + ar_bl, qout, mask=ar_bl < 3 * K)
        k1h = tl.gather(k1b, ch_safe, axis=0)
        k2h = tl.gather(k2b, ch_safe, axis=0)
        rkh = tl.gather(rkb, ch_safe, axis=0)
        kout = tl.where(tp_all == 0, k1h, tl.where(tp_all == 1, k2h, rkh))
        tl.store(hb + kbase + ar_bl, kout, mask=ar_bl < 3 * K)

    if slot == 0:
        # Dummy row: zero recurrent state -> delta = value * beta,
        # recurrent_new = key * delta, core = sum(recurrent_new * query) *
        # scale (baseline garbage core); the state banks are never written.
        for rep in tl.static_range(RATIO):
            h = qh * RATIO + rep
            head_base = r64 * H + h
            beta = tl.load(beta_ptr + head_base).to(tl.float32)
            v_ch = (2 * NK + h) * V
            vflat = tl.load(hb + v_ch * 3 + ar_bl, mask=dense_mask_k,
                            other=0.0)
            vh0 = tl.gather(vflat, idx0, axis=0).to(tl.float32)
            vh1 = tl.gather(vflat, idx0 + 1, axis=0).to(tl.float32)
            vh2 = tl.gather(vflat, idx0 + 2, axis=0).to(tl.float32)
            rv = tl.load(raw_row + v_ch + ar_k).to(tl.float32)
            accv = (vh0 * tl.load(wt_ptr + v_ch + ar_k) + vh1 * tl.load(wt_ptr + C + v_ch + ar_k)) \
                + (vh2 * tl.load(wt_ptr + 2 * C + v_ch + ar_k) + rv * tl.load(wt_ptr + 3 * C + v_ch + ar_k))
            vo = (accv * tl.sigmoid(accv)).to(tl.bfloat16).to(tl.float32)
            delta = vo * beta
            rn = kf[None, :] * delta[:, None]
            core = tl.sum(rn * qf[None, :], axis=1) * query_scale
            tl.store(core_ptr + head_base * V + ar_k, core.to(tl.bfloat16))
    else:
        for rep in tl.static_range(RATIO):
            h = qh * RATIO + rep
            head_base = r64 * H + h
            g = tl.load(g_ptr + head_base).to(tl.float32)
            beta = tl.load(beta_ptr + head_base).to(tl.float32)
            core_base = core_ptr + head_base * V
            v_ch = (2 * NK + h) * V
            state_base = state_ptr + slot64 * row_stride + h * V * K
            # dense value history block (stays in registers for all tiles)
            vflat = tl.load(hb + v_ch * 3 + ar_bl, mask=ar_bl < 3 * V,
                            other=0.0)
            # shifted value history write-back (dense re-interleaved store)
            v1b = tl.gather(vflat, idx0 + 1, axis=0)
            v2b = tl.gather(vflat, idx0 + 2, axis=0)
            rvb = tl.load(raw_row + v_ch + ar_k)
            v1h = tl.gather(v1b, ch_safe, axis=0)
            v2h = tl.gather(v2b, ch_safe, axis=0)
            rvh = tl.gather(rvb, ch_safe, axis=0)
            vout = tl.where(tp_all == 0, v1h, tl.where(tp_all == 1, v2h, rvh))
            tl.store(hb + v_ch * 3 + ar_bl, vout, mask=ar_bl < 3 * V)
            for v0 in range(0, V, BV):
                v_idx = v0 + ar_bv
                v_off = v_ch + v_idx
                # gather taps for this V tile from the dense block
                vh0 = tl.gather(vflat, v_idx * 3, axis=0).to(tl.float32)
                vh1 = tl.gather(vflat, v_idx * 3 + 1, axis=0).to(tl.float32)
                vh2 = tl.gather(vflat, v_idx * 3 + 2, axis=0).to(tl.float32)
                rv = tl.load(raw_row + v_off).to(tl.float32)
                accv = (vh0 * tl.load(wt_ptr + v_off) + vh1 * tl.load(wt_ptr + C + v_off)) \
                    + (vh2 * tl.load(wt_ptr + 2 * C + v_off) + rv * tl.load(wt_ptr + 3 * C + v_off))
                vo = (accv * tl.sigmoid(accv)).to(tl.bfloat16).to(tl.float32)
                # single-pass recurrent tile: [BV, K] state loaded once
                rec = tl.load(
                    state_base + v_idx[:, None] * K + ar_k[None, :]
                ).to(tl.float32)
                decayed = rec * g
                prediction = tl.sum(decayed * kf[None, :], axis=1)
                delta = (vo - prediction) * beta
                rn = decayed + kf[None, :] * delta[:, None]
                tl.store(state_base + v_idx[:, None] * K + ar_k[None, :],
                         rn.to(state_ptr.dtype.element_ty))
                core = tl.sum(rn * qf[None, :], axis=1) * query_scale
                tl.store(core_base + v_idx, core.to(tl.bfloat16))


def gdn_decode_batched_state_update(recurrent_state: torch.Tensor,
                                    conv_state: torch.Tensor,
                                    idx: torch.Tensor,
                                    raw: torch.Tensor,
                                    conv_weight_t_f32: torch.Tensor,
                                    g_t: torch.Tensor,
                                    beta_t: torch.Tensor,
                                    core_rows: torch.Tensor,
                                    query_scale: float,
                                    eps: float,
                                    nk: int, nv: int, kd: int, vd: int,
                                    bv: int = 128, num_warps: int = 4) -> None:
    """Fused decode layer state update (conv front-end + recurrent update).

    ``recurrent_state``: [slots, NV, VD, KD] bf16 contiguous, updated in place
    for rows whose slot id != 0. ``conv_state``: [slots, C, 3] bf16 contiguous,
    updated in place (shifted history) for slot id != 0. ``idx``: [R] slot ids.
    ``raw``: [R, C] bf16 projected qkv. ``conv_weight_t_f32``: [4, C] fp32
    pre-transposed conv weight. ``g_t``/``beta_t``: [R, NV] fp32. ``core_rows``:
    [R, NV, VD] bf16 output. ``kd`` must equal ``vd`` and conv history length
    exactly 3 (NCP kernel size 4).
    """
    rows = idx.shape[0]
    assert recurrent_state.is_contiguous() and conv_state.is_contiguous()
    assert recurrent_state.dtype in (torch.bfloat16, torch.float32), \
        'batched state kernel requires a bf16 or fp32 recurrent bank'
    assert conv_state.dtype == torch.bfloat16, 'batched state kernel requires a bf16 conv bank'
    assert raw.is_contiguous() and raw.dtype == torch.bfloat16
    assert conv_weight_t_f32.dtype == torch.float32 and conv_weight_t_f32.is_contiguous()
    assert g_t.dtype == torch.float32 and beta_t.dtype == torch.float32
    assert conv_state.shape[-1] == 3, 'batched state kernel assumes conv len 3'
    _, h, v, k = recurrent_state.shape
    assert k == kd and v == vd and v == k, 'square head dims required'
    assert h == nv and nv % nk == 0
    assert k & (k - 1) == 0, 'head dim must be a power of two for triton arange'
    if bv <= 0 or bv > v or v % bv != 0:
        bv = min(max(1, triton.next_power_of_2(v)), 128)
        while bv > 1 and v % bv != 0:
            bv //= 2
    assert 0 < bv <= v and v % bv == 0 and bv & (bv - 1) == 0, 'invalid BV'
    channels = raw.shape[1]
    assert channels == conv_state.shape[1] == 2 * nk * k + h * v
    assert core_rows.is_contiguous() and core_rows.dtype == torch.bfloat16
    assert g_t.is_contiguous() and beta_t.is_contiguous()
    grid = (rows, nk)
    gdn_decode_batched_state_kernel[grid](
        recurrent_state, conv_state, idx, raw, conv_weight_t_f32,
        g_t, beta_t, core_rows,
        recurrent_state.stride(0), conv_state.stride(0),
        float(query_scale), float(eps),
        H=h, V=v, K=k, NK=nk, RATIO=nv // nk, C=channels, BV=bv,
        num_warps=num_warps)
