# Copyright (c) OpenMMLab. All rights reserved.
"""Fused GDN decode recurrent-state math (one triton kernel per layer).

Replaces, inside ``backends/default/gated_delta_chunk.py::_decode_capturing``
(triton state-io branch), the whole fp32 recurrent update chain:

    decayed       = recurrent * g_t                       [R,H,V,K] fp32 tmp
    prediction    = (decayed * key[:,:,None,:]).sum(-1)   [R,H,V,K] tmp + reduce
    delta         = (value - prediction) * beta_t         [R,H,V]
    recurrent_new = decayed + key[:,:,None,:] * delta[:,:,:,None]  [R,H,V,K] tmps
    core          = (recurrent_new * query[:,:,None,:]).sum(-1) * scale   tmp + reduce
    scatter(recurrent_state, recurrent_new)

by a single kernel with grid (R, H). Per program (one (row, value-head)):
pass 1 streams the bf16 state row once to build ``prediction`` (decayed*key
reduction), pass 2 re-streams it to build ``recurrent_new = decayed +
key*delta``, stores it straight back into the state bank (slot-0 rows are
skipped, mirroring scatter_masked) and reduces ``core`` from recurrent_new*query.

Device traffic drops from ~550MB to ~50MB per layer per b16 decode step
(bf16 [16,32,128,128] rows) and 10+ device passes collapse to 1 kernel.

Numerics (declared tolerance, NOT bit-exact vs the torch chain):
- per-element muls (decayed = rec*g, key*delta, rn*q) keep the baseline op
  order in fp32;
- the two reductions (prediction, core) use a chunked-block summation order
  instead of torch's, so fp32 results differ at ~1e-6 relative; delta/core
  inherit that. State writes differ at the same magnitude (bf16 rounding is
  unchanged). Slot-0 dummy rows reproduce the baseline garbage core
  (decayed == 0 -> delta = value*beta, core = sum(key*delta*query)).

Graph capture safe: grid depends only on static shapes, all data-dependent
behavior (slot ids) is resolved in-device, no host syncs.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['row_stride'])
def gdn_decode_fused_kernel(
    state_ptr,   # [slots, H*V*K] bf16 state bank (updated in place)
    idx_ptr,     # [R] slot ids (0 = dummy row)
    g_ptr,       # [R, H] fp32 decay gate (exp)
    beta_ptr,    # [R, H] fp32 beta
    key_ptr,     # [R, H, K] fp32
    query_ptr,   # [R, H, K] fp32
    value_ptr,   # [R, H, V] fp32
    core_ptr,    # [R, H, V] fp32 out
    row_stride,
    query_scale,
    H: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    offs_v = tl.arange(0, V)
    r64 = r.to(tl.int64)
    head_base = (r64 * H + h)
    g = tl.load(g_ptr + head_base).to(tl.float32)
    beta = tl.load(beta_ptr + head_base).to(tl.float32)
    value = tl.load(value_ptr + head_base * V + offs_v).to(tl.float32)
    slot = tl.load(idx_ptr + r)
    slot64 = slot.to(tl.int64)
    base = state_ptr + slot64 * row_stride + h * V * K
    if slot == 0:
        # Dummy row: gathered recurrent is all-zero, decayed == 0, so
        # prediction == 0 and recurrent_new = key * delta. Reproduce the
        # baseline garbage core; the state bank is never touched.
        delta = value * beta
        core = tl.zeros([V], dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            kmask = offs_k < K
            key_c = tl.load(key_ptr + head_base * K + offs_k, mask=kmask, other=0.0).to(tl.float32)
            query_c = tl.load(query_ptr + head_base * K + offs_k, mask=kmask, other=0.0).to(tl.float32)
            core += tl.sum(key_c[None, :] * delta[:, None] * query_c[None, :], axis=1)
        tl.store(core_ptr + head_base * V + offs_v, core * query_scale)
    else:
        # Pass 1: prediction[v] = sum_k decayed[v, k] * key[k]
        # (decayed = state * g, per-element op order matches the baseline).
        prediction = tl.zeros([V], dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            kmask = offs_k < K
            rec = tl.load(base + offs_v[:, None] * K + offs_k[None, :], mask=kmask[None, :], other=0.0).to(tl.float32)
            key_c = tl.load(key_ptr + head_base * K + offs_k, mask=kmask, other=0.0).to(tl.float32)
            prediction += tl.sum((rec * g) * key_c[None, :], axis=1)
        delta = (value - prediction) * beta
        # Pass 2: recurrent_new = decayed + key * delta, written straight
        # back to the state bank; core = sum(recurrent_new * query) * scale.
        core = tl.zeros([V], dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            kmask = offs_k < K
            rec = tl.load(base + offs_v[:, None] * K + offs_k[None, :], mask=kmask[None, :], other=0.0).to(tl.float32)
            key_c = tl.load(key_ptr + head_base * K + offs_k, mask=kmask, other=0.0).to(tl.float32)
            query_c = tl.load(query_ptr + head_base * K + offs_k, mask=kmask, other=0.0).to(tl.float32)
            rn = rec * g + key_c[None, :] * delta[:, None]
            tl.store(base + offs_v[:, None] * K + offs_k[None, :],
                     rn.to(state_ptr.dtype.element_ty), mask=kmask[None, :])
            core += tl.sum(rn * query_c[None, :], axis=1)
        tl.store(core_ptr + head_base * V + offs_v, core * query_scale)


def gdn_decode_fused_update(recurrent_state: torch.Tensor, idx: torch.Tensor,
                            g_t: torch.Tensor, beta_t: torch.Tensor,
                            key: torch.Tensor, query: torch.Tensor,
                            value: torch.Tensor, query_scale: float) -> torch.Tensor:
    """Fused decode recurrent-state update.

    ``recurrent_state``: [slots, H, V, K] contiguous state bank, updated in
    place for rows whose slot id != 0. ``idx``: [R] slot ids. ``g_t``/``beta_t``:
    [R, H]. ``key``/``query``: [R, H, K]; ``value``: [R, H, V]; fp32 or bf16
    (same dtype; bf16 is upcast on load inside the kernel).
    Returns ``core``: [R, H, V] fp32 (= (recurrent_new * query).sum(-1) * scale).
    """
    rows = idx.shape[0]
    _, H, V, K = recurrent_state.shape
    assert recurrent_state.is_contiguous(), 'recurrent state bank must be contiguous'
    assert key.is_contiguous() and query.is_contiguous() and value.is_contiguous()
    # The fused front-end emits bf16 query/key/value (values bit-identical to
    # the fp32 cast the non-small-op chain used); the legacy chain passes
    # fp32. The kernel upcasts on load, so both dtypes are valid.
    assert key.dtype in (torch.float32, torch.bfloat16)
    assert query.dtype == key.dtype and value.dtype == key.dtype
    assert g_t.dtype == torch.float32 and beta_t.dtype == torch.float32
    assert V & (V - 1) == 0, 'V must be a power of two for triton arange'
    core = torch.empty((rows, H, V), dtype=torch.float32,
                       device=recurrent_state.device)
    grid = (rows, H)
    # BK=32 with an explicit K tail mask supports any K (including tiny
    # test geometries such as KD=4).
    gdn_decode_fused_kernel[grid](
        recurrent_state, idx, g_t, beta_t, key, query, value, core,
        recurrent_state.stride(0), float(query_scale),
        H=H, V=V, K=K, BK=32, num_warps=8)
    return core
