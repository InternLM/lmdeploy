# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CUDA-graph-safe fused Triton route, combine, and expert-bias helpers for
TurboMind grouped MoE layers.

Every entry point performs zero host-device synchronizations and never reads or
writes rows parked in the skip bin (``slot < 0`` / ``eid < 0``), so uninitialized
or ``NaN`` tail rows produced behind ``offsets[num_experts]`` cannot leak into
outputs.
"""

import torch
import triton
import triton.language as tl

from .fused_moe import _get_sorted_idx


@triton.jit
def _clamp_routing_ids_kernel(
    topk_ids_ptr,
    routing_ids_ptr,
    num_routes,
    num_experts,
    stride_m,
    stride_k,
    TOP_K: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map out-of-range routing ids (outside ``[0, num_experts)``) to the skip
    bin ``num_experts`` and write contiguous ``int32`` routing ids."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    if IS_CONTIGUOUS:
        eid = tl.load(topk_ids_ptr + offs, mask=mask, other=num_experts)
    else:
        row = offs // TOP_K
        col = offs - row * TOP_K
        ptr = topk_ids_ptr + row.to(tl.int64) * stride_m + col.to(tl.int64) * stride_k
        eid = tl.load(ptr, mask=mask, other=num_experts)
    # Compare before narrowing to int32 so large int64 sentinels cannot wrap
    # into [0, num_experts).
    valid = (eid >= 0) & (eid < num_experts)
    clamped = tl.where(valid, eid.to(tl.int32), num_experts)
    tl.store(routing_ids_ptr + offs, clamped, mask=mask)


@triton.jit
def _build_route_meta_kernel(
    sorted_routes_ptr,
    routing_ids_ptr,
    offsets_ptr,
    indices_ptr,
    inv_slots_ptr,
    slot_experts_ptr,
    num_routes,
    num_experts,
    TOP_K: tl.constexpr,
    NEED_SLOT_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Derive ``indices``, ``inv_slots``, and optional ``slot_experts`` in one
    pass without host synchronization."""
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = slot < num_routes
    # offsets[num_experts] == exp_start[num_experts] == exp_end[num_experts - 1]
    # marks the start of the skip bin (total valid local routes).
    total_valid = tl.load(offsets_ptr + num_experts)
    r = tl.load(sorted_routes_ptr + slot, mask=mask, other=0)
    is_valid = slot < total_valid
    tl.store(indices_ptr + slot, r // TOP_K, mask=mask)
    tl.store(inv_slots_ptr + r, tl.where(is_valid, slot, -1), mask=mask)
    if NEED_SLOT_EXPERTS:
        eid = tl.load(routing_ids_ptr + r, mask=mask & is_valid, other=-1)
        tl.store(slot_experts_ptr + slot, eid, mask=mask)


def tm_blocked_route(
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    need_slot_experts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert flat top-k routes into the TurboMind blocked slot layout.

    Returns ``(indices, offsets, inv_slots, slot_experts)``:

    - ``indices`` int32 ``[M * K]``: source token row for every blocked slot.
    - ``offsets`` int32 ``[num_experts + 1]``: expert prefix sums; the final
      entry starts the skip block.
    - ``inv_slots`` int32 ``[M, K]`` (contiguous): blocked slot for route
      ``(t, k)``, or ``-1`` when skipped/foreign.
    - ``slot_experts`` int32 ``[M * K]`` if ``need_slot_experts`` else ``None``:
      local expert id for every valid slot, or ``-1`` for skip-bin slots.
    """
    if topk_ids.dim() != 2:
        raise ValueError(f'topk_ids must be a 2D tensor, but got dim={topk_ids.dim()}')
    if num_experts < 1:
        raise ValueError(f'Expected num_experts >= 1, got {num_experts}')

    num_tokens, top_k = topk_ids.shape
    num_routes = num_tokens * top_k
    device = topk_ids.device
    if num_routes == 0:
        indices = torch.empty((0, ), dtype=torch.int32, device=device)
        offsets = torch.zeros((num_experts + 1, ), dtype=torch.int32, device=device)
        inv_slots = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
        slot_experts = torch.empty((0, ), dtype=torch.int32, device=device) if need_slot_experts else None
        return indices, offsets, inv_slots, slot_experts

    block = 256
    grid = (triton.cdiv(num_routes, block), )
    routing_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    _clamp_routing_ids_kernel[grid](
        topk_ids,
        routing_ids,
        num_routes,
        num_experts,
        topk_ids.stride(0),
        topk_ids.stride(1),
        TOP_K=top_k,
        IS_CONTIGUOUS=topk_ids.is_contiguous(),
        BLOCK=block,
        num_warps=4,
    )

    # Both _route_prefix_kernel and _single_cta_route_prepare_kernel compute
    # exp_end = cumsum(counts) and exp_start = exp_end - counts across all
    # num_experts + 1 bins in int32, so exp_start has shape (num_experts + 1,)
    # and exp_start[num_experts] == exp_end[num_experts - 1] unconditionally.
    sorted_routes, exp_start, _ = _get_sorted_idx(routing_ids, num_experts + 1)
    offsets = exp_start

    indices = torch.empty((num_routes, ), dtype=torch.int32, device=device)
    inv_slots = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    slot_experts = torch.empty((num_routes, ), dtype=torch.int32, device=device) if need_slot_experts else None
    _build_route_meta_kernel[grid](
        sorted_routes,
        routing_ids,
        offsets,
        indices,
        inv_slots,
        slot_experts if slot_experts is not None else indices,
        num_routes,
        num_experts,
        TOP_K=top_k,
        NEED_SLOT_EXPERTS=need_slot_experts,
        BLOCK=block,
        num_warps=4,
    )
    return indices, offsets, inv_slots, slot_experts


@triton.jit
def _combine_slot_step(
    acc,
    slot_out_ptr,
    inv_slots_ptr,
    topk_weights_ptr,
    bias_ptr,
    expert_ids_ptr,
    t_64,
    k,
    n_offs,
    n_mask,
    w_sum,
    stride_sm,
    stride_im,
    stride_ik,
    stride_wm,
    stride_wk,
    stride_be,
    stride_em,
    stride_ek,
    FP32_ACC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    """Accumulate one ``(token, k)`` route when ``inv_slots[t, k] >= 0``."""
    slot = tl.load(inv_slots_ptr + t_64 * stride_im + k * stride_ik)
    # Scalar CTA-uniform branch: never touches slot_out/bias for skipped rows.
    if slot >= 0:
        val = tl.load(slot_out_ptr + slot.to(tl.int64) * stride_sm + n_offs, mask=n_mask, other=0.0)
        w = tl.load(topk_weights_ptr + t_64 * stride_wm + k * stride_wk).to(tl.float32)
        if RENORMALIZE:
            w = tl.where(w_sum != 0.0, w / w_sum, 0.0).to(tl.float32)
        if FP32_ACC:
            val_f32 = val.to(tl.float32)
            if HAS_BIAS:
                eid = tl.load(expert_ids_ptr + t_64 * stride_em + k * stride_ek).to(tl.int64)
                b = tl.load(bias_ptr + eid * stride_be + n_offs, mask=n_mask, other=0.0).to(tl.float32)
                val_f32 = val_f32 + b
            acc = acc + val_f32 * w
        else:
            if HAS_BIAS:
                eid = tl.load(expert_ids_ptr + t_64 * stride_em + k * stride_ek).to(tl.int64)
                b = tl.load(bias_ptr + eid * stride_be + n_offs, mask=n_mask, other=0.0).to(val.dtype)
                val = val + b
            acc = acc + val * w.to(val.dtype)
    return acc


@triton.jit
def _tm_moe_combine_kernel(
    slot_out_ptr,
    inv_slots_ptr,
    topk_weights_ptr,
    bias_ptr,
    expert_ids_ptr,
    out_ptr,
    hidden_dim,
    stride_sm,
    stride_im,
    stride_ik,
    stride_wm,
    stride_wk,
    stride_be,
    stride_em,
    stride_ek,
    stride_om,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_STATIC_RANGE: tl.constexpr,
    FP32_ACC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    """Gather, optionally add expert bias, optionally renormalize weights, and
    weighted-reduce blocked slot outputs directly into ``[M, H]``."""
    t_64 = tl.program_id(0).to(tl.int64)
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < hidden_dim

    if RENORMALIZE:
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < TOP_K
        w_row = tl.load(
            topk_weights_ptr + t_64 * stride_wm + k_offs * stride_wk,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        # Sum across ALL top_k weights (including skipped/foreign experts) to
        # match ``topk_weights / topk_weights.sum(dim=-1, keepdim=True)``.
        w_sum = tl.sum(w_row, axis=0)
    else:
        w_sum = 1.0

    if FP32_ACC:
        acc = tl.zeros((BLOCK_N, ), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_N, ), dtype=slot_out_ptr.dtype.element_ty)

    if USE_STATIC_RANGE:
        for k in tl.static_range(TOP_K):
            acc = _combine_slot_step(
                acc,
                slot_out_ptr,
                inv_slots_ptr,
                topk_weights_ptr,
                bias_ptr,
                expert_ids_ptr,
                t_64,
                k,
                n_offs,
                n_mask,
                w_sum,
                stride_sm,
                stride_im,
                stride_ik,
                stride_wm,
                stride_wk,
                stride_be,
                stride_em,
                stride_ek,
                FP32_ACC=FP32_ACC,
                HAS_BIAS=HAS_BIAS,
                RENORMALIZE=RENORMALIZE,
            )
    else:
        for k in range(TOP_K):
            acc = _combine_slot_step(
                acc,
                slot_out_ptr,
                inv_slots_ptr,
                topk_weights_ptr,
                bias_ptr,
                expert_ids_ptr,
                t_64,
                k,
                n_offs,
                n_mask,
                w_sum,
                stride_sm,
                stride_im,
                stride_ik,
                stride_wm,
                stride_wk,
                stride_be,
                stride_em,
                stride_ek,
                FP32_ACC=FP32_ACC,
                HAS_BIAS=HAS_BIAS,
                RENORMALIZE=RENORMALIZE,
            )

    tl.store(out_ptr + t_64 * stride_om + n_offs, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


def tm_moe_combine(
    slot_out: torch.Tensor,
    inv_slots: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    fp32_acc: bool = True,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    renormalize: bool = False,
) -> torch.Tensor:
    """Fused un-permute, optional expert bias, optional weight renormalization,
    and weighted sum over blocked MoE slot outputs.

    Args:
        slot_out: ``[slots, H]`` expert outputs in blocked slot order.
        inv_slots: ``[M, top_k]`` int32 slot indices (``-1`` for skipped/foreign).
        topk_weights: ``[M, top_k]`` float routing weights (may be non-contiguous).
        fp32_acc: Accumulate (and add bias, if present) in FP32 before casting
            back to ``slot_out.dtype``.
        bias: Optional ``[num_experts, H]`` per-expert bias added to ``slot_out``.
        expert_ids: Optional ``[M, top_k]`` int32/int64 expert ids (required
            when ``bias`` is set; only indexed where ``inv_slots[t, k] >= 0``).
        renormalize: Divide each token's weights by the sum over all ``top_k``
            entries in FP32 (guarded against a zero sum).
    """
    if slot_out.dim() != 2:
        raise ValueError(f'slot_out must be 2D, got dim={slot_out.dim()}')
    if inv_slots.dim() != 2:
        raise ValueError(f'inv_slots must be 2D, got dim={inv_slots.dim()}')
    if topk_weights.dim() != 2:
        raise ValueError(f'topk_weights must be 2D, got dim={topk_weights.dim()}')
    if inv_slots.shape != topk_weights.shape:
        raise ValueError(f'inv_slots shape {tuple(inv_slots.shape)} != topk_weights shape {tuple(topk_weights.shape)}')

    has_bias = bias is not None
    if has_bias:
        if expert_ids is None:
            raise ValueError('expert_ids is required when bias is provided')
        if bias.dim() != 2 or bias.shape[1] != slot_out.shape[1]:
            raise ValueError(f'bias shape {tuple(bias.shape)} incompatible with slot_out {tuple(slot_out.shape)}')
        if expert_ids.shape != inv_slots.shape:
            raise ValueError(f'expert_ids shape {tuple(expert_ids.shape)} != inv_slots shape {tuple(inv_slots.shape)}')

    num_tokens, top_k = inv_slots.shape
    hidden_dim = slot_out.shape[1]
    if num_tokens == 0 or hidden_dim == 0 or top_k == 0:
        return slot_out.new_zeros((num_tokens, hidden_dim))

    if slot_out.stride(1) != 1:
        slot_out = slot_out.contiguous()
    if has_bias and bias.stride(1) != 1:
        bias = bias.contiguous()

    out = slot_out.new_empty((num_tokens, hidden_dim))
    block_n = 256
    block_k = triton.next_power_of_2(top_k) if renormalize else 1
    grid = (num_tokens, triton.cdiv(hidden_dim, block_n))
    _tm_moe_combine_kernel[grid](
        slot_out,
        inv_slots,
        topk_weights,
        bias if has_bias else slot_out,
        expert_ids if has_bias else inv_slots,
        out,
        hidden_dim,
        slot_out.stride(0),
        inv_slots.stride(0),
        inv_slots.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        bias.stride(0) if has_bias else 0,
        expert_ids.stride(0) if has_bias else 0,
        expert_ids.stride(1) if has_bias else 0,
        out.stride(0),
        TOP_K=top_k,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        USE_STATIC_RANGE=top_k <= 16,
        FP32_ACC=fp32_acc,
        HAS_BIAS=has_bias,
        RENORMALIZE=renormalize,
        num_warps=4,
    )
    return out


@triton.jit
def _add_expert_bias_inplace_kernel(
    x_ptr,
    slot_experts_ptr,
    bias_ptr,
    num_cols,
    stride_xm,
    stride_se,
    stride_be,
    BLOCK_N: tl.constexpr,
):
    """Add ``bias[slot_experts[s], :]`` into ``x[s, :]`` when
    ``slot_experts[s] >= 0``."""
    slot = tl.program_id(0).to(tl.int64)
    eid = tl.load(slot_experts_ptr + slot * stride_se)
    if eid < 0:
        return
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < num_cols
    x_ptrs = x_ptr + slot * stride_xm + n_offs
    b_ptrs = bias_ptr + eid.to(tl.int64) * stride_be + n_offs
    x_val = tl.load(x_ptrs, mask=n_mask, other=0.0)
    b_val = tl.load(b_ptrs, mask=n_mask, other=0.0).to(x_val.dtype)
    tl.store(x_ptrs, x_val + b_val, mask=n_mask)


def tm_moe_add_expert_bias_inplace(
    x: torch.Tensor,
    slot_experts: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    """Add ``bias[slot_experts[s]]`` into ``x[s]`` in place for valid slots
    only (``slot_experts[s] >= 0``)."""
    if x.dim() != 2:
        raise ValueError(f'x must be 2D, got dim={x.dim()}')
    if x.stride(1) != 1:
        raise ValueError(f'x must be contiguous along the last dimension, got stride={x.stride()}')
    if slot_experts.dim() != 1 or slot_experts.shape[0] != x.shape[0]:
        raise ValueError(f'slot_experts shape {tuple(slot_experts.shape)} incompatible with x {tuple(x.shape)}')
    if bias.dim() != 2 or bias.shape[1] != x.shape[1]:
        raise ValueError(f'bias shape {tuple(bias.shape)} incompatible with x {tuple(x.shape)}')

    slots, num_cols = x.shape
    if slots == 0 or num_cols == 0:
        return
    if bias.stride(1) != 1:
        bias = bias.contiguous()

    block_n = 256
    grid = (slots, triton.cdiv(num_cols, block_n))
    _add_expert_bias_inplace_kernel[grid](
        x,
        slot_experts,
        bias,
        num_cols,
        x.stride(0),
        slot_experts.stride(0),
        bias.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
