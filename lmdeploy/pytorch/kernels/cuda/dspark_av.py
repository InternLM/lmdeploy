# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels for DeepSeek-V4.1 DSpark Adaptive Verification (AV)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _count_survival_at_least(
    survival_ptr,
    num_slots,
    threshold,
    BLOCK_SIZE: tl.constexpr,
):
    """Triton helper counting draft positions whose survival meets a
    threshold."""
    count = 0
    for start in range(0, num_slots, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        bits = tl.load(survival_ptr + offsets, mask=offsets < num_slots, other=-1)
        count += tl.sum((bits >= threshold).to(tl.int32))
    return count


@triton.jit(do_not_specialize=['num_reqs', 'draft_budget'])
def _assign_draft_token_budget_kernel(
    confidence_probs_ptr,
    confidence_probs_stride,
    idx_mapping_ptr,
    capacities_ptr,
    survival_ptr,
    num_reqs,
    draft_budget,
    NUM_STEPS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Non-negative FP32 probabilities order identically under int32 bitcast.
    """Triton kernel allocating global draft budget across active requests."""
    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
        req_idx = tl.load(idx_mapping_ptr + reqs, mask=mask, other=0)
        cap = tl.load(capacities_ptr + reqs, mask=mask, other=0)
        survival = tl.full([BLOCK_REQS], 1.0, tl.float32)
        for step in tl.static_range(NUM_STEPS):
            prob = tl.load(
                confidence_probs_ptr + req_idx * confidence_probs_stride + step,
                mask=mask,
                other=0.0,
            )
            prob = tl.where(prob >= 0.0, tl.minimum(prob, 1.0), 0.0)
            survival *= prob
            bits = tl.where(step < cap, survival.to(tl.int32, bitcast=True), -1)
            tl.store(survival_ptr + reqs * NUM_STEPS + step, bits, mask=mask)
    tl.debug_barrier()

    num_slots = num_reqs * NUM_STEPS
    lo = 0
    hi = 0x7F800000
    while lo < hi:
        mid = lo + (hi - lo + 1) // 2
        if _count_survival_at_least(survival_ptr, num_slots, mid, BLOCK_SIZE) >= draft_budget:
            lo = mid
        else:
            hi = mid - 1
    ties_left = draft_budget - _count_survival_at_least(survival_ptr, num_slots, lo + 1, BLOCK_SIZE)

    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
        num_above = tl.zeros([BLOCK_REQS], tl.int32)
        num_tied = tl.zeros([BLOCK_REQS], tl.int32)
        for step in tl.static_range(NUM_STEPS):
            bits = tl.load(survival_ptr + reqs * NUM_STEPS + step, mask=mask, other=-1)
            num_above += (bits > lo).to(tl.int32)
            num_tied += (bits == lo).to(tl.int32)
        tied_before = tl.cumsum(num_tied, axis=0) - num_tied
        num_taken = tl.minimum(num_tied, tl.maximum(ties_left - tied_before, 0))
        tl.store(capacities_ptr + reqs, num_above + num_taken, mask=mask)
        ties_left -= tl.sum(num_tied)


@triton.jit(do_not_specialize=['batch', 'total'])
def _pack_layout_kernel(Caps, Storage, Dense, Packed, total,
                        batch, WIDTH: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
    # One CTA scans all requests. Only live columns write to the packed outputs.
    """Triton kernel packing AV verification metadata and live decode
    tokens."""
    Lengths = Storage
    Verified = Lengths + batch
    Offsets = Verified + batch
    Rows = Offsets + batch + 1
    Columns = Rows + total
    Restore = Columns + total + ((batch + 1) % 2)
    base = 0
    cols = tl.arange(0, TILE)
    for start in range(0, batch, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        active = rows < batch
        lengths = tl.load(Caps + rows, active, -1) + 1
        offsets = base + tl.cumsum(lengths, 0) - lengths
        tl.store(Verified + rows, lengths - 1, active)
        tl.store(Lengths + rows, lengths, active)
        tl.store(Offsets + rows, offsets, active)
        dense = rows[:, None] * WIDTH + cols[None, :]
        dest = offsets[:, None] + cols[None, :]
        live = cols[None, :] < lengths[:, None]
        restore = offsets[:, None] + tl.minimum(cols[None, :], lengths[:, None] - 1)
        tl.store(Restore + dense, restore, active[:, None] & (cols[None, :] < WIDTH))
        tl.store(Rows + dest, rows[:, None], live)
        tl.store(Columns + dest, cols[None, :], live)
        if Dense is not None:
            tl.store(Packed + dest, tl.load(Dense + dense, live, 0), live)
        base += tl.sum(lengths, 0)
    tl.store(Offsets + batch, base)


def assign_draft_token_budget_triton(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    survival_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``_assign_draft_token_budget_kernel`` in place."""
    num_reqs = int(idx_mapping.numel())
    num_steps = int(confidence_probs.size(1))
    idx_l = idx_mapping.to(dtype=torch.int64, device=confidence_probs.device).contiguous()
    caps_i32 = capacities.to(dtype=torch.int32, device=confidence_probs.device).contiguous()
    needed = num_reqs * num_steps
    if survival_scratch is None or survival_scratch.numel() < needed or survival_scratch.device != caps_i32.device:
        survival_scratch = torch.empty((needed,), dtype=torch.int32, device=caps_i32.device)
    conf_f32 = confidence_probs.float().contiguous()
    _assign_draft_token_budget_kernel[(1,)](
        conf_f32,
        conf_f32.stride(0),
        idx_l,
        caps_i32,
        survival_scratch,
        num_reqs,
        int(draft_budget),
        NUM_STEPS=num_steps,
        BLOCK_REQS=256,
        BLOCK_SIZE=1024,
        num_warps=8,
    )
    capacities.copy_(caps_i32)
    return capacities


def pack_layout_triton(
    caps: torch.Tensor,
    width: int,
    total: int,
    dense: torch.Tensor | None = None,
    packed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch ``_pack_layout_kernel`` to build packed verification geometry."""
    batch = caps.numel()
    # Keep lengths and restore 16-byte aligned like the warmup inputs, even
    # for odd live counts. Otherwise downstream Triton kernels re-specialize.
    sizes = (batch, batch, batch + 1, total, total, (batch + 1) % 2, batch * width)
    storage = caps.new_empty(sum(sizes), dtype=torch.long)
    lengths, verified, offsets, rows, cols, _, restore = storage.split(sizes)
    _pack_layout_kernel[(1,)](
        caps, storage, dense, packed, total, batch,
        WIDTH=width, BLOCK=128, TILE=triton.next_power_of_2(width),
    )
    return verified, lengths, offsets, rows, cols, restore.view(batch, width)
