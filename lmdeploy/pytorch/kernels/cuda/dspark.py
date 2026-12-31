# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels for DeepSeek-V4.1 DSpark draft indexing, context staging, and
argmax."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['stride_i_t', 'stride_i_k'])
def _build_dspark_draft_indices_kernel(
    history_ptr,
    slot_ptr,
    indices_ptr,
    topk_len_ptr,
    stride_i_t,
    stride_i_k,
    QUERY_LEN: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    PADDED_TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    FLASHMLA_PAD_LEN: tl.constexpr,
):
    """Triton kernel building ring-buffer sparse indices for DSpark queries."""
    tok = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    batch = tok // QUERY_LEN

    sid = tl.load(slot_ptr + batch).to(tl.int32)
    hist = tl.load(history_ptr + batch).to(tl.int32)
    is_padded = sid < 0
    win_len = tl.minimum(tl.maximum(hist, 0), WINDOW_SIZE)
    first_abs = hist - win_len
    total_k = win_len + QUERY_LEN

    in_region_a = offs < win_len
    in_region_b = (offs >= win_len) & (offs < total_k)
    ring_a = (first_abs + offs) % WINDOW_SIZE
    ring_b = WINDOW_SIZE + (offs - win_len)
    row = tl.where(in_region_a, ring_a, ring_b)
    phys = sid * RING_CAPACITY + row
    valid = (~is_padded) & (in_region_a | in_region_b)
    vals = tl.where(valid, phys, -1)

    tl.store(indices_ptr + tok * stride_i_t + offs * stride_i_k, vals, mask=offs < PADDED_TOPK)
    if tile == 0:
        tl.store(topk_len_ptr + tok, tl.where(is_padded, FLASHMLA_PAD_LEN, total_k))


@triton.jit(do_not_specialize=['bsz', 'total_tokens', 'cap_tokens', 'max_q'])
def _prepare_dspark_ctx_meta_kernel(
    hist_ptr,
    q_ptr,
    acc_ptr,
    slot_ptr,
    override_pos_ptr,
    out_pos_ptr,
    out_slot_ptr,
    out_ring_ptr,
    bsz,
    total_tokens,
    cap_tokens,
    max_q,
    WINDOW_SIZE: tl.constexpr,
    WINDOW_IS_POW2: tl.constexpr,
    HAS_OVERRIDE_POS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_PAD: tl.constexpr,
):
    """Fused single-CTA prep of ``(pos_1d, tok_slot, tok_ring_pos)`` + padded
    tail."""
    b_offs = tl.arange(0, BLOCK_B)
    b_mask = b_offs < bsz
    q_b = tl.load(q_ptr + b_offs, mask=b_mask, other=0).to(tl.int64)
    acc_b = tl.maximum(tl.load(acc_ptr + b_offs, mask=b_mask, other=0).to(tl.int64), 0)
    hist_b = tl.load(hist_ptr + b_offs, mask=b_mask, other=0).to(tl.int64)
    slot_b = tl.load(slot_ptr + b_offs, mask=b_mask, other=-1).to(tl.int64)
    cu_end = tl.cumsum(q_b, axis=0)
    cu_start = cu_end - q_b

    for k in range(0, max_q):
        active = b_mask & (k < q_b)
        tok_idx = cu_start + k
        if HAS_OVERRIDE_POS:
            pos = tl.load(override_pos_ptr + tok_idx, mask=active, other=0).to(tl.int64)
        else:
            pos = hist_b + k
        valid = active & (slot_b >= 0) & (k < acc_b)
        if WINDOW_IS_POW2:
            ring = pos & (WINDOW_SIZE - 1)
        else:
            pos_nn = tl.maximum(pos, 0).to(tl.uint64)
            ring = (pos_nn % WINDOW_SIZE).to(tl.int64)
        tl.store(out_pos_ptr + tok_idx, pos, mask=active)
        tl.store(out_slot_ptr + tok_idx, tl.where(valid, slot_b, -1), mask=active)
        tl.store(out_ring_ptr + tok_idx, tl.where(valid, ring, -1), mask=active)

    for p in range(total_tokens, cap_tokens, BLOCK_PAD):
        po = p + tl.arange(0, BLOCK_PAD)
        pm = po < cap_tokens
        tl.store(out_pos_ptr + po, 0, mask=pm)
        tl.store(out_slot_ptr + po, -1, mask=pm)
        tl.store(out_ring_ptr + po, -1, mask=pm)


@triton.jit(do_not_specialize=['v_local', 'vocab_start', 'chunk_size', 'stride_base_b', 'stride_bias_b'])
def _fused_add_argmax_vocab_kernel(
    base_ptr,
    bias_ptr,
    out_packed_ptr,
    v_local,
    vocab_start,
    chunk_size,
    stride_base_b: tl.int64,
    stride_bias_b: tl.int64,
    BLOCK_V: tl.constexpr,
    USE_ATOMIC: tl.constexpr,
):
    """Fused ``argmax(base + bias)`` packed into non-negative int64 for TP MAX-
    reduce.

    Maps every non-NaN IEEE-754 FP32 value monotonically to ``[0x007FFFFF, 0xFF800000]``
    (NaN -> 0), then packs ``(ord_f32 << 24) | (0xFFFFFF - global_tok_id)`` into a
    strictly non-negative signed int64 so ``dist.all_reduce(MAX)`` gives bit-exact
    full-vocab ``argmax`` with left tie-breaking.
    """
    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1).to(tl.int64)
    base_row = base_ptr + row * stride_base_b
    bias_row = bias_ptr + row * stride_bias_b

    chunk_start = tile_id * chunk_size
    chunk_end = tl.minimum(chunk_start + chunk_size, v_local)
    best = tl.zeros([BLOCK_V], dtype=tl.int64)
    for start in range(chunk_start, chunk_end, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < chunk_end
        a = tl.load(base_row + offs, mask=mask, other=0.0)
        b = tl.load(bias_row + offs, mask=mask, other=0.0)
        s = (a + b).to(tl.float32)
        s = tl.where(s == 0.0, 0.0, s)
        is_nan = s != s
        i = s.to(tl.int32, bitcast=True)
        ord_i64 = tl.where(i < 0, (~i).to(tl.int64), i.to(tl.int64) + 0x80000000)
        ord_i64 = tl.where(is_nan, tl.zeros([BLOCK_V], dtype=tl.int64), ord_i64)
        inv_id = 0xFFFFFF - (vocab_start + offs.to(tl.int64))
        packed = (ord_i64 << 24) | inv_id
        packed = tl.where(mask, packed, 0)
        best = tl.maximum(best, packed)
    chunk_best = tl.max(best, axis=0)
    if USE_ATOMIC:
        tl.atomic_max(out_packed_ptr + row, chunk_best)
    else:
        tl.store(out_packed_ptr + row, chunk_best)


def build_dspark_draft_indices_triton(
    history_lengths: torch.Tensor,
    slot: torch.Tensor,
    query_len: int,
    window_size: int,
    ring_capacity: int,
    *,
    flashmla_pad_len: int = 1,
    block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``_build_dspark_draft_indices_kernel``."""
    bsz = int(history_lengths.numel())
    total_q = bsz * query_len
    padded_topk = ((window_size + query_len + block - 1) // block) * block
    device = history_lengths.device
    indices = torch.full((total_q, 1, padded_topk), -1, dtype=torch.int32, device=device)
    topk_len = torch.empty((total_q,), dtype=torch.int32, device=device)
    if total_q == 0:
        return indices, topk_len
    hist_i32 = history_lengths.to(dtype=torch.int32).contiguous()
    slot_i32 = slot.to(dtype=torch.int32).contiguous()
    grid = (total_q, padded_topk // block)
    _build_dspark_draft_indices_kernel[grid](
        hist_i32,
        slot_i32,
        indices,
        topk_len,
        stride_i_t=indices.stride(0),
        stride_i_k=indices.stride(2),
        QUERY_LEN=query_len,
        WINDOW_SIZE=window_size,
        RING_CAPACITY=ring_capacity,
        PADDED_TOPK=padded_topk,
        BLOCK=block,
        FLASHMLA_PAD_LEN=flashmla_pad_len,
    )
    return indices, topk_len


def prepare_dspark_ctx_meta_triton(
    history_lengths: torch.Tensor,
    q_seqlens: torch.Tensor,
    accepted_lengths: torch.Tensor,
    state_ids: torch.Tensor,
    target_pos: torch.Tensor | None,
    total_tokens: int,
    cap_tokens: int,
    eff_max_q: int,
    window_size: int,
    out_pos: torch.Tensor,
    out_slot: torch.Tensor,
    out_ring: torch.Tensor,
) -> None:
    """Launch ``_prepare_dspark_ctx_meta_kernel``."""
    bsz = int(q_seqlens.numel())
    block_b = triton.next_power_of_2(max(16, bsz))
    has_override = target_pos is not None
    override_ptr = target_pos.reshape(-1).contiguous() if has_override else out_pos
    win_pow2 = (window_size > 0) and ((window_size & (window_size - 1)) == 0)
    _prepare_dspark_ctx_meta_kernel[(1,)](
        history_lengths.contiguous(),
        q_seqlens.contiguous(),
        accepted_lengths.contiguous(),
        state_ids.contiguous(),
        override_ptr,
        out_pos,
        out_slot,
        out_ring,
        bsz,
        total_tokens,
        cap_tokens,
        max(1, eff_max_q),
        WINDOW_SIZE=window_size,
        WINDOW_IS_POW2=win_pow2,
        HAS_OVERRIDE_POS=has_override,
        BLOCK_B=block_b,
        BLOCK_PAD=128,
        num_warps=4 if block_b <= 128 else 8,
    )


def fused_add_argmax_vocab_triton(
    local_base: torch.Tensor,
    local_bias: torch.Tensor,
    vocab_start: int,
    valid_local_v: int,
) -> torch.Tensor:
    """Launch ``_fused_add_argmax_vocab_kernel`` across SMs."""
    batch_size = int(local_base.size(0))
    device = local_base.device
    # Split across SMs for small batches so B=1 saturates H200 instead of 1 CTA.
    target_ctas = 128
    max_chunks = max(1, target_ctas // max(batch_size, 1))
    min_chunk = 2048
    num_chunks = min(max_chunks, max(1, (valid_local_v + min_chunk - 1) // min_chunk))
    chunk_size = (valid_local_v + num_chunks - 1) // num_chunks
    use_atomic = num_chunks > 1
    out = (
        torch.zeros((batch_size,), dtype=torch.int64, device=device)
        if use_atomic
        else torch.empty((batch_size,), dtype=torch.int64, device=device)
    )
    block_v = min(4096, triton.next_power_of_2(max(128, min(chunk_size, valid_local_v))))
    num_warps = 8 if block_v >= 2048 else 4
    _fused_add_argmax_vocab_kernel[(batch_size, num_chunks)](
        local_base,
        local_bias,
        out,
        int(valid_local_v),
        int(vocab_start),
        int(chunk_size),
        local_base.stride(0),
        local_bias.stride(0),
        BLOCK_V=block_v,
        USE_ATOMIC=use_atomic,
        num_warps=num_warps,
    )
    return out
