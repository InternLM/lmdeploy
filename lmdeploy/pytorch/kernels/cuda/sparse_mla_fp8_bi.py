# Copyright (c) OpenMMLab. All rights reserved.
"""Batch-invariant Triton decode kernel for packed FP8 sparse MLA KV cache.

Each (token, head_group) CTA runs a fixed-order single-split online softmax over the selected top-k paged slots,
guaranteeing bitwise invariance across batch sizes, sequence placements, and neighbor lengths while keeping full FP8 KV
cache capacity and CUDA Graph compatibility.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_mla_fp8_decode_kernel(
    Q,
    K_bytes,
    Indices,
    Out,
    Lse,
    softmax_scale,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_ks,
    stride_it,
    stride_ik,
    stride_ot,
    stride_oh,
    stride_od,
    stride_lt,
    stride_lh,
    NUM_HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    HAS_PE: tl.constexpr,
    BLOCK_H: tl.constexpr = 16,
    BLOCK_N: tl.constexpr = 64,
):
    tok = tl.program_id(0)
    hg = tl.program_id(1)
    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < NUM_HEADS

    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)

    q_base = Q + tok * stride_qt + h_offs[:, None] * stride_qh
    q0 = tl.load(q_base + (0 + d128[None, :]) * stride_qd, mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + (128 + d128[None, :]) * stride_qd, mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_base + (256 + d128[None, :]) * stride_qd, mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_base + (384 + d128[None, :]) * stride_qd, mask=h_mask[:, None], other=0.0)
    if HAS_PE:
        q_pe = tl.load(q_base + (512 + d64[None, :]) * stride_qd, mask=h_mask[:, None], other=0.0)

    # Online softmax accumulators in FP32, fixed K-tile reduction order.
    m_i = tl.full((BLOCK_H,), float('-inf'), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    k_fp8_ptr = K_bytes.to(tl.pointer_type(tl.float8e4nv))
    k_f32_ptr = K_bytes.to(tl.pointer_type(tl.float32))
    k_bf16_ptr = K_bytes.to(tl.pointer_type(tl.bfloat16))

    log2e = 1.4426950408889634
    sm_scale_log2 = softmax_scale * log2e

    for start in range(0, TOPK, BLOCK_N):
        k_idx = start + n_offs
        idx_mask = k_idx < TOPK
        slots = tl.load(Indices + tok * stride_it + k_idx * stride_ik, mask=idx_mask, other=-1)
        valid = idx_mask & (slots >= 0)
        safe_slots = tl.where(valid, slots, 0).to(tl.int64)

        # Packed fp8_ds_mla layout per 656-byte slot:
        #   bytes [0..512):   512 float8_e4m3fn nope values (4 groups of 128)
        #   bytes [512..528): 4 float32 group scales
        #   bytes [528..656): 64 bfloat16 rope values
        slot_byte_base = safe_slots * stride_ks
        scale_base = (slot_byte_base + 512) // 4
        pe_base = (slot_byte_base + 528) // 2

        s0 = tl.load(k_f32_ptr + scale_base + 0, mask=valid, other=0.0)
        s1 = tl.load(k_f32_ptr + scale_base + 1, mask=valid, other=0.0)
        s2 = tl.load(k_f32_ptr + scale_base + 2, mask=valid, other=0.0)
        s3 = tl.load(k_f32_ptr + scale_base + 3, mask=valid, other=0.0)

        k0 = tl.load(k_fp8_ptr + slot_byte_base[:, None] + (0 + d128[None, :]), mask=valid[:, None], other=0.0).to(
            tl.bfloat16
        )
        k1 = tl.load(k_fp8_ptr + slot_byte_base[:, None] + (128 + d128[None, :]), mask=valid[:, None], other=0.0).to(
            tl.bfloat16
        )
        k2 = tl.load(k_fp8_ptr + slot_byte_base[:, None] + (256 + d128[None, :]), mask=valid[:, None], other=0.0).to(
            tl.bfloat16
        )
        k3 = tl.load(k_fp8_ptr + slot_byte_base[:, None] + (384 + d128[None, :]), mask=valid[:, None], other=0.0).to(
            tl.bfloat16
        )
        if HAS_PE:
            k_pe = tl.load(k_bf16_ptr + pe_base[:, None] + d64[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(q0, tl.trans(k0)) * s0[None, :]
        qk += tl.dot(q1, tl.trans(k1)) * s1[None, :]
        qk += tl.dot(q2, tl.trans(k2)) * s2[None, :]
        qk += tl.dot(q3, tl.trans(k3)) * s3[None, :]
        if HAS_PE:
            qk += tl.dot(q_pe, tl.trans(k_pe))
        qk = tl.where(valid[None, :], qk * sm_scale_log2, float('-inf'))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        # Guard against all-invalid tile (-inf - (-inf) = NaN)
        has_valid = m_new > float('-inf')
        alpha = tl.where(has_valid, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.where(valid[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]

        # Multiply p by per-token group scale before V dot (exact equivalence to scaling V)
        acc0 = tl.dot((p * s0[None, :]).to(tl.bfloat16), k0, acc0)
        acc1 = tl.dot((p * s1[None, :]).to(tl.bfloat16), k1, acc1)
        acc2 = tl.dot((p * s2[None, :]).to(tl.bfloat16), k2, acc2)
        acc3 = tl.dot((p * s3[None, :]).to(tl.bfloat16), k3, acc3)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_base = Out + tok * stride_ot + h_offs[:, None] * stride_oh
    tl.store(o_base + (0 + d128[None, :]) * stride_od, (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (128 + d128[None, :]) * stride_od, (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (256 + d128[None, :]) * stride_od, (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (384 + d128[None, :]) * stride_od, (acc3 * inv_l[:, None]).to(tl.bfloat16), mask=h_mask[:, None])
    if RETURN_LSE:
        ln2 = 0.6931471805599453
        lse_val = tl.where(l_i > 0.0, m_i * ln2 + tl.log(l_i), float('-inf'))
        tl.store(Lse + tok * stride_lt + h_offs * stride_lh, lse_val, mask=h_mask)


def sparse_mla_fp8_decode_bi(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Batch-invariant sparse MLA decode over packed 656-byte FP8 paged KV
    cache.

    Args:
        query: [num_tokens, num_heads, 576] bfloat16 (512 nope + 64 pe).
        k_cache: [num_blocks, block_size, 1, 656] float8_e4m3fn packed MLA cache.
        indices: [num_tokens, topk] int32 flat slot indices (-1 for invalid).
        softmax_scale: attention scale.
        return_lse: whether to also return softmax_lse [num_tokens, num_heads].
    """
    assert query.dtype == torch.bfloat16 and query.size(-1) in (512, 576)
    assert k_cache.dtype == torch.float8_e4m3fn and k_cache.size(-1) == 656
    assert indices.ndim == 2 and indices.size(0) == query.size(0)

    num_tokens, num_heads, _ = query.shape
    topk = indices.size(1)
    k_bytes = k_cache.view(torch.uint8).reshape(-1, 656)
    out = torch.empty((num_tokens, num_heads, 512), device=query.device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_heads), device=query.device, dtype=torch.float32) if return_lse else out

    if num_tokens > 0:
        block_h = 16
        grid = (num_tokens, triton.cdiv(num_heads, block_h))
        _sparse_mla_fp8_decode_kernel[grid](
            query,
            k_bytes,
            indices,
            out,
            lse,
            softmax_scale,
            *query.stride(),
            k_bytes.stride(0),
            *indices.stride(),
            *out.stride(),
            lse.stride(0) if return_lse else 0,
            lse.stride(1) if return_lse else 0,
            NUM_HEADS=num_heads,
            TOPK=topk,
            RETURN_LSE=return_lse,
            HAS_PE=(query.size(-1) == 576),
            BLOCK_H=block_h,
            BLOCK_N=64,
            num_warps=4,
            num_stages=2,
        )
    if return_lse:
        return out, lse
    return out


@triton.jit
def _pad_fp8_bi_indices(Indices, Padded, Schedule, Out, batch, stride_b, stride_s,
                        STEPS: tl.constexpr, WIDTH: tl.constexpr, PAD: tl.constexpr,
                        BLOCK: tl.constexpr, PAIRED: tl.constexpr):
    part = tl.program_id(0)
    cols = tl.arange(0, 8)
    meta = tl.load(Schedule + part * 8 + cols)
    # For one request the end bound alone suffices. For a pair FlashMLA
    # uses [begin_block, K) for the first and [0, end_block) for the last.
    # Scan all queries, including holes and reused draft indices.
    if part < batch:
        end = tl.load(Schedule + part * 8 + 1)
        offs = tl.arange(0, BLOCK)
        step = offs // PAD
        col = offs % PAD
        src = step * stride_s + col
        valid = (step < STEPS) & (col < WIDTH)
        ids = tl.load(Indices + end * stride_b + src, valid, other=-1)
        last = tl.max(tl.where(ids != -1, col, 0), 0)
        meta = tl.where(cols == 3, last // 64 + 1, meta)
        tl.store(Padded + end * (STEPS * PAD) + offs, ids, step < STEPS)
        if PAIRED:
            begin = tl.load(Schedule + part * 8)
            if begin != end:
                ids0 = tl.load(Indices + begin * stride_b + src, valid, other=-1)
                last0 = tl.max(tl.where(ids0 != -1, col, 0), 0)
                # Move only whole trailing masked tiles to the front. The
                # order within and between all retained tiles is unchanged.
                shift = PAD // 64 - 1 - last0 // 64
                meta = tl.where(cols == 2, shift, meta)
                dst = step * PAD + (col + shift * 64) % PAD
                tl.store(Padded + begin * (STEPS * PAD) + dst, ids0, step < STEPS)
    tl.store(Out + part * 8 + cols, meta)


def pad_fp8_bi_indices(indices, schedule):
    """Fuse 64-slot padding with unsplit SM90 scheduling for one or two
    requests per part."""
    batch, steps, width = indices.shape
    assert batch <= 2 * schedule.size(0) and indices.stride(-1) == 1
    padded = triton.cdiv(width, 64) * 64
    result = indices.new_empty((batch, steps, padded))
    out = torch.empty_like(schedule)
    _pad_fp8_bi_indices[(schedule.size(0),)](
        indices, result, schedule, out, batch, indices.stride(0), indices.stride(1),
        steps, width, padded, triton.next_power_of_2(steps * padded),
        batch > schedule.size(0), num_warps=8)
    return result, out
