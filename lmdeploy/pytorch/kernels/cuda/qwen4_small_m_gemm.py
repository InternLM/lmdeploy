# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M BF16 linear projections tuned for H200 decode and short batches."""

from functools import cache

import torch
import triton
import triton.language as tl


@cache
def _is_sm90(device_index: int) -> bool:
    return torch.version.cuda is not None and torch.cuda.get_device_capability(device_index)[0] == 9


@triton.jit
def _small_m_bf16_linear_kernel(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak: tl.constexpr,
    stride_bn,
    stride_bk: tl.constexpr,
    stride_cm,
    stride_cn: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m, other=0.0)
        b = tl.load(b_ptrs, mask=mask_n, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m & mask_n)


@triton.jit
def _small_m_bf16_linear_tile_argmax_kernel(
    A,
    B,
    OutVal,
    OutIdx,
    StopWords,
    StopMask,
    NumIgnoreEos,
    BadWords,
    BadMask,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak: tl.constexpr,
    stride_bn,
    stride_bk: tl.constexpr,
    stride_om,
    stride_swm,
    stride_swk: tl.constexpr,
    stride_smm,
    stride_smk: tl.constexpr,
    stride_ie: tl.constexpr,
    stride_bwm,
    stride_bwk: tl.constexpr,
    stride_bmm,
    stride_bmk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_STOP_WORDS: tl.constexpr,
    K_STOP: tl.constexpr,
    HAS_BAD_WORDS: tl.constexpr,
    K_BAD: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m, other=0.0)
        b = tl.load(b_ptrs, mask=mask_n, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    vals = tl.where(mask_n, acc.to(tl.bfloat16).to(tl.float32), -float('inf'))
    if HAS_STOP_WORDS:
        m_mask_1d = offs_m < M
        ie = tl.load(NumIgnoreEos + offs_m * stride_ie, mask=m_mask_1d, other=0) > 0
        for s in tl.static_range(K_STOP):
            sw = tl.load(StopWords + offs_m * stride_swm + s * stride_swk, mask=m_mask_1d, other=-1)
            sm = tl.load(StopMask + offs_m * stride_smm + s * stride_smk, mask=m_mask_1d, other=False)
            bad = (ie & sm)[:, None] & (offs_n[None, :] == sw[:, None])
            vals = tl.where(bad, -float('inf'), vals)
    if HAS_BAD_WORDS:
        m_mask_1d = offs_m < M
        for b in tl.static_range(K_BAD):
            bw = tl.load(BadWords + offs_m * stride_bwm + b * stride_bwk, mask=m_mask_1d, other=-1)
            bm = tl.load(BadMask + offs_m * stride_bmm + b * stride_bmk, mask=m_mask_1d, other=False)
            bad = bm[:, None] & (offs_n[None, :] == bw[:, None])
            vals = tl.where(bad, -float('inf'), vals)
    tile_max, local_idx = tl.max(vals, axis=1, return_indices=True)
    global_idx = pid_n * BN + local_idx
    m_mask_1d = offs_m < M
    tl.store(OutVal + offs_m * stride_om + pid_n, tile_max, mask=m_mask_1d)
    tl.store(OutIdx + offs_m * stride_om + pid_n, global_idx, mask=m_mask_1d)


@triton.jit
def _argmax_reduce_stage2_kernel(
    InVal,
    InIdx,
    OutTok,
    num_tiles,
    stride_im,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_T)
    mask = offs < num_tiles
    vals = tl.load(InVal + row * stride_im + offs, mask=mask, other=-float('inf'))
    _, best_pos = tl.max(vals, axis=0, return_indices=True)
    best_tok = tl.load(InIdx + row * stride_im + best_pos)
    tl.store(OutTok + row, best_tok.to(tl.int64))


def small_m_bf16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Run a high-occupancy BF16 GEMM for decode-sized batches on SM90.

    Returns ``None`` when the shape or layout does not improve on ``F.linear``.
    """
    if (x.ndim != 2 or weight.ndim != 2 or not x.is_cuda or x.device != weight.device
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.stride(1) != 1 or weight.stride(1) != 1 or torch.is_grad_enabled()):
        return None
    m, k = x.shape
    n, wk = weight.shape
    if k != wk or m <= 0 or n <= 0 or m > 64 or not _is_sm90(x.device.index):
        return None

    if n == 248320 and k == 2048:
        if m <= 16:
            bm, bn, bk, nw, ns = 16, 128, 128, 4, 4
        elif m <= 32:
            bm, bn, bk, nw, ns = 32, 256, 128, 4, 4
        else:
            bm, bn, bk, nw, ns = 64, 128, 128, 4, 3
    elif n == 12352 and k == 2048:
        if m <= 16:
            bm, bn, bk, nw, ns = 16, 32, 128, 4, 4
        elif m <= 32:
            bm, bn, bk, nw, ns = 32, 32, 128, 4, 4
        else:
            bm, bn, bk, nw, ns = 64, 128, 128, 8, 4
    elif n == 11392 and k == 2048 and m <= 32:
        if m <= 8:
            bm, bn, bk, nw, ns = 16, 32, 128, 4, 4
        elif m <= 16:
            bm, bn, bk, nw, ns = 16, 32, 128, 2, 4
        else:
            bm, bn, bk, nw, ns = 32, 128, 128, 4, 4
    elif n == 2048 and k == 512:
        if m <= 8:
            bm, bn, bk, nw, ns = 16, 32, 128, 4, 3
        elif m <= 16:
            bm, bn, bk, nw, ns = 16, 32, 128, 4, 5
        elif m <= 32:
            bm, bn, bk, nw, ns = 32, 32, 128, 4, 5
        else:
            bm, bn, bk, nw, ns = 64, 32, 128, 4, 3
    else:
        return None

    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    _small_m_bf16_linear_kernel[(triton.cdiv(n, bn), )](
        x,
        weight,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def small_m_bf16_linear_argmax(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    stop_words: torch.Tensor | None = None,
    stop_mask: torch.Tensor | None = None,
    num_ignore_eos: torch.Tensor | None = None,
    bad_words: torch.Tensor | None = None,
    bad_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused BF16 GEMM + greedy argmax for decode LM head without materializing full logits."""
    if (x.ndim != 2 or weight.ndim != 2 or not x.is_cuda or x.device != weight.device
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.stride(1) != 1 or weight.stride(1) != 1 or torch.is_grad_enabled()):
        return None
    m, k = x.shape
    n, wk = weight.shape
    if k != wk or m <= 0 or n <= 0 or m > 64 or n < 65536 or k % 128 != 0 or not _is_sm90(x.device.index):
        return None

    has_stop_words = stop_words is not None
    if has_stop_words:
        if (stop_mask is None or num_ignore_eos is None
                or not stop_words.is_cuda or not stop_mask.is_cuda or not num_ignore_eos.is_cuda
                or stop_words.device != x.device or stop_mask.device != x.device or num_ignore_eos.device != x.device
                or stop_words.ndim != 2 or stop_mask.shape != stop_words.shape
                or stop_words.size(0) != m or num_ignore_eos.ndim != 1 or num_ignore_eos.size(0) != m
                or stop_words.size(1) <= 0 or stop_words.size(1) > 8):
            return None
        k_stop = stop_words.size(1)
        sw_ptr, sm_ptr, ie_ptr = stop_words, stop_mask, num_ignore_eos
        swm, swk = stop_words.stride(0), stop_words.stride(1)
        smm, smk = stop_mask.stride(0), stop_mask.stride(1)
        ies = num_ignore_eos.stride(0)
    else:
        k_stop = 0
        sw_ptr = sm_ptr = ie_ptr = x
        swm = swk = smm = smk = ies = 0

    has_bad_words = bad_words is not None
    if has_bad_words:
        if (bad_mask is None
                or not bad_words.is_cuda or not bad_mask.is_cuda
                or bad_words.device != x.device or bad_mask.device != x.device
                or bad_words.ndim != 2 or bad_mask.shape != bad_words.shape
                or bad_words.size(0) != m
                or bad_words.size(1) <= 0 or bad_words.size(1) > 8):
            return None
        k_bad = bad_words.size(1)
        bw_ptr, bm_ptr = bad_words, bad_mask
        bwm, bwk = bad_words.stride(0), bad_words.stride(1)
        bmm, bmk = bad_mask.stride(0), bad_mask.stride(1)
    else:
        k_bad = 0
        bw_ptr = bm_ptr = x
        bwm = bwk = bmm = bmk = 0

    if m <= 16:
        bm, bn, bk, nw, ns = 16, 128, 128, 4, 4
    elif m <= 32:
        bm, bn, bk, nw, ns = 32, 256, 128, 4, 4
    else:
        bm, bn, bk, nw, ns = 64, 128, 128, 4, 3
    num_tiles = triton.cdiv(n, bn)
    if num_tiles > 8192:
        return None

    part_val = torch.empty((m, num_tiles), device=x.device, dtype=torch.float32)
    part_idx = torch.empty((m, num_tiles), device=x.device, dtype=torch.int32)
    out_tok = torch.empty((m, ), device=x.device, dtype=torch.int64)
    _small_m_bf16_linear_tile_argmax_kernel[(num_tiles, )](
        x,
        weight,
        part_val,
        part_idx,
        sw_ptr,
        sm_ptr,
        ie_ptr,
        bw_ptr,
        bm_ptr,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        part_val.stride(0),
        swm,
        swk,
        smm,
        smk,
        ies,
        bwm,
        bwk,
        bmm,
        bmk,
        BM=bm,
        BN=bn,
        BK=bk,
        HAS_STOP_WORDS=has_stop_words,
        K_STOP=k_stop,
        HAS_BAD_WORDS=has_bad_words,
        K_BAD=k_bad,
        num_warps=nw,
        num_stages=ns,
    )
    _argmax_reduce_stage2_kernel[(m, )](
        part_val,
        part_idx,
        out_tok,
        num_tiles,
        part_val.stride(0),
        BLOCK_T=triton.next_power_of_2(num_tiles),
        num_warps=8,
    )
    return out_tok
