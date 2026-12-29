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
