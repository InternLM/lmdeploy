# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Group-scaled arithmetic follows vLLM's fused_moe_kernel at f247de72b.
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..activation import silu_and_mul
from ..blocked_gemm_fp8 import fast_round_scale, quant_fp8
from .fused_moe import (
    _get_sorted_idx,
    _get_sorted_idx_blocks,
    _make_intermediate,
    _renormalize,
    moe_reduce,
)


@triton.jit
def fused_moe_blocked_fp8_kernel(
    A,
    A_scale,
    B,
    B_scale,
    bias,
    C,
    SortedIdx,
    ExpStart,
    ExpEnd,
    N: tl.constexpr,
    K: tl.constexpr,
    group_ak: tl.constexpr,
    group_bk: tl.constexpr,
    group_bn: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_asm,
    stride_ask: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bie: tl.constexpr,
    stride_bin: tl.constexpr,
    stride_cm,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    M_NP2: tl.constexpr,
    top_k: tl.constexpr,
    expert_offset: tl.constexpr,
    reindex_a: tl.constexpr,
    reindex_c: tl.constexpr,
):
    """Fused moe kernel."""
    exp_id = tl.program_id(1)
    pid = tl.program_id(0)

    exp_start = tl.load(ExpStart + exp_id + expert_offset)
    exp_end = tl.load(ExpEnd + exp_id + expert_offset)
    M = exp_end - exp_start
    if M <= 0:
        return

    num_pid_m = tl.cdiv(M_NP2, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if GROUP_SIZE_M == 1:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    if pid_m * BLOCK_SIZE_M >= M or pid_n * BLOCK_SIZE_N >= N:
        return

    offs_sid = exp_start + pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    mask_sid = offs_sid < exp_end
    sid = tl.load(SortedIdx + offs_sid, mask=mask_sid, other=0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if reindex_a:
        offs_am = sid // top_k
    else:
        offs_am = offs_sid
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

    # deepseek has 160 experts, exp index would overflow int32
    exp_id = exp_id.to(tl.int64)
    exp_off = stride_be * exp_id
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + exp_off + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    offs_bsn = pid_n * BLOCK_SIZE_N // group_bn
    as_ptrs = A_scale + offs_am * stride_asm
    bs_ptrs = B_scale + stride_bse * exp_id + offs_bsn * stride_bsn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # initialize acc_ratio and acc_scale
    a_scale = tl.load(as_ptrs, mask=mask_sid, other=1.0)
    b_scale = tl.load(bs_ptrs)
    acc_scale0 = a_scale * b_scale

    k_start = BLOCK_SIZE_K
    offs_ksa = k_start // group_ak
    offs_ksb = k_start // group_bk
    a_scale = tl.load(as_ptrs + offs_ksa * stride_ask, mask=mask_sid & (k_start < K), other=1.0)
    b_scale = tl.load(bs_ptrs + offs_ksb * stride_bsk, mask=k_start < K, other=1.0)
    acc_scale1 = tl.maximum(a_scale * b_scale, 1e-12)
    acc_ratio = acc_scale0 / acc_scale1
    acc_scale = acc_scale1

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # load scales
        k_start = (k + 2) * BLOCK_SIZE_K
        offs_ksa = k_start // group_ak
        offs_ksb = k_start // group_bk
        a_scale = tl.load(as_ptrs + offs_ksa * stride_ask, mask=mask_sid & (k_start < K), other=1.0)
        b_scale = tl.load(bs_ptrs + offs_ksb * stride_bsk, mask=k_start < K, other=1.0)

        # load ab
        a = tl.load(a_ptrs, mask=mask_sid[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        # mma
        accumulator = tl.dot(a, b, acc=accumulator)
        accumulator *= acc_ratio[:, None]

        # update scales and ratio
        new_acc_scale = tl.maximum(a_scale * b_scale, 1e-12)
        acc_ratio = acc_scale / new_acc_scale
        acc_scale = new_acc_scale

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator * (acc_ratio * acc_scale)[:, None]

    if bias is not None:
        bias_ptrs = bias + exp_id * stride_bie + offs_bn * stride_bin
        bias_val = tl.load(bias_ptrs).to(accumulator.dtype)
        c += bias_val[None]

    c = c.to(C.dtype.element_ty)

    if reindex_c:
        offs_cm = sid
    else:
        offs_cm = offs_sid
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_bn[None, :]
    tl.store(c_ptrs, c, mask=mask_sid[:, None])


def fused_moe_blocked_fp8_kernel_launcher(
    A: torch.Tensor,
    A_scale: torch.Tensor,
    B: torch.Tensor,
    B_scale: torch.Tensor,
    C: torch.Tensor,
    sorted_idx: torch.Tensor,
    exp_start: torch.Tensor,
    exp_end: torch.Tensor,
    bias: torch.Tensor = None,
    top_k: int = 1,
    num_tokens: int = None,
    expert_offset: int = 0,
    reindex_a: bool = True,
    reindex_c: bool = True,
    block_m: int = 128,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
):
    """Fused moe kernel launcher."""

    if num_tokens is None:
        num_tokens = A.size(0)
    M_NP2 = triton.next_power_of_2(num_tokens)
    M_NP2 = max(64, M_NP2)
    E, N, K = B.shape

    assert A.dim() == 2
    assert A_scale.dim() == 2
    assert B.dim() == 3
    assert B_scale.dim() == 3

    assert K % A_scale.size(1) == 0
    assert K % B_scale.size(2) == 0
    assert N % B_scale.size(1) == 0

    group_ak = K // A_scale.size(1)
    group_bk = K // B_scale.size(2)
    group_bn = N // B_scale.size(1)

    A = A.flatten(0, -2)
    C = C.flatten(0, -2)
    enable_bias = bias is not None

    BLOCK_SIZE_K = group_bk
    GROUP_SIZE_M = 1
    grid = (triton.cdiv(M_NP2, block_m) * triton.cdiv(N, block_n), E)
    fused_moe_blocked_fp8_kernel[grid](
        A,
        A_scale,
        B,
        B_scale,
        bias,
        C,
        sorted_idx,
        exp_start,
        exp_end,
        N=N,
        K=K,
        group_ak=group_ak,
        group_bk=group_bk,
        group_bn=group_bn,
        stride_am=A.stride(0),
        stride_ak=A.stride(1),
        stride_asm=A_scale.stride(0),
        stride_ask=A_scale.stride(1),
        stride_be=B.stride(0),
        stride_bn=B.stride(1),
        stride_bk=B.stride(2),
        stride_bse=B_scale.stride(0),
        stride_bsn=B_scale.stride(1),
        stride_bsk=B_scale.stride(2),
        stride_cm=C.stride(0),
        stride_cn=C.stride(1),
        stride_bie=bias.stride(0) if enable_bias else 0,
        stride_bin=bias.stride(1) if enable_bias else 0,
        top_k=top_k,
        expert_offset=expert_offset,
        reindex_a=reindex_a,
        reindex_c=reindex_c,
        M_NP2=M_NP2,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@triton.jit
def fused_moe_blocked_fp8_compact_kernel(
    A,
    A_scale,
    B,
    B_scale,
    bias,
    C,
    RoutedWeights,
    SortedIdx,
    ExpEnd,
    BlockEnd,
    BlockExpertIds,
    BlockOffsets,
    N: tl.constexpr,
    K: tl.constexpr,
    group_ak: tl.constexpr,
    group_bk: tl.constexpr,
    group_bn: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_asm,
    stride_ask: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bie: tl.constexpr,
    stride_bin: tl.constexpr,
    stride_cm,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    top_k: tl.constexpr,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    reindex_a: tl.constexpr,
    reindex_c: tl.constexpr,
    TRANSPOSE_MMA: tl.constexpr,
    GROUP_SCALED_ACCUM: tl.constexpr,
    GRID_SWAP: tl.constexpr = False,
):
    """Compact routed-block MoE kernel for blocked FP8 weights."""
    if GRID_SWAP:
        pid_n = tl.program_id(0)
        block_id = tl.program_id(1)
    else:
        block_id = tl.program_id(0)
        pid_n = tl.program_id(1)
    total_blocks = tl.load(BlockEnd + num_local_experts - 1)
    if block_id >= total_blocks:
        return

    local_exp = tl.load(BlockExpertIds + block_id)
    actual_exp = local_exp + expert_offset
    block_sorted_start = tl.load(BlockOffsets + block_id)
    exp_end = tl.load(ExpEnd + actual_exp)

    offs_sid = block_sorted_start + tl.arange(0, BLOCK_SIZE_M)
    mask_sid = offs_sid < exp_end
    sid = tl.load(SortedIdx + offs_sid, mask=mask_sid, other=0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if reindex_a:
        offs_am = sid // top_k
    else:
        offs_am = offs_sid
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

    local_exp = local_exp.to(tl.int64)
    exp_off = stride_be * local_exp
    if TRANSPOSE_MMA:
        a_ptrs = A + (offs_k[:, None] * stride_ak + offs_am[None, :] * stride_am)
        b_ptrs = B + exp_off + (offs_bn[:, None] * stride_bn + offs_k[None, :] * stride_bk)
    else:
        a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B + exp_off + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    offs_bsn = pid_n * BLOCK_SIZE_N // group_bn
    as_ptrs = A_scale + offs_am * stride_asm
    bs_ptrs = B_scale + stride_bse * local_exp + offs_bsn * stride_bsn

    if TRANSPOSE_MMA:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    if not GROUP_SCALED_ACCUM:
        a_scale = tl.load(as_ptrs, mask=mask_sid, other=1.0)
        b_scale = tl.load(bs_ptrs)
        acc_scale0 = a_scale * b_scale

        k_start = BLOCK_SIZE_K
        offs_ksa = k_start // group_ak
        offs_ksb = k_start // group_bk
        a_scale = tl.load(as_ptrs + offs_ksa * stride_ask, mask=mask_sid & (k_start < K), other=1.0)
        b_scale = tl.load(bs_ptrs + offs_ksb * stride_bsk, mask=k_start < K, other=1.0)
        acc_scale1 = tl.maximum(a_scale * b_scale, 1e-12)
        acc_ratio = acc_scale0 / acc_scale1
        acc_scale = acc_scale1

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if GROUP_SCALED_ACCUM:
            k_start = k * BLOCK_SIZE_K
        else:
            k_start = (k + 2) * BLOCK_SIZE_K
        offs_ksa = k_start // group_ak
        offs_ksb = k_start // group_bk
        a_scale = tl.load(as_ptrs + offs_ksa * stride_ask, mask=mask_sid & (k_start < K), other=1.0)
        b_scale = tl.load(bs_ptrs + offs_ksb * stride_bsk, mask=k_start < K, other=1.0)

        if TRANSPOSE_MMA:
            a = tl.load(a_ptrs,
                        mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & mask_sid[None, :],
                        other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            if GROUP_SCALED_ACCUM:
                accumulator += tl.dot(b, a) * b_scale * a_scale[None, :]
            else:
                accumulator = tl.dot(b, a, acc=accumulator)
                accumulator *= acc_ratio[None, :]
        else:
            a = tl.load(a_ptrs,
                        mask=mask_sid[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                        other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
            if GROUP_SCALED_ACCUM:
                accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale
            else:
                accumulator = tl.dot(a, b, acc=accumulator)
                accumulator *= acc_ratio[:, None]

        if not GROUP_SCALED_ACCUM:
            new_acc_scale = tl.maximum(a_scale * b_scale, 1e-12)
            acc_ratio = acc_scale / new_acc_scale
            acc_scale = new_acc_scale

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if TRANSPOSE_MMA:
        accumulator = tl.trans(accumulator, (1, 0))
    if GROUP_SCALED_ACCUM:
        c = accumulator
    else:
        c = accumulator * (acc_ratio * acc_scale)[:, None]

    if bias is not None:
        bias_ptrs = bias + local_exp * stride_bie + offs_bn * stride_bin
        bias_val = tl.load(bias_ptrs).to(accumulator.dtype)
        c += bias_val[None]

    if RoutedWeights is not None:
        router_weight = tl.load(RoutedWeights + sid, mask=mask_sid, other=0)
        c *= router_weight[:, None]
    c = c.to(C.dtype.element_ty)

    if reindex_c:
        offs_cm = sid
    else:
        offs_cm = offs_sid
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_bn[None, :]
    tl.store(c_ptrs, c, mask=mask_sid[:, None])


def fused_moe_blocked_fp8_compact_kernel_launcher(
    A: torch.Tensor,
    A_scale: torch.Tensor,
    B: torch.Tensor,
    B_scale: torch.Tensor,
    C: torch.Tensor,
    sorted_idx: torch.Tensor,
    exp_end: torch.Tensor,
    block_end: torch.Tensor,
    block_expert_ids: torch.Tensor,
    block_offsets: torch.Tensor,
    bias: torch.Tensor = None,
    top_k: int = 1,
    expert_offset: int = 0,
    reindex_a: bool = True,
    reindex_c: bool = True,
    block_m: int = 128,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    transpose_mma: bool = False,
    *,
    group_scaled_accum: bool = False,
    routed_weights: torch.Tensor | None = None,
    grid_swap: bool = False,
):
    """Launch compact routed-block MoE kernel for blocked FP8 weights."""
    E, N, K = B.shape

    assert A.dim() == 2
    assert A_scale.dim() == 2
    assert B.dim() == 3
    assert B_scale.dim() == 3

    assert K % A_scale.size(1) == 0
    assert K % B_scale.size(2) == 0
    assert N % B_scale.size(1) == 0

    group_ak = K // A_scale.size(1)
    group_bk = K // B_scale.size(2)
    group_bn = N // B_scale.size(1)
    assert block_n <= group_bn and group_bn % block_n == 0
    assert not group_scaled_accum or group_ak == group_bk
    assert routed_weights is None or routed_weights.is_contiguous()

    A = A.flatten(0, -2)
    C = C.flatten(0, -2)
    enable_bias = bias is not None
    max_blocks = block_expert_ids.numel()

    grid = (triton.cdiv(N, block_n), max_blocks) if grid_swap else (max_blocks, triton.cdiv(N, block_n))
    fused_moe_blocked_fp8_compact_kernel[grid](
        A,
        A_scale,
        B,
        B_scale,
        bias,
        C,
        routed_weights,
        sorted_idx,
        exp_end,
        block_end,
        block_expert_ids,
        block_offsets,
        N=N,
        K=K,
        group_ak=group_ak,
        group_bk=group_bk,
        group_bn=group_bn,
        stride_am=A.stride(0),
        stride_ak=A.stride(1),
        stride_asm=A_scale.stride(0),
        stride_ask=A_scale.stride(1),
        stride_be=B.stride(0),
        stride_bn=B.stride(1),
        stride_bk=B.stride(2),
        stride_bse=B_scale.stride(0),
        stride_bsn=B_scale.stride(1),
        stride_bsk=B_scale.stride(2),
        stride_cm=C.stride(0),
        stride_cn=C.stride(1),
        stride_bie=bias.stride(0) if enable_bias else 0,
        stride_bin=bias.stride(1) if enable_bias else 0,
        top_k=top_k,
        expert_offset=expert_offset,
        num_local_experts=E,
        reindex_a=reindex_a,
        reindex_c=reindex_c,
        TRANSPOSE_MMA=transpose_mma,
        GROUP_SCALED_ACCUM=group_scaled_accum,
        GRID_SWAP=grid_swap,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=group_bk,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _blocked_fp8_block_m_from_avg_routes(num_routes: int, num_experts: int):
    """Choose a small-M tile from average routed tokens per expert."""
    avg_routes = triton.cdiv(num_routes, num_experts)
    if avg_routes <= 16:
        return 16
    if avg_routes <= 32:
        return 32
    return 64


def _blocked_fp8_prefill_down_block_m_from_avg_routes(num_routes: int, num_experts: int):
    """Choose origin down-projection tile for non-decode shapes."""
    avg_routes = triton.cdiv(num_routes, num_experts)
    if avg_routes <= 32:
        return 64
    return 128


def _origin_blocked_fp8_moe_configs(num_tokens: int, num_routes: int, num_experts: int, local_experts: int):
    """Choose origin per-expert blocked-FP8 MoE launch config."""
    default_config = dict(block_m=128, block_n=128, num_warps=4, num_stages=3)

    if num_tokens > 64:
        down_block_m = _blocked_fp8_prefill_down_block_m_from_avg_routes(num_routes, num_experts)
        down_config = dict(block_m=down_block_m, block_n=128, num_warps=4, num_stages=3)
        return default_config, down_config

    down_block_m = _blocked_fp8_block_m_from_avg_routes(num_routes, num_experts)
    gate_block_m = max(64, down_block_m)
    gate_config = dict(block_m=gate_block_m, block_n=128, num_warps=4, num_stages=3)
    down_config = dict(block_m=down_block_m, block_n=128, num_warps=4, num_stages=3)
    return gate_config, down_config


def _compact_blocked_fp8_moe_config(num_routes: int, num_experts: int):
    """Choose compact routed-blocked-FP8 MoE launch config."""
    avg_routes = triton.cdiv(num_routes, num_experts)
    block_m = 128 if avg_routes >= 64 else 64
    return dict(block_m=block_m, block_n=128, num_warps=4, num_stages=3)


def _compact_blocked_fp8_moe_both_config(num_routes: int, num_experts: int, gate_out_features: int):
    """Choose one compact config for both MoE projections."""
    avg_routes = triton.cdiv(num_routes, num_experts)
    # Lower TP degrees have wider local projections and favor the larger M tile.
    if gate_out_features > 512 or avg_routes > 16:
        block_m, block_n = 64, 128
    elif avg_routes > 8:
        block_m, block_n = 32, 128
    elif avg_routes == 3:
        block_m, block_n = 16, 128
    else:
        block_m, block_n = 16, 64
    return dict(block_m=block_m, block_n=block_n, num_warps=4, num_stages=3)


def _compact_blocked_fp8_moe_gate_config(compact_config: dict, input_features: int):
    """Use transposed MMA for measured small-M, long-K gate tiles."""
    if compact_config['block_m'] > 32 or input_features < 2048:
        return compact_config
    return dict(compact_config, block_n=128, transpose_mma=True)


def _blocked_fp8_moe_cta_estimates(num_tokens: int, num_routes: int, num_experts: int, local_experts: int,
                                   out_features: int):
    """Estimate origin and compact down-projection CTA counts."""
    _, origin_cfg = _origin_blocked_fp8_moe_configs(num_tokens, num_routes, num_experts, local_experts)
    compact_cfg = _compact_blocked_fp8_moe_config(num_routes, num_experts)

    m_np2 = triton.next_power_of_2(num_tokens)
    m_np2 = max(64, m_np2)
    origin_ctas = (local_experts * triton.cdiv(m_np2, origin_cfg['block_m']) *
                   triton.cdiv(out_features, origin_cfg['block_n']))

    avg_routes = triton.cdiv(num_routes, num_experts)
    compact_ctas = (local_experts * max(1, triton.cdiv(avg_routes, compact_cfg['block_m'])) *
                    triton.cdiv(out_features, compact_cfg['block_n']))
    return origin_ctas, compact_ctas


def _compact_blocked_fp8_moe_down_min_cta_ratio(local_experts: int, out_features: int):
    """Return compact/origin CTA saving required for down projection."""
    if local_experts < 256:
        return None
    if local_experts >= 512:
        return 4
    if out_features >= 4096:
        return 16
    return 32


def _supports_compact_blocked_fp8_moe(input: torch.Tensor, input_scale: torch.Tensor, w1: torch.Tensor,
                                      w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
                                      topk_ids: torch.Tensor, num_experts: int, expert_offset: int = 0):
    """Return whether this blocked-FP8 MoE call can use compact scheduling."""
    fp8_dtypes = (torch.float8_e4m3fn, )
    if hasattr(torch, 'float8_e5m2'):
        fp8_dtypes = fp8_dtypes + (torch.float8_e5m2, )

    if not input.is_cuda:
        return False
    if input.dtype not in fp8_dtypes:
        return False
    if w1.dtype != input.dtype or w2.dtype != input.dtype:
        return False
    if input_scale.dim() != 2 or w1_scale.dim() != 3 or w2_scale.dim() != 3:
        return False
    for weight, weight_scale in ((w1, w1_scale), (w2, w2_scale)):
        if weight.size(1) % weight_scale.size(1) != 0:
            return False
        group_bn = weight.size(1) // weight_scale.size(1)
        if 128 > group_bn or group_bn % 128 != 0:
            return False
    if topk_ids.dim() != 2 or topk_ids.numel() == 0:
        return False
    if topk_ids.size(1) > num_experts:
        return False
    if w1.size(0) != w2.size(0):
        return False
    if expert_offset < 0:
        return False
    if w1.size(0) > num_experts:
        return False
    if expert_offset + w1.size(0) > num_experts:
        return False
    if torch.cuda.get_device_capability(input.device)[0] < 9:
        return False
    return True


def _should_use_compact_blocked_fp8_moe_down_by_shape(num_tokens: int, num_routes: int, num_experts: int,
                                                      local_experts: int, out_features: int):
    """Return whether down projection has enough CTA waste for compact
    scheduling."""
    if num_tokens < 512:
        return False
    min_cta_ratio = _compact_blocked_fp8_moe_down_min_cta_ratio(local_experts, out_features)
    if min_cta_ratio is None:
        return False
    origin_ctas, compact_ctas = _blocked_fp8_moe_cta_estimates(num_tokens, num_routes, num_experts, local_experts,
                                                               out_features)
    return origin_ctas >= min_cta_ratio * compact_ctas


def _select_compact_blocked_fp8_moe_both_config(num_tokens: int, num_routes: int, num_experts: int,
                                                local_experts: int, gate_out_features: int, input_features: int):
    """Select compact scheduling in measured broad-routing feature regions."""
    avg_routes = triton.cdiv(num_routes, num_experts)
    if local_experts != num_experts or local_experts < 256:
        return None
    if (avg_routes == 1 and local_experts == 288
            and gate_out_features == 1024 and input_features == 4096):
        # Sparse routing at this width benefits from skipping inactive
        # experts while retaining the small-M reduction schedule.
        return dict(block_m=16, block_n=128, num_warps=4, num_stages=3)
    n_tiles = gate_out_features // 128
    k_blocks = input_features // 128
    if n_tiles >= 8:
        max_avg_routes = 64 if k_blocks <= 24 else 48
        use_compact = 2 <= avg_routes <= max_avg_routes
    elif n_tiles != 4:
        use_compact = False
    elif k_blocks <= 24:
        # The origin gate/up schedule switches from BM64 to BM128 above 64
        # tokens. A compact BM64 schedule avoids that cliff and remains robust
        # when routes are concentrated on a small expert subset.
        if num_tokens > 64 and 2 <= avg_routes <= 64:
            return dict(block_m=64, block_n=128, num_warps=4, num_stages=3)
        use_compact = False
    elif k_blocks == 32:
        # At E=512 the origin gate wins in the middle density band, while
        # compact gate/up wins again once the routed activation exceeds cache.
        use_compact = avg_routes <= 64 or 140 <= avg_routes <= 160
    elif k_blocks >= 48:
        use_compact = 2 <= avg_routes <= 48
    else:
        use_compact = False

    if not use_compact:
        return None
    return _compact_blocked_fp8_moe_both_config(num_routes, num_experts, gate_out_features)


def _should_use_compact_blocked_fp8_moe_down(input: torch.Tensor, input_scale: torch.Tensor, w1: torch.Tensor,
                                             w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
                                             topk_ids: torch.Tensor, num_experts: int, expert_offset: int = 0):
    """Return whether blocked-FP8 MoE down projection should use compact
    scheduling."""
    if w1.size(0) < 256:
        return False
    if not _supports_compact_blocked_fp8_moe(input, input_scale, w1, w1_scale, w2, w2_scale, topk_ids, num_experts,
                                             expert_offset):
        return False
    return _should_use_compact_blocked_fp8_moe_down_by_shape(input.size(0), topk_ids.numel(), num_experts, w1.size(0),
                                                             w2.size(1))


def fused_moe_blocked_fp8(input: torch.Tensor,
                          input_scale: torch.Tensor,
                          w1: torch.Tensor,
                          w1_scale: torch.Tensor,
                          w2: torch.Tensor,
                          w2_scale: torch.Tensor,
                          topk_weights: torch.Tensor,
                          topk_ids: torch.Tensor,
                          topk: int,
                          w1_bias: torch.Tensor = None,
                          w2_bias: torch.Tensor = None,
                          out_dtype: torch.dtype = torch.float16,
                          expert_offset: int = 0,
                          num_experts: int = None,
                          renormalize: bool = False,
                          act_func: Callable = None,
                          *,
                          output_scale: float = 1.0,
                          fp32_acc: bool = False,
                          act_scale_fmt: str | None = None,
                          ue8m0_min_scale: float | None = None) -> torch.Tensor:
    """Fused moe."""
    device = input.device
    M = input.size(0)
    E, N, _ = w1.shape
    if num_experts is None:
        num_experts = E
    full_exp = num_experts == E
    group_size = input.size(-1) // input_scale.size(-1)

    topk_weights = _renormalize(topk_weights, renormalize)
    gate_moe_cfg, down_moe_cfg = _origin_blocked_fp8_moe_configs(M, topk_ids.numel(), num_experts, E)
    supports_compact = _supports_compact_blocked_fp8_moe(input, input_scale, w1, w1_scale, w2, w2_scale, topk_ids,
                                                         num_experts, expert_offset)
    compact_moe_cfg = None
    if supports_compact:
        compact_moe_cfg = _select_compact_blocked_fp8_moe_both_config(M, topk_ids.numel(), num_experts, E,
                                                                      w1.size(1), w1.size(2))
    use_compact_both = compact_moe_cfg is not None
    use_compact_down = (not use_compact_both and supports_compact
                        and _should_use_compact_blocked_fp8_moe_down_by_shape(M, topk_ids.numel(), num_experts, E,
                                                                            w2.size(1)))
    if use_compact_down:
        compact_moe_cfg = _compact_blocked_fp8_moe_config(topk_ids.numel(), num_experts)

    if use_compact_both or use_compact_down:
        sorted_idx, exp_start, exp_end, block_end, block_expert_ids, block_offsets = _get_sorted_idx_blocks(
            topk_ids,
            num_experts,
            E,
            expert_offset,
            compact_moe_cfg['block_m'],
        )
    else:
        sorted_idx, exp_start, exp_end = _get_sorted_idx(topk_ids, num_experts)

    intermediate_cache1 = _make_intermediate((M, topk, N), dtype=out_dtype, device=device, zeros=not full_exp)
    # gate and up
    if use_compact_both:
        gate_compact_moe_cfg = _compact_blocked_fp8_moe_gate_config(compact_moe_cfg, w1.size(2))
        fused_moe_blocked_fp8_compact_kernel_launcher(
            input,
            input_scale,
            w1,
            w1_scale,
            intermediate_cache1,
            sorted_idx=sorted_idx,
            exp_end=exp_end,
            block_end=block_end,
            block_expert_ids=block_expert_ids,
            block_offsets=block_offsets,
            bias=w1_bias,
            top_k=topk,
            expert_offset=expert_offset,
            reindex_a=True,
            reindex_c=False,
            **gate_compact_moe_cfg,
        )
    else:
        fused_moe_blocked_fp8_kernel_launcher(
            input,
            input_scale,
            w1,
            w1_scale,
            intermediate_cache1,
            sorted_idx=sorted_idx,
            exp_start=exp_start,
            exp_end=exp_end,
            bias=w1_bias,
            top_k=topk,
            num_tokens=M,
            expert_offset=expert_offset,
            reindex_a=True,
            reindex_c=False,
            **gate_moe_cfg,
        )

    # activate
    intermediate_cache1 = intermediate_cache1.flatten(0, -2)
    if act_func is None:
        gate_cache = (silu_and_mul(intermediate_cache1, precise_silu=True)
                      if act_scale_fmt == 'ue8m0' else silu_and_mul(intermediate_cache1))
    else:
        gate_cache = act_func(intermediate_cache1)
    del intermediate_cache1
    gate_cache, gate_scale = quant_fp8(gate_cache,
                                       group_size,
                                       dtype=input.dtype,
                                       scale_fmt=act_scale_fmt,
                                       ue8m0_min_scale=ue8m0_min_scale)

    intermediate_cache2 = _make_intermediate((M, topk, w2.shape[1]), dtype=out_dtype, device=device, zeros=not full_exp)
    # down
    if use_compact_both or use_compact_down:
        fused_moe_blocked_fp8_compact_kernel_launcher(
            gate_cache,
            gate_scale,
            w2,
            w2_scale,
            intermediate_cache2,
            sorted_idx=sorted_idx,
            exp_end=exp_end,
            block_end=block_end,
            block_expert_ids=block_expert_ids,
            block_offsets=block_offsets,
            bias=w2_bias,
            top_k=1,
            expert_offset=expert_offset,
            reindex_a=False,
            reindex_c=True,
            **compact_moe_cfg,
        )
    else:
        fused_moe_blocked_fp8_kernel_launcher(
            gate_cache,
            gate_scale,
            w2,
            w2_scale,
            intermediate_cache2,
            sorted_idx=sorted_idx,
            exp_start=exp_start,
            exp_end=exp_end,
            bias=w2_bias,
            top_k=1,
            num_tokens=M,
            expert_offset=expert_offset,
            reindex_a=False,
            reindex_c=True,
            **down_moe_cfg,
        )

    ret = moe_reduce(intermediate_cache2, topk_weights,
                     fp32_acc=fp32_acc,
                     output_scale=output_scale)
    return ret


@triton.jit
def _silu_and_mul_quant_fp8_ue8m0_kernel(
    gateup_ptr,
    out_ptr,
    scale_ptr,
    M,
    K: tl.constexpr,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    stride_gum,
    stride_om,
    stride_sm,
    UE8M0_MIN_SCALE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    offs = tl.arange(0, K)
    rfp8_max = 1.0 / fp8_max
    gate = tl.load(gateup_ptr + row * stride_gum + offs).to(tl.float32)
    up = tl.load(gateup_ptr + row * stride_gum + K + offs)
    gate = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    act = (gate.to(gateup_ptr.dtype.element_ty) * up).to(gateup_ptr.dtype.element_ty).to(tl.float32)
    act_g = act.reshape(NUM_GROUPS, GROUP_SIZE)
    amax = tl.max(tl.abs(act_g), axis=1)
    raw_scale = tl.maximum(amax * rfp8_max, UE8M0_MIN_SCALE)
    scale = fast_round_scale(raw_scale, 1.0)
    rscale = 1.0 / scale
    q = tl.clamp(act_g * rscale[:, None], fp8_min, fp8_max).to(out_ptr.dtype.element_ty).reshape(K)
    tl.store(out_ptr + row * stride_om + offs, q)
    offs_s = tl.arange(0, NUM_GROUPS)
    tl.store(scale_ptr + row * stride_sm + offs_s, scale)


@triton.jit
def _silu_and_mul_quant_fp8_ue8m0_multirow_kernel(
    gateup_ptr,
    out_ptr,
    scale_ptr,
    M,
    K: tl.constexpr,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    stride_gum,
    stride_om,
    stride_sm,
    UE8M0_MIN_SCALE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rows = row0 + tl.arange(0, ROWS)
    rmask = rows < M
    offs = tl.arange(0, K)
    rfp8_max = 1.0 / fp8_max
    gate = tl.load(
        gateup_ptr + rows[:, None] * stride_gum + offs[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.float32)
    up = tl.load(
        gateup_ptr + rows[:, None] * stride_gum + K + offs[None, :],
        mask=rmask[:, None],
        other=0.0,
    )
    gate = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    act = (gate.to(gateup_ptr.dtype.element_ty) * up).to(gateup_ptr.dtype.element_ty).to(tl.float32)
    act_g = act.reshape(ROWS, NUM_GROUPS, GROUP_SIZE)
    amax = tl.max(tl.abs(act_g), axis=2)
    raw_scale = tl.maximum(amax * rfp8_max, UE8M0_MIN_SCALE)
    scale = fast_round_scale(raw_scale, 1.0)
    rscale = 1.0 / scale
    q = tl.clamp(act_g * rscale[:, :, None], fp8_min, fp8_max).to(out_ptr.dtype.element_ty).reshape(ROWS, K)
    tl.store(out_ptr + rows[:, None] * stride_om + offs[None, :], q, mask=rmask[:, None])
    offs_s = tl.arange(0, NUM_GROUPS)
    tl.store(scale_ptr + rows[:, None] * stride_sm + offs_s[None, :], scale, mask=rmask[:, None])


def silu_and_mul_quant_fp8_ue8m0(gate_up: torch.Tensor,
                                 dtype: torch.dtype = torch.float8_e4m3fn,
                                 ue8m0_min_scale: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused precise SiLU*mul + UE8M0 group FP8 quantization matching LMDeploy
    rounding."""
    M = gate_up.size(0)
    K = gate_up.size(1) // 2
    group_size = 128
    num_groups = K // group_size
    out = gate_up.new_empty((M, K), dtype=dtype)
    scales = gate_up.new_empty((M, num_groups), dtype=torch.float32)
    if M:
        finfo = torch.finfo(dtype)
        if M >= 4096:
            rows_per_cta = 4
            _silu_and_mul_quant_fp8_ue8m0_multirow_kernel[(triton.cdiv(M, rows_per_cta),)](
                gate_up,
                out,
                scales,
                M,
                K=K,
                fp8_min=finfo.min,
                fp8_max=finfo.max,
                stride_gum=gate_up.stride(0),
                stride_om=out.stride(0),
                stride_sm=scales.stride(0),
                UE8M0_MIN_SCALE=ue8m0_min_scale,
                GROUP_SIZE=group_size,
                NUM_GROUPS=num_groups,
                ROWS=rows_per_cta,
                num_warps=4,
            )
        else:
            _silu_and_mul_quant_fp8_ue8m0_kernel[(M,)](
                gate_up,
                out,
                scales,
                M,
                K=K,
                fp8_min=finfo.min,
                fp8_max=finfo.max,
                stride_gum=gate_up.stride(0),
                stride_om=out.stride(0),
                stride_sm=scales.stride(0),
                UE8M0_MIN_SCALE=ue8m0_min_scale,
                GROUP_SIZE=group_size,
                NUM_GROUPS=num_groups,
                num_warps=4,
            )
    return out, scales


@triton.jit
def _sum_bf16_moe_routes(rows, output, width: tl.constexpr, top_k: tl.constexpr, block_n: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * block_n + tl.arange(0, block_n)
    ptr = rows + token * top_k * width + cols
    total = tl.full((block_n,), 0, tl.float32)
    for slot in tl.static_range(top_k):
        total += tl.load(ptr + slot * width, cols < width, 0).to(tl.float32)
    tl.store(output + token * width + cols, total, cols < width)


def sum_bf16_moe_routes(rows: torch.Tensor):
    """Sum already weighted BF16 rows in router slot order."""
    tokens, top_k, width = rows.shape
    output = rows.new_empty((tokens, width))
    block_n = 256
    _sum_bf16_moe_routes[(tokens, triton.cdiv(width, block_n))](rows, output, width, top_k, block_n)
    return output


@triton.jit
def _sum_and_shared_moe_combine(rows, shared_ptr, gate_ptr, out_ptr, width: tl.constexpr, top_k: tl.constexpr,
                                gate_stride, block_n: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * block_n + tl.arange(0, block_n)
    mask = cols < width
    ptr = rows + token * top_k * width + cols
    total = tl.full((block_n,), 0, tl.float32)
    for slot in tl.static_range(top_k):
        total += tl.load(ptr + slot * width, mask, 0).to(tl.float32)
    routed = total.to(rows.dtype.element_ty).to(tl.float32)
    g = tl.sigmoid(tl.load(gate_ptr + token * gate_stride).to(tl.float32))
    s = tl.load(shared_ptr + token * width + cols, mask, 0).to(tl.float32)
    tl.store(out_ptr + token * width + cols, tl.fma(g, s, routed), mask)


def sum_and_shared_moe_combine(rows: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Sum weighted BF16 routes and combine with gated shared expert output in
    FP32."""
    tokens, top_k, width = rows.shape
    out = rows.new_empty((tokens, width), dtype=torch.float32)
    if tokens:
        block_n = 256
        _sum_and_shared_moe_combine[(tokens, triton.cdiv(width, block_n))](
            rows, shared, gate, out, width, top_k, gate.stride(0), block_n)
    return out


@triton.jit
def _quant_fp8_and_silu_mul_ue8m0_kernel(
    A_ptr,
    out_q_ptr,
    scale_ptr,
    gu_ptr,
    out_act_ptr,
    M,
    fp8_min,
    fp8_max,
    stride_am,
    stride_om,
    stride_sm,
    stride_gum,
    stride_actm,
    UE8M0_MIN_SCALE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_QG: tl.constexpr,
    N_AB: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    if m >= M:
        return
    offs = tl.arange(0, GROUP_SIZE)
    if blk < N_QG:
        col = blk * GROUP_SIZE + offs
        a = tl.load(A_ptr + m * stride_am + col).to(tl.float32)
        amax = tl.max(tl.abs(a), axis=0)
        raw_scale = tl.maximum(amax * (1.0 / fp8_max), UE8M0_MIN_SCALE)
        scale = fast_round_scale(raw_scale, 1.0)
        q = tl.clamp(a * (1.0 / scale), fp8_min, fp8_max).to(out_q_ptr.dtype.element_ty)
        tl.store(out_q_ptr + m * stride_om + col, q)
        tl.store(scale_ptr + m * stride_sm + blk, scale)
    else:
        col = (blk - N_QG) * GROUP_SIZE + offs
        gate = tl.load(gu_ptr + m * stride_gum + col).to(tl.float32)
        up = tl.load(gu_ptr + m * stride_gum + (N_AB * GROUP_SIZE) + col)
        gate = gate / (1.0 + tl.math.exp(-gate))
        tl.store(out_act_ptr + m * stride_actm + col, gate.to(up.dtype) * up)


def quant_fp8_and_silu_mul_ue8m0(hidden_states: torch.Tensor,
                                 shared_gate_up: torch.Tensor,
                                 dtype: torch.dtype = torch.float8_e4m3fn,
                                 ue8m0_min_scale: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused UE8M0 FP8 input quantization and shared-expert SiLU*mul."""
    M, K = hidden_states.shape
    act_k = shared_gate_up.shape[1] // 2
    group_size = 128
    n_qg = K // group_size
    n_ab = act_k // group_size
    out_q = torch.empty_like(hidden_states, dtype=dtype)
    scales = hidden_states.new_empty((M, n_qg), dtype=torch.float32)
    out_act = shared_gate_up.new_empty((M, act_k))
    if M:
        finfo = torch.finfo(dtype)
        _quant_fp8_and_silu_mul_ue8m0_kernel[(M, n_qg + n_ab)](
            hidden_states, out_q, scales, shared_gate_up, out_act, M,
            finfo.min, finfo.max,
            hidden_states.stride(0), out_q.stride(0), scales.stride(0),
            shared_gate_up.stride(0), out_act.stride(0),
            UE8M0_MIN_SCALE=ue8m0_min_scale, GROUP_SIZE=group_size, N_QG=n_qg, N_AB=n_ab,
            num_warps=2,
        )
    return out_q, scales, out_act


def fused_moe_blocked_fp8_ue8m0(hidden_states: torch.Tensor,
                              w13: torch.Tensor,
                              w13_scale: torch.Tensor,
                              w2: torch.Tensor,
                              w2_scale: torch.Tensor,
                              topk_weights: torch.Tensor,
                              topk_ids: torch.Tensor | None = None,
                              *,
                              return_routes: bool = False,
                              prequantized_a1: tuple[torch.Tensor, torch.Tensor] | None = None,
                              precomputed_routing: tuple[torch.Tensor, ...] | None = None):
    """TP1 Qwen4 FP8 experts with 128-wide groups and SM90 arithmetic."""
    tokens, width = hidden_states.shape
    if not tokens:
        return hidden_states.new_empty((0, topk_weights.shape[1], width) if return_routes else (0, width))
    experts, gate_width, _ = w13.shape
    top_k = topk_weights.shape[1]
    # Use the measured W @ A layout for the smaller tiles. A 16-row minimum
    # avoids the FP16 MMA lowering that Triton 3.7 uses for an eight-row tile.
    block_m = 64 if tokens > 768 else 32 if tokens > 384 else 16
    w13_block_n = 64 if tokens <= 64 else 128
    w2_block_n = 64 if tokens <= 64 else 128
    if 1 < tokens <= 16:
        w13_stages = 3
    elif 16 < tokens <= 64:
        w13_stages = 5
    elif tokens == 1 or block_m >= 32:
        w13_stages = 4
    else:
        w13_stages = 3
    w2_stages = 4 if tokens == 1 else 3
    w13_grid_swap = (1 < tokens <= 64) or (384 <= tokens <= 1024)
    w2_grid_swap = tokens > 768
    w13_config = dict(block_m=block_m, block_n=w13_block_n, num_stages=w13_stages, transpose_mma=block_m < 64)
    w2_config = dict(block_m=block_m, block_n=w2_block_n, num_stages=w2_stages, transpose_mma=block_m < 64)
    if precomputed_routing is not None:
        sorted_idx, exp_end, block_end, block_expert_ids, block_offsets = precomputed_routing
    else:
        sorted_idx, _, exp_end, block_end, block_expert_ids, block_offsets = _get_sorted_idx_blocks(
            topk_ids, experts, experts, 0, block_m)
    routing = dict(sorted_idx=sorted_idx, exp_end=exp_end, block_end=block_end, block_expert_ids=block_expert_ids,
                   block_offsets=block_offsets)
    quant = dict(group_size=128, dtype=w13.dtype, scale_fmt='ue8m0', ue8m0_min_scale=1e-10)

    if prequantized_a1 is not None:
        a1, a1_scale = prequantized_a1
    else:
        a1, a1_scale = quant_fp8(hidden_states, **quant)
    gate_up = hidden_states.new_empty((tokens * top_k, gate_width))
    fused_moe_blocked_fp8_compact_kernel_launcher(a1, a1_scale, w13, w13_scale, gate_up, **routing,
                                                 top_k=top_k, reindex_a=True, reindex_c=False,
                                                 group_scaled_accum=True, grid_swap=w13_grid_swap, **w13_config)
    if gate_width == 1024:
        a2, a2_scale = silu_and_mul_quant_fp8_ue8m0(gate_up, dtype=w13.dtype, ue8m0_min_scale=1e-10)
    else:
        activated = silu_and_mul(gate_up, precise_silu=True)
        a2, a2_scale = quant_fp8(activated, **quant)

    down = hidden_states.new_empty((tokens, top_k, width))
    fused_moe_blocked_fp8_compact_kernel_launcher(a2, a2_scale, w2, w2_scale, down, **routing,
                                                 reindex_a=False, reindex_c=True, group_scaled_accum=True,
                                                 routed_weights=topk_weights.contiguous(), grid_swap=w2_grid_swap,
                                                 **w2_config)
    if return_routes:
        return down
    return sum_bf16_moe_routes(down)
