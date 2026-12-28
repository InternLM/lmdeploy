# SPDX-License-Identifier: Apache-2.0
# Copyright (c) vLLM contributors.
# Copyright (c) DeepLink-org (migrated from dlinfer/vendor/maca/fused_moe.py).
# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA Fused MoE kernel supporting TP and EP sharding."""

from collections.abc import Callable
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .activation import silu_and_mul
from .utils import has_mcoplib


@triton.jit
def _fused_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    num_local_experts,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0 or off_experts >= num_local_experts:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_rem = K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(tl.float32)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _moe_align_block_size_pytorch(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-only PyTorch fallback for moe_align_block_size when mcoplib is
    absent (CUDAGraph-safe)."""
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    num_tokens = flat_ids.numel()
    max_num_tokens_padded = num_tokens + num_experts * (block_size - 1)
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    if num_tokens == 0 or num_experts <= 0:
        return (
            torch.full((max_num_tokens_padded, ), num_tokens, dtype=torch.int32, device=device),
            torch.full((max_num_m_blocks, ), -1, dtype=torch.int32, device=device),
            torch.zeros((1, ), dtype=torch.int32, device=device),
        )

    valid = (flat_ids >= 0) & (flat_ids < num_experts)
    safe_ids = torch.where(valid, flat_ids, torch.full_like(flat_ids, num_experts))
    counts_all = torch.zeros((num_experts + 1, ), dtype=torch.int32, device=device)
    counts_all.scatter_add_(0, safe_ids, torch.ones_like(safe_ids, dtype=torch.int32))
    counts = counts_all[:num_experts]

    blocks_per_expert = (counts + (block_size - 1)) // block_size
    padded_per_expert = blocks_per_expert * block_size
    cum_tokens = torch.cumsum(counts, dim=0, dtype=torch.int64) - counts.to(torch.int64)
    cum_padded = torch.cumsum(padded_per_expert, dim=0, dtype=torch.int64) - padded_per_expert.to(torch.int64)

    order = torch.argsort(safe_ids, stable=True)
    sorted_e = safe_ids[order]
    clamped_e = sorted_e.clamp_max(num_experts - 1)
    k_idx = torch.arange(num_tokens, device=device, dtype=torch.int64)
    dst_pos = cum_padded[clamped_e] + (k_idx - cum_tokens[clamped_e])
    dst_pos = torch.where(sorted_e < num_experts, dst_pos, torch.full_like(dst_pos, max_num_tokens_padded))

    sorted_buf = torch.full((max_num_tokens_padded + 1, ), num_tokens, dtype=torch.int32, device=device)
    sorted_buf.scatter_(0, dst_pos, order.to(torch.int32))
    sorted_ids = sorted_buf[:max_num_tokens_padded]

    cum_blocks_end = torch.cumsum(blocks_per_expert, dim=0, dtype=torch.int64)
    total_blocks = cum_blocks_end[-1]
    b_idx = torch.arange(max_num_m_blocks, device=device, dtype=torch.int64)
    e_for_blk = torch.searchsorted(cum_blocks_end, b_idx, right=True).to(torch.int32)
    expert_ids = torch.where(b_idx < total_blocks, e_for_blk, torch.full_like(e_for_blk, -1))
    num_tokens_post_pad = padded_per_expert.sum(dtype=torch.int64).reshape(1).to(torch.int32)
    return sorted_ids, expert_ids, num_tokens_post_pad


@lru_cache(maxsize=1)
def _mcoplib_align_has_expert_map() -> bool:
    schema = torch.ops._moe_C.moe_align_block_size._schemas.get('')
    if schema is None:
        return False
    return len(schema.arguments) >= 7


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align token-expert assignments to multiples of `block_size`."""
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    if not has_mcoplib():
        return _moe_align_block_size_pytorch(topk_ids_i32, block_size, num_experts)

    max_num_tokens_padded = topk_ids_i32.numel() + num_experts * (block_size - 1)
    sorted_ids = torch.full((max_num_tokens_padded, ), topk_ids_i32.numel(), dtype=torch.int32, device=topk_ids.device)
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.full((max_num_m_blocks, ), -1, dtype=torch.int32, device=topk_ids.device)
    num_tokens_post_pad = torch.empty((1, ), dtype=torch.int32, device=topk_ids.device)
    if _mcoplib_align_has_expert_map():
        torch.ops._moe_C.moe_align_block_size(
            topk_ids_i32,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            None,
        )
    else:
        torch.ops._moe_C.moe_align_block_size(
            topk_ids_i32,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad


def _get_default_moe_config(num_tokens: int, num_experts: int) -> dict[str, int]:
    if num_tokens <= num_experts:
        return {
            'BLOCK_SIZE_M': 16,
            'BLOCK_SIZE_N': 32,
            'BLOCK_SIZE_K': 64,
            'GROUP_SIZE_M': 1,
        }
    return {
        'BLOCK_SIZE_M': 64,
        'BLOCK_SIZE_N': 64,
        'BLOCK_SIZE_K': 32,
        'GROUP_SIZE_M': 8,
    }


def _invoke_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, int],
    compute_type: tl.dtype,
    num_local_experts: int,
) -> None:
    def grid(meta):
        return (
            triton.cdiv(sorted_token_ids.shape[0], meta['BLOCK_SIZE_M'])
            * triton.cdiv(B.shape[1], meta['BLOCK_SIZE_N']),
        )
    with torch.cuda.device(A.device):
        _fused_moe_kernel[grid](
            A,
            B,
            C,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            B.shape[1],
            B.shape[2],
            sorted_token_ids.shape[0],
            topk_ids.numel(),
            num_local_experts,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(1),
            C.stride(2),
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            num_warps=4,
            num_stages=1,
            **config,
        )


def fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    expert_offset: int = 0,
    num_experts: int | None = None,
    renormalize: bool = False,
    act_func: Callable | None = None,
    output_scale: float = 1.0,
    fp32_acc: bool = False,
) -> torch.Tensor:
    """Native MACA Fused MoE forward supporting TP and EP expert sharding."""
    if w1_bias is not None or w2_bias is not None:
        raise NotImplementedError('MACA fused_moe does not support expert biases yet.')

    hidden_states = hidden_states.contiguous()
    if not w1.is_contiguous():
        w1 = w1.contiguous()
    if not w2.is_contiguous():
        w2 = w2.contiguous()

    num_tokens, hidden_dim = hidden_states.shape
    local_e, n_gate_up, _ = w1.shape
    assert hidden_dim == w1.shape[2], f'Hidden size mismatch: {hidden_dim} vs {w1.shape[2]}'

    if num_tokens == 0:
        return torch.empty_like(hidden_states)

    topk_weights = topk_weights.reshape(num_tokens, topk).to(torch.float32).contiguous()
    topk_ids = topk_ids.reshape(num_tokens, topk)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if output_scale != 1.0:
        topk_weights = topk_weights * output_scale

    is_ep_slice = expert_offset != 0 or (num_experts is not None and num_experts != local_e)
    if is_ep_slice:
        shifted_ids = topk_ids.to(torch.int32) - expert_offset
        in_range = (shifted_ids >= 0) & (shifted_ids < local_e)
        align_ids = torch.where(in_range, shifted_ids, torch.full_like(shifted_ids, local_e))
        align_num_experts = local_e + 1
    else:
        align_ids = topk_ids.to(torch.int32)
        align_num_experts = local_e

    chunk_size = 64 * 1024
    m_chunk = min(num_tokens, chunk_size)
    config = _get_default_moe_config(m_chunk, local_e)

    c3_dtype = torch.float32 if fp32_acc else hidden_states.dtype
    intermediate_cache1 = torch.empty(
        (m_chunk, topk, n_gate_up), device=hidden_states.device, dtype=hidden_states.dtype
    )
    intermediate_cache2 = torch.empty(
        (m_chunk * topk, n_gate_up // 2), device=hidden_states.device, dtype=hidden_states.dtype
    )
    intermediate_cache3 = torch.empty(
        (m_chunk, topk, w2.shape[1]), device=hidden_states.device, dtype=c3_dtype
    )
    out_hidden_states = torch.empty_like(hidden_states)

    compute_type = tl.bfloat16 if hidden_states.dtype == torch.bfloat16 else tl.float16
    c3_compute_type = tl.float32 if fp32_acc else compute_type

    for begin in range(0, num_tokens, chunk_size):
        end = min(begin + chunk_size, num_tokens)
        curr_hidden = hidden_states[begin:end]
        curr_m = curr_hidden.size(0)
        if curr_m < m_chunk:
            c1 = intermediate_cache1[:curr_m]
            c2 = intermediate_cache2[:curr_m * topk]
            c3 = intermediate_cache3[:curr_m]
            curr_cfg = _get_default_moe_config(curr_m, local_e)
        else:
            c1 = intermediate_cache1
            c2 = intermediate_cache2
            c3 = intermediate_cache3
            curr_cfg = config

        curr_ids = align_ids[begin:end].contiguous()
        curr_weights = topk_weights[begin:end].contiguous()
        sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
            curr_ids, curr_cfg['BLOCK_SIZE_M'], align_num_experts
        )

        if is_ep_slice:
            c1.zero_()
            c3.zero_()

        _invoke_fused_moe_kernel(
            curr_hidden,
            w1,
            c1,
            curr_weights,
            curr_ids,
            sorted_ids,
            expert_ids,
            num_post_pad,
            mul_routed_weight=False,
            top_k=topk,
            config=curr_cfg,
            compute_type=compute_type,
            num_local_experts=local_e,
        )

        if act_func is None:
            silu_and_mul(c1.view(-1, n_gate_up), out=c2)
        else:
            c2.copy_(act_func(c1.view(-1, n_gate_up)))

        _invoke_fused_moe_kernel(
            c2,
            w2,
            c3,
            curr_weights,
            curr_ids,
            sorted_ids,
            expert_ids,
            num_post_pad,
            mul_routed_weight=True,
            top_k=1,
            config=curr_cfg,
            compute_type=c3_compute_type,
            num_local_experts=local_e,
        )

        if fp32_acc:
            out_hidden_states[begin:end].copy_(c3.sum(dim=1, dtype=torch.float32).to(out_hidden_states.dtype))
        elif has_mcoplib() and topk in (1, 2, 3, 4, 6, 8):
            torch.ops._moe_C.moe_sum(c3, out_hidden_states[begin:end])
        else:
            out_hidden_states[begin:end].copy_(c3.sum(dim=1, dtype=torch.float32).to(out_hidden_states.dtype))

    return out_hidden_states
