# Copyright (c) OpenMMLab. All rights reserved.

import torch

from ..blocked_gemm_fp8 import quant_fp8
from .v4_fp4 import fused_moe_v4_fp4_kernel_launcher
from .v4_swiglu_quant import v4_swiglu_and_quant_fp8


def m_grouped_fp8_fp4_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    *,
    recipe: tuple[int, int, int] = (1, 1, 32),
    disable_ue8m0_cast: bool = True,
    is_gate_up: bool = False,
):
    """Contiguous grouped GEMM: FP8 activations x FP4 weights.

    API-compatible with ``deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous``
    so that SM100 can swap the function body for the native DeepGEMM path.

    Args:
        a: (fp8_data [M, K], scale [M, K//gran_k]).
        b: (fp4_data [E, N, K//2], scale [E, N, K//32]).
        d: Output [M, N] bf16.
        grouped_layout: [M] int32, expert id per row (-1 = padding).
        recipe: (gran_mn_a, gran_mn_b, gran_k). Ignored on SM90.
        disable_ue8m0_cast: Ignored on SM90 (always uses e8m0fnu scale).
    """
    A, A_scale = a
    B, B_scale = b
    M = A.size(0)
    E = B.size(0)
    if M == 0 or E == 0:
        return

    # Build exp_start / exp_end from grouped_layout without host sync.
    # Input rows are already sorted by expert (after ep_scatter).
    expert_counts = torch.zeros(E, dtype=torch.int64, device=A.device)
    valid = (grouped_layout >= 0).to(torch.int64)
    safe_layout = grouped_layout.to(torch.int64).clamp_min(0)
    expert_counts.scatter_add_(0, safe_layout, valid)
    exp_end = expert_counts.cumsum(0)
    exp_start = exp_end - expert_counts

    # Tokens are contiguous per expert; sorted_idx is just arange.
    sorted_idx = torch.arange(M, device=A.device, dtype=torch.int64)

    fused_moe_v4_fp4_kernel_launcher(
        A,
        A_scale,
        B,
        B_scale,
        d,
        sorted_idx=sorted_idx,
        exp_start=exp_start,
        exp_end=exp_end,
        top_k=1,
        num_tokens=M,
        expert_offset=0,
        reindex_a=False,
        reindex_c=False,
        is_gate_up=is_gate_up,
    )


def m_grouped_fp8_fp4_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    *,
    recipe: tuple[int, int, int] = (1, 1, 32),
    disable_ue8m0_cast: bool = True,
    is_gate_up: bool = False,
):
    """Masked grouped GEMM: FP8 activations x FP4 weights.

    API-compatible with ``deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked``.

    Args:
        a: (fp8_data [E, max_m, K], scale [E, max_m, K//gran_k]).
        b: (fp4_data [E, N, K//2], scale [E, N, K//32]).
        d: Output [E, max_m, N] bf16.
        masked_m: [E] int, valid rows per expert.
        expected_m: Scheduling hint (max m per group).
        recipe: (gran_mn_a, gran_mn_b, gran_k). Ignored on SM90.
        disable_ue8m0_cast: Ignored on SM90.
    """
    A, A_scale = a
    B, B_scale = b
    E = B.size(0)
    max_m = A.size(1)
    if E == 0 or max_m == 0:
        return

    # Flatten 3D -> 2D for kernel.
    A = A.reshape(E * max_m, A.size(-1))
    A_scale = A_scale.reshape(E * max_m, A_scale.size(-1))
    d_flat = d.reshape(E * max_m, d.size(-1))

    # exp_start[e] = e * max_m, exp_end[e] = e * max_m + masked_m[e]
    exp_start = torch.arange(E, device=A.device, dtype=torch.int64) * max_m
    exp_end = exp_start + masked_m.to(torch.int64)

    sorted_idx = torch.arange(E * max_m, device=A.device, dtype=torch.int64)

    eff_m = max(1, min(int(expected_m), max_m))
    routing_topk = max(1, (eff_m * E) // max_m)
    fused_moe_v4_fp4_kernel_launcher(
        A,
        A_scale,
        B,
        B_scale,
        d_flat,
        sorted_idx=sorted_idx,
        exp_start=exp_start,
        exp_end=exp_end,
        top_k=1,
        num_tokens=max_m,
        expert_offset=0,
        reindex_a=False,
        reindex_c=False,
        routing_topk=routing_topk,
        is_gate_up=is_gate_up,
    )


def fused_moe_v4_fp4_ep_normal(
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    recv_tokens_per_expert: torch.Tensor | list[int] | None,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    num_local_experts: int,
    expert_offset: int = 0,
    swiglu_limit: float = 0.0,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
    m_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill EP: contiguous GEMM x2 on expert-contiguous tokens.

    Args:
        recv_x: [M, K] BF16 expert-contiguous tokens (either from ``ep_scatter``
            with ``m_indices`` or pre-permuted rows matching ``recv_tokens_per_expert``).
        recv_topk_idx: [recv_tokens, top_k] expert IDs (kept for API compatibility).
        recv_topk_weights: [recv_tokens, top_k] float32 (kept for API compatibility).
        recv_tokens_per_expert: [num_local_experts] token count per local expert
            (Tensor or list[int]), used when ``m_indices`` is not provided.
        w1/w1_scale: FP4 gate_up weights [num_local_experts, ...].
        w2/w2_scale: FP4 down weights [num_local_experts, ...].
        num_local_experts: Number of experts on this rank.
        expert_offset: First global expert ID on this rank.
        swiglu_limit: Clamp value for V4 SwiGLU.
        group_size: Quantization group size.
        out_dtype: Output dtype.
        m_indices: Optional [M] int32 expert id per row (e.g. from ``ep_scatter``).
    """
    del recv_topk_idx, recv_topk_weights, expert_offset
    M, K = recv_x.size()
    if M <= 0:
        return recv_x.new_empty(0, w2.size(1), dtype=out_dtype)

    N = w1.size(1)

    if m_indices is None:
        if recv_tokens_per_expert is None:
            return recv_x.new_empty(0, w2.size(1), dtype=out_dtype)
        if isinstance(recv_tokens_per_expert, torch.Tensor):
            counts = recv_tokens_per_expert.to(device=recv_x.device, dtype=torch.int64)
        else:
            counts = torch.tensor(recv_tokens_per_expert, device=recv_x.device, dtype=torch.int64)
        expert_ids = torch.arange(num_local_experts, device=recv_x.device, dtype=torch.int32)
        m_indices = torch.repeat_interleave(expert_ids, counts, output_size=M)

    # --- Quantize BF16 tokens to FP8 ---
    input_quant, input_scale = quant_fp8(recv_x, group_size, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')

    # --- Gate-up GEMM (contiguous) ---
    gateup_output = recv_x.new_empty((M, N), dtype=out_dtype)
    m_grouped_fp8_fp4_gemm_nt_contiguous(
        (input_quant, input_scale),
        (w1, w1_scale),
        gateup_output,
        m_indices,
        is_gate_up=True,
    )
    del input_quant, input_scale

    # --- SiLU+mul + requantize ---
    act_quant, act_scale = v4_swiglu_and_quant_fp8(
        gateup_output,
        swiglu_limit=swiglu_limit,
        group_size=group_size,
        dtype=torch.float8_e4m3fn,
    )
    del gateup_output

    # --- Down GEMM (contiguous) ---
    down_output = recv_x.new_empty((M, w2.size(1)), dtype=out_dtype)
    m_grouped_fp8_fp4_gemm_nt_contiguous(
        (act_quant, act_scale),
        (w2, w2_scale),
        down_output,
        m_indices,
    )
    del act_quant, act_scale

    return down_output


def fused_moe_v4_fp4_ep_low_latency(
    recv_hidden: tuple[torch.Tensor, torch.Tensor],
    masked_m: torch.Tensor,
    expected_m: int,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    swiglu_limit: float = 0.0,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode EP: masked GEMM x2, output BF16 for low_latency_combine.

    Takes the FP8 (data, scale) tuple from DeepEP low_latency_dispatch
    and runs two masked grouped GEMMs with V4 SwiGLU in between.

    Args:
        recv_hidden: (fp8_data [E, max_m, K], scale [E, max_m, K//128]).
        masked_m: [E] int, valid rows per expert.
        expected_m: Scheduling hint.
        w1/w1_scale: FP4 gate_up weights [E, ...].
        w2/w2_scale: FP4 down weights [E, ...].
        swiglu_limit: Clamp value for V4 SwiGLU.
        group_size: Quantization group size.
        out_dtype: Output dtype.

    Returns:
        [E, max_m, hidden_dim] bf16 tensor for low_latency_combine.
    """
    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DisposibleTensor

    A, A_scale = recv_hidden
    E, max_m = A.shape[:2]
    hidden_dim = w2.size(1)

    # --- Gate-up GEMM (masked) ---
    gateup_output = torch.empty((E, max_m, w1.size(1)), dtype=out_dtype, device=A.device)
    m_grouped_fp8_fp4_gemm_nt_masked(
        (DisposibleTensor.maybe_unwrap(A), DisposibleTensor.maybe_unwrap(A_scale)),
        (w1, w1_scale),
        gateup_output,
        masked_m,
        expected_m,
        is_gate_up=True,
    )
    DisposibleTensor.maybe_dispose(A)
    DisposibleTensor.maybe_dispose(A_scale)

    # --- SiLU+mul + requantize ---
    act_quant, act_scale = v4_swiglu_and_quant_fp8(
        gateup_output,
        swiglu_limit=swiglu_limit,
        group_size=group_size,
        dtype=torch.float8_e4m3fn,
    )
    del gateup_output

    # --- Down GEMM (masked) ---
    down_output = torch.empty((E, max_m, hidden_dim), dtype=out_dtype, device=A.device)
    m_grouped_fp8_fp4_gemm_nt_masked(
        (act_quant, act_scale),
        (w2, w2_scale),
        down_output,
        masked_m,
        expected_m,
    )
    return down_output
