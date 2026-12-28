# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton MoE router and clamped SwiGLU kernels for DeepSeek-V4.1."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .v41_router_cuda import (
    try_moe_align_block_size_cuda,
    try_v41_fused_gate_router_cuda,
    try_weighted_sum_cuda,
    warmup_v41_router_cuda,
)

# Public alias for single-kernel fused BF16->FP32 V41Gate GEMV + router (1 <= T <= 8).
try_v41_fused_gate_router = try_v41_fused_gate_router_cuda
__all__ = [
    'V41_ROUTER_MAX_EXPERTS',
    'V41_ROUTER_MAX_TOPK',
    'try_v41_fused_gate_router',
    'v41_dual_route_layouts',
    'v41_fused_router',
    'v41_moe_weighted_sum',
    'v41_route_layout',
    'v41_swiglu_clamp',
    'warmup_v41_router_cuda',
]

V41_ROUTER_MAX_EXPERTS = 512
V41_ROUTER_MAX_TOPK = 8


@triton.jit(do_not_specialize=['num_tokens', 'num_experts', 'layer_id', 'stride_l_t', 'stride_re_t', 'stride_re_l'])
def _v41_fused_router_kernel(
    logits_ptr,
    bias_ptr,
    bias_vl_ptr,
    img_mask_ptr,
    out_w_ptr,
    out_ids_ptr,
    out_re_ptr,
    stride_l_t,
    stride_l_e: tl.constexpr,
    stride_im_t,
    stride_w_t: tl.constexpr,
    stride_i_t: tl.constexpr,
    stride_re_t,
    stride_re_l,
    stride_re_k: tl.constexpr,
    num_tokens,
    num_experts,
    layer_id,
    routed_scaling_factor,
    eps,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    HAS_IMAGE_MASK: tl.constexpr,
    HAS_OUT_RE: tl.constexpr,
):
    """Single-pass FP32 ``sqrt(softplus(x))`` + bias top-k router per token."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts

    x = tl.load(logits_ptr + row * stride_l_t + offs_e * stride_l_e, mask=mask_e, other=0.0).to(tl.float32)
    # Numerically stable softplus (beta=1, threshold=20, matching torch.nn.functional.softplus).
    is_large = x > 20.0
    safe_x = tl.where(is_large, 0.0, x)
    sp = tl.where(is_large, x, libdevice.log1p(tl.exp(safe_x)))
    scores = tl.sqrt(sp)

    if HAS_IMAGE_MASK:
        is_img = tl.load(img_mask_ptr + row * stride_im_t).to(tl.int1)
        b_txt = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        b_vl = tl.load(bias_vl_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        bias = tl.where(is_img, b_vl, b_txt)
    else:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)

    biased = tl.where(mask_e, scores + bias, float('-inf'))

    offs_k = tl.arange(0, BLOCK_K)
    acc_w = tl.zeros((BLOCK_K, ), dtype=tl.float32)
    acc_i = tl.zeros((BLOCK_K, ), dtype=tl.int32)
    for k in tl.static_range(TOPK):
        best_i = tl.argmax(biased, axis=0, tie_break_left=True).to(tl.int32)
        best_w = tl.sum(tl.where(offs_e == best_i, scores, 0.0), axis=0)
        acc_w = tl.where(offs_k == k, best_w, acc_w)
        acc_i = tl.where(offs_k == k, best_i, acc_i)
        biased = tl.where(offs_e == best_i, float('-inf'), biased)

    if NORM_TOPK and TOPK > 1:
        denom = tl.sum(acc_w, axis=0) + eps
        acc_w = acc_w / denom
    acc_w = acc_w * routed_scaling_factor

    mask_k = offs_k < TOPK
    tl.store(out_w_ptr + row * stride_w_t + offs_k, acc_w, mask=mask_k)
    tl.store(out_ids_ptr + row * stride_i_t + offs_k, acc_i.to(out_ids_ptr.dtype.element_ty), mask=mask_k)
    if HAS_OUT_RE:
        tl.store(
            out_re_ptr + row * stride_re_t + layer_id * stride_re_l + offs_k * stride_re_k,
            acc_i.to(out_re_ptr.dtype.element_ty),
            mask=mask_k,
        )


def v41_fused_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 6,
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    out_routed_experts: torch.Tensor | None = None,
    layer_id: int = 0,
    ids_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sqrtsoftplus`` + bias top-k router replacing 10 PyTorch ops.

    Computes ``scores = sqrt(softplus(logits))`` in FP32, selects the ``topk``
    largest entries of ``scores + bias`` (using ``bias_vl`` where
    ``image_mask[t]`` is True), gathers the unbiased ``scores``, optionally
    normalizes by ``sum + eps``, multiplies by ``routed_scaling_factor``, and
    optionally records the logical expert IDs directly into
    ``out_routed_experts[:T, layer_id, :]``.

    Args:
        logits: ``[T, E]`` BF16 or FP32 router logits (``E <= 512``).
        bias: ``[E]`` FP32 text routing bias.
        topk: Number of experts selected per token (``1 <= topk <= 8``).
        routed_scaling_factor: Output weight multiplier (default ``1.5``).
        norm_topk_prob: Normalize selected weights when ``topk > 1``.
        eps: Denominator epsilon (default ``1e-20``).
        bias_vl: Optional ``[E]`` FP32 vision-language routing bias.
        image_mask: Optional ``[T]`` boolean mask selecting ``bias_vl``.
        out_routed_experts: Optional ``[T, n_layers, topk]`` (e.g. ``uint16``)
            buffer to populate in-place with logical expert IDs.
        layer_id: Layer index along dim 1 of ``out_routed_experts``.
        ids_dtype: Output dtype for ``topk_ids`` (default ``torch.int32`` to
            avoid an extra cast inside FlashInfer MoE; supports ``int64``).

    Returns:
        ``(topk_weights, topk_ids)`` with shapes ``[T, topk]``, dtypes
        ``float32`` and ``ids_dtype``.
    """
    if logits.dim() != 2:
        raise ValueError(f'v41_fused_router expects 2D logits [T, E], got {tuple(logits.shape)}.')
    if not logits.is_cuda:
        raise ValueError(f'v41_fused_router requires CUDA logits, got {logits.device}.')
    num_tokens, num_experts = logits.shape
    device = logits.device
    if not (1 <= num_experts <= V41_ROUTER_MAX_EXPERTS):
        raise ValueError(f'v41_fused_router supports 1 <= E <= {V41_ROUTER_MAX_EXPERTS}, got {num_experts}.')
    if not (1 <= topk <= V41_ROUTER_MAX_TOPK) or topk > num_experts:
        raise ValueError(f'v41_fused_router requires 1 <= topk <= min({V41_ROUTER_MAX_TOPK}, E={num_experts}), '
                         f'got {topk}.')
    if ids_dtype not in (torch.int32, torch.int64):
        raise ValueError(f'ids_dtype must be torch.int32 or torch.int64, got {ids_dtype}.')
    if bias.numel() < num_experts:
        raise ValueError(f'bias has {bias.numel()} elements, expected >= {num_experts}.')
    if bias.device != device:
        raise ValueError(f'bias device {bias.device} != logits device {device}.')
    if image_mask is not None and bias_vl is None:
        raise ValueError('bias_vl is required when image_mask is provided.')
    if bias_vl is not None:
        if bias_vl.numel() < num_experts:
            raise ValueError(f'bias_vl has {bias_vl.numel()} elements, expected >= {num_experts}.')
        if bias_vl.device != device:
            raise ValueError(f'bias_vl device {bias_vl.device} != logits device {device}.')
    if image_mask is not None:
        if image_mask.numel() < num_tokens:
            raise ValueError(f'image_mask has {image_mask.numel()} elements, expected >= {num_tokens}.')
        if image_mask.device != device:
            raise ValueError(f'image_mask device {image_mask.device} != logits device {device}.')

    has_out_re = out_routed_experts is not None
    if has_out_re:
        if out_routed_experts.ndim != 3:
            raise ValueError(f'out_routed_experts must be 3D [T, L, topk], got {tuple(out_routed_experts.shape)}.')
        if out_routed_experts.device != device:
            raise ValueError(f'out_routed_experts device {out_routed_experts.device} != logits device {device}.')
        if not (0 <= int(layer_id) < out_routed_experts.size(1)):
            raise ValueError(
                f'layer_id={layer_id} out of range for out_routed_experts with {out_routed_experts.size(1)} layers.'
            )
        if out_routed_experts.size(0) < num_tokens or out_routed_experts.size(2) < topk:
            raise ValueError(f'out_routed_experts shape {tuple(out_routed_experts.shape)} incompatible with '
                             f'T={num_tokens}, topk={topk}.')

    out_w = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    out_ids = torch.empty((num_tokens, topk), dtype=ids_dtype, device=device)
    if num_tokens == 0:
        return out_w, out_ids

    bias_1d = bias.reshape(-1)
    if not bias_1d.is_contiguous():
        bias_1d = bias_1d.contiguous()
    has_img = image_mask is not None
    if has_img:
        bias_vl_1d = bias_vl.reshape(-1)
        if not bias_vl_1d.is_contiguous():
            bias_vl_1d = bias_vl_1d.contiguous()
        img_mask_1d = image_mask.reshape(-1)
        stride_im_t = img_mask_1d.stride(0)
        b_vl_ptr = bias_vl_1d
    else:
        img_mask_1d = out_ids  # Never loaded when HAS_IMAGE_MASK=False.
        stride_im_t = 0
        b_vl_ptr = bias_1d

    if has_out_re:
        re_ptr = out_routed_experts
        stride_re_t = out_routed_experts.stride(0)
        stride_re_l = out_routed_experts.stride(1)
        stride_re_k = out_routed_experts.stride(2)
    else:
        re_ptr = out_ids  # Never written when HAS_OUT_RE=False.
        stride_re_t = 0
        stride_re_l = 0
        stride_re_k = 1

    block_e = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(topk)
    num_warps = 2 if block_e <= 128 else 4

    _v41_fused_router_kernel[(num_tokens, )](
        logits,
        bias_1d,
        b_vl_ptr,
        img_mask_1d,
        out_w,
        out_ids,
        re_ptr,
        logits.stride(0),
        logits.stride(1),
        stride_im_t,
        out_w.stride(0),
        out_ids.stride(0),
        stride_re_t,
        stride_re_l,
        stride_re_k,
        num_tokens,
        num_experts,
        int(layer_id),
        float(routed_scaling_factor),
        float(eps),
        BLOCK_E=block_e,
        TOPK=topk,
        BLOCK_K=block_k,
        NORM_TOPK=norm_topk_prob,
        HAS_IMAGE_MASK=has_img,
        HAS_OUT_RE=has_out_re,
        num_warps=num_warps,
    )
    return out_w, out_ids


@triton.jit(do_not_specialize=['num_rows', 'stride_x_r', 'stride_o_r'])
def _v41_swiglu_clamp_kernel(
    x_ptr,
    out_ptr,
    stride_x_r,
    stride_o_r,
    num_rows,
    hidden,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute ``silu(clamp(gate, max=limit)) * clamp(up, -limit, limit)``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < hidden
    base = x_ptr + row * stride_x_r
    gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    y = (gate * tl.sigmoid(gate)) * up
    tl.store(out_ptr + row * stride_o_r + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def v41_swiglu_clamp(gate_up: torch.Tensor, limit: float | None = 10.0) -> torch.Tensor:
    """Fused asymmetric clamped SwiGLU matching DeepSeek-V4/V4.1 shared
    experts.

    Args:
        gate_up: ``[..., 2 * I]`` BF16/FP16/FP32 concatenated ``[gate, up]``.
        limit: Asymmetric clamp threshold (``gate <= limit``,
            ``-limit <= up <= limit``). Disabled when ``None`` or ``<= 0``.

    Returns:
        ``[..., I]`` tensor with the same dtype as ``gate_up``.
    """
    if gate_up.size(-1) % 2 != 0:
        raise ValueError(f'v41_swiglu_clamp requires even last dim, got {gate_up.size(-1)}.')
    hidden = gate_up.size(-1) // 2
    out_shape = (*gate_up.shape[:-1], hidden)
    out = torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    if out.numel() == 0:
        return out

    x_2d = gate_up.reshape(-1, 2 * hidden)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    num_rows = x_2d.size(0)
    block_n = 256 if hidden <= 512 else 512
    grid = (num_rows, triton.cdiv(hidden, block_n))
    has_limit = limit is not None and limit > 0.0
    _v41_swiglu_clamp_kernel[grid](
        x_2d,
        out.view(num_rows, hidden),
        x_2d.stride(0),
        hidden,
        num_rows,
        hidden,
        float(limit) if has_limit else 0.0,
        HAS_LIMIT=has_limit,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


@triton.jit
def _v41_emit_route_layout(
    ordered,
    ranks,
    valid,
    expert,
    count,
    expert_axis,
    ids_ptr,
    blocks_ptr,
    length_ptr,
    N: tl.constexpr,
    E: tl.constexpr,
    ROUND_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Triton device helper emitting padded expert block tables for routing."""
    sizes = tl.cdiv(count, BLOCK)
    ends = tl.cumsum(sizes, 0)
    padded_begin = tl.gather(ends - sizes, expert, 0)
    slots = tl.arange(0, ROUND_N * BLOCK)
    block_slots = tl.arange(0, ROUND_N)
    tl.store(ids_ptr + slots, N, mask=slots < N * BLOCK)
    tl.store(blocks_ptr + block_slots, -1, mask=block_slots < N)
    tl.store(length_ptr, tl.sum(tl.where(expert_axis < E, sizes, 0), 0) * BLOCK)
    tl.debug_barrier()
    tl.store(ids_ptr + padded_begin * BLOCK + ranks, ordered, mask=valid)
    tl.store(blocks_ptr + padded_begin + ranks // BLOCK, expert, mask=valid & ((ranks % BLOCK) == 0))


@triton.jit
def _v41_dual_route_layouts_kernel(
    topk_ptr,
    ids_a_ptr,
    blocks_a_ptr,
    count_a_ptr,
    ids_b_ptr,
    blocks_b_ptr,
    count_b_ptr,
    N: tl.constexpr,
    E: tl.constexpr,
    ROUND_N: tl.constexpr,
    ROUND_E: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    DUAL: tl.constexpr,
):
    """Single-CTA Triton kernel emitting one or two block-aligned MoE
    layouts."""
    slot = tl.arange(0, ROUND_N)
    experts = tl.arange(0, ROUND_E)
    raw = tl.load(topk_ptr + slot, mask=slot < N, other=-1).to(tl.int32)
    valid = (raw >= 0) & (raw < E) & (slot < N)
    # Invalid/padded routes map to unused bin E so they sort after valid experts.
    normalized = tl.where(valid, raw, E)
    count = tl.where(experts < E, tl.histogram(normalized, ROUND_E), 0)
    keys = tl.sort(normalized * ROUND_N + slot, descending=False)
    ex = keys // ROUND_N
    chosen = keys % ROUND_N
    inside = ex < E
    prefix = tl.cumsum(count, 0) - count
    local_rank = slot - tl.gather(prefix, ex, 0)
    _v41_emit_route_layout(
        chosen, local_rank, inside, ex, count, experts,
        ids_a_ptr, blocks_a_ptr, count_a_ptr, N, E, ROUND_N, BLOCK_A,
    )
    if DUAL:
        _v41_emit_route_layout(
            chosen, local_rank, inside, ex, count, experts,
            ids_b_ptr, blocks_b_ptr, count_b_ptr, N, E, ROUND_N, BLOCK_B,
        )


def _route_layout_general_gpu(
    topk_flat: torch.Tensor,
    num_experts: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync general GPU fallback for ``n > 192`` or ``block_size >
    32``."""
    n = topk_flat.numel()
    device = topk_flat.device
    max_blocks = n + num_experts
    max_padded = max_blocks * block_size
    if n == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )

    valid = (topk_flat >= 0) & (topk_flat < num_experts)
    norm = torch.where(valid, topk_flat.to(torch.int64), torch.full_like(topk_flat, num_experts, dtype=torch.int64))
    counts = torch.zeros((num_experts + 1,), dtype=torch.int64, device=device)
    counts.scatter_add_(0, norm, torch.ones_like(norm))
    expert_counts = counts[:num_experts]

    # Stable sort by expert ID using composite key (expert * n + slot).
    slots = torch.arange(n, dtype=torch.int64, device=device)
    keys = norm * n + slots
    sorted_keys, _ = torch.sort(keys)
    sorted_ex = torch.div(sorted_keys, n, rounding_mode='floor')
    sorted_slots = sorted_keys - sorted_ex * n
    inside = sorted_ex < num_experts

    # Per-expert prefix of raw counts and padded block starts.
    raw_prefix = torch.zeros((num_experts + 1,), dtype=torch.int64, device=device)
    raw_prefix[1:num_experts + 1] = torch.cumsum(expert_counts, dim=0)
    raw_prefix = raw_prefix[:num_experts]

    blk_counts = torch.div(expert_counts + block_size - 1, block_size, rounding_mode='floor')
    blk_ends = torch.cumsum(blk_counts, dim=0)
    blk_starts = blk_ends - blk_counts
    total_padded = (blk_ends[-1:] * block_size).to(torch.int32)

    safe_ex = torch.where(inside, sorted_ex, torch.zeros_like(sorted_ex))
    local_rank = slots - raw_prefix[safe_ex]
    padded_pos = blk_starts[safe_ex] * block_size + local_rank
    blk_pos = blk_starts[safe_ex] + torch.div(local_rank, block_size, rounding_mode='floor')

    # Allocate exact upper-bound buffers (+1 trailing sentinel slot for masked scatters).
    max_blk = min(n, num_experts) + n // block_size
    max_padded = max_blk * block_size
    sorted_ids = torch.full((max_padded + 1,), n, dtype=torch.int32, device=device)
    expert_ids = torch.full((max_blk + 1,), -1, dtype=torch.int32, device=device)

    pad_sink = torch.full_like(padded_pos, max_padded)
    safe_padded_pos = torch.where(inside, padded_pos, pad_sink)
    dst_vals = torch.where(inside, sorted_slots.to(torch.int32), torch.full_like(sorted_slots, n, dtype=torch.int32))
    sorted_ids.scatter_(0, safe_padded_pos, dst_vals)

    blk_head = inside & ((local_rank % block_size) == 0)
    blk_sink = torch.full_like(blk_pos, max_blk)
    safe_blk_pos = torch.where(blk_head, blk_pos, blk_sink)
    blk_vals = torch.where(blk_head, sorted_ex.to(torch.int32), torch.full_like(sorted_ex, -1, dtype=torch.int32))
    expert_ids.scatter_(0, safe_blk_pos, blk_vals)
    return sorted_ids[:max_padded], expert_ids[:max_blk], total_padded


def v41_dual_route_layouts(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_a: int,
    block_b: int,
    *,
    deterministic: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute block-aligned indexed-MoE layouts for W13 (``block_a``) and W2
    (``block_b``).

    Slot order is stable for the single-CTA path (n <= 4096). For larger n,
    deterministic=True selects a composite (expert, slot) sort instead of atomic scatter.

    Dispatches across three zero-sync CUDA-graph-safe paths:
    1. Fused C++ CUDA block alignment (``try_moe_align_block_size_cuda``: 1-CTA
       for ``n <= 4096``, 3-kernel multi-CTA partitioned align for ``n > 4096``)
       for any positive ``block_a, block_b`` and ``num_experts <= 512``.
    2. Single-CTA Triton fallback for ``0 < n <= 192``, ``num_experts <= 512``,
       ``block_a, block_b in {8, 16, 32}``.
    3. General zero-sync PyTorch GPU fallback if the CUDA extension is
       unavailable or ``num_experts > 512``.
    """
    if not topk_ids.is_cuda:
        raise ValueError(f'v41_dual_route_layouts requires CUDA topk_ids, got {topk_ids.device}.')
    flat = topk_ids.reshape(-1)
    if flat.dtype != torch.int32 or not flat.is_contiguous():
        flat = flat.to(torch.int32).contiguous()
    n = flat.numel()
    if n == 0:
        empty_i = torch.empty((0,), dtype=torch.int32, device=flat.device)
        zero_c = torch.zeros((1,), dtype=torch.int32, device=flat.device)
        return (empty_i, empty_i, zero_c), (empty_i, empty_i, zero_c)

    dual = block_a != block_b
    cuda_res = (None if deterministic and n > 4096 else
                try_moe_align_block_size_cuda(flat, num_experts, block_a, block_b))
    if cuda_res is not None:
        return cuda_res

    if (
        n <= 192
        and num_experts <= 512
        and block_a in (8, 16, 32)
        and block_b in (8, 16, 32)
    ):
        def _alloc(blk: int):
            return (
                torch.empty((n * blk,), device=flat.device, dtype=torch.int32),
                torch.empty((n,), device=flat.device, dtype=torch.int32),
                torch.empty((1,), device=flat.device, dtype=torch.int32),
            )

        a = _alloc(block_a)
        b = _alloc(block_b) if dual else a
        _v41_dual_route_layouts_kernel[(1,)](
            flat,
            *a,
            *b,
            N=n,
            E=num_experts,
            ROUND_N=triton.next_power_of_2(n),
            ROUND_E=triton.next_power_of_2(num_experts + 1),
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            DUAL=dual,
            num_warps=4,
        )
        return a, b

    a = _route_layout_general_gpu(flat, num_experts, block_a)
    b = _route_layout_general_gpu(flat, num_experts, block_b) if dual else a
    return a, b


def v41_route_layout(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    *,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a single block-aligned indexed-MoE layout ``(sorted_ids,
    expert_ids, num_tokens_padded)``."""
    a, _ = v41_dual_route_layouts(topk_ids, num_experts, block_size, block_size, deterministic=deterministic)
    return a


@triton.jit(do_not_specialize=[
    'num_tokens', 'hidden', 'num_experts', 'stride_x_t', 'stride_x_k', 'stride_sh_t', 'stride_o_t',
])
def _v41_moe_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    ids_ptr,
    shared_ptr,
    out_ptr,
    stride_x_t,
    stride_x_k,
    stride_w_t: tl.constexpr,
    stride_i_t: tl.constexpr,
    stride_sh_t,
    stride_o_t,
    num_tokens,
    hidden,
    num_experts,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Fused FP32 weighted sum over ``TOPK`` expert outputs (+ optional
    ``shared_out``)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return
    offs_h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        eid = tl.load(ids_ptr + row * stride_i_t + k).to(tl.int32)
        valid = (eid >= 0) & (eid < num_experts)
        weight = tl.load(w_ptr + row * stride_w_t + k, mask=valid, other=0.0).to(tl.float32)
        val = tl.load(x_ptr + row * stride_x_t + k * stride_x_k + offs_h, mask=mask_h & valid, other=0.0).to(tl.float32)
        acc += val * weight
    if HAS_SHARED:
        acc += tl.load(shared_ptr + row * stride_sh_t + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_o_t + offs_h, acc.to(out_ptr.dtype.element_ty), mask=mask_h)


def v41_moe_weighted_sum(
    expert_outputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    out: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``[T, top_k, H]`` expert outputs with ``topk_weights [T, top_k]``
    (+ optional ``shared_out [T, H]``)."""
    num_tokens, topk, hidden = expert_outputs.shape
    if out is None:
        out = torch.empty((num_tokens, hidden), dtype=expert_outputs.dtype, device=expert_outputs.device)
    has_shared = shared_out is not None
    if has_shared:
        if shared_out.shape != (num_tokens, hidden):
            raise ValueError(
                f'shared_out shape {tuple(shared_out.shape)} != expected {(num_tokens, hidden)}.'
            )
        if shared_out.device != expert_outputs.device:
            raise ValueError(
                f'shared_out device {shared_out.device} != expert_outputs device {expert_outputs.device}.'
            )
    if num_tokens == 0:
        return out
    x = expert_outputs if expert_outputs.stride(-1) == 1 else expert_outputs.contiguous()
    w = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    if has_shared:
        sh = shared_out if shared_out.stride(-1) == 1 else shared_out.contiguous()
        stride_sh_t = sh.stride(0)
    else:
        sh = out  # Never loaded when HAS_SHARED=False.
        stride_sh_t = 0
    if try_weighted_sum_cuda(x, w, ids, shared_out, out, num_experts):
        return out
    block_h = 256 if hidden <= 1024 else 512
    grid = (num_tokens, triton.cdiv(hidden, block_h))
    _v41_moe_weighted_sum_kernel[grid](
        x,
        w,
        ids,
        sh,
        out,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        ids.stride(0),
        stride_sh_t,
        out.stride(0),
        num_tokens,
        hidden,
        int(num_experts),
        TOPK=topk,
        BLOCK_H=block_h,
        HAS_SHARED=has_shared,
        num_warps=4,
    )
    return out
