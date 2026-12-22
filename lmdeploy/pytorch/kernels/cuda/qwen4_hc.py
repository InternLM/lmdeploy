# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 HC kernels adapted from vLLM's qwen4_exp/nvidia/ops/hc.py.

Source: https://github.com/vllm-project/vllm/blob/f5a4f7dd22f8dffb19d42c4c47365b21b886e2b0/vllm/models/qwen4_exp/nvidia/ops/hc.py
"""

from functools import cache
from importlib.metadata import version as package_version
from importlib.util import find_spec

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version


@triton.jit
def _grouped_gemma_rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride_x, HIDDEN: tl.constexpr, HC: tl.constexpr,
                                  EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    features = tl.arange(0, BLOCK_SIZE)
    offsets = stream * HIDDEN + features
    mask = features < HIDDEN

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offsets, mask, other=0.0).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(x * x) / HIDDEN + EPS)
    y = x * inverse_rms
    y += y * w  # Gemma's (1 + w) affine, expressed as an FMA.
    tl.store(y_ptr + row * (HC * HIDDEN) + offsets, y, mask)


@triton.jit
def _gemma_rmsnorm_sm90(x, weight, EPS: tl.constexpr, TILED: tl.constexpr):
    squares = x * x
    # Reduce consecutive pairs before the cross-lane sum. A flat reduction
    # gives the compiler latitude to contract the local squares into an FMA chain.
    lo, hi = tl.split(tl.reshape(squares, (1024, 2)))
    lo, hi = tl.split(tl.reshape(lo + hi, (512, 2)))
    lo, hi = tl.split(tl.reshape(lo + hi, (256, 2)))
    if TILED:
        tiles = tl.reshape(lo + hi, (4, 64))
        total = tl.sum(tl.sum(tiles, axis=1), axis=0)
    else:
        lo, hi = tl.split(tl.trans(tl.reshape(lo + hi, (2, 128))))
        total = tl.sum(lo + hi, axis=0)
    normalized = x * tl.rsqrt(total / 2048 + EPS)
    return tl.fma(normalized, weight, normalized)


@triton.jit
def _grouped_gemma_rmsnorm_sm90(x_ptr, w_ptr, y_ptr, EPS: tl.constexpr, TILED: tl.constexpr):
    stream_row = tl.program_id(0).to(tl.int64)
    feature = tl.arange(0, 2048)
    offset = stream_row * 2048 + feature
    x = tl.load(x_ptr + offset).to(tl.float32)
    weight = tl.load(w_ptr + (stream_row % 4) * 2048 + feature).to(tl.float32)
    tl.store(y_ptr + offset, _gemma_rmsnorm_sm90(x, weight, EPS, TILED))


def grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, hc_count: int,
                          *, tiled: bool | None = None) -> torch.Tensor:
    """Normalize each stream using its checkpoint affine, then store in the
    input dtype."""
    width = x.size(-1)
    hidden = width // hc_count
    rows = x.reshape(-1, width)
    out = x.new_empty(x.shape)
    grid = (rows.size(0) * hc_count, )
    if tiled is not None and (hc_count, hidden) == (4, 2048) and x.is_contiguous():
        _grouped_gemma_rmsnorm_sm90[grid](rows, weight, out, eps, tiled, num_warps=4)
    else:
        _grouped_gemma_rmsnorm_kernel[grid](
            rows, weight, out, rows.stride(0), hidden, hc_count, eps, triton.next_power_of_2(hidden))
    return out


@triton.jit
def _hc_silu_kernel(x_ptr, y_ptr, stride_x, RANK: tl.constexpr, HC: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < RANK
    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32) / HC
    tl.store(y_ptr + row * RANK + offsets, x * tl.sigmoid(x), mask)


def hc_silu(x: torch.Tensor, hc_count: int, dtype: torch.dtype) -> torch.Tensor:
    """Scale the down projection and apply SiLU in FP32."""
    rank = x.size(-1)
    rows = x.reshape(-1, rank)
    out = x.new_empty(x.shape, dtype=dtype)
    _hc_silu_kernel[(rows.size(0), )](rows, out, rows.stride(0), rank, hc_count, triton.next_power_of_2(rank))
    return out


@triton.jit
def _hc_gate_mix_kernel(x_ptr, gate_ptr, out_ptr, stride_x, stride_gate, HIDDEN: tl.constexpr, HC: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    features = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = features < HIDDEN

    # Keep one stream live at a time and accumulate the gated mean in FP32.
    acc = tl.zeros((BLOCK_SIZE, ), tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HIDDEN + features
        gate = tl.load(gate_ptr + row * stride_gate + offsets, mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(gate) * x
    tl.store(out_ptr + row * HIDDEN + features, acc / HC, mask)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Reduce normalized streams using the sigmoid of the up projection."""
    width = x.size(-1)
    hidden = width // hc_count
    rows = x.reshape(-1, width)
    gate_rows = gate.reshape(-1, width)
    out = x.new_empty((*x.shape[:-1], hidden))
    block_size = 1024 if rows.size(0) >= 1024 and hidden % 1024 == 0 else 512
    _hc_gate_mix_kernel[(rows.size(0), triton.cdiv(hidden, block_size))](
        rows, gate_rows, out, rows.stride(0), gate_rows.stride(0), hidden, hc_count, block_size)
    return out


@cache
def has_sm90_hc_cute(device: torch.device) -> bool:
    """Check for the CuTe DSL 4.8 runtime and TVM FFI used by SM90 HC."""
    if torch.version.cuda is None or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    try:
        cutlass_version = Version(package_version('nvidia-cutlass-dsl'))
        if not (Version('4.8.0') <= cutlass_version < Version('4.9.0') and find_spec('tvm_ffi') is not None):
            return False
        try:
            import cutlass.cute  # noqa: F401
        except RuntimeError as error:
            # CuTe raises RuntimeError when the matching CUDA runtime .so is missing.
            if 'install is incomplete' not in str(error):
                raise
            from lmdeploy.utils import get_logger
            get_logger('lmdeploy').warning('CuTe DSL runtime unavailable for Qwen4 HC: %s', error)
            return False
    except (ImportError, InvalidVersion, OSError):
        return False
    return True


@cache
def _get_hc_up_gate_mix_small_m(device: torch.device):
    if has_sm90_hc_cute(device):
        try:
            from .qwen4_hc_small_m import build_hc_up_gate_mix_small_m
        except (ImportError, OSError):
            return None
        except RuntimeError as error:
            if 'install is incomplete' not in str(error):
                raise
            from lmdeploy.utils import get_logger
            get_logger('lmdeploy').warning('CuTe DSL runtime unavailable for Qwen4 HC: %s', error)
            return None
        return build_hc_up_gate_mix_small_m(device)
    return None


def try_hc_up_gate_mix_small_m(low: torch.Tensor, xn: torch.Tensor, weight: torch.Tensor,
                              hc_count: int) -> torch.Tensor | None:
    """Use the native Hopper schedule for the Qwen4-35B-A3B decode geometry."""
    if (hc_count == 4 and low.size(-1) == 256 and 0 < low.numel() <= 64 * 256
            and low.numel() != 17 * 256
            and xn.size(-1) == 8192 and low.shape[:-1] == xn.shape[:-1] and weight.shape == (8192, 256)
            and low.dtype == xn.dtype == weight.dtype == torch.bfloat16
            and low.is_cuda and low.device == xn.device == weight.device
            and low.stride(-1) == 1 and xn.is_contiguous() and weight.is_contiguous()
            and low.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0):
        try:
            low_2d = low.view(-1, 256)
        except RuntimeError:
            return None
        if low_2d.stride(0) % 8 != 0:
            return None
        kernel = _get_hc_up_gate_mix_small_m(low.device)
        if kernel is not None:
            return kernel(low, xn, weight)
    return None


@triton.jit
def _hc_combine_kernel(res_ptr, block_ptr, inj_ptr, out_ptr, stride_res, stride_block, stride_inj, HIDDEN: tl.constexpr,
                       HC: tl.constexpr, HC_PAD: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    features = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    feature_mask = features < HIDDEN
    streams = tl.arange(0, HC_PAD)
    stream_mask = streams < HC
    offsets = streams[:, None] * HIDDEN + features[None, :]
    mask = stream_mask[:, None] & feature_mask[None, :]

    injection = tl.load(inj_ptr + row * stride_inj + streams, stream_mask, other=0.0).to(tl.float32)
    block = tl.load(block_ptr + row * stride_block + features, feature_mask, other=0.0).to(tl.float32)
    residual = tl.load(res_ptr + row * stride_res + offsets, mask, other=0.0).to(tl.float32)
    gate = 2.0 * tl.sigmoid(injection / HC)
    out = tl.fma(block[None, :], gate[:, None], residual)
    tl.store(out_ptr + row * (HC * HIDDEN) + offsets, out, mask)


def hc_combine(residual: torch.Tensor, block: torch.Tensor, injection: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Add one block result to each original stream, with its own injection
    gate."""
    width = residual.size(-1)
    hidden = width // hc_count
    rows = residual.reshape(-1, width)
    block_rows = block.reshape(-1, hidden)
    injection_rows = injection.reshape(-1, hc_count)
    out = residual.new_empty(residual.shape)
    block_size = 512
    _hc_combine_kernel[(rows.size(0), triton.cdiv(hidden, block_size))](
        rows, block_rows, injection_rows, out, rows.stride(0), block_rows.stride(0), injection_rows.stride(0),
        hidden, hc_count, triton.next_power_of_2(hc_count), block_size)
    return out


@triton.jit
def _hc_combine_norm_sm90(Residual, Block, Injection, Weight, Out, Normalized, BLOCK_STRIDE: tl.constexpr,
                         INJ_STRIDE: tl.constexpr, EPS: tl.constexpr):
    stream_row = tl.program_id(0).to(tl.int64)
    row, stream = stream_row // 4, stream_row % 4
    feature = tl.arange(0, 2048)
    offset = stream_row * 2048 + feature
    block = tl.load(Block + row * BLOCK_STRIDE + feature).to(tl.float32)
    residual = tl.load(Residual + offset).to(tl.float32)
    injection = tl.load(Injection + row * INJ_STRIDE + stream).to(tl.float32)
    weight = tl.load(Weight + stream * 2048 + feature).to(tl.float32)
    gate = 2.0 * tl.sigmoid(injection / 4)
    # Normalize the rounded residual, as if the two operators ran separately.
    updated = tl.fma(block, gate, residual).to(tl.bfloat16)
    tl.store(Out + offset, updated)
    tl.store(Normalized + offset, _gemma_rmsnorm_sm90(updated.to(tl.float32), weight, EPS, True))


def _try_hc_combine_norm_sm90(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Launch compatible strided tensors in an SM90 inference device
    context."""
    leading_shape = residual.shape[:-1]
    if (residual.ndim == 0 or residual.size(-1) != 8192 or block.shape != (*leading_shape, 2048)
            or injection.shape != (*leading_shape, 4) or weight.shape != (8192, )
            or residual.dtype != torch.bfloat16 or injection.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16 or block.dtype not in (torch.bfloat16, torch.float32)
            or not (residual.device == block.device == injection.device == weight.device)
            or not residual.is_contiguous() or not block.is_contiguous() or not weight.is_contiguous()
            or injection.stride(-1) != 1):
        return None

    if injection.ndim == 1:
        stride_inj = 4
    elif injection.ndim == 2 or (injection.ndim == 3 and injection.size(0) == 1):
        stride_inj = injection.stride(-2)
    else:
        # A single row stride must describe the flattened leading axes. A
        # view checks this without materializing a copy of the injection.
        try:
            stride_inj = injection.view(-1, 4).stride(0)
        except RuntimeError:
            return None

    out = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    programs = residual.numel() // 2048
    if programs:
        _hc_combine_norm_sm90[(programs, )](
            residual, block, injection, weight, out, normalized, 2048, stride_inj, eps, num_warps=4)
    return out, normalized


def hc_combine_norm_sm90(residual: torch.Tensor, block: torch.Tensor, injection: torch.Tensor,
                        weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Update four residual streams and apply the successor's tiled RMSNorm.

    Residual and block are contiguous with matching leading axes and last dimensions of 8192 and 2048. Injection has the
    same leading axes and four logits at unit inner stride. Padding between rows is allowed when the flattened rows have
    one stride. The contiguous norm weight has shape (8192,). Residual, injection and weight are BF16 and block is BF16
    or FP32. All operands are on the current SM90 CUDA device.

    Both outputs are fresh contiguous BF16 tensors shaped like residual. Empty batches return empty outputs. Invalid
    inputs raise ValueError before launch.
    """
    from .utils import get_device_props

    tensors = (residual, block, injection, weight)
    if any(not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_nested or t.is_neg() for t in tensors):
        raise ValueError('HC combine and norm requires strided tensors without nested or lazy negative views.')
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise ValueError('HC combine and norm requires inference inputs without autograd.')
    if (not residual.is_cuda or torch.version.cuda is None or residual.device.index != torch.cuda.current_device()
            or get_device_props(residual.device)['compute_capability'] != (9, 0)):
        raise ValueError('HC combine and norm requires the current SM90 CUDA device.')
    output = _try_hc_combine_norm_sm90(residual, block, injection, weight, eps)
    if output is None:
        raise ValueError('HC combine and norm requires contiguous BF16 residual [..., 8192], contiguous BF16/FP32 '
                         'block [..., 2048], BF16 injection [..., 4] with unit inner and uniform row stride, and '
                         'contiguous BF16 weight [8192] with matching leading axes and device.')
    return output


@triton.jit
def _shared_moe_combine(routed_ptr, shared_ptr, gate_ptr, out_ptr, WIDTH: tl.constexpr,
                        GATE_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    feature = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * WIDTH + feature
    gate = tl.sigmoid(tl.load(gate_ptr + row * GATE_STRIDE).to(tl.float32))
    shared = tl.load(shared_ptr + offset, feature < WIDTH, 0).to(tl.float32)
    routed = tl.load(routed_ptr + offset, feature < WIDTH, 0).to(tl.float32)
    tl.store(out_ptr + offset, tl.fma(gate, shared, routed), feature < WIDTH)


def hc_shared_moe_combine(routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Keep the sigmoid and shared/routed sum in FP32 for the residual
    update."""
    rows, width = routed.shape
    out = routed.new_empty((rows, width), dtype=torch.float32)
    _shared_moe_combine[(rows, triton.cdiv(width, 512))](routed, shared, gate, out, width, gate.stride(0), 512)
    return out


@triton.jit
def _moe_hc_combine_sm90(
    Residual,
    Down,
    Shared,
    Gate,
    Injection,
    Out,
    INJ_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    TOP_K: tl.constexpr,
):
    stream_row = tl.program_id(0).to(tl.int64)
    row, stream = stream_row // 4, stream_row % 4
    feature = tl.arange(0, 2048)
    offset = stream_row * 2048 + feature

    d_ptr = Down + row * TOP_K * 2048 + feature
    total = tl.full((2048, ), 0.0, tl.float32)
    for slot in tl.static_range(TOP_K):
        total += tl.load(d_ptr + slot * 2048).to(tl.float32)
    routed = total.to(Down.dtype.element_ty).to(tl.float32)
    g_shared = tl.sigmoid(tl.load(Gate + row * GATE_STRIDE).to(tl.float32))
    s = tl.load(Shared + row * 2048 + feature).to(tl.float32)
    block = tl.fma(g_shared, s, routed)

    residual = tl.load(Residual + offset).to(tl.float32)
    injection = tl.load(Injection + row * INJ_STRIDE + stream).to(tl.float32)
    gate = 2.0 * tl.sigmoid(injection / 4)
    tl.store(Out + offset, tl.fma(block, gate, residual).to(tl.bfloat16))


@triton.jit
def _moe_hc_combine_norm_sm90(
    Residual,
    Down,
    Shared,
    Gate,
    Injection,
    Weight,
    Out,
    Normalized,
    INJ_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    TOP_K: tl.constexpr,
    EPS: tl.constexpr,
):
    stream_row = tl.program_id(0).to(tl.int64)
    row, stream = stream_row // 4, stream_row % 4
    feature = tl.arange(0, 2048)
    offset = stream_row * 2048 + feature

    d_ptr = Down + row * TOP_K * 2048 + feature
    total = tl.full((2048, ), 0.0, tl.float32)
    for slot in tl.static_range(TOP_K):
        total += tl.load(d_ptr + slot * 2048).to(tl.float32)
    routed = total.to(Down.dtype.element_ty).to(tl.float32)
    g_shared = tl.sigmoid(tl.load(Gate + row * GATE_STRIDE).to(tl.float32))
    s = tl.load(Shared + row * 2048 + feature).to(tl.float32)
    block = tl.fma(g_shared, s, routed)

    residual = tl.load(Residual + offset).to(tl.float32)
    injection = tl.load(Injection + row * INJ_STRIDE + stream).to(tl.float32)
    weight = tl.load(Weight + stream * 2048 + feature).to(tl.float32)
    gate = 2.0 * tl.sigmoid(injection / 4)
    updated = tl.fma(block, gate, residual).to(tl.bfloat16)
    tl.store(Out + offset, updated)
    tl.store(Normalized + offset, _gemma_rmsnorm_sm90(updated.to(tl.float32), weight, EPS, True))


def _resolve_moe_hc_combine_strides(
    residual: torch.Tensor,
    down: torch.Tensor,
    shared: torch.Tensor,
    gate: torch.Tensor,
    injection: torch.Tensor,
) -> tuple[int, int] | None:
    if (residual.ndim == 0 or residual.size(-1) != 8192 or not residual.is_contiguous()
            or residual.dtype != torch.bfloat16 or not residual.is_cuda):
        return None
    tokens = residual.numel() // 8192
    if (tokens == 0 or down.ndim != 3 or down.shape[0] != tokens or down.shape[2] != 2048
            or shared.shape != (tokens, 2048) or gate.shape != (tokens, 1)
            or injection.shape != (*residual.shape[:-1], 4)
            or down.dtype != torch.bfloat16 or shared.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16 or injection.dtype != torch.bfloat16
            or not (residual.device == down.device == shared.device == gate.device == injection.device)
            or not down.is_contiguous() or not shared.is_contiguous()
            or gate.stride(-1) != 1 or injection.stride(-1) != 1):
        return None
    if injection.ndim == 1:
        stride_inj = 4
    elif injection.ndim == 2 or (injection.ndim == 3 and injection.size(0) == 1):
        stride_inj = injection.stride(-2)
    else:
        try:
            stride_inj = injection.view(-1, 4).stride(0)
        except RuntimeError:
            return None
    return stride_inj, gate.stride(0)


def try_moe_hc_combine_sm90(
    residual: torch.Tensor,
    down: torch.Tensor,
    shared: torch.Tensor,
    gate: torch.Tensor,
    injection: torch.Tensor,
) -> torch.Tensor | None:
    """Fuse routed MoE route sum, shared expert combine, and HC residual writeback."""
    strides = _resolve_moe_hc_combine_strides(residual, down, shared, gate, injection)
    if strides is None:
        return None
    stride_inj, stride_gate = strides
    out = residual.new_empty(residual.shape)
    programs = residual.numel() // 2048
    _moe_hc_combine_sm90[(programs, )](
        residual, down, shared, gate, injection, out, stride_inj, stride_gate, down.shape[1], num_warps=4)
    return out


@triton.jit
def _moe_hc_combine_norm_sm90_1cta(
    Residual,
    Down,
    Shared,
    Gate,
    Injection,
    Weight,
    Out,
    Normalized,
    INJ_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    TOP_K: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    feature = tl.arange(0, 2048)

    d_ptr = Down + row * TOP_K * 2048 + feature
    total = tl.full((2048, ), 0.0, tl.float32)
    for slot in tl.static_range(TOP_K):
        total += tl.load(d_ptr + slot * 2048).to(tl.float32)
    routed = total.to(Down.dtype.element_ty).to(tl.float32)
    g_shared = tl.sigmoid(tl.load(Gate + row * GATE_STRIDE).to(tl.float32))
    s = tl.load(Shared + row * 2048 + feature).to(tl.float32)
    block = tl.fma(g_shared, s, routed)

    for stream in tl.static_range(4):
        offset = (row * 4 + stream) * 2048 + feature
        residual = tl.load(Residual + offset).to(tl.float32)
        injection = tl.load(Injection + row * INJ_STRIDE + stream).to(tl.float32)
        weight = tl.load(Weight + stream * 2048 + feature).to(tl.float32)
        gate = 2.0 * tl.sigmoid(injection / 4)
        updated = tl.fma(block, gate, residual).to(tl.bfloat16)
        tl.store(Out + offset, updated)
        tl.store(Normalized + offset, _gemma_rmsnorm_sm90(updated.to(tl.float32), weight, EPS, True))


def try_moe_hc_combine_norm_sm90(
    residual: torch.Tensor,
    down: torch.Tensor,
    shared: torch.Tensor,
    gate: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse routed MoE route sum, shared combine, HC writeback, and next HC RMSNorm."""
    if (weight.shape != (8192, ) or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.device != residual.device):
        return None
    strides = _resolve_moe_hc_combine_strides(residual, down, shared, gate, injection)
    if strides is None:
        return None
    stride_inj, stride_gate = strides
    out = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    tokens = residual.numel() // 8192
    if tokens > 64:
        _moe_hc_combine_norm_sm90_1cta[(tokens, )](
            residual, down, shared, gate, injection, weight, out, normalized,
            stride_inj, stride_gate, down.shape[1], eps, num_warps=4)
    else:
        _moe_hc_combine_norm_sm90[(tokens * 4, )](
            residual, down, shared, gate, injection, weight, out, normalized,
            stride_inj, stride_gate, down.shape[1], eps, num_warps=4)
    return out, normalized
