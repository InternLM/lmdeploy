# Copyright (c) OpenMMLab. All rights reserved.
# Sinkhorn equations follow hc_split_sinkhorn.py, ported from DeepSeek-V4.
# Original copyright (c) DeepSeek
import functools

import tilelang
import tilelang.language as T
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .hc_split_sinkhorn import pass_configs


@triton.jit
def _hc_project_partial_kernel(X, W, P):
    row, split = tl.program_id(0), tl.program_id(1)
    n = tl.arange(0, 32)
    value = tl.full((32,), 0, tl.float32)
    # Preserve the 128 ordered FMAs in each original FP32 split-K partition.
    for j in range(128):
        k = split * 128 + j
        x = tl.load(X + row * 16384 + k).to(tl.float32)
        w = tl.load(W + k * 24 + n, n < 24, 0)
        value = tl.fma(x, w, value)
    tl.store(P + (row * 128 + split) * 32 + n, value)


@triton.jit
def _hc_project_grouped_partial_kernel(X, W, P, rows):
    # One warp reuses each weight across 16 independent rows; no cross-warp broadcast.
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    split = tl.program_id(1)
    n = tl.arange(0, 32)
    value = tl.full((16, 32), 0, tl.float32)
    for j in tl.range(128, loop_unroll_factor=8):
        k = split * 128 + j
        x = tl.load(X + row * 16384 + k, row < rows, 0).to(tl.float32)
        w = tl.load(W + k * 24 + n, n < 24, 0)
        value = tl.fma(x[:, None], w[None, :], value)
    tl.store(P + (row[:, None] * 128 + split) * 32 + n[None, :], value, row[:, None] < rows)


@triton.jit
def _hc_project_reduce_kernel(P, Y, CHANNELS: tl.constexpr = 32):
    row = tl.program_id(0)
    n = tl.arange(0, 32)
    value = tl.full((32,), 0, tl.float32)
    # A parallel tree changes the projection; retain the serial partition sum.
    for j in range(128):
        value += tl.load(P + (row * 128 + j) * CHANNELS + n, n < CHANNELS, 0)
    tl.store(Y + row * 24 + n, value, n < 24)


@functools.lru_cache
def _get_grouped_project_kernel(device_index: int):
    from packaging.version import InvalidVersion, Version

    try:
        if not Version('3.6.0') <= Version(triton.__version__) < Version('3.8.0'):
            return None
    except InvalidVersion:
        return None
    if torch.cuda.get_device_capability(device_index) != (9, 0):
        return None
    try:
        from triton.experimental import gluon
        from triton.experimental.gluon import language as gl
    except ImportError:
        return None

    @gluon.jit
    def _hc_project_grouped_prefetch_kernel(X, W, P, rows, COMPACT: gl.constexpr = False):
        cols: gl.constexpr = 8 if COMPACT else 32
        block_k: gl.constexpr = 32 if COMPACT else 16
        pitch: gl.constexpr = 24 if COMPACT else 32
        layout: gl.constexpr = gl.BlockedLayout([1, 1 if COMPACT else 4], [4, 8], [1, 1], [1, 0])
        x_layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [1, 1], [1, 0])
        row = gl.program_id(0) * 32 + gl.arange(0, 32, layout=gl.SliceLayout(1, layout))
        x_row = gl.program_id(0) * 32 + gl.arange(0, 32, layout=gl.SliceLayout(1, x_layout))
        split = gl.program_id(1)
        n = gl.arange(0, cols, layout=gl.SliceLayout(0, layout))
        k = gl.arange(0, block_k, layout=gl.SliceLayout(0, x_layout))
        wk = gl.arange(0, block_k, layout=gl.SliceLayout(1, layout))
        value0 = gl.full((32, cols), 0, gl.float32, layout=layout)
        if COMPACT:
            value1 = gl.full((32, cols), 0, gl.float32, layout=layout)
            value2 = gl.full((32, cols), 0, gl.float32, layout=layout)
        for offset in range(0, 128, block_k):
            xv = gl.load(X + x_row[:, None] * 16384 + (split * 128 + offset + k[None, :]),
                         x_row[:, None] < rows, 0).to(gl.float32)
            wp = W + (split * 128 + offset + wk[:, None]) * 24 + n[None, :]
            wv0 = gl.load(wp, n[None, :] < 24, 0)
            if COMPACT:
                wv1 = gl.load(wp + 8)
                wv2 = gl.load(wp + 16)
            # Only valid columns change storage; every output keeps its 128 FMAs.
            for j in gl.static_range(block_k):
                xi = gl.full((32, 1), j, gl.int32, layout=x_layout)
                x = gl.gather(xv, xi, 1).reshape(32)
                x = gl.convert_layout(x, gl.SliceLayout(1, layout))
                wi = gl.full((1, cols), j, gl.int32, layout=layout)
                w0 = gl.gather(wv0, wi, 0).reshape(cols)
                w0 = gl.convert_layout(w0, gl.SliceLayout(0, layout))
                if COMPACT:
                    w1 = gl.gather(wv1, wi, 0).reshape(cols)
                    w1 = gl.convert_layout(w1, gl.SliceLayout(0, layout))
                    w2 = gl.gather(wv2, wi, 0).reshape(cols)
                    w2 = gl.convert_layout(w2, gl.SliceLayout(0, layout))
                value0 = gl.fma(x[:, None], w0[None, :], value0)
                if COMPACT:
                    value1 = gl.fma(x[:, None], w1[None, :], value1)
                    value2 = gl.fma(x[:, None], w2[None, :], value2)
        p = P + (row[:, None] * 128 + split) * pitch + n[None, :]
        gl.store(p, value0, row[:, None] < rows)
        if COMPACT:
            gl.store(p + 8, value1, row[:, None] < rows)
            gl.store(p + 16, value2, row[:, None] < rows)

    return _hc_project_grouped_prefetch_kernel


def hc_project_mixes(x_fp32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows = x_fp32.numel() // 16384
    grouped = _get_grouped_project_kernel(x_fp32.device.index) if rows > 32 else None
    compact = grouped is not None
    channels = 24 if compact else 32
    partials = torch.empty((rows, 128, channels), device=x_fp32.device, dtype=torch.float32)
    out = torch.empty((*x_fp32.shape[:-1], 24), device=x_fp32.device, dtype=torch.float32)
    if rows > 32:
        if grouped is not None:
            # Retain the measured 128-row fast path without specializing every extent.
            row_arg = tl.constexpr(rows) if rows == 128 else rows
            grouped[(triton.cdiv(rows, 32), 128)](x_fp32, weight, partials, row_arg, compact, num_warps=1)
        else:
            _hc_project_grouped_partial_kernel[(triton.cdiv(rows, 16), 128)](
                x_fp32, weight, partials, rows, num_warps=1)
    else:
        _hc_project_partial_kernel[(rows, 128)](x_fp32, weight, partials, num_warps=1)
    _hc_project_reduce_kernel[(rows,)](partials, out, channels, num_warps=1, enable_fp_fusion=False)
    return out


@functools.lru_cache
def _get_scale_mixes_kernel():
    # Keep the TileLang and ordered projection paths importable on Triton
    # versions without the experimental Gluon API. The backend gates this path.
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    @gluon.jit
    def _hc_scale_mixes_kernel(A, X, Y, EPS: gl.constexpr):
        row = gl.program_id(0)
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [16], [0])
        r = gl.arange(0, 2048, layout=layout)
        acc0 = gl.full((2048,), 0, gl.float32, layout=layout)
        acc1 = gl.full((2048,), 0, gl.float32, layout=layout)
        # Keep the two 8192-wide partial sums and their reduction order. Merging
        # their launches must not merge the FP32 accumulation trees.
        for offset in range(0, 8192, 2048):
            x0 = gl.load(X + row * 16384 + offset + r).to(gl.float32)
            x1 = gl.load(X + row * 16384 + 8192 + offset + r).to(gl.float32)
            acc0 += x0 * x0
            acc1 += x1 * x1
        mean = (gl.sum(acc0, 0) + gl.sum(acc1, 0)) * (1.0 / 16384)
        stabilized = gl.inline_asm_elementwise(
            'add.rn.f32 $0, $1, $2;', constraints='=f,f,f', args=[mean, EPS],
            dtype=gl.float32, is_pure=True, pack=1)
        factor = libdevice.rsqrt(stabilized)
        n = gl.arange(0, 32, layout=layout)
        a = gl.load(A + row * 24 + n, n < 24, 0)
        gl.store(Y + row * 24 + n, a * factor, n < 24)

    return _hc_scale_mixes_kernel


def hc_scale_mixes(mixes: torch.Tensor, x_fp32: torch.Tensor, eps: float) -> torch.Tensor:
    """Fuse input RMS statistics and projection scaling for small GLM
    batches."""
    out = torch.empty_like(mixes)
    _get_scale_mixes_kernel()[(mixes.numel() // 24,)](
        mixes, x_fp32, out, eps, num_warps=16, enable_fp_fusion=False)
    return out


@tilelang.jit(pass_configs=pass_configs)
def _hc_pre_fused_kernel(dim: int, hc: int, sinkhorn_iters: int, eps: float, norm_eps: float,
                         splits: int = 1, split_gemm: bool = False):
    n = T.symbolic('n')
    channels = (2 + hc) * hc

    mix_shape = (splits * n * (channels + 1),) if split_gemm else (n, splits, channels + int(splits > 1))

    @T.prim_func
    def hc_pre_fused_kernel(
        x: T.Tensor[(n, hc, dim), T.bfloat16],
        mixes: T.Tensor[mix_shape, T.float32],
        hc_scale: T.Tensor[(3,), T.float32],
        hc_base: T.Tensor[(channels,), T.float32],
        norm_weight: T.Tensor[(dim,), T.bfloat16],
        out: T.Tensor[(n, dim), T.bfloat16],
        post: T.Tensor[(n, hc), T.float32],
        comb: T.Tensor[(n, hc, hc), T.float32],
    ):
        with T.Kernel(n, threads=96) as i:
            mixes_shared = T.alloc_shared(channels, 'float32')
            if splits == 1:
                T.copy(mixes[i, 0, :], mixes_shared)
            else:
                partial_sum = T.alloc_fragment(channels, 'float32')
                energy = T.alloc_var('float32', init=0.0)
                T.clear(partial_sum)
                if split_gemm:
                    # DeepGEMM writes [split, row, channel] then [split, row].
                    # Read these directly without repacking the projection.
                    for s in T.Unroll(splits):
                        energy += mixes[splits * n * channels + s * n + i]
                        for j in T.Parallel(channels):
                            partial_sum[j] += mixes[(s * n + i) * channels + j]
                else:
                    # The extra column holds the squared norm of each K slice.
                    for s in T.serial(splits):
                        energy += mixes[i, s, channels]
                        for j in T.Parallel(channels):
                            partial_sum[j] += mixes[i, s, j]
                inv_rms = T.rsqrt(energy / (hc * dim) + norm_eps)
                for j in T.Parallel(channels):
                    mixes_shared[j] = partial_sum[j] * inv_rms
            # The residual collapse depends on pre, not on the Sinkhorn result.
            # Run those independent branches on separate warp groups.
            if T.get_thread_binding() >= 64:
                cm = T.alloc_fragment((hc, hc), 'float32')
                for j in T.Parallel(hc):
                    post[i, j] = 2 * T.sigmoid(mixes_shared[j + hc] * hc_scale[1] + hc_base[j + hc])
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = mixes_shared[j * hc + k + hc * 2] * hc_scale[2] + hc_base[j * hc + k + hc * 2]
                row_max = T.alloc_fragment(hc, 'float32')
                row_sum = T.alloc_fragment(hc, 'float32')
                col_sum = T.alloc_fragment(hc, 'float32')
                T.reduce_max(cm, row_max, dim=1)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = T.exp(cm[j, k] - row_max[j])
                T.reduce_sum(cm, row_sum, dim=1)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = cm[j, k] / row_sum[j] + eps
                T.reduce_sum(cm, col_sum, dim=0)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = cm[j, k] / (col_sum[k] + eps)
                for _ in T.serial(sinkhorn_iters - 1):
                    T.reduce_sum(cm, row_sum, dim=1)
                    for j, k in T.Parallel(hc, hc):
                        cm[j, k] = cm[j, k] / (row_sum[j] + eps)
                    T.reduce_sum(cm, col_sum, dim=0)
                    for j, k in T.Parallel(hc, hc):
                        cm[j, k] = cm[j, k] / (col_sum[k] + eps)
                T.copy(cm, comb[i, :, :])

            else:
                pre_shared = T.alloc_shared(hc, 'float32')
                for j in T.Parallel(hc):
                    pre_shared[j] = T.sigmoid(mixes_shared[j] * hc_scale[0] + hc_base[j]) + eps
                reduced = T.alloc_fragment(dim, 'float32')
                rounded = T.alloc_fragment(dim, 'bfloat16')
                squares = T.alloc_fragment((2, dim // 2), 'float32')
                warp_sums = T.alloc_fragment(2, 'float32')
                T.annotate_layout({
                    reduced: T.Fragment((dim,), forward_thread_fn=lambda d: (d // 8) % 64,
                                        forward_index_fn=lambda d: (d // 512) * 8 + d % 8),
                    rounded: T.Fragment((dim,), forward_thread_fn=lambda d: (d // 8) % 64,
                                        forward_index_fn=lambda d: (d // 512) * 8 + d % 8),
                    squares: T.Fragment((2, dim // 2),
                                        forward_thread_fn=lambda w, d: w * 32 + (d // 8) % 32,
                                        forward_index_fn=lambda w, d: (d // 256) * 8 + d % 8),
                })
                sumsq = T.alloc_fragment(1, 'float32')
                T.clear(reduced)
                for h in T.serial(hc):
                    for d in T.Parallel(dim):
                        reduced[d] += pre_shared[h] * T.float32(x[i, h, d])
                # Match the BF16 intermediate consumed by standalone RMSNorm.
                T.copy(reduced, rounded)
                # Preserve the original 4096-wide reduction order. Each thread
                # owns eight adjacent values in each 512-feature segment.
                for w, d in T.Parallel(2, dim // 2):
                    # Transpose eight vector lanes and dim/512 segments in each thread.
                    local = (d % 8) * (dim // 512) + d // 256
                    src = (local // 8) * 512 + w * 256 + ((d // 8) % 32) * 8 + local % 8
                    squares[w, d] = T.float32(rounded[src]) * T.float32(rounded[src])
                # Triton first reduces within each warp, then combines warps.
                T.reduce_sum(squares, warp_sums, dim=1)
                T.reduce_sum(warp_sums, sumsq, dim=0)
                for d in T.Parallel(dim):
                    out[i, d] = (T.float32(rounded[d]) * T.rsqrt(sumsq[0] * (1.0 / dim) + norm_eps)
                                 * T.float32(norm_weight[d]))

    return hc_pre_fused_kernel


def hc_pre_fused(x: torch.Tensor, mixes: torch.Tensor, hc_scale: torch.Tensor,
                 hc_base: torch.Tensor, norm_weight: torch.Tensor,
                 sinkhorn_iters: int, eps: float, norm_eps: float):
    """Fuse Sinkhorn, residual collapse and RMSNorm for small BF16 batches."""
    hc, dim = x.shape[-2:]
    out = x.new_empty((*x.shape[:-2], dim))
    post = mixes.new_empty((*x.shape[:-2], hc))
    comb = mixes.new_empty((*x.shape[:-2], hc, hc))
    _hc_pre_fused_kernel(dim, hc, sinkhorn_iters, eps, norm_eps)(
        x.view(-1, hc, dim), mixes.view(-1, 1, (2 + hc) * hc), hc_scale, hc_base,
        norm_weight, out.view(-1, dim), post.view(-1, hc), comb.view(-1, hc, hc))
    return out, post, comb
