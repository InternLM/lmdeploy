# Copyright (c) OpenMMLab. All rights reserved.
# Projection tiling adapted from vLLM's mhc_fused_tilelang (Apache-2.0).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import logging

import tilelang
import tilelang.language as T
import torch

from .hc_pre_fused import _hc_pre_fused_kernel
from .hc_prepost import hc_post_expand
from .hc_split_sinkhorn import pass_configs

_SPLITS = 8
_GEMM_SPLITS = 64


@functools.lru_cache
def _get_prenorm_gemm():
    try:
        import deep_gemm
    except ImportError:
        return None
    gemm = getattr(deep_gemm, 'tf32_hc_prenorm_gemm', None)
    if gemm is not None:
        logging.getLogger(__name__).info('Using DeepGEMM mHC projection for large GLM decode batches.')
    return gemm


@tilelang.jit(pass_configs=pass_configs)
def _hc_post_project_kernel(hidden: int, hc: int, tile_n: int):
    tokens = T.symbolic('tokens')
    channels = hc * (2 + hc)
    threads = 128
    warps = threads // 32
    width = hidden // _SPLITS

    @T.prim_func
    def hc_post_project_kernel(
        x: T.Tensor[(tokens, hidden), T.bfloat16],
        residual: T.Tensor[(tokens, hc, hidden), T.bfloat16],
        post: T.Tensor[(tokens, hc), T.float32],
        comb: T.Tensor[(tokens, hc, hc), T.float32],
        weight: T.Tensor[(channels, hc, hidden), T.float32],
        updated: T.Tensor[(tokens, hc, hidden), T.bfloat16],
        partials: T.Tensor[(tokens, _SPLITS, channels + 1), T.float32],
    ):
        with T.Kernel(tokens, channels // tile_n, _SPLITS, threads=threads) as (row, tile, split):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp = tid // 32
            p = T.alloc_shared(hc, T.float32)
            c = T.alloc_shared((hc, hc), T.float32)
            T.copy(post[row, :], p)
            T.copy(comb[row, :, :], c)
            acc = T.alloc_local(tile_n, T.float32)
            sq = T.alloc_local(1, T.float32)
            r = T.alloc_local(hc, T.float32)
            T.clear(acc)
            T.clear(sq)
            for i in T.serial(width // threads):
                d = split * width + i * threads + tid
                for dst in T.unroll(hc):
                    r[dst] = p[dst] * x[row, d]
                    for src in T.unroll(hc):
                        r[dst] += c[src, dst] * residual[row, src, d]
                    # The unfused projection consumes the BF16 Post output.
                    r[dst] = T.float32(T.bfloat16(r[dst]))
                if tile == 0:
                    for dst in T.unroll(hc):
                        updated[row, dst, d] = r[dst]
                        sq[0] += r[dst] * r[dst]
                for n in T.unroll(tile_n):
                    for dst in T.unroll(hc):
                        acc[n] += weight[tile * tile_n + n, dst, d] * r[dst]

            sums = T.alloc_shared((warps, tile_n + 1), T.float32)
            for n in T.unroll(tile_n):
                acc[n] = T.warp_reduce_sum(acc[n])
            if tile == 0:
                sq[0] = T.warp_reduce_sum(sq[0])
            if lane == 0:
                for n in T.unroll(tile_n):
                    sums[warp, n] = acc[n]
                if tile == 0:
                    sums[warp, tile_n] = sq[0]
            T.sync_threads()
            if warp == 0:
                if lane < tile_n:
                    total = T.alloc_var(T.float32, init=0.0)
                    for w in T.unroll(warps):
                        total += sums[w, lane]
                    partials[row, split, tile * tile_n + lane] = total
                if tile == 0 and lane == 0:
                    total_sq = T.alloc_var(T.float32, init=0.0)
                    for w in T.unroll(warps):
                        total_sq += sums[w, tile_n]
                    partials[row, split, channels] = total_sq

    return hc_post_project_kernel


def hc_post_pre(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor,
                sinkhorn_iters: int, eps: float, norm_eps: float):
    """Fuse Post with the next mHC Pre and RMSNorm during decode."""
    hc, hidden = residual.shape[-2:]
    tokens = residual.numel() // (hc * hidden)
    channels = hc * (2 + hc)
    gemm = None
    if (32 < tokens <= 96 and (hc, hidden) == (4, 4096) and getattr(fn, 'hc_from_bf16', False)
            and fn.is_contiguous() and fn.dtype == torch.float32):
        gemm = _get_prenorm_gemm()
    if gemm is not None:
        # At larger MTP batches, compute Post once per value and let the
        # tensor cores reuse its BF16 output across all 24 projections.
        updated = hc_post_expand(x, residual, post, comb, hc, block_d=1024)
        splits = _GEMM_SPLITS
        partials = fn.new_empty(splits * tokens * (channels + 1))
        mixes, energy = partials.split([splits * tokens * channels, splits * tokens])
        gemm(updated.view(tokens, -1), fn, mixes.view(splits, tokens, channels),
             energy.view(splits, tokens), splits)
    else:
        splits = _SPLITS
        updated = torch.empty_like(residual)
        partials = fn.new_empty((tokens, splits, channels + 1))
        # Small batches need more output tiles to keep the SMs occupied.
        tile_n = 2 if tokens < 16 else 6
        _hc_post_project_kernel(hidden, hc, tile_n)(
            x.reshape(tokens, hidden).contiguous(), residual.view(tokens, hc, hidden), post.view(tokens, hc),
            comb.view(tokens, hc, hc), fn.view(channels, hc, hidden), updated.view(tokens, hc, hidden), partials)
    out = residual.new_empty((*residual.shape[:-2], hidden))
    new_post = torch.empty_like(post)
    new_comb = torch.empty_like(comb)
    _hc_pre_fused_kernel(hidden, hc, sinkhorn_iters, eps, norm_eps, splits, gemm is not None)(
        updated.view(tokens, hc, hidden), partials, scale, base, norm_weight, out.view(tokens, hidden),
        new_post.view(tokens, hc), new_comb.view(tokens, hc, hc))
    return updated, out, new_post, new_comb
