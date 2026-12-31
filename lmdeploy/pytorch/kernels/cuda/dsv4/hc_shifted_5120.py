# Copyright (c) OpenMMLab. All rights reserved.
# Projection tiling adapted from hc_post_pre.py / vLLM's mhc_fused_tilelang (Apache-2.0).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused 2-kernel TileLang shifted mHC decode kernels for DeepSeek-V4.1
(dim=5120).

Because DeepSeek-V4.1 hyper-connections are shifted, the next sublayer's
collapse weights ``prev_pre`` are already known before projecting
``next_hc_fn @ updated_h``.  That fuses all 7 boundary ops
(``hc_post_expand`` + ``float()`` + ``F.linear`` + ``rms_scale`` +
``hc_split_sinkhorn`` + ``hc_pre_reduce`` + ``RMSNorm``) into 2 TileLang
launches for the 77 interior boundaries while reading ``next_hc_fn``
(``[24, 4, 5120]`` FP32) in-place with zero transpose.

Note: Do NOT add ``from __future__ import annotations`` here; TileLang 0.1.11
evaluates ``@T.prim_func`` parameter annotations via ``get_type_hints()``
against closure locals (``hidden``, ``hc``, ``splits``).
"""

import functools
import hashlib
import importlib.util
import logging
import os
import stat
import tempfile
import threading
from types import ModuleType

import torch
import torch.nn.functional as F

try:
    import tilelang
    import tilelang.language as T

    from .hc_split_sinkhorn import hc_split_sinkhorn, pass_configs
    _HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    hc_split_sinkhorn = None
    pass_configs = None
    _HAS_TILELANG = False

try:
    import triton
    import triton.language as tl

    from ..utils import get_device_props
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

    def get_device_props(device=None):
        if device is None:
            device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return {'compute_capability': (props.major, props.minor)}

logger = logging.getLogger(__name__)

SHIFTED_MHC_5120_DIM = 5120
SHIFTED_MHC_5120_HC = 4
SHIFTED_MHC_5120_SINKHORN = 20
SHIFTED_MHC_5120_MAX_TOKENS = 48
_SPLITS = 8  # 5120 // 8 == 640 == 5 * 128 threads

_CUDA_MHC_ENV = 'LMDEPLOY_V41_MHC_CUDA'
_FALSE_VALUES = frozenset({'0', 'false', 'off', 'no'})
_CUDA_EXT_LOCK = threading.Lock()
_CUDA_EXT_CACHE: dict[tuple[int, int], ModuleType] = {}
_CUDA_EXT_FAILED: set[tuple[int, int]] = set()
_CUDA_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

_SHIFTED_MHC_CUDA_SRC = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kHidden = 5120;
constexpr int kHc = 4;
constexpr int kChannels = 24;
constexpr int kPartStride = kChannels + 2;  // 24 mixes + sq + red_sq
constexpr int kSinkhornIters = 20;
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

union Bf16x4 {
    uint2 u;
    __nv_bfloat162 b[2];
};

union Bf16x8 {
    uint4 u;
    __nv_bfloat162 b[4];
};

__device__ __forceinline__ float ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ldcg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int atomic_add_release_gpu(int* addr, int val) {
    int old;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void fence_acquire_gpu() {
    asm volatile("fence.acquire.gpu;" ::: "memory");
}

template <int SPLITS_D, int TILE_N>
__global__ void __launch_bounds__(kThreads)
shifted_mhc_fused_5120_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ res_ptr,
    const float* __restrict__ prev_pre_ptr,
    const float* __restrict__ prev_post_ptr,
    const float* __restrict__ prev_comb_ptr,
    const float* __restrict__ weight_ptr,
    const float* __restrict__ hc_scale_ptr,
    const float* __restrict__ hc_base_ptr,
    const __nv_bfloat16* __restrict__ norm_weight_ptr,
    __nv_bfloat16* __restrict__ updated_ptr,
    __nv_bfloat16* __restrict__ normed_ptr,
    float* __restrict__ out_pre_ptr,
    float* __restrict__ out_post_ptr,
    float* __restrict__ out_comb_ptr,
    __nv_bfloat16* __restrict__ reduced_scratch,
    float* __restrict__ partials_scratch,
    int32_t* __restrict__ barriers,
    float rms_norm_eps,
    float hc_eps
) {
    constexpr int kTilesN = kChannels / TILE_N;
    constexpr int kTotalCtas = SPLITS_D * kTilesN;
    constexpr int kVecsPerSplit = (kHidden / 4) / SPLITS_D;  // 1280 / 10 == 128

    const int row = blockIdx.x;
    const int tile = blockIdx.y;
    const int split = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_ppre[kHc];
    __shared__ float s_ppost[kHc];
    __shared__ float s_pcomb[kHc * kHc];
    __shared__ float s_reduce[kWarps][TILE_N + 2];

    if (tid < kHc) {
        s_ppre[tid] = prev_pre_ptr[row * kHc + tid];
    } else if (tid < 2 * kHc) {
        const int j = tid - kHc;
        s_ppost[j] = prev_post_ptr[row * kHc + j];
    } else if (tid < 2 * kHc + kHc * kHc) {
        const int j = tid - 2 * kHc;
        s_pcomb[j] = prev_comb_ptr[row * (kHc * kHc) + j];
    }
    __syncthreads();

    float acc[TILE_N];
    #pragma unroll
    for (int n = 0; n < TILE_N; ++n) {
        acc[n] = 0.0f;
    }
    float sq = 0.0f;
    float red_sq = 0.0f;

    const float ppre0 = s_ppre[0], ppre1 = s_ppre[1], ppre2 = s_ppre[2], ppre3 = s_ppre[3];
    const float pp0 = s_ppost[0], pp1 = s_ppost[1], pp2 = s_ppost[2], pp3 = s_ppost[3];

    #pragma unroll
    for (int iter = 0; iter < (kVecsPerSplit / kThreads); ++iter) {
        const int vec_idx = split * kVecsPerSplit + iter * kThreads + tid;
        const int d = vec_idx * 4;

        Bf16x4 xv_pack;
        xv_pack.u = reinterpret_cast<const uint2*>(x_ptr + static_cast<int64_t>(row) * kHidden + d)[0];
        const float2 x01 = __bfloat1622float2(xv_pack.b[0]);
        const float2 x23 = __bfloat1622float2(xv_pack.b[1]);
        const float xv[4] = {x01.x, x01.y, x23.x, x23.y};

        float res_v[4][4];
        const int64_t res_row_base = static_cast<int64_t>(row) * (kHc * kHidden) + d;
        #pragma unroll
        for (int src = 0; src < kHc; ++src) {
            Bf16x4 rv_pack;
            rv_pack.u = reinterpret_cast<const uint2*>(res_ptr + res_row_base + src * kHidden)[0];
            const float2 r01 = __bfloat1622float2(rv_pack.b[0]);
            const float2 r23 = __bfloat1622float2(rv_pack.b[1]);
            res_v[src][0] = r01.x;
            res_v[src][1] = r01.y;
            res_v[src][2] = r23.x;
            res_v[src][3] = r23.y;
        }

        float r_val[4][4];
        const float pp[4] = {pp0, pp1, pp2, pp3};
        #pragma unroll
        for (int dst = 0; dst < kHc; ++dst) {
            const float c0 = s_pcomb[0 * kHc + dst];
            const float c1 = s_pcomb[1 * kHc + dst];
            const float c2 = s_pcomb[2 * kHc + dst];
            const float c3 = s_pcomb[3 * kHc + dst];
            Bf16x4 upd_pack;
            float tmp[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = pp[dst] * xv[k];
                v = fmaf(c0, res_v[0][k], v);
                v = fmaf(c1, res_v[1][k], v);
                v = fmaf(c2, res_v[2][k], v);
                v = fmaf(c3, res_v[3][k], v);
                __nv_bfloat16 bv = __float2bfloat16(v);
                tmp[k] = __bfloat162float(bv);
            }
            r_val[dst][0] = tmp[0];
            r_val[dst][1] = tmp[1];
            r_val[dst][2] = tmp[2];
            r_val[dst][3] = tmp[3];
            if (tile == 0) {
                upd_pack.b[0] = __floats2bfloat162_rn(tmp[0], tmp[1]);
                upd_pack.b[1] = __floats2bfloat162_rn(tmp[2], tmp[3]);
                reinterpret_cast<uint2*>(updated_ptr + res_row_base + dst * kHidden)[0] = upd_pack.u;
                sq += tmp[0] * tmp[0] + tmp[1] * tmp[1] + tmp[2] * tmp[2] + tmp[3] * tmp[3];
            }
        }

        if (tile == 0) {
            float red_f[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float rv = ppre0 * r_val[0][k];
                rv = fmaf(ppre1, r_val[1][k], rv);
                rv = fmaf(ppre2, r_val[2][k], rv);
                rv = fmaf(ppre3, r_val[3][k], rv);
                __nv_bfloat16 rb = __float2bfloat16(rv);
                red_f[k] = __bfloat162float(rb);
                red_sq += red_f[k] * red_f[k];
            }
            Bf16x4 red_pack;
            red_pack.b[0] = __floats2bfloat162_rn(red_f[0], red_f[1]);
            red_pack.b[1] = __floats2bfloat162_rn(red_f[2], red_f[3]);
            reinterpret_cast<uint2*>(reduced_scratch + static_cast<int64_t>(row) * kHidden + d)[0] = red_pack.u;
        }

        const int ch_base = tile * TILE_N;
        #pragma unroll
        for (int n = 0; n < TILE_N; ++n) {
            const int64_t w_ch_base = static_cast<int64_t>(ch_base + n) * (kHc * kHidden) + d;
            float sum_n = acc[n];
            #pragma unroll
            for (int dst = 0; dst < kHc; ++dst) {
                const float4 wv = reinterpret_cast<const float4*>(weight_ptr + w_ch_base + dst * kHidden)[0];
                sum_n = fmaf(wv.x, r_val[dst][0], sum_n);
                sum_n = fmaf(wv.y, r_val[dst][1], sum_n);
                sum_n = fmaf(wv.z, r_val[dst][2], sum_n);
                sum_n = fmaf(wv.w, r_val[dst][3], sum_n);
            }
            acc[n] = sum_n;
        }
    }

    #pragma unroll
    for (int n = 0; n < TILE_N; ++n) {
        const float ws = warp_reduce_sum(acc[n]);
        if (lane == 0) {
            s_reduce[warp][n] = ws;
        }
    }
    if (tile == 0) {
        const float wsq = warp_reduce_sum(sq);
        const float wrsq = warp_reduce_sum(red_sq);
        if (lane == 0) {
            s_reduce[warp][TILE_N] = wsq;
            s_reduce[warp][TILE_N + 1] = wrsq;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float* p_dst = partials_scratch + (static_cast<int64_t>(row) * SPLITS_D + split) * kPartStride;
        if (lane < TILE_N) {
            float tot = s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
            p_dst[tile * TILE_N + lane] = tot;
        }
        if (tile == 0 && lane == 0) {
            p_dst[kChannels] = s_reduce[0][TILE_N] + s_reduce[1][TILE_N]
                             + s_reduce[2][TILE_N] + s_reduce[3][TILE_N];
            p_dst[kChannels + 1] = s_reduce[0][TILE_N + 1] + s_reduce[1][TILE_N + 1]
                                 + s_reduce[2][TILE_N + 1] + s_reduce[3][TILE_N + 1];
        }
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        const int arrived = atomic_add_release_gpu(&barriers[row], 1);
        s_is_last = (arrived == (kTotalCtas - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    fence_acquire_gpu();
    if (tid == 0) {
        barriers[row] = 0;
    }

    __shared__ float s_tot[kPartStride];
    if (tid < kPartStride) {
        const float* p_row = partials_scratch + static_cast<int64_t>(row) * SPLITS_D * kPartStride;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLITS_D; ++s) {
            sum += ldcg_f32(p_row + s * kPartStride + tid);
        }
        s_tot[tid] = sum;
    }
    __syncthreads();

    if (tid < 32) {
        const float inv_x = rsqrtf(s_tot[kChannels] * (1.0f / static_cast<float>(kHc * kHidden)) + rms_norm_eps);
        const float sc0 = hc_scale_ptr[0];
        const float sc1 = hc_scale_ptr[1];
        const float sc2 = hc_scale_ptr[2];
        if (tid < kHc) {
            const float z = s_tot[tid] * inv_x * sc0 + hc_base_ptr[tid];
            out_pre_ptr[row * kHc + tid] = __fdividef(1.0f, 1.0f + __expf(-z)) + hc_eps;
        } else if (tid < 2 * kHc) {
            const int j = tid - kHc;
            const float z = s_tot[j + kHc] * inv_x * sc1 + hc_base_ptr[j + kHc];
            out_post_ptr[row * kHc + j] = __fdividef(2.0f, 1.0f + __expf(-z));
        }
        if (tid < 16) {
            float v = s_tot[tid + 2 * kHc] * inv_x * sc2 + hc_base_ptr[tid + 2 * kHc];
            float rm = fmaxf(v, __shfl_xor_sync(0xFFFFu, v, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xFFFFu, rm, 2));
            v = __expf(v - rm);
            float rs = v + __shfl_xor_sync(0xFFFFu, v, 1);
            rs += __shfl_xor_sync(0xFFFFu, rs, 2);
            v = __fdividef(v, rs) + hc_eps;
            float cs = v + __shfl_xor_sync(0xFFFFu, v, 4);
            cs += __shfl_xor_sync(0xFFFFu, cs, 8);
            v = __fdividef(v, cs + hc_eps);
            #pragma unroll
            for (int it = 1; it < kSinkhornIters; ++it) {
                rs = v + __shfl_xor_sync(0xFFFFu, v, 1);
                rs += __shfl_xor_sync(0xFFFFu, rs, 2);
                v = __fdividef(v, rs + hc_eps);
                cs = v + __shfl_xor_sync(0xFFFFu, v, 4);
                cs += __shfl_xor_sync(0xFFFFu, cs, 8);
                v = __fdividef(v, cs + hc_eps);
            }
            out_comb_ptr[row * 16 + tid] = v;
        }
    } else {
        const float inv_r = rsqrtf(s_tot[kChannels + 1] * (1.0f / static_cast<float>(kHidden)) + rms_norm_eps);
        const uint4* red_u4 = reinterpret_cast<const uint4*>(
            reduced_scratch + static_cast<int64_t>(row) * kHidden);
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_weight_ptr);
        uint4* out_u4 = reinterpret_cast<uint4*>(
            normed_ptr + static_cast<int64_t>(row) * kHidden);
        constexpr int kVecs8 = kHidden / 8;  // 640
        for (int v = tid - 32; v < kVecs8; v += (kThreads - 32)) {
            Bf16x8 r_pack, w_pack, o_pack;
            r_pack.u = ldcg_u4(red_u4 + v);
            w_pack.u = nw_u4[v];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(r_pack.b[k]);
                const float2 wf = __bfloat1622float2(w_pack.b[k]);
                o_pack.b[k] = __floats2bfloat162_rn(rf.x * inv_r * wf.x, rf.y * inv_r * wf.y);
            }
            out_u4[v] = o_pack.u;
        }
    }
}

void launch_shifted_mhc_5120(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor prev_pre,
    torch::Tensor prev_post,
    torch::Tensor prev_comb,
    torch::Tensor weight,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    torch::Tensor norm_weight,
    torch::Tensor updated,
    torch::Tensor normed,
    torch::Tensor out_pre,
    torch::Tensor out_post,
    torch::Tensor out_comb,
    torch::Tensor reduced_scratch,
    torch::Tensor partials_scratch,
    torch::Tensor barriers,
    double rms_norm_eps,
    double hc_eps
) {
    const int tokens = static_cast<int>(x.size(0));
    if (tokens <= 0) {
        return;
    }
    TORCH_CHECK(reduced_scratch.size(0) >= tokens && partials_scratch.size(0) >= tokens &&
                barriers.numel() >= tokens, "shifted mHC scratch capacity exceeded");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const auto* x_p = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* res_p = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
    const auto* ppre_p = prev_pre.data_ptr<float>();
    const auto* ppost_p = prev_post.data_ptr<float>();
    const auto* pcomb_p = prev_comb.data_ptr<float>();
    const auto* w_p = weight.data_ptr<float>();
    const auto* sc_p = hc_scale.data_ptr<float>();
    const auto* base_p = hc_base.data_ptr<float>();
    const auto* nw_p = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    auto* upd_p = reinterpret_cast<__nv_bfloat16*>(updated.data_ptr());
    auto* norm_p = reinterpret_cast<__nv_bfloat16*>(normed.data_ptr());
    auto* opre_p = out_pre.data_ptr<float>();
    auto* opost_p = out_post.data_ptr<float>();
    auto* ocomb_p = out_comb.data_ptr<float>();
    auto* red_p = reinterpret_cast<__nv_bfloat16*>(reduced_scratch.data_ptr());
    auto* part_p = partials_scratch.data_ptr<float>();
    auto* bar_p = barriers.data_ptr<int32_t>();
    const float eps_norm = static_cast<float>(rms_norm_eps);
    const float eps_hc = static_cast<float>(hc_eps);

    if (tokens <= 2) {
        constexpr int SPLITS_D = 10;
        constexpr int TILE_N = 1;
        dim3 grid(tokens, kChannels / TILE_N, SPLITS_D);
        shifted_mhc_fused_5120_kernel<SPLITS_D, TILE_N><<<grid, kThreads, 0, stream>>>(
            x_p, res_p, ppre_p, ppost_p, pcomb_p, w_p, sc_p, base_p, nw_p,
            upd_p, norm_p, opre_p, opost_p, ocomb_p, red_p, part_p, bar_p, eps_norm, eps_hc);
    } else if (tokens <= 6) {
        constexpr int SPLITS_D = 10;
        constexpr int TILE_N = 2;
        dim3 grid(tokens, kChannels / TILE_N, SPLITS_D);
        shifted_mhc_fused_5120_kernel<SPLITS_D, TILE_N><<<grid, kThreads, 0, stream>>>(
            x_p, res_p, ppre_p, ppost_p, pcomb_p, w_p, sc_p, base_p, nw_p,
            upd_p, norm_p, opre_p, opost_p, ocomb_p, red_p, part_p, bar_p, eps_norm, eps_hc);
    } else if (tokens <= 32) {
        constexpr int SPLITS_D = 10;
        constexpr int TILE_N = 4;
        dim3 grid(tokens, kChannels / TILE_N, SPLITS_D);
        shifted_mhc_fused_5120_kernel<SPLITS_D, TILE_N><<<grid, kThreads, 0, stream>>>(
            x_p, res_p, ppre_p, ppost_p, pcomb_p, w_p, sc_p, base_p, nw_p,
            upd_p, norm_p, opre_p, opost_p, ocomb_p, red_p, part_p, bar_p, eps_norm, eps_hc);
    } else if (tokens <= 80) {
        constexpr int SPLITS_D = 10;
        constexpr int TILE_N = 24;
        dim3 grid(tokens, kChannels / TILE_N, SPLITS_D);
        shifted_mhc_fused_5120_kernel<SPLITS_D, TILE_N><<<grid, kThreads, 0, stream>>>(
            x_p, res_p, ppre_p, ppost_p, pcomb_p, w_p, sc_p, base_p, nw_p,
            upd_p, norm_p, opre_p, opost_p, ocomb_p, red_p, part_p, bar_p, eps_norm, eps_hc);
    } else {
        constexpr int SPLITS_D = 10;
        constexpr int TILE_N = 6;
        dim3 grid(tokens, kChannels / TILE_N, SPLITS_D);
        shifted_mhc_fused_5120_kernel<SPLITS_D, TILE_N><<<grid, kThreads, 0, stream>>>(
            x_p, res_p, ppre_p, ppost_p, pcomb_p, w_p, sc_p, base_p, nw_p,
            upd_p, norm_p, opre_p, opost_p, ocomb_p, red_p, part_p, bar_p, eps_norm, eps_hc);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_shifted_mhc_5120", &launch_shifted_mhc_5120,
          "Single-kernel fused shifted mHC-5120 post-expand + proj + Sinkhorn + RMSNorm");
}
'''


def _is_cuda_mhc_enabled() -> bool:
    """Return whether the fused CUDA shifted-mHC kernel path is enabled."""
    raw = os.environ.get(_CUDA_MHC_ENV)
    if raw is not None:
        return raw.strip().lower() not in _FALSE_VALUES
    return True


def _get_mhc_cache_root() -> str:
    """Return the per-user JIT cache directory for the shifted-mHC CUDA
    extension."""
    uid = os.getuid() if hasattr(os, 'getuid') else 0
    base = os.environ.get('TORCH_EXTENSIONS_DIR') or os.path.join(tempfile.gettempdir(), f'lmdeploy_ext_{uid}')
    return os.path.join(base, 'shifted_mhc_5120')


def _load_shifted_mhc_cuda_ext(device: torch.device) -> ModuleType | None:
    """Load or compile the fused CUDA extension for shifted-mHC 5120 ops."""
    if not _is_cuda_mhc_enabled() or not torch.cuda.is_available() or device.type != 'cuda':
        return None
    cap = torch.cuda.get_device_capability(device)
    arch = (int(cap[0]), int(cap[1]))
    if arch < (8, 0):
        return None
    cached = _CUDA_EXT_CACHE.get(arch)
    if cached is not None:
        return cached
    if arch in _CUDA_EXT_FAILED:
        return None

    with _CUDA_EXT_LOCK:
        cached = _CUDA_EXT_CACHE.get(arch)
        if cached is not None:
            return cached
        if arch in _CUDA_EXT_FAILED:
            return None
        try:
            import fcntl
        except ImportError:
            fcntl = None
        try:
            sha8 = hashlib.sha256(_SHIFTED_MHC_CUDA_SRC.encode('utf-8')).hexdigest()[:12]
            tag = f'sm{arch[0]}{arch[1]}_{sha8}'
            ext_name = f'_lmdeploy_shifted_mhc_5120_{tag}'
            cache_root = _get_mhc_cache_root()
            build_dir = os.path.join(cache_root, ext_name)
            os.makedirs(build_dir, mode=0o700, exist_ok=True)
            ready_path = os.path.join(build_dir, '.ready')

            def _try_import() -> ModuleType | None:
                if not os.path.isfile(ready_path):
                    return None
                with open(ready_path, encoding='utf-8') as f:
                    so_name = f.read().strip()
                so_path = os.path.join(build_dir, so_name)
                if not so_name or not os.path.isfile(so_path):
                    return None
                spec = importlib.util.spec_from_file_location(ext_name, so_path)
                if spec is None or spec.loader is None:
                    return None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            mod = _try_import()
            if mod is not None:
                _CUDA_EXT_CACHE[arch] = mod
                return mod

            lock_path = os.path.join(build_dir, '.lock')
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if fcntl is not None:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                mod = _try_import()
                if mod is None:
                    from torch.utils.cpp_extension import load_inline

                    mod = load_inline(
                        name=ext_name,
                        cpp_sources='',
                        cuda_sources=_SHIFTED_MHC_CUDA_SRC,
                        extra_cuda_cflags=[
                            '-O3',
                            f'-gencode=arch=compute_{arch[0]}{arch[1]},code=sm_{arch[0]}{arch[1]}',
                        ],
                        build_directory=build_dir,
                        verbose=False,
                        with_cuda=True,
                    )
                    so_file = getattr(mod, '__file__', None)
                    if so_file and os.path.isfile(so_file):
                        if hasattr(os, 'chmod'):
                            os.chmod(so_file, stat.S_IRWXU)
                        tmp_ready = f'{ready_path}.tmp.{os.getpid()}.{threading.get_ident()}'
                        with open(tmp_ready, 'w', encoding='utf-8') as f:
                            f.write(os.path.basename(so_file))
                        os.replace(tmp_ready, ready_path)
            finally:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

            _CUDA_EXT_CACHE[arch] = mod
            return mod
        except Exception as exc:
            _CUDA_EXT_FAILED.add(arch)
            logger.warning(
                'Failed to build/load 1-kernel CUDA shifted_mhc_5120 for sm_%d%d; falling back to TileLang: %s',
                arch[0],
                arch[1],
                exc,
            )
            return None


def _get_cuda_mhc_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-device reusable scratch tensors for fused CUDA shifted-
    mHC."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (dev_idx, stream_id)
    entry = _CUDA_SCRATCH.get(key)
    if entry is None:
        with torch.cuda.device(dev_idx):
            reduced = torch.empty((SHIFTED_MHC_5120_MAX_TOKENS, SHIFTED_MHC_5120_DIM),
                                  dtype=torch.bfloat16, device=device)
            partials = torch.empty((SHIFTED_MHC_5120_MAX_TOKENS, 10, 26),
                                   dtype=torch.float32, device=device)
            barriers = torch.zeros((SHIFTED_MHC_5120_MAX_TOKENS, ), dtype=torch.int32, device=device)
        entry = (reduced, partials, barriers)
        if not torch.cuda.is_current_stream_capturing():
            _CUDA_SCRATCH[key] = entry
    return entry


def can_use_shifted_mhc_5120(
    num_tokens: int,
    hc_mult: int,
    dim: int,
    sinkhorn_iters: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> bool:
    """Return whether the small-M shifted mHC-5120 path is supported."""
    if not _HAS_TILELANG or not torch.cuda.is_available():
        return False
    if not (1 <= num_tokens <= SHIFTED_MHC_5120_MAX_TOKENS):
        return False
    if (hc_mult != SHIFTED_MHC_5120_HC or dim != SHIFTED_MHC_5120_DIM
            or sinkhorn_iters != SHIFTED_MHC_5120_SINKHORN or dtype != torch.bfloat16):
        return False
    if device is None:
        return False
    if isinstance(device, str):
        device = torch.device(device)
    if device.type != 'cuda':
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return get_device_props(dev_idx)['compute_capability'][0] >= 9


def _hc_split_sinkhorn_torch(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    sinkhorn_iters: int = SHIFTED_MHC_5120_SINKHORN,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch fallback for ``hc_split_sinkhorn`` on CPU or when TileLang
    is unavailable."""
    lead = mixes.shape[:-1]
    mf = mixes.float()
    sc = hc_scale.float()
    bs = hc_base.float()
    pre = torch.sigmoid(mf[..., :hc_mult] * sc[0] + bs[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mf[..., hc_mult:2 * hc_mult] * sc[1] + bs[hc_mult:2 * hc_mult])
    comb = (mf[..., 2 * hc_mult:] * sc[2] + bs[2 * hc_mult:]).reshape(*lead, hc_mult, hc_mult)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(sinkhorn_iters - 1, 0)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


if _HAS_TILELANG:

    @tilelang.jit(pass_configs=pass_configs)
    def _tl_shifted_post_proj_reduce(hidden: int, hc: int, splits: int, tile_n: int):
        tokens = T.symbolic('tokens')
        channels = hc * (2 + hc)
        threads = 128
        warps = threads // 32
        width = hidden // splits

        @T.prim_func
        def shifted_post_proj_reduce_kernel(
            x: T.Tensor[(tokens, hidden), T.bfloat16],
            residual: T.Tensor[(tokens, hc, hidden), T.bfloat16],
            prev_pre: T.Tensor[(tokens, hc), T.float32],
            prev_post: T.Tensor[(tokens, hc), T.float32],
            prev_comb: T.Tensor[(tokens, hc, hc), T.float32],
            weight: T.Tensor[(channels, hc, hidden), T.float32],
            updated: T.Tensor[(tokens, hc, hidden), T.bfloat16],
            reduced: T.Tensor[(tokens, hidden), T.bfloat16],
            partials: T.Tensor[(tokens, splits, channels + 2), T.float32],
        ):
            with T.Kernel(tokens, channels // tile_n, splits, threads=threads) as (row, tile, split):
                tid = T.get_thread_binding()
                lane = tid % 32
                warp = tid // 32
                ppre = T.alloc_shared(hc, T.float32)
                p = T.alloc_shared(hc, T.float32)
                c = T.alloc_shared((hc, hc), T.float32)
                T.copy(prev_pre[row, :], ppre)
                T.copy(prev_post[row, :], p)
                T.copy(prev_comb[row, :, :], c)
                acc = T.alloc_local(tile_n, T.float32)
                sq = T.alloc_local(1, T.float32)
                red_sq = T.alloc_local(1, T.float32)
                r = T.alloc_local(hc, T.float32)
                T.clear(acc)
                T.clear(sq)
                T.clear(red_sq)
                for i in T.serial(width // threads):
                    d = split * width + i * threads + tid
                    xv = T.float32(x[row, d])
                    for dst in T.unroll(hc):
                        r[dst] = p[dst] * xv
                        for src in T.unroll(hc):
                            r[dst] += c[src, dst] * T.float32(residual[row, src, d])
                        # Retain the BF16 rounding of standalone hc_post_expand.
                        r[dst] = T.float32(T.bfloat16(r[dst]))
                    if tile == 0:
                        red = T.alloc_var(T.float32, init=0.0)
                        for dst in T.unroll(hc):
                            updated[row, dst, d] = T.bfloat16(r[dst])
                            sq[0] += r[dst] * r[dst]
                            red += ppre[dst] * r[dst]
                        # Retain the BF16 rounding of standalone hc_pre_reduce.
                        red_bf16 = T.bfloat16(red)
                        reduced[row, d] = red_bf16
                        rf = T.float32(red_bf16)
                        red_sq[0] += rf * rf
                    for n in T.unroll(tile_n):
                        for dst in T.unroll(hc):
                            acc[n] += weight[tile * tile_n + n, dst, d] * r[dst]

                sums = T.alloc_shared((warps, tile_n + 2), T.float32)
                for n in T.unroll(tile_n):
                    acc[n] = T.warp_reduce_sum(acc[n])
                if tile == 0:
                    sq[0] = T.warp_reduce_sum(sq[0])
                    red_sq[0] = T.warp_reduce_sum(red_sq[0])
                if lane == 0:
                    for n in T.unroll(tile_n):
                        sums[warp, n] = acc[n]
                    if tile == 0:
                        sums[warp, tile_n] = sq[0]
                        sums[warp, tile_n + 1] = red_sq[0]
                T.sync_threads()
                if warp == 0:
                    if lane < tile_n:
                        total = T.alloc_var(T.float32, init=0.0)
                        for w in T.unroll(warps):
                            total += sums[w, lane]
                        partials[row, split, tile * tile_n + lane] = total
                    if tile == 0 and lane == 0:
                        tsq = T.alloc_var(T.float32, init=0.0)
                        trsq = T.alloc_var(T.float32, init=0.0)
                        for w in T.unroll(warps):
                            tsq += sums[w, tile_n]
                            trsq += sums[w, tile_n + 1]
                        partials[row, split, channels] = tsq
                        partials[row, split, channels + 1] = trsq

        return shifted_post_proj_reduce_kernel

    @tilelang.jit(pass_configs=pass_configs)
    def _tl_shifted_finalize_kernel(dim: int, hc: int, splits: int, sinkhorn_iters: int,
                                    eps: float, norm_eps: float):
        """Warp-split finalize: 4 warps apply RMSNorm(reduced), 1 warp runs Sinkhorn."""
        n = T.symbolic('n')
        channels = (2 + hc) * hc
        threads = 160  # 128 threads for RMSNorm + 32 threads for Sinkhorn

        @T.prim_func
        def shifted_finalize_kernel(
            partials: T.Tensor[(n, splits, channels + 2), T.float32],
            hc_scale: T.Tensor[(3,), T.float32],
            hc_base: T.Tensor[(channels,), T.float32],
            reduced: T.Tensor[(n, dim), T.bfloat16],
            norm_weight: T.Tensor[(dim,), T.bfloat16],
            normed: T.Tensor[(n, dim), T.bfloat16],
            out_pre: T.Tensor[(n, hc), T.float32],
            out_post: T.Tensor[(n, hc), T.float32],
            out_comb: T.Tensor[(n, hc, hc), T.float32],
        ):
            with T.Kernel(n, threads=threads) as i:
                tid = T.get_thread_binding()
                sh = T.alloc_shared(channels + 2, 'float32')
                if tid < channels + 2:
                    acc = T.alloc_var('float32', init=0.0)
                    for s in T.serial(splits):
                        acc += partials[i, s, tid]
                    sh[tid] = acc
                T.sync_threads()

                if tid < 128:
                    inv_r = T.rsqrt(sh[channels + 1] * (1.0 / dim) + norm_eps)
                    for k in T.serial(dim // 128):
                        d = k * 128 + tid
                        normed[i, d] = T.bfloat16(T.float32(reduced[i, d]) * inv_r * T.float32(norm_weight[d]))
                else:
                    inv_x = T.rsqrt(sh[channels] * (1.0 / (hc * dim)) + norm_eps)
                    cm = T.alloc_fragment((hc, hc), 'float32')
                    for j in T.Parallel(hc):
                        out_pre[i, j] = T.sigmoid(sh[j] * inv_x * hc_scale[0] + hc_base[j]) + eps
                    for j in T.Parallel(hc):
                        out_post[i, j] = 2 * T.sigmoid(sh[j + hc] * inv_x * hc_scale[1] + hc_base[j + hc])
                    for j, k in T.Parallel(hc, hc):
                        cm[j, k] = sh[j * hc + k + hc * 2] * inv_x * hc_scale[2] + hc_base[j * hc + k + hc * 2]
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
                    T.copy(cm, out_comb[i, :, :])

        return shifted_finalize_kernel


def shifted_mhc_post_proj_norm(
    out: torch.Tensor,
    residual: torch.Tensor,
    prev_pre: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    next_hc_fn: torch.Tensor,
    next_hc_scale: torch.Tensor,
    next_hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse shifted mHC post-expand, next projection, collapse, Sinkhorn, and
    RMSNorm.

    Args:
        out: ``[..., 5120]`` BF16 sublayer output.
        residual: ``[..., 4, 5120]`` BF16 4-stream residual before sublayer.
        prev_pre: ``[..., 4]`` FP32 collapse weights for the next sublayer.
        prev_post: ``[..., 4]`` FP32 expansion weights for ``out``.
        prev_comb: ``[..., 4, 4]`` FP32 doubly-stochastic mixing matrix.
        next_hc_fn: ``[24, 20480]`` (or ``[24, 4, 5120]``) FP32 projection weight.
        next_hc_scale: ``[3]`` FP32 scale vector.
        next_hc_base: ``[24]`` FP32 bias vector.
        norm_weight: ``[5120]`` BF16 RMSNorm weight for the next sublayer.
        rms_norm_eps: Epsilon for both ``rms_scale`` and ``RMSNorm`` (``1e-20``).
        hc_eps: Epsilon for ``pre`` offset and Sinkhorn (``1e-6``).

    Returns:
        ``(updated_h, normed_reduced, next_pre, next_post, next_comb)`` with
        the exact leading dimensions of ``residual`` / ``out`` / ``prev_*``.
    """
    hc, hidden = residual.shape[-2:]
    if hc != SHIFTED_MHC_5120_HC or hidden != SHIFTED_MHC_5120_DIM:
        raise ValueError(f'shifted_mhc_post_proj_norm expects (hc=4, dim=5120), got ({hc}, {hidden}).')
    if out.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16:
        raise TypeError('out, residual, and norm_weight must be bfloat16.')

    channels = hc * (2 + hc)
    tokens = out.numel() // hidden
    out_shape = out.shape
    res_shape = residual.shape
    pre_shape = prev_pre.shape
    post_shape = prev_post.shape
    comb_shape = prev_comb.shape

    x_2d = out.reshape(tokens, hidden)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    res_3d = residual.reshape(tokens, hc, hidden)
    if not res_3d.is_contiguous():
        res_3d = res_3d.contiguous()
    ppre_2d = prev_pre.reshape(tokens, hc).contiguous() if not prev_pre.is_contiguous() else prev_pre.view(tokens, hc)
    ppost_2d = (prev_post.reshape(tokens, hc).contiguous()
                if not prev_post.is_contiguous() else prev_post.view(tokens, hc))
    pcomb_3d = (prev_comb.reshape(tokens, hc, hc).contiguous()
                if not prev_comb.is_contiguous() else prev_comb.view(tokens, hc, hc))
    w_3d = next_hc_fn.reshape(channels, hc, hidden)
    if not w_3d.is_contiguous():
        w_3d = w_3d.contiguous()
    nw_1d = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()

    updated = torch.empty(res_shape, dtype=torch.bfloat16, device=out.device)
    normed = torch.empty(out_shape, dtype=torch.bfloat16, device=out.device)
    next_pre = torch.empty(pre_shape, dtype=torch.float32, device=out.device)
    next_post = torch.empty(post_shape, dtype=torch.float32, device=out.device)
    next_comb = torch.empty(comb_shape, dtype=torch.float32, device=out.device)

    if tokens == 0:
        return updated, normed, next_pre, next_post, next_comb

    hc_scale_c = next_hc_scale if next_hc_scale.is_contiguous() else next_hc_scale.contiguous()
    hc_base_c = next_hc_base if next_hc_base.is_contiguous() else next_hc_base.contiguous()
    if (tokens <= SHIFTED_MHC_5120_MAX_TOKENS
            and w_3d.dtype == torch.float32
            and hc_scale_c.dtype == torch.float32
            and hc_base_c.dtype == torch.float32
            and (w_3d.data_ptr() & 15) == 0
            and (x_2d.data_ptr() & 7) == 0
            and (res_3d.data_ptr() & 7) == 0
            and (nw_1d.data_ptr() & 15) == 0
            and (normed.data_ptr() & 15) == 0):
        cuda_mod = _load_shifted_mhc_cuda_ext(out.device)
        if cuda_mod is not None:
            red_buf, part_buf, bar_buf = _get_cuda_mhc_scratch(out.device)
            cuda_mod.launch_shifted_mhc_5120(
                x_2d,
                res_3d,
                ppre_2d,
                ppost_2d,
                pcomb_3d,
                w_3d,
                hc_scale_c,
                hc_base_c,
                nw_1d,
                updated.view(tokens, hc, hidden),
                normed.view(tokens, hidden),
                next_pre.view(tokens, hc),
                next_post.view(tokens, hc),
                next_comb.view(tokens, hc, hc),
                red_buf,
                part_buf,
                bar_buf,
                float(rms_norm_eps),
                float(hc_eps),
            )
            return updated, normed, next_pre, next_post, next_comb

    if not _HAS_TILELANG:
        raise RuntimeError(
            'TileLang is required for shifted_mhc_post_proj_norm when the CUDA extension is unavailable.'
        )

    reduced = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=out.device)
    partials = torch.empty((tokens, _SPLITS, channels + 2), dtype=torch.float32, device=out.device)
    # Small batches need more output tiles to saturate all SMs.
    tile_n = 2 if tokens < 16 else 6
    _tl_shifted_post_proj_reduce(hidden, hc, _SPLITS, tile_n)(
        x_2d,
        res_3d,
        ppre_2d,
        ppost_2d,
        pcomb_3d,
        w_3d,
        updated.view(tokens, hc, hidden),
        reduced,
        partials,
    )

    _tl_shifted_finalize_kernel(hidden, hc, _SPLITS, SHIFTED_MHC_5120_SINKHORN, float(hc_eps), float(rms_norm_eps))(
        partials,
        hc_scale_c,
        hc_base_c,
        reduced,
        nw_1d,
        normed.view(tokens, hidden),
        next_pre.view(tokens, hc),
        next_post.view(tokens, hc),
        next_comb.view(tokens, hc, hc),
    )
    return updated, normed, next_pre, next_post, next_comb


def presum_hc_fn(hc_fn: torch.Tensor, hc_mult: int = SHIFTED_MHC_5120_HC) -> torch.Tensor:
    """Pre-sum ``hc_attn_fn`` across ``hc_mult`` identical L0 input streams.

    Args:
        hc_fn: ``[channels, hc_mult * dim]`` or ``[channels, hc_mult, dim]``.
        hc_mult: Number of hyper-connection streams (4).

    Returns:
        Contiguous ``[channels, dim]`` tensor with the same dtype as ``hc_fn``.
    """
    if hc_fn.dim() == 3:
        if hc_fn.size(1) != hc_mult:
            raise ValueError(f'Expected hc_fn.size(1) == {hc_mult}, got {hc_fn.size(1)}.')
        view = hc_fn
    elif hc_fn.dim() == 2:
        if hc_fn.size(1) % hc_mult != 0:
            raise ValueError(f'hc_fn.size(1)={hc_fn.size(1)} is not divisible by hc_mult={hc_mult}.')
        view = hc_fn.view(hc_fn.size(0), hc_mult, hc_fn.size(1) // hc_mult)
    else:
        raise ValueError(f'Expected 2D or 3D hc_fn, got shape {tuple(hc_fn.shape)}.')
    return view.float().sum(dim=1).to(hc_fn.dtype).contiguous()


def l0_hc_mixes(
    h_emb: torch.Tensor,
    hc_fn_sum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    sinkhorn_iters: int = SHIFTED_MHC_5120_SINKHORN,
    *,
    hc_fn_sum_hilo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute L0 attention ``(pre, post, comb)`` directly from single-stream
    embeddings.

    Exploits the fact that all ``hc_mult`` streams equal ``h_emb`` at layer 0:
    ``rms(repeat(h_emb, hc_mult)) == rms(h_emb)`` and
    ``repeat(h_emb) @ hc_fn^T == h_emb @ presum_hc_fn(hc_fn)^T``.
    """
    from lmdeploy.pytorch.nn.norm import rms_scale

    squeezed = h_emb.dim() == 2
    x = h_emb.unsqueeze(0) if squeezed else h_emb
    dim = x.size(-1)
    channels = (2 + hc_mult) * hc_mult
    if hc_fn_sum_hilo is not None and (hc_fn_sum_hilo.shape != (2 * channels, dim)
                                      or hc_fn_sum_hilo.dtype != torch.bfloat16 or hc_fn_sum_hilo.device != x.device):
        raise ValueError('hc_fn_sum_hilo must match the L0 projection shape, BF16 dtype, and input device')
    if (x.is_cuda and x.dtype == torch.bfloat16 and hc_mult == 4
            and x.numel() // dim > SHIFTED_MHC_5120_MAX_TOKENS):
        fast = _prefill_projection(x.reshape(-1, dim), hc_fn_sum, None, None,
                                   hc_scale, hc_base, rms_norm_eps, hc_eps, sinkhorn_iters, hilo=hc_fn_sum_hilo)
        if fast is not None:
            pre, post, comb = fast
            lead = h_emb.shape[:-1]
            return pre.view(*lead, 4), post.view(*lead, 4), comb.view(*lead, 4, 4)
    x_f32 = x.float()
    fn_f32 = hc_fn_sum if hc_fn_sum.dtype == torch.float32 else hc_fn_sum.float()
    mixes = F.linear(x_f32, fn_f32)
    mixes = rms_scale(mixes, x_f32, eps=rms_norm_eps)
    if mixes.is_cuda and hc_split_sinkhorn is not None:
        pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    else:
        pre, post, comb = _hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    if squeezed:
        return pre.squeeze(0), post.squeeze(0), comb.squeeze(0)
    return pre, post, comb


def warmup_shifted_mhc_5120(
    device: torch.device | str = 'cuda',
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> None:
    """Warm the four small-M CUDA dispatch ranges before graph capture."""
    dev = torch.device(device) if isinstance(device, str) else device
    if not can_use_shifted_mhc_5120(1, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_DIM,
                                    SHIFTED_MHC_5120_SINKHORN, torch.bfloat16, dev):
        return
    with torch.cuda.device(dev):
        if _load_shifted_mhc_cuda_ext(dev) is None:
            return
        _get_cuda_mhc_scratch(dev)
        fn = torch.zeros((24, 20480), dtype=torch.float32, device=dev)
        scale = torch.zeros((3, ), dtype=torch.float32, device=dev)
        base = torch.zeros((24, ), dtype=torch.float32, device=dev)
        nw = torch.ones((SHIFTED_MHC_5120_DIM, ), dtype=torch.bfloat16, device=dev)
        for m in (1, 4, 16, 48):
            out = torch.zeros((1, m, SHIFTED_MHC_5120_DIM), dtype=torch.bfloat16, device=dev)
            res = torch.zeros((1, m, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_DIM), dtype=torch.bfloat16, device=dev)
            pre = torch.full((1, m, SHIFTED_MHC_5120_HC), 0.25, dtype=torch.float32, device=dev)
            post = torch.ones((1, m, SHIFTED_MHC_5120_HC), dtype=torch.float32, device=dev)
            comb = torch.eye(SHIFTED_MHC_5120_HC, dtype=torch.float32, device=dev).view(1, 1, 4, 4).expand(1, m, 4, 4)
            shifted_mhc_post_proj_norm(out, res, pre, post, comb, fn, scale, base, nw,
                                       rms_norm_eps=rms_norm_eps, hc_eps=hc_eps)


def split_hc_fn_bf16x2(hc_fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an FP32 (or BF16) weight tensor into contiguous ``(hi_bf16,
    lo_bf16)``.

    ``hi + lo`` retains ~16 bits of mantissa so prefill projections can execute
    on BF16 Tensor Cores (with FP32 accumulation and FP32 output) instead of
    non-TF32 SIMT FP32 GEMM.
    """
    wf = hc_fn if hc_fn.dtype == torch.float32 else hc_fn.float()
    hi = wf.to(torch.bfloat16)
    lo = (wf - hi.float()).to(torch.bfloat16)
    return hi.contiguous(), lo.contiguous()


if _HAS_TRITON:

    @triton.jit(do_not_specialize=['num_rows', 'stride_x_r'])
    def _fused_bf16_rms_scale_kernel(
        x_ptr,
        out_ptr,
        stride_x_r,
        num_rows,
        DIM: tl.constexpr,
        eps,
        BLOCK_K: tl.constexpr,
    ):
        """Compute ``rsqrt(mean(x_fp32^2) + eps)`` per row without an
        ``x.float()`` copy."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return
        base = x_ptr + row * stride_x_r
        sq = tl.zeros((BLOCK_K, ), dtype=tl.float32)
        for k in range(0, DIM, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            x = tl.load(base + offs_k, mask=offs_k < DIM, other=0.0).to(tl.float32)
            sq += x * x
        inv_rms = tl.rsqrt(tl.sum(sq, axis=0) * (1.0 / DIM) + eps)
        tl.store(out_ptr + row, inv_rms)


def fused_bf16_rms_scale(x_flat_bf16: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """Compute per-row FP32 ``rsqrt(mean(x^2) + eps)`` directly from BF16 ``[M,
    D]``."""
    if x_flat_bf16.dim() != 2:
        raise ValueError(f'fused_bf16_rms_scale expects 2D [M, D], got {tuple(x_flat_bf16.shape)}.')
    num_rows, dim = x_flat_bf16.shape
    out = torch.empty((num_rows, 1), dtype=torch.float32, device=x_flat_bf16.device)
    if num_rows == 0:
        return out
    if dim == 0:
        out.fill_(float(eps)**-0.5 if eps > 0 else float('inf'))
        return out
    if not x_flat_bf16.is_cuda or not _HAS_TRITON:
        xf = x_flat_bf16.float()
        return torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    x_in = x_flat_bf16 if x_flat_bf16.stride(-1) == 1 else x_flat_bf16.contiguous()
    block_k = min(1024, triton.next_power_of_2(max(dim, 16)))
    _fused_bf16_rms_scale_kernel[(num_rows, )](
        x_in,
        out,
        x_in.stride(0),
        num_rows,
        DIM=dim,
        eps=float(eps),
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


if _HAS_TRITON:

    @triton.jit(do_not_specialize=['num_rows', 'stride_x_r'])
    def _bf16x2_proj_splitk_kernel(
        x_ptr,
        hi_ptr,
        lo_ptr,
        part_ptr,
        stride_x_r,
        stride_w_c: tl.constexpr,
        num_rows,
        CHANNELS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Split-K BF16x2 tensor-core projection into FP32 partials."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        mask_m = offs_m < num_rows
        mask_n = offs_n < CHANNELS

        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        k_per_split = tl.cdiv(DIM, SPLIT_K)
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, DIM)

        for k in range(k_start, k_end, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_x_r + offs_k[None, :],
                            mask=mask_m[:, None], other=0.0)
                w_hi = tl.load(hi_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                               mask=mask_n[:, None], other=0.0)
                w_lo = tl.load(lo_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                               mask=mask_n[:, None], other=0.0)
            else:
                km = offs_k < k_end
                x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_x_r + offs_k[None, :],
                            mask=mask_m[:, None] & km[None, :], other=0.0)
                w_hi = tl.load(hi_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                               mask=mask_n[:, None] & km[None, :], other=0.0)
                w_lo = tl.load(lo_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                               mask=mask_n[:, None] & km[None, :], other=0.0)
            acc_hi = tl.dot(x, tl.trans(w_hi), acc=acc_hi, out_dtype=tl.float32)
            acc_lo = tl.dot(x, tl.trans(w_lo), acc=acc_lo, out_dtype=tl.float32)

        base = (offs_m.to(tl.int64) * SPLIT_K + pid_k) * CHANNELS
        tl.store(part_ptr + base[:, None] + offs_n[None, :], acc_hi + acc_lo, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit(do_not_specialize=['num_rows'])
    def _reduce_splitk_scale_kernel(
        part_ptr,
        inv_rms_ptr,
        out_ptr,
        num_rows,
        CHANNELS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Reduce split-K FP32 partials and apply per-row ``inv_rms`` in one
        pass."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return
        offs_s = tl.arange(0, SPLIT_K)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < CHANNELS
        base = row * SPLIT_K * CHANNELS + offs_s[:, None] * CHANNELS + offs_c[None, :]
        vals = tl.load(part_ptr + base, mask=mask_c[None, :], other=0.0)
        inv_r = tl.load(inv_rms_ptr + row)
        tl.store(out_ptr + row * CHANNELS + offs_c, tl.sum(vals, axis=0) * inv_r, mask=mask_c)


    @triton.jit(do_not_specialize=['rows'])
    def _prenorm_sinkhorn_kernel(Mix, Norm, Scale, Base, Pre, Post, Comb, rows, norm_eps, eps,
                                  DIM: tl.constexpr, ITERS: tl.constexpr, SPLIT: tl.constexpr,
                                  BLOCK: tl.constexpr):
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i = tl.arange(0, 4)
        live = r < rows
        inv = tl.load(Norm + r, live, 0.)
        if not SPLIT:
            inv = tl.rsqrt(inv / DIM + norm_eps)
        for branch in tl.static_range(2):
            col = i + 4 * branch
            loc = r[:, None] * (48 if SPLIT else 24) + col[None, :]
            x = tl.load(Mix + loc, live[:, None], 0.)
            if SPLIT:
                x += tl.load(Mix + loc + 24, live[:, None], 0.)
            x = x * inv[:, None] * tl.load(Scale + branch) + tl.load(Base + col)[None, :]
            if branch == 0:
                tl.store(Pre + r[:, None] * 4 + i[None, :], tl.sigmoid(x) + eps, live[:, None])
            else:
                tl.store(Post + r[:, None] * 4 + i[None, :], 2. * tl.sigmoid(x), live[:, None])
        c = 4 * i[:, None] + i[None, :]
        loc_c = r[:, None, None] * (48 if SPLIT else 24) + 8 + c[None, :, :]
        mat = tl.load(Mix + loc_c, live[:, None, None], 0.)
        if SPLIT:
            mat += tl.load(Mix + loc_c + 24, live[:, None, None], 0.)
        mat = mat * inv[:, None, None] * tl.load(Scale + 2) + tl.load(Base + 8 + c)[None, :, :]
        mat = tl.exp(mat - tl.max(mat, 2)[:, :, None])
        mat = mat / tl.sum(mat, 2)[:, :, None] + eps
        mat = mat / (tl.sum(mat, 1)[:, None, :] + eps)
        for _ in range(ITERS - 1):
            mat = mat / (tl.sum(mat, 2)[:, :, None] + eps)
            mat = mat / (tl.sum(mat, 1)[:, None, :] + eps)
        tl.store(Comb + r[:, None, None] * 16 + c[None, :, :], mat, live[:, None, None])


@functools.cache
def _validated_prenorm(device: torch.device, dim: int):
    """Probe the installed DeepGEMM ABI and accuracy once per device and input
    width."""
    try:
        import deep_gemm
        op = deep_gemm.tf32_hc_prenorm_gemm
        gen = torch.Generator(device=device).manual_seed(41)
        x = torch.randn((256, dim), device=device, dtype=torch.bfloat16, generator=gen)
        w = torch.randn((24, dim), device=device, dtype=torch.float32, generator=gen) * (dim**-0.5)
        mix = w.new_empty((256, 24))
        sq = w.new_empty(256)
        op(x, w, mix, sq)
        # Avoid depending on the serving process's TF32 matmul precision setting.
        ref = (x.double() @ w.double().T).float()
        err = (mix - ref).abs().amax().item()
        sq_err = (sq / x.float().square().sum(1) - 1).abs().amax().item()
        logger.info('V4.1 mHC K=%d max_abs=%g sq_max_rel=%g', dim, err, sq_err)
        if err <= 2e-3 and sq_err <= 1e-5:
            return op
        logger.warning('V4.1 mHC prenorm failed accuracy check for K=%d', dim)
    except (ImportError, AttributeError, RuntimeError, TypeError, AssertionError) as exc:
        logger.info('DeepGEMM mHC prenorm unavailable for K=%d (%s)', dim, exc)
    return None


_PRENORM_OPS = {}
_PREFILL_WARMED: set[torch.device] = set()


def _warmup_deepgemm_prenorm(device: torch.device) -> None:
    """Warm up DeepGEMM pre-norm kernels for shifted-mHC hidden dimensions."""
    for dim in (5120, 20480):
        if (device, dim) not in _PRENORM_OPS:
            _PRENORM_OPS[device, dim] = _validated_prenorm(device, dim)


@torch.no_grad()
def warmup_mhc_prefill(device: torch.device) -> None:
    """Warm the SM90 projection and both boundary layouts before graph
    capture."""
    if device.type != 'cuda':
        return
    with torch.cuda.device(device):
        dev = torch.device('cuda', torch.cuda.current_device()) if device.index is None else device
        if torch.cuda.get_device_capability(dev) != (9, 0) or torch.cuda.is_current_stream_capturing():
            return
        if os.environ.get('LMDEPLOY_V41_MHC_PREFILL_BACKEND', 'auto').strip().lower() == 'deepgemm':
            _warmup_deepgemm_prenorm(dev)
        if not _HAS_TRITON or dev in _PREFILL_WARMED:
            return

        hidden, hc = SHIFTED_MHC_5120_DIM, SHIFTED_MHC_5120_HC
        channels = hc * (2 + hc)
        scale = torch.ones(3, dtype=torch.float32, device=dev)
        base = torch.zeros(channels, dtype=torch.float32, device=dev)
        norm_eps, eps = 1e-20, 1e-6
        for rows in (64, 512):
            x = torch.zeros((1, rows, hidden), dtype=torch.bfloat16, device=dev)
            residual = x.new_zeros((1, rows, hc, hidden))
            pre = base.new_full((1, rows, hc), 1 / hc)
            post = torch.ones_like(pre)
            comb = base.new_zeros((1, rows, hc, hc))
            norm_weight = x.new_ones(hidden)
            for aux in (False, True):
                hc_post_expand_rms_norm(
                    x, residual, post, comb, pre, norm_weight, norm_eps, hc,
                    return_aux_mean=aux, return_inv_rms=True,
                )

        for dim in (hc * hidden, hidden):
            x = torch.zeros((64, dim), dtype=torch.bfloat16, device=dev)
            hilo = x.new_zeros((2 * channels, dim))
            _prefill_projection(x, None, None, None, scale, base, norm_eps, eps, SHIFTED_MHC_5120_SINKHORN,
                                hilo=hilo, backend='router_gemm')
        _PREFILL_WARMED.add(dev)


def _prefill_projection(x, fn, hi, lo, scale, base, norm_eps, eps, iters, hilo=None, inv_rms=None, *, backend=None):
    """Execute the shifted-mHC prefill projection using the configured
    backend."""
    if backend is None:
        backend = os.environ.get('LMDEPLOY_V41_MHC_PREFILL_BACKEND', 'auto').strip().lower()
    if backend not in ('auto', 'deepgemm', 'router_gemm', 'triton'):
        raise ValueError(f'Invalid LMDEPLOY_V41_MHC_PREFILL_BACKEND={backend}')
    rows, dim = x.shape
    if (backend == 'triton' or not _HAS_TRITON or dim not in (5120, 20480)
            or torch.cuda.get_device_capability(x.device) != (9, 0)):
        return None
    op = _PRENORM_OPS.get((x.device, dim)) if backend == 'deepgemm' else None
    if backend == 'deepgemm' and (x.device, dim) not in _PRENORM_OPS and not torch.cuda.is_current_stream_capturing():
        _warmup_deepgemm_prenorm(x.device)
        op = _PRENORM_OPS.get((x.device, dim))
    if op is not None and fn is not None and fn.dtype == torch.float32 and x.is_contiguous():
        mix = fn.new_empty((rows, 24))
        norm = fn.new_empty(rows)
        try:
            op(x, fn.reshape(24, dim).contiguous(), mix, norm)
        except (RuntimeError, TypeError, AssertionError):
            op = None
    else:
        op = None
    if op is None:
        if hilo is None:
            if hi is None:
                hi, lo = split_hc_fn_bf16x2(fn)
            hilo = torch.cat((hi, lo))
        try:
            # Same cuBLAS FP32 epilogue as CudaRouterGemmImpl, both halves in one GEMM.
            mix = torch.mm(x, hilo.T, out_dtype=torch.float32)
        except (RuntimeError, TypeError):
            return None
        norm = inv_rms if inv_rms is not None else fused_bf16_rms_scale(x, norm_eps)
    pre = mix.new_empty((rows, 4))
    post = torch.empty_like(pre)
    comb = mix.new_empty((rows, 4, 4))
    _prenorm_sinkhorn_kernel[(triton.cdiv(rows, 16),)](
        mix, norm, scale, base, pre, post, comb, rows, norm_eps, eps, DIM=dim, ITERS=iters,
        SPLIT=op is None, BLOCK=16, num_warps=2)
    return pre, post, comb


def hc_mixes_prefill(
    x_bf16: torch.Tensor,
    hc_fn_hi_bf16: torch.Tensor,
    hc_fn_lo_bf16: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    sinkhorn_iters: int = SHIFTED_MHC_5120_SINKHORN,
    hc_fn_f32: torch.Tensor | None = None,
    hc_fn_hilo: torch.Tensor | None = None,
    inv_rms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(pre, post, comb)`` from a BF16 input and a BF16x2 projection.

    On SM90 use a single BF16x2 cuBLAS projection with FP32 output. DeepGEMM TF32 prenorm is opt-in. Both fuse rescaling
    into Sinkhorn. The portable path uses a split-K BF16x2 tensor-core Triton projection.
    """
    lead = x_bf16.shape[:-2]
    hc, dim = x_bf16.shape[-2:]
    if hc != hc_mult:
        raise ValueError(f'Expected hc_mult={hc_mult}, got x_bf16.shape[-2]={hc}.')
    flat_dim = hc * dim
    channels = hc * (2 + hc)
    num_tokens = x_bf16.numel() // flat_dim
    device = x_bf16.device

    if num_tokens == 0:
        return (
            torch.empty((*lead, hc), dtype=torch.float32, device=device),
            torch.empty((*lead, hc), dtype=torch.float32, device=device),
            torch.empty((*lead, hc, hc), dtype=torch.float32, device=device),
        )

    x_2d = x_bf16.reshape(num_tokens, flat_dim)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    hi_2d = hc_fn_hi_bf16.reshape(channels, flat_dim)
    if not hi_2d.is_contiguous():
        hi_2d = hi_2d.contiguous()
    lo_2d = hc_fn_lo_bf16.reshape(channels, flat_dim)
    if not lo_2d.is_contiguous():
        lo_2d = lo_2d.contiguous()

    if inv_rms is not None:
        if inv_rms.device != device or inv_rms.numel() != num_tokens or inv_rms.dtype != torch.float32:
            raise ValueError('inv_rms must contain one FP32 value per token on the input device')
        inv_rms = inv_rms.reshape(num_tokens, 1).contiguous()
    if hc_fn_hilo is not None and (hc_fn_hilo.shape != (2 * channels, flat_dim)
                                   or hc_fn_hilo.device != device or hc_fn_hilo.dtype != torch.bfloat16):
        raise ValueError('invalid cached mHC BF16x2 projection')
    if hc == 4 and x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and num_tokens > 32:
        result = _prefill_projection(x_2d, hc_fn_f32, hi_2d, lo_2d, hc_scale, hc_base,
                                     rms_norm_eps, hc_eps, sinkhorn_iters, hc_fn_hilo, inv_rms)
        if result is not None:
            pre, post, comb = result
            return pre.view(*lead, hc), post.view(*lead, hc), comb.view(*lead, hc, hc)
    if inv_rms is None:
        inv_rms = fused_bf16_rms_scale(x_2d, eps=rms_norm_eps)
    if _HAS_TRITON and x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and flat_dim >= 16 and channels <= 64:
        split_k = 16 if (num_tokens <= 1024 and flat_dim >= 2048) else (8 if flat_dim >= 1024 else 1)
        block_m = 64
        block_n = max(16, triton.next_power_of_2(channels))
        block_k = min(128, triton.next_power_of_2(max(flat_dim // split_k, 16)))
        even_k = (flat_dim % (split_k * block_k)) == 0
        part = torch.empty((num_tokens, split_k, channels), dtype=torch.float32, device=device)
        _bf16x2_proj_splitk_kernel[(triton.cdiv(num_tokens, block_m), split_k)](
            x_2d,
            hi_2d,
            lo_2d,
            part,
            x_2d.stride(0),
            hi_2d.stride(0),
            num_tokens,
            CHANNELS=channels,
            DIM=flat_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            EVEN_K=even_k,
            num_warps=4,
            num_stages=3 if flat_dim >= 256 else 2,
        )
        mixes = torch.empty((num_tokens, channels), dtype=torch.float32, device=device)
        _reduce_splitk_scale_kernel[(num_tokens, )](
            part,
            inv_rms,
            mixes,
            num_tokens,
            CHANNELS=channels,
            SPLIT_K=split_k,
            BLOCK_C=block_n,
            num_warps=2,
        )
    else:
        w_f32 = hi_2d.float() + lo_2d.float()
        mixes = F.linear(x_2d.float(), w_f32) * inv_rms

    if mixes.is_cuda and hc_split_sinkhorn is not None:
        pre, post, comb = hc_split_sinkhorn(
            mixes.unsqueeze(0), hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    else:
        pre, post, comb = _hc_split_sinkhorn_torch(
            mixes.unsqueeze(0), hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    return pre.reshape(*lead, hc), post.reshape(*lead, hc), comb.reshape(*lead, hc, hc)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=['num_rows', 'stride_o_r', 'stride_res_r', 'stride_u_r'])
    def _hc_post_expand_aux_mean_kernel(
        out_ptr,
        res_ptr,
        post_ptr,
        comb_ptr,
        updated_ptr,
        aux_ptr,
        stride_o_r,
        stride_res_r,
        stride_res_h: tl.constexpr,
        stride_u_r,
        stride_u_h: tl.constexpr,
        stride_a_r,
        num_rows,
        DIM: tl.constexpr,
        HC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused ``hc_post_expand`` + stream-mean for flushed
        ``aux_hidden_states`` boundaries."""
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        if row >= num_rows:
            return
        offs = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < DIM

        xv = tl.load(out_ptr + row * stride_o_r + offs, mask=mask, other=0.0).to(tl.float32)
        r0 = tl.load(res_ptr + row * stride_res_r + 0 * stride_res_h + offs, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(res_ptr + row * stride_res_r + 1 * stride_res_h + offs, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(res_ptr + row * stride_res_r + 2 * stride_res_h + offs, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(res_ptr + row * stride_res_r + 3 * stride_res_h + offs, mask=mask, other=0.0).to(tl.float32)

        p_base = post_ptr + row * HC
        c_base = comb_ptr + row * (HC * HC)
        mean_acc = tl.zeros((BLOCK_D, ), dtype=tl.float32)
        for dst in tl.static_range(4):
            p_d = tl.load(p_base + dst).to(tl.float32)
            c0 = tl.load(c_base + 0 * HC + dst).to(tl.float32)
            c1 = tl.load(c_base + 1 * HC + dst).to(tl.float32)
            c2 = tl.load(c_base + 2 * HC + dst).to(tl.float32)
            c3 = tl.load(c_base + 3 * HC + dst).to(tl.float32)
            val_bf16 = (p_d * xv + c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3).to(tl.bfloat16)
            tl.store(updated_ptr + row * stride_u_r + dst * stride_u_h + offs, val_bf16, mask=mask)
            mean_acc += val_bf16.to(tl.float32)

        tl.store(aux_ptr + row * stride_a_r + offs, (mean_acc * 0.25).to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=['num_rows'])
    def _hc_post_expand_rms_norm_kernel(
        out_ptr,
        res_ptr,
        post_ptr,
        comb_ptr,
        pre_ptr,
        nw_ptr,
        updated_ptr,
        normed_ptr,
        aux_ptr,
        inv_h_ptr,
        num_rows,
        eps,
        DIM: tl.constexpr,
        HC: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EMIT_AUX: tl.constexpr,
        EMIT_INV: tl.constexpr,
    ):
        """Fused ``hc_post_expand`` + ``hc_pre_reduce`` + ``RMSNorm`` (+
        optional ``aux_mean``)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return

        p_base = post_ptr + row * HC
        c_base = comb_ptr + row * (HC * HC)
        pre_base = pre_ptr + row * HC
        pre0 = tl.load(pre_base + 0).to(tl.float32)
        pre1 = tl.load(pre_base + 1).to(tl.float32)
        pre2 = tl.load(pre_base + 2).to(tl.float32)
        pre3 = tl.load(pre_base + 3).to(tl.float32)

        p0 = tl.load(p_base + 0).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)

        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        sq = tl.zeros((BLOCK_D, ), dtype=tl.float32)
        sq_h = tl.zeros((BLOCK_D,), dtype=tl.float32)
        # Retain the BF16-rounded reduction in registers across the RMS barrier.
        reduced = ()
        for start in tl.static_range(0, DIM, BLOCK_D):
            offs = start + tl.arange(0, BLOCK_D)
            mask = offs < DIM
            xv = tl.load(out_ptr + row * DIM + offs, mask=mask, other=0.0).to(tl.float32)
            r0 = tl.load(res_ptr + row * (HC * DIM) + 0 * DIM + offs, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(res_ptr + row * (HC * DIM) + 1 * DIM + offs, mask=mask, other=0.0).to(tl.float32)
            r2 = tl.load(res_ptr + row * (HC * DIM) + 2 * DIM + offs, mask=mask, other=0.0).to(tl.float32)
            r3 = tl.load(res_ptr + row * (HC * DIM) + 3 * DIM + offs, mask=mask, other=0.0).to(tl.float32)

            u0 = (p0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
            u1 = (p1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
            u2 = (p2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
            u3 = (p3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)

            tl.store(updated_ptr + row * (HC * DIM) + 0 * DIM + offs, u0, mask=mask)
            tl.store(updated_ptr + row * (HC * DIM) + 1 * DIM + offs, u1, mask=mask)
            tl.store(updated_ptr + row * (HC * DIM) + 2 * DIM + offs, u2, mask=mask)
            tl.store(updated_ptr + row * (HC * DIM) + 3 * DIM + offs, u3, mask=mask)

            u0f = u0.to(tl.float32)
            u1f = u1.to(tl.float32)
            u2f = u2.to(tl.float32)
            u3f = u3.to(tl.float32)
            if EMIT_INV:
                # Use the actual rounded residual seen by the next GEMM.
                sq_h += (u0f * u0f + u1f * u1f) + (u2f * u2f + u3f * u3f)
            if EMIT_AUX:
                tl.store(aux_ptr + row * DIM + offs, ((u0f + u1f + u2f + u3f) * 0.25).to(tl.bfloat16), mask=mask)

            red_bf16 = (pre0 * u0f + pre1 * u1f + pre2 * u2f + pre3 * u3f).to(tl.bfloat16)
            reduced += (red_bf16,)
            rf = red_bf16.to(tl.float32)
            sq += tl.where(mask, rf * rf, 0.0)

        if EMIT_INV:
            tl.store(inv_h_ptr + row, tl.rsqrt(tl.sum(sq_h, axis=0) * (1.0 / (HC * DIM)) + eps))
        inv_r = tl.rsqrt(tl.sum(sq, axis=0) * (1.0 / DIM) + eps)
        for start in tl.static_range(0, DIM, BLOCK_D):
            offs = start + tl.arange(0, BLOCK_D)
            mask = offs < DIM
            rf = reduced[start // BLOCK_D].to(tl.float32)
            nw = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(normed_ptr + row * DIM + offs, (rf * inv_r * nw).to(tl.bfloat16), mask=mask)


def hc_post_expand_aux_mean(
    out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_mult: int = SHIFTED_MHC_5120_HC,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``hc_post_expand`` and stream-mean
    ``updated.float().mean(dim=-2).to(bf16)``.

    Designed for flushed ``aux_hidden_states`` boundaries (layers 37/38/39) and
    final-layer stream collapse without re-reading ``[T, 4, D]`` from HBM.
    """
    hc, dim = residual.shape[-2:]
    if hc != hc_mult:
        raise ValueError(f'Expected hc_mult={hc_mult}, got {hc}.')
    tokens = out.numel() // dim if dim > 0 else 0
    out_shape = out.shape
    res_shape = residual.shape

    if (tokens == 0 or not _HAS_TRITON or not out.is_cuda or hc != 4
            or out.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16):
        x_f = out.float().unsqueeze(-2)
        r_f = residual.float()
        updated = (post.float().unsqueeze(-1) * x_f + torch.matmul(comb.float().transpose(-1, -2), r_f)).to(
            residual.dtype)
        aux_mean = updated.float().mean(dim=-2).to(out.dtype)
        return updated, aux_mean

    x_2d = out.reshape(tokens, dim).contiguous()
    res_3d = residual.reshape(tokens, hc, dim).contiguous()
    post_2d = post.reshape(tokens, hc).contiguous()
    comb_3d = comb.reshape(tokens, hc, hc).contiguous()
    updated = torch.empty(res_shape, dtype=torch.bfloat16, device=out.device)
    aux_mean = torch.empty(out_shape, dtype=torch.bfloat16, device=out.device)
    upd_3d = updated.view(tokens, hc, dim)
    aux_2d = aux_mean.view(tokens, dim)

    block_d = min(512, triton.next_power_of_2(max(dim, 16)))
    _hc_post_expand_aux_mean_kernel[(tokens, triton.cdiv(dim, block_d))](
        x_2d,
        res_3d,
        post_2d,
        comb_3d,
        upd_3d,
        aux_2d,
        x_2d.stride(0),
        res_3d.stride(0),
        res_3d.stride(1),
        upd_3d.stride(0),
        upd_3d.stride(1),
        aux_2d.stride(0),
        tokens,
        DIM=dim,
        HC=hc,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return updated, aux_mean


def hc_post_expand_rms_norm(
    out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    *,
    return_aux_mean: bool = False,
    return_inv_rms: bool = False,
):
    """Single-launch flushed boundary fusion: ``hc_post_expand`` + ``hc_pre_reduce`` + ``RMSNorm``.

    Preserves exact flush-before-Engram (L1/L14) and flush-before-``aux_hidden_states``
    (L37/38/39) ordering while collapsing 3 separate kernels into 1 Triton launch
    for arbitrary token counts, including decode, verify and prefill.

    Returns:
        ``(updated, normed)`` when ``return_aux_mean=False``, or
        ``(updated, normed, aux_mean)`` when ``return_aux_mean=True``.
        With ``return_inv_rms``, append the FP32 inverse RMS of the updated
        HC streams flattened together, shape ``[tokens, 1]``.
    """
    hc, dim = residual.shape[-2:]
    if hc != hc_mult:
        raise ValueError(f'Expected hc_mult={hc_mult}, got {hc}.')
    tokens = out.numel() // dim if dim > 0 else 0
    out_shape = out.shape
    res_shape = residual.shape

    if (tokens == 0 or not _HAS_TRITON or not out.is_cuda or hc != 4 or out.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16):
        x_f = out.float().unsqueeze(-2)
        r_f = residual.float()
        updated = (post.float().unsqueeze(-1) * x_f + torch.matmul(comb.float().transpose(-1, -2), r_f)).to(
            residual.dtype)
        reduced = (pre.float().unsqueeze(-1) * updated.float()).sum(dim=-2).to(out.dtype)
        rf = reduced.float()
        inv_r = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
        normed = (rf * inv_r * norm_weight.float()).to(out.dtype)
        result = (updated, normed)
        if return_aux_mean:
            result += (updated.float().mean(dim=-2).to(out.dtype),)
        if return_inv_rms:
            sq_h = updated.float().square().mean(dim=(-2, -1))
            result += (torch.rsqrt(sq_h + rms_norm_eps).view(tokens, 1),)
        return result

    x_2d = out.reshape(tokens, dim).contiguous()
    res_3d = residual.reshape(tokens, hc, dim).contiguous()
    post_2d = post.reshape(tokens, hc).contiguous()
    comb_3d = comb.reshape(tokens, hc, hc).contiguous()
    pre_2d = pre.reshape(tokens, hc).contiguous()
    nw_1d = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()

    updated = torch.empty(res_shape, dtype=torch.bfloat16, device=out.device)
    normed = torch.empty(out_shape, dtype=torch.bfloat16, device=out.device)
    aux_mean = torch.empty(out_shape, dtype=torch.bfloat16, device=out.device) if return_aux_mean else normed
    upd_3d = updated.view(tokens, hc, dim)
    norm_2d = normed.view(tokens, dim)
    aux_2d = aux_mean.view(tokens, dim)

    inv_h = out.new_empty((tokens, 1), dtype=torch.float32) if return_inv_rms else normed
    # The wide tile uses 256 threads x 8 BF16 values. Mask the last half tile.
    wide = dim == SHIFTED_MHC_5120_DIM and 32 < tokens < 512
    block_d = 2048 if wide else min(1024, triton.next_power_of_2(max(dim, 16)))
    _hc_post_expand_rms_norm_kernel[(tokens, )](
        x_2d,
        res_3d,
        post_2d,
        comb_3d,
        pre_2d,
        nw_1d,
        upd_3d,
        norm_2d,
        aux_2d,
        inv_h,
        tokens,
        float(rms_norm_eps),
        DIM=dim,
        HC=hc,
        BLOCK_D=block_d,
        EMIT_AUX=return_aux_mean,
        EMIT_INV=return_inv_rms,
        num_warps=8 if wide else 4,
    )
    result = (updated, normed, aux_mean) if return_aux_mean else (updated, normed)
    return (*result, inv_h) if return_inv_rms else result
