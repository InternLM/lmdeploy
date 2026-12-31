# Copyright (c) OpenMMLab. All rights reserved.
"""Fused C++ CUDA MoE block-alignment and low-batch V4.1 router kernels.

Provides two CUDA-graph-safe, zero-host-sync primitives for DeepSeek-V4.1:

1. :func:`v41_moe_align_block_size_cuda` — replaces eager ``torch.sort`` + 25-op
   PyTorch fallback for ``n > 192`` or ``block_size > 32`` with:
   - Single-CTA 1-kernel shared-memory histogram + prefix scan + scatter for
     ``n <= 4096`` (all decode batches ``C=32..512``), and
   - 3-kernel multi-CTA partitioned histogram + prefix + scatter for
     ``n > 4096`` (prefill up to ``65536 * 6+`` tokens).
   Supports single and dual ``(block_a, block_b)`` layouts (including
   non-power-of-two Humming tiles like ``72``, ``80``, ``152``) in one pass.

2. :func:`try_v41_fused_gate_router_cuda` — single-kernel fused BF16->FP32
   ``V41Gate`` GEMV + ``sqrt(softplus)`` + bias/VL-bias + deterministic
   left-tie-breaking top-k + normalization + scaling + optional
   ``out_routed_experts`` recording for ``1 <= T <= 8``, ``1 <= E <= 512``,
   ``1 <= topk <= 8`` (returns ``None`` for ``T > 8`` so callers fall back
   to cuBLAS ``RouterGemm`` + ``v41_fused_router``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import stat
import sys
import tempfile
import threading
from types import ModuleType

import torch

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_MIN_CAPABILITY = (8, 0)
_MAX_EXPERTS = 512
_MAX_TOPK = 8
_GATE_MAX_TOKENS = 8
_SMALL_ALIGN_MAX_N = 4096

_THREAD_LOCK = threading.Lock()
_EXT_CACHE: dict[tuple[int, int], ModuleType] = {}
_EXT_FAILED: set[tuple[int, int]] = set()
_GATE_SCRATCH_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

_CUDA_SRC = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>
#include <climits>

namespace {

constexpr int kMaxExperts = 512;
constexpr int kMaxGateTokens = 8;

__device__ __forceinline__ void fill_int32_strided(
    int32_t* __restrict__ ptr, int count, int32_t val, int tid, int stride) {
  // Fast int4 bulk fill when 16-byte aligned (true for PyTorch allocations).
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    int64_t vec_count = static_cast<int64_t>(count) >> 2;
    int4* vptr = reinterpret_cast<int4*>(ptr);
    int4 vval = make_int4(val, val, val, val);
    for (int64_t i = tid; i < vec_count; i += stride) {
      vptr[i] = vval;
    }
    int64_t tail_start = vec_count << 2;
    for (int64_t i = tail_start + tid; i < count; i += stride) {
      ptr[i] = val;
    }
  } else {
    for (int64_t i = tid; i < count; i += stride) {
      ptr[i] = val;
    }
  }
}

__device__ __forceinline__ int block_exclusive_scan_512(
    int val, int* __restrict__ warp_totals, int& total_out) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int x = val;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int up = __shfl_up_sync(0xFFFFFFFFu, x, off);
    if (lane >= off) x += up;
  }
  if (lane == 31) warp_totals[warp] = x;
  __syncthreads();

  if (warp == 0) {
    int w = (lane < 16) ? warp_totals[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int up = __shfl_up_sync(0xFFFFFFFFu, w, off);
      if (lane >= off) w += up;
    }
    if (lane < 16) warp_totals[lane] = w;
  }
  __syncthreads();

  int warp_prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
  total_out = warp_totals[15];
  __syncthreads();
  return warp_prefix + x - val;
}

// ---------------------------------------------------------------------------
// 1A. Single-CTA fused MoE block alignment for 1 <= n <= 4096, 1 <= E <= 512.
// ---------------------------------------------------------------------------
template <bool DUAL>
__global__ void moe_align_small_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids_a,
    int32_t* __restrict__ expert_ids_a,
    int32_t* __restrict__ num_padded_a,
    int32_t* __restrict__ sorted_ids_b,
    int32_t* __restrict__ expert_ids_b,
    int32_t* __restrict__ num_padded_b,
    int n,
    int num_experts,
    int block_a,
    int max_blk_a,
    int max_padded_a,
    int block_b,
    int max_blk_b,
    int max_padded_b) {
  __shared__ int counts[kMaxExperts];
  __shared__ int starts_a[kMaxExperts];
  __shared__ int starts_b[kMaxExperts];
  __shared__ int warp_totals[16];
  __shared__ __align__(16) unsigned char warp_counts[16][kMaxExperts];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  counts[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += 512) {
    int e = __ldg(topk_ids + i);
    if ((unsigned)e < (unsigned)num_experts) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  // Both block counts fit in 16 bits (each sum <= n). One scan serves both.
  const int c = counts[tid];
  const int ba = (c + block_a - 1) / block_a;
  const int bb = DUAL ? (c + block_b - 1) / block_b : 0;
  int totals;
  const int pref = block_exclusive_scan_512(ba | (bb << 16), warp_totals, totals);
  const int pref_a = pref & 65535;
  const int total_ba = totals & 65535;

  if (tid < num_experts) {
    starts_a[tid] = pref_a * block_a;
    for (int b = 0; b < ba; ++b) {
      expert_ids_a[pref_a + b] = tid;
    }
  }
  if (tid == 0) {
    num_padded_a[0] = total_ba * block_a;
  }
  for (int b = total_ba + tid; b < max_blk_a; b += 512) {
    expert_ids_a[b] = -1;
  }
  fill_int32_strided(sorted_ids_a, max_padded_a, n, tid, 512);

  if constexpr (DUAL) {
    const int pref_b = pref >> 16;
    const int total_bb = totals >> 16;
    if (tid < num_experts) {
      starts_b[tid] = pref_b * block_b;
      for (int b = 0; b < bb; ++b) {
        expert_ids_b[pref_b + b] = tid;
      }
    }
    if (tid == 0) {
      num_padded_b[0] = total_bb * block_b;
    }
    for (int b = total_bb + tid; b < max_blk_b; b += 512) {
      expert_ids_b[b] = -1;
    }
    fill_int32_strided(sorted_ids_b, max_padded_b, n, tid, 512);
  }
  // One match per warp/expert, then count earlier warps and earlier lanes.
  // The same rank serves both layouts. For >512 slots advance both bases
  // between tiles, after all readers have consumed the previous bases.
  for (int base = 0; base < n; base += 512) {
    const int i = base + tid;
    const int e = i < n ? __ldg(topk_ids + i) : -1;
    reinterpret_cast<int4*>(warp_counts)[tid] = make_int4(0, 0, 0, 0);
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    __syncthreads();
    const bool valid = (unsigned)e < (unsigned)num_experts;
    int rank = __popc(peers & ((1u << lane) - 1));
    if (valid && !rank) warp_counts[warp][e] = __popc(peers);
    __syncthreads();
    if (valid) {
      #pragma unroll
      for (int w = 0; w < 15; ++w)
        if (w < warp) rank += warp_counts[w][e];
      sorted_ids_a[starts_a[e] + rank] = i;
      if constexpr (DUAL) sorted_ids_b[starts_b[e] + rank] = i;
    }
    if (base + 512 < n) {
      int advance = 0;
      #pragma unroll
      for (int w = 0; w < 16; ++w) advance += warp_counts[w][tid];
      __syncthreads();
      if (tid < num_experts) {
        starts_a[tid] += advance;
        if constexpr (DUAL) starts_b[tid] += advance;
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// 1B. Multi-CTA partitioned MoE block alignment for n > 4096, 1 <= E <= 512.
// ---------------------------------------------------------------------------
template <bool DUAL>
__global__ void moe_align_hist_fill_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ part_counts,
    int32_t* __restrict__ sorted_ids_a,
    int32_t* __restrict__ sorted_ids_b,
    int n,
    int num_experts,
    int num_parts,
    int max_padded_a,
    int max_padded_b) {
  __shared__ int smem_cnt[kMaxExperts];
  const int tid = threadIdx.x;  // 0..255
  const int p = blockIdx.x;

  smem_cnt[tid] = 0;
  smem_cnt[tid + 256] = 0;
  __syncthreads();

  const int64_t chunk = (static_cast<int64_t>(n) + num_parts - 1) / num_parts;
  const int64_t start = static_cast<int64_t>(p) * chunk;
  const int64_t end = (start + chunk < n) ? (start + chunk) : n;
  for (int64_t i = start + tid; i < end; i += 256) {
    int e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&smem_cnt[e], 1);
    }
  }
  __syncthreads();

  int32_t* row = part_counts + static_cast<size_t>(p) * num_experts;
  if (tid < num_experts) row[tid] = smem_cnt[tid];
  if (tid + 256 < num_experts) row[tid + 256] = smem_cnt[tid + 256];

  // Collaboratively initialize sorted_ids sentinels across all P CTAs.
  const int gtid = p * 256 + tid;
  const int gstride = num_parts * 256;
  fill_int32_strided(sorted_ids_a, max_padded_a, n, gtid, gstride);
  if constexpr (DUAL) {
    fill_int32_strided(sorted_ids_b, max_padded_b, n, gtid, gstride);
  }
}

template <bool DUAL>
__global__ void moe_align_prefix_kernel(
    int32_t* __restrict__ part_counts,
    int32_t* __restrict__ expert_base_a,
    int32_t* __restrict__ expert_ids_a,
    int32_t* __restrict__ num_padded_a,
    int32_t* __restrict__ expert_base_b,
    int32_t* __restrict__ expert_ids_b,
    int32_t* __restrict__ num_padded_b,
    int num_experts,
    int num_parts,
    int block_a,
    int max_blk_a,
    int block_b,
    int max_blk_b) {
  __shared__ int warp_totals[16];
  const int tid = threadIdx.x;  // 0..511

  int total_e = 0;
  if (tid < num_experts) {
    for (int p = 0; p < num_parts; ++p) {
      size_t idx = static_cast<size_t>(p) * num_experts + tid;
      int c = part_counts[idx];
      part_counts[idx] = total_e;
      total_e += c;
    }
  }

  const int ba = (tid < num_experts && total_e > 0)
                     ? static_cast<int>((static_cast<int64_t>(total_e) + block_a - 1) / block_a)
                     : 0;
  int total_ba = 0;
  const int pref_a = block_exclusive_scan_512(ba, warp_totals, total_ba);

  if (tid < num_experts) {
    expert_base_a[tid] = pref_a * block_a;
    for (int b = 0; b < ba; ++b) {
      expert_ids_a[pref_a + b] = tid;
    }
  }
  if (tid == 0) {
    num_padded_a[0] = total_ba * block_a;
  }
  for (int64_t b = static_cast<int64_t>(total_ba) + tid; b < max_blk_a; b += 512) {
    expert_ids_a[b] = -1;
  }

  if constexpr (DUAL) {
    const int bb = (tid < num_experts && total_e > 0)
                       ? static_cast<int>((static_cast<int64_t>(total_e) + block_b - 1) / block_b)
                       : 0;
    int total_bb = 0;
    const int pref_b = block_exclusive_scan_512(bb, warp_totals, total_bb);
    if (tid < num_experts) {
      expert_base_b[tid] = pref_b * block_b;
      for (int b = 0; b < bb; ++b) {
        expert_ids_b[pref_b + b] = tid;
      }
    }
    if (tid == 0) {
      num_padded_b[0] = total_bb * block_b;
    }
    for (int64_t b = static_cast<int64_t>(total_bb) + tid; b < max_blk_b; b += 512) {
      expert_ids_b[b] = -1;
    }
  }
}

template <bool DUAL>
__global__ void moe_align_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ part_offsets,
    const int32_t* __restrict__ expert_base_a,
    const int32_t* __restrict__ expert_base_b,
    int32_t* __restrict__ sorted_ids_a,
    int32_t* __restrict__ sorted_ids_b,
    int n,
    int num_experts,
    int num_parts) {
  __shared__ int smem_off_a[kMaxExperts];
  __shared__ int smem_off_b[kMaxExperts];
  const int tid = threadIdx.x;  // 0..255
  const int p = blockIdx.x;

  const int32_t* po = part_offsets + static_cast<size_t>(p) * num_experts;
  if (tid < num_experts) {
    int off = __ldg(po + tid);
    smem_off_a[tid] = __ldg(expert_base_a + tid) + off;
    if constexpr (DUAL) smem_off_b[tid] = __ldg(expert_base_b + tid) + off;
  }
  if (tid + 256 < num_experts) {
    int e2 = tid + 256;
    int off2 = __ldg(po + e2);
    smem_off_a[e2] = __ldg(expert_base_a + e2) + off2;
    if constexpr (DUAL) smem_off_b[e2] = __ldg(expert_base_b + e2) + off2;
  }
  __syncthreads();

  const int64_t chunk = (static_cast<int64_t>(n) + num_parts - 1) / num_parts;
  const int64_t start = static_cast<int64_t>(p) * chunk;
  const int64_t end = (start + chunk < n) ? (start + chunk) : n;
  for (int64_t i = start + tid; i < end; i += 256) {
    int e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      int pa = atomicAdd(&smem_off_a[e], 1);
      sorted_ids_a[pa] = static_cast<int32_t>(i);
      if constexpr (DUAL) {
        int pb = atomicAdd(&smem_off_b[e], 1);
        sorted_ids_b[pb] = static_cast<int32_t>(i);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Single-kernel BF16->FP32 V41Gate GEMV + sqrt(softplus) + bias
//    + deterministic left-tie-breaking top-k for 1 <= T <= 8, 1 <= E <= 512,
//    1 <= topk <= 8, H % 16 == 0.
//    Uses 1 expert row per CTA with 8 warps (256 threads) cooperating across K
//    via 128-bit uint4 loads (~2.5 iterations for H=5120) and a single GPU-
//    scoped atomic counter so the last CTA runs parallel warp-register top-k.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float load_global_cg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

template <int TM, bool HAS_VL>
__global__ __launch_bounds__(256) void v41_fused_gate_router_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const uint8_t* __restrict__ img_mask,
    float* __restrict__ scratch_scores,
    float* __restrict__ scratch_biased,
    uint32_t* __restrict__ done_counter,
    float* __restrict__ out_w,
    int32_t* __restrict__ out_ids_i32,
    int64_t* __restrict__ out_ids_i64,
    void* __restrict__ out_re_ptr,
    int E,
    int H,
    int topk,
    bool norm_topk,
    bool out_i64,
    int64_t stride_x_t,
    int64_t stride_im_t,
    int64_t stride_re_t,
    int64_t stride_re_l,
    int64_t stride_re_k,
    int layer_id,
    int re_type,  // 0=none, 1=uint16, 2=int32, 3=int64
    float route_scale,
    float eps) {
  // 256 threads = 8 warps. Grid = (E,). Each CTA computes 1 expert row e.
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int e = blockIdx.x;

  const int k_u4 = H >> 3;
  const int64_t x_stride_u4 = stride_x_t >> 3;
  const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * H);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

  float acc[TM];
  #pragma unroll
  for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 256) {
    uint4 wv = __ldg(w_row + ku);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf0 = __bfloat1622float2(wp[0]);
    float2 wf1 = __bfloat1622float2(wp[1]);
    float2 wf2 = __bfloat1622float2(wp[2]);
    float2 wf3 = __bfloat1622float2(wp[3]);
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * x_stride_u4 + ku);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float2 xf0 = __bfloat1622float2(xp[0]);
      float2 xf1 = __bfloat1622float2(xp[1]);
      float2 xf2 = __bfloat1622float2(xp[2]);
      float2 xf3 = __bfloat1622float2(xp[3]);
      acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
      acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
      acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
      acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
      acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
      acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
      acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
      acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
    }
  }

  __shared__ float smem_red[TM][8];
  __shared__ int is_last;

  #pragma unroll
  for (int m = 0; m < TM; ++m) {
    float v = acc[m];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) {
      smem_red[m][warp_id] = v;
    }
  }
  __syncthreads();

  if (warp_id == 0 && lane < 8) {
    const float b_txt = __ldg(bias + e);
    const float b_vl = HAS_VL ? __ldg(bias_vl + e) : b_txt;
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      float v = smem_red[m][lane];
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFu, v, off);
      }
      if (lane == 0) {
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        float sc = sqrtf(sp);
        float b = b_txt;
        if constexpr (HAS_VL) {
          if (__ldg(img_mask + static_cast<int64_t>(m) * stride_im_t) != 0) {
            b = b_vl;
          }
        }
        scratch_scores[m * kMaxExperts + e] = sc;
        scratch_biased[m * kMaxExperts + e] = sc + b;
      }
    }
  }

  // Only thread 0 wrote scratch_scores/scratch_biased for this CTA, so a single
  // GPU-scoped release fence + atomic increment orders all CTA outputs without
  // an extra __syncthreads().
  if (tid == 0) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    unsigned int old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old)
                 : "l"(done_counter)
                 : "memory");
    if (old == static_cast<unsigned int>(gridDim.x - 1)) {
      is_last = 1;
      *done_counter = 0u;
    } else {
      is_last = 0;
    }
  }
  __syncthreads();

  if (!is_last) return;

  // Warps 0..TM-1 handle all T tokens in parallel (1 warp per token).
  const int m = warp_id;
  if (m < TM) {
    const float* sc_row = scratch_scores + m * kMaxExperts;
    const float* bi_row = scratch_biased + m * kMaxExperts;

    float local_bi[16];
    float local_sc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      int ei = lane + (j << 5);
      if (ei < E) {
        local_bi[j] = load_global_cg(bi_row + ei);
        local_sc[j] = load_global_cg(sc_row + ei);
      } else {
        local_bi[j] = -INFINITY;
        local_sc[j] = 0.0f;
      }
    }

    float my_w = 0.0f;
    int my_i = 0;
    float sum_w = 0.0f;

    for (int k = 0; k < topk; ++k) {
      float best_v = -INFINITY;
      int best_e = E;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        int ei = lane + (j << 5);
        float v = local_bi[j];
        if (v > best_v || (v == best_v && ei < best_e)) {
          best_v = v;
          best_e = ei;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
        if (ov > best_v || (ov == best_v && oe < best_e)) {
          best_v = ov;
          best_e = oe;
        }
      }
      const int owner_lane = best_e & 31;
      const int owner_j = best_e >> 5;
      float owner_sc = 0.0f;
      if (lane == owner_lane) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (j == owner_j) {
            owner_sc = local_sc[j];
            local_bi[j] = -INFINITY;
          }
        }
      }
      float win_sc = __shfl_sync(0xFFFFFFFFu, owner_sc, owner_lane);
      sum_w += win_sc;
      if (lane == k) {
        my_w = win_sc;
        my_i = best_e;
      }
    }

    if (lane < topk) {
      float w = my_w;
      if (norm_topk && topk > 1) {
        w = w / (sum_w + eps);
      }
      w *= route_scale;
      out_w[m * topk + lane] = w;
      if (out_i64) {
        out_ids_i64[m * topk + lane] = static_cast<int64_t>(my_i);
      } else {
        out_ids_i32[m * topk + lane] = my_i;
      }
      if (re_type != 0) {
        int64_t re_off = static_cast<int64_t>(m) * stride_re_t +
                         static_cast<int64_t>(layer_id) * stride_re_l +
                         static_cast<int64_t>(lane) * stride_re_k;
        if (re_type == 1) {
          reinterpret_cast<uint16_t*>(out_re_ptr)[re_off] = static_cast<uint16_t>(my_i);
        } else if (re_type == 2) {
          reinterpret_cast<int32_t*>(out_re_ptr)[re_off] = my_i;
        } else if (re_type == 3) {
          reinterpret_cast<int64_t*>(out_re_ptr)[re_off] = static_cast<int64_t>(my_i);
        }
      }
    }
  }
}

}  // namespace

void moe_align_block_size(
    torch::Tensor topk_ids,
    torch::Tensor sorted_ids_a,
    torch::Tensor expert_ids_a,
    torch::Tensor num_padded_a,
    torch::Tensor sorted_ids_b,
    torch::Tensor expert_ids_b,
    torch::Tensor num_padded_b,
    torch::Tensor workspace,
    int num_experts,
    int block_a,
    int block_b,
    bool dual) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == torch::kInt32,
              "topk_ids must be contiguous CUDA int32");
  TORCH_CHECK(num_experts >= 1 && num_experts <= kMaxExperts,
              "num_experts must be in [1, 512], got ", num_experts);
  TORCH_CHECK(block_a >= 1 && block_b >= 1, "block sizes must be >= 1");

  TORCH_CHECK(topk_ids.numel() <= INT_MAX && sorted_ids_a.numel() <= INT_MAX &&
              expert_ids_a.numel() <= INT_MAX && sorted_ids_b.numel() <= INT_MAX &&
              expert_ids_b.numel() <= INT_MAX, "MoE alignment exceeds INT_MAX slots or block capacity");
  const int n = static_cast<int>(topk_ids.numel());
  if (n == 0) return;

  c10::cuda::CUDAGuard device_guard(topk_ids.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(topk_ids.device().index()).stream();

  const int32_t* topk_p = topk_ids.data_ptr<int32_t>();
  int32_t* sa_p = sorted_ids_a.data_ptr<int32_t>();
  int32_t* ea_p = expert_ids_a.data_ptr<int32_t>();
  int32_t* na_p = num_padded_a.data_ptr<int32_t>();
  int32_t* sb_p = dual ? sorted_ids_b.data_ptr<int32_t>() : sa_p;
  int32_t* eb_p = dual ? expert_ids_b.data_ptr<int32_t>() : ea_p;
  int32_t* nb_p = dual ? num_padded_b.data_ptr<int32_t>() : na_p;

  const int max_padded_a = static_cast<int>(sorted_ids_a.numel());
  const int max_blk_a = static_cast<int>(expert_ids_a.numel());
  const int max_padded_b = dual ? static_cast<int>(sorted_ids_b.numel()) : max_padded_a;
  const int max_blk_b = dual ? static_cast<int>(expert_ids_b.numel()) : max_blk_a;

  if (n <= 4096) {
    if (dual) {
      moe_align_small_kernel<true><<<1, 512, 0, stream>>>(
          topk_p, sa_p, ea_p, na_p, sb_p, eb_p, nb_p,
          n, num_experts, block_a, max_blk_a, max_padded_a, block_b, max_blk_b, max_padded_b);
    } else {
      moe_align_small_kernel<false><<<1, 512, 0, stream>>>(
          topk_p, sa_p, ea_p, na_p, sb_p, eb_p, nb_p,
          n, num_experts, block_a, max_blk_a, max_padded_a, block_b, max_blk_b, max_padded_b);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int64_t parts64 = (static_cast<int64_t>(n) + 1023) / 1024;
  int num_parts = static_cast<int>(parts64 > 64 ? 64 : (parts64 < 1 ? 1 : parts64));
  TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.scalar_type() == torch::kInt32 &&
              workspace.numel() >= static_cast<int64_t>(num_parts + 2) * num_experts,
              "workspace too small for moe_align_block_size");

  int32_t* part_counts = workspace.data_ptr<int32_t>();
  int32_t* base_a = part_counts + static_cast<size_t>(num_parts) * num_experts;
  int32_t* base_b = base_a + num_experts;

  if (dual) {
    moe_align_hist_fill_kernel<true><<<num_parts, 256, 0, stream>>>(
        topk_p, part_counts, sa_p, sb_p, n, num_experts, num_parts, max_padded_a, max_padded_b);
    moe_align_prefix_kernel<true><<<1, 512, 0, stream>>>(
        part_counts, base_a, ea_p, na_p, base_b, eb_p, nb_p,
        num_experts, num_parts, block_a, max_blk_a, block_b, max_blk_b);
    moe_align_scatter_kernel<true><<<num_parts, 256, 0, stream>>>(
        topk_p, part_counts, base_a, base_b, sa_p, sb_p, n, num_experts, num_parts);
  } else {
    moe_align_hist_fill_kernel<false><<<num_parts, 256, 0, stream>>>(
        topk_p, part_counts, sa_p, sb_p, n, num_experts, num_parts, max_padded_a, max_padded_b);
    moe_align_prefix_kernel<false><<<1, 512, 0, stream>>>(
        part_counts, base_a, ea_p, na_p, base_b, eb_p, nb_p,
        num_experts, num_parts, block_a, max_blk_a, block_b, max_blk_b);
    moe_align_scatter_kernel<false><<<num_parts, 256, 0, stream>>>(
        topk_p, part_counts, base_a, base_b, sa_p, sb_p, n, num_experts, num_parts);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void v41_fused_gate_router_launch(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bias_vl,
    torch::Tensor img_mask,
    torch::Tensor scratch_scores,
    torch::Tensor scratch_biased,
    torch::Tensor done_counter,
    torch::Tensor out_w,
    torch::Tensor out_ids,
    torch::Tensor out_re,
    int topk,
    bool has_vl,
    bool norm_topk,
    bool has_out_re,
    int layer_id,
    int re_type,
    int64_t stride_re_t,
    int64_t stride_re_l,
    int64_t stride_re_k,
    float route_scale,
    float eps) {
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "x and weight must be 2D");
  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E = static_cast<int>(weight.size(0));
  TORCH_CHECK(T >= 1 && T <= kMaxGateTokens, "T must be in [1, 8], got ", T);
  TORCH_CHECK(E >= 1 && E <= kMaxExperts, "E must be in [1, 512], got ", E);
  TORCH_CHECK(H > 0 && (H % 16) == 0 && weight.size(1) == H, "H must be positive multiple of 16");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
              "x and weight must be bfloat16");
  TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 8) == 0 && weight.is_contiguous(),
              "x and weight must satisfy 16B alignment");

  c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  const float* bp = bias.data_ptr<float>();
  const float* bvl_p = has_vl ? bias_vl.data_ptr<float>() : bp;
  const uint8_t* im_p = has_vl ? reinterpret_cast<const uint8_t*>(img_mask.data_ptr()) : nullptr;
  const int64_t stride_im_t = has_vl ? img_mask.stride(0) : 0;

  float* sc_p = scratch_scores.data_ptr<float>();
  float* bi_p = scratch_biased.data_ptr<float>();
  uint32_t* cnt_p = reinterpret_cast<uint32_t*>(done_counter.data_ptr<int32_t>());
  float* ow_p = out_w.data_ptr<float>();
  const bool out_i64 = (out_ids.scalar_type() == torch::kInt64);
  int32_t* oi32_p = out_i64 ? nullptr : out_ids.data_ptr<int32_t>();
  int64_t* oi64_p = out_i64 ? out_ids.data_ptr<int64_t>() : nullptr;
  void* ore_p = has_out_re ? out_re.data_ptr() : nullptr;

  #define LAUNCH_GATE(TM, VL) do {                                                      \
    v41_fused_gate_router_kernel<TM, VL><<<E, 256, 0, stream>>>(                        \
        xp, wp, bp, bvl_p, im_p, sc_p, bi_p, cnt_p, ow_p, oi32_p, oi64_p, ore_p,        \
        E, H, topk, norm_topk, out_i64, x.stride(0), stride_im_t, stride_re_t,          \
        stride_re_l, stride_re_k, layer_id, has_out_re ? re_type : 0, route_scale, eps);\
  } while (0)

  #define DISPATCH_VL(TM) do {    \
    if (has_vl) {                 \
      LAUNCH_GATE(TM, true);      \
    } else {                      \
      LAUNCH_GATE(TM, false);     \
    }                             \
  } while (0)

  switch (T) {
    case 1: DISPATCH_VL(1); break;
    case 2: DISPATCH_VL(2); break;
    case 3: DISPATCH_VL(3); break;
    case 4: DISPATCH_VL(4); break;
    case 5: DISPATCH_VL(5); break;
    case 6: DISPATCH_VL(6); break;
    case 7: DISPATCH_VL(7); break;
    case 8: DISPATCH_VL(8); break;
  }

  #undef LAUNCH_GATE
  #undef DISPATCH_VL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 128 threads consume 1024 contiguous features per CTA. Accumulate in slot
// order, masking invalid routes before reading potentially unwritten rows.
template<bool SHARED>
__global__ void weighted_sum_bf16(const uint4* x, const float* weights, const int* ids,
                                  const uint4* shared, uint4* out, int experts, int width) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * 128 + threadIdx.x;
  float acc[8] = {};
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int slot = row * 6 + k;
    if ((unsigned)ids[slot] < (unsigned)experts) {
      uint4 v = x[slot * width + col];
      const float w = weights[slot];
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[j] = fmaf(__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[j]), w, acc[j]);
    }
  }
  uint4 result;
  if constexpr (SHARED) result = shared[row * width + col];
  auto* vals = reinterpret_cast<__nv_bfloat16*>(&result);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if constexpr (SHARED) acc[j] += __bfloat162float(vals[j]);
    vals[j] = __float2bfloat16_rn(acc[j]);
  }
  out[row * width + col] = result;
}

void weighted_sum(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor sh,
                  torch::Tensor out, int experts, bool has_shared) {
  c10::cuda::CUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  dim3 grid(x.size(2) / 1024, x.size(0));
  const int width = x.size(2) / 8;
  auto* xp = reinterpret_cast<uint4*>(x.data_ptr());
  auto* sp = reinterpret_cast<uint4*>(sh.data_ptr());
  auto* op = reinterpret_cast<uint4*>(out.data_ptr());
  if (has_shared)
    weighted_sum_bf16<true><<<grid,128,0,stream>>>(xp,w.data_ptr<float>(),ids.data_ptr<int>(),sp,op,experts,width);
  else
    weighted_sum_bf16<false><<<grid,128,0,stream>>>(xp,w.data_ptr<float>(),ids.data_ptr<int>(),sp,op,experts,width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("weighted_sum", &weighted_sum);
  m.def("moe_align_block_size", &moe_align_block_size, "Fused CUDA MoE block alignment (single/dual)");
  m.def("v41_fused_gate_router_launch", &v41_fused_gate_router_launch, "Fused CUDA V4.1 gate GEMV + router");
}
"""


def _source_hash() -> str:
    """Compute a content hash of the V4.1 CUDA router source and toolchain."""
    h = hashlib.sha256()
    h.update(_CUDA_SRC.encode('utf-8'))
    h.update(f'|torch={torch.__version__}|cuda={torch.version.cuda}|py={sys.version_info[0]}.{sys.version_info[1]}'
             .encode())
    return h.hexdigest()[:8]


def _get_cache_root() -> str:
    """Return the per-user JIT extension cache root for the V4.1 CUDA
    router."""
    uid = os.getuid() if hasattr(os, 'getuid') else 0
    ext_dir = os.environ.get('TORCH_EXTENSIONS_DIR', '').strip()
    if ext_dir:
        return os.path.join(ext_dir, f'lmdeploy_{uid}')
    xdg_cache = os.environ.get('XDG_CACHE_HOME', '').strip()
    if xdg_cache:
        return os.path.join(xdg_cache, 'lmdeploy')
    return os.path.join(tempfile.gettempdir(), f'lmdeploy_{uid}')


def _verify_owned_dir(path: str) -> None:
    """Verify that a router cache directory is a real user-owned directory."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f'Cache directory is not a regular directory: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache directory {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f'Cache directory {path} is group/world-writable (mode={oct(st.st_mode)})')


def _verify_owned_file(path: str) -> None:
    """Verify that a compiled router shared library is a regular user-owned
    file."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f'Cache file is not a regular file: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache file {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f'Cache file {path} is group/world-writable (mode={oct(st.st_mode)})')


def _ensure_private_dir(path: str) -> None:
    """Create a private owner-only cache directory hierarchy for router
    builds."""
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    _verify_owned_dir(path)
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f'Cache directory is not a regular directory: {path}')
        if hasattr(os, 'getuid') and st.st_uid != os.getuid():
            raise PermissionError(f'Cache directory {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
        if (st.st_mode & 0o022) != 0:
            raise PermissionError(f'Cache directory {path} is group/world-writable (mode={oct(st.st_mode)})')
        if (st.st_mode & 0o777) != 0o700 and hasattr(os, 'fchmod'):
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _harden_new_file(path: str, mode: int) -> None:
    """Verify ownership and set restrictive permissions on a router build
    file."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f'Cache file is not a regular file: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache file {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise PermissionError(f'Cache file is not a regular file: {path}')
        if hasattr(os, 'getuid') and fst.st_uid != os.getuid():
            raise PermissionError(f'Cache file {path} is owned by uid {fst.st_uid}, expected {os.getuid()}')
        if hasattr(os, 'fchmod'):
            os.fchmod(fd, mode)
    finally:
        os.close(fd)
    _verify_owned_file(path)


def _get_build_dir_and_name(arch: tuple[int, int]) -> tuple[str, str]:
    """Build the SM-tagged build directory and module name for the CUDA
    router."""
    major, minor = arch
    sha8 = _source_hash()
    tag = f'sm{major}{minor}_{sha8}'
    return os.path.join(_get_cache_root(), f'lmdeploy_v41_router_{tag}'), f'_lmdeploy_v41_router_{tag}'


def _import_so(ext_name: str, so_path: str) -> ModuleType:
    """Import a verified compiled CUDA router shared library as a module."""
    _verify_owned_file(so_path)
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to create module spec for {so_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _try_load_ready(cache_root: str, build_dir: str, ext_name: str) -> ModuleType | None:
    """Attempt to load a pre-built CUDA router extension from cache."""
    if not os.path.lexists(cache_root):
        return None
    _verify_owned_dir(cache_root)
    if not os.path.lexists(build_dir):
        return None
    _verify_owned_dir(build_dir)
    ready_path = os.path.join(build_dir, '.ready')
    if not os.path.lexists(ready_path):
        return None
    _verify_owned_file(ready_path)
    try:
        with open(ready_path, encoding='utf-8') as f:
            so_name = f.read().strip()
        if not so_name or os.path.basename(so_name) != so_name:
            return None
        so_path = os.path.join(build_dir, so_name)
        if not os.path.lexists(so_path):
            return None
        return _import_so(ext_name, so_path)
    except FileNotFoundError:
        return None


def _resolve_arch(device: torch.device | str | int | None = None) -> tuple[int, int] | None:
    """Resolve the CUDA SM capability tuple for the requested device."""
    if not torch.cuda.is_available():
        return None
    if device is None:
        cap = torch.cuda.get_device_capability()
    else:
        dev = torch.device(device)
        if dev.type != 'cuda':
            return None
        cap = torch.cuda.get_device_capability(dev)
    return (int(cap[0]), int(cap[1]))


def _load_extension(device: torch.device | str | int | None = None, *, allow_build: bool = True) -> ModuleType | None:
    """Load or JIT-compile the V4.1 fused routing and weighted-sum
    extension."""
    arch = _resolve_arch(device)
    if arch is None or arch < _MIN_CAPABILITY:
        return None
    cached = _EXT_CACHE.get(arch)
    if cached is not None:
        return cached
    if arch in _EXT_FAILED or not allow_build:
        return None

    with _THREAD_LOCK:
        cached = _EXT_CACHE.get(arch)
        if cached is not None:
            return cached
        if arch in _EXT_FAILED:
            return None

        cache_root = _get_cache_root()
        build_dir, ext_name = _get_build_dir_and_name(arch)
        try:
            mod = _try_load_ready(cache_root, build_dir, ext_name)
            if mod is not None:
                _EXT_CACHE[arch] = mod
                return mod

            try:
                import fcntl
            except ImportError:
                fcntl = None

            _ensure_private_dir(cache_root)
            _ensure_private_dir(build_dir)

            lock_path = os.path.join(build_dir, '.lock')
            lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
            lock_fd = os.open(lock_path, lock_flags, 0o600)
            try:
                _verify_owned_file(lock_path)
                if fcntl is not None:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)

                mod = _try_load_ready(cache_root, build_dir, ext_name)
                if mod is None:
                    from torch.utils.cpp_extension import load_inline

                    major, minor = arch
                    mod = load_inline(
                        name=ext_name,
                        cpp_sources='',
                        cuda_sources=_CUDA_SRC,
                        extra_cuda_cflags=[
                            '-O3',
                            f'-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}',
                        ],
                        build_directory=build_dir,
                        verbose=False,
                        with_cuda=True,
                    )
                    so_file = getattr(mod, '__file__', None)
                    if not so_file or not os.path.lexists(so_file):
                        raise RuntimeError(f'load_inline did not produce a shared library for {ext_name}')
                    _harden_new_file(so_file, 0o700)
                    ready_path = os.path.join(build_dir, '.ready')
                    tmp_path = f'{ready_path}.tmp.{os.getpid()}.{threading.get_ident()}'
                    tmp_flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
                    fd = os.open(tmp_path, tmp_flags, 0o600)
                    if hasattr(os, 'fchmod'):
                        os.fchmod(fd, 0o600)
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        f.write(os.path.basename(so_file))
                    os.replace(tmp_path, ready_path)
            finally:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

            _EXT_CACHE[arch] = mod
            return mod
        except Exception as exc:
            _EXT_FAILED.add(arch)
            logger.warning(
                'Failed to build/load V4.1 router CUDA extension for sm_%d%d; using fallback: %s',
                arch[0],
                arch[1],
                exc,
            )
            return None


def _gate_scratch_key(device: torch.device) -> tuple[int, int]:
    """Return the cache key identifying per-device and per-stream router
    scratch."""
    dev_idx = (
        device.index
        if device.index is not None
        else (torch.cuda.current_device() if device.type == 'cuda' else 0)
    )
    stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream) if torch.cuda.is_available() else 0
    return (dev_idx, stream_id)


def _get_gate_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Allocate or fetch reusable CUDA scratch buffers for router gating."""
    key = _gate_scratch_key(device)
    cached = _GATE_SCRATCH_CACHE.get(key)
    if cached is not None:
        return cached
    if device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
        scores = torch.empty((_GATE_MAX_TOKENS, _MAX_EXPERTS), dtype=torch.float32, device=device)
        biased = torch.empty((_GATE_MAX_TOKENS, _MAX_EXPERTS), dtype=torch.float32, device=device)
        counter = torch.zeros((1,), dtype=torch.int32, device=device)
        return scores, biased, counter
    with torch.inference_mode(False), torch.no_grad():
        scores = torch.empty((_GATE_MAX_TOKENS, _MAX_EXPERTS), dtype=torch.float32, device=device)
        biased = torch.empty((_GATE_MAX_TOKENS, _MAX_EXPERTS), dtype=torch.float32, device=device)
        counter = torch.zeros((1,), dtype=torch.int32, device=device)
    entry = (scores, biased, counter)
    _GATE_SCRATCH_CACHE[key] = entry
    return entry


def warmup_v41_router_cuda(device: torch.device | str | int | None = None) -> bool:
    """Pre-compile/load the V4.1 router + MoE align CUDA extension and scratch
    buffers."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
    if dev.type != 'cuda':
        return False
    allow_build = not torch.cuda.is_current_stream_capturing()
    ext = _load_extension(dev, allow_build=allow_build)
    if ext is None:
        return False
    _get_gate_scratch(dev)
    return True


def try_weighted_sum_cuda(x, w, ids, shared, out, num_experts) -> bool:
    """Run the fused CUDA MoE top-6 weighted-sum kernel when inputs are
    eligible."""
    t, k, h = x.shape
    sh = out if shared is None else shared
    if (not x.is_cuda or k != 6 or not 128 <= t <= 65535 or not h or h % 1024
            or x.numel() // 8 >= 2**31 or w.shape != (t, k) or ids.shape != (t, k)
            or out.shape != (t, h) or sh.shape != (t, h) or w.dtype != torch.float32 or ids.dtype != torch.int32
            or any(a.dtype != torch.bfloat16 or a.data_ptr() % 16 for a in (x, out, sh))
            or any(a.device != x.device or not a.is_contiguous() for a in (x, w, ids, out, sh))):
        return False
    ext = _load_extension(x.device, allow_build=not torch.cuda.is_current_stream_capturing())
    if ext is None:
        return False
    ext.weighted_sum(x, w, ids, sh, out, num_experts, shared is not None)
    return True


def try_moe_align_block_size_cuda(
    topk_flat: torch.Tensor,
    num_experts: int,
    block_a: int,
    block_b: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    """Single CTA preserves slot order through 4096 slots.

    Larger atomic scatters are unordered.
    """
    if not topk_flat.is_cuda or topk_flat.dtype != torch.int32 or not topk_flat.is_contiguous():
        return None
    if num_experts <= 0 or num_experts > _MAX_EXPERTS or block_a <= 0 or block_b <= 0:
        return None
    n = topk_flat.numel()
    if n > 2**31 - 1 or any((min(n, num_experts) + n // b) * b > 2**31 - 1 for b in (block_a, block_b)):
        raise ValueError('MoE alignment exceeds INT_MAX capacity')
    if n == 0:
        empty_i = torch.empty((0,), dtype=torch.int32, device=topk_flat.device)
        zero_c = torch.zeros((1,), dtype=torch.int32, device=topk_flat.device)
        return (empty_i, empty_i, zero_c), (empty_i, empty_i, zero_c)

    allow_build = not torch.cuda.is_current_stream_capturing()
    ext = _load_extension(topk_flat.device, allow_build=allow_build)
    if ext is None:
        return None

    dev = topk_flat.device
    dual = block_a != block_b

    max_blk_a = min(n, num_experts) + n // block_a
    max_padded_a = max_blk_a * block_a
    max_blk_b = min(n, num_experts) + n // block_b if dual else 0
    max_padded_b = max_blk_b * block_b
    # Round each start to int4 alignment. The views share storage but never overlap.
    ea = (max_padded_a + 3) & ~3
    na = ea + ((max_blk_a + 3) & ~3)
    sb = na + 4
    eb = sb + ((max_padded_b + 3) & ~3)
    nb = eb + ((max_blk_b + 3) & ~3)
    end = nb + 4 if dual else sb
    scratch = (min(64, (n + 1023) // 1024) + 2) * num_experts if n > _SMALL_ALIGN_MAX_N else 0
    buf = torch.empty(end + scratch, dtype=torch.int32, device=dev)
    sorted_ids_a, expert_ids_a, num_padded_a = buf[:max_padded_a], buf[ea:ea + max_blk_a], buf[na:na + 1]
    if dual:
        sorted_ids_b, expert_ids_b, num_padded_b = buf[sb:sb + max_padded_b], buf[eb:eb + max_blk_b], buf[nb:nb + 1]
    else:
        sorted_ids_b, expert_ids_b, num_padded_b = sorted_ids_a, expert_ids_a, num_padded_a
    workspace = buf[end:] if scratch else num_padded_a

    ext.moe_align_block_size(
        topk_flat,
        sorted_ids_a,
        expert_ids_a,
        num_padded_a,
        sorted_ids_b,
        expert_ids_b,
        num_padded_b,
        workspace,
        int(num_experts),
        int(block_a),
        int(block_b),
        bool(dual),
    )
    a = (sorted_ids_a, expert_ids_a, num_padded_a)
    b = (sorted_ids_b, expert_ids_b, num_padded_b) if dual else a
    return a, b


def try_v41_fused_gate_router_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = 6,
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    out_routed_experts: torch.Tensor | None = None,
    layer_id: int = 0,
    ids_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-kernel fused BF16->FP32 V4.1 gate GEMV + ``sqrtsoftplus`` + bias
    + top-k.

    Returns ``(topk_weights, topk_ids)`` for ``1 <= T <= 8`` BF16 inputs and
    weights, or ``None`` if preconditions/extension are unavailable so callers
    can fall back cleanly to ``RouterGemm`` + ``v41_fused_router``.
    """
    if x.ndim != 2 or weight.ndim != 2:
        return None
    num_tokens, hidden = x.shape
    num_experts, w_hidden = weight.shape
    if num_tokens < 1 or num_tokens > _GATE_MAX_TOKENS:
        return None
    if hidden <= 0 or (hidden % 16) != 0 or w_hidden != hidden:
        return None
    if num_experts < 1 or num_experts > _MAX_EXPERTS:
        return None
    if topk < 1 or topk > _MAX_TOPK or topk > num_experts:
        return None
    if ids_dtype not in (torch.int32, torch.int64):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or bias.dtype != torch.float32:
        return None
    if not (x.is_cuda and weight.is_cuda and bias.is_cuda):
        return None
    device = x.device
    if weight.device != device or bias.device != device:
        return None
    if not weight.is_contiguous() or (weight.data_ptr() & 15) != 0:
        return None
    if x.stride(1) != 1 or (x.stride(0) % 8) != 0 or (x.data_ptr() & 15) != 0:
        x = x.contiguous()
        if (x.data_ptr() & 15) != 0:
            return None
    bias_1d = bias.reshape(-1)
    if bias_1d.numel() < num_experts:
        return None
    if not bias_1d.is_contiguous():
        bias_1d = bias_1d.contiguous()

    has_vl = image_mask is not None
    if has_vl:
        if bias_vl is None or bias_vl.dtype != torch.float32 or bias_vl.device != device:
            return None
        bias_vl_1d = bias_vl.reshape(-1)
        if bias_vl_1d.numel() < num_experts:
            return None
        if not bias_vl_1d.is_contiguous():
            bias_vl_1d = bias_vl_1d.contiguous()
        if image_mask.device != device or image_mask.dtype not in (torch.bool, torch.uint8):
            return None
        img_mask_1d = image_mask.reshape(-1)
        if img_mask_1d.numel() < num_tokens:
            return None
    else:
        bias_vl_1d = bias_1d
        img_mask_1d = bias_1d  # unused

    has_out_re = out_routed_experts is not None
    re_type = 0
    stride_re_t = stride_re_l = stride_re_k = 0
    if has_out_re:
        if (
            out_routed_experts.ndim != 3
            or out_routed_experts.device != device
            or not (0 <= int(layer_id) < out_routed_experts.size(1))
            or out_routed_experts.size(0) < num_tokens
            or out_routed_experts.size(2) < topk
        ):
            return None
        if out_routed_experts.dtype == torch.uint16:
            re_type = 1
        elif out_routed_experts.dtype == torch.int32:
            re_type = 2
        elif out_routed_experts.dtype == torch.int64:
            re_type = 3
        else:
            return None
        stride_re_t = int(out_routed_experts.stride(0))
        stride_re_l = int(out_routed_experts.stride(1))
        stride_re_k = int(out_routed_experts.stride(2))
        re_tensor = out_routed_experts
    else:
        re_tensor = bias_1d  # unused

    allow_build = not torch.cuda.is_current_stream_capturing()
    ext = _load_extension(device, allow_build=allow_build)
    if ext is None:
        return None
    scratch = _get_gate_scratch(device)
    if scratch is None:
        return None
    scratch_scores, scratch_biased, done_counter = scratch

    out_w = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    out_ids = torch.empty((num_tokens, topk), dtype=ids_dtype, device=device)

    ext.v41_fused_gate_router_launch(
        x,
        weight,
        bias_1d,
        bias_vl_1d,
        img_mask_1d,
        scratch_scores,
        scratch_biased,
        done_counter,
        out_w,
        out_ids,
        re_tensor,
        int(topk),
        bool(has_vl),
        bool(norm_topk_prob),
        bool(has_out_re),
        int(layer_id),
        int(re_type),
        int(stride_re_t),
        int(stride_re_l),
        int(stride_re_k),
        float(routed_scaling_factor),
        float(eps),
    )
    return out_w, out_ids
