# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast deterministic Hopper top-k selection and fused QSA index expansion."""

from __future__ import annotations

import os
from functools import cache

import torch

from lmdeploy.utils import get_logger

_TOPK = 512
_MAX_SINGLE_CTA_SEQLEN = 16384

_CUDA_SOURCE = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace lmdeploy::qwen4_fast_topk {

constexpr int kTopK = 512;
constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kHistBins = 4096;
constexpr int kMaxTies = 1024;
constexpr int kRadixBins = 256;

struct Tie {
  uint32_t idx;
  uint32_t okey;
};

struct MatchBin {
  uint32_t bin;
  uint32_t above;
  uint32_t equal;
};

__device__ __forceinline__ uint32_t ordered_fp32_key(float sc) {
  uint32_t bits = __float_as_uint(sc);
  if ((bits & 0x7FFFFFFFu) == 0u) {
    bits = 0u;
  }
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t coarse_bin_12(float sc) {
  uint32_t bits = __float_as_uint(sc);
  if ((bits & 0x7FFFFFFFu) == 0u) {
    return 2048u;
  }
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return (bits & 0x80000000u) ? 0u : 4095u;
  }
  __half h = __float2half_rn(sc);
  uint16_t hbits = __half_as_ushort(h);
  uint16_t hkey = (hbits & 0x8000u) ? static_cast<uint16_t>(~hbits)
                                    : static_cast<uint16_t>(hbits | 0x8000u);
  return static_cast<uint32_t>(hkey >> 4);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane, uint32_t v) {
#pragma unroll
  for (uint32_t off = 1; off < 32; off <<= 1) {
    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("redux.sync.add.u32 %0, %1, 0xFFFFFFFF;" : "=r"(r) : "r"(v));
  return r;
#else
#pragma unroll
  for (uint32_t m = 16; m > 0; m >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  }
  return v;
#endif
}

__device__ __forceinline__ void block_prefix_sum_u32(
    uint32_t val, uint32_t* warp_sum, uint32_t& inclusive, uint32_t& total) {
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp = tx >> 5;
  uint32_t winc = warp_inclusive_sum(lane, val);
  if (lane == 31u) warp_sum[warp] = winc;
  __syncthreads();
  uint32_t tmp = (lane < kWarps) ? warp_sum[lane] : 0u;
  uint32_t wsum = warp_reduce_sum(tmp);
  uint32_t prior = 0u;
  // Prefix sum over kWarps (16) lanes.
  uint32_t p = warp_inclusive_sum(lane, tmp);
  prior = __shfl_sync(0xFFFFFFFFu, p - tmp, warp);
  inclusive = prior + winc;
  total = wsum;
}

// Bitonic sort 512 int32s in ascending order in shared memory using warp shuffles for j < 32.
__device__ __forceinline__ void sort_512_asc(int32_t* s_data) {
  const uint32_t tx = threadIdx.x;
  int32_t val = s_data[tx];
#pragma unroll
  for (uint32_t k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
      bool up = ((tx & k) == 0u);
      bool lo = ((tx & j) == 0u);
      if (lo ? ((val > other) == up) : ((other > val) == up)) {
        val = other;
      }
    }
  }
  s_data[tx] = val;
  __syncthreads();

  for (uint32_t k = 64; k <= 512; k <<= 1) {
    for (uint32_t j = k >> 1; j >= 32; j >>= 1) {
      uint32_t ixj = tx ^ j;
      if (ixj > tx) {
        int32_t a = s_data[tx];
        int32_t b = s_data[ixj];
        bool up = ((tx & k) == 0u);
        if ((a > b) == up) {
          s_data[tx] = b;
          s_data[ixj] = a;
        }
      }
      __syncthreads();
    }
    val = s_data[tx];
    bool up = ((tx & k) == 0u);
#pragma unroll
    for (uint32_t j = 16; j > 0; j >>= 1) {
      int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
      bool lo = ((tx & j) == 0u);
      if (lo ? ((val > other) == up) : ((other > val) == up)) {
        val = other;
      }
    }
    s_data[tx] = val;
    __syncthreads();
  }
}

// Bitonic sort up to 1024 Ties by (okey DESC, idx ASC) in shared memory.
__device__ __forceinline__ void sort_ties_1024(Tie* s_ties, uint32_t n) {
  const uint32_t tx = threadIdx.x;
  if (tx + 512u >= n && tx + 512u < 1024u) {
    s_ties[tx + 512u] = {0xFFFFFFFFu, 0u};
  }
  if (tx >= n && tx < 512u) {
    s_ties[tx] = {0xFFFFFFFFu, 0u};
  }
  __syncthreads();

  auto swap_if = [](Tie& a, Tie& b, bool dir_asc) {
    // True if a comes AFTER b in desired order (okey DESC, idx ASC).
    bool a_after_b = (a.okey < b.okey) || (a.okey == b.okey && a.idx > b.idx);
    if (a_after_b == dir_asc) {
      Tie tmp = a;
      a = b;
      b = tmp;
    }
  };

  uint32_t n_pow2 = 1u;
  while (n_pow2 < n) n_pow2 <<= 1;
  if (n_pow2 < 2u) n_pow2 = 2u;

  for (uint32_t k = 2; k <= n_pow2; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      if (j < 512u) {
        // Each thread handles 2 pairs when n_pow2 == 1024, or 1 pair if in range.
        for (uint32_t pass = 0; pass < 2; ++pass) {
          uint32_t i = tx + pass * 512u;
          if (i < n_pow2) {
            uint32_t ixj = i ^ j;
            if (ixj > i) {
              swap_if(s_ties[i], s_ties[ixj], (i & k) == 0u);
            }
          }
        }
      } else {
        // j == 512
        uint32_t ixj = tx ^ j;
        if (ixj < n_pow2) {
          swap_if(s_ties[tx], s_ties[ixj], (tx & k) == 0u);
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void resolve_ties_and_write(
    int32_t* s_out, Tie* s_ties, uint32_t num_ties, uint32_t num_above,
    uint32_t* s_warp_sum) {
  const uint32_t tx = threadIdx.x;
  const uint32_t remain = kTopK - num_above;
  if (num_ties <= 32u) {
    if (tx < 32u) {
      Tie my_tie = (tx < num_ties) ? s_ties[tx] : Tie{0xFFFFFFFFu, 0u};
      // Check against every candidate using full-warp ballot.
      for (uint32_t c = 0; c < num_ties; ++c) {
        Tie target = {__shfl_sync(0xFFFFFFFFu, my_tie.idx, c),
                      __shfl_sync(0xFFFFFFFFu, my_tie.okey, c)};
        bool greater = (tx < num_ties) &&
                       ((my_tie.okey > target.okey) ||
                        (my_tie.okey == target.okey && my_tie.idx < target.idx));
        uint32_t rank = __popc(__ballot_sync(0xFFFFFFFFu, greater));
        if (tx == 0u && rank < remain) {
          s_out[num_above + rank] = static_cast<int32_t>(target.idx);
        }
      }
    }
    __syncthreads();
    return;
  }
  sort_ties_1024(s_ties, num_ties);
  if (tx < remain) {
    s_out[num_above + tx] = static_cast<int32_t>(s_ties[tx].idx);
  }
  __syncthreads();
}

__device__ __forceinline__ void emit_row_output(
    int32_t row, int32_t seqlen, int32_t pos, int32_t ratio, int32_t width,
    bool do_expand, int32_t* s_out, int32_t* out_ptr, int64_t out_stride) {
  const uint32_t tx = threadIdx.x;
  if (!do_expand) {
    out_ptr[int64_t(row) * out_stride + tx] =
        (tx < static_cast<uint32_t>(seqlen)) ? s_out[tx] : -1;
    return;
  }
  int32_t length = pos + 1;
  int32_t vis = length / ratio;
  int32_t selected = min(vis, kTopK) * ratio;
  int32_t tail = length % ratio;
  int32_t count = selected + tail;
  int32_t* row_out = out_ptr + int64_t(row) * out_stride;

  // ratio is always 4 for QSA, and here seqlen > 512 so vis > 512 and selected == 2048.
  int32_t grp = s_out[tx];
  int32_t base = grp * ratio;
  const bool out_aligned16 = (reinterpret_cast<uintptr_t>(row_out) & 15u) == 0u;
  if (out_aligned16 && static_cast<int32_t>(tx) * 4 + 3 < selected) {
    reinterpret_cast<int4*>(row_out)[tx] =
        make_int4(base, base + 1, base + 2, base + 3);
  } else {
    for (int32_t r = 0; r < 4; ++r) {
      int32_t c = static_cast<int32_t>(tx) * 4 + r;
      if (c < width) {
        row_out[c] = (c < selected) ? (base + r) : -1;
      }
    }
  }
  // Tail and trailing pad (for width > 2048, e.g. 2051).
  if (tx < 32u) {
    for (int32_t c = 2048 + static_cast<int32_t>(tx); c < width; c += 32) {
      int32_t t_off = c - selected;
      row_out[c] = (t_off >= 0 && t_off < tail) ? (vis * ratio + t_off) : -1;
    }
    if (tx == 0u) {
      row_out[width] = count;
    }
  }
}

template <int VECS_PER_TILE_MAX, bool DO_EXPAND>
__global__ void __launch_bounds__(kThreads, 4) qsa_single_cta_topk_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ visible,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_ptr,
    int64_t score_stride,
    int64_t out_stride,
    int32_t score_width,
    int32_t ratio,
    int32_t width) {
  const int32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp = tx >> 5;

  int32_t raw_vis = visible[row];
  int32_t seqlen = max(0, min(raw_vis, score_width));
  int32_t pos = DO_EXPAND ? positions[row] : 0;

  if (seqlen <= kTopK) {
    if (!DO_EXPAND) {
      out_ptr[int64_t(row) * out_stride + tx] =
          (static_cast<int32_t>(tx) < seqlen) ? static_cast<int32_t>(tx) : -1;
    } else {
      int32_t length = max(0, pos + 1);
      int32_t vis = length / ratio;
      int32_t selected = min(vis, kTopK) * ratio;
      int32_t count = selected + length % ratio;
      int32_t* row_out = out_ptr + int64_t(row) * out_stride;
      for (int32_t c = static_cast<int32_t>(tx); c < width; c += kThreads) {
        row_out[c] = (c < count) ? c : -1;
      }
      if (tx == 0u) {
        row_out[width] = count;
      }
    }
    return;
  }

  struct Smem {
    alignas(128) uint32_t cnt_gt;
    alignas(128) uint32_t cnt_eq;
    MatchBin match;
    uint32_t warp_sum[kWarps];
    int32_t out_ids[kTopK];
    union {
      uint32_t hist[kHistBins];
      Tie ties[kMaxTies];
      uint32_t radix_hist[kRadixBins];
    };
    uint32_t radix_prefix;
    uint32_t radix_mask;
    int32_t radix_rank;
    int32_t radix_emitted;
    int32_t radix_eq_seen;
  };
  __shared__ Smem smem;

  // Zero histogram: 4096 uint32s / 512 threads = 8 uint32s = 2 uint4s per thread.
  uint4* hist_u4 = reinterpret_cast<uint4*>(smem.hist);
  hist_u4[tx * 2] = make_uint4(0u, 0u, 0u, 0u);
  hist_u4[tx * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
  if (tx == 0u) {
    smem.cnt_gt = 0u;
    smem.cnt_eq = 0u;
  }

  // Load scores in tiles of 2048 elements (4 per thread per tile) for ascending-id order.
  const float* srow = scores + int64_t(row) * score_stride;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(srow) & 15u) == 0u;
  uint32_t okeys[VECS_PER_TILE_MAX * 4];
  uint16_t bins[VECS_PER_TILE_MAX * 4];

  const int32_t num_tiles = (seqlen + 2047) / 2048;
  for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
    if (t >= num_tiles) break;
    int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
    float v0 = -__builtin_huge_valf(), v1 = -__builtin_huge_valf(),
          v2 = -__builtin_huge_valf(), v3 = -__builtin_huge_valf();
    if (base + 3 < seqlen && aligned16) {
      float4 f4 = *reinterpret_cast<const float4*>(srow + base);
      v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
    } else if (base < seqlen) {
      v0 = srow[base];
      if (base + 1 < seqlen) v1 = srow[base + 1];
      if (base + 2 < seqlen) v2 = srow[base + 2];
      if (base + 3 < seqlen) v3 = srow[base + 3];
    }
    okeys[t * 4 + 0] = ordered_fp32_key(v0);
    okeys[t * 4 + 1] = ordered_fp32_key(v1);
    okeys[t * 4 + 2] = ordered_fp32_key(v2);
    okeys[t * 4 + 3] = ordered_fp32_key(v3);
    bins[t * 4 + 0] = static_cast<uint16_t>(coarse_bin_12(v0));
    bins[t * 4 + 1] = static_cast<uint16_t>(coarse_bin_12(v1));
    bins[t * 4 + 2] = static_cast<uint16_t>(coarse_bin_12(v2));
    bins[t * 4 + 3] = static_cast<uint16_t>(coarse_bin_12(v3));
  }
  __syncthreads();

  uint32_t bin2048_cnt = 0u;
  for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
    if (t >= num_tiles) break;
    int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
#pragma unroll
    for (int32_t e = 0; e < 4; ++e) {
      if (base + e < seqlen) {
        uint32_t b = bins[t * 4 + e];
        if (b == 2048u) {
          bin2048_cnt++;
        } else {
          atomicAdd(&smem.hist[b], 1u);
        }
      }
    }
  }
  uint32_t w_b2048 = warp_reduce_sum(bin2048_cnt);
  if (lane == 0u && w_b2048 > 0u) {
    atomicAdd(&smem.hist[2048u], w_b2048);
  }
  __syncthreads();

  // Prefix scan over 4096 bins (8 bins per thread).
  uint32_t local_bins[8];
  uint32_t local_sum = 0u;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    local_bins[i] = smem.hist[tx * 8u + i];
    local_sum += local_bins[i];
  }
  uint32_t inc = 0u, tot = 0u;
  block_prefix_sum_u32(local_sum, smem.warp_sum, inc, tot);
  uint32_t prefix = inc - local_sum;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    prefix += local_bins[i];
    uint32_t above = static_cast<uint32_t>(seqlen) - prefix;
    if (above < static_cast<uint32_t>(kTopK) &&
        above + local_bins[i] >= static_cast<uint32_t>(kTopK)) {
      smem.match = {tx * 8u + i, above, local_bins[i]};
    }
  }
  __syncthreads();

  const uint32_t thr_bin = smem.match.bin;
  const uint32_t num_above = smem.match.above;
  const uint32_t num_equal = smem.match.equal;
  const bool need_tie = (num_above + num_equal > static_cast<uint32_t>(kTopK));

  if (need_tie && num_equal > static_cast<uint32_t>(kMaxTies)) {
    bool has_nonzero_2048 = false;
    if (thr_bin == 2048u) {
      for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
        if (t >= num_tiles) break;
        int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
#pragma unroll
        for (int32_t e = 0; e < 4; ++e) {
          if (base + e < seqlen && bins[t * 4 + e] == 2048u && okeys[t * 4 + e] != 0x80000000u) {
            has_nonzero_2048 = true;
          }
        }
      }
    }
    const bool exact_zero_cutoff = (thr_bin == 2048u) && !__syncthreads_or(has_nonzero_2048);
    // Exact 4-round byte-radix in registers (skipped immediately when thr_bin==2048 is pure 0.0f).
    uint32_t thr_key = 0x80000000u;
    int32_t tie_rank = kTopK - static_cast<int32_t>(num_above);
    if (!exact_zero_cutoff) {
      if (tx == 0u) {
        smem.radix_prefix = 0u;
        smem.radix_mask = 0u;
        smem.radix_rank = kTopK;
      }
      __syncthreads();
      for (uint32_t r = 0; r < 4u; ++r) {
        uint32_t shift = 24u - r * 8u;
        if (tx < kRadixBins) smem.radix_hist[tx] = 0u;
        __syncthreads();
        uint32_t pkey = smem.radix_prefix;
        uint32_t pmask = smem.radix_mask;
        for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
          if (t >= num_tiles) break;
          int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
#pragma unroll
          for (int32_t e = 0; e < 4; ++e) {
            if (base + e < seqlen) {
              uint32_t k = okeys[t * 4 + e];
              if ((k & pmask) == pkey) {
                atomicAdd(&smem.radix_hist[(k >> shift) & 0xFFu], 1u);
              }
            }
          }
        }
        __syncthreads();

        uint32_t hv = (tx < kRadixBins) ? smem.radix_hist[tx] : 0u;
        uint32_t hinc = 0u, htot = 0u;
        block_prefix_sum_u32(hv, smem.warp_sum, hinc, htot);
        uint32_t habove = htot - hinc;
        int32_t rnk = smem.radix_rank;
        __syncthreads();
        if (tx < kRadixBins && habove < static_cast<uint32_t>(rnk) &&
            habove + hv >= static_cast<uint32_t>(rnk)) {
          smem.radix_prefix = pkey | (tx << shift);
          smem.radix_mask = pmask | (0xFFu << shift);
          smem.radix_rank = rnk - static_cast<int32_t>(habove);
        }
        __syncthreads();
      }
      thr_key = smem.radix_prefix;
      tie_rank = smem.radix_rank;
    }

    int32_t emitted = 0;
    int32_t eq_seen = 0;
    for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
      if (t >= num_tiles) break;
      int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
      uint32_t gt_cnt = 0u, eq_cnt = 0u;
      uint8_t gt_mask = 0u, eq_mask = 0u;
#pragma unroll
      for (int32_t e = 0; e < 4; ++e) {
        if (base + e < seqlen) {
          uint32_t k = okeys[t * 4 + e];
          if (k > thr_key) {
            gt_cnt++;
            gt_mask |= (1u << e);
          } else if (k == thr_key) {
            eq_cnt++;
            eq_mask |= (1u << e);
          }
        }
      }
      uint32_t packed = (eq_cnt << 16) | gt_cnt;
      uint32_t pinc = 0u, ptot = 0u;
      block_prefix_sum_u32(packed, smem.warp_sum, pinc, ptot);
      uint32_t p_gt = (pinc & 0xFFFFu) - gt_cnt;
      uint32_t p_eq = (pinc >> 16) - eq_cnt;
      uint32_t eq_pos = p_eq;
      uint32_t gt_pos = p_gt;
#pragma unroll
      for (int32_t e = 0; e < 4; ++e) {
        if (gt_mask & (1u << e)) {
          int32_t eq_taken = max(0, min(eq_seen + static_cast<int32_t>(eq_pos), tie_rank) -
                                        min(eq_seen, tie_rank));
          smem.out_ids[emitted + static_cast<int32_t>(gt_pos) + eq_taken] = base + e;
          gt_pos++;
        } else if (eq_mask & (1u << e)) {
          int32_t g_eq = eq_seen + static_cast<int32_t>(eq_pos);
          if (g_eq < tie_rank) {
            smem.out_ids[emitted + static_cast<int32_t>(gt_pos) + (g_eq - min(eq_seen, tie_rank))] =
                base + e;
          }
          eq_pos++;
        }
      }
      int32_t tot_gt = static_cast<int32_t>(ptot & 0xFFFFu);
      int32_t tot_eq = static_cast<int32_t>(ptot >> 16);
      emitted += tot_gt + min(eq_seen + tot_eq, tie_rank) - min(eq_seen, tie_rank);
      eq_seen += tot_eq;
      __syncthreads();
    }
    // Already in ascending idx order!
    emit_row_output(row, seqlen, pos, ratio, width, DO_EXPAND, smem.out_ids, out_ptr, out_stride);
    return;
  }

  // Normal path: collect from registers into smem.out_ids and smem.ties.
  for (int32_t t = 0; t < VECS_PER_TILE_MAX; ++t) {
    if (t >= num_tiles) break;
    int32_t base = t * 2048 + static_cast<int32_t>(tx) * 4;
#pragma unroll
    for (int32_t e = 0; e < 4; ++e) {
      int32_t idx = base + e;
      if (idx < seqlen) {
        uint32_t b = bins[t * 4 + e];
        if (b > thr_bin) {
          uint32_t p = atomicAdd(&smem.cnt_gt, 1u);
          smem.out_ids[p] = idx;
        } else if (b == thr_bin) {
          uint32_t p = atomicAdd(&smem.cnt_eq, 1u);
          if (!need_tie) {
            if (num_above + p < static_cast<uint32_t>(kTopK)) {
              smem.out_ids[num_above + p] = idx;
            }
          } else {
            if (p < static_cast<uint32_t>(kMaxTies)) {
              smem.ties[p] = {static_cast<uint32_t>(idx), okeys[t * 4 + e]};
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (need_tie) {
    resolve_ties_and_write(smem.out_ids, smem.ties, num_equal, num_above, smem.warp_sum);
  }

  sort_512_asc(smem.out_ids);
  emit_row_output(row, seqlen, pos, ratio, width, DO_EXPAND, smem.out_ids, out_ptr, out_stride);
}

// ============================================================================
// Multi-CTA split-row histogram top-k for seqlen > 16384 (up to 262144+)
// ============================================================================

template <int THREADS>
__global__ void qsa_split_hist_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ visible,
    uint32_t* __restrict__ g_hist,
    int64_t score_stride,
    int32_t score_width,
    int32_t splits) {
  const int32_t row = blockIdx.x;
  const int32_t split = blockIdx.y;
  const uint32_t tx = threadIdx.x;

  int32_t seqlen = max(0, min(visible[row], score_width));
  if (seqlen <= kTopK) return;

  __shared__ uint32_t s_hist[kHistBins];
  for (uint32_t i = tx; i < kHistBins; i += THREADS) {
    s_hist[i] = 0u;
  }
  __syncthreads();

  int32_t chunk = (seqlen + splits - 1) / splits;
  chunk = ((chunk + 3) / 4) * 4;
  int32_t start = split * chunk;
  int32_t end = min(seqlen, start + chunk);
  const float* srow = scores + int64_t(row) * score_stride;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(srow) & 15u) == 0u;

  if (aligned16) {
    int32_t end4 = start + ((end - start) / 4) * 4;
    for (int32_t idx = start + static_cast<int32_t>(tx) * 4; idx < end4; idx += THREADS * 4) {
      float4 f4 = *reinterpret_cast<const float4*>(srow + idx);
      atomicAdd(&s_hist[coarse_bin_12(f4.x)], 1u);
      atomicAdd(&s_hist[coarse_bin_12(f4.y)], 1u);
      atomicAdd(&s_hist[coarse_bin_12(f4.z)], 1u);
      atomicAdd(&s_hist[coarse_bin_12(f4.w)], 1u);
    }
    for (int32_t idx = end4 + static_cast<int32_t>(tx); idx < end; idx += THREADS) {
      atomicAdd(&s_hist[coarse_bin_12(srow[idx])], 1u);
    }
  } else {
    for (int32_t idx = start + static_cast<int32_t>(tx); idx < end; idx += THREADS) {
      atomicAdd(&s_hist[coarse_bin_12(srow[idx])], 1u);
    }
  }
  __syncthreads();

  uint32_t* dst = g_hist + int64_t(row) * kHistBins;
  for (uint32_t i = tx; i < kHistBins; i += THREADS) {
    uint32_t c = s_hist[i];
    if (c > 0u) atomicAdd(&dst[i], c);
  }
}

__global__ void qsa_split_find_thr_kernel(
    const int32_t* __restrict__ visible,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_match,
    uint32_t* __restrict__ g_counters,
    int32_t score_width) {
  const int32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  int32_t seqlen = max(0, min(visible[row], score_width));
  uint32_t* row_hist = g_hist + int64_t(row) * kHistBins;

  __shared__ uint32_t s_warp_sum[kWarps];
  uint32_t local_bins[8];
  uint32_t local_sum = 0u;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    uint32_t v = row_hist[tx * 8u + i];
    row_hist[tx * 8u + i] = 0u;  // Reset in-place for next call!
    local_bins[i] = v;
    local_sum += v;
  }
  if (tx == 0u) g_match[row * 4 + 3] = 0u;
  if (seqlen <= kTopK) {
    if (tx < 2u) g_counters[row * 2 + tx] = 0u;
    return;
  }

  uint32_t inc = 0u, tot = 0u;
  block_prefix_sum_u32(local_sum, s_warp_sum, inc, tot);
  uint32_t prefix = inc - local_sum;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    prefix += local_bins[i];
    uint32_t above = static_cast<uint32_t>(seqlen) - prefix;
    if (above < static_cast<uint32_t>(kTopK) &&
        above + local_bins[i] >= static_cast<uint32_t>(kTopK)) {
      uint32_t eq = local_bins[i];
      g_match[row * 4 + 0] = tx * 8u + i;
      g_match[row * 4 + 1] = above;
      g_match[row * 4 + 2] = eq;
      g_match[row * 4 + 3] = (above + eq > static_cast<uint32_t>(kTopK) &&
                              eq > static_cast<uint32_t>(kMaxTies))
                                 ? 1u
                                 : 0u;
    }
  }
  if (tx < 2u) {
    g_counters[row * 2 + tx] = 0u;
  }
}

template <int THREADS>
__global__ void qsa_split_scatter_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ visible,
    const uint32_t* __restrict__ g_match,
    uint32_t* __restrict__ g_counters,
    int32_t* __restrict__ g_out,
    Tie* __restrict__ g_ties,
    int64_t score_stride,
    int32_t score_width,
    int32_t splits) {
  const int32_t row = blockIdx.x;
  const int32_t split = blockIdx.y;
  const uint32_t tx = threadIdx.x;
  int32_t seqlen = max(0, min(visible[row], score_width));
  if (seqlen <= kTopK) return;
  if (g_match[row * 4 + 3] != 0u) return;  // Overflow handled in final kernel.

  const uint32_t thr_bin = g_match[row * 4 + 0];
  const uint32_t num_above = g_match[row * 4 + 1];
  const uint32_t num_equal = g_match[row * 4 + 2];
  const bool need_tie = (num_above + num_equal > static_cast<uint32_t>(kTopK));

  int32_t chunk = (seqlen + splits - 1) / splits;
  chunk = ((chunk + 3) / 4) * 4;
  int32_t start = split * chunk;
  int32_t end = min(seqlen, start + chunk);
  const float* srow = scores + int64_t(row) * score_stride;
  int32_t* row_out = g_out + int64_t(row) * kTopK;
  Tie* row_ties = g_ties + int64_t(row) * kMaxTies;
  uint32_t* cnt_gt = &g_counters[row * 2 + 0];
  uint32_t* cnt_eq = &g_counters[row * 2 + 1];

  auto process = [&](int32_t idx, float sc) {
    uint32_t b = coarse_bin_12(sc);
    if (b > thr_bin) {
      uint32_t p = atomicAdd(cnt_gt, 1u);
      row_out[p] = idx;
    } else if (b == thr_bin) {
      uint32_t p = atomicAdd(cnt_eq, 1u);
      if (!need_tie) {
        if (num_above + p < static_cast<uint32_t>(kTopK)) {
          row_out[num_above + p] = idx;
        }
      } else {
        if (p < static_cast<uint32_t>(kMaxTies)) {
          row_ties[p] = {static_cast<uint32_t>(idx), ordered_fp32_key(sc)};
        }
      }
    }
  };

  const bool aligned16 = (reinterpret_cast<uintptr_t>(srow) & 15u) == 0u;
  if (aligned16) {
    int32_t end4 = start + ((end - start) / 4) * 4;
    for (int32_t idx = start + static_cast<int32_t>(tx) * 4; idx < end4; idx += THREADS * 4) {
      float4 f4 = *reinterpret_cast<const float4*>(srow + idx);
      process(idx, f4.x);
      process(idx + 1, f4.y);
      process(idx + 2, f4.z);
      process(idx + 3, f4.w);
    }
    for (int32_t idx = end4 + static_cast<int32_t>(tx); idx < end; idx += THREADS) {
      process(idx, srow[idx]);
    }
  } else {
    for (int32_t idx = start + static_cast<int32_t>(tx); idx < end; idx += THREADS) {
      process(idx, srow[idx]);
    }
  }
}

template <bool DO_EXPAND>
__global__ void qsa_split_finish_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ visible,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ g_match,
    const int32_t* __restrict__ g_out,
    const Tie* __restrict__ g_ties,
    int32_t* __restrict__ out_ptr,
    int64_t score_stride,
    int64_t out_stride,
    int32_t score_width,
    int32_t ratio,
    int32_t width) {
  const int32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  int32_t seqlen = max(0, min(visible[row], score_width));
  int32_t pos = DO_EXPAND ? positions[row] : 0;

  if (seqlen <= kTopK) {
    if (!DO_EXPAND) {
      out_ptr[int64_t(row) * out_stride + tx] =
          (static_cast<int32_t>(tx) < seqlen) ? static_cast<int32_t>(tx) : -1;
    } else {
      int32_t length = max(0, pos + 1);
      int32_t vis = length / ratio;
      int32_t selected = min(vis, kTopK) * ratio;
      int32_t count = selected + length % ratio;
      int32_t* row_out = out_ptr + int64_t(row) * out_stride;
      for (int32_t c = static_cast<int32_t>(tx); c < width; c += kThreads) {
        row_out[c] = (c < count) ? c : -1;
      }
      if (tx == 0u) row_out[width] = count;
    }
    return;
  }

  __shared__ int32_t s_out[kTopK];
  __shared__ uint32_t s_warp_sum[kWarps];
  __shared__ Tie s_ties[kMaxTies];

  const uint32_t num_above = g_match[row * 4 + 1];
  const uint32_t num_equal = g_match[row * 4 + 2];
  const uint32_t overflow = g_match[row * 4 + 3];

  if (overflow != 0u) {
    // Exact 4-round byte-radix fallback on global memory for extreme tie overflow.
    __shared__ uint32_t s_radix_hist[kRadixBins];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int32_t s_rank, s_emitted, s_eq_seen;
    if (tx == 0u) {
      s_prefix = 0u; s_mask = 0u; s_rank = kTopK; s_emitted = 0; s_eq_seen = 0;
    }
    __syncthreads();
    const float* srow = scores + int64_t(row) * score_stride;
    for (uint32_t r = 0; r < 4u; ++r) {
      uint32_t shift = 24u - r * 8u;
      if (tx < kRadixBins) s_radix_hist[tx] = 0u;
      __syncthreads();
      uint32_t pkey = s_prefix, pmask = s_mask;
      for (int32_t idx = static_cast<int32_t>(tx); idx < seqlen; idx += kThreads) {
        uint32_t k = ordered_fp32_key(srow[idx]);
        if ((k & pmask) == pkey) atomicAdd(&s_radix_hist[(k >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      uint32_t hv = (tx < kRadixBins) ? s_radix_hist[tx] : 0u;
      uint32_t hinc = 0u, htot = 0u;
      block_prefix_sum_u32(hv, s_warp_sum, hinc, htot);
      uint32_t habove = htot - hinc;
      int32_t rnk = s_rank;
      __syncthreads();
      if (tx < kRadixBins && habove < static_cast<uint32_t>(rnk) &&
          habove + hv >= static_cast<uint32_t>(rnk)) {
        s_prefix = pkey | (tx << shift);
        s_mask = pmask | (0xFFu << shift);
        s_rank = rnk - static_cast<int32_t>(habove);
      }
      __syncthreads();
    }
    const uint32_t thr_key = s_prefix;
    const int32_t tie_rank = s_rank;
    for (int32_t base = 0; base < seqlen; base += kThreads) {
      int32_t idx = base + static_cast<int32_t>(tx);
      uint32_t k = (idx < seqlen) ? ordered_fp32_key(srow[idx]) : 0u;
      uint32_t is_gt = (idx < seqlen && k > thr_key) ? 1u : 0u;
      uint32_t is_eq = (idx < seqlen && k == thr_key) ? 1u : 0u;
      uint32_t packed = (is_eq << 16) | is_gt;
      uint32_t pinc = 0u, ptot = 0u;
      block_prefix_sum_u32(packed, s_warp_sum, pinc, ptot);
      uint32_t p_gt = (pinc & 0xFFFFu) - is_gt;
      uint32_t p_eq = (pinc >> 16) - is_eq;
      int32_t emitted = s_emitted;
      int32_t eq_seen = s_eq_seen;
      if (is_gt) {
        int32_t eq_taken = max(0, min(eq_seen + static_cast<int32_t>(p_eq), tie_rank) -
                                      min(eq_seen, tie_rank));
        s_out[emitted + static_cast<int32_t>(p_gt) + eq_taken] = idx;
      } else if (is_eq) {
        int32_t g_eq = eq_seen + static_cast<int32_t>(p_eq);
        if (g_eq < tie_rank) {
          s_out[emitted + static_cast<int32_t>(p_gt) + (g_eq - min(eq_seen, tie_rank))] = idx;
        }
      }
      __syncthreads();
      if (tx == 0u) {
        int32_t tot_gt = static_cast<int32_t>(ptot & 0xFFFFu);
        int32_t tot_eq = static_cast<int32_t>(ptot >> 16);
        s_emitted = emitted + tot_gt +
                    min(eq_seen + tot_eq, tie_rank) - min(eq_seen, tie_rank);
        s_eq_seen = eq_seen + tot_eq;
      }
      __syncthreads();
    }
    emit_row_output(row, seqlen, pos, ratio, width, DO_EXPAND, s_out, out_ptr, out_stride);
    return;
  }

  s_out[tx] = g_out[int64_t(row) * kTopK + tx];
  const bool need_tie = (num_above + num_equal > static_cast<uint32_t>(kTopK));
  if (need_tie) {
    const Tie* row_ties = g_ties + int64_t(row) * kMaxTies;
    for (uint32_t i = tx; i < num_equal; i += kThreads) {
      s_ties[i] = row_ties[i];
    }
  }
  __syncthreads();

  if (need_tie) {
    resolve_ties_and_write(s_out, s_ties, num_equal, num_above, s_warp_sum);
  }
  sort_512_asc(s_out);
  emit_row_output(row, seqlen, pos, ratio, width, DO_EXPAND, s_out, out_ptr, out_stride);
}

// ============================================================================
// Extern host wrappers for TVM-FFI / TileLang dispatch
// ============================================================================

extern "C" int32_t launch_single_cta_topk(
    const float* scores, const int32_t* visible, const int32_t* positions,
    int32_t* out_ptr, int32_t rows, int64_t score_stride, int64_t out_stride,
    int32_t score_width, int32_t ratio, int32_t width, int32_t do_expand,
    cudaStream_t stream) {
  if (rows <= 0) return 0;
  dim3 grid(rows);
  if (score_width <= 2048) {
    if (do_expand) {
      qsa_single_cta_topk_kernel<1, true><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    } else {
      qsa_single_cta_topk_kernel<1, false><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    }
  } else if (score_width <= 4096) {
    if (do_expand) {
      qsa_single_cta_topk_kernel<2, true><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    } else {
      qsa_single_cta_topk_kernel<2, false><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    }
  } else if (score_width <= 8192) {
    if (do_expand) {
      qsa_single_cta_topk_kernel<4, true><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    } else {
      qsa_single_cta_topk_kernel<4, false><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    }
  } else {
    if (do_expand) {
      qsa_single_cta_topk_kernel<8, true><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    } else {
      qsa_single_cta_topk_kernel<8, false><<<grid, kThreads, 0, stream>>>(
          scores, visible, positions, out_ptr, score_stride, out_stride, score_width, ratio, width);
    }
  }
  return 0;
}

extern "C" int32_t launch_split_topk(
    const float* scores, const int32_t* visible, const int32_t* positions,
    int32_t* out_ptr, uint32_t* g_hist, uint32_t* g_match, uint32_t* g_counters,
    int32_t* g_out, Tie* g_ties, int32_t rows, int64_t score_stride, int64_t out_stride,
    int32_t score_width, int32_t ratio, int32_t width, int32_t splits,
    int32_t do_expand, cudaStream_t stream) {
  if (rows <= 0) return 0;
  constexpr int kSplitThreads = 256;
  qsa_split_hist_kernel<kSplitThreads><<<dim3(rows, splits), kSplitThreads, 0, stream>>>(
      scores, visible, g_hist, score_stride, score_width, splits);
  qsa_split_find_thr_kernel<<<dim3(rows), kThreads, 0, stream>>>(
      visible, g_hist, g_match, g_counters, score_width);
  qsa_split_scatter_kernel<kSplitThreads><<<dim3(rows, splits), kSplitThreads, 0, stream>>>(
      scores, visible, g_match, g_counters, g_out, g_ties, score_stride, score_width, splits);
  if (do_expand) {
    qsa_split_finish_kernel<true><<<dim3(rows), kThreads, 0, stream>>>(
        scores, visible, positions, g_match, g_out, g_ties, out_ptr,
        score_stride, out_stride, score_width, ratio, width);
  } else {
    qsa_split_finish_kernel<false><<<dim3(rows), kThreads, 0, stream>>>(
        scores, visible, positions, g_match, g_out, g_ties, out_ptr,
        score_stride, out_stride, score_width, ratio, width);
  }
  return 0;
}

}  // namespace lmdeploy::qwen4_fast_topk
"""


@cache
def _compile_fast_topk():
    from torch.utils.cpp_extension import load_inline

    cpp_wrapper = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace lmdeploy::qwen4_fast_topk {
struct Tie;
extern "C" int32_t launch_single_cta_topk(
    const float* scores, const int32_t* visible, const int32_t* positions,
    int32_t* out_ptr, int32_t rows, int64_t score_stride, int64_t out_stride,
    int32_t score_width, int32_t ratio, int32_t width, int32_t do_expand,
    cudaStream_t stream);
extern "C" int32_t launch_split_topk(
    const float* scores, const int32_t* visible, const int32_t* positions,
    int32_t* out_ptr, uint32_t* g_hist, uint32_t* g_match, uint32_t* g_counters,
    int32_t* g_out, Tie* g_ties, int32_t rows, int64_t score_stride, int64_t out_stride,
    int32_t score_width, int32_t ratio, int32_t width, int32_t splits,
    int32_t do_expand, cudaStream_t stream);
}

void run_single_cta(torch::Tensor scores, torch::Tensor visible, torch::Tensor positions,
                    torch::Tensor out, int64_t ratio, int64_t width, bool do_expand) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(scores.device().index()).stream();
  lmdeploy::qwen4_fast_topk::launch_single_cta_topk(
      scores.data_ptr<float>(),
      visible.data_ptr<int32_t>(),
      do_expand ? positions.data_ptr<int32_t>() : nullptr,
      out.data_ptr<int32_t>(),
      static_cast<int32_t>(scores.size(0)),
      static_cast<int64_t>(scores.stride(0)),
      static_cast<int64_t>(out.stride(0)),
      static_cast<int32_t>(scores.size(1)),
      static_cast<int32_t>(ratio),
      static_cast<int32_t>(width),
      do_expand ? 1 : 0,
      stream);
}

void run_split(torch::Tensor scores, torch::Tensor visible, torch::Tensor positions,
               torch::Tensor out, torch::Tensor g_hist, torch::Tensor g_match,
               torch::Tensor g_counters, torch::Tensor g_out, torch::Tensor g_ties,
               int64_t ratio, int64_t width, int64_t splits, bool do_expand) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(scores.device().index()).stream();
  lmdeploy::qwen4_fast_topk::launch_split_topk(
      scores.data_ptr<float>(),
      visible.data_ptr<int32_t>(),
      do_expand ? positions.data_ptr<int32_t>() : nullptr,
      out.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(g_hist.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(g_match.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(g_counters.data_ptr<int32_t>()),
      g_out.data_ptr<int32_t>(),
      reinterpret_cast<lmdeploy::qwen4_fast_topk::Tie*>(g_ties.data_ptr<int64_t>()),
      static_cast<int32_t>(scores.size(0)),
      static_cast<int64_t>(scores.stride(0)),
      static_cast<int64_t>(out.stride(0)),
      static_cast<int32_t>(scores.size(1)),
      static_cast<int32_t>(ratio),
      static_cast<int32_t>(width),
      static_cast<int32_t>(splits),
      do_expand ? 1 : 0,
      stream);
}
"""
    ext_name = 'lmdeploy_qwen4_fast_topk_v2d'
    build_root = os.environ.get('TORCH_EXTENSIONS_DIR')
    if not build_root:
        base = (os.environ.get('TILELANG_CACHE_DIR') or os.environ.get('XDG_CACHE_HOME')
                or os.path.expanduser('~/.cache/lmdeploy'))
        build_root = os.path.join(base, 'torch_extensions')
    major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
    cu_tag = (torch.version.cuda or 'nocuda').replace('.', '_')
    build_dir = os.path.join(build_root, f'u{os.getuid()}_{ext_name}_sm{major}{minor}_cu{cu_tag}')
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name=ext_name,
        cpp_sources=[cpp_wrapper],
        cuda_sources=[_CUDA_SOURCE],
        functions=['run_single_cta', 'run_split'],
        extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
        build_directory=build_dir,
        verbose=False,
    )


_SPLIT_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def clear_qsa_scratch() -> None:
    """Release cached split-topk scratch buffers (e.g., on sleep or graph
    reset)."""
    _SPLIT_SCRATCH.clear()


def _get_split_scratch(device: torch.device, rows: int):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    if torch.cuda.is_current_stream_capturing():
        g_hist = torch.zeros((rows, 4096), dtype=torch.int32, device=device)
        g_match = torch.empty((rows, 4), dtype=torch.int32, device=device)
        g_counters = torch.empty((rows, 2), dtype=torch.int32, device=device)
        g_out = torch.empty((rows, _TOPK), dtype=torch.int32, device=device)
        g_ties = torch.empty((rows, 1024), dtype=torch.int64, device=device)
        return g_hist, g_match, g_counters, g_out, g_ties

    key = (dev_idx, stream_ptr)
    buf = _SPLIT_SCRATCH.get(key)
    cap = max(rows, 64)
    if buf is None or buf[0].size(0) < rows:
        g_hist = torch.zeros((cap, 4096), dtype=torch.int32, device=device)
        g_match = torch.empty((cap, 4), dtype=torch.int32, device=device)
        g_counters = torch.empty((cap, 2), dtype=torch.int32, device=device)
        g_out = torch.empty((cap, _TOPK), dtype=torch.int32, device=device)
        g_ties = torch.empty((cap, 1024), dtype=torch.int64, device=device)
        buf = (g_hist, g_match, g_counters, g_out, g_ties)
        _SPLIT_SCRATCH[key] = buf
    return tuple(t[:rows] for t in buf)


@cache
def _is_sm90_supported(dev_idx: int) -> bool:
    if torch.version.cuda is None:
        return False
    return torch.cuda.get_device_capability(dev_idx) == (9, 0)


@cache
def _sm_count(dev_idx: int) -> int:
    return int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)


@cache
def _get_fast_topk_mod():
    try:
        return _compile_fast_topk()
    except Exception as exc:
        get_logger('lmdeploy').warning(
            'Failed to compile qwen4_fast_topk CUDA kernel, falling back to sparse_index_topk: %s', exc)
        return None


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def qsa_fast_topk_supported(scores: torch.Tensor, topk: int) -> bool:
    return (
        topk == _TOPK
        and scores.is_cuda
        and scores.ndim == 2
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and _is_sm90_supported(_device_index(scores.device))
        and _get_fast_topk_mod() is not None
    )


def qsa_fast_topk(scores: torch.Tensor, visible: torch.Tensor, topk: int = _TOPK) -> torch.Tensor:
    """Return sorted ascending top-k group indices [rows, 512] matching
    deterministic=True."""
    if not qsa_fast_topk_supported(scores, topk):
        raise ValueError('Unsupported input for qsa_fast_topk.')
    rows, score_width = scores.shape
    visible = visible.contiguous()
    out = torch.empty((rows, _TOPK), dtype=torch.int32, device=scores.device)
    if rows == 0:
        return out
    mod = _get_fast_topk_mod()
    dummy_pos = visible
    if score_width <= _MAX_SINGLE_CTA_SEQLEN:
        mod.run_single_cta(scores, visible, dummy_pos, out, 4, _TOPK, False)
    else:
        splits = min(32, max(2, _sm_count(_device_index(scores.device)) // rows))
        g_hist, g_match, g_counters, g_out, g_ties = _get_split_scratch(scores.device, rows)
        mod.run_split(scores, visible, dummy_pos, out, g_hist, g_match, g_counters, g_out, g_ties,
                      4, _TOPK, splits, False)
    return out


def qsa_fast_topk_and_expand(
    scores: torch.Tensor,
    visible: torch.Tensor,
    positions: torch.Tensor,
    topk: int = _TOPK,
    ratio: int = 4,
    width: int = 2051,
) -> torch.Tensor:
    """Fused deterministic top-k selection and expansion into FlashInfer's
    [rows, width+1] layout."""
    if not qsa_fast_topk_supported(scores, topk) or ratio != 4:
        raise ValueError('Unsupported input for qsa_fast_topk_and_expand.')
    rows, score_width = scores.shape
    visible = visible.contiguous()
    positions = positions.contiguous()
    out = torch.empty((rows, width + 1), dtype=torch.int32, device=scores.device)
    if rows == 0:
        return out
    mod = _get_fast_topk_mod()
    if score_width <= _MAX_SINGLE_CTA_SEQLEN:
        mod.run_single_cta(scores, visible, positions, out, ratio, width, True)
    else:
        splits = min(32, max(2, _sm_count(_device_index(scores.device)) // rows))
        g_hist, g_match, g_counters, g_out, g_ties = _get_split_scratch(scores.device, rows)
        mod.run_split(scores, visible, positions, out, g_hist, g_match, g_counters, g_out, g_ties,
                      ratio, width, splits, True)
    return out
