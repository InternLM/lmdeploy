# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper NVFP4 QSA reader: 2-token dense prefill + group_size=8 direct-group sparse reader."""

from __future__ import annotations

import math
import os
from functools import cache
from pathlib import Path

import torch
from packaging.version import Version

from lmdeploy.utils import get_logger

_KERNEL_CUDA_SOURCE = r"""
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <flashinfer/attention/qsa_sparse_paged.cuh>

namespace lmdeploy::qwen4_nvfp4_reader {

using namespace flashinfer;
using namespace flashinfer::qsa_sparse_paged;

// L2-cached 128-bit cp.async for prefill kernels where many query rows reuse shared KV pages.
__device__ __forceinline__ void pred_load_128b_ca(void* smem, const void* gmem, bool pred) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem),
               "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void copy_nvfp4_ca(uint8_t* rows, const uint8_t* data, const uint8_t* sf,
                                              const Nvfp4Sources& s, uint32_t lane) {
  constexpr uint32_t kRowBytes = KvTraits<KvFormat::kNVFP4>::kRowBytes;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    pred_load_128b_ca(rows + (lane / 8 + 4 * i) * kRowBytes + 16 * (lane % 8),
                      data + s.data[i], (s.valid >> i) & 1u);
  }
  if (lane < 16) {
    pred_load_128b_ca(rows + lane * kRowBytes + kHeadDim / 2, sf + s.sf,
                      (s.valid >> 4) & 1u);
  }
}

// Build dense pairs (r0, r1) for pos < 2048 and 4-row-padded sparse blocks when occupancy suffices.
__global__ void build_qsa_prefill_plan_kernel(
    const int32_t* __restrict__ query_starts,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ dense_pairs,
    int32_t* __restrict__ sparse_rows,
    int32_t* __restrict__ overflow_rows,
    int32_t* __restrict__ counts,
    int32_t num_reqs,
    int32_t row_begin,
    int32_t row_end,
    int32_t dense_pos_limit,
    int32_t max_bitset_pos,
    int32_t min_grouped_rows,
    int32_t has_groups) {
  const int32_t tx = threadIdx.x;
  __shared__ int32_t s_use_grouped;
  if (tx == 0) {
    int32_t total_fast = 0;
    if (has_groups && min_grouped_rows > 0) {
      for (int32_t req = 0; req < num_reqs; ++req) {
        int32_t rb = max(query_starts[req], row_begin);
        int32_t re = min(query_starts[req + 1], row_end);
        if (rb >= re) continue;
        int32_t rel_beg = rb - row_begin;
        int32_t rel_end = re - row_begin;
        int32_t n = rel_end - rel_beg;
        int32_t dense_n = 0;
        int32_t pos0 = positions[rel_beg];
        if (pos0 < dense_pos_limit) {
          dense_n = min(n, dense_pos_limit - pos0);
        }
        int32_t rem = n - dense_n;
        if (rem > 0) {
          int32_t s_beg = rel_beg + dense_n;
          if (positions[rel_end - 1] < max_bitset_pos) {
            total_fast += rem;
          } else {
            int32_t pos_first_s = positions[s_beg];
            if (pos_first_s < max_bitset_pos) {
              total_fast += min(rem, max_bitset_pos - pos_first_s);
            }
          }
        }
      }
    }
    s_use_grouped = (has_groups && min_grouped_rows > 0 && total_fast >= min_grouped_rows) ? 1 : 0;
  }
  __syncthreads();
  const bool use_grouped = (s_use_grouped != 0);

  int32_t d_cnt = 0;
  int32_t s_cnt = 0;
  int32_t o_cnt = 0;
  for (int32_t req = 0; req < num_reqs; ++req) {
    int32_t rb = max(query_starts[req], row_begin);
    int32_t re = min(query_starts[req + 1], row_end);
    if (rb >= re) continue;
    int32_t rel_beg = rb - row_begin;
    int32_t rel_end = re - row_begin;
    int32_t n = rel_end - rel_beg;
    int32_t dense_n = 0;
    if (!has_groups) {
      dense_n = n;
    } else {
      int32_t pos0 = positions[rel_beg];
      if (pos0 < dense_pos_limit) {
        dense_n = min(n, dense_pos_limit - pos0);
      }
    }
    int32_t n_pairs = (dense_n + 1) >> 1;
    for (int32_t p = tx; p < n_pairs; p += blockDim.x) {
      int32_t i = p * 2;
      int32_t r0 = rel_beg + i;
      int32_t r1 = (i + 1 < dense_n) ? (r0 + 1) : -1;
      dense_pairs[(d_cnt + p) * 2 + 0] = r0;
      dense_pairs[(d_cnt + p) * 2 + 1] = r1;
    }
    d_cnt += n_pairs;
    int32_t rem = n - dense_n;
    if (rem > 0) {
      int32_t s_beg = rel_beg + dense_n;
      if (use_grouped) {
        int32_t n_fast = 0;
        if (positions[rel_end - 1] < max_bitset_pos) {
          n_fast = rem;
        } else {
          int32_t pos_first_s = positions[s_beg];
          if (pos_first_s < max_bitset_pos) {
            n_fast = min(rem, max_bitset_pos - pos_first_s);
          }
        }
        int32_t s_aligned = (n_fast + 3) & ~3;
        for (int32_t s = tx; s < s_aligned; s += blockDim.x) {
          sparse_rows[s_cnt + s] = (s < n_fast) ? (s_beg + s) : -1;
        }
        s_cnt += s_aligned;
        int32_t n_over = rem - n_fast;
        for (int32_t s = tx; s < n_over; s += blockDim.x) {
          overflow_rows[o_cnt + s] = s_beg + n_fast + s;
        }
        o_cnt += n_over;
      } else {
        for (int32_t s = tx; s < rem; s += blockDim.x) {
          overflow_rows[o_cnt + s] = s_beg + s;
        }
        o_cnt += rem;
      }
    }
  }
  if (tx == 0) {
    counts[0] = d_cnt;
    counts[1] = s_cnt;
    counts[2] = o_cnt;
  }
}

// 2-token packed dense-prefix kernel (100% bit-exact to FlashInfer, 2x throughput).
__global__ void __launch_bounds__(kNumThreads) PairDensePagedNVFP4Kernel(
    const nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ v_data,
    const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ pairs,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const nv_bfloat16* __restrict__ gate,
    nv_bfloat16* __restrict__ out,
    float score_scale,
    float output_scale,
    int64_t q_stride_row,
    int64_t data_stride_block,
    int64_t data_stride_token,
    int64_t data_stride_head,
    int64_t sf_stride_block,
    int64_t sf_stride_token,
    int64_t sf_stride_head,
    int64_t table_stride_req,
    int64_t out_stride_row,
    int32_t num_requests,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width) {
  const int32_t pair_idx = blockIdx.x;
  if (pair_idx >= counts[0]) return;

  const int32_t kv_head = blockIdx.y;
  const uint32_t warp = threadIdx.x / 32u;
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t g = lane / 4u;
  const uint32_t t = lane % 4u;

  const int32_t r0 = pairs[pair_idx * 2 + 0];
  const int32_t r1 = pairs[pair_idx * 2 + 1];
  const int32_t request = token_to_req[r0];
  const bool request_ok = (request >= 0 && request < num_requests);
  const int64_t table_row = int64_t(min(max(request, 0), num_requests - 1)) * table_stride_req;
  const int32_t first_head = kv_head * 8;

  using Traits = KvTraits<KvFormat::kNVFP4>;
  constexpr uint32_t kTileTokens = Traits::kTileTokens;
  constexpr uint32_t kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;
  constexpr uint32_t kQkTiles = kWarpTokens / 8;

  __shared__ SharedStorage<KvFormat::kNVFP4> smem;

  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;
  uint2 q_lo[kQLoads], q_hi[kQLoads];
#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    const uint32_t s = e / 32u;
    const uint32_t eg = (e % 32u) / 4u;
    const uint32_t et = e % 4u;
    const uint32_t dim = qk_dim<KvFormat::kNVFP4>(s, et);
    const nv_bfloat16* src0 = q + int64_t(r0) * q_stride_row + (first_head + int(eg)) * 256 + dim;
    q_lo[i] = *reinterpret_cast<const uint2*>(src0);
    if (r1 >= 0) {
      const nv_bfloat16* src1 = q + int64_t(r1) * q_stride_row + (first_head + int(eg)) * 256 + dim;
      q_hi[i] = *reinterpret_cast<const uint2*>(src1);
    } else {
      q_hi[i] = make_uint2(0u, 0u);
    }
  }

  const uint32_t page_shift = 32u - __clz(uint32_t(page_size) - 1u);
  const int32_t page_mask = page_size - 1;

  const int32_t vc0 = max(0, positions[r0] + 1);
  const int32_t vc1 = (r1 >= 0) ? max(0, positions[r1] + 1) : 0;
  const int32_t tile_end = (max(vc0, vc1) + int(kTileTokens) - 1) / int(kTileTokens);
  const int32_t owned_column = int32_t(kWarpTokens * warp + lane);

  auto load_token = [&](int32_t tile, bool& ok0, bool& ok1) -> int32_t {
    if (lane >= kWarpTokens || tile >= tile_end) {
      ok0 = false; ok1 = false;
      return -1;
    }
    int32_t idx = tile * int(kTileTokens) + owned_column;
    ok0 = (idx < vc0);
    ok1 = (idx < vc1);
    return (ok0 || ok1) ? idx : -1;
  };

  auto lookup = [&](int32_t index, int32_t& page, int32_t& offset) {
    const int32_t safe = max(index, 0);
    const int32_t logical_page = safe >> page_shift;
    offset = safe & page_mask;
    page = (request_ok && index >= 0 && logical_page < table_width)
               ? block_table[table_row + logical_page]
               : -1;
  };

  auto locate = [&](int32_t page, int32_t offset, bool ok0, bool ok1,
                    int64_t& data_offset, int64_t& sf_offset,
                    uint32_t& v0, uint32_t& v1) -> uint32_t {
    const bool page_ok = (page >= 0 && page < num_blocks);
    const bool valid_any = page_ok && (ok0 || ok1);
    const int64_t block = valid_any ? page : 0;
    data_offset = block * data_stride_block + offset * data_stride_token + kv_head * data_stride_head;
    sf_offset = block * sf_stride_block + offset * sf_stride_token + kv_head * sf_stride_head;
    v0 = __ballot_sync(0xffffffffu, page_ok && ok0);
    v1 = __ballot_sync(0xffffffffu, page_ok && ok1);
    return v0 | v1;
  };

  bool ok0_0, ok1_0, ok0_1, ok1_1, ok0_2, ok1_2, ok0_3, ok1_3;
  int32_t idx0 = load_token(0, ok0_0, ok1_0);
  int32_t idx1 = load_token(1, ok0_1, ok1_1);
  int32_t idx2 = load_token(2, ok0_2, ok1_2);
  int32_t idx3 = load_token(3, ok0_3, ok1_3);

  int32_t page, offset, next_page, next_offset;
  int64_t data_offset, sf_offset;
  uint32_t v0, v1, next_v0, next_v1;
  lookup(idx0, page, offset);
  lookup(idx1, next_page, next_offset);
  uint32_t valid_copy = locate(page, offset, ok0_0, ok1_0, data_offset, sf_offset, v0, v1);

  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;

  Nvfp4Sources src = gather_nvfp4(data_offset, sf_offset, valid_copy, lane);
  if (0 < tile_end) copy_nvfp4_ca(k_rows, k_data, k_sf, src, lane);
  cp_async::commit_group();
  if (0 < tile_end) copy_nvfp4_ca(v_rows, v_data, v_sf, src, lane);
  cp_async::commit_group();

  uint32_t next_copy = locate(next_page, next_offset, ok0_1, ok1_1, data_offset, sf_offset, next_v0, next_v1);
  Nvfp4Sources next_src = gather_nvfp4(data_offset, sf_offset, next_copy, lane);
  lookup(idx2, next_page, next_offset);
  int32_t ahead_idx = idx3;
  bool ahead_ok0 = ok0_3, ahead_ok1 = ok1_3;
  bool cur_next_ok0 = ok0_2, cur_next_ok1 = ok1_2;

#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    smem.q[e / 32u][e % 32u] = make_uint4(q_lo[i].x, q_hi[i].x, q_lo[i].y, q_hi[i].y);
  }

  float o[4][8] = {};
  float m[2] = {kMaskedScore, kMaskedScore}, l[2] = {0.f, 0.f};
  __syncthreads();

  uint32_t stage = 0;
  for (int32_t tile = 0; tile < tile_end; ++tile, stage ^= 1) {
    const bool has_next = tile + 1 < tile_end;
    cp_async::wait_group<1>();
    __syncwarp();
    if (has_next) copy_nvfp4_ca(k_rows + (stage ^ 1) * kStageBytes, k_data, k_sf, next_src, lane);
    cp_async::commit_group();

    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    const uint8_t* k1 = k0 + 8 * kRowBytes;
    uint2 sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
    uint2 sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
      const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
      const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
      const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t pair = 4 * h + i;
        uint32_t d0[4], d1[4];
        e2m1x8_to_bf16x8_x2p120(w0[i], d0);
        e2m1x8_to_bf16x8_x2p120(w1[i], d1);
        const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          d0[k] = mul_bf16x2(d0[k], scale0);
          d1[k] = mul_bf16x2(d1[k], scale1);
        }
        uint4 a = smem.q[2 * pair][lane];
        uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b);
        a = smem.q[2 * pair + 1][lane];
        uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b2);
      }
    }

    bool ok[4 * kQkTiles];
    float row_max[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      const uint32_t row_valid = ((j / 2) % 2 == 0) ? v0 : v1;
      ok[j] = ((row_valid >> (8 * (j / 4) + 2 * t + j % 2)) & 1u) != 0u;
      s[j] = ok[j] ? s[j] * score_scale : kMaskedScore;
      row_max[(j / 2) % 2] = fmaxf(row_max[(j / 2) % 2], s[j]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 1));
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 2));
      if (t == 0) smem.row_max[warp][g + 8 * r] = row_max[r];
    }
    __syncthreads();
    if (has_next) copy_nvfp4_ca(v_rows + (stage ^ 1) * kStageBytes, v_data, v_sf, next_src, lane);
    cp_async::commit_group();

    float m_new[2], row_sum[2] = {0.f, 0.f};
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      m_new[r] = m[r];
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w)
        m_new[r] = fmaxf(m_new[r], smem.row_max[w][g + 8 * r]);
    }
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      s[j] = ok[j] ? math::ptx_exp2(s[j] - m_new[(j / 2) % 2]) : 0.f;
      row_sum[(j / 2) % 2] += s[j];
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 1);
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 2);
      if (t == 0) smem.row_sum[warp][g + 8 * r] = row_sum[r];
    }
#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint2*>(&smem.p[token / 16][lane])[token / 8 % 2] = make_uint2(
          pack2<nv_bfloat16>(s[4 * i], s[4 * i + 1]),
          pack2<nv_bfloat16>(s[4 * i + 2], s[4 * i + 3]));
    }
    cp_async::wait_group<2>();
    __syncthreads();

#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const float alpha = math::ptx_exp2(m[r] - m_new[r]);
      float tile_sum = 0.f;
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.row_sum[w][g + 8 * r];
      l[r] = l[r] * alpha + tile_sum;
      m[r] = m_new[r];
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        o[c][2 * r] *= alpha;
        o[c][2 * r + 1] *= alpha;
        o[c][2 * r + 4] *= alpha;
        o[c][2 * r + 5] *= alpha;
      }
    }

    const uint8_t* v_tile = &smem.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint4 a = smem.p[kk][lane];
      uint32_t d[4][4];
      uint32_t w[4], sf_packed = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
        w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
        sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
      }
      const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        e2m1x8_pairs_to_bf16x8_x2p120(
            __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t h = c / 2, k = 2 * (c % 2);
        uint32_t b[4] = {d[h][k], d[2 + h][k], d[h][k + 1], d[2 + h][k + 1]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(o[c], &a.x, b);
      }
    }

    v0 = next_v0; v1 = next_v1;
    next_copy = locate(next_page, next_offset, cur_next_ok0, cur_next_ok1,
                       data_offset, sf_offset, next_v0, next_v1);
    next_src = gather_nvfp4(data_offset, sf_offset, next_copy, lane);
    lookup(ahead_idx, next_page, next_offset);
    cur_next_ok0 = ahead_ok0; cur_next_ok1 = ahead_ok1;
    ahead_idx = load_token(tile + 4, ahead_ok0, ahead_ok1);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
#pragma unroll
  for (uint32_t r = 0; r < 2; ++r) {
    const int32_t target_row = (r == 0) ? r0 : r1;
    if (target_row < 0) continue;
    const bool has_values = l[r] > 0.f;
    const float inv = output_scale / fmaxf(l[r], 1.0e-20f);
    float v[16];
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      v[2 * c] = o[c][2 * r];
      v[2 * c + 1] = o[c][2 * r + 4];
      v[8 + 2 * c] = o[c][2 * r + 1];
      v[9 + 2 * c] = o[c][2 * r + 5];
    }
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
    const int32_t qo_head = first_head + int32_t(g);
    const nv_bfloat16* gptr = gate + (int64_t(target_row) * 16 + qo_head) * 256 + dim0;
    nv_bfloat16* optr = out + int64_t(target_row) * out_stride_row + qo_head * 256 + dim0;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      uint4 gate8 = reinterpret_cast<const uint4*>(gptr)[h], out8;
      const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
      nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
        ov[j] = __float2bfloat16(attn * sigmoid(__bfloat162float(gv[j])));
      }
      reinterpret_cast<uint4*>(optr)[h] = out8;
    }
  }
}

struct DirectSmemU2 {
  uint8_t k[2][64][144];
  uint8_t v[2][64][144];
  uint2 q[16][32];
  uint2 p[4][32];
  float row_max[kNumWarps][8];
  float row_sum[kNumWarps][8];
};

// Variant A: original DirectGroupG8NVFP4Kernel<true> (__launch_bounds__(128, 5), uint2 q)
// Variant B: DirectGroupG8NVFP4Kernel<true> + 1-per-group __ldg + warp broadcast
template <int MAX_BLOCKS, bool COALESCED_GRP>
__global__ void __launch_bounds__(kNumThreads, MAX_BLOCKS) DirectOrigG8(
    const nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ v_data,
    const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const nv_bfloat16* __restrict__ gate,
    nv_bfloat16* __restrict__ out,
    float score_scale,
    float output_scale,
    int64_t q_stride_row,
    int64_t data_stride_block,
    int64_t data_stride_token,
    int64_t data_stride_head,
    int64_t sf_stride_block,
    int64_t sf_stride_token,
    int64_t sf_stride_head,
    int64_t table_stride_req,
    int64_t out_stride_row,
    int32_t num_requests,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t topk,
    int32_t ratio) {
  int32_t row = blockIdx.x;
  if (row >= counts[1]) return;
  row = __ldg(&row_map[row]);

  const int32_t kv_head = blockIdx.y;
  const uint32_t warp = threadIdx.x / 32u;
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t g = lane / 4u;
  const uint32_t t = lane % 4u;

  const int32_t request = __ldg(&token_to_req[row]);
  const bool request_ok = (request >= 0 && request < num_requests);
  const int64_t table_row = int64_t(min(max(request, 0), num_requests - 1)) * table_stride_req;
  const int32_t first_head = kv_head * 8;

  const int32_t pos = __ldg(&positions[row]);
  const int32_t len = max(0, pos + 1);
  const int32_t vis = len / ratio;
  const int32_t sel_groups = min(vis, topk);
  const int32_t sel_tokens = sel_groups * ratio;
  const int32_t valid_count = sel_tokens + (len % ratio);

  using Traits = KvTraits<KvFormat::kNVFP4>;
  constexpr uint32_t kTileTokens = Traits::kTileTokens;
  constexpr uint32_t kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;
  constexpr uint32_t kQkTiles = kWarpTokens / 8;

  __shared__ DirectSmemU2 smem;
  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;
  const uint32_t page_shift = 32u - __clz(uint32_t(page_size) - 1u);
  const int32_t page_mask = page_size - 1;
  const int32_t tile_end = (valid_count + int(kTileTokens) - 1) / int(kTileTokens);
  const int32_t owned_column = int32_t(kWarpTokens * warp + lane);
  const int32_t* row_groups = (groups != nullptr) ? (groups + int64_t(row) * topk) : nullptr;

  auto load_index = [&](int32_t tile) -> int32_t {
    const int32_t col = tile * int(kTileTokens) + owned_column;
    if (lane >= kWarpTokens || col >= valid_count) return -1;
    if (row_groups == nullptr || (sel_groups < topk && col < sel_tokens)) return col;
    if (col < sel_tokens) {
      if constexpr (COALESCED_GRP) {
        int32_t grp = -1;
        if ((lane & 3u) == 0u) grp = __ldg(&row_groups[col >> 2]);
        grp = __shfl_sync(0x0000ffffu, grp, lane & ~3u);
        return (grp >= 0) ? (grp * 4 + (int32_t(lane) & 3)) : -1;
      } else {
        const int32_t grp = __ldg(&row_groups[col >> 2]);
        return (grp >= 0) ? (grp * 4 + (col & 3)) : -1;
      }
    }
    return vis * 4 + (col - sel_tokens);
  };

  auto lookup = [&](int32_t index, int32_t& page, int32_t& offset) {
    const int32_t safe = max(index, 0);
    const int32_t logical_page = safe >> page_shift;
    offset = safe & page_mask;
    page = (request_ok && index >= 0 && logical_page < table_width)
               ? __ldg(&block_table[table_row + logical_page])
               : -1;
  };

  auto locate = [&](int32_t page, int32_t offset, int64_t& data_offset, int64_t& sf_offset) -> uint32_t {
    const bool valid = (page >= 0 && page < num_blocks);
    const int64_t block = valid ? page : 0;
    data_offset = block * data_stride_block + offset * data_stride_token + kv_head * data_stride_head;
    sf_offset = block * sf_stride_block + offset * sf_stride_token + kv_head * sf_stride_head;
    return __ballot_sync(0xffffffffu, valid);
  };

  int32_t p0, o0, p1, o1, p2, o2, p3, o3;
  lookup(load_index(0), p0, o0);
  lookup(load_index(1), p1, o1);
  lookup(load_index(2), p2, o2);
  lookup(load_index(3), p3, o3);

  int64_t data_offset, sf_offset;
  uint32_t valid = locate(p0, o0, data_offset, sf_offset);

  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;

  Nvfp4Sources src = gather_nvfp4(data_offset, sf_offset, valid, lane);
  if (0 < tile_end) copy_nvfp4_ca(k_rows, k_data, k_sf, src, lane);
  cp_async::commit_group();
  if (0 < tile_end) copy_nvfp4_ca(v_rows, v_data, v_sf, src, lane);
  cp_async::commit_group();

  uint32_t next_valid = locate(p1, o1, data_offset, sf_offset);
  Nvfp4Sources next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
  int32_t next_page = p2, next_offset = o2;
  int32_t ahead_page = p3, ahead_offset = o3;

  uint2 q_tmp[kQLoads];
#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    const uint32_t s = e / 32u;
    const uint32_t eg = (e % 32u) / 4u;
    const uint32_t et = e % 4u;
    const nv_bfloat16* qsrc = q + int64_t(row) * q_stride_row + (first_head + int(eg)) * 256 +
                              qk_dim<KvFormat::kNVFP4>(s, et);
    q_tmp[i] = *reinterpret_cast<const uint2*>(qsrc);
  }
#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    const uint32_t s = e / 32u;
    const uint32_t l = e % 32u;
    smem.q[s][l] = q_tmp[i];
  }

  float o[4][4] = {};
  float m = kMaskedScore, l = 0.f;
  __syncthreads();

  uint32_t stage = 0;
  for (int32_t tile = 0; tile < tile_end; ++tile, stage ^= 1) {
    const bool has_next = tile + 1 < tile_end;
    cp_async::wait_group<1>();
    __syncwarp();
    if (has_next) copy_nvfp4_ca(k_rows + (stage ^ 1) * kStageBytes, k_data, k_sf, next_src, lane);
    cp_async::commit_group();

    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    const uint8_t* k1 = k0 + 8 * kRowBytes;
    uint2 sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
    uint2 sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
      const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
      const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
      const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t pair = 4 * h + i;
        uint32_t d0[4], d1[4];
        e2m1x8_to_bf16x8_x2p120(w0[i], d0);
        e2m1x8_to_bf16x8_x2p120(w1[i], d1);
        const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          d0[k] = mul_bf16x2(d0[k], scale0);
          d1[k] = mul_bf16x2(d1[k], scale1);
        }
        uint2 q0 = smem.q[2 * pair][lane], q1 = smem.q[2 * pair + 1][lane];
        uint32_t a0[4] = {q0.x, 0u, q0.y, 0u};
        uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, a0, b);
        uint32_t a1[4] = {q1.x, 0u, q1.y, 0u};
        uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, a1, b2);
      }
    }

    bool ok0, ok1, ok4, ok5;
    auto mask_j = [&](uint32_t j, bool& ok_flag) {
      ok_flag = ((valid >> (8 * (j / 4) + 2 * t + j % 2)) & 1u) != 0u;
      s[j] = ok_flag ? s[j] * score_scale : kMaskedScore;
    };
    mask_j(0, ok0); mask_j(1, ok1); mask_j(4, ok4); mask_j(5, ok5);
    float rmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
    rmax = fmaxf(rmax, math::shfl_xor_sync(rmax, 1));
    rmax = fmaxf(rmax, math::shfl_xor_sync(rmax, 2));
    if (t == 0) smem.row_max[warp][g] = rmax;

    __syncthreads();
    if (has_next) copy_nvfp4_ca(v_rows + (stage ^ 1) * kStageBytes, v_data, v_sf, next_src, lane);
    cp_async::commit_group();

    float m_new = m;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) m_new = fmaxf(m_new, smem.row_max[w][g]);
    s[0] = ok0 ? math::ptx_exp2(s[0] - m_new) : 0.f;
    s[1] = ok1 ? math::ptx_exp2(s[1] - m_new) : 0.f;
    s[4] = ok4 ? math::ptx_exp2(s[4] - m_new) : 0.f;
    s[5] = ok5 ? math::ptx_exp2(s[5] - m_new) : 0.f;
    float rsum = ((s[0] + s[1]) + s[4]) + s[5];
    rsum += math::shfl_xor_sync(rsum, 1);
    rsum += math::shfl_xor_sync(rsum, 2);
    if (t == 0) smem.row_sum[warp][g] = rsum;

#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint32_t*>(&smem.p[token / 16][lane])[token / 8 % 2] =
          pack2<nv_bfloat16>(s[4 * i], s[4 * i + 1]);
    }
    cp_async::wait_group<2>();
    __syncthreads();

    const float alpha = math::ptx_exp2(m - m_new);
    float tile_sum = 0.f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.row_sum[w][g];
    l = l * alpha + tile_sum;
    m = m_new;
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      o[c][0] *= alpha; o[c][1] *= alpha; o[c][2] *= alpha; o[c][3] *= alpha;
    }

    const uint8_t* v_tile = &smem.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint2 p2 = smem.p[kk][lane];
      uint32_t a[4] = {p2.x, 0u, p2.y, 0u};
      uint32_t d[4][4];
      uint32_t w[4], sf_packed = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
        w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
        sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
      }
      const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        e2m1x8_pairs_to_bf16x8_x2p120(
            __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t h = c / 2, k = 2 * (c % 2);
        uint32_t b[4] = {d[h][k], d[2 + h][k], d[h][k + 1], d[2 + h][k + 1]};
        float acc8[8] = {o[c][0], o[c][1], 0.f, 0.f, o[c][2], o[c][3], 0.f, 0.f};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(acc8, a, b);
        o[c][0] = acc8[0]; o[c][1] = acc8[1]; o[c][2] = acc8[4]; o[c][3] = acc8[5];
      }
    }

    valid = next_valid;
    next_valid = locate(next_page, next_offset, data_offset, sf_offset);
    next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
    next_page = ahead_page; next_offset = ahead_offset;
    lookup(load_index(tile + 4), ahead_page, ahead_offset);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
  const bool has_values = l > 0.f;
  const float inv = output_scale / fmaxf(l, 1.0e-20f);
  float v[16];
#pragma unroll
  for (uint32_t c = 0; c < 4; ++c) {
    v[2 * c] = o[c][0]; v[2 * c + 1] = o[c][2];
    v[8 + 2 * c] = o[c][1]; v[9 + 2 * c] = o[c][3];
  }
#pragma unroll
  for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
  const int32_t qo_head = first_head + int32_t(g);
  const nv_bfloat16* gptr = gate + (int64_t(row) * 16 + qo_head) * 256 + dim0;
  nv_bfloat16* optr = out + int64_t(row) * out_stride_row + qo_head * 256 + dim0;
#pragma unroll
  for (uint32_t h = 0; h < 2; ++h) {
    uint4 gate8 = reinterpret_cast<const uint4*>(gptr)[h], out8;
    const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
    nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
      ov[j] = __float2bfloat16(attn * sigmoid(__bfloat162float(gv[j])));
    }
    reinterpret_cast<uint4*>(optr)[h] = out8;
  }
}

struct DirectSharedStorageNVFP4 {
  uint8_t k[2][64][144];
  uint8_t v[2][64][144];
  uint2 q[16][32];
  uint2 p[4][32];
  float row_max[kNumWarps][8];
  float row_sum[kNumWarps][8];
};

// group_size=8 specialized direct-group reader (41.25 KB SMEM, zero expand_qsa_selection, zero r=1 dead work).
template <bool USE_ROW_MAP>
__global__ void __launch_bounds__(kNumThreads, USE_ROW_MAP ? 5 : 1) DirectGroupG8NVFP4Kernel(
    const nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ v_data,
    const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const nv_bfloat16* __restrict__ gate,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    float score_scale,
    float output_scale,
    int64_t q_stride_row,
    int64_t data_stride_block,
    int64_t data_stride_token,
    int64_t data_stride_head,
    int64_t sf_stride_block,
    int64_t sf_stride_token,
    int64_t sf_stride_head,
    int64_t table_stride_req,
    int64_t out_stride_row,
    int32_t num_rows,
    int32_t num_requests,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t topk,
    int32_t ratio,
    int32_t num_splits) {
  int32_t row = blockIdx.x;
  if constexpr (USE_ROW_MAP) {
    if (row >= counts[1]) return;
    row = row_map[row];
  }
  const int32_t kv_head = blockIdx.y;
  const int32_t split = blockIdx.z;
  const uint32_t warp = threadIdx.x / 32u;
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t g = lane / 4u;
  const uint32_t t = lane % 4u;

  const int32_t request = token_to_req[row];
  const bool request_ok = (request >= 0 && request < num_requests);
  const int64_t table_row = int64_t(min(max(request, 0), num_requests - 1)) * table_stride_req;
  const int32_t first_head = kv_head * 8;

  const int32_t pos = positions[row];
  const int32_t len = max(0, pos + 1);
  const int32_t vis = len / ratio;
  const int32_t sel_groups = min(vis, topk);
  const int32_t sel_tokens = sel_groups * ratio;
  const int32_t valid_count = sel_tokens + (len % ratio);

  using Traits = KvTraits<KvFormat::kNVFP4>;
  constexpr uint32_t kTileTokens = Traits::kTileTokens;
  constexpr uint32_t kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;
  constexpr uint32_t kQkTiles = kWarpTokens / 8;

  __shared__ DirectSharedStorageNVFP4 smem;

  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;

  const uint32_t page_shift = 32u - __clz(uint32_t(page_size) - 1u);
  const int32_t page_mask = page_size - 1;

  const int32_t tile_end = (valid_count + int(kTileTokens) - 1) / int(kTileTokens);
  const int32_t owned_column = int32_t(kWarpTokens * warp + lane);
  const int32_t* row_groups = (groups != nullptr) ? (groups + int64_t(row) * topk) : nullptr;

  auto load_index = [&](int32_t tile) -> int32_t {
    const int32_t col = tile * int(kTileTokens) + owned_column;
    if (lane >= kWarpTokens || col >= valid_count) return -1;
    if (row_groups == nullptr || sel_groups < topk && col < sel_tokens) {
      return col;
    }
    if (col < sel_tokens) {
      const int32_t grp = row_groups[col >> 2];
      return (grp >= 0) ? (grp * 4 + (col & 3)) : -1;
    }
    return vis * 4 + (col - sel_tokens);
  };

  auto lookup = [&](int32_t index, int32_t& page, int32_t& offset) {
    const int32_t safe = max(index, 0);
    const int32_t logical_page = safe >> page_shift;
    offset = safe & page_mask;
    page = (request_ok && index >= 0 && logical_page < table_width)
               ? block_table[table_row + logical_page]
               : -1;
  };

  auto locate = [&](int32_t page, int32_t offset, int64_t& data_offset, int64_t& sf_offset) -> uint32_t {
    const bool valid = (page >= 0 && page < num_blocks);
    const int64_t block = valid ? page : 0;
    data_offset = block * data_stride_block + offset * data_stride_token + kv_head * data_stride_head;
    sf_offset = block * sf_stride_block + offset * sf_stride_token + kv_head * sf_stride_head;
    return __ballot_sync(0xffffffffu, valid);
  };

  int32_t index0 = load_index(split);
  int32_t index1 = load_index(split + num_splits);
  int32_t index2 = load_index(split + 2 * num_splits);
  int32_t index3 = load_index(split + 3 * num_splits);

  int32_t page, offset, next_page, next_offset;
  int64_t data_offset, sf_offset;
  lookup(index0, page, offset);
  lookup(index1, next_page, next_offset);
  uint32_t valid = locate(page, offset, data_offset, sf_offset);

  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;

  Nvfp4Sources src = gather_nvfp4(data_offset, sf_offset, valid, lane);
  if (split < tile_end) {
    if constexpr (USE_ROW_MAP) copy_nvfp4_ca(k_rows, k_data, k_sf, src, lane);
    else copy_nvfp4(k_rows, k_data, k_sf, src, lane);
  }
  cp_async::commit_group();
  if (split < tile_end) {
    if constexpr (USE_ROW_MAP) copy_nvfp4_ca(v_rows, v_data, v_sf, src, lane);
    else copy_nvfp4(v_rows, v_data, v_sf, src, lane);
  }
  cp_async::commit_group();

  uint32_t next_valid = locate(next_page, next_offset, data_offset, sf_offset);
  Nvfp4Sources next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
  lookup(index2, next_page, next_offset);
  int32_t ahead_index = index3;

#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    const uint32_t s = e / 32u;
    const uint32_t eg = (e % 32u) / 4u;
    const uint32_t et = e % 4u;
    const nv_bfloat16* src = q + int64_t(row) * q_stride_row + (first_head + int(eg)) * 256 +
                             qk_dim<KvFormat::kNVFP4>(s, et);
    smem.q[s][e % 32u] = *reinterpret_cast<const uint2*>(src);
  }

  float o[4][4] = {};  // Only r=0 (indices 0, 1, 4, 5 -> packed into 0, 1, 2, 3)
  float m = kMaskedScore, l = 0.f;
  __syncthreads();
  uint2 q_reg[USE_ROW_MAP ? 1 : 16];
  if constexpr (!USE_ROW_MAP) {
#pragma unroll
    for (uint32_t qp = 0; qp < 16; ++qp) q_reg[qp] = smem.q[qp][lane];
  }

  uint32_t stage = 0;
  for (int32_t tile = split; tile < tile_end; tile += num_splits, stage ^= 1) {
    const bool has_next = tile + num_splits < tile_end;
    cp_async::wait_group<1>();
    __syncwarp();
    if (has_next) {
      if constexpr (USE_ROW_MAP) copy_nvfp4_ca(k_rows + (stage ^ 1) * kStageBytes, k_data, k_sf, next_src, lane);
      else copy_nvfp4(k_rows + (stage ^ 1) * kStageBytes, k_data, k_sf, next_src, lane);
    }
    cp_async::commit_group();

    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    const uint8_t* k1 = k0 + 8 * kRowBytes;
    uint2 sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
    uint2 sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
      const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
      const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
      const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t pair = 4 * h + i;
        uint32_t d0[4], d1[4];
        e2m1x8_to_bf16x8_x2p120(w0[i], d0);
        e2m1x8_to_bf16x8_x2p120(w1[i], d1);
        const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          d0[k] = mul_bf16x2(d0[k], scale0);
          d1[k] = mul_bf16x2(d1[k], scale1);
        }
        uint2 q2 = USE_ROW_MAP ? smem.q[2 * pair][lane] : q_reg[2 * pair];
        uint32_t a0[4] = {q2.x, 0u, q2.y, 0u};
        uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, a0, b);
        q2 = USE_ROW_MAP ? smem.q[2 * pair + 1][lane] : q_reg[2 * pair + 1];
        uint32_t a1[4] = {q2.x, 0u, q2.y, 0u};
        uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, a1, b2);
      }
    }

    // Only r=0: j = 0, 1, 4, 5
    bool ok0, ok1, ok4, ok5;
    auto mask_j = [&](uint32_t j, bool& ok_flag) {
      ok_flag = ((valid >> (8 * (j / 4) + 2 * t + j % 2)) & 1u) != 0u;
      s[j] = ok_flag ? s[j] * score_scale : kMaskedScore;
    };
    mask_j(0, ok0); mask_j(1, ok1); mask_j(4, ok4); mask_j(5, ok5);
    float rmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
    rmax = fmaxf(rmax, math::shfl_xor_sync(rmax, 1));
    rmax = fmaxf(rmax, math::shfl_xor_sync(rmax, 2));
    if (t == 0) smem.row_max[warp][g] = rmax;

    __syncthreads();
    if (has_next) {
      if constexpr (USE_ROW_MAP) copy_nvfp4_ca(v_rows + (stage ^ 1) * kStageBytes, v_data, v_sf, next_src, lane);
      else copy_nvfp4(v_rows + (stage ^ 1) * kStageBytes, v_data, v_sf, next_src, lane);
    }
    cp_async::commit_group();

    float m_new = m;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) m_new = fmaxf(m_new, smem.row_max[w][g]);
    s[0] = ok0 ? math::ptx_exp2(s[0] - m_new) : 0.f;
    s[1] = ok1 ? math::ptx_exp2(s[1] - m_new) : 0.f;
    s[4] = ok4 ? math::ptx_exp2(s[4] - m_new) : 0.f;
    s[5] = ok5 ? math::ptx_exp2(s[5] - m_new) : 0.f;
    float rsum = ((s[0] + s[1]) + s[4]) + s[5];
    rsum += math::shfl_xor_sync(rsum, 1);
    rsum += math::shfl_xor_sync(rsum, 2);
    if (t == 0) smem.row_sum[warp][g] = rsum;

#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint32_t*>(&smem.p[token / 16][lane])[token / 8 % 2] =
          pack2<nv_bfloat16>(s[4 * i], s[4 * i + 1]);
    }
    cp_async::wait_group<2>();
    __syncthreads();

    const float alpha = math::ptx_exp2(m - m_new);
    float tile_sum = 0.f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.row_sum[w][g];
    l = l * alpha + tile_sum;
    m = m_new;
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      o[c][0] *= alpha; o[c][1] *= alpha; o[c][2] *= alpha; o[c][3] *= alpha;
    }

    const uint8_t* v_tile = &smem.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint2 p2 = smem.p[kk][lane];
      uint32_t a[4] = {p2.x, 0u, p2.y, 0u};
      uint32_t d[4][4];
      uint32_t w[4], sf_packed = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
        w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
        sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
      }
      const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        e2m1x8_pairs_to_bf16x8_x2p120(
            __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t h = c / 2, k = 2 * (c % 2);
        uint32_t b[4] = {d[h][k], d[2 + h][k], d[h][k + 1], d[2 + h][k + 1]};
        float acc8[8] = {o[c][0], o[c][1], 0.f, 0.f, o[c][2], o[c][3], 0.f, 0.f};
        mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(acc8, a, b);
        o[c][0] = acc8[0]; o[c][1] = acc8[1]; o[c][2] = acc8[4]; o[c][3] = acc8[5];
      }
    }

    valid = next_valid;
    next_valid = locate(next_page, next_offset, data_offset, sf_offset);
    next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
    lookup(ahead_index, next_page, next_offset);
    ahead_index = load_index(tile + 4 * num_splits);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
  const bool has_values = l > 0.f;
  const float inv = output_scale / fmaxf(l, 1.0e-20f);
  float v[16];
#pragma unroll
  for (uint32_t c = 0; c < 4; ++c) {
    v[2 * c] = o[c][0];
    v[2 * c + 1] = o[c][2];
    v[8 + 2 * c] = o[c][1];
    v[9 + 2 * c] = o[c][3];
  }
#pragma unroll
  for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
  const int32_t qo_head = first_head + int32_t(g);
  if (num_splits == 1) {
    const nv_bfloat16* gptr = gate + (int64_t(row) * 16 + qo_head) * 256 + dim0;
    nv_bfloat16* optr = out + int64_t(row) * out_stride_row + qo_head * 256 + dim0;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      uint4 gate8 = reinterpret_cast<const uint4*>(gptr)[h], out8;
      const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
      nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
        ov[j] = __float2bfloat16(attn * sigmoid(__bfloat162float(gv[j])));
      }
      reinterpret_cast<uint4*>(optr)[h] = out8;
    }
  } else {
    const int64_t partial_row = (int64_t(split) * num_rows + row) * 16 + qo_head;
    float4* partial = reinterpret_cast<float4*>(partial_out + partial_row * 256 + dim0);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      partial[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
    }
    if (warp == 0 && t == 0) {
      partial_lse[partial_row] = has_values ? m + math::ptx_log2(l) : -math::inf;
    }
  }
}

template <int W_PAIRS>
struct MultiPairSparseSmem {
  static constexpr int kBitsetGroups = 32768;
  static constexpr int kBitsetWords = kBitsetGroups / 8;
  union {
    struct {
      uint32_t bitset[kBitsetWords];
      uint32_t warp_cnt[2][4];
    } init;
    struct {
      uint8_t k[2][64][144];
      uint8_t v[2][64][144];
      uint4 p[W_PAIRS][4][32];
      float row_max[W_PAIRS][4][16];
      float row_sum[W_PAIRS][4][16];
    } loop;
  };
  uint4 q[W_PAIRS][16][32];
  uint32_t u_list[W_PAIRS * 2 * 513];
  uint16_t row_tok_valid[3][W_PAIRS * 2][4];
};

// 4-row grouped sparse QSA prefill reader sharing KV loads across consecutive rows.
template <int W_PAIRS, int MAX_BLKS>
__global__ void __launch_bounds__(128, MAX_BLKS) MultiPairSparseG8Kernel(
    const nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ v_data,
    const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ sparse_rows,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const nv_bfloat16* __restrict__ gate,
    nv_bfloat16* __restrict__ out,
    float score_scale,
    float output_scale,
    int64_t q_stride_row,
    int64_t data_stride_block,
    int64_t data_stride_token,
    int64_t data_stride_head,
    int64_t sf_stride_block,
    int64_t sf_stride_token,
    int64_t sf_stride_head,
    int64_t table_stride_req,
    int64_t out_stride_row,
    int32_t num_requests,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t topk,
    int32_t ratio) {
  constexpr int W_ROWS = W_PAIRS * 2;
  constexpr int kThreads = 128;
  constexpr int kBitsetGroups = MultiPairSparseSmem<W_PAIRS>::kBitsetGroups;
  const int32_t total_sparse = counts[1];
  const int32_t base_idx = blockIdx.x * W_ROWS;
  if (base_idx >= total_sparse) return;

  const int32_t kv_head = blockIdx.y;
  const int32_t first_head = kv_head * 8;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32u;
  const uint32_t lane = tid % 32u;
  const uint32_t g = lane / 4u;
  const uint32_t t = lane % 4u;

  using Traits = KvTraits<KvFormat::kNVFP4>;
  constexpr uint32_t kTileTokens = Traits::kTileTokens;
  constexpr uint32_t kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;
  constexpr uint32_t kQkTiles = kWarpTokens / 8;
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;
  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<MultiPairSparseSmem<W_PAIRS>*>(smem_raw);

  int32_t rows[W_ROWS];
  int32_t reqs[W_ROWS];
  int32_t poss[W_ROWS];
  int32_t max_pos = 0;
#pragma unroll
  for (int r = 0; r < W_ROWS; ++r) {
    int32_t idx = base_idx + r;
    int32_t row = (idx < total_sparse) ? sparse_rows[idx] : -1;
    rows[r] = row;
    reqs[r] = (row >= 0) ? token_to_req[row] : -1;
    poss[r] = (row >= 0) ? positions[row] : -1;
    if (poss[r] > max_pos) max_pos = poss[r];
  }
  const int32_t req0 = reqs[0];
  const bool request_ok = (req0 >= 0 && req0 < num_requests);
  const int64_t table_row = int64_t(min(max(req0, 0), num_requests - 1)) * table_stride_req;
  const int32_t max_grp_limit = min(kBitsetGroups, max_pos / ratio + 1);
  const int32_t n_words = (max_grp_limit + 7) / 8;

  for (uint32_t i = tid; i < uint32_t(n_words); i += kThreads) {
    smem.init.bitset[i] = 0u;
  }
  __syncthreads();

  const int32_t total_items = W_ROWS * topk;
  for (int32_t item = int32_t(tid); item < total_items; item += kThreads) {
    int r = item / topk;
    int k = item % topk;
    int32_t row = rows[r];
    if (row >= 0 && reqs[r] == req0) {
      int32_t vis_r = (poss[r] + 1) / ratio;
      int32_t grp = groups[int64_t(row) * topk + k];
      if (grp >= 0 && grp < min(vis_r, kBitsetGroups)) {
        atomicOr(&smem.init.bitset[grp >> 3], 1u << ((grp & 7) * 4 + r));
      }
    }
  }
  if (tid < uint32_t(W_ROWS)) {
    int r = int(tid);
    if (rows[r] >= 0 && reqs[r] == req0) {
      int32_t len_r = poss[r] + 1;
      int32_t vis_r = len_r / ratio;
      if ((len_r % ratio) != 0 && vis_r < kBitsetGroups) {
        atomicOr(&smem.init.bitset[vis_r >> 3], 1u << ((vis_r & 7) * 4 + r));
      }
    }
  }

#pragma unroll
  for (int pr = 0; pr < W_PAIRS; ++pr) {
    const int32_t r0 = (reqs[2 * pr + 0] == req0) ? rows[2 * pr + 0] : -1;
    const int32_t r1 = (reqs[2 * pr + 1] == req0) ? rows[2 * pr + 1] : -1;
#pragma unroll
    for (uint32_t i = 0; i < kQLoads; ++i) {
      const uint32_t e = tid + i * kNumThreads;
      const uint32_t s = e / 32u;
      const uint32_t eg = (e % 32u) / 4u;
      const uint32_t et = e % 4u;
      const uint32_t dim = qk_dim<KvFormat::kNVFP4>(s, et);
      const int64_t head_dim_off = int64_t(first_head + int(eg)) * 256 + dim;
      uint2 q0 = (r0 >= 0) ? *reinterpret_cast<const uint2*>(q + int64_t(r0) * q_stride_row + head_dim_off)
                           : make_uint2(0u, 0u);
      uint2 q1 = (r1 >= 0) ? *reinterpret_cast<const uint2*>(q + int64_t(r1) * q_stride_row + head_dim_off)
                           : make_uint2(0u, 0u);
      smem.q[pr][e / 32u][e % 32u] = make_uint4(q0.x, q1.x, q0.y, q1.y);
    }
  }
  __syncthreads();

  uint32_t u_count_acc = 0u;
  uint32_t wc_buf = 0u;
  for (int32_t iter_base = 0; iter_base < max_grp_limit; iter_base += kThreads, wc_buf ^= 1u) {
    const int32_t g_idx = iter_base + int32_t(tid);
    uint32_t m = 0u;
    if (g_idx < max_grp_limit) {
      uint32_t word = smem.init.bitset[g_idx >> 3];
      m = (word >> ((g_idx & 7) * 4)) & 0xfu;
    }
    const uint32_t active = __ballot_sync(0xffffffffu, m != 0u);
    if (lane == 0) smem.init.warp_cnt[wc_buf][warp] = __popc(active);
    __syncthreads();
    uint32_t warp_off = u_count_acc;
#pragma unroll
    for (uint32_t w = 0; w < 4; ++w) {
      uint32_t wc = smem.init.warp_cnt[wc_buf][w];
      if (w < warp) warp_off += wc;
      u_count_acc += wc;
    }
    if (m != 0u) {
      uint32_t rank = __popc(active & ((1u << lane) - 1u));
      smem.u_list[warp_off + rank] = (uint32_t(g_idx) << 4) | m;
    }
  }
  __syncthreads();
  const int32_t u_count = int32_t(u_count_acc);
  const int32_t groups_per_tile = int(kTileTokens) / ratio;
  const int32_t tile_end = (u_count + groups_per_tile - 1) / groups_per_tile;

  const uint32_t page_shift = 32u - __clz(uint32_t(page_size) - 1u);
  const int32_t page_mask = page_size - 1;
  const int32_t owned_column = int32_t(kWarpTokens * warp + lane);

  auto load_group_token = [&](int32_t tile, uint32_t& out_mask) -> int32_t {
    if (lane >= kWarpTokens || tile >= tile_end) {
      out_mask = 0u;
      return -1;
    }
    int32_t tok_in_tile = owned_column;
    int32_t grp_idx = tile * groups_per_tile + (tok_in_tile / ratio);
    if (grp_idx >= u_count) {
      out_mask = 0u;
      return -1;
    }
    uint32_t entry = smem.u_list[grp_idx];
    out_mask = entry & 0xfu;
    return int32_t(entry >> 4) * ratio + (tok_in_tile % ratio);
  };

  auto lookup = [&](int32_t index, int32_t& page, int32_t& offset) {
    const int32_t safe = max(index, 0);
    const int32_t logical_page = safe >> page_shift;
    offset = safe & page_mask;
    page = (request_ok && index >= 0 && logical_page < table_width)
               ? block_table[table_row + logical_page]
               : -1;
  };

  auto locate_multi = [&](int32_t page, int32_t offset, int32_t index, uint32_t tok_mask,
                          int64_t& data_offset, int64_t& sf_offset, uint32_t slot3) -> uint32_t {
    const bool page_ok = (page >= 0 && page < num_blocks && index >= 0);
    const int64_t block = page_ok ? page : 0;
    data_offset = block * data_stride_block + offset * data_stride_token + kv_head * data_stride_head;
    sf_offset = block * sf_stride_block + offset * sf_stride_token + kv_head * sf_stride_head;
#pragma unroll
    for (int r = 0; r < W_ROWS; ++r) {
      bool r_ok = page_ok && ((tok_mask & (1u << r)) != 0u) && (index <= poss[r]);
      uint32_t bm = __ballot_sync(0xffffffffu, r_ok);
      if (lane == 0) smem.row_tok_valid[slot3][r][warp] = uint16_t(bm & 0xffffu);
    }
    return __ballot_sync(0xffffffffu, page_ok);
  };

  uint32_t tm0 = 0, tm1 = 0, tm2 = 0, tm3 = 0;
  int32_t idx0 = load_group_token(0, tm0);
  int32_t idx1 = load_group_token(1, tm1);
  int32_t idx2 = load_group_token(2, tm2);
  int32_t idx3 = load_group_token(3, tm3);

  int32_t page, offset, next_page = -1, next_offset = 0;
  lookup(idx0, page, offset);
  lookup(idx1, next_page, next_offset);

  int64_t data_offset = 0, sf_offset = 0;
  uint32_t valid_copy = locate_multi(page, offset, idx0, tm0, data_offset, sf_offset, 0u);
  Nvfp4Sources src = gather_nvfp4(data_offset, sf_offset, valid_copy, lane);

  uint8_t* const k_rows = &smem.loop.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.loop.v[0][kWarpTokens * warp][0];

  if (0 < tile_end) copy_nvfp4_ca(k_rows, k_data, k_sf, src, lane);
  cp_async::commit_group();
  if (0 < tile_end) copy_nvfp4_ca(v_rows, v_data, v_sf, src, lane);
  cp_async::commit_group();

  uint32_t next_copy = locate_multi(next_page, next_offset, idx1, tm1, data_offset, sf_offset, 1u);
  Nvfp4Sources next_src = gather_nvfp4(data_offset, sf_offset, next_copy, lane);
  lookup(idx2, next_page, next_offset);
  int32_t cur_next_idx = idx2, ahead_idx = idx3;
  uint32_t cur_next_tm = tm2, ahead_tm = tm3;

  float o[W_PAIRS][4][8] = {};
  float m[W_PAIRS][2];
  float l[W_PAIRS][2];
#pragma unroll
  for (int pr = 0; pr < W_PAIRS; ++pr) {
    m[pr][0] = kMaskedScore; m[pr][1] = kMaskedScore;
    l[pr][0] = 0.f; l[pr][1] = 0.f;
  }
  __syncthreads();

  uint32_t stage = 0;
  for (int32_t tile = 0; tile < tile_end; ++tile, stage ^= 1) {
    const bool has_next = tile + 1 < tile_end;
    cp_async::wait_group<1>();
    __syncwarp();
    if (has_next) copy_nvfp4_ca(k_rows + (stage ^ 1) * kStageBytes, k_data, k_sf, next_src, lane);
    cp_async::commit_group();

    float s[W_PAIRS][4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    const uint8_t* k1 = k0 + 8 * kRowBytes;
    uint2 sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
    uint2 sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
      const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
      const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
      const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t pair = 4 * h + i;
        uint32_t d0[4], d1[4];
        e2m1x8_to_bf16x8_x2p120(w0[i], d0);
        e2m1x8_to_bf16x8_x2p120(w1[i], d1);
        const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          d0[k] = mul_bf16x2(d0[k], scale0);
          d1[k] = mul_bf16x2(d1[k], scale1);
        }
        uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
        uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
#pragma unroll
        for (int pr = 0; pr < W_PAIRS; ++pr) {
          uint4 a = smem.q[pr][2 * pair][lane];
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s[pr], &a.x, b);
          a = smem.q[pr][2 * pair + 1][lane];
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s[pr], &a.x, b2);
        }
      }
    }

    const uint32_t slot3 = uint32_t(tile % 3);
    bool ok[W_PAIRS][4 * kQkTiles];
    float m_new[W_PAIRS][2];

#pragma unroll
    for (int pr = 0; pr < W_PAIRS; ++pr) {
      const uint32_t v0 = smem.row_tok_valid[slot3][2 * pr + 0][warp];
      const uint32_t v1 = smem.row_tok_valid[slot3][2 * pr + 1][warp];
      float row_max[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
      for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
        const uint32_t row_valid = ((j / 2) % 2 == 0) ? v0 : v1;
        ok[pr][j] = ((row_valid >> (8 * (j / 4) + 2 * t + j % 2)) & 1u) != 0u;
        s[pr][j] = ok[pr][j] ? s[pr][j] * score_scale : kMaskedScore;
        row_max[(j / 2) % 2] = fmaxf(row_max[(j / 2) % 2], s[pr][j]);
      }
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 1));
        row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 2));
        if (t == 0) smem.loop.row_max[pr][warp][g + 8 * r] = row_max[r];
      }
    }
    __syncthreads();
    if (has_next) copy_nvfp4_ca(v_rows + (stage ^ 1) * kStageBytes, v_data, v_sf, next_src, lane);
    cp_async::commit_group();

#pragma unroll
    for (int pr = 0; pr < W_PAIRS; ++pr) {
      float row_sum[2] = {0.f, 0.f};
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        m_new[pr][r] = m[pr][r];
#pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w)
          m_new[pr][r] = fmaxf(m_new[pr][r], smem.loop.row_max[pr][w][g + 8 * r]);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
        s[pr][j] = ok[pr][j] ? math::ptx_exp2(s[pr][j] - m_new[pr][(j / 2) % 2]) : 0.f;
        row_sum[(j / 2) % 2] += s[pr][j];
      }
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        row_sum[r] += math::shfl_xor_sync(row_sum[r], 1);
        row_sum[r] += math::shfl_xor_sync(row_sum[r], 2);
        if (t == 0) smem.loop.row_sum[pr][warp][g + 8 * r] = row_sum[r];
      }
#pragma unroll
      for (uint32_t i = 0; i < kQkTiles; ++i) {
        const uint32_t token = kWarpTokens * warp + 8 * i;
        reinterpret_cast<uint2*>(&smem.loop.p[pr][token / 16][lane])[token / 8 % 2] = make_uint2(
            pack2<nv_bfloat16>(s[pr][4 * i], s[pr][4 * i + 1]),
            pack2<nv_bfloat16>(s[pr][4 * i + 2], s[pr][4 * i + 3]));
      }
    }
    cp_async::wait_group<2>();
    __syncthreads();

#pragma unroll
    for (int pr = 0; pr < W_PAIRS; ++pr) {
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        const float alpha = math::ptx_exp2(m[pr][r] - m_new[pr][r]);
        float tile_sum = 0.f;
#pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.loop.row_sum[pr][w][g + 8 * r];
        l[pr][r] = l[pr][r] * alpha + tile_sum;
        m[pr][r] = m_new[pr][r];
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          o[pr][c][2 * r] *= alpha;
          o[pr][c][2 * r + 1] *= alpha;
          o[pr][c][2 * r + 4] *= alpha;
          o[pr][c][2 * r + 5] *= alpha;
        }
      }
    }

    const uint8_t* v_tile = &smem.loop.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint32_t d[4][4];
      uint32_t w[4], sf_packed = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
        w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
        sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
      }
      const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        e2m1x8_pairs_to_bf16x8_x2p120(
            __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
      }
#pragma unroll
      for (int pr = 0; pr < W_PAIRS; ++pr) {
        uint4 a = smem.loop.p[pr][kk][lane];
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t h = c / 2, k = 2 * (c % 2);
          uint32_t b[4] = {d[h][k], d[2 + h][k], d[h][k + 1], d[2 + h][k + 1]};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(o[pr][c], &a.x, b);
        }
      }
    }

    next_copy = locate_multi(next_page, next_offset, cur_next_idx, cur_next_tm,
                             data_offset, sf_offset, uint32_t((tile + 2) % 3));
    next_src = gather_nvfp4(data_offset, sf_offset, next_copy, lane);
    lookup(ahead_idx, next_page, next_offset);
    cur_next_idx = ahead_idx; cur_next_tm = ahead_tm;
    ahead_idx = load_group_token(tile + 4, ahead_tm);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
#pragma unroll
  for (int pr = 0; pr < W_PAIRS; ++pr) {
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const int32_t rr = int32_t(2 * pr + r);
      const int32_t target_row = (reqs[rr] == req0) ? rows[rr] : -1;
      if (target_row < 0) continue;
      const bool has_values = l[pr][r] > 0.f;
      const float inv = output_scale / fmaxf(l[pr][r], 1.0e-20f);
      float v[16];
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        v[2 * c] = o[pr][c][2 * r];
        v[2 * c + 1] = o[pr][c][2 * r + 4];
        v[8 + 2 * c] = o[pr][c][2 * r + 1];
        v[9 + 2 * c] = o[pr][c][2 * r + 5];
      }
#pragma unroll
      for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
      const int32_t qo_head = first_head + int32_t(g);
      const nv_bfloat16* gptr = gate + (int64_t(target_row) * 16 + qo_head) * 256 + dim0;
      nv_bfloat16* optr = out + int64_t(target_row) * out_stride_row + qo_head * 256 + dim0;
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        uint4 gate8 = reinterpret_cast<const uint4*>(gptr)[h], out8;
        const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
        nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
          const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
          ov[j] = __float2bfloat16(attn * sigmoid(__bfloat162float(gv[j])));
        }
        reinterpret_cast<uint4*>(optr)[h] = out8;
      }
    }
  }
}

void launch_prefill_hybrid(
    const void* q, const uint8_t* k_data, const uint8_t* v_data,
    const uint8_t* k_sf, const uint8_t* v_sf,
    const int32_t* query_starts, const int32_t* positions,
    const int32_t* groups, const int32_t* block_table, const int32_t* token_to_req,
    const void* gate, void* out,
    int32_t* dense_pairs, int32_t* sparse_rows, int32_t* overflow_rows, int32_t* counts,
    int32_t num_reqs, int32_t num_blocks, int32_t page_size, int32_t table_width,
    int32_t row_begin, int32_t row_end, int32_t topk, int32_t ratio,
    float score_scale, float output_scale,
    int64_t q_stride, int64_t out_stride,
    int64_t data_bs, int64_t data_ts, int64_t data_hs,
    int64_t sf_bs, int64_t sf_ts, int64_t sf_hs, int64_t table_stride,
    int32_t max_dense_pairs, int32_t max_sparse_rows, int32_t max_overflow_rows,
    int32_t min_grouped_rows, cudaStream_t stream) {
  constexpr int32_t kBitsetGroups = MultiPairSparseSmem<2>::kBitsetGroups;
  const int32_t max_bitset_pos = kBitsetGroups * ratio;
  build_qsa_prefill_plan_kernel<<<1, 256, 0, stream>>>(
      query_starts, positions, dense_pairs, sparse_rows, overflow_rows, counts,
      num_reqs, row_begin, row_end, topk * ratio, max_bitset_pos, min_grouped_rows,
      groups != nullptr ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (max_dense_pairs > 0) {
    PairDensePagedNVFP4Kernel<<<dim3(max_dense_pairs, 2), kNumThreads, 0, stream>>>(
        static_cast<const nv_bfloat16*>(q), k_data, v_data, k_sf, v_sf,
        dense_pairs, counts, positions, block_table, token_to_req,
        static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out),
        score_scale, output_scale,
        q_stride, data_bs, data_ts, data_hs, sf_bs, sf_ts, sf_hs, table_stride, out_stride,
        num_reqs, num_blocks, page_size, table_width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (groups != nullptr && max_sparse_rows > 0) {
    constexpr size_t smem_bytes = sizeof(MultiPairSparseSmem<2>);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        MultiPairSparseG8Kernel<2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    const int32_t sparse_grid_x = (max_sparse_rows + 3) / 4;
    MultiPairSparseG8Kernel<2, 3><<<dim3(sparse_grid_x, 2, 1), 128, smem_bytes, stream>>>(
        static_cast<const nv_bfloat16*>(q), k_data, v_data, k_sf, v_sf,
        sparse_rows, counts, groups, positions, block_table, token_to_req,
        static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out),
        score_scale, output_scale,
        q_stride, data_bs, data_ts, data_hs, sf_bs, sf_ts, sf_hs, table_stride, out_stride,
        num_reqs, num_blocks, page_size, table_width, topk, ratio);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (groups != nullptr && max_overflow_rows > 0) {
    DirectOrigG8<5, true><<<dim3(max_overflow_rows, 2, 1), kNumThreads, 0, stream>>>(
        static_cast<const nv_bfloat16*>(q), k_data, v_data, k_sf, v_sf,
        overflow_rows, counts + 1, groups, positions, block_table, token_to_req,
        static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out),
        score_scale, output_scale,
        q_stride, data_bs, data_ts, data_hs, sf_bs, sf_ts, sf_hs, table_stride, out_stride,
        num_reqs, num_blocks, page_size, table_width, topk, ratio);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void launch_decode_direct(
    const void* q, const uint8_t* k_data, const uint8_t* v_data,
    const uint8_t* k_sf, const uint8_t* v_sf,
    const int32_t* groups, const int32_t* positions,
    const int32_t* block_table, const int32_t* token_to_req,
    const void* gate, void* out,
    float* partial_out, float* partial_lse,
    int32_t rows, int32_t num_reqs, int32_t num_blocks, int32_t page_size, int32_t table_width,
    int32_t topk, int32_t ratio, int32_t splits,
    float score_scale, float output_scale,
    int64_t q_stride, int64_t out_stride,
    int64_t data_bs, int64_t data_ts, int64_t data_hs,
    int64_t sf_bs, int64_t sf_ts, int64_t sf_hs, int64_t table_stride,
    cudaStream_t stream) {
  if (rows <= 0) return;
  DirectGroupG8NVFP4Kernel<false><<<dim3(rows, 2, splits), kNumThreads, 0, stream>>>(
      static_cast<const nv_bfloat16*>(q), k_data, v_data, k_sf, v_sf,
      nullptr, nullptr, groups, positions, block_table, token_to_req,
      static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out),
      splits > 1 ? partial_out : nullptr, splits > 1 ? partial_lse : nullptr,
      score_scale, output_scale,
      q_stride, data_bs, data_ts, data_hs, sf_bs, sf_ts, sf_hs, table_stride, out_stride,
      rows, num_reqs, num_blocks, page_size, table_width, topk, ratio, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (splits > 1) {
    const MergeParams merge{
        static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out),
        partial_out, partial_lse, out_stride, 256, rows, 16, splits};
    const int warps = min(int(kMergeWarps<KvFormat::kNVFP4>), (splits + kMergeDepth - 1) / kMergeDepth);
    const dim3 grid(rows, 16);
    if (warps == 1) {
      MergeKernel<KvFormat::kNVFP4, true><<<grid, 32, 0, stream>>>(merge);
    } else {
      MergeKernel<KvFormat::kNVFP4><<<grid, 32 * warps, 0, stream>>>(merge);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace lmdeploy::qwen4_nvfp4_reader
"""


@cache
def _compile_reader():
    import flashinfer
    from torch.utils.cpp_extension import load_inline

    include = Path(flashinfer.__file__).resolve().parent / 'data' / 'include'
    header = include / 'flashinfer' / 'attention' / 'qsa_sparse_paged.cuh'
    if Version(flashinfer.__version__) < Version('0.7.6') or not header.is_file():
        raise RuntimeError('Incompatible FlashInfer qsa_sparse_paged.cuh header.')

    cpp_src = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace lmdeploy::qwen4_nvfp4_reader {
void launch_prefill_hybrid(
    const void* q, const uint8_t* k_data, const uint8_t* v_data,
    const uint8_t* k_sf, const uint8_t* v_sf,
    const int32_t* query_starts, const int32_t* positions,
    const int32_t* groups, const int32_t* block_table, const int32_t* token_to_req,
    const void* gate, void* out,
    int32_t* dense_pairs, int32_t* sparse_rows, int32_t* overflow_rows, int32_t* counts,
    int32_t num_reqs, int32_t num_blocks, int32_t page_size, int32_t table_width,
    int32_t row_begin, int32_t row_end, int32_t topk, int32_t ratio,
    float score_scale, float output_scale,
    int64_t q_stride, int64_t out_stride,
    int64_t data_bs, int64_t data_ts, int64_t data_hs,
    int64_t sf_bs, int64_t sf_ts, int64_t sf_hs, int64_t table_stride,
    int32_t max_dense_pairs, int32_t max_sparse_rows, int32_t max_overflow_rows,
    int32_t min_grouped_rows, cudaStream_t stream);

void launch_decode_direct(
    const void* q, const uint8_t* k_data, const uint8_t* v_data,
    const uint8_t* k_sf, const uint8_t* v_sf,
    const int32_t* groups, const int32_t* positions,
    const int32_t* block_table, const int32_t* token_to_req,
    const void* gate, void* out,
    float* partial_out, float* partial_lse,
    int32_t rows, int32_t num_reqs, int32_t num_blocks, int32_t page_size, int32_t table_width,
    int32_t topk, int32_t ratio, int32_t splits,
    float score_scale, float output_scale,
    int64_t q_stride, int64_t out_stride,
    int64_t data_bs, int64_t data_ts, int64_t data_hs,
    int64_t sf_bs, int64_t sf_ts, int64_t sf_hs, int64_t table_stride,
    cudaStream_t stream);
}

void run_prefill_hybrid(
    torch::Tensor q, torch::Tensor k_data, torch::Tensor v_data,
    torch::Tensor k_sf, torch::Tensor v_sf,
    torch::Tensor query_starts, torch::Tensor positions,
    torch::Tensor groups, bool has_groups,
    torch::Tensor block_table, torch::Tensor token_to_req,
    torch::Tensor gate, torch::Tensor out,
    torch::Tensor dense_pairs, torch::Tensor sparse_rows, torch::Tensor overflow_rows,
    torch::Tensor counts,
    int64_t row_begin, int64_t row_end, int64_t topk, int64_t ratio,
    double score_scale, double output_scale,
    int64_t max_dense_pairs, int64_t max_sparse_rows, int64_t max_overflow_rows,
    int64_t min_grouped_rows) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  lmdeploy::qwen4_nvfp4_reader::launch_prefill_hybrid(
      q.data_ptr(), k_data.data_ptr<uint8_t>(), v_data.data_ptr<uint8_t>(),
      k_sf.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
      query_starts.data_ptr<int32_t>(), positions.data_ptr<int32_t>(),
      has_groups ? groups.data_ptr<int32_t>() : nullptr,
      block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
      gate.data_ptr(), out.data_ptr(),
      dense_pairs.data_ptr<int32_t>(),
      sparse_rows.data_ptr<int32_t>(), overflow_rows.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      static_cast<int32_t>(block_table.size(0)),
      static_cast<int32_t>(k_data.size(0)), static_cast<int32_t>(k_data.size(1)),
      static_cast<int32_t>(block_table.size(1)),
      static_cast<int32_t>(row_begin), static_cast<int32_t>(row_end),
      static_cast<int32_t>(topk), static_cast<int32_t>(ratio),
      static_cast<float>(score_scale), static_cast<float>(output_scale),
      static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(out.stride(0)),
      static_cast<int64_t>(k_data.stride(0)), static_cast<int64_t>(k_data.stride(1)),
      static_cast<int64_t>(k_data.stride(2)),
      static_cast<int64_t>(k_sf.stride(0)), static_cast<int64_t>(k_sf.stride(1)),
      static_cast<int64_t>(k_sf.stride(2)), static_cast<int64_t>(block_table.stride(0)),
      static_cast<int32_t>(max_dense_pairs), static_cast<int32_t>(max_sparse_rows),
      static_cast<int32_t>(max_overflow_rows), static_cast<int32_t>(min_grouped_rows),
      stream);
}

void run_decode_direct(
    torch::Tensor q, torch::Tensor k_data, torch::Tensor v_data,
    torch::Tensor k_sf, torch::Tensor v_sf,
    torch::Tensor groups, bool has_groups, torch::Tensor positions,
    torch::Tensor block_table, torch::Tensor token_to_req,
    torch::Tensor gate, torch::Tensor out,
    torch::Tensor partial_out, torch::Tensor partial_lse,
    int64_t topk, int64_t ratio, int64_t splits,
    double score_scale, double output_scale) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  lmdeploy::qwen4_nvfp4_reader::launch_decode_direct(
      q.data_ptr(), k_data.data_ptr<uint8_t>(), v_data.data_ptr<uint8_t>(),
      k_sf.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
      has_groups ? groups.data_ptr<int32_t>() : nullptr,
      positions.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
      gate.data_ptr(), out.data_ptr(),
      splits > 1 ? partial_out.data_ptr<float>() : nullptr,
      splits > 1 ? partial_lse.data_ptr<float>() : nullptr,
      static_cast<int32_t>(q.size(0)), static_cast<int32_t>(block_table.size(0)),
      static_cast<int32_t>(k_data.size(0)), static_cast<int32_t>(k_data.size(1)),
      static_cast<int32_t>(block_table.size(1)),
      static_cast<int32_t>(topk), static_cast<int32_t>(ratio), static_cast<int32_t>(splits),
      static_cast<float>(score_scale), static_cast<float>(output_scale),
      static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(out.stride(0)),
      static_cast<int64_t>(k_data.stride(0)), static_cast<int64_t>(k_data.stride(1)),
      static_cast<int64_t>(k_data.stride(2)),
      static_cast<int64_t>(k_sf.stride(0)), static_cast<int64_t>(k_sf.stride(1)),
      static_cast<int64_t>(k_sf.stride(2)), static_cast<int64_t>(block_table.stride(0)),
      stream);
}
"""
    ext_name = 'lmdeploy_qwen4_nvfp4_reader_v8'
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
        cpp_sources=[cpp_src],
        cuda_sources=[_KERNEL_CUDA_SOURCE],
        functions=['run_prefill_hybrid', 'run_decode_direct'],
        extra_include_paths=[str(include)],
        extra_cuda_cflags=[
            '-O3', '-DNDEBUG', '-std=c++17', '-use_fast_math', '--expt-relaxed-constexpr',
            '-gencode=arch=compute_90a,code=sm_90a',
            '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__',
            '-U__CUDA_NO_BFLOAT16_CONVERSIONS__', '-U__CUDA_NO_HALF2_OPERATORS__',
            '-DFLASHINFER_ENABLE_BF16', '-DFLASHINFER_ENABLE_FP8_E4M3', '-DFLASHINFER_ENABLE_FP4_E2M1',
        ],
        build_directory=build_dir,
        verbose=False,
    )


@cache
def _is_sm90_supported(dev_idx: int) -> bool:
    return torch.version.cuda is not None and torch.cuda.get_device_capability(dev_idx) == (9, 0)


@cache
def _sm_count(dev_idx: int) -> int:
    return int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)


def read_qwen4_nvfp4_direct_supported(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    topk: int,
    ratio: int,
) -> bool:
    if (not q.is_cuda or not _is_sm90_supported(q.device.index or 0)
            or q.ndim != 3 or q.shape[1:] != (16, 256) or q.dtype != torch.bfloat16
            or gate.shape != q.shape or gate.dtype != torch.bfloat16 or not gate.is_contiguous()
            or out.shape != q.shape or out.dtype != torch.bfloat16):
        return False
    if (q.stride()[1:] != (256, 1) or q.stride(0) < 4096 or q.stride(0) % 8
            or out.stride()[1:] != (256, 1) or out.stride(0) < 4096 or out.stride(0) % 8):
        return False
    if (key_cache.ndim != 4 or key_cache.shape[2:] != (2, 144) or key_cache.dtype != torch.uint8
            or value_cache.shape != key_cache.shape or value_cache.dtype != key_cache.dtype
            or value_cache.stride() != key_cache.stride()):
        return False
    page_size = key_cache.size(1)
    if page_size <= 0 or (page_size & (page_size - 1)) != 0 or ratio != 4 or topk != 512:
        return False
    if (block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1
            or token_to_req.shape != (q.size(0),) or token_to_req.dtype != torch.int32
            or not token_to_req.is_contiguous()):
        return False
    if any(t.data_ptr() % 16 for t in (q, key_cache, value_cache, gate, out)):
        return False
    return _get_reader_mod() is not None


@cache
def _get_reader_mod():
    try:
        return _compile_reader()
    except Exception as exc:
        get_logger('lmdeploy').warning(
            'Failed to compile qwen4_nvfp4_reader CUDA kernel, falling back to FlashInfer: %s', exc)
        return None


def read_qwen4_nvfp4_pair_prefill_supported(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    topk: int,
    ratio: int,
) -> bool:
    return read_qwen4_nvfp4_direct_supported(
        q, key_cache, value_cache, gate, out, block_table, token_to_req, topk, ratio)


def read_qwen4_nvfp4_pair_prefill(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_starts: torch.Tensor,
    positions: torch.Tensor,
    groups: torch.Tensor | None,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    row_begin: int,
    row_end: int,
    topk: int = 512,
    ratio: int = 4,
) -> None:
    rows = q.size(0)
    if rows == 0:
        return
    num_reqs = block_table.size(0)
    max_dense_pairs = (rows + 1) // 2 + num_reqs
    dense_pairs = torch.empty((max_dense_pairs, 2), dtype=torch.int32, device=q.device)
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    min_grouped_rows = 2 * _sm_count(dev_idx)
    has_groups = groups is not None
    if has_groups:
        groups_arg = groups.contiguous()
        max_overflow = rows
        overflow_rows = torch.empty((rows,), dtype=torch.int32, device=q.device)
        if rows < min_grouped_rows:
            sparse_rows = dense_pairs
            max_sparse = 0
        else:
            max_sparse = rows + num_reqs * 3
            sparse_rows = torch.empty((max_sparse,), dtype=torch.int32, device=q.device)
    else:
        sparse_rows = dense_pairs
        overflow_rows = dense_pairs
        groups_arg = dense_pairs
        max_sparse = 0
        max_overflow = 0
    counts = torch.empty((3,), dtype=torch.int32, device=q.device)
    k_data, k_sf = key_cache.split((128, 16), dim=-1)
    v_data, v_sf = value_cache.split((128, 16), dim=-1)
    mod = _get_reader_mod()
    if mod is None:
        raise RuntimeError('qwen4_nvfp4_reader CUDA kernel unavailable.')
    mod.run_prefill_hybrid(
        q, k_data, v_data, k_sf, v_sf,
        query_starts.contiguous(), positions.contiguous(), groups_arg, has_groups,
        block_table, token_to_req, gate, out,
        dense_pairs, sparse_rows, overflow_rows, counts,
        row_begin, row_end, topk, ratio,
        math.log2(math.e) / 16.0, 1.0,
        max_dense_pairs, max_sparse, max_overflow, min_grouped_rows,
    )


_DECODE_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def clear_qsa_scratch() -> None:
    """Release cached decode scratch buffers (e.g., on sleep or graph
    reset)."""
    _DECODE_SCRATCH.clear()


def _get_decode_scratch(device: torch.device, rows: int, splits: int):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.is_current_stream_capturing():
        partial = torch.empty((splits, rows, 16, 256), dtype=torch.float32, device=device)
        lse = torch.empty((splits, rows, 16), dtype=torch.float32, device=device)
        return partial, lse
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    key = (dev_idx, stream_ptr)
    buf = _DECODE_SCRATCH.get(key)
    need_p = splits * rows * 16 * 256
    need_l = splits * rows * 16
    if buf is None or buf[0].numel() < need_p or buf[1].numel() < need_l:
        cap_p = max(need_p, 64 * 32 * 16 * 256)
        cap_l = max(need_l, 64 * 32 * 16)
        buf = (
            torch.empty((cap_p,), dtype=torch.float32, device=device),
            torch.empty((cap_l,), dtype=torch.float32, device=device),
        )
        _DECODE_SCRATCH[key] = buf
    return buf[0][:need_p].view(splits, rows, 16, 256), buf[1][:need_l].view(splits, rows, 16)


def read_qwen4_nvfp4_decode_direct(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    groups: torch.Tensor | None,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    width: int,
    topk: int = 512,
    ratio: int = 4,
) -> None:
    rows = q.size(0)
    if rows == 0:
        return
    num_tiles = (width + 63) // 64
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    sm_count = _sm_count(dev_idx)
    # Match SM90 2 CTAs/SM split rule (and 33 max for width=2051 -> 1 CTA/split when B<=8)
    splits = min(num_tiles, max(1, (2 * sm_count) // (rows * 2)))
    if splits > 64:
        splits = 64
    has_groups = groups is not None
    groups_arg = groups.contiguous() if has_groups else positions
    if splits > 1:
        partial, lse = _get_decode_scratch(q.device, rows, splits)
    else:
        partial = lse = q
    k_data, k_sf = key_cache.split((128, 16), dim=-1)
    v_data, v_sf = value_cache.split((128, 16), dim=-1)
    mod = _get_reader_mod()
    if mod is None:
        raise RuntimeError('qwen4_nvfp4_reader CUDA kernel unavailable.')
    mod.run_decode_direct(
        q, k_data, v_data, k_sf, v_sf,
        groups_arg, has_groups, positions.contiguous(),
        block_table, token_to_req, gate, out,
        partial, lse, topk, ratio, splits,
        math.log2(math.e) / 16.0, 1.0,
    )
