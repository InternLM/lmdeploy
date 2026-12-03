// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/kernels/block_attn/block_attn.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "src/turbomind/core/check.h"

namespace turbomind {

namespace {

template<typename T>
__device__ __forceinline__ float to_f(T x);
template<>
__device__ __forceinline__ float to_f<__half>(__half x)
{
    return __half2float(x);
}
template<>
__device__ __forceinline__ float to_f<float>(float x)
{
    return x;
}
template<>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x)
{
    return __bfloat162float(x);
}

template<typename T>
__device__ __forceinline__ void from_f(T& dst, float x);
template<>
__device__ __forceinline__ void from_f<__half>(__half& dst, float x)
{
    dst = __float2half_rn(x);
}
template<>
__device__ __forceinline__ void from_f<float>(float& dst, float x)
{
    dst = x;
}
template<>
__device__ __forceinline__ void from_f<__nv_bfloat16>(__nv_bfloat16& dst, float x)
{
    dst = __float2bfloat16_rn(x);
}

__device__ __forceinline__ float warp_reduce_sum(float x)
{
    for (int offset = 16; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}

/// Row tile: how many block query rows one CTA handles for a query head.
/// The tile makes every loaded K/V vector serve `ROWS` query rows.
inline int attn_rows(int tq, int nw)
{
    int rows = 0;
    for (const char* name : {"TM_BLOCK_ATTN_ROWS", "DSPINE_ATTN_ROWS"}) {
        if (const char* e = std::getenv(name)) {
            const int v = std::atoi(e);
            if (v == 1 || v == 2 || v == 4) {
                rows = v;
                break;
            }
        }
    }
    if (rows == 0) {
        rows = tq >= 16 ? 2 : 1;
    }
    if (nw == 32 && rows > 2) {
        rows = 2;  // shared-memory cap for 1024-thread CTAs
    }
    return rows > tq ? std::max(tq, 1) : rows;
}

template<typename T, int HD, int NW, int ROWS>
__global__ void block_attn_kernel(T* __restrict__ out,
                                  const T* __restrict__ q,
                                  const T* __restrict__ k_ctx,
                                  const T* __restrict__ v_ctx,
                                  const T* __restrict__ k_blk,
                                  const T* __restrict__ v_blk,
                                  int   tq,
                                  int   tc,
                                  int   nh,
                                  int   nkv,
                                  float scale,
                                  int   window,
                                  int   causal,
                                  int   ring_slots)
{
    constexpr int ND = HD / 32;

    const int bh        = blockIdx.x;
    const int tile      = bh / nh;
    const int h         = bh - tile * nh;
    const int i0        = tile * ROWS;
    const int rows      = min(ROWS, tq - i0);
    const int kvh       = h * nkv / nh;
    const int qpos0     = tc + i0;
    const int first_min = max(0, qpos0 - window + 1);
    const int nkeys_max = causal ? (tc + i0 + rows) : (tc + tq);
    const int lane      = threadIdx.x & 31;
    const int wid       = threadIdx.x >> 5;

    float qd[ROWS][ND];
    float acc[ROWS][ND];
    float m[ROWS], l[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = -CUDART_INF_F;
        l[r] = 0.f;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            qd[r][k]  = 0.f;
            acc[r][k] = 0.f;
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        const T* qrow = q + ((long long)(i0 + r) * nh + h) * HD;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            qd[r][k] = to_f(qrow[lane + k * 32]);
        }
    }

    // All rows in the tile share one K/V stream; rows whose window/causal bound
    // does not include this key skip it, but the load is done once.
    for (int j = first_min + wid; j < nkeys_max; j += NW) {
        const T* krow;
        const T* vrow;
        if (j < tc) {
            const int slot = ring_slots ? (j % ring_slots) : j;
            krow = k_ctx + ((long long)slot * nkv + kvh) * HD;
            vrow = v_ctx + ((long long)slot * nkv + kvh) * HD;
        }
        else {
            krow = k_blk + ((long long)(j - tc) * nkv + kvh) * HD;
            vrow = v_blk + ((long long)(j - tc) * nkv + kvh) * HD;
        }
        float kv[ND], vv[ND];
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            kv[k] = to_f(krow[lane + k * 32]);
            vv[k] = to_f(vrow[lane + k * 32]);
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= rows) {
                break;
            }
            const int qpos      = tc + i0 + r;
            const int first_ctx = max(0, qpos - window + 1);
            if (j < first_ctx || (causal && j > qpos)) {
                continue;
            }
            float part = 0.f;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                part += qd[r][k] * kv[k];
            }
            const float s    = warp_reduce_sum(part) * scale;
            const float mn   = fmaxf(m[r], s);
            const float corr = (m[r] == -CUDART_INF_F) ? 0.f : __expf(m[r] - mn);
            const float e    = __expf(s - mn);
            l[r]             = l[r] * corr + e;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                acc[r][k] = acc[r][k] * corr + e * vv[k];
            }
            m[r] = mn;
        }
    }

    __shared__ float sm[NW][ROWS];
    __shared__ float sl[NW][ROWS];
    __shared__ float sa[NW][ROWS][32][ND];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            sm[wid][r] = m[r];
            sl[wid][r] = l[r];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            sa[wid][r][lane][k] = acc[r][k];
        }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        float M = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            M = fmaxf(M, sm[w][r]);
        }
        float L = 0.f, A[ND];
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            A[k] = 0.f;
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float f = __expf(sm[w][r] - M);
            L += sl[w][r] * f;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                A[k] += sa[w][r][lane][k] * f;
            }
        }
        T* orow = out + ((long long)(i0 + r) * nh + h) * HD;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            T v;
            from_f(v, A[k] / L);
            orow[lane + k * 32] = v;
        }
    }
}

template<typename T, int NW, int ROWS>
__global__ void block_attn_int4_kernel(T* __restrict__ out,
                                       const T* __restrict__ q,
                                       const unsigned char* __restrict__ k_ctx_data,
                                       const T* __restrict__ k_ctx_param,
                                       const unsigned char* __restrict__ v_ctx_data,
                                       const T* __restrict__ v_ctx_param,
                                       const T* __restrict__ k_blk,
                                       const T* __restrict__ v_blk,
                                       int   tq,
                                       int   tc,
                                       int   nh,
                                       int   nkv,
                                       float scale,
                                       int   window,
                                       int   causal,
                                       int   ring_slots)
{
    constexpr int HD = 128;
    constexpr int ND = HD / 32;

    const int bh        = blockIdx.x;
    const int tile      = bh / nh;
    const int h         = bh - tile * nh;
    const int i0        = tile * ROWS;
    const int rows      = min(ROWS, tq - i0);
    const int kvh       = h * nkv / nh;
    const int qpos0     = tc + i0;
    const int first_min = max(0, qpos0 - window + 1);
    const int nkeys_max = causal ? (tc + i0 + rows) : (tc + tq);
    const int lane      = threadIdx.x & 31;
    const int wid       = threadIdx.x >> 5;

    float qd[ROWS][ND];
    float acc[ROWS][ND];
    float m[ROWS], l[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = -CUDART_INF_F;
        l[r] = 0.f;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            qd[r][k]  = 0.f;
            acc[r][k] = 0.f;
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        const T* qrow = q + ((long long)(i0 + r) * nh + h) * HD;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            qd[r][k] = to_f(qrow[lane + k * 32]);
        }
    }

    for (int j = first_min + wid; j < nkeys_max; j += NW) {
        float kv[ND], vv[ND];
        if (j < tc) {
            const long long      row = (long long)(ring_slots ? (j % ring_slots) : j) * nkv + kvh;
            const unsigned short pk =
                *reinterpret_cast<const unsigned short*>(k_ctx_data + row * (HD / 2) + lane * 2);
            const unsigned short pv =
                *reinterpret_cast<const unsigned short*>(v_ctx_data + row * (HD / 2) + lane * 2);
            const float ks = to_f(k_ctx_param[row * 2 + 0]);
            const float kz = to_f(k_ctx_param[row * 2 + 1]);
            const float vs = to_f(v_ctx_param[row * 2 + 0]);
            const float vz = to_f(v_ctx_param[row * 2 + 1]);
            kv[0]          = (float)(pk & 0x0f) * ks + kz;
            kv[1]          = (float)((pk >> 4) & 0x0f) * ks + kz;
            kv[2]          = (float)((pk >> 8) & 0x0f) * ks + kz;
            kv[3]          = (float)((pk >> 12) & 0x0f) * ks + kz;
            vv[0]          = (float)(pv & 0x0f) * vs + vz;
            vv[1]          = (float)((pv >> 4) & 0x0f) * vs + vz;
            vv[2]          = (float)((pv >> 8) & 0x0f) * vs + vz;
            vv[3]          = (float)((pv >> 12) & 0x0f) * vs + vz;
        }
        else {
            const T* krow = k_blk + ((long long)(j - tc) * nkv + kvh) * HD;
            const T* vrow = v_blk + ((long long)(j - tc) * nkv + kvh) * HD;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                kv[k] = to_f(krow[lane + k * 32]);
                vv[k] = to_f(vrow[lane + k * 32]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= rows) {
                break;
            }
            const int qpos      = tc + i0 + r;
            const int first_ctx = max(0, qpos - window + 1);
            if (j < first_ctx || (causal && j > qpos)) {
                continue;
            }
            float part = 0.f;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                part += qd[r][k] * kv[k];
            }
            const float s    = warp_reduce_sum(part) * scale;
            const float mn   = fmaxf(m[r], s);
            const float corr = (m[r] == -CUDART_INF_F) ? 0.f : __expf(m[r] - mn);
            const float e    = __expf(s - mn);
            l[r]             = l[r] * corr + e;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                acc[r][k] = acc[r][k] * corr + e * vv[k];
            }
            m[r] = mn;
        }
    }

    __shared__ float sm[NW][ROWS];
    __shared__ float sl[NW][ROWS];
    __shared__ float sa[NW][ROWS][32][ND];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            sm[wid][r] = m[r];
            sl[wid][r] = l[r];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            sa[wid][r][lane][k] = acc[r][k];
        }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        float M = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            M = fmaxf(M, sm[w][r]);
        }
        float L = 0.f, A[ND];
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            A[k] = 0.f;
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float f = __expf(sm[w][r] - M);
            L += sl[w][r] * f;
#pragma unroll
            for (int k = 0; k < ND; ++k) {
                A[k] += sa[w][r][lane][k] * f;
            }
        }
        T* orow = out + ((long long)(i0 + r) * nh + h) * HD;
#pragma unroll
        for (int k = 0; k < ND; ++k) {
            T v;
            from_f(v, A[k] / L);
            orow[lane + k * 32] = v;
        }
    }
}

template<typename T, int NW>
void launch_attn_rows(void*        out,
                      const void*  q,
                      const void*  k_ctx,
                      const void*  v_ctx,
                      const void*  k_blk,
                      const void*  v_blk,
                      int          tq,
                      int          tc,
                      int          nh,
                      int          nkv,
                      int          hd,
                      float        scale,
                      int          window,
                      int          causal,
                      int          ring_slots,
                      int          rows,
                      cudaStream_t stream)
{
    const int grid = ((tq + rows - 1) / rows) * nh;
    auto      run  = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        block_attn_kernel<T, 128, NW, R><<<grid, NW * 32, 0, stream>>>(
            static_cast<T*>(out), static_cast<const T*>(q), static_cast<const T*>(k_ctx),
            static_cast<const T*>(v_ctx), static_cast<const T*>(k_blk), static_cast<const T*>(v_blk), tq, tc, nh,
            nkv, scale, window, causal, ring_slots);
    };
    if (rows == 1) {
        run(std::integral_constant<int, 1>{});
    }
    else if (rows == 2) {
        run(std::integral_constant<int, 2>{});
    }
    else {
        if constexpr (NW <= 16) {
            run(std::integral_constant<int, 4>{});
        }
        else {
            run(std::integral_constant<int, 2>{});
        }
    }
}

template<typename T, int NW>
void launch_attn_int4_rows(void*        out,
                           const void*  q,
                           const void*  k_ctx_data,
                           const void*  k_ctx_param,
                           const void*  v_ctx_data,
                           const void*  v_ctx_param,
                           const void*  k_blk,
                           const void*  v_blk,
                           int          tq,
                           int          tc,
                           int          nh,
                           int          nkv,
                           int          hd,
                           float        scale,
                           int          window,
                           int          causal,
                           int          ring_slots,
                           int          rows,
                           cudaStream_t stream)
{
    const int grid = ((tq + rows - 1) / rows) * nh;
    auto      run  = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        block_attn_int4_kernel<T, NW, R><<<grid, NW * 32, 0, stream>>>(
            static_cast<T*>(out), static_cast<const T*>(q), static_cast<const unsigned char*>(k_ctx_data),
            static_cast<const T*>(k_ctx_param), static_cast<const unsigned char*>(v_ctx_data),
            static_cast<const T*>(v_ctx_param), static_cast<const T*>(k_blk), static_cast<const T*>(v_blk), tq, tc,
            nh, nkv, scale, window, causal, ring_slots);
    };
    if (rows == 1) {
        run(std::integral_constant<int, 1>{});
    }
    else if (rows == 2) {
        run(std::integral_constant<int, 2>{});
    }
    else {
        if constexpr (NW <= 16) {
            run(std::integral_constant<int, 4>{});
        }
        else {
            run(std::integral_constant<int, 2>{});
        }
    }
}

template<typename T>
void launch_attn(void*        out,
                 const void*  q,
                 const void*  k_ctx,
                 const void*  v_ctx,
                 const void*  k_blk,
                 const void*  v_blk,
                 int          tq,
                 int          tc,
                 int          nh,
                 int          nkv,
                 int          hd,
                 float        scale,
                 int          window,
                 int          causal,
                 int          ring_slots,
                 int          nw,
                 cudaStream_t stream)
{
    TM_CHECK_EQ(hd, 128) << "block attention expects head_dim 128";
    const int rows = attn_rows(tq, nw);
    switch (nw) {
        case 8:
            launch_attn_rows<T, 8>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal,
                                   ring_slots, rows, stream);
            break;
        case 16:
            launch_attn_rows<T, 16>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal,
                                    ring_slots, rows, stream);
            break;
        case 32:
            launch_attn_rows<T, 32>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal,
                                    ring_slots, rows, stream);
            break;
        default: TM_CHECK(false) << "block attention requires 8/16/32 warps";
    }
}

template<typename T>
void launch_attn_int4(void*        out,
                      const void*  q,
                      const void*  k_ctx_data,
                      const void*  k_ctx_param,
                      const void*  v_ctx_data,
                      const void*  v_ctx_param,
                      const void*  k_blk,
                      const void*  v_blk,
                      int          tq,
                      int          tc,
                      int          nh,
                      int          nkv,
                      int          hd,
                      float        scale,
                      int          window,
                      int          causal,
                      int          ring_slots,
                      int          nw,
                      cudaStream_t stream)
{
    TM_CHECK_EQ(hd, 128) << "block int4 attention expects head_dim 128";
    const int rows = attn_rows(tq, nw);
    switch (nw) {
        case 8:
            launch_attn_int4_rows<T, 8>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq,
                                        tc, nh, nkv, hd, scale, window, causal, ring_slots, rows, stream);
            break;
        case 16:
            launch_attn_int4_rows<T, 16>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq,
                                         tc, nh, nkv, hd, scale, window, causal, ring_slots, rows, stream);
            break;
        case 32:
            launch_attn_int4_rows<T, 32>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq,
                                         tc, nh, nkv, hd, scale, window, causal, ring_slots, rows, stream);
            break;
        default: TM_CHECK(false) << "block int4 attention requires 8/16/32 warps";
    }
}

}  // namespace

void invokeBlockAttention(void*        out,
                          const void*  q,
                          const void*  k_ctx,
                          const void*  v_ctx,
                          const void*  k_blk,
                          const void*  v_blk,
                          int          tq,
                          int          tc,
                          int          nh,
                          int          nkv,
                          int          hd,
                          float        scale,
                          int          window,
                          int          causal,
                          int          ring_slots,
                          int          nw,
                          DataType     dtype,
                          cudaStream_t stream)
{
    if (dtype == kBfloat16) {
        launch_attn<__nv_bfloat16>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else if (dtype == kFloat16) {
        launch_attn<__half>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else if (dtype == kFloat32) {
        launch_attn<float>(out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else {
        TM_CHECK(false) << "block attention: unsupported dtype";
    }
}

void invokeBlockAttentionInt4(void*        out,
                              const void*  q,
                              const void*  k_ctx_data,
                              const void*  k_ctx_param,
                              const void*  v_ctx_data,
                              const void*  v_ctx_param,
                              const void*  k_blk,
                              const void*  v_blk,
                              int          tq,
                              int          tc,
                              int          nh,
                              int          nkv,
                              int          hd,
                              float        scale,
                              int          window,
                              int          causal,
                              int          ring_slots,
                              int          nw,
                              DataType     dtype,
                              cudaStream_t stream)
{
    if (dtype == kBfloat16) {
        launch_attn_int4<__nv_bfloat16>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq,
                                        tc, nh, nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else if (dtype == kFloat16) {
        launch_attn_int4<__half>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq, tc, nh,
                                 nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else if (dtype == kFloat32) {
        launch_attn_int4<float>(out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq, tc, nh,
                                nkv, hd, scale, window, causal, ring_slots, nw, stream);
    }
    else {
        TM_CHECK(false) << "block int4 attention: unsupported dtype";
    }
}

}  // namespace turbomind
