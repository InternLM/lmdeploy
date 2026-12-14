// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/kernels/dflash2/dflash2_kernels.h"

#include "src/turbomind/kernels/block_attn/block_attn.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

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

template<typename F>
void DispatchFloat(DataType dtype, F&& f)
{
    switch (dtype) {
        case DataType::kFloat16:
            f(__half{});
            break;
        case DataType::kBfloat16:
            f(__nv_bfloat16{});
            break;
        case DataType::kFloat32:
            f(float{});
            break;
        default:
            TM_CHECK(false) << "DFlash2: unsupported dtype " << dtype;
    }
}

template<typename T>
__global__ void grouped_conv_kernel(T* __restrict__ out,
                                    const T* __restrict__ hidden,
                                    const T* __restrict__ delta,
                                    const T* __restrict__ base,
                                    int rows,
                                    int H,
                                    int G,
                                    int group_size,
                                    int taps,
                                    int block_size)
{
    const long long idx   = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * H;
    if (idx >= total) {
        return;
    }
    const int t   = idx / H;
    const int h   = idx - (long long)t * H;
    const int g   = h / group_size;
    const int pos = t % block_size;

    float acc = 0.f;
    for (int tap = 0; tap < taps; ++tap) {
        if (t - tap < 0) {
            break;
        }
        if (tap > 0 && pos < tap) {
            continue;
        }
        const float hv    = to_f(hidden[(long long)(t - tap) * H + h]);
        const float coeff = to_f(base[tap * H + h]) + to_f(delta[((long long)t * taps + tap) * G + g]);
        acc += coeff * hv;
    }
    from_f(out[idx], acc);
}

template<typename T, int RANK>
__global__ void selector_scores_kernel(float* __restrict__ out,
                                       const T* __restrict__ hidden,      // [B, L, rank]
                                       const float* __restrict__ unary,   // [B, L, K] (fp32)
                                       const T* __restrict__ pred_cb,     // [V, rank]
                                       const T* __restrict__ succ_cb,     // [V, rank]
                                       const int* __restrict__ cand_ids,  // [B, L, K]
                                       const int* __restrict__ anchor,    // [B]
                                       int B,
                                       int L,
                                       int K,
                                       int V,
                                       int rank)
{
    const long long idx   = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)B * L * K * K;
    if (idx >= total) {
        return;
    }
    int       c_ = idx % K;
    long long q  = idx / K;
    int       p_ = q % K;
    q            = q / K;
    int l        = q % L;
    int b        = q / L;

    const int cand = cand_ids[((long long)b * L + l) * K + c_];
    const int pred = (l == 0) ? anchor[b] : cand_ids[((long long)b * L + (l - 1)) * K + p_];

    const T* hrow = hidden + ((long long)b * L + l) * rank;
    const T* prow = pred_cb + (long long)pred * rank;
    const T* srow = succ_cb + (long long)cand * rank;

    float acc = 0.f;
    for (int r = 0; r < rank; ++r) {
        acc += to_f(prow[r]) * to_f(hrow[r]) * to_f(srow[r]);
    }
    // unary is index-aligned with the successor (column) candidate: the
    // reference does `unary_logits[:, :, None]` on a [B,L,K] tensor, which
    // inserts the broadcast axis *before* K (i.e. [B,L,1,K] -> by column).
    out[idx] = unary[((long long)b * L + l) * K + c_] + acc;
}

template<typename T>
void launch_selector(float*       out,
                     const void*  hidden,
                     const void*  unary,
                     const void*  pred_cb,
                     const void*  succ_cb,
                     const int*   cand_ids,
                     const int*   anchor,
                     int          B,
                     int          L,
                     int          K,
                     int          V,
                     int          rank,
                     cudaStream_t stream)
{
    const long long total = (long long)B * L * K * K;
    const int       block = 256;
    const long long grid  = (total + block - 1) / block;
    selector_scores_kernel<T, 0><<<grid, block, 0, stream>>>(out,
                                                             static_cast<const T*>(hidden),
                                                             static_cast<const float*>(unary),
                                                             static_cast<const T*>(pred_cb),
                                                             static_cast<const T*>(succ_cb),
                                                             cand_ids,
                                                             anchor,
                                                             B,
                                                             L,
                                                             K,
                                                             V,
                                                             rank);
}

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

template<int NT>
__device__ __forceinline__ float block_reduce_sum(float v, float* sh)
{
    const int lane = threadIdx.x % 32;
    const int wid  = threadIdx.x / 32;
    v              = warp_reduce_sum(v);
    if (lane == 0) {
        sh[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        v = (lane < NT / 32) ? sh[lane] : 0.f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            sh[0] = v;
        }
    }
    __syncthreads();
    return sh[0];
}

template<typename T>
__global__ void residual_norm_kernel(T* __restrict__ out,
                                     float* __restrict__ residual,
                                     const T* __restrict__ x,
                                     const T* __restrict__ w,
                                     int   rows,
                                     int   cols,
                                     float eps,
                                     int   has_x,
                                     float x_scale)
{
    const int r    = blockIdx.x;
    float*    res  = residual + (long long)r * cols;
    T*        orow = out + (long long)r * cols;
    const T*  xrow = x ? x + (long long)r * cols : nullptr;

    if (has_x && xrow) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            res[c] += to_f(xrow[c]) * x_scale;
        }
    }
    __syncthreads();

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = res[c];
        ss += v * v;
    }
    __shared__ float sh[32];
    ss              = block_reduce_sum<256>(ss, sh);
    const float inv = rsqrtf(ss / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v;
        from_f(v, res[c] * inv * to_f(w[c]));
        orow[c] = v;
    }
}

template<typename T, int HD>
__global__ void
dflash2_rope_kernel(T* __restrict__ x, const int* __restrict__ positions, int rows, int heads, float base)
{
    const int       half  = HD / 2;
    const int       idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * half;
    if (idx >= total) {
        return;
    }
    const int j  = idx % half;
    const int hh = (idx / half) % heads;
    const int r  = idx / half / heads;
    const int p  = positions ? positions[r] : r;

    T*          row   = x + ((long long)r * heads + hh) * HD;
    const float theta = __powf(base, -2.0f * (float)j / (float)HD);
    const float ang   = (float)p * theta;
    const float c     = __cosf(ang);
    const float s     = __sinf(ang);
    const float lo    = to_f(row[j]);
    const float hi    = to_f(row[j + half]);
    T           lo_out, hi_out;
    from_f(lo_out, lo * c - hi * s);
    from_f(hi_out, hi * c + lo * s);
    row[j]        = lo_out;
    row[j + half] = hi_out;
}

template<typename T>
void launch_rope(void* x, const int* positions, int rows, int heads, int head_dim, float base, cudaStream_t stream)
{
    TM_CHECK_EQ(head_dim, 128) << "DFlash2 RoPE expects head_dim 128";
    const int       half  = head_dim / 2;
    const long long total = (long long)rows * heads * half;
    const int       block = 256;
    const long long grid  = (total + block - 1) / block;
    dflash2_rope_kernel<T, 128><<<grid, block, 0, stream>>>(static_cast<T*>(x), positions, rows, heads, base);
}

template<typename T>
void launch_conv(void*        out,
                 const void*  hidden,
                 const void*  delta,
                 const void*  base,
                 int          rows,
                 int          H,
                 int          G,
                 int          group_size,
                 int          taps,
                 int          block_size,
                 cudaStream_t stream)
{
    const long long total = (long long)rows * H;
    const int       block = 256;
    const long long grid  = (total + block - 1) / block;
    grouped_conv_kernel<T><<<grid, block, 0, stream>>>(static_cast<T*>(out),
                                                       static_cast<const T*>(hidden),
                                                       static_cast<const T*>(delta),
                                                       static_cast<const T*>(base),
                                                       rows,
                                                       H,
                                                       G,
                                                       group_size,
                                                       taps,
                                                       block_size);
}

}  // namespace

__global__ void commit_len_kernel(int* out, const int* entry, const int* accept, int has_accept)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = entry[0] + (has_accept ? accept[0] : 0);
    }
}

void invokeDflash2CommitLen(int* out, const int* entry, const int* accept, int has_accept, cudaStream_t stream)
{
    commit_len_kernel<<<1, 1, 0, stream>>>(out, entry, accept, has_accept);
}

__global__ void select_base_kernel(int* out, const int* ctx_len, const int* entry)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = entry[0] == 0 ? 0 : ctx_len[0];
    }
}

void invokeDflash2SelectBase(int* out, const int* ctx_len, const int* entry, cudaStream_t stream)
{
    select_base_kernel<<<1, 1, 0, stream>>>(out, ctx_len, entry);
}

__global__ void count_up_kernel(int* out, const int* base, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = base[0] + i;
    }
}

void invokeDflash2CountUp(int* out, const int* base, int n, cudaStream_t stream)
{
    const int block = 128;
    const int grid  = (n + block - 1) / block;
    count_up_kernel<<<grid, block, 0, stream>>>(out, base, n);
}

template<typename T>
__global__ void kv_scatter_kernel(T* __restrict__ dst,
                                  const T* __restrict__ src,
                                  const int* __restrict__ base,
                                  const int* __restrict__ committed,
                                  int rows,
                                  int per_row,
                                  int ring_slots)
{
    const long long idx   = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * per_row;
    if (idx >= total) {
        return;
    }
    const int i     = (int)(idx / per_row);
    const int r     = (int)(idx - (long long)i * per_row);
    const int b     = base[0];
    int       delta = committed[0] - b;
    if (delta < 0)
        delta = 0;
    if (delta > rows)
        delta = rows;
    if (b < 0 || i >= delta) {
        return;
    }
    const int pos  = b + i;
    const int slot = ring_slots ? (pos % ring_slots) : pos;
    dst[((long long)slot) * per_row + r] = src[idx];
}

void invokeDflash2KvScatter(void*        dst,
                            const void*  src,
                            const int*   base,
                            const int*   committed,
                            int          rows,
                            int          per_row,
                            int          ring_slots,
                            DataType     dtype,
                            cudaStream_t stream)
{
    const long long total = (long long)rows * per_row;
    const int       block = 256;
    const long long grid  = (total + block - 1) / block;
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        kv_scatter_kernel<T><<<grid, block, 0, stream>>>(
            static_cast<T*>(dst), static_cast<const T*>(src), base, committed, rows, per_row, ring_slots);
    });
}

void invokeGroupedConv(void*        out,
                       const void*  hidden,
                       const void*  delta,
                       const void*  base,
                       int          rows,
                       int          hidden_size,
                       int          num_groups,
                       int          group_size,
                       int          taps,
                       int          block_size,
                       DataType     dtype,
                       cudaStream_t stream)
{
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        launch_conv<T>(out, hidden, delta, base, rows, hidden_size, num_groups, group_size, taps, block_size, stream);
    });
}

void invokeCandidateSelector(float*       out,
                             const void*  hidden,
                             const void*  unary_logits,
                             const void*  predecessor_codebook,
                             const void*  successor_codebook,
                             const int*   candidate_ids,
                             const int*   anchor_token_ids,
                             int          batch,
                             int          len,
                             int          top_k,
                             int          vocab,
                             int          rank,
                             DataType     dtype,
                             cudaStream_t stream)
{
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        launch_selector<T>(out,
                           hidden,
                           unary_logits,
                           predecessor_codebook,
                           successor_codebook,
                           candidate_ids,
                           anchor_token_ids,
                           batch,
                           len,
                           top_k,
                           vocab,
                           rank,
                           stream);
    });
}

void invokeDflash2Attention(void*        out,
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
                            int          ring_slots,
                            DataType     dtype,
                            cudaStream_t stream)
{
    invokeBlockAttention(
        out, q, k_ctx, v_ctx, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, 0, ring_slots, 8, dtype, stream);
}

void invokeDflash2Rope(
    void* x, const int* positions, int rows, int heads, int head_dim, float base, DataType dtype, cudaStream_t stream)
{
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        launch_rope<T>(x, positions, rows, heads, head_dim, base, stream);
    });
}

template<typename T, int K>
__global__ void topk_kernel(
    int* __restrict__ ids, float* __restrict__ vals, const T* __restrict__ logits, int rows, int vocab, int stride)
{
    const int r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const T*  row = logits + (long long)r * stride;

    float best[K];
    int   bidx[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        best[i] = -CUDART_INF_F;
        bidx[i] = 0;
    }
    for (int v = tid; v < vocab; v += nt) {
        const float x = to_f(row[v]);
        if (x > best[K - 1]) {
            int pos = K - 1;
#pragma unroll
            while (pos > 0 && best[pos - 1] < x) {
                best[pos] = best[pos - 1];
                bidx[pos] = bidx[pos - 1];
                --pos;
            }
            best[pos] = x;
            bidx[pos] = v;
        }
    }

    extern __shared__ char smem[];
    float*                 sv = reinterpret_cast<float*>(smem);
    int*                   si = reinterpret_cast<int*>(sv + nt * K);
#pragma unroll
    for (int i = 0; i < K; ++i) {
        sv[tid * K + i] = best[i];
        si[tid * K + i] = bidx[i];
    }
    __syncthreads();

    if (tid == 0) {
        float gv[K];
        int   gi[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            gv[i] = -CUDART_INF_F;
            gi[i] = 0;
        }
        const int total = nt * K;
        for (int c = 0; c < total; ++c) {
            const float x = sv[c];
            if (x > gv[K - 1]) {
                int pos = K - 1;
#pragma unroll
                while (pos > 0 && gv[pos - 1] < x) {
                    gv[pos] = gv[pos - 1];
                    gi[pos] = gi[pos - 1];
                    --pos;
                }
                gv[pos] = x;
                gi[pos] = si[c];
            }
        }
#pragma unroll
        for (int i = 0; i < K; ++i) {
            ids[(long long)r * K + i]  = gi[i];
            vals[(long long)r * K + i] = gv[i];
        }
    }
}
void invokeDflash2TopK(int*         candidate_ids,
                       float*       values,
                       const void*  logits,
                       int          rows,
                       int          vocab,
                       int          stride,
                       int          k,
                       DataType     dtype,
                       cudaStream_t stream)
{
    TM_CHECK_EQ(k, 16) << "DFlash2 top-k expects k = 16";
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        topk_kernel<T, 16><<<rows, 256, 256 * 16 * (sizeof(float) + sizeof(int)), stream>>>(
            candidate_ids, values, static_cast<const T*>(logits), rows, vocab, stride);
    });
}

__global__ void
build_block_ids_kernel(int* ids, const int* const* token_ids_ptrs, const int* seq_len, int block, int mask)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const int  seq  = seq_len ? seq_len[0] : 0;
    const int* tok  = token_ids_ptrs ? token_ids_ptrs[0] : nullptr;
    int        next = mask;
    if (seq > 0 && tok) {
        next = tok[seq - 1];
    }
    ids[0] = next;
    for (int i = 1; i < block; ++i) {
        ids[i] = mask;
    }
}

void invokeDflash2BuildBlockIds(
    int* ids, const int* const* token_ids_ptrs, const int* seq_len, int block, int mask_token_id, cudaStream_t stream)
{
    build_block_ids_kernel<<<1, 1, 0, stream>>>(ids, token_ids_ptrs, seq_len, block, mask_token_id);
}

__global__ void greedy_chain_kernel(int* props, const float* edge, const int* cand, int len, int top_k)
{
    // single thread walks the chain
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int prev = 0;
    for (int l = 0; l < len; ++l) {
        const float* erow = edge + ((long long)l * top_k + prev) * top_k;
        int          c    = 0;
        for (int j = 1; j < top_k; ++j) {
            if (erow[j] > erow[c]) {
                c = j;
            }
        }
        props[l] = cand[l * top_k + c];
        prev     = c;
    }
}

void invokeDflash2GreedyChain(int* props, const float* edge, const int* cand, int len, int top_k, cudaStream_t stream)
{
    greedy_chain_kernel<<<1, 1, 0, stream>>>(props, edge, cand, len, top_k);
}

__global__ void store_tokens_kernel(int* const* token_ids_ptrs, const int* props, const int* base, int n)
{
    int* token_ids = token_ids_ptrs ? token_ids_ptrs[0] : nullptr;
    if (!token_ids) {
        return;
    }
    const int b = base[0];
    for (int i = 0; i < n; ++i) {
        token_ids[b + i] = props[i];
    }
}

void invokeDflash2StoreTokens(int* const* token_ids_ptrs, const int* props, const int* base, int n, cudaStream_t stream)
{
    store_tokens_kernel<<<1, 1, 0, stream>>>(token_ids_ptrs, props, base, n);
}

void invokeDflash2ResidualRMSNorm(void*        out,
                                  float*       residual,
                                  const void*  x,
                                  const void*  w,
                                  int          rows,
                                  int          cols,
                                  float        eps,
                                  int          has_x,
                                  float        x_scale,
                                  DataType     dtype,
                                  cudaStream_t stream)
{
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        residual_norm_kernel<T><<<rows, 256, 0, stream>>>(static_cast<T*>(out),
                                                          residual,
                                                          static_cast<const T*>(x),
                                                          static_cast<const T*>(w),
                                                          rows,
                                                          cols,
                                                          eps,
                                                          has_x,
                                                          x_scale);
    });
}

template<typename T>
__global__ void scale_kernel(T* __restrict__ t, long long n, float factor)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    T v;
    from_f(v, to_f(t[i]) * factor);
    t[i] = v;
}

void invokeDflash2Scale(void* t, long long n, float factor, DataType dtype, cudaStream_t stream)
{
    const int       block = 256;
    const long long grid  = (n + block - 1) / block;
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        scale_kernel<T><<<grid, block, 0, stream>>>(static_cast<T*>(t), n, factor);
    });
}

template<typename T>
__global__ void kv_scatter_int4_kernel(unsigned char* __restrict__ dst_data,
                                       T* __restrict__ dst_param,
                                       const T* __restrict__ src,
                                       const int* __restrict__ base,
                                       const int* __restrict__ committed,
                                       int rows,
                                       int nkv,
                                       int hd,
                                       int ring_slots)
{
    constexpr int   NW    = 8;
    const int       lane  = threadIdx.x & 31;
    const int       wid   = threadIdx.x >> 5;
    const long long wh    = (long long)blockIdx.x * NW + wid;
    const long long total = (long long)rows * nkv;
    if (wh >= total) {
        return;
    }
    const int i = (int)(wh / nkv);
    const int h = (int)(wh - (long long)i * nkv);

    const int b     = base[0];
    int       delta = committed[0] - b;
    if (delta < 0)
        delta = 0;
    if (delta > rows)
        delta = rows;
    if (b < 0 || i >= delta) {
        return;
    }

    const T*    srow = src + ((long long)i * nkv + h) * hd;
    const int   d0   = lane;
    const int   d1   = lane + 32;
    const int   d2   = lane + 64;
    const int   d3   = lane + 96;
    const float x0   = to_f(srow[d0]);
    const float x1   = to_f(srow[d1]);
    const float x2   = to_f(srow[d2]);
    const float x3   = to_f(srow[d3]);

    float mn = fminf(fminf(x0, x1), fminf(x2, x3));
    float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }

    float scale = (mx - mn) / 15.f;
    if (!(scale > 0.f))
        scale = 1.f;
    const float zero = mn;

    auto quant4 = [&](float x) {
        int v = __float2int_rn((x - zero) / scale);
        v     = max(0, min(15, v));
        return (unsigned)v;
    };

    const unsigned char b0 = (unsigned char)(quant4(x0) | (quant4(x1) << 4));
    const unsigned char b1 = (unsigned char)(quant4(x2) | (quant4(x3) << 4));

    const int       pos  = b + i;
    const int       slot = ring_slots ? (pos % ring_slots) : pos;
    const long long row  = (long long)slot * nkv + h;
    unsigned char*  d   = dst_data + row * (hd / 2) + lane * 2;
    d[0]                = b0;
    d[1]                = b1;
    if (lane == 0) {
        T* param = dst_param + row * 2;
        from_f(param[0], scale);
        from_f(param[1], zero);
    }
}

void invokeDflash2AttentionInt4(void*        out,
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
                                int          ring_slots,
                                DataType     dtype,
                                cudaStream_t stream)
{
    invokeBlockAttentionInt4(
        out, q, k_ctx_data, k_ctx_param, v_ctx_data, v_ctx_param, k_blk, v_blk, tq, tc, nh, nkv, hd, scale, window, 0,
        ring_slots, 8, dtype, stream);
}

void invokeDflash2KvScatterInt4(void*        dst_data,
                                void*        dst_param,
                                const void*  src,
                                const int*   base,
                                const int*   committed,
                                int          rows,
                                int          nkv,
                                int          hd,
                                int          ring_slots,
                                DataType     dtype,
                                cudaStream_t stream)
{
    constexpr int   NW    = 8;
    const long long total = (long long)rows * nkv;
    const int       grid  = (int)((total + NW - 1) / NW);
    const int       block = NW * 32;
    DispatchFloat(dtype, [&](auto tag) {
        using T = decltype(tag);
        kv_scatter_int4_kernel<T><<<grid, block, 0, stream>>>(static_cast<unsigned char*>(dst_data),
                                                              static_cast<T*>(dst_param),
                                                              static_cast<const T*>(src),
                                                              base,
                                                              committed,
                                                              rows,
                                                              nkv,
                                                              hd,
                                                              ring_slots);
    });
}

}  // namespace turbomind
