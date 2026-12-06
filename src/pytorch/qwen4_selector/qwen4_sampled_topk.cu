// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) OpenMMLab. All rights reserved.
//
// Sampled cutoff and bounded shared compaction adapted from vLLM's
// csrc/attention/dsa/topk/sampled_topk.cuh at
// f247de72ba79b767ef778ec3b8ae042f77f56c13, inspired by DeepSelect.
// Modified for bounded storage, stable tie handling, and separate fallback dispatch.
// This variant defines ties by ascending logical ID, preserves FP32 ordering,
// and emits the selected IDs in logical order for Qwen4's reader.

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int      kThreads  = 512;
constexpr int      kSample   = 4096;
constexpr int      kCapacity = 4096;
constexpr int      kTopK     = 512;
constexpr int      kTarget   = kCapacity / 2;
constexpr int      kIdBits   = 18;
constexpr unsigned kIdMask   = (1u << kIdBits) - 1;
constexpr unsigned kWarp     = 0xffffffffu;
using Scan                   = cub::BlockScan<int, kThreads>;
using Sort                   = cub::BlockRadixSort<unsigned, kThreads, 1>;

struct Storage {
    // Candidates are no longer needed when the final ID sort starts.
    union {
        struct {
            uint2             candidates[kCapacity];
            Scan::TempStorage scan;
        } select;
        Sort::TempStorage sort;
    } work;
    int      histogram[2048];
    unsigned ids[kTopK];
    int      count;
    int      equal_count;
    int      rank;
    int      bin;
};

__device__ unsigned score_key(float value)
{
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) == 0) {
        bits = 0;
    }
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__device__ unsigned coarse_bin(float value)
{
    const unsigned bits = __half_as_ushort(__float2half_rn(value));
    const unsigned key  = (bits & 0x8000u) ? bits ^ 0xffffu : bits ^ 0x8000u;
    return key >> 5;
}

__device__ unsigned sample_floor(int bin)
{
    const unsigned key  = static_cast<unsigned>(bin) << 5;
    const auto     bits = static_cast<unsigned short>((key & 0x8000u) ? key ^ 0x8000u : key ^ 0xffffu);
    return score_key(__half2float(__ushort_as_half(bits)));
}

__device__ void histogram_add(int* histogram, unsigned bin, bool active)
{
    // Aggregate repeats within each warp, including all-equal rows and saturated bins.
    const unsigned live = __ballot_sync(kWarp, active);
    if (active) {
        const unsigned peers = __match_any_sync(live, bin);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) {
            atomicAdd(histogram + bin, __popc(peers));
        }
    }
}

template<int Bins>
__device__ void select_bin(Storage& s)
{
    constexpr int items = (Bins + kThreads - 1) / kThreads;
    const int     base  = Bins - 1 - threadIdx.x * items;
    int           sums[items];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        sums[j] = base >= j ? s.histogram[base - j] : 0;
    }
    Scan(s.work.select.scan).InclusiveSum(sums, sums);
    const int rank = s.rank;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int bin = base - j;
        if (bin >= 0 && sums[j] >= rank && sums[j] - s.histogram[bin] < rank) {
            s.bin  = bin;
            s.rank = rank - (sums[j] - s.histogram[bin]);
        }
    }
    __syncthreads();
}

__device__ int warp_reserve(Storage& s, int hits, int equals)
{
    const int lane      = threadIdx.x & 31;
    int       inclusive = hits | (equals << 16);
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int previous = __shfl_up_sync(kWarp, inclusive, delta);
        if (lane >= delta) {
            inclusive += previous;
        }
    }
    int base = 0;
    if (lane == 31) {
        if (inclusive & 65535) {
            base = atomicAdd(&s.count, inclusive & 65535);
        }
        if (inclusive >> 16) {
            atomicAdd(&s.equal_count, inclusive >> 16);
        }
    }
    return __shfl_sync(kWarp, base, 31) + (inclusive & 65535) - hits;
}

__device__ float score_from_key(unsigned key)
{
    return __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}

__device__ void gather(Storage& s, const float* row, int length, float cutoff)
{
    constexpr int items   = 16;
    const int     tid     = threadIdx.x;
    const bool    aligned = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
    for (int base = 0; base < length; base += kThreads * items) {
        float    score[items];
        unsigned hits   = 0;
        unsigned equals = 0;
#pragma unroll
        for (int j = 0; j < items; j += 4) {
            const int i = base + (tid + (j / 4) * kThreads) * 4;
            float4    v{};
            if (aligned && base + kThreads * items <= length) {
                v = *reinterpret_cast<const float4*>(row + i);
            }
            else {
                v.x = i < length ? row[i] : 0.0f;
                v.y = i + 1 < length ? row[i + 1] : 0.0f;
                v.z = i + 2 < length ? row[i + 2] : 0.0f;
                v.w = i + 3 < length ? row[i + 3] : 0.0f;
            }
            score[j]     = v.x;
            score[j + 1] = v.y;
            score[j + 2] = v.z;
            score[j + 3] = v.w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (i + e < length && score[j + e] > cutoff) {
                    hits |= 1u << (j + e);
                }
                if (i + e < length && score[j + e] == cutoff) {
                    equals |= 1u << (j + e);
                }
            }
        }
        int offset = warp_reserve(s, __popc(hits), __popc(equals));
        while (hits && offset < kCapacity) {
            const int j                        = __ffs(hits) - 1;
            const int id                       = base + (tid + (j / 4) * kThreads) * 4 + (j % 4);
            s.work.select.candidates[offset++] = make_uint2(id, score_key(score[j]));
            hits &= hits - 1;
        }
    }
}

template<bool Buffered>
__device__ uint2 candidate_at(const Storage& s, const float* row, int i, int length)
{
    if (i >= length) {
        return make_uint2(0, 0);
    }
    if constexpr (Buffered) {
        return s.work.select.candidates[i];
    }
    return make_uint2(i, score_key(row[i]));
}

template<bool Buffered, bool Tie>
__device__ unsigned refine(Storage& s, const float* row, int count, unsigned cutoff)
{
    constexpr int      bits   = Tie ? 9 : 8;
    constexpr unsigned mask   = (1u << bits) - 1;
    constexpr int      high   = Tie ? 9 : 24;
    unsigned           prefix = 0;
    unsigned           seen   = 0;
#pragma unroll
    for (int shift = high; shift >= 0; shift -= bits) {
        if (threadIdx.x <= mask) {
            s.histogram[threadIdx.x] = 0;
        }
        __syncthreads();
        for (int base = 0; base < count; base += kThreads) {
            const int      i      = base + threadIdx.x;
            const uint2    pair   = candidate_at<Buffered>(s, row, i, count);
            const unsigned key    = Tie ? kIdMask - pair.x : pair.y;
            const bool     active = i < count && (!Tie || pair.y == cutoff) && (key & seen) == prefix;
            histogram_add(s.histogram, (key >> shift) & mask, active);
        }
        __syncthreads();
        select_bin<1u << bits>(s);
        prefix |= static_cast<unsigned>(s.bin) << shift;
        seen |= mask << shift;
    }
    return prefix;
}

template<bool Buffered>
__device__ void select_and_emit(Storage& s, const float* row, int32_t* dst, int count)
{
    if (threadIdx.x == 0) {
        s.rank = kTopK;
    }
    __syncthreads();
    const unsigned cutoff = refine<Buffered, false>(s, row, count, 0);
    const int      tied   = s.histogram[s.bin];
    const int      need   = s.rank;
    __syncthreads();
    if (tied == count) {
        if constexpr (!Buffered) {
            if (threadIdx.x < kTopK) {
                dst[threadIdx.x] = threadIdx.x;
            }
            return;
        }
    }
    unsigned last_tie = kIdMask;
    if (need < tied) {
        last_tie = kIdMask - refine<Buffered, true>(s, row, count, cutoff);
    }

    if (threadIdx.x == 0) {
        s.count = 0;
    }
    __syncthreads();
    for (int base = 0; base < count; base += kThreads) {
        const int      i      = base + threadIdx.x;
        const uint2    pair   = candidate_at<Buffered>(s, row, i, count);
        const bool     keep   = i < count && (pair.y > cutoff || (pair.y == cutoff && pair.x <= last_tie));
        const unsigned mask   = __ballot_sync(kWarp, keep);
        const int      lane   = threadIdx.x & 31;
        int            offset = 0;
        if (lane == 0 && mask) {
            offset = atomicAdd(&s.count, __popc(mask));
        }
        offset = __shfl_sync(kWarp, offset, 0) + __popc(mask & ((1u << lane) - 1));
        if (keep && offset < kTopK) {
            s.ids[offset] = pair.x;
        }
    }
    __syncthreads();
    unsigned ids[1] = {s.ids[threadIdx.x]};
    Sort(s.work.sort).Sort(ids, 0, kIdBits);
    dst[threadIdx.x] = ids[0];
}

__device__ void
emit_pivot_ties(Storage& s, const float* row, int32_t* dst, int length, float cutoff, int strict_count, int equal_count)
{
    const int tid = threadIdx.x;
    if (equal_count == length) {
        dst[tid] = tid;
        return;
    }
    if (tid < strict_count) {
        s.ids[tid] = s.work.select.candidates[tid].x;
    }
    int seen = 0;
    for (int base = 0; base < length && seen < kTopK - strict_count; base += kThreads) {
        const int  id   = base + tid;
        const bool keep = id < length && row[id] == cutoff;
        int        before, total;
        Scan(s.work.select.scan).ExclusiveSum(static_cast<int>(keep), before, total);
        if (keep && strict_count + seen + before < kTopK) {
            s.ids[strict_count + seen + before] = id;
        }
        seen += total;
        __syncthreads();
    }
    unsigned ids[1] = {s.ids[tid]};
    Sort(s.work.sort).Sort(ids, 0, kIdBits);
    dst[tid] = ids[0];
}

__device__ __forceinline__ void
dispatch_row(const float* scores, const int32_t* lengths, int32_t* output, uint8_t* fallback, int64_t stride, int width)
{
    __shared__ Storage s;
    const int          tid    = threadIdx.x;
    const int          length = max(0, min(lengths[blockIdx.x], width));
    const float*       row    = scores + blockIdx.x * stride;
    int32_t*           dst    = output + static_cast<int64_t>(blockIdx.x) * kTopK;
    if (length <= kTopK) {
        dst[tid] = tid < length ? tid : -1;
        if (fallback && tid == 0) {
            fallback[blockIdx.x] = 0;
        }
        return;
    }

    if (length < kSample) {
        if (fallback && tid == 0) {
            fallback[blockIdx.x] = 3;
        }
        return;
    }
    const int sample_rank = max(1, kTarget * kSample / length);
    if (tid == 0) {
        s.rank        = sample_rank;
        s.count       = 0;
        s.equal_count = 0;
    }
    for (int bin = tid; bin < 2048; bin += kThreads) {
        s.histogram[bin] = 0;
    }
    __syncthreads();

    for (int i = tid; i < kSample; i += kThreads) {
        const int   index           = (i / 32) * (length / (kSample / 32)) + i % 32;
        const float value           = row[index];
        s.work.select.candidates[i] = make_uint2(index, score_key(value));
        histogram_add(s.histogram, coarse_bin(value), true);
    }
    __syncthreads();
    select_bin<2048>(s);
    const int admitted    = sample_rank - s.rank + s.histogram[s.bin];
    unsigned  approximate = sample_floor(s.bin);
    __syncthreads();
    // Tighten an unusually populous coarse bin using the original FP32 sample.
    if (static_cast<int64_t>(admitted) * length > static_cast<int64_t>(kCapacity) * kSample) {
        if (tid == 0) {
            s.rank = sample_rank;
        }
        __syncthreads();
        approximate = refine<true, false>(s, row, kSample, 0);
    }
    const float cutoff = score_from_key(approximate);
    gather(s, row, length, cutoff);
    __syncthreads();

    const int count = s.count, equals = s.equal_count;
    // The guessed cutoff only rejects smaller scores. It is safe to solve
    // the exact rank in shared memory when the full candidate set fits.
    const bool buffered  = count >= kTopK && count <= kCapacity;
    const bool use_pivot = count < kTopK && count + equals >= kTopK;
    __syncthreads();
    if (fallback && tid == 0) {
        fallback[blockIdx.x] = use_pivot ? 4 : count + equals < kTopK ? 1 : count > kCapacity ? 2 : 0;
    }
    if (buffered) {
        select_and_emit<true>(s, row, dst, count);
    }
    else if (use_pivot) {
        emit_pivot_ties(s, row, dst, length, cutoff, count, equals);
    }
    // Rows outside the bounded result are dispatched together through the
    // established exact selector. They do not occupy this kernel's critical path.
}

__global__ __launch_bounds__(kThreads, 2) void stable_sampled_topk(
    const float* scores, const int32_t* lengths, int32_t* output, uint8_t* fallback, int64_t stride, int width)
{
    dispatch_row(scores, lengths, output, fallback, stride, width);
}

}  // namespace

// The tensor wrapper validates dtype, layout and tensor ownership. The C
// interface takes explicit bounds and the caller's current, device-owned stream.
extern "C" int lmdeploy_qwen4_sampled_topk_abi()
{
    return 1;
}

extern "C" int lmdeploy_qwen4_sampled_topk(const float*   scores,
                                           const int32_t* lengths,
                                           int32_t*       output,
                                           uint8_t*       fallback,
                                           int            rows,
                                           int            width,
                                           int64_t        stride,
                                           int            device,
                                           cudaStream_t   stream)
{
    if (!scores || !lengths || !output || !fallback || rows <= 0 || width <= 0 || width > (1 << kIdBits)
        || stride < width || stride > INT64_MAX / rows
        || ((reinterpret_cast<uintptr_t>(scores) | reinterpret_cast<uintptr_t>(lengths)
             | reinterpret_cast<uintptr_t>(output))
            & 3)
               != 0) {
        return cudaErrorInvalidValue;
    }
    int  current = -1;
    auto status  = cudaGetDevice(&current);
    if (status != cudaSuccess) {
        return status;
    }
    if (current != device) {
        return cudaErrorInvalidDevice;
    }
#if CUDART_VERSION >= 12080
    int owner = -1;
    status    = cudaStreamGetDevice(stream, &owner);
    if (status != cudaSuccess) {
        return status;
    }
    if (owner != current) {
        return cudaErrorInvalidDevice;
    }
#endif
    stable_sampled_topk<<<rows, kThreads, 0, stream>>>(scores, lengths, output, fallback, stride, width);
    return cudaGetLastError();
}
