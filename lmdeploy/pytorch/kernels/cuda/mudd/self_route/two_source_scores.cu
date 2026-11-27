// Copyright (c) OpenMMLab. All rights reserved.
//
// SM90a BF16 text Self-MUDD scores. One CTA per input row. Keep the reference
// reduction order and BF16 rounding at both projection boundaries.
using BFloat = unsigned short;
using Pair = unsigned int;
using Quad = unsigned long long;

__device__ __forceinline__ float to_float(BFloat x)
{
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ BFloat to_bfloat(float x)
{
    BFloat out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ BFloat element(Quad x, int i)
{
    return static_cast<BFloat>(x >> (i * 16));
}

// The eight scores share a single input vector. Duplicate A's row fragments
// and zero-pad K=8 to the m16n8k16 instruction.
__device__ __forceinline__ void project_scores(float (&v)[4], Pair activations, Pair weights)
{
    constexpr Pair zero = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                 : "r"(activations), "r"(zero), "r"(weights), "r"(zero));
}

extern "C" __global__ void text_self_scores(const BFloat* __restrict__ input,
                                            const BFloat* __restrict__ gain,
                                            const uint4* __restrict__ packed_w1,
                                            const BFloat* __restrict__ w2,
                                            const BFloat* __restrict__ bias,
                                            const BFloat* __restrict__ gelu,
                                            float* __restrict__ sums,
                                            BFloat* __restrict__ probs)
{
    constexpr int dim = 4096;
    constexpr int threads = 512;
    constexpr int group = 64;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* norm = reinterpret_cast<BFloat*>(storage);
    auto* shared_w1 = reinterpret_cast<uint4*>(norm + dim);
    __shared__ float warp_sums[16], inv_rms;
    __shared__ __align__(4) BFloat hidden[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    unsigned w1_offset = __cvta_generic_to_shared(shared_w1);

    // Stage [256 K tiles, 2 halves, 8 outputs, 8 K values] while computing RMS.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int at = tid + i * threads;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                     "r"(w1_offset + 16 * at), "l"(packed_w1 + at) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    const int k = tid * 4;
    const auto* row_input = input + row * dim;
    const Quad lo = *reinterpret_cast<const Quad*>(row_input + k);
    const Quad hi = *reinterpret_cast<const Quad*>(row_input + k + dim / 2);
    float pair[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = to_float(element(lo, i));
        const float b = to_float(element(hi, i));
        pair[i] = fmaf(b, b, a * a);
    }
    float partial = ((pair[0] + pair[1]) + pair[2]) + pair[3];
    for (int stride = 16; stride; stride /= 2) {
        partial += __shfl_xor_sync(0xffffffff, partial, stride);
    }
    if (lane == 0) {
        warp_sums[warp] = partial;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = lane < 16 ? warp_sums[lane] : 0.f;
        for (int stride = 8; stride; stride /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, stride);
        }
        if (lane == 0) {
            sums[row] = sum;
            inv_rms = rsqrtf(sum * (1.f / dim) + 1e-6f);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int offset = k + half * (dim / 2);
        const Quad values = half ? hi : lo;
        const Quad scales = *reinterpret_cast<const Quad*>(gain + offset);
        Quad result = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float scaled = (to_float(element(values, i)) * inv_rms) * to_float(element(scales, i));
            result |= static_cast<Quad>(to_bfloat(scaled)) << (16 * i);
        }
        *reinterpret_cast<Quad*>(norm + offset) = result;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    if (warp < 4) {
        float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
        // Descriptor fields are in 16-byte units. The input descriptor
        // broadcasts its K tile across M. W1 advances 8*16 BF16s per tile.
        const Quad w1_desc = (w1_offset >> 4) | (8ull << 16) | (16ull << 32);
        const Quad norm_desc = (__cvta_generic_to_shared(norm) >> 4) | (1ull << 16);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int base = 0; base < dim / 16; base += group) {
            #pragma unroll
            for (int i = 0; i < group; ++i) {
                const int tile = base + i;
                asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                             "{%0,%1,%2,%3},%4,%5,1,1,1,0,0;"
                             : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                             : "l"(norm_desc + tile * 2), "l"(w1_desc + tile * 16));
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 3;" ::: "memory");
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

        if (warp == 0) {
            if (lane < 4) {
                hidden[2 * lane] = gelu[to_bfloat(a)];
                hidden[2 * lane + 1] = gelu[to_bfloat(b)];
            }
            __syncwarp();
            const int col = (lane % 4) * 2;
            const Pair activations = *reinterpret_cast<const Pair*>(hidden + col);
            const Pair weights = *reinterpret_cast<const Pair*>(w2 + (lane / 4) * 8 + col);
            float scores[4] = {};
            project_scores(scores, activations, weights);
            if (lane < 4) {
                const int i = lane * 2;
                float left = to_float(to_bfloat(scores[0])) + to_float(bias[i]);
                float right = to_float(to_bfloat(scores[1])) + to_float(bias[i + 1]);
                const float max_score = fmaxf(left, right);
                left = expf(left - max_score);
                right = expf(right - max_score);
                const float total = left + right;
                probs[row * 8 + i] = to_bfloat(left / total);
                probs[row * 8 + i + 1] = to_bfloat(right / total);
            }
        }
    }
}
