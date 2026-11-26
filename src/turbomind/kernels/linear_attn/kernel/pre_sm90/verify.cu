#include "src/turbomind/kernels/linear_attn/kernel/pre_sm90/internal.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "src/turbomind/kernels/core/array_ops.h"
#include "src/turbomind/utils/cuda_utils.h"

namespace turbomind::linear_attn::delta_rule::detail {
namespace {

constexpr int kHeadDim = 128;
constexpr int kTileK   = 16;
constexpr int kTileV   = 4;

int SelectValueBlock(int hv, int sm_count)
{
    struct Selection {
        int value{};
    };
    static const Selection selection = [] {
        const char* value = std::getenv("TM_GDN_VERIFY_VBLOCK");
        return Selection{value == nullptr ? 0 : std::atoi(value)};
    }();
    if (selection.value == 32 || selection.value == 64 || selection.value == 128) {
        return selection.value;
    }
    const int tasks  = std::max(hv, 1);
    const int raw    = (std::max(sm_count, 1) + tasks - 1) / tasks;
    const int splits = raw >= 4 ? 4 : (raw >= 2 ? 2 : 1);
    return kHeadDim / splits;
}

template<int VBlock, int BlockDim, bool kCommit, class T, class StateT>
__global__ __launch_bounds__(BlockDim) void VerifyCommitGdrKernel(T* __restrict__ out,
                                                                  int64_t out_batch_stride,
                                                                  int64_t out_token_stride,
                                                                  int64_t out_head_stride,
                                                                  const T* __restrict__ q,
                                                                  int64_t q_batch_stride,
                                                                  int64_t q_token_stride,
                                                                  int64_t q_head_stride,
                                                                  const T* __restrict__ k,
                                                                  int64_t k_batch_stride,
                                                                  int64_t k_token_stride,
                                                                  int64_t k_head_stride,
                                                                  const T* __restrict__ v,
                                                                  int64_t v_batch_stride,
                                                                  int64_t v_token_stride,
                                                                  int64_t v_head_stride,
                                                                  const float* __restrict__ beta,
                                                                  int64_t beta_batch_stride,
                                                                  int64_t beta_token_stride,
                                                                  const float* __restrict__ g,
                                                                  int64_t gate_batch_stride,
                                                                  int64_t gate_token_stride,
                                                                  const int64_t* __restrict__ state_ptrs,
                                                                  const int* __restrict__ commit_lengths,
                                                                  int     sequence_count,
                                                                  int     token_slots,
                                                                  int     hq,
                                                                  int     hv,
                                                                  int64_t state_layer_offset,
                                                                  int     num_head_groups,
                                                                  int     heads_per_block,
                                                                  int     value_splits)
{
    constexpr int kThreadsK = kHeadDim / kTileK;
    constexpr int kThreadsV = BlockDim / kThreadsK;
    static_assert(VBlock == kTileV * kThreadsV);

    const int blocks_per_sequence = hv * value_splits;
    const int sequence            = blockIdx.x / blocks_per_sequence;
    const int remainder           = blockIdx.x % blocks_per_sequence;
    const int value_head          = remainder / value_splits;
    const int split               = remainder % value_splits;
    const int value_begin         = split * VBlock;

    const int key_head   = value_head / (hv / hq);
    const int head_group = value_head / heads_per_block;
    const int local_head = value_head % heads_per_block;
    auto* state = reinterpret_cast<StateT*>(static_cast<uintptr_t>(state_ptrs[sequence * num_head_groups + head_group]))
                  + state_layer_offset + int64_t(local_head) * kHeadDim * kHeadDim;

    const int offset_k = threadIdx.x % kThreadsK;
    const int offset_v = threadIdx.x / kThreadsK;
    const int value_at = value_begin + offset_v * kTileV;

    Array<float, kTileV> vec_S[kTileK];
    PRAGMA_UNROLL
    for (int k_idx = 0; k_idx < kTileK; ++k_idx) {
        Array<StateT, kTileV> tmp;
        Load(tmp, &state[(offset_k * kTileK + k_idx) * kHeadDim + value_at]);
        vec_S[k_idx] = cast<float>(tmp);
    }

    const int positions = kCommit ? commit_lengths[sequence] : token_slots;

    const T* k_base = k + int64_t(sequence) * k_batch_stride + int64_t(key_head) * k_head_stride;
    const T* q_base = kCommit ? nullptr : q + int64_t(sequence) * q_batch_stride + int64_t(key_head) * q_head_stride;
    const T* v_base = v + int64_t(sequence) * v_batch_stride + int64_t(value_head) * v_head_stride;
    const float* beta_base = beta + int64_t(sequence) * beta_batch_stride + int64_t(value_head);
    const float* g_base    = g + int64_t(sequence) * gate_batch_stride + int64_t(value_head);
    T*           out_base =
        kCommit ? nullptr : out + int64_t(sequence) * out_batch_stride + int64_t(value_head) * out_head_stride;

    for (int token = 0; token < positions; ++token) {
        const float log_decay  = g_base[int64_t(token) * gate_token_stride];
        const float decay      = kCommit ? exp2f(log_decay * 1.4426950408889634f) : expf(log_decay);
        const float beta_value = beta_base[int64_t(token) * beta_token_stride];

        Array<T, kTileK> tmp_k;
        Load(tmp_k, k_base + int64_t(token) * k_token_stride + offset_k * kTileK);
        Array<float, kTileK> vec_k = cast<float>(tmp_k);

        Array<float, kTileK> vec_q;
        if constexpr (!kCommit) {
            Array<T, kTileK> tmp_q;
            Load(tmp_q, q_base + int64_t(token) * q_token_stride + offset_k * kTileK);
            vec_q = cast<float>(tmp_q);
        }

        Array<T, kTileV> tmp_v;
        Load(tmp_v, v_base + int64_t(token) * v_token_stride + value_at);
        Array<float, kTileV> vec_v = cast<float>(tmp_v);

        Array<T, kTileV> vec_out;
        PRAGMA_UNROLL
        for (int v_idx = 0; v_idx < kTileV; ++v_idx) {
            float kv_memory = 0.f;
            PRAGMA_UNROLL
            for (int k_idx = 0; k_idx < kTileK; ++k_idx) {
                const float decayed = vec_S[k_idx][v_idx] * decay;
                vec_S[k_idx][v_idx] = decayed;
                kv_memory += decayed * vec_k[k_idx];
            }
            PRAGMA_UNROLL
            for (int mask = kThreadsK / 2; mask > 0; mask /= 2) {
                kv_memory += __shfl_xor_sync(0xffffffffu, kv_memory, mask);
            }
            const float delta = (vec_v[v_idx] - kv_memory) * beta_value;
            PRAGMA_UNROLL
            for (int k_idx = 0; k_idx < kTileK; ++k_idx) {
                vec_S[k_idx][v_idx] += vec_k[k_idx] * delta;
            }
            if constexpr (!kCommit) {
                float value = 0.f;
                PRAGMA_UNROLL
                for (int k_idx = 0; k_idx < kTileK; ++k_idx) {
                    value += vec_S[k_idx][v_idx] * vec_q[k_idx];
                }
                PRAGMA_UNROLL
                for (int mask = kThreadsK / 2; mask > 0; mask /= 2) {
                    value += __shfl_xor_sync(0xffffffffu, value, mask);
                }
                vec_out[v_idx] = T(value * rsqrtf(float(kHeadDim)));
            }
        }

        if constexpr (!kCommit) {
            if (offset_k == 0) {
                Store(out_base + int64_t(token) * out_token_stride + value_at, vec_out);
            }
        }
    }

    if constexpr (kCommit) {
        PRAGMA_UNROLL
        for (int k_idx = 0; k_idx < kTileK; ++k_idx) {
            auto tmp = cast<StateT>(vec_S[k_idx]);
            Store(&state[(offset_k * kTileK + k_idx) * kHeadDim + value_at], tmp);
        }
    }
}

template<int VBlock, int BlockDim, bool kCommit, class T, class StateT>
void LaunchVerifyCommit(const Arguments& args, const Plan& plan, cudaStream_t stream)
{
    const auto& problem      = plan.problem;
    const int   value_splits = kHeadDim / VBlock;
    const int   grid         = problem.sequence_num * problem.hv * value_splits;

    T*       out_ptr          = nullptr;
    int64_t  out_batch_stride = 0;
    int64_t  out_token_stride = 0;
    int64_t  out_head_stride  = 0;
    const T* q_ptr            = nullptr;
    int64_t  q_batch_stride   = 0;
    int64_t  q_token_stride   = 0;
    int64_t  q_head_stride    = 0;
    if constexpr (!kCommit) {
        out_ptr          = args.out->data<T>();
        out_batch_stride = args.out->stride(0);
        out_token_stride = args.out->stride(1);
        out_head_stride  = args.out->stride(2);
        q_ptr            = args.q.data<T>();
        q_batch_stride   = args.q.stride(0);
        q_token_stride   = args.q.stride(1);
        q_head_stride    = args.q.stride(2);
    }

    const T* k_ptr          = args.k.data<T>();
    int64_t  k_batch_stride = args.k.stride(0);
    int64_t  k_token_stride = args.k.stride(1);
    int64_t  k_head_stride  = args.k.stride(2);
    const T* v_ptr          = args.v.data<T>();
    int64_t  v_batch_stride = args.v.stride(0);
    int64_t  v_token_stride = args.v.stride(1);
    int64_t  v_head_stride  = args.v.stride(2);

    const int* commit_lengths = kCommit ? args.commit_lengths.data<int>() : nullptr;

    VerifyCommitGdrKernel<VBlock, BlockDim, kCommit, T, StateT>
        <<<grid, BlockDim, 0, stream>>>(out_ptr,
                                        out_batch_stride,
                                        out_token_stride,
                                        out_head_stride,
                                        q_ptr,
                                        q_batch_stride,
                                        q_token_stride,
                                        q_head_stride,
                                        k_ptr,
                                        k_batch_stride,
                                        k_token_stride,
                                        k_head_stride,
                                        v_ptr,
                                        v_batch_stride,
                                        v_token_stride,
                                        v_head_stride,
                                        args.beta.data<float>(),
                                        args.beta.stride(0),
                                        args.beta.stride(1),
                                        args.g.data<float>(),
                                        args.g.stride(0),
                                        args.g.stride(1),
                                        reinterpret_cast<const int64_t*>(args.state_ptrs.raw_data()),
                                        commit_lengths,
                                        problem.sequence_num,
                                        problem.token_num,
                                        problem.hq,
                                        problem.hv,
                                        args.state_layer_offset,
                                        problem.num_head_groups,
                                        problem.heads_per_block,
                                        value_splits);
    TM_CUDA_CHECK(cudaGetLastError());
}

template<bool kCommit, class T, class StateT>
void RunPreSm90VerifyCommit(const Arguments& args, const Plan& plan, cudaStream_t stream)
{
    const int value_block = SelectValueBlock(plan.problem.hv, plan.problem.sm_count);
    switch (value_block) {
        case 32:
            LaunchVerifyCommit<32, 64, kCommit, T, StateT>(args, plan, stream);
            break;
        case 64:
            LaunchVerifyCommit<64, 128, kCommit, T, StateT>(args, plan, stream);
            break;
        default:
            LaunchVerifyCommit<128, 256, kCommit, T, StateT>(args, plan, stream);
            break;
    }
}

#define DEFINE_PRE_SM90_VERIFY_COMMIT(name, commit, InputT, StateT)                                                    \
    void name(const Arguments& args, const Plan& plan, cudaStream_t stream)                                            \
    {                                                                                                                  \
        RunPreSm90VerifyCommit<commit, InputT, StateT>(args, plan, stream);                                            \
    }

}  // namespace

DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90VerifyF16F16, false, half, half)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90VerifyF16F32, false, half, float)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90VerifyBf16Bf16, false, __nv_bfloat16, __nv_bfloat16)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90VerifyBf16F32, false, __nv_bfloat16, float)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90CommitF16F16, true, half, half)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90CommitF16F32, true, half, float)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90CommitBf16Bf16, true, __nv_bfloat16, __nv_bfloat16)
DEFINE_PRE_SM90_VERIFY_COMMIT(RunPreSm90CommitBf16F32, true, __nv_bfloat16, float)

#undef DEFINE_PRE_SM90_VERIFY_COMMIT

}  // namespace turbomind::linear_attn::delta_rule::detail
