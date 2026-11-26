#include "src/turbomind/kernels/linear_attn/kernel/plan.h"
#include "src/turbomind/kernels/linear_attn/kernel/pre_sm90/internal.h"
#include "src/turbomind/kernels/linear_attn/registrar.h"

namespace turbomind::linear_attn::delta_rule {

namespace {

template<GdrMode Mode, DataType InputType, DataType StateType>
class PreSm90GdrKernel final: public GdrKernel {
public:
    const GdrKernelSpec& spec() const noexcept override
    {
        static constexpr GdrKernelSpec kSpec{
            "pre_sm90", Mode, InputType, StateType, 128, Mode == GdrMode::kRecurrent ? 1 : 16};
        return kSpec;
    }

    const char* name() const noexcept override
    {
        if constexpr (Mode == GdrMode::kRecurrent && InputType == kFloat16 && StateType == kFloat16) {
            return "pre_sm90_delta_rule_recurrent_f16_state";
        }
        else if constexpr (Mode == GdrMode::kRecurrent && InputType == kFloat16) {
            return "pre_sm90_delta_rule_recurrent_f32_state";
        }
        else if constexpr (Mode == GdrMode::kChunked && InputType == kFloat16 && StateType == kFloat16) {
            return "pre_sm90_delta_rule_chunk16_f16_state";
        }
        else if constexpr (Mode == GdrMode::kChunked && InputType == kFloat16) {
            return "pre_sm90_delta_rule_chunk16_f32_state";
        }
        else if constexpr (Mode == GdrMode::kRecurrent && StateType == kBfloat16) {
            return "pre_sm90_delta_rule_recurrent_bf16_state";
        }
        else if constexpr (Mode == GdrMode::kRecurrent) {
            return "pre_sm90_delta_rule_recurrent_bf16_f32_state";
        }
        else if constexpr (StateType == kBfloat16) {
            return "pre_sm90_delta_rule_chunk16_bf16_state";
        }
        else {
            return "pre_sm90_delta_rule_chunk16_bf16_f32_state";
        }
    }

    bool Match(const Operation& operation, const PlanningContext& context) const override
    {
        return detail::MatchesGdrSpec(spec(), operation, context);
    }

    bool Plan(const Operation& operation, const PlanningContext& context, delta_rule::Plan* plan) const override
    {
        return detail::PlanPreSm90Operation(spec(), operation, context, plan);
    }

    void Run(const Arguments& args, const delta_rule::Plan& plan, cudaStream_t stream) const override
    {
        if constexpr (Mode == GdrMode::kRecurrent && InputType == kFloat16 && StateType == kFloat16) {
            detail::RunPreSm90RecurrentF16F16(args, plan, stream);
        }
        else if constexpr (Mode == GdrMode::kRecurrent && InputType == kFloat16) {
            detail::RunPreSm90RecurrentF16F32(args, plan, stream);
        }
        else if constexpr (Mode == GdrMode::kChunked && InputType == kFloat16 && StateType == kFloat16) {
            detail::RunPreSm90Chunk16F16F16(args, plan, stream);
        }
        else if constexpr (Mode == GdrMode::kChunked && InputType == kFloat16) {
            detail::RunPreSm90Chunk16F16F32(args, plan, stream);
        }
        else if constexpr (Mode == GdrMode::kRecurrent && StateType == kBfloat16) {
            detail::RunPreSm90RecurrentBf16Bf16(args, plan, stream);
        }
        else if constexpr (Mode == GdrMode::kRecurrent) {
            detail::RunPreSm90RecurrentBf16F32(args, plan, stream);
        }
        else if constexpr (StateType == kBfloat16) {
            detail::RunPreSm90Chunk16Bf16Bf16(args, plan, stream);
        }
        else {
            detail::RunPreSm90Chunk16Bf16F32(args, plan, stream);
        }
    }
};

template<GdrMode Mode, DataType InputType, DataType StateType, int Chunk>
class PreSm90VerifyCommitKernel final: public GdrKernel {
public:
    const GdrKernelSpec& spec() const noexcept override
    {
        static constexpr GdrKernelSpec kSpec{"pre_sm90", Mode, InputType, StateType, 128, Chunk};
        return kSpec;
    }

    const char* name() const noexcept override
    {
        if constexpr (Mode == GdrMode::kVerify) {
            if constexpr (InputType == kFloat16) {
                return StateType == kFloat16 ? "pre_sm90_delta_rule_verify_f16_state" :
                                               "pre_sm90_delta_rule_verify_f16_f32_state";
            }
            else {
                return StateType == kBfloat16 ? "pre_sm90_delta_rule_verify_bf16_state" :
                                                "pre_sm90_delta_rule_verify_bf16_f32_state";
            }
        }
        else {
            if constexpr (InputType == kFloat16) {
                return StateType == kFloat16 ? "pre_sm90_delta_rule_commit_f16_state" :
                                               "pre_sm90_delta_rule_commit_f16_f32_state";
            }
            else {
                return StateType == kBfloat16 ? "pre_sm90_delta_rule_commit_bf16_state" :
                                                "pre_sm90_delta_rule_commit_bf16_f32_state";
            }
        }
    }

    bool Match(const Operation& operation, const PlanningContext& context) const override
    {
        if (context.token_slots < 1 || context.token_slots > Chunk) {
            return false;
        }
        return detail::MatchesGdrSpec(spec(), operation, context);
    }

    bool Plan(const Operation& operation, const PlanningContext& context, delta_rule::Plan* plan) const override
    {
        return detail::PlanPreSm90Operation(spec(), operation, context, plan);
    }

    void Run(const Arguments& args, const delta_rule::Plan& plan, cudaStream_t stream) const override
    {
        if constexpr (Mode == GdrMode::kVerify) {
            if constexpr (InputType == kFloat16) {
                if constexpr (StateType == kFloat16) {
                    detail::RunPreSm90VerifyF16F16(args, plan, stream);
                }
                else {
                    detail::RunPreSm90VerifyF16F32(args, plan, stream);
                }
            }
            else {
                if constexpr (StateType == kBfloat16) {
                    detail::RunPreSm90VerifyBf16Bf16(args, plan, stream);
                }
                else {
                    detail::RunPreSm90VerifyBf16F32(args, plan, stream);
                }
            }
        }
        else {
            if constexpr (InputType == kFloat16) {
                if constexpr (StateType == kFloat16) {
                    detail::RunPreSm90CommitF16F16(args, plan, stream);
                }
                else {
                    detail::RunPreSm90CommitF16F32(args, plan, stream);
                }
            }
            else {
                if constexpr (StateType == kBfloat16) {
                    detail::RunPreSm90CommitBf16Bf16(args, plan, stream);
                }
                else {
                    detail::RunPreSm90CommitBf16F32(args, plan, stream);
                }
            }
        }
    }
};

Registrar reg([](Collector& c) {
    c.add<PreSm90GdrKernel<GdrMode::kRecurrent, kFloat16, kFloat16>>();
    c.add<PreSm90GdrKernel<GdrMode::kRecurrent, kFloat16, kFloat32>>();
    c.add<PreSm90GdrKernel<GdrMode::kChunked, kFloat16, kFloat16>>();
    c.add<PreSm90GdrKernel<GdrMode::kChunked, kFloat16, kFloat32>>();
    c.add<PreSm90GdrKernel<GdrMode::kRecurrent, kBfloat16, kBfloat16>>();
    c.add<PreSm90GdrKernel<GdrMode::kRecurrent, kBfloat16, kFloat32>>();
    c.add<PreSm90GdrKernel<GdrMode::kChunked, kBfloat16, kBfloat16>>();
    c.add<PreSm90GdrKernel<GdrMode::kChunked, kBfloat16, kFloat32>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kFloat16, kFloat16, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kFloat16, kFloat32, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kBfloat16, kBfloat16, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kBfloat16, kFloat32, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kFloat16, kFloat16, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kFloat16, kFloat32, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kBfloat16, kBfloat16, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kVerify, kBfloat16, kFloat32, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kFloat16, kFloat16, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kFloat16, kFloat32, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kBfloat16, kBfloat16, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kBfloat16, kFloat32, 8>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kFloat16, kFloat16, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kFloat16, kFloat32, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kBfloat16, kBfloat16, 16>>();
    c.add<PreSm90VerifyCommitKernel<GdrMode::kCommit, kBfloat16, kFloat32, 16>>();
});

}  // namespace

}  // namespace turbomind::linear_attn::delta_rule
