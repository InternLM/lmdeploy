// Copyright (c) OpenMMLab. All rights reserved.
//
// Shared block-diffusion draft model. Owns the context-KV materialization, the
// per-request epoch and the round skeleton; concrete drafters provide
// ForwardBlock (layer stack) and Propose (candidate generation).
#pragma once

#include <memory>
#include <vector>

#include "src/turbomind/models/language_model.h"
#include "src/turbomind/models/speculative/block/request_epoch.h"
#include "src/turbomind/models/speculative/speculative_model.h"
#include "src/turbomind/models/speculative/speculative_policy.h"

namespace turbomind {

struct DraftSequenceState {
    Buffer_<int> committed;
    RequestEpoch  epoch;
};

class Context;
class LinearWeight;
class NormWeight;
class TargetHiddenProjection;
struct EngineParam;

class BlockDraftPolicy final: public SpeculativePolicy {
public:
    explicit BlockDraftPolicy(int n_proposals): n_{n_proposals} {}

    int                            max_proposals() const override;
    int                            token_row_tail() const override;
    RoundExtent                    Extent(const RoundRequest& request) const override;
    std::optional<BootstrapExtent> Bootstrap(int prompt_len) const override;

private:
    int n_{};
};

struct BlockDraftConfig {
    int   proposals;
    int   block;
    int   mask_token_id;
    int   window;
    int   top_k;
    float rope_base;
    bool  ctx_kv_int4;
};

BlockDraftConfig MakeBlockDraftConfig(const EngineParam& param, int block_default, int window_default);

class BlockDraftModel: public SpeculativeModel {
public:
    BlockDraftModel(const SpeculativeModelArgs& args,
                    const LinearWeight*         fc,
                    const NormWeight*           hidden_norm,
                    const BlockDraftConfig&     cfg);
    ~BlockDraftModel() override;

    const SpeculativePolicy& policy() const override;
    void                     Run(BatchOp op, int phase, TensorMap& env) override;
    HiddenStateTap*          Tap(int phase) override;
    void                     RunDraft(int phase, const DraftContext& ctx, TensorMap& env) override final;

protected:
    virtual Tensor ForwardBlock(const Tensor&      block_embeddings,
                                const Tensor&      positions,
                                const Tensor&      ids,
                                int                rows,
                                int                ctx_rows,
                                cudaStream_t       stream,
                                TensorMap&         env) = 0;

    virtual void Propose(const Tensor&       normed,
                         const Buffer_<int>& ids,
                         int                 L,
                         cudaStream_t        stream,
                         TensorMap&          env,
                         Buffer_<int>&       tokens) = 0;

    virtual void BeginRound() {}

    virtual void Lap(int) {}

    void MaterializeContext(const Tensor&       context_hidden,
                            const Buffer_<int>& base_dev,
                            const Buffer_<int>& committed_dev,
                            int                 rows,
                            cudaStream_t        stream);

    const Context&     ctx_;
    const EngineParam& param_;
    LanguageModel&     target_;
    LanguageModel      draft_;

    std::unique_ptr<TargetHiddenProjection> projection_;
    const NormWeight*                       hidden_norm_;
    BlockDraftPolicy                        policy_;

    int   hidden_{}, hd_{}, local_nh_{}, local_nkv_{}, total_heads_{}, inter_local_{};
    int   top_k_{}, block_{}, mask_token_id_{}, window_{}, max_ctx_{};
    int   context_slots_{}, ring_slots_{}, ring_pad_{16};
    float rope_base_{};
    bool  ctx_kv_int4_{};

    std::vector<Tensor> ctx_k_;
    std::vector<Tensor> ctx_v_;
    std::vector<Tensor> ctx_k_data_;
    std::vector<Tensor> ctx_k_param_;
    std::vector<Tensor> ctx_v_data_;
    std::vector<Tensor> ctx_v_param_;
    DraftSequenceState  state_;
};

}  // namespace turbomind
