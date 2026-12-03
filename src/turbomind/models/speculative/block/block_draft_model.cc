// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/models/speculative/block/block_draft_model.h"

#include <algorithm>
#include <cmath>

#include "src/turbomind/core/check.h"
#include "src/turbomind/core/context.h"
#include "src/turbomind/core/copy.h"
#include "src/turbomind/kernels/copy/copy.h"
#include "src/turbomind/kernels/dflash2/dflash2_kernels.h"
#include "src/turbomind/kernels/norm/rms_norm.h"
#include "src/turbomind/models/attention_weight.h"
#include "src/turbomind/models/decoder_layer_weight.h"
#include "src/turbomind/models/ffn_weight.h"
#include "src/turbomind/models/llama/context.h"
#include "src/turbomind/models/llama/llama_params.h"
#include "src/turbomind/models/model_weight.h"
#include "src/turbomind/models/norm_weight.h"
#include "src/turbomind/models/speculative/eagle3/target_hidden_projection.h"

namespace turbomind {

int BlockDraftPolicy::max_proposals() const
{
    return n_;
}

int BlockDraftPolicy::token_row_tail() const
{
    return n_ + 1;
}

RoundExtent BlockDraftPolicy::Extent(const RoundRequest&) const
{
    return {n_ + 1, 0};
}

std::optional<BootstrapExtent> BlockDraftPolicy::Bootstrap(int prompt_len) const
{
    return BootstrapExtent{prompt_len + n_, prompt_len + 2 * n_ + 1};
}

BlockDraftConfig MakeBlockDraftConfig(const EngineParam& param, int block_default, int window_default)
{
    return BlockDraftConfig{param.spec_num_draft_tokens,
                            param.spec_block_size ? param.spec_block_size : block_default,
                            param.spec_mask_token_id,
                            param.spec_sliding_window ? param.spec_sliding_window : window_default,
                            param.spec_selector_top_k ? param.spec_selector_top_k : 16,
                            param.spec_rope_theta > 0 ? param.spec_rope_theta : 1e7f,
                            param.spec_ctx_kv_int4 != 0};
}

BlockDraftModel::BlockDraftModel(const SpeculativeModelArgs& args,
                                 const LinearWeight*         fc,
                                 const NormWeight*           hidden_norm,
                                 const BlockDraftConfig&     cfg):
    ctx_{args.ctx},
    param_{args.param},
    target_{args.target},
    draft_{args.registry, args.param, args.ctx, args.draft_weights, args.phases},
    projection_{std::make_unique<TargetHiddenProjection>(args.param,
                                                         args.ctx,
                                                         args.phases,
                                                         args.target.weights().num_layer,
                                                         args.target.weights().hidden_units,
                                                         args.target.weights().data_type,
                                                         args.param.spec_tap_layer_ids,
                                                         *TM_CHECK_NOTNULL(fc))},
    hidden_norm_{TM_CHECK_NOTNULL(hidden_norm)},
    policy_{cfg.proposals},
    top_k_{cfg.top_k},
    block_{cfg.block},
    mask_token_id_{cfg.mask_token_id},
    window_{cfg.window},
    rope_base_{cfg.rope_base},
    max_ctx_{args.param.session_len}
{
    const auto& dw = draft_.weights();
    hidden_        = dw.hidden_units;
    const auto* a0 = dw.layer(0)->attention.get();
    hd_            = a0->head_dim;
    local_nh_      = a0->head_num / a0->tp_size;
    local_nkv_     = a0->kv_head_num / a0->tp_size;
    total_heads_   = local_nh_ + 2 * local_nkv_;
    const auto* f0 = dw.layer(0)->feed_forward.get();
    if (f0->w1 && f0->w1->output_dim) {
        inter_local_ = f0->w1->output_dim;
    }
    else if (f0->w1w3 && f0->w1w3->output_dim) {
        inter_local_ = f0->w1w3->output_dim / 2;
    }
    else {
        inter_local_ = f0->inter_size / (f0->tp_size ? f0->tp_size : 1);
    }

    TM_CHECK_EQ(param_.max_batch_size, 1) << "block-draft is a single-request path; set --max-batch-size 1";
    TM_CHECK_EQ(param_.spec_num_draft_tokens, block_ - 1)
        << "block-draft requires num_speculative_tokens == block_size - 1";
    TM_CHECK_EQ(hd_, 128) << "block-draft requires head_dim 128";

    ring_slots_    = max_ctx_ > window_ + ring_pad_ ? window_ + ring_pad_ : 0;
    context_slots_ = ring_slots_ ? ring_slots_ : max_ctx_;

    const DataType dtype = dw.data_type;
    ctx_kv_int4_         = cfg.ctx_kv_int4;
    if (ctx_kv_int4_ && hd_ != 128) {
        TM_LOG_WARN("block-draft int4 draft context KV requires head_dim 128; falling back to BF16");
        ctx_kv_int4_ = false;
    }
    if (ctx_kv_int4_) {
        ctx_k_data_.resize(dw.num_layer);
        ctx_k_param_.resize(dw.num_layer);
        ctx_v_data_.resize(dw.num_layer);
        ctx_v_param_.resize(dw.num_layer);
        const size_t data_bytes  = (size_t)context_slots_ * local_nkv_ * (hd_ / 2);
        const size_t param_bytes = (size_t)context_slots_ * local_nkv_ * 2 * byte_size(dtype);
        for (int l = 0; l < dw.num_layer; ++l) {
            ctx_k_data_[l]  = Tensor{{context_slots_, local_nkv_, hd_ / 2}, kUint8, kDEVICE};
            ctx_k_param_[l] = Tensor{{context_slots_, local_nkv_, 2}, dtype, kDEVICE};
            ctx_v_data_[l]  = Tensor{{context_slots_, local_nkv_, hd_ / 2}, kUint8, kDEVICE};
            ctx_v_param_[l] = Tensor{{context_slots_, local_nkv_, 2}, dtype, kDEVICE};
            cudaMemsetAsync(ctx_k_data_[l].raw_data(), 0, data_bytes, 0);
            cudaMemsetAsync(ctx_k_param_[l].raw_data(), 0, param_bytes, 0);
            cudaMemsetAsync(ctx_v_data_[l].raw_data(), 0, data_bytes, 0);
            cudaMemsetAsync(ctx_v_param_[l].raw_data(), 0, param_bytes, 0);
        }
    }
    else {
        ctx_k_.resize(dw.num_layer);
        ctx_v_.resize(dw.num_layer);
        const size_t bytes = (size_t)context_slots_ * local_nkv_ * hd_ * byte_size(dtype);
        for (int l = 0; l < dw.num_layer; ++l) {
            ctx_k_[l] = Tensor{{context_slots_, local_nkv_, hd_}, dtype, kDEVICE};
            ctx_v_[l] = Tensor{{context_slots_, local_nkv_, hd_}, dtype, kDEVICE};
            cudaMemsetAsync(ctx_k_[l].raw_data(), 0, bytes, 0);
            cudaMemsetAsync(ctx_v_[l].raw_data(), 0, bytes, 0);
        }
    }
    cudaDeviceSynchronize();
    state_.committed = {param_.max_batch_size, kDEVICE};
    cudaMemsetAsync(state_.committed.data(), 0, param_.max_batch_size * sizeof(int));
}

BlockDraftModel::~BlockDraftModel() = default;

const SpeculativePolicy& BlockDraftModel::policy() const
{
    return policy_;
}

void BlockDraftModel::Run(BatchOp op, int, TensorMap& env)
{
    state_.epoch.Observe(op, env);
}

HiddenStateTap* BlockDraftModel::Tap(int)
{
    return projection_.get();
}

void BlockDraftModel::MaterializeContext(const Tensor&       context_hidden,
                                         const Buffer_<int>& base_dev,
                                         const Buffer_<int>& committed_dev,
                                         int                 rows,
                                         cudaStream_t        stream)
{
    const auto&    dw    = draft_.weights();
    auto&          lin   = *ctx_.linear;
    const float    eps   = hidden_norm_->norm_eps_;
    const bool     zc    = hidden_norm_->zero_centered_;
    const DataType dtype = dw.data_type;

    Buffer_<int> pos_dev{rows, kDEVICE};
    invokeDflash2CountUp(pos_dev.data(), base_dev.data(), rows, stream);

    Tensor x{{rows, hidden_}, dtype, kDEVICE};
    invokeRMSNorm(x, context_hidden, hidden_norm_->weight, eps, zc, stream);

    const int per_row = local_nkv_ * hd_;
    Tensor    qkv2{{rows, total_heads_ * hd_}, dtype, kDEVICE};
    for (int l = 0; l < dw.num_layer; ++l) {
        const auto* a = dw.layer(l)->attention.get();
        lin.Forward(x, *a->w_qkv, qkv2);
        Tensor qkv = qkv2.view({rows, total_heads_, hd_});
        invokeQkRMSNorm(qkv,
                        a->q_norm->weight,
                        a->k_norm->weight,
                        local_nh_,
                        local_nkv_,
                        a->q_norm->norm_eps_,
                        a->q_norm->zero_centered_,
                        stream);
        Tensor krow = qkv.slice({0, local_nh_, 0}, {rows, local_nkv_, hd_});
        Tensor vrow = qkv.slice({0, local_nh_ + local_nkv_, 0}, {rows, local_nkv_, hd_});
        Tensor kc{{rows, local_nkv_, hd_}, dtype, kDEVICE};
        Tensor vc{{rows, local_nkv_, hd_}, dtype, kDEVICE};
        GenericCopy(krow, kc, stream);
        GenericCopy(vrow, vc, stream);
        invokeDflash2Rope(kc.raw_data(), pos_dev.data(), rows, local_nkv_, hd_, rope_base_, dtype, stream);
        if (ctx_kv_int4_) {
            invokeDflash2KvScatterInt4(ctx_k_data_[l].raw_data(), ctx_k_param_[l].raw_data(), kc.raw_data(),
                                       base_dev.data(), committed_dev.data(), rows, local_nkv_, hd_, ring_slots_,
                                       dtype, stream);
            invokeDflash2KvScatterInt4(ctx_v_data_[l].raw_data(), ctx_v_param_[l].raw_data(), vc.raw_data(),
                                       base_dev.data(), committed_dev.data(), rows, local_nkv_, hd_, ring_slots_,
                                       dtype, stream);
        }
        else {
            invokeDflash2KvScatter(ctx_k_[l].raw_data(), kc.raw_data(), base_dev.data(), committed_dev.data(), rows,
                                   per_row, ring_slots_, dtype, stream);
            invokeDflash2KvScatter(ctx_v_[l].raw_data(), vc.raw_data(), base_dev.data(), committed_dev.data(), rows,
                                   per_row, ring_slots_, dtype, stream);
        }
    }
}

void BlockDraftModel::RunDraft(int phase, const DraftContext& ctx, TensorMap& env)
{
    if (*ctx_.is_warm_up) {
        return;
    }
    if (ctx.batch_size != 1) {
        return;
    }
    const auto&    dw     = draft_.weights();
    const auto     stream = core::Context::stream().handle();
    const DataType dtype  = dw.data_type;

    BeginRound();
    state_.epoch.ResetIfNew(state_.committed.data(), stream);

    Tensor    context_hidden = projection_->ProjectAndGather(phase, stream);
    const int rows           = context_hidden.shape(0);
    if (rows == 0) {
        return;
    }

    Buffer_<int> base_dev{1, kDEVICE};
    cudaMemcpyAsync(base_dev.data(), state_.committed.data(), sizeof(int), cudaMemcpyDeviceToDevice, stream);
    Buffer_<int> committed_dev{1, kDEVICE};
    invokeDflash2CommitLen(committed_dev.data(),
                           ctx.sequence_length.data(),
                           ctx.accept_len.data(),
                           ctx.accept_len.data() != nullptr,
                           stream);

    MaterializeContext(context_hidden, base_dev, committed_dev, rows, stream);
    cudaMemcpyAsync(state_.committed.data(), committed_dev.data(), sizeof(int), cudaMemcpyDeviceToDevice, stream);

    cudaStreamSynchronize(stream);
    int committed = 0;
    int base_h    = 0;
    cudaMemcpy(&committed, committed_dev.data(), sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&base_h, base_dev.data(), sizeof(int), cudaMemcpyDeviceToHost);
    TM_CHECK_LE(base_h, committed) << "draft state: base " << base_h << " > committed " << committed;
    // The tap supplies the newly committed rows minus the block anchor (the last
    // committed row), so rows == delta or delta - 1 is the historical contract.
    TM_CHECK_GE((int)context_hidden.shape(0) + 1, committed - base_h)
        << "draft state: context rows " << context_hidden.shape(0) << " + 1 < committed delta "
        << (committed - base_h);
    Lap(0);

    Buffer_<int> ids{block_, kDEVICE};
    invokeDflash2BuildBlockIds(ids.data(), ctx.request_token_ids_ptrs, committed_dev.data(), block_, mask_token_id_,
                               stream);

    Tensor embed_buf{{block_, hidden_}, dtype, kDEVICE};
    Tensor embeds = target_.Embed(ids, embed_buf, env);
    Buffer_<int> cstart{1, kDEVICE};
    cudaMemcpyAsync(cstart.data(), &committed, sizeof(int), cudaMemcpyHostToDevice, stream);
    Buffer_<int> bpos_dev{block_, kDEVICE};
    invokeDflash2CountUp(bpos_dev.data(), cstart.data(), block_, stream);

    Tensor normed = ForwardBlock(embeds, bpos_dev, ids, block_, committed, stream, env);
    Lap(1);

    const int      L = block_ - 1;
    Buffer_<int>   tokens{L, kDEVICE};
    Propose(normed, ids, L, stream, env, tokens);

    invokeDflash2StoreTokens(ctx.request_token_ids_ptrs, tokens.data(), committed_dev.data(), L, stream);
    Lap(5);
}

}  // namespace turbomind
