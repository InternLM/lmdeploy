// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/models/speculative/block/block_draft_model.h"

#include <algorithm>
#include <cmath>

#include "src/turbomind/core/check.h"
#include "src/turbomind/core/context.h"
#include "src/turbomind/core/copy.h"
#include "src/turbomind/engine/cache_registry.h"
#include "src/turbomind/engine/request.h"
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
    draft_{args.draft_weights},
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
    max_ctx_{args.param.session_len},
    data_(args.phases)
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

    constexpr size_t kAlign = 256;
    auto             align  = [&](size_t value) { return (value + kAlign - 1) / kAlign * kAlign; };
    const size_t int4_data_bytes  = (size_t)context_slots_ * local_nkv_ * (hd_ / 2);
    const size_t int4_param_bytes = (size_t)context_slots_ * local_nkv_ * 2 * byte_size(dtype);
    const size_t full_bytes       = (size_t)context_slots_ * local_nkv_ * hd_ * byte_size(dtype);

    ring_layout_.resize(dw.num_layer);
    size_t offset = 256;
    for (int l = 0; l < dw.num_layer; ++l) {
        auto& rl = ring_layout_[l];
        if (ctx_kv_int4_) {
            offset   = align(offset);
            rl.k_data = offset;
            offset += int4_data_bytes;
            offset   = align(offset);
            rl.k_param = offset;
            offset += int4_param_bytes;
            offset   = align(offset);
            rl.v_data = offset;
            offset += int4_data_bytes;
            offset   = align(offset);
            rl.v_param = offset;
            offset += int4_param_bytes;
        }
        else {
            offset   = align(offset);
            rl.k_data = offset;
            offset += full_bytes;
            offset   = align(offset);
            rl.v_data = offset;
            offset += full_bytes;
        }
    }
    ring_bytes_  = align(offset);
    cursor_offset_ = 0;
    ring_offset_ = args.registry.checkpoint().Register(ring_bytes_, kAlign);

    ctx_k_.resize(dw.num_layer);
    ctx_v_.resize(dw.num_layer);
    ctx_k_data_.resize(dw.num_layer);
    ctx_k_param_.resize(dw.num_layer);
    ctx_v_data_.resize(dw.num_layer);
    ctx_v_param_.resize(dw.num_layer);
    TM_LOG_INFO("[BlockDraft] ring slots={} ctx_kv_int4={} ring_bytes={} checkpoint_offset={}",
                context_slots_,
                ctx_kv_int4_,
                ring_bytes_,
                ring_offset_);
}

BlockDraftModel::~BlockDraftModel() = default;

const SpeculativePolicy& BlockDraftModel::policy() const
{
    return policy_;
}

void BlockDraftModel::Prepare(int phase)
{
    auto&      pd     = data_.at(phase);
    const auto stream = core::Context::stream().handle();
    for (size_t i = 0; i < pd.reset_ptrs.size(); ++i) {
        TM_CUDA_CHECK(cudaMemsetAsync(pd.reset_ptrs[i], 0, pd.reset_bytes[i], stream));
    }
    pd.reset_ptrs.clear();
    pd.reset_bytes.clear();
}

void BlockDraftModel::Setup(int phase, TensorMap& env)
{
    auto& pd = data_.at(phase);
    Buffer_<Sequence*> requests = env.at("requests").buffer();
    pd.batch_size = static_cast<int>(requests.size());
    pd.ring_base.assign(pd.batch_size, nullptr);
    pd.row_offset.assign(pd.batch_size + 1, 0);
    pd.reset_ptrs.clear();
    pd.reset_bytes.clear();
    for (int i = 0; i < pd.batch_size; ++i) {
        const Sequence&     request = *requests[i];
        const SubmittedRow& row     = *request.submitted;
        pd.row_offset[i + 1]        = pd.row_offset[i] + row.input_len;
        CacheBlock* block           = TM_CHECK_NOTNULL(request.frontier.get());
        TM_CHECK_NOTNULL(block->allocation.a);
        void* ring = static_cast<char*>(block->base(0)) + ring_offset_;
        pd.ring_base[i] = ring;
        if (row.history_len + request.inflight_input_len == 0) {
            pd.reset_ptrs.push_back(ring);
            pd.reset_bytes.push_back(ring_bytes_);
        }
    }
}

void BlockDraftModel::Run(BatchOp op, int phase, TensorMap& env)
{
    if (op == BatchOp::kSetup) {
        Setup(phase, env);
    }
    else if (op == BatchOp::kPrepare) {
        Prepare(phase);
    }
}

HiddenStateTap* BlockDraftModel::Tap(int)
{
    return projection_.get();
}

void BlockDraftModel::BindRing(void* ring_base)
{
    auto*          base  = static_cast<char*>(ring_base);
    const DataType dtype = draft_.weights().data_type;
    for (size_t l = 0; l < ring_layout_.size(); ++l) {
        const auto& rl = ring_layout_[l];
        if (ctx_kv_int4_) {
            ctx_k_data_[l]  = Tensor{base + rl.k_data, Layout{{context_slots_, local_nkv_, hd_ / 2}}, kUint8, kDEVICE};
            ctx_k_param_[l] = Tensor{base + rl.k_param, Layout{{context_slots_, local_nkv_, 2}}, dtype, kDEVICE};
            ctx_v_data_[l]  = Tensor{base + rl.v_data, Layout{{context_slots_, local_nkv_, hd_ / 2}}, kUint8, kDEVICE};
            ctx_v_param_[l] = Tensor{base + rl.v_param, Layout{{context_slots_, local_nkv_, 2}}, dtype, kDEVICE};
        }
        else {
            ctx_k_[l] = Tensor{base + rl.k_data, Layout{{context_slots_, local_nkv_, hd_}}, dtype, kDEVICE};
            ctx_v_[l] = Tensor{base + rl.v_data, Layout{{context_slots_, local_nkv_, hd_}}, dtype, kDEVICE};
        }
    }
}

void BlockDraftModel::MaterializeContext(const Tensor& context_hidden,
                                         const int*    base_dev,
                                         const int*    committed_dev,
                                         int           rows,
                                         cudaStream_t  stream)
{
    const auto&    dw    = draft_.weights();
    auto&          lin   = *ctx_.linear;
    const float    eps   = hidden_norm_->norm_eps_;
    const bool     zc    = hidden_norm_->zero_centered_;
    const DataType dtype = dw.data_type;

    Buffer_<int> pos_dev{rows, kDEVICE};
    invokeDflash2CountUp(pos_dev.data(), base_dev, rows, stream);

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
                                       base_dev, committed_dev, rows, local_nkv_, hd_, ring_slots_, dtype, stream);
            invokeDflash2KvScatterInt4(ctx_v_data_[l].raw_data(), ctx_v_param_[l].raw_data(), vc.raw_data(),
                                       base_dev, committed_dev, rows, local_nkv_, hd_, ring_slots_, dtype, stream);
        }
        else {
            invokeDflash2KvScatter(ctx_k_[l].raw_data(), kc.raw_data(), base_dev, committed_dev, rows, per_row,
                                   ring_slots_, dtype, stream);
            invokeDflash2KvScatter(ctx_v_[l].raw_data(), vc.raw_data(), base_dev, committed_dev, rows, per_row,
                                   ring_slots_, dtype, stream);
        }
    }
}

void BlockDraftModel::RunDraft(int phase, const DraftContext& ctx, TensorMap& env)
{
    if (*ctx_.is_warm_up) {
        return;
    }
    const auto&    pd     = data_.at(phase);
    const auto&    dw     = draft_.weights();
    const auto     stream = core::Context::stream().handle();
    const DataType dtype  = dw.data_type;

    TM_CHECK_EQ(pd.batch_size, ctx.batch_size);
    BeginRound();

    Tensor    context_hidden = projection_->ProjectAndGather(phase, stream);
    const int hidden_dim     = static_cast<int>(context_hidden.shape(1));
    TM_CHECK_EQ(static_cast<int>(context_hidden.shape(0)), pd.row_offset.back())
        << "draft hidden rows do not match resolved request row offsets";
    if (context_hidden.shape(0) == 0) {
        return;
    }

    Buffer_<int> committed_dev{1, kDEVICE};
    Buffer_<int> ids{block_, kDEVICE};
    Buffer_<int> cstart{1, kDEVICE};
    Buffer_<int> bpos_dev{block_, kDEVICE};
    const int    L = block_ - 1;
    Buffer_<int> tokens{L, kDEVICE};
    Tensor       embed_buf{{block_, hidden_}, dtype, kDEVICE};

    for (int i = 0; i < ctx.batch_size; ++i) {
        const int row_start = pd.row_offset[i];
        const int rows      = pd.row_offset[i + 1] - row_start;
        if (rows <= 0) {
            continue;
        }
        BindRing(pd.ring_base[i]);
        int* cursor = reinterpret_cast<int*>(static_cast<char*>(pd.ring_base[i]) + cursor_offset_);

        const int* accept = ctx.accept_len.data() ? ctx.accept_len.data() + i : nullptr;
        invokeDflash2CommitLen(
            committed_dev.data(), ctx.sequence_length.data() + i, accept, accept != nullptr, stream);

        Tensor req_hidden = context_hidden.slice({row_start, 0}, {rows, hidden_dim});
        MaterializeContext(req_hidden, cursor, committed_dev.data(), rows, stream);

        int base_h    = 0;
        int committed = 0;
        cudaMemcpyAsync(&base_h, cursor, sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&committed, committed_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        TM_CHECK_GE(base_h, 0) << "draft state: negative base " << base_h;
        TM_CHECK_LE(base_h, committed) << "draft state: base " << base_h << " > committed " << committed;
        TM_CHECK_LE(committed, max_ctx_) << "draft state: committed " << committed << " exceeds session " << max_ctx_;
        TM_CHECK_GE(rows + 1, committed - base_h)
            << "draft state: context rows " << rows << " + 1 < committed delta " << (committed - base_h);
        invokeDflash2CommitLen(cursor, committed_dev.data(), nullptr, 0, stream);
        Lap(0);

        invokeDflash2BuildBlockIds(
            ids.data(), ctx.request_token_ids_ptrs + i, committed_dev.data(), block_, mask_token_id_, stream);

        Tensor embeds = target_.Embed(ids, embed_buf, env);
        cudaMemcpyAsync(cstart.data(), &committed, sizeof(int), cudaMemcpyHostToDevice, stream);
        invokeDflash2CountUp(bpos_dev.data(), cstart.data(), block_, stream);

        Tensor normed = ForwardBlock(embeds, bpos_dev, ids, block_, committed, stream, env);
        Lap(1);

        Propose(normed, ids, L, stream, env, tokens);

        invokeDflash2StoreTokens(ctx.request_token_ids_ptrs + i, tokens.data(), committed_dev.data(), L, stream);
        Lap(5);
    }
}

}  // namespace turbomind
