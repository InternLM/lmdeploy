// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/models/speculative/dflash2/dflash2_model.h"

#include <algorithm>
#include <cmath>

#include "src/turbomind/core/check.h"
#include "src/turbomind/core/copy.h"
#include "src/turbomind/kernels/activation.h"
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
#include "src/turbomind/models/speculative/block/block_draft_weight.h"
#include "src/turbomind/models/speculative/dflash2/dflash2_weight.h"
#include "src/turbomind/models/speculative/registry.h"

namespace turbomind {

Dflash2Model::Dflash2Model(const SpeculativeModelArgs& args):
    BlockDraftModel(args,
                    TM_CHECK_NOTNULL(args.draft_weights.get<BlockDraftWeight>("spec"))->fc.get(),
                    TM_CHECK_NOTNULL(args.draft_weights.get<BlockDraftWeight>("spec"))->hidden_norm.get(),
                    MakeBlockDraftConfig(args.param, 8, 2048)),
    spec_weights_{*TM_CHECK_NOTNULL(args.draft_weights.get<BlockDraftWeight>("spec"))}
{
    sel_rank_ = param_.spec_selector_rank ? param_.spec_selector_rank : 256;

    TM_CHECK_EQ(top_k_, 16) << "DFlash2 requires selector_top_k 16";
    TM_CHECK_GT(mask_token_id_, 0) << "DFlash2 requires dflash_config.mask_token_id";
    TM_CHECK(!param_.enable_prefix_caching)
        << "DFlash2 does not support prefix caching (its draft context KV is outside the cache manager)";
}

Dflash2Model::~Dflash2Model() = default;

Tensor Dflash2Model::ForwardBlock(const Tensor& block_embeddings,
                                  const Tensor& positions,
                                  const Tensor& /*ids*/,
                                  int           rows,
                                  int           ctx_rows,
                                  cudaStream_t  stream,
                                  TensorMap& /*env*/)
{
    const auto&    dw     = draft_.weights();
    auto&          lin    = *ctx_.linear;
    const DataType dtype  = dw.data_type;
    const float    qscale = 1.0f / std::sqrt((float)hd_);
    const int      G      = hidden_ / (param_.spec_conv_group_size ? param_.spec_conv_group_size : 16);
    const int      gs     = param_.spec_conv_group_size ? param_.spec_conv_group_size : 16;
    const int      taps   = param_.spec_conv_kernel_size ? param_.spec_conv_kernel_size : 2;

    // Range-preserving: the residual stream is FP32 (fp16 overflows otherwise).
    Tensor residual{{rows, hidden_}, DataType::kFloat32, kDEVICE};
    cudaMemsetAsync(residual.raw_data(), 0, (size_t)rows * hidden_ * sizeof(float), stream);
    Tensor h{{rows, hidden_}, dtype, kDEVICE};
    Tensor qkv2{{rows, total_heads_ * hd_}, dtype, kDEVICE};
    Tensor attn{{rows, local_nh_, hd_}, dtype, kDEVICE};
    Tensor o{{rows, hidden_}, dtype, kDEVICE};
    Tensor red{{rows, hidden_}, dtype, kDEVICE};
    Tensor convd{{rows, 2 * taps * G}, dtype, kDEVICE};
    Tensor convd_red{{rows, 2 * taps * G}, dtype, kDEVICE};
    Tensor convout{{rows, hidden_}, dtype, kDEVICE};
    Tensor gating{{rows, inter_local_}, dtype, kDEVICE};
    Tensor inter{{rows, inter_local_}, dtype, kDEVICE};
    Tensor down{{rows, hidden_}, dtype, kDEVICE};

    auto allreduce = [&](Tensor& t) {
        if (ctx_.comm.d_comm) {
            ctx_.comm.d_comm->AllReduceSum(
                t.raw_data(), red.raw_data(), (size_t)rows * hidden_, dtype, ctx_.comm.d_tp_group, stream);
            Copy(red, t);
        }
    };
    // side-1 coefficients come from the layer INPUT at prepare, consumed at finish.
    Tensor conv_side1{{rows, taps * G}, dtype, kDEVICE};
    Tensor conv_side0{{rows, taps * G}, dtype, kDEVICE};
    auto   conv = [&](GroupedConvWeight* c, Tensor& y, bool prepare) {
        if (!c) {
            return;
        }
        const int tp_size = ctx_.comm.d_comm ? ctx_.comm.d_comm->n_ranks(ctx_.comm.d_tp_group) : 1;
        const int tp_rank = ctx_.comm.d_comm ? ctx_.comm.d_comm->rank(ctx_.comm.d_tp_group) : 0;
        const void* base;
        if (prepare) {
            if (tp_size > 1) {
                const int kh = hidden_ / tp_size;
                Tensor    conv_in{{rows, kh}, dtype, kDEVICE};
                GenericCopy(y.slice({0, tp_rank * kh}, {rows, kh}), conv_in, stream);
                lin.Forward(conv_in, *c->kernel_projection, convd);
                ctx_.comm.d_comm->AllReduceSum(convd.raw_data(),
                                               convd_red.raw_data(),
                                               (size_t)rows * 2 * taps * G,
                                               dtype,
                                               ctx_.comm.d_tp_group,
                                               stream);
                Copy(convd_red, convd);
            }
            else {
                lin.Forward(y, *c->kernel_projection, convd);
            }
            // The kernel assumes contiguous [rows, taps*G] rows; the raw slice
            // of the [rows, 2*taps*G] projection is strided, so repack it.
            GenericCopy(convd.slice({0, 0}, {rows, taps * G}), conv_side0, stream);
            GenericCopy(convd.slice({0, taps * G}, {rows, taps * G}), conv_side1, stream);
            base = c->base_kernel.slice({0, 0, 0}, {1, taps, hidden_}).raw_data();
            invokeGroupedConv(convout.raw_data(),
                              y.raw_data(),
                              conv_side0.raw_data(),
                              base,
                              rows,
                              hidden_,
                              G,
                              gs,
                              taps,
                              block_,
                              dtype,
                              stream);
        }
        else {
            base = c->base_kernel.slice({1, 0, 0}, {1, taps, hidden_}).raw_data();
            invokeGroupedConv(convout.raw_data(),
                              y.raw_data(),
                              conv_side1.raw_data(),
                              base,
                              rows,
                              hidden_,
                              G,
                              gs,
                              taps,
                              block_,
                              dtype,
                              stream);
        }
        Copy(convout, y);
    };
    auto resnorm = [&](const Tensor& x, const NormWeight* norm, float x_scale) {
        invokeDflash2ResidualRMSNorm(h.raw_data(),
                                     residual.data<float>(),
                                     x.raw_data(),
                                     norm->weight.raw_data(),
                                     rows,
                                     hidden_,
                                     norm->norm_eps_,
                                     1,
                                     x_scale,
                                     dtype,
                                     stream);
    };
    // Range-preserving: sub-layer outputs are stored scaled-down (fp16) and the
    // FP32 residual is restored by the reciprocal scale (as the SM70 path does).
    constexpr float kResidualScale = 256.0f;

    resnorm(block_embeddings, dw.layer(0)->attention_norm.get(), 1.0f);

    for (int l = 0; l < dw.num_layer; ++l) {
        auto*       layer = dw.layer(l);
        const auto* a     = layer->attention.get();
        conv(layer->attention_conv.get(), h, true);
        lin.Forward(h, *a->w_qkv, qkv2);
        Tensor qkv = qkv2.view({rows, total_heads_, hd_});
        invokeQkRMSNorm(qkv,
                        a->q_norm->weight,
                        a->k_norm->weight,
                        local_nh_,
                        local_nkv_,
                        a->q_norm->norm_eps_,
                        a->q_norm->zero_centered_,
                        stream);
        Tensor qv = qkv.slice({0, 0, 0}, {rows, local_nh_, hd_});
        Tensor kv = qkv.slice({0, local_nh_, 0}, {rows, local_nkv_, hd_});
        Tensor vv = qkv.slice({0, local_nh_ + local_nkv_, 0}, {rows, local_nkv_, hd_});
        Tensor q2{{rows, local_nh_, hd_}, dtype, kDEVICE};
        Tensor k2{{rows, local_nkv_, hd_}, dtype, kDEVICE};
        Tensor v2{{rows, local_nkv_, hd_}, dtype, kDEVICE};
        GenericCopy(qv, q2, stream);
        GenericCopy(kv, k2, stream);
        GenericCopy(vv, v2, stream);
        invokeDflash2Rope(q2.raw_data(), positions.data<int>(), rows, local_nh_, hd_, rope_base_, dtype, stream);
        invokeDflash2Rope(k2.raw_data(), positions.data<int>(), rows, local_nkv_, hd_, rope_base_, dtype, stream);
        if (ctx_kv_int4_) {
            invokeDflash2AttentionInt4(attn.raw_data(),
                                       q2.raw_data(),
                                       ctx_k_data_[l].raw_data(),
                                       ctx_k_param_[l].raw_data(),
                                       ctx_v_data_[l].raw_data(),
                                       ctx_v_param_[l].raw_data(),
                                       k2.raw_data(),
                                       v2.raw_data(),
                                       rows,
                                       ctx_rows,
                                       local_nh_,
                                       local_nkv_,
                                       hd_,
                                       qscale,
                                       window_,
                                       ring_slots_,
                                       dtype,
                                       stream);
        }
        else {
            invokeDflash2Attention(attn.raw_data(),
                                   q2.raw_data(),
                                   ctx_k_[l].raw_data(),
                                   ctx_v_[l].raw_data(),
                                   k2.raw_data(),
                                   v2.raw_data(),
                                   rows,
                                   ctx_rows,
                                   local_nh_,
                                   local_nkv_,
                                   hd_,
                                   qscale,
                                   window_,
                                   ring_slots_,
                                   dtype,
                                   stream);
        }
        invokeDflash2Scale(attn.raw_data(), (long long)rows * local_nh_ * hd_, 1.0f / kResidualScale, dtype, stream);
        lin.Forward(attn.view({rows, local_nh_ * hd_}), *a->wo, o);
        allreduce(o);
        conv(layer->attention_conv.get(), o, false);
        resnorm(o, layer->ffn_norm.get(), kResidualScale);
        // mlp
        conv(layer->mlp_conv.get(), h, true);
        auto*     ff             = layer->feed_forward.get();
        void*     gate_scale_ptr = nullptr;
        long long gate_scale_n   = 0;
        if (ff->w1 && ff->w3) {
            lin.Forward(h, *ff->w1, gating);
            lin.Forward(h, *ff->w3, inter);
            Activation(gating, inter, ff->act_type, stream);
            gate_scale_ptr = gating.raw_data();
            gate_scale_n   = (long long)rows * inter_local_;
        }
        else if (ff->w1w3) {
            Tensor gate_up{{rows, 2 * inter_local_}, dtype, kDEVICE};
            lin.Forward(h, *ff->w1w3, gate_up);
            gating = gate_up.slice({0, 0}, {rows, inter_local_});
            inter  = gate_up.slice({0, inter_local_}, {rows, inter_local_});
            Activation(gating, inter, ff->act_type, stream);
            gate_scale_ptr = gate_up.raw_data();
            gate_scale_n   = (long long)rows * 2 * inter_local_;
        }
        // Range-preserving: scale the MLP output (w2 input) down; fp32 residual
        // restores the reciprocal scale (silu(gate)*up overflows fp16 otherwise).
        invokeDflash2Scale(gate_scale_ptr, gate_scale_n, 1.0f / kResidualScale, dtype, stream);
        lin.Forward(gating, *ff->w2, down);
        allreduce(down);
        conv(layer->mlp_conv.get(), down, false);
        const NormWeight* next_norm = (l + 1 < dw.num_layer) ? dw.layer(l + 1)->attention_norm.get() : dw.norm.get();
        resnorm(down, next_norm, kResidualScale);
    }
    return h;
}

void Dflash2Model::Propose(const Tensor&       block_hidden,
                           const Buffer_<int>& ids,
                           int                 L,
                           cudaStream_t        stream,
                           TensorMap&          env,
                           Buffer_<int>&       tokens)
{
    const auto&    dw    = draft_.weights();
    const DataType dtype = dw.data_type;

    Tensor    mask_h = block_hidden.slice({1, 0}, {L, hidden_});
    const int local_rank = static_cast<int>(spec_weights_.selector->hidden_projection->output_dim);
    Tensor    sel_h{{L, local_rank}, dtype, kDEVICE};
    ctx_.linear->Forward(mask_h, *spec_weights_.selector->hidden_projection, sel_h);

    const auto& hw    = target_.weights();
    const int   vocab = hw.vocab_size;
    Tensor      logits = target_.Logits(mask_h, {}, env);
    const int   stride = static_cast<int>(logits.shape(1));

    Buffer_<int> cand{L * top_k_, kDEVICE};
    Tensor       unary{{L, top_k_}, DataType::kFloat32, kDEVICE};
    invokeDflash2TopK(cand.data(), unary.data<float>(), logits.raw_data(), L, vocab, stride, top_k_, dtype, stream);

    // The unary term is rank-invariant, so only one rank contributes it; other
    // ranks pass zeros and the post-shard all-reduce sums it exactly once.
    const int    tp_rank    = ctx_.comm.d_comm ? ctx_.comm.d_comm->rank(ctx_.comm.d_tp_group) : 0;
    const float* unary_ptr  = unary.data<float>();
    Tensor       unary_zero;
    if (tp_rank != 0) {
        unary_zero = Tensor{{L, top_k_}, DataType::kFloat32, kDEVICE};
        cudaMemsetAsync(unary_zero.raw_data(), 0, (size_t)L * top_k_ * sizeof(float), stream);
        unary_ptr = unary_zero.data<float>();
    }

    Tensor edge{{L, top_k_, top_k_}, DataType::kFloat32, kDEVICE};
    invokeCandidateSelector(edge.data<float>(),
                            sel_h.raw_data(),
                            unary_ptr,
                            spec_weights_.selector->predecessor_codebook.raw_data(),
                            spec_weights_.selector->successor_codebook.raw_data(),
                            cand.data(),
                            ids.data(),
                            1,
                            L,
                            top_k_,
                            vocab,
                            local_rank,
                            dtype,
                            stream);

    const float* edge_ptr = edge.data<float>();
    Tensor       edge_sum;
    if (ctx_.comm.d_comm) {
        edge_sum = Tensor{{L, top_k_, top_k_}, DataType::kFloat32, kDEVICE};
        ctx_.comm.d_comm->AllReduceSum(edge.raw_data(),
                                       edge_sum.raw_data(),
                                       (size_t)L * top_k_ * top_k_,
                                       DataType::kFloat32,
                                       ctx_.comm.d_tp_group,
                                       stream);
        edge_ptr = edge_sum.data<float>();
    }

    invokeDflash2GreedyChain(tokens.data(), edge_ptr, cand.data(), L, top_k_, stream);
}

TM_REGISTER_SPECULATIVE_MODEL("dflash2", Dflash2Model);

}  // namespace turbomind
