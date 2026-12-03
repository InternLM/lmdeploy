// Copyright (c) OpenMMLab. All rights reserved.
//
// DFlash2: block-diffusion draft with grouped depthwise convs and a candidate
// selector lattice. The shared context/round skeleton lives in BlockDraftModel.
#pragma once

#include "src/turbomind/models/speculative/block/block_draft_model.h"

namespace turbomind {

class BlockDraftWeight;

class Dflash2Model final: public BlockDraftModel {
public:
    explicit Dflash2Model(const SpeculativeModelArgs& args);
    ~Dflash2Model() override;

protected:
    Tensor ForwardBlock(const Tensor& block_embeddings,
                        const Tensor& positions,
                        const Tensor& ids,
                        int           rows,
                        int           ctx_rows,
                        cudaStream_t  stream,
                        TensorMap&    env) override;

    void Propose(const Tensor&       normed,
                 const Buffer_<int>& ids,
                 int                 L,
                 cudaStream_t        stream,
                 TensorMap&          env,
                 Buffer_<int>&       tokens) override;

private:
    const BlockDraftWeight& spec_weights_;
    int                  sel_rank_{};
};

}  // namespace turbomind
