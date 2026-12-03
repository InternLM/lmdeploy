// Copyright (c) OpenMMLab. All rights reserved.
//
// Shared block-diffusion draft weight tree (ModelWeight::spec). Common context
// projection/norm live here; the method-specific selector (DFlash2) or code
// bridge (DSpine) is an optional child so verify() skips the absent branch.
#pragma once

#include "src/turbomind/models/speculative/dflash2/dflash2_weight.h"

#include "src/turbomind/core/module.h"
#include "src/turbomind/models/linear_weight.h"
#include "src/turbomind/models/norm_weight.h"

namespace turbomind::core {

struct BlockDraftWeightConfig: ModuleConfig {
    BlockDraftWeightConfig(): ModuleConfig{"BlockDraftWeight"} {}

#define BLOCK_DRAFT_WEIGHT_FIELDS(X) X(DataType, data_type)

    BLOCK_DRAFT_WEIGHT_FIELDS(TM_MEMBER)
    TM_FOR_EACH(BlockDraftWeightConfig, BLOCK_DRAFT_WEIGHT_FIELDS)

#undef BLOCK_DRAFT_WEIGHT_FIELDS
};

}  // namespace turbomind::core

namespace turbomind {

class BlockDraftWeight: public core::Module {
public:
    const char* type() const override
    {
        return "BlockDraftWeight";
    }

    BlockDraftWeight() = default;
    explicit BlockDraftWeight(const core::BlockDraftWeightConfig&) {}

#define BLOCK_DRAFT_WEIGHT_CHILDREN(X)                                                                                 \
    X(LinearWeight, fc)                                                                                                \
    X(NormWeight, hidden_norm)                                                                                         \
    X(CandidateSelectorWeight, selector)

#define BLOCK_DRAFT_WEIGHT_PARAMS(X)

    TM_MODULE_DECLARE(BlockDraftWeight, BLOCK_DRAFT_WEIGHT_CHILDREN, BLOCK_DRAFT_WEIGHT_PARAMS)
};

}  // namespace turbomind
