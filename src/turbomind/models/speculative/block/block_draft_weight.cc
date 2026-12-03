// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/models/speculative/block/block_draft_weight.h"

#include "src/turbomind/core/registry.h"

namespace turbomind {

TM_MODULE_REGISTER(BlockDraftWeight, core::BlockDraftWeightConfig);
TM_MODULE_METHODS(BlockDraftWeight, BLOCK_DRAFT_WEIGHT_CHILDREN, BLOCK_DRAFT_WEIGHT_PARAMS)

}  // namespace turbomind
