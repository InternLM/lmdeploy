// Copyright (c) OpenMMLab. All rights reserved.
//
// Shared block-diffusion draft attention. A single implementation serves every
// block-diffusion drafter (DFlash2 non-causal, DSpine causal) with the tuned
// warp count and the int4 context-KV variant.
#pragma once

#include <cuda_runtime.h>

#include "src/turbomind/core/data_type.h"

namespace turbomind {

/// Causal/non-causal paged block attention over [context | block].
/// `causal` = 0: block key (tc + j) is visible to every block query.
/// `causal` = 1: block key (tc + j) is visible to query i only when j <= i.
void invokeBlockAttention(void*        out,
                          const void*  q,
                          const void*  k_ctx,
                          const void*  v_ctx,
                          const void*  k_blk,
                          const void*  v_blk,
                          int          tq,
                          int          tc,
                          int          nh,
                          int          nkv,
                          int          hd,
                          float        scale,
                          int          window,
                          int          causal,
                          int          ring_slots,
                          int          nw,
                          DataType     dtype,
                          cudaStream_t stream);

/// int4 context-KV variant of `invokeBlockAttention`.
void invokeBlockAttentionInt4(void*        out,
                              const void*  q,
                              const void*  k_ctx_data,
                              const void*  k_ctx_param,
                              const void*  v_ctx_data,
                              const void*  v_ctx_param,
                              const void*  k_blk,
                              const void*  v_blk,
                              int          tq,
                              int          tc,
                              int          nh,
                              int          nkv,
                              int          hd,
                              float        scale,
                              int          window,
                              int          causal,
                              int          ring_slots,
                              int          nw,
                              DataType     dtype,
                              cudaStream_t stream);

}  // namespace turbomind
