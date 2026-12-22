// SPDX-License-Identifier: Apache-2.0
// Copyright (c) OpenMMLab. All rights reserved.
// Launch adaptation of FlashInfer 0.7.6's native NVFP4 QSA reader
// (ebf047a43bf84a2d0a635d25c697b51f4addded9).
// qwen4_mixed_nvfp4.py places the audited installed reader above this bridge.
#ifndef LMDEPLOY_QWEN4_MIXED_READER_CUH
#define LMDEPLOY_QWEN4_MIXED_READER_CUH

namespace flashinfer::qsa_sparse_paged {

__device__ __forceinline__ int read_qwen4_window(
    const void* q, const uint8_t* key, const uint8_t* value, const int32_t* indices,
    const int32_t* table, const int32_t* requests, const void* gate, void* out, float* partial, float* lse,
    int q_rows, int kv_blocks, int num_requests, int table_width, int index_width, int table_stride, int q_stride,
    int out_stride, int page_stride, int token_stride, int head_stride, int full_rows, int full_splits, int tail_splits)
{
    const int row = blockIdx.y;
    const int split = blockIdx.z;
    const int splits = row < full_rows ? full_splits : tail_splits;
    if (split >= splits) {
        return 0;
    }

    const Params p{
        static_cast<const nv_bfloat16*>(q), key, value, key + 128, value + 128, indices, table, requests,
        static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out), partial, lse,
        q_stride, 256, page_stride, token_stride, head_stride, page_stride, token_stride, head_stride,
        index_width, table_stride, out_stride, 256,
        0.09016844005556021f, 1.0f, q_rows, num_requests, kv_blocks, 64, table_width,
        index_width - 1, 8, 16, (index_width + 62) / 64, splits
    };
    ReadRow<KvFormat::kNVFP4>(p, row, blockIdx.x, split);
    return 0;
}

__device__ __forceinline__ int merge_qwen4_window(
    const void* gate, void* out, float* partial, float* lse, int q_rows, int out_stride,
    int full_rows, int full_splits, int tail_splits)
{
    const int row = blockIdx.x;
    const int splits = row < full_rows ? full_splits : tail_splits;
    if (splits > 1) {
        const MergeParams p{static_cast<const nv_bfloat16*>(gate), static_cast<nv_bfloat16*>(out), partial, lse,
                            out_stride, 256, q_rows, 16, splits};
        MergeRow<KvFormat::kNVFP4, true>(p, row, blockIdx.y);
    }
    return 0;
}

}  // namespace flashinfer::qsa_sparse_paged
#endif
