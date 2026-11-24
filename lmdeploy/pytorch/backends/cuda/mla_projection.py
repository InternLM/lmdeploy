# Copyright (c) OpenMMLab. All rights reserved.
from ..mla_projection import MLAProjectionImpl


class CudaMLAProjectionImpl(MLAProjectionImpl):
    def forward(self, query, key, positions, inv_freq, factor, weights):
        from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla
        return project_mla(query, key, positions, inv_freq, factor, weights)

    def supports_compact(self, dtype, config):
        import torch
        if (dtype != torch.bfloat16 or not torch.cuda.is_available()
                or torch.cuda.get_device_capability() != (9, 0)
                or (config.qk_head_dim, config.qk_pos_emb_head_dim, config.v_head_dim,
                    config.kv_lora_rank, config.num_attention_heads) != (192, 64, 256, 512, 24)):
            return False
        try:
            from ncp_flash_mla import flash_mla_with_kvcache
        except ImportError:
            return False
        return callable(flash_mla_with_kvcache)

    def prepare_compact_plan(self, metadata, page_size, history, lengths):
        from lmdeploy.pytorch.kernels.cuda.compact_mla import prepare_compact_decode, prepare_compact_prefill
        if metadata.is_decoding:
            return prepare_compact_decode(metadata, page_size)
        return prepare_compact_prefill(metadata, page_size, history, lengths)

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        from lmdeploy.pytorch.kernels.cuda.compact_mla import (
            append_compact_kv,
            compact_append,
            compact_decode,
            compact_prefill,
        )
        from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla

        heads, key_dim, rank = content_key_weight.shape
        value_weight = weights.kv_up.view(heads, -1, rank)[:, key_dim:]
        key_weight = content_key_weight.view(-1, rank)
        if metadata.is_decoding or compact_plan is None:
            q, k, v, record, scale = project_mla(
                query, key, positions, inv_freq, factor, weights, compact=True,
                key_weight=key_weight if metadata.is_decoding else None)
            append_compact_kv(record, scale, pages, scales, metadata)
            if metadata.is_decoding:
                return compact_decode(q, pages, scales, metadata, content_key_weight, value_weight,
                                      weights.k_content_norm, compact_plan)
            return compact_prefill(q, k, v, pages, scales, metadata, history_lengths, query_lengths, weights)

        output = None
        for group in compact_plan:
            rows = group.rows
            q, k, v, record, scale = project_mla(
                query[rows], key[rows], positions[rows], inv_freq, factor, weights, compact=True,
                key_weight=key_weight if group.block_table is not None else None)
            append_compact_kv(record, scale, pages, scales, group.metadata)
            if group.block_table is None:
                chunk = compact_prefill(q, k, v, pages, scales, group.metadata, group.history, group.lengths, weights,
                                        group.expansion)
            else:
                chunk = compact_append(q, pages, scales, group, content_key_weight, value_weight,
                                       weights.k_content_norm)
            if len(compact_plan) == 1:
                return chunk
            if output is None:
                output = chunk.new_empty((len(query), *chunk.shape[1:]))
            output[rows] = chunk
        return output

    def project_output(self, hidden, weight):
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        return packed_linear(hidden, weight)
