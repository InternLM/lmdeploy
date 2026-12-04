# Copyright (c) OpenMMLab. All rights reserved.
from functools import cache

from ..mla_projection import MLAProjectionImpl


@cache
def _decode_projection():
    try:
        from ncp_flash_mla import decode_projection
    except ImportError:
        from lmdeploy.utils import get_logger
        get_logger('lmdeploy').warning(
            'Optional ncp_flash_mla.decode_projection is not installed; '
            'using fallback MLA decode projection.'
        )
        return None
    return decode_projection


@cache
def _has_compact_mla() -> bool:
    try:
        from ncp_flash_mla import flash_mla_with_kvcache
    except ImportError:
        from lmdeploy.utils import get_logger
        get_logger('lmdeploy').warning(
            'Optional package ncp_flash_mla is not installed on Hopper; '
            'compact MLA cache is disabled (falling back to expanded FA3 KV cache, ~20x KV memory).'
        )
        return False
    return callable(flash_mla_with_kvcache)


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
        return _has_compact_mla()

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
            compact_prefill,
            decode_absorbed_query,
        )
        from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import project_decode_query
        from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla, project_mla_inputs

        heads, key_dim, rank = content_key_weight.shape
        value_weight = weights.kv_up.view(heads, -1, rank)[:, key_dim:]
        key_weight = content_key_weight.view(-1, rank)
        if metadata.is_decoding:
            projection = _decode_projection()
            if (projection is not None and pages.is_contiguous() and scales.is_contiguous()
                    and metadata.block_offsets.stride(1) == 1 and weights.q_down.size(0) == 1536):
                absorbed = projection.write_mla_query(
                    query, key, positions, inv_freq, factor, dict(vars(weights), key_weight=content_key_weight),
                    pages, scales, metadata.block_offsets, metadata.kv_seqlens)
                return decode_absorbed_query(absorbed, pages, scales, metadata, value_weight,
                                             compact_plan, restore=projection.restore_v)
            qup, kv_down, latent, kup = project_mla_inputs(query, key, weights, key_weight)
            absorbed = project_decode_query(qup, kv_down, latent, kup, positions, inv_freq, factor,
                                            weights, content_key_weight, pages, scales, metadata)
            return decode_absorbed_query(absorbed, pages, scales, metadata, value_weight, compact_plan)
        if compact_plan is None:
            q, k, v, record, scale = project_mla(query, key, positions, inv_freq, factor, weights, compact=True)
            append_compact_kv(record, scale, pages, scales, metadata)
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

    def project_output(self, hidden, weight, *, decoding=False):
        from torch.nn import functional as F

        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        rows = hidden.size(0)
        if rows >= 256 or (rows in (64, 128, 192) and weight.shape == (4096, 6144)):
            return F.linear(hidden, weight)
        # On the Hopper compact path, narrow N tiles expose more independent work for one M tile.
        tile_n = 16 if decoding and rows <= 16 else None
        return packed_linear(hidden, weight, tile_n=tile_n)
