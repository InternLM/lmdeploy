# Copyright (c) OpenMMLab. All rights reserved.
from functools import cache

import torch
from torch.nn import functional as F

from lmdeploy.pytorch.configurations.ncp import warn_missing_optional_dep

from ..mla_projection import MLAProjectionImpl


@cache
def _decode_projection():
    try:
        from ncp_flash_mla import decode_projection
    except ImportError:
        warn_missing_optional_dep(
            'ncp_flash_mla.decode_projection',
            'Optional ncp_flash_mla.decode_projection is not installed; '
            'using fallback MLA decode projection.',
        )
        return None
    return decode_projection


@cache
def _has_compact_mla() -> bool:
    try:
        from ncp_flash_mla import flash_mla_with_kvcache
    except ImportError:
        warn_missing_optional_dep(
            'ncp_flash_mla',
            'Optional package ncp_flash_mla is not installed on Hopper; '
            'compact MLA KV cache is disabled (falling back to expanded FA3 KV cache, ~20x KV memory).',
        )
        return False
    return callable(flash_mla_with_kvcache)


class CudaMLAProjectionImpl(MLAProjectionImpl):
    def forward(self, query, key, positions, inv_freq, factor, weights):
        from lmdeploy.pytorch.kernels.cuda import mla_projection as _mla_proj
        return _mla_proj.project_mla(query, key, positions, inv_freq, factor, weights)

    def supports_compact(self, dtype, config):
        from lmdeploy.pytorch.kernels.cuda.utils import is_hopper
        if (dtype != torch.bfloat16 or not is_hopper()
                or (config.qk_head_dim, config.qk_pos_emb_head_dim, config.v_head_dim,
                    config.kv_lora_rank, config.num_attention_heads) != (192, 64, 256, 512, 24)):
            return False
        return _has_compact_mla()

    def prepare_compact_plan(self, metadata, page_size, history, lengths):
        from lmdeploy.pytorch.kernels.cuda import compact_mla as _compact_mla
        if metadata.is_decoding:
            return _compact_mla.prepare_compact_decode(metadata, page_size)
        return _compact_mla.prepare_compact_prefill(metadata, page_size, history, lengths)

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        from lmdeploy.pytorch.kernels.cuda import compact_mla as _compact_mla
        from lmdeploy.pytorch.kernels.cuda import compact_mla_decode as _compact_mla_decode
        from lmdeploy.pytorch.kernels.cuda import mla_projection as _mla_proj

        heads, key_dim, rank = content_key_weight.shape
        value_weight = weights.kv_up.view(heads, -1, rank)[:, key_dim:]
        key_weight = content_key_weight.view(-1, rank)
        if metadata.is_decoding:
            projection = _decode_projection()
            if (projection is not None and pages.is_contiguous() and scales.is_contiguous()
                    and metadata.block_offsets.stride(1) == 1 and weights.q_down.size(0) == 1536):
                decode_weights = {
                    'q_down': weights.q_down,
                    'kv_down': weights.kv_down,
                    'q_norm': weights.q_norm,
                    'kv_norm': weights.kv_norm,
                    'k_pos_norm': weights.k_pos_norm,
                    'q_up': weights.q_up,
                    'q_content_norm': weights.q_content_norm,
                    'k_content_norm': weights.k_content_norm,
                    'q_pos_norm': weights.q_pos_norm,
                    'key_weight': content_key_weight,
                }
                absorbed = projection.write_mla_query(
                    query, key, positions, inv_freq, factor, decode_weights,
                    pages, scales, metadata.block_offsets, metadata.kv_seqlens)
                return _compact_mla.decode_absorbed_query(absorbed, pages, scales, metadata, value_weight,
                                                          compact_plan, restore=projection.restore_v)
            qup, kv_down, latent, kup = _mla_proj.project_mla_inputs(query, key, weights, key_weight)
            absorbed = _compact_mla_decode.project_decode_query(qup, kv_down, latent, kup, positions, inv_freq, factor,
                                                                weights, content_key_weight, pages, scales, metadata)
            return _compact_mla.decode_absorbed_query(absorbed, pages, scales, metadata, value_weight, compact_plan)
        if compact_plan is None:
            q, k, v, record, scale = _mla_proj.project_mla(query, key, positions, inv_freq, factor, weights,
                                                           compact=True)
            _compact_mla.append_compact_kv(record, scale, pages, scales, metadata)
            return _compact_mla.compact_prefill(q, k, v, pages, scales, metadata, history_lengths, query_lengths,
                                                weights)

        output = None
        for group in compact_plan:
            rows = group.rows
            q, k, v, record, scale = _mla_proj.project_mla(
                query[rows], key[rows], positions[rows], inv_freq, factor, weights, compact=True,
                key_weight=key_weight if group.block_table is not None else None)
            _compact_mla.append_compact_kv(record, scale, pages, scales, group.metadata)
            if group.block_table is None:
                chunk = _compact_mla.compact_prefill(q, k, v, pages, scales, group.metadata, group.history,
                                                    group.lengths, weights, group.expansion)
            else:
                chunk = _compact_mla.compact_append(q, pages, scales, group, content_key_weight, value_weight,
                                                    weights.k_content_norm)
            if len(compact_plan) == 1:
                return chunk
            if output is None:
                output = chunk.new_empty((len(query), *chunk.shape[1:]))
            output[rows] = chunk
        return output

    def project_output(self, hidden, weight, *, decoding=False):
        from lmdeploy.pytorch.kernels.cuda import packed_linear as _packed_linear
        from lmdeploy.pytorch.kernels.cuda.ncp.dispatch import mla_out_proj_tile_n, use_mla_dense_out_proj
        rows = hidden.size(0)
        if use_mla_dense_out_proj(rows, weight.shape):
            return F.linear(hidden, weight)
        return _packed_linear.packed_linear(hidden, weight, tile_n=mla_out_proj_tile_n(rows, decoding))
