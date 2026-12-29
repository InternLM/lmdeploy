# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA / Hopper backend implementation for Qwen4 QSA attention."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F

from ... import qsa as _qsa_base
from ...qsa import (
    QSAAttentionBuildSpec,
    QSAAttentionImpl,
    Qwen4AttentionMetadata,
    unpack_qsa_block_caches,
)
from ..step_metadata import CudaAttentionMetaBuilder, register_step_metadata_impl


@dataclass(frozen=True)
class Qwen4AttentionMetaBuilder(CudaAttentionMetaBuilder[Qwen4AttentionMetadata, Qwen4AttentionMetadata | None]):
    """Build QSA metadata once per worker step."""

    ratio: int
    budget: int
    max_position_embeddings: int | None = None

    @property
    def key(self):
        """Group layers with the same index compression ratio for shared step
        preparation."""
        return type(self), self.ratio, self.budget, self.max_position_embeddings

    def build(self, step_context, sequence_metadata):
        """Prepare request-relative QSA indices once for this step."""
        if step_context.is_dummy:
            return None
        cache_config = step_context.cache_config
        if cache_config.window_size > 0 or step_context.kv_quant_policy:
            raise ValueError('Qwen4 QSA requires the full block table and quant_policy=0.')
        return Qwen4AttentionMetadata.build(
            sequence_metadata,
            step_context.input_ids.numel(),
            cache_config.kernel_block_size,
            self.ratio,
            step_context.max_q_seqlen,
            step_context.is_decoding,
        )

    def apply_legacy_metadata(self, attn_metadata, metadata):
        """Leave QSA coordinates in the step plan's typed metadata tuple."""
        pass

    def make_cudagraph_buffer(self, graph_meta, input_buffers, step_context):
        """Allocate fixed-address QSA metadata for single-token decode.

        Positions and physical slots are int32 vectors of length ``max_batchs``. Competitive buckets also
        allocate a visible-group count per request and FP32 scratch of shape ``[max_batchs, score_width]`` shared
        by the QSA layers in stream order.
        """
        long_upper = _qsa_base.qsa_long_decode_upper(step_context.cache_config, self.max_position_embeddings)
        geometry = _qsa_base.qsa_decode_graph_geometry(
            step_context.max_kv_seqlen,
            step_context.cache_config,
            self.ratio,
            self.budget,
            long_upper=long_upper,
        )
        if geometry is None or not graph_meta.is_decoding or graph_meta.decode_query_len != 1:
            raise ValueError('Qwen4 QSA graph metadata requires a supported decode geometry.')
        shape = (graph_meta.max_batchs, )
        positions = torch.empty(shape, dtype=torch.int32, device=graph_meta.device)
        slots = torch.empty_like(positions)
        requests = torch.arange(graph_meta.max_batchs, dtype=torch.int32, device=graph_meta.device)
        if not geometry.fits_workspace(graph_meta.max_batchs, self.budget // self.ratio):
            raise ValueError('Qwen4 decode graph exceeds the QSA workspace budget.')
        visible_groups, scores = None, None
        if geometry.score_width:
            visible_groups = torch.empty_like(positions)
            # QSA layers run in stream order and each writes its own visible
            # prefix before selection. They can share this graph-owned buffer.
            scores = torch.empty((*shape, geometry.score_width), dtype=torch.float32, device=graph_meta.device)
        return Qwen4AttentionMetadata(
            input_buffers['block_offsets'],
            input_buffers['cu_seqlens_q'],
            requests,
            positions,
            visible_groups,
            slots,
            1,
            geometry.kv_capacity,
            True,
            geometry,
            scores,
        )

    def fill_cudagraph_buffer(self, graph_meta, input_buffers, step_context, buffer):
        """Refresh positions and physical cache slots in the captured buffers.

        Live coordinates come from the staged KV lengths and block table. Dummy rows use position and slot
        ``-1`` so cache writers skip them. Competitive buffers also set the dummy visible-group count to zero.
        """
        if step_context.is_dummy:
            # A zero-length FlashInfer row has no valid logical indices.
            # The two QSA cache writers also skip this invalid slot.
            buffer.positions.fill_(-1)
            buffer.slots.fill_(-1)
            if buffer.visible_groups is not None:
                buffer.visible_groups.zero_()
        else:
            from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import fill_qsa_decode_coordinates

            fill_qsa_decode_coordinates(
                buffer.block_table,
                input_buffers['kv_seqlens'],
                buffer.positions,
                buffer.slots,
                graph_meta.block_size,
                buffer.visible_groups,
                self.ratio,
                real_batch=step_context.q_seqlens.numel(),
            )
        return buffer


@cache
def _get_flashinfer_qsa(device: torch.device):
    """Resolve the Hopper sparse paged reader used for packed NVFP4 keys and
    values."""
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (9, 0):
        raise NotImplementedError('Qwen4 QSA currently requires an NVIDIA SM90 GPU.')
    try:
        from flashinfer.sparse import qsa_sparse_paged_attention
    except ImportError as exc:
        raise ImportError("Install 'lmdeploy[flashinfer-qsa]' for Qwen4 QSA on SM90.") from exc
    return qsa_sparse_paged_attention


@cache
def _qsa_single_split_min_rows(device: torch.device, num_kv_heads: int) -> int | None:
    """Return the minimum rows for one NVFP4 split in the audited reader."""
    if device.type != 'cuda' or _qsa_base.qsa_graph_tile_size() is None:
        return None
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    return sm_count // num_kv_heads + 1


def _coalesced_reader_rows(rows: int, old_rows: int, min_single_split: int | None) -> int:
    """Join one-split tiles while preserving a short multi-split tail."""
    if min_single_split is None or old_rows < min_single_split or rows <= old_rows:
        return old_rows
    tail = rows % old_rows
    return rows - tail if 0 < tail < min_single_split else rows


class CudaQSAAttentionImpl(QSAAttentionImpl):
    """CUDA / SM90 QSA implementation with non-aliasing packed weight cache."""

    def __init__(self, spec: QSAAttentionBuildSpec):
        super().__init__(spec)
        if (self.head_dim != 256 or self.num_kv_heads <= 0 or self.num_heads <= 0
                or self.num_heads % self.num_kv_heads or self.num_heads // self.num_kv_heads > 16):
            raise NotImplementedError('Unsupported Qwen4 QSA attention head geometry.')
        index_geometry = (
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_compress_ratio,
            self.indexer_budget,
        )
        if index_geometry != (4, 1, 128, 4, 2048):
            raise NotImplementedError(f'Unsupported Qwen4 QSA indexer geometry {index_geometry}.')
        if self.rotary_dim != 64:
            raise NotImplementedError('Qwen4 QSA requires a 64-dimensional rotary subspace.')
        if spec.device is not None and torch.device(spec.device).type == 'cuda':
            _get_flashinfer_qsa(torch.device(spec.device))

        self._supports_fused_prepare = (
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
        ) == (16, 2, 256, 64, 4, 1, 128)
        self._qkv_idx_weight: torch.Tensor | None = None
        self._qkv_idx_key: tuple | None = None

    def register_step_metadata(self, owner_module) -> None:
        """Register the owning attention module with CUDA step-metadata
        collection."""
        register_step_metadata_impl(owner_module)

    def get_step_metadata_provider(self) -> Qwen4AttentionMetaBuilder:
        """Declare the step metadata shared across the QSA layers."""
        return Qwen4AttentionMetaBuilder(
            self.indexer_compress_ratio,
            self.indexer_budget,
            max_position_embeddings=self.max_position_embeddings,
        )

    def _can_pack_weights(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        idx_qk_weight: torch.Tensor,
    ) -> bool:
        if not self._supports_fused_prepare:
            return False
        weights = (q_weight, k_weight, v_weight, idx_qk_weight)
        if any(w.dtype != torch.bfloat16 or not w.is_cuda or w.device != q_weight.device for w in weights):
            return False
        if torch.cuda.get_device_capability(q_weight.device) != (9, 0):
            return False
        return (
            all(w.ndim == 2 for w in weights)
            and q_weight.size(1) == k_weight.size(1) == v_weight.size(1) == idx_qk_weight.size(1)
            and q_weight.size(0) == 2 * self.num_heads * self.head_dim
            and k_weight.size(0) == self.num_kv_heads * self.head_dim
            and v_weight.size(0) == self.num_kv_heads * self.head_dim
            and idx_qk_weight.size(0) == (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim
        )

    @staticmethod
    def _tensor_version(weight: torch.Tensor) -> int | None:
        return None if weight.is_inference() else weight._version

    @classmethod
    def _packed_key(
        cls,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        idx_qk_weight: torch.Tensor,
    ) -> tuple:
        return (
            q_weight.device,
            q_weight.data_ptr(),
            k_weight.data_ptr(),
            v_weight.data_ptr(),
            idx_qk_weight.data_ptr(),
            q_weight.untyped_storage()._cdata,
            k_weight.untyped_storage()._cdata,
            v_weight.untyped_storage()._cdata,
            idx_qk_weight.untyped_storage()._cdata,
            cls._tensor_version(q_weight),
            cls._tensor_version(k_weight),
            cls._tensor_version(v_weight),
            cls._tensor_version(idx_qk_weight),
        )

    @torch.no_grad()
    def _refresh_packed_qkv_idx(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        idx_qk_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Populate or copy in-place into the internal packed Q/gate/K/V/index-
        QK buffer."""
        q_rows = q_weight.size(0)
        k_rows = k_weight.size(0)
        v_rows = v_weight.size(0)
        total_rows = q_rows + k_rows + v_rows + idx_qk_weight.size(0)
        buf = self._qkv_idx_weight
        if (buf is not None and buf.device == q_weight.device
                and buf.dtype == q_weight.dtype and buf.shape == (total_rows, q_weight.size(1))):
            buf[:q_rows].copy_(q_weight)
            buf[q_rows:q_rows + k_rows].copy_(k_weight)
            buf[q_rows + k_rows:q_rows + k_rows + v_rows].copy_(v_weight)
            buf[q_rows + k_rows + v_rows:].copy_(idx_qk_weight)
        else:
            buf = torch.cat((q_weight, k_weight, v_weight, idx_qk_weight), dim=0).contiguous()
            self._qkv_idx_weight = buf
        self._qkv_idx_key = self._packed_key(q_weight, k_weight, v_weight, idx_qk_weight)
        return buf

    @torch.no_grad()
    def update_weights(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        idx_qk_weight: torch.Tensor,
    ) -> None:
        """Build or refresh the internal non-aliasing packed Q/gate/K/V/index-
        QK buffer."""
        if not self._can_pack_weights(q_weight, k_weight, v_weight, idx_qk_weight):
            self._qkv_idx_weight = None
            self._qkv_idx_key = None
            return
        self._refresh_packed_qkv_idx(q_weight, k_weight, v_weight, idx_qk_weight)

    def _get_packed_qkv_idx(self, q_proj, k_proj, v_proj, indexer_qk_proj) -> torch.Tensor | None:
        projs = (q_proj, k_proj, v_proj, indexer_qk_proj)
        if any(getattr(m, 'bias', None) is not None or getattr(m, 'lora_adapters', None) for m in projs):
            return None
        q_w, k_w, v_w, idx_w = q_proj.weight, k_proj.weight, v_proj.weight, indexer_qk_proj.weight
        if not self._can_pack_weights(q_w, k_w, v_w, idx_w):
            return None
        key = self._packed_key(q_w, k_w, v_w, idx_w)
        if self._qkv_idx_weight is not None and self._qkv_idx_key == key:
            return self._qkv_idx_weight
        if torch.cuda.is_current_stream_capturing():
            return None
        return self._refresh_packed_qkv_idx(q_w, k_w, v_w, idx_w)

    def release_graph_resources(self) -> None:
        """Drop transient QSA CUDA scratch buffers while keeping packed
        weights."""
        from lmdeploy.pytorch.kernels.cuda import qwen4_fast_topk, qwen4_nvfp4_reader

        qwen4_fast_topk.clear_qsa_scratch()
        qwen4_nvfp4_reader.clear_qsa_scratch()

    def release_resources(self) -> None:
        """Drop packed weight buffers and shared QSA CUDA scratch buffers."""
        self._qkv_idx_weight = None
        self._qkv_idx_key = None
        self.release_graph_resources()

    def _attend(self, kernel, query, gate, key_cache, value_cache, index_query, index_cache, metadata):
        """Select causal logical tokens and run the Hopper sparse reader in
        bounded chunks."""
        if query.size(0) == 0:
            return torch.empty_like(query)

        from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import expand_qsa_selection, score_qsa_index

        ratio, topk = self.indexer_compress_ratio, self.block_topk
        geometry = metadata.graph_geometry
        if geometry is None:
            max_groups = metadata.max_kv_len // ratio if index_query is not None else 0
            width = min(metadata.max_kv_len, topk * ratio + ratio - 1)
        else:
            max_groups, width = geometry.score_width, geometry.reader_width
        # The reader manages its own split-KV scratch. Bound the selector temporaries here.
        row_bytes = _qsa_base._workspace_row_bytes(width, max_groups, topk)
        score_budget = _qsa_base._score_workspace_bytes()
        chunk_rows = score_budget // row_bytes
        if chunk_rows == 0:
            raise ValueError(
                f'Qwen4 QSA needs {row_bytes} workspace bytes for one query row. '
                'Increase LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB.'
            )
        reader_rows = min(chunk_rows, max(1, _qsa_base._QSA_READER_TILE_BYTES // row_bytes))
        prefill_scores = None
        if index_query is not None and not metadata.is_decoding:
            # Growing contexts otherwise leave hundreds of different large score
            # allocations in the CUDA caching allocator. Reuse a flat allocation
            # across chunks; power-of-two sizes can also be recycled across steps.
            rows = min(chunk_rows, query.size(0))
            available = score_budget // 4 - rows * (width + 1 + topk)
            elements = 1 << (rows * max_groups - 1).bit_length()
            if elements > available:
                # At least one complete reader tile must fit or the score
                # partition would change FlashInfer's softmax reduction.
                elements = max(min(rows, reader_rows) * max_groups, elements // 2)
                # Reuse one near-budget bucket for very wide score matrices.
                # Score boundaries still align to the original reader tiles.
                wide_bucket = (score_budget // 64) * 15
                if max_groups >= 131072 and wide_bucket <= available:
                    elements = max(elements, wide_bucket)
            chunk_rows = min(chunk_rows, elements // max_groups)
            prefill_scores = torch.empty(elements, device=query.device, dtype=torch.float32)

        # FlashInfer selects the softmax split from the number of query rows.
        # Preserve the SM90 reader tiling when batching more index queries.
        chunk_rows = max(1, chunk_rows // reader_rows) * reader_rows
        data_dim = self.head_dim // 2
        key_data, key_scales = key_cache.split((data_dim, self.head_dim // 16), dim=-1)
        val_data, val_scales = value_cache.split((data_dim, self.head_dim // 16), dim=-1)
        key_scales = key_scales.view(torch.float8_e4m3fn)
        val_scales = val_scales.view(torch.float8_e4m3fn)
        output = torch.empty_like(query)
        single_split_min_rows = None
        if prefill_scores is not None and query.size(0) > reader_rows:
            single_split_min_rows = _qsa_single_split_min_rows(query.device, key_cache.size(2))
        for start in range(0, query.size(0), chunk_rows):
            end = min(start + chunk_rows, query.size(0))
            groups = None
            fused_indices = None
            use_pair_prefill = False
            use_direct_decode = False
            if not metadata.is_decoding and end - start >= 256 and max_groups < 131072:
                from lmdeploy.pytorch.kernels.cuda.qwen4_nvfp4_reader import (
                    read_qwen4_nvfp4_pair_prefill,
                    read_qwen4_nvfp4_pair_prefill_supported,
                )

                use_pair_prefill = read_qwen4_nvfp4_pair_prefill_supported(
                    query[start:end],
                    key_cache,
                    value_cache,
                    gate[start:end],
                    output[start:end],
                    metadata.block_table,
                    metadata.token_to_request[start:end],
                    topk,
                    ratio,
                )
            elif metadata.is_decoding:
                from lmdeploy.pytorch.kernels.cuda.qwen4_nvfp4_reader import (
                    read_qwen4_nvfp4_decode_direct,
                    read_qwen4_nvfp4_direct_supported,
                )

                use_direct_decode = read_qwen4_nvfp4_direct_supported(
                    query[start:end],
                    key_cache,
                    value_cache,
                    gate[start:end],
                    output[start:end],
                    metadata.block_table,
                    metadata.token_to_request[start:end],
                    topk,
                    ratio,
                )

            merged_reader_rows = _coalesced_reader_rows(end - start, reader_rows, single_split_min_rows)
            if index_query is not None:
                from lmdeploy.pytorch.kernels.cuda.qwen4_fast_topk import (
                    qsa_fast_topk,
                    qsa_fast_topk_and_expand,
                    qsa_fast_topk_supported,
                )
                from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import sparse_index_topk

                score_buffer = metadata.graph_scores
                if prefill_scores is not None:
                    score_buffer = prefill_scores[:(end - start) * max_groups].view(end - start, max_groups)
                scores = score_qsa_index(
                    index_query,
                    index_cache,
                    metadata.block_table,
                    metadata.query_starts,
                    metadata.visible_groups,
                    start,
                    end,
                    metadata.max_query_len,
                    max_groups,
                    topk,
                    score_buffer,
                    fp16_decode=metadata.is_decoding,
                )
                visible = metadata.visible_groups[start:end]
                if (use_pair_prefill or use_direct_decode) and qsa_fast_topk_supported(scores, topk):
                    groups = qsa_fast_topk(scores, visible, topk)
                elif (not use_pair_prefill and not use_direct_decode
                      and qsa_fast_topk_supported(scores, topk) and ratio == 4
                      and ((end - start <= merged_reader_rows)
                           or (end - start) * (width + 1) * 4 <= 64 * 1024 * 1024)):
                    fused_indices = qsa_fast_topk_and_expand(
                        scores, visible, metadata.positions[start:end], topk, ratio, width)
                else:
                    groups = sparse_index_topk(scores, visible, visible, topk, deterministic=True)
                del scores
            if use_pair_prefill:
                read_qwen4_nvfp4_pair_prefill(
                    query[start:end],
                    key_cache,
                    value_cache,
                    metadata.query_starts,
                    metadata.positions[start:end],
                    groups,
                    metadata.block_table,
                    metadata.token_to_request[start:end],
                    gate[start:end],
                    output[start:end],
                    start,
                    end,
                    topk,
                    ratio,
                )
                continue
            if use_direct_decode:
                groups_i32 = None if groups is None else groups.to(torch.int32)
                read_qwen4_nvfp4_decode_direct(
                    query[start:end],
                    key_cache,
                    value_cache,
                    groups_i32,
                    metadata.positions[start:end],
                    metadata.block_table,
                    metadata.token_to_request[start:end],
                    gate[start:end],
                    output[start:end],
                    width,
                    topk,
                    ratio,
                )
                continue
            all_indices = fused_indices
            for offset in range(start, end, merged_reader_rows):
                stop = min(offset + merged_reader_rows, end)
                if all_indices is None:
                    indices = expand_qsa_selection(
                        metadata.positions[offset:stop],
                        None if groups is None else groups[offset - start:stop - start],
                        topk,
                        ratio,
                        width,
                    )
                else:
                    indices = all_indices[offset - start:stop - start]
                kernel(
                    query[offset:stop],
                    key_data,
                    val_data,
                    indices,
                    metadata.block_table,
                    metadata.token_to_request[offset:stop],
                    not metadata.is_decoding,
                    output[offset:stop],
                    1.0,
                    1.0,
                    output_gate=gate[offset:stop],
                    k_sf=key_scales,
                    v_sf=val_scales,
                    backend='default',
                )
                del indices
            del all_indices, fused_indices
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
        metadata: Qwen4AttentionMetadata | None,
        block_caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | Mapping[str, torch.Tensor],
        *,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        indexer_qk_proj,
        indexer_q_norm,
        indexer_k_norm,
        rotary,
        is_dummy: bool = False,
    ) -> torch.Tensor:
        """Project and cache the current tokens, then apply gated sparse
        attention."""
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        if metadata is None and is_dummy:
            zeros = torch.zeros(
                (hidden_states.size(0), self.num_heads * self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            return o_proj(zeros).reshape(shape)
        if metadata is None:
            raise RuntimeError('Qwen4 QSA step metadata was not registered.')

        cos, sin = (x.reshape(-1, self.rotary_dim).contiguous() for x in rotary_pos_emb)
        key_cache, value_cache, index_cache, pending = unpack_qsa_block_caches(block_caches)
        page_size = key_cache.size(1)

        packed = self._get_packed_qkv_idx(q_proj, k_proj, v_proj, indexer_qk_proj)
        if (packed is not None and not torch.is_grad_enabled()
                and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                and packed.device == hidden_states.device
                and q_norm.eps == k_norm.eps
                and torch.cuda.get_device_capability(hidden_states.device) == (9, 0)):
            from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import fused_qsa_prepare, update_qsa_index_cache
            from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear

            kernel = _get_flashinfer_qsa(hidden_states.device)
            proj = small_m_bf16_linear(hidden_states, packed) if hidden_states.size(0) <= 32 else None
            if proj is None:
                proj = F.linear(hidden_states, packed)
            need_idx_q = metadata.max_kv_len // self.indexer_compress_ratio > self.block_topk
            is_single_decode = (
                metadata.is_decoding and metadata.max_query_len == 1
                and self.indexer_compress_ratio == 4 and cos.size(1) == 64
            )
            q, gate, index_query = fused_qsa_prepare(
                proj,
                q_norm.weight,
                k_norm.weight,
                indexer_q_norm.weight,
                cos,
                sin,
                metadata.slots,
                key_cache,
                value_cache,
                q_norm.eps,
                indexer_q_norm.eps,
                need_idx_q,
                idx_k_pending=pending if is_single_decode else None,
                idx_k_cache=index_cache if is_single_decode else None,
                idx_k_norm_w=indexer_k_norm.weight if is_single_decode else None,
                idx_k_eps=indexer_k_norm.eps,
            )
            if not is_single_decode:
                raw_idx_k = proj[:, 9728:]
                update_qsa_index_cache(
                    pending,
                    index_cache,
                    raw_idx_k,
                    (cos, sin),
                    indexer_k_norm.weight,
                    indexer_k_norm.eps,
                    metadata.slots,
                    metadata.token_to_request,
                    metadata.query_starts,
                    page_size,
                    self.indexer_compress_ratio,
                    bf16_index_rope=True,
                    is_decoding=False,
                )
            out = self._attend(kernel, q, gate, key_cache, value_cache, index_query, index_cache, metadata)
            return o_proj(out.flatten(1)).reshape(shape)

        from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import (
            rotate_qsa_index_query,
            store_qsa_nvfp4,
            try_qsa_main_rms_norm,
            update_qsa_index_cache,
        )

        q, gate = q_proj(hidden_states).unflatten(-1, (self.num_heads, 2, self.head_dim)).unbind(dim=2)
        k = k_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
        q_contig = q.contiguous()
        q_normed = try_qsa_main_rms_norm(q_contig, q_norm.weight, q_norm.eps)
        q = q_norm(q_contig) if q_normed is None else q_normed
        k_contig = k.contiguous()
        k_normed = try_qsa_main_rms_norm(k_contig, k_norm.weight, k_norm.eps)
        k = k_norm(k_contig) if k_normed is None else k_normed
        rotary(q[..., :self.rotary_dim], k[..., :self.rotary_dim], cos, sin)
        kernel = _get_flashinfer_qsa(q.device)

        idx_q_raw, raw_idx_k = indexer_qk_proj(hidden_states).split(
            (self.indexer_n_heads * self.indexer_head_dim, self.indexer_head_dim), dim=-1)
        update_qsa_index_cache(
            pending,
            index_cache,
            raw_idx_k,
            (cos, sin),
            indexer_k_norm.weight,
            indexer_k_norm.eps,
            metadata.slots,
            metadata.token_to_request,
            metadata.query_starts,
            page_size,
            self.indexer_compress_ratio,
            bf16_index_rope=True,
            is_decoding=metadata.is_decoding and metadata.max_query_len == 1,
        )
        if metadata.max_kv_len // self.indexer_compress_ratio <= self.block_topk:
            index_query = None
        else:
            idx_q = indexer_q_norm(
                idx_q_raw.unflatten(-1, (self.indexer_n_heads, self.indexer_head_dim)).contiguous())
            if idx_q.is_cuda and idx_q.size(-1) == 128 and cos.size(-1) == 64:
                index_query = rotate_qsa_index_query(idx_q, (cos, sin))
            else:
                rotary.forward_single(idx_q[..., :cos.size(-1)], cos, sin)
                index_query = idx_q.to(torch.float8_e4m3fn)

        store_qsa_nvfp4(key_cache, metadata.slots, k)
        store_qsa_nvfp4(value_cache, metadata.slots, v)
        out = self._attend(kernel, q, gate.contiguous(), key_cache, value_cache, index_query, index_cache, metadata)
        return o_proj(out.flatten(1)).reshape(shape)


__all__ = [
    'CudaQSAAttentionImpl',
    'Qwen4AttentionMetaBuilder',
    'Qwen4AttentionMetadata',
    '_coalesced_reader_rows',
    '_get_flashinfer_qsa',
    '_qsa_single_split_min_rows',
]
