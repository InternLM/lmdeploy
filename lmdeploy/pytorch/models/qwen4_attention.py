# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text sparse attention with operator-owned paged NVFP4 K/V.

The projection and indexer semantics follow the Apache-2.0 Qwen4 implementations in vLLM (qwen4_exp/nvidia) and SGLang
(layers/attention/qsa).
"""

from dataclasses import dataclass
from functools import cache

import torch
from torch import nn

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends.cuda.step_metadata import CudaAttentionMetaBuilder, register_step_metadata_impl
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest, BlockCacheRequestContext
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.pytorch.nn import ApplyRotaryEmb, RMSNorm
from lmdeploy.pytorch.nn.rotary_embedding import get_rope_parameters
from lmdeploy.utils import get_logger

from .qwen4_hc import _has_no_global_hooks, _is_unhooked_module

logger = get_logger('lmdeploy')
_K_CACHE = 'qwen4_qsa_k'
_V_CACHE = 'qwen4_qsa_v'
_INDEX_CACHE = 'qwen4_qsa_index'
_PENDING_CACHE = 'qwen4_qsa_pending'
_CACHE_NAMES = (_K_CACHE, _V_CACHE, _INDEX_CACHE, _PENDING_CACHE)
_COMPETITIVE_KV_BUCKETS = (4096, 8192, 12288, 16384, 20480)
_LONG_KV_BUCKETS = (65536, 131072, 196608, 262144)
_QSA_READER_TILE_BYTES = 32 * 1024**2


@cache
def qsa_graph_tile_size() -> int | None:
    """Use the NVFP4 split geometry verified for the SM90 reader."""
    import flashinfer

    if flashinfer.__version__ != '0.7.6':
        logger.warning('Qwen4 decode CUDA graphs require FlashInfer 0.7.6 for matching NVFP4 split geometry. '
                       'Using eager attention with FlashInfer %s.', flashinfer.__version__)
        return None
    return 64


def qsa_decode_graph_width(max_kv_len: int, ratio: int, budget: int) -> int | None:
    """Find a graph width with the same reader tile count as eager decode."""
    max_unscored_len = budget + ratio - 1
    if not 0 < max_kv_len <= max_unscored_len:
        return None
    tile_size = qsa_graph_tile_size()
    if tile_size is None:
        return None
    return min(((max_kv_len + tile_size - 1) // tile_size) * tile_size, max_unscored_len)


@dataclass(frozen=True)
class Qwen4DecodeGraphGeometry:
    """Fixed capacity and independent reader and FP8 score widths."""

    kv_capacity: int
    reader_width: int
    score_width: int = 0

    @property
    def key(self) -> tuple[int, ...]:
        """With exact batch size, the reader width fixes the SM90 split
        shape."""
        if self.score_width:
            return self.reader_width, self.score_width
        return (self.reader_width, )

    def fits_workspace(self, batch_size: int, topk: int) -> bool:
        """Keep the same number of rows in each split-KV launch as eager."""
        row_bytes = _workspace_row_bytes(self.reader_width, self.score_width, topk)
        return batch_size * row_bytes <= min(_QSA_READER_TILE_BYTES, _score_workspace_bytes())


def qsa_graph_warmup_lengths(ratio: int, budget: int) -> tuple[int, ...]:
    """Keep the original two competitive warmup buckets for BS1/2."""
    return budget + ratio, _COMPETITIVE_KV_BUCKETS[0] + 1


def qsa_long_decode_upper(cache_config, max_position_embeddings: int | None = None) -> int | None:
    """Return the upper KV bound for long-KV decode CUDA graphs when enabled."""
    session_len = getattr(cache_config, 'max_session_len', None)
    if session_len is not None:
        upper = min(session_len, _LONG_KV_BUCKETS[-1])
    elif max_position_embeddings is not None and max_position_embeddings > _COMPETITIVE_KV_BUCKETS[-1]:
        upper = min(max_position_embeddings, _LONG_KV_BUCKETS[-1])
    else:
        return None
    return upper if upper > _COMPETITIVE_KV_BUCKETS[-1] else None


def qsa_decode_kv_buckets(capacity: int, long_upper: int | None = None) -> tuple[int, ...]:
    """Return active competitive and optional long-KV decode graph buckets."""
    if long_upper is None or long_upper <= _COMPETITIVE_KV_BUCKETS[-1]:
        return _COMPETITIVE_KV_BUCKETS
    cap_upper = min(long_upper, capacity)
    if cap_upper <= _COMPETITIVE_KV_BUCKETS[-1]:
        return _COMPETITIVE_KV_BUCKETS
    long_buckets = [bucket for bucket in _LONG_KV_BUCKETS if bucket < cap_upper]
    long_buckets.append(cap_upper)
    return (*_COMPETITIVE_KV_BUCKETS, *long_buckets)


def qsa_decode_graph_geometry(max_kv_len: int | None, cache_config, ratio: int,
                              budget: int, *, long_upper: int | None = None) -> Qwen4DecodeGraphGeometry | None:
    """Cover the complete live context with a bounded graph allocation."""
    pages = cache_config.num_gpu_blocks - cache_config.num_reserved_gpu_blocks
    capacity = pages * cache_config.kernel_block_size
    if max_kv_len is None or not 0 < max_kv_len <= capacity:
        return None
    reader_width = budget + ratio - 1
    if max_kv_len <= reader_width:
        width = qsa_decode_graph_width(max_kv_len, ratio, budget)
        return None if width is None else Qwen4DecodeGraphGeometry(min(width, capacity), width)
    if long_upper is None:
        long_upper = qsa_long_decode_upper(cache_config)
    if qsa_graph_tile_size() is not None:
        for upper in qsa_decode_kv_buckets(capacity, long_upper):
            if max_kv_len <= upper:
                bound = min(upper, capacity)
                # Eager uses the saturated reader width throughout this range.
                # Only the score grid and logical block table need more columns.
                return Qwen4DecodeGraphGeometry(bound, reader_width, bound // ratio)
    return None


def _score_workspace_bytes() -> int:
    """Use the sparse score memory budget reserved by the cache planner."""
    return _envs.dsa_indexer_max_logits_mb * (1 << 20)


def _workspace_row_bytes(width: int, score_width: int, topk: int) -> int:
    """Account for int32 logical indices, FP32 scores and selected groups."""
    return 4 * (width + 1 + (score_width + topk if score_width else 0))


@dataclass(frozen=True)
class Qwen4AttentionMetadata:
    """Attention coordinates shared by all QSA layers in one forward."""

    block_table: torch.Tensor
    query_starts: torch.Tensor
    token_to_request: torch.Tensor
    positions: torch.Tensor
    visible_groups: torch.Tensor | None
    slots: torch.Tensor
    max_query_len: int
    max_kv_len: int
    is_decoding: bool
    graph_geometry: Qwen4DecodeGraphGeometry | None = None
    graph_scores: torch.Tensor | None = None

    @classmethod
    def build(cls, sequence, num_tokens: int, page_size: int, ratio: int, max_query_len: int, is_decoding: bool):
        """Map each packed token to its request, logical position and physical
        cache slot."""
        block_table = sequence.block_offsets.to(dtype=torch.int32).contiguous()
        query_starts = sequence.cu_seqlens_q.to(dtype=torch.int32).contiguous()
        max_kv_len = sequence.max_kv_seqlen
        if not 0 < max_kv_len <= block_table.size(1) * page_size:
            raise ValueError('Qwen4 QSA requires a block table covering the full KV length.')

        rows = torch.arange(num_tokens, device=block_table.device, dtype=torch.int32)
        requests = torch.searchsorted(query_starts[1:], rows, right=True, out_int32=True)
        history = (sequence.kv_seqlens - sequence.q_seqlens).to(torch.int32)
        positions = history[requests] + rows - query_starts[requests]
        pages = block_table[requests, positions // page_size]
        slots = pages * page_size + positions % page_size
        return cls(block_table, query_starts, requests, positions, (positions + 1) // ratio, slots,
                   max_query_len, max_kv_len, is_decoding)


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
            sequence_metadata, step_context.input_ids.numel(), cache_config.kernel_block_size, self.ratio,
            step_context.max_q_seqlen, step_context.is_decoding,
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
        long_upper = qsa_long_decode_upper(step_context.cache_config, self.max_position_embeddings)
        geometry = qsa_decode_graph_geometry(step_context.max_kv_seqlen, step_context.cache_config,
                                             self.ratio, self.budget, long_upper=long_upper)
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
        return Qwen4AttentionMetadata(input_buffers['block_offsets'], input_buffers['cu_seqlens_q'],
                                      requests, positions, visible_groups, slots, 1, geometry.kv_capacity, True,
                                      geometry, scores)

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

            fill_qsa_decode_coordinates(buffer.block_table, input_buffers['kv_seqlens'], buffer.positions,
                                        buffer.slots, graph_meta.block_size, buffer.visible_groups, self.ratio,
                                        real_batch=step_context.q_seqlens.numel())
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
    if device.type != 'cuda' or qsa_graph_tile_size() is None:
        return None
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    return sm_count // num_kv_heads + 1


def _coalesced_reader_rows(rows: int, old_rows: int, min_single_split: int | None) -> int:
    """Join one-split tiles while preserving a short multi-split tail."""
    if min_single_split is None or old_rows < min_single_split or rows <= old_rows:
        return old_rows
    tail = rows % old_rows
    return rows - tail if 0 < tail < min_single_split else rows


class Qwen4Indexer(nn.Module):
    """Project index queries and form one FP8 index key per completed group."""

    def __init__(self, config, dtype: torch.dtype, device: torch.device | None, *, hopper_reference: bool = False):
        super().__init__()
        self.hopper_reference = hopper_reference
        self.num_heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.ratio = config.indexer_compress_ratio
        self.block_topk = config.indexer_budget // self.ratio
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.num_heads + 1) * self.head_dim,
                                      bias=False, dtype=dtype, device=device)
        self.q_layernorm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device, offset_weight=True)
        self.k_layernorm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device, offset_weight=True)
        self.rotary = ApplyRotaryEmb(enable_fp32_compute=True)

    def forward(self, hidden_states, rotary_pos_emb, metadata, pending, compressed, page_size):
        """Update compressed index keys and project queries when top-k
        selection is needed."""
        from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import rotate_qsa_index_query, update_qsa_index_cache

        query, raw = self.index_qk_proj(hidden_states).split((self.num_heads * self.head_dim, self.head_dim), dim=-1)
        update_qsa_index_cache(pending, compressed, raw, rotary_pos_emb, self.k_layernorm.weight,
                               self.k_layernorm.eps, metadata.slots, metadata.token_to_request,
                               metadata.query_starts, page_size, self.ratio, bf16_index_rope=self.hopper_reference,
                               is_decoding=metadata.is_decoding and metadata.max_query_len == 1)
        if metadata.max_kv_len // self.ratio <= self.block_topk:
            return None
        query = self.q_layernorm(query.unflatten(-1, (self.num_heads, self.head_dim)).contiguous())
        if self.hopper_reference:
            return rotate_qsa_index_query(query, rotary_pos_emb)
        self.rotary.forward_single(query[..., :rotary_pos_emb[0].size(-1)], *rotary_pos_emb)
        return query.to(torch.float8_e4m3fn)


class _QsaMainRMSNorm(RMSNorm):
    """Normalize the main Q/K projections with the Hopper Qwen4 arithmetic."""

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None and x.is_cuda and torch.version.cuda is not None:
            from lmdeploy.pytorch.kernels.cuda.qwen4_qsa_main import try_qsa_main_rms_norm

            out = try_qsa_main_rms_norm(x, self.weight, self.eps)
            if out is not None:
                return out
        return super().forward(x, residual)


class Qwen4Attention(nn.Module):
    """Gated GQA over selected complete groups and the causal open group."""

    def __init__(self, config, dtype: torch.dtype | None = None, device: torch.device | None = None, *,
                 hopper_reference: bool = False):
        super().__init__()
        self.hopper_reference = hopper_reference
        dtype = torch.bfloat16 if dtype is None else dtype
        if dtype != torch.bfloat16:
            raise NotImplementedError('Qwen4 QSA requires BF16 activations.')
        if not getattr(config, 'is_causal', True) or getattr(config, 'attention_bias', False):
            raise NotImplementedError('Qwen4 QSA requires causal, bias-free attention.')
        if getattr(config, 'output_gate_type', 'sigmoid') != 'sigmoid':
            raise NotImplementedError('Qwen4 QSA requires sigmoid output gating.')
        if device is not None and torch.device(device).type == 'cuda':
            _get_flashinfer_qsa(torch.device(device))

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        if (self.head_dim != 256 or self.num_kv_heads <= 0 or self.num_heads <= 0
                or self.num_heads % self.num_kv_heads or self.num_heads // self.num_kv_heads > 16):
            raise NotImplementedError('Unsupported Qwen4 QSA attention head geometry.')
        index_geometry = (config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim,
                          config.indexer_compress_ratio, config.indexer_budget)
        if index_geometry != (4, 1, 128, 4, 2048):
            raise NotImplementedError(f'Unsupported Qwen4 QSA indexer geometry {index_geometry}.')
        rope_params = get_rope_parameters(config) or {}
        rotary_factor = getattr(config, 'partial_rotary_factor', None)
        if rotary_factor is None:
            rotary_factor = rope_params.get('partial_rotary_factor', 1.0)
        self.rotary_dim = int(self.head_dim * rotary_factor)
        if self.rotary_dim != 64:
            raise NotImplementedError('Qwen4 QSA requires a 64-dimensional rotary subspace.')

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, 2 * q_size, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(q_size, config.hidden_size, bias=False, dtype=dtype, device=device)
        norm_kwargs = dict(dtype=dtype, device=device, offset_weight=True)
        self.q_norm = _QsaMainRMSNorm(self.head_dim, config.rms_norm_eps, **norm_kwargs)
        self.k_norm = _QsaMainRMSNorm(self.head_dim, config.rms_norm_eps, **norm_kwargs)
        self.rotary = ApplyRotaryEmb(enable_fp32_compute=True)
        self.indexer = Qwen4Indexer(config, dtype, device, hopper_reference=hopper_reference)
        self.max_position_embeddings = getattr(config, 'max_position_embeddings', None)
        self._cache_rows: dict[str, int] = {}
        self._step_meta_group: int | None = None
        self.register_buffer('_qkv_idx_weight', None, persistent=False)
        register_step_metadata_impl(self)

    def _packed_qkv_idx(self) -> torch.Tensor | None:
        packed = self._qkv_idx_weight
        if packed is None:
            return None
        mods = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        if any(not _is_unhooked_module(m, nn.Linear) or m.bias is not None for m in mods):
            return None
        ws = [m.weight for m in mods]
        if any(w.device != packed.device or w.dtype != torch.bfloat16 or not w.is_contiguous() for w in ws):
            return None
        offset = 0
        for w in ws:
            if w.data_ptr() != packed.data_ptr() + offset:
                return None
            offset += w.numel() * w.element_size()
        return packed if offset == packed.numel() * packed.element_size() else None

    @torch.no_grad()
    def process_weights_after_loading(self):
        """Pack Q/gate, K, V, and indexer QK weights into one contiguous buffer."""
        mods = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        if any(type(m) is not nn.Linear or m.bias is not None for m in mods):
            return
        ws = [m.weight for m in mods]
        if (any(w.dtype != torch.bfloat16 or w.device != ws[0].device or not w.is_cuda for w in ws)
                or self._packed_qkv_idx() is not None):
            return
        if (self.num_heads, self.num_kv_heads, self.head_dim, self.rotary_dim,
                self.indexer.num_heads, self.indexer.head_dim) != (16, 2, 256, 64, 4, 128):
            return
        packed = torch.cat(ws, dim=0).contiguous()
        offset = 0
        for w in ws:
            rows = w.shape[0]
            w.data = packed[offset:offset + rows]
            offset += rows
        self._qkv_idx_weight = packed

    def get_step_metadata_provider(self):
        """Declare the step metadata shared across the QSA layers."""
        return Qwen4AttentionMetaBuilder(self.indexer.ratio, self.indexer.ratio * self.indexer.block_topk,
                                         max_position_embeddings=self.max_position_embeddings)

    def bind_step_meta_group(self, group_id: int):
        """Record this layer's index into the step plan's metadata tuple."""
        self._step_meta_group = group_id

    def get_block_cache_requests(self, context: BlockCacheRequestContext):
        """Describe the packed K/V, completed index groups and unfinished-group
        storage."""
        block_size = context.geometry.kernel_block_size
        ratio = self.indexer.ratio
        if block_size != context.geometry.logical_block_size or block_size % ratio:
            raise ValueError('Qwen4 QSA requires matching logical/kernel block sizes divisible by the index ratio.')
        packed_dim = self.head_dim // 2 + self.head_dim // 16
        kv_shape = (block_size, self.num_kv_heads, packed_dim)
        groups_per_page = block_size // ratio
        pending_dim = (ratio - 1) * self.indexer.head_dim + self.rotary_dim
        return (
            BlockCacheRequest(_K_CACHE, kv_shape, torch.uint8, per_row_contiguous=True),
            BlockCacheRequest(_V_CACHE, kv_shape, torch.uint8, per_row_contiguous=True),
            BlockCacheRequest(_INDEX_CACHE, (groups_per_page, self.indexer.head_dim), torch.float8_e4m3fn,
                              per_row_contiguous=True),
            BlockCacheRequest(_PENDING_CACHE, (1, pending_dim), torch.bfloat16,
                              per_row_contiguous=True),
        )

    def bind_block_cache(self, binding: BlockCacheBinding):
        """Bind this layer to its rows in the shared cache pool."""
        if binding.cache_name not in _CACHE_NAMES:
            raise ValueError(f'Unexpected Qwen4 QSA cache {binding.cache_name!r}.')
        self._cache_rows[binding.cache_name] = binding.consumer_row

    def _get_cache(self, block_caches):
        """Return this layer’s four physical page views."""
        if block_caches is None or len(self._cache_rows) != len(_CACHE_NAMES):
            raise RuntimeError('Qwen4 QSA block caches are not bound.')
        return tuple(block_caches.row(name, self._cache_rows[name]) for name in _CACHE_NAMES)

    def _attend(self, kernel, query, gate, key_cache, value_cache, index_query, index_cache, metadata):
        """Select causal logical tokens and run the Hopper sparse reader in
        bounded chunks."""
        from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import expand_qsa_selection, score_qsa_index

        ratio, topk = self.indexer.ratio, self.indexer.block_topk
        geometry = metadata.graph_geometry
        if geometry is None:
            max_groups = metadata.max_kv_len // ratio if index_query is not None else 0
            width = min(metadata.max_kv_len, topk * ratio + ratio - 1)
        else:
            max_groups, width = geometry.score_width, geometry.reader_width
        # The reader manages its own split-KV scratch. Bound the selector temporaries here.
        row_bytes = _workspace_row_bytes(width, max_groups, topk)
        chunk_rows = _score_workspace_bytes() // row_bytes
        if chunk_rows == 0:
            raise ValueError(f'Qwen4 QSA needs {row_bytes} workspace bytes for one query row. '
                             'Increase LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB.')
        reader_rows = min(chunk_rows, max(1, _QSA_READER_TILE_BYTES // row_bytes))
        prefill_scores = None
        if index_query is not None and not metadata.is_decoding:
            # Growing contexts otherwise leave hundreds of different large score
            # allocations in the CUDA caching allocator. Reuse a flat allocation
            # across chunks; power-of-two sizes can also be recycled across steps.
            rows = min(chunk_rows, query.size(0))
            available = _score_workspace_bytes() // 4 - rows * (width + 1 + topk)
            elements = 1 << (rows * max_groups - 1).bit_length()
            if elements > available:
                # At least one complete reader tile must fit or the score
                # partition would change FlashInfer's softmax reduction.
                elements = max(min(rows, reader_rows) * max_groups, elements // 2)
                # Reuse one near-budget bucket for very wide score matrices.
                # Score boundaries still align to the original reader tiles.
                wide_bucket = (_score_workspace_bytes() // 64) * 15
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
                    query[start:end], key_cache, value_cache, gate[start:end], output[start:end],
                    metadata.block_table, metadata.token_to_request[start:end],
                    topk, ratio)
            elif metadata.is_decoding:
                from lmdeploy.pytorch.kernels.cuda.qwen4_nvfp4_reader import (
                    read_qwen4_nvfp4_decode_direct,
                    read_qwen4_nvfp4_direct_supported,
                )

                use_direct_decode = read_qwen4_nvfp4_direct_supported(
                    query[start:end], key_cache, value_cache, gate[start:end], output[start:end],
                    metadata.block_table, metadata.token_to_request[start:end], topk, ratio)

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
                scores = score_qsa_index(index_query, index_cache, metadata.block_table, metadata.query_starts,
                                         metadata.visible_groups, start, end, metadata.max_query_len, max_groups, topk,
                                         score_buffer, fp16_decode=self.hopper_reference and metadata.is_decoding)
                visible = metadata.visible_groups[start:end]
                # This selector reads only visible columns, and skips scores
                # entirely where every complete group fits in the budget.
                # FlashInfer reduces tiles in index order. Emit logical order
                # and resolve score ties consistently across packed batches.
                use_prefill_vendor = False
                if (prefill_scores is not None and max_groups >= 16384
                        and index_query.dtype == torch.float8_e4m3fn
                        and index_cache.dtype == torch.float8_e4m3fn):
                    from lmdeploy.pytorch.kernels.cuda.qwen4_index_topk import _prefill_topk_vendor_eligible
                    if _prefill_topk_vendor_eligible(scores, topk):
                        from lmdeploy.pytorch.kernels.cuda.qwen4_index_topk import qwen4_finite_prefill_index_topk
                        groups = qwen4_finite_prefill_index_topk(scores, visible, topk)
                        use_prefill_vendor = True
                if not use_prefill_vendor:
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
                    query[start:end], key_cache, value_cache, metadata.query_starts,
                    metadata.positions[start:end], groups, metadata.block_table,
                    metadata.token_to_request[start:end], gate[start:end], output[start:end],
                    start, end, topk, ratio)
                continue
            if use_direct_decode:
                groups_i32 = None if groups is None else groups.to(torch.int32)
                read_qwen4_nvfp4_decode_direct(
                    query[start:end], key_cache, value_cache, groups_i32,
                    metadata.positions[start:end], metadata.block_table,
                    metadata.token_to_request[start:end], gate[start:end], output[start:end],
                    width, topk, ratio)
                continue
            # One split uses the original per-query softmax order independent
            # of batch size. Keep the old grouping for every multi-split row.
            all_indices = fused_indices
            if (all_indices is None and prefill_scores is not None and max_groups >= 131072
                    and end - start > merged_reader_rows):
                # Keep the audited reader splits. The score workspace already
                # accounts for expanded indices for each row in this window.
                all_indices = expand_qsa_selection(metadata.positions[start:end], groups, topk, ratio, width)
            consumed = 0
            if (all_indices is not None and prefill_scores is not None and max_groups >= 131072
                    and merged_reader_rows == reader_rows and end - start > merged_reader_rows):
                from lmdeploy.pytorch.kernels.cuda.qwen4_mixed_nvfp4 import read_qwen4_nvfp4_window

                consumed = read_qwen4_nvfp4_window(
                    query[start:end], key_cache, value_cache, all_indices, metadata.block_table,
                    metadata.token_to_request[start:end], gate[start:end], output[start:end], reader_rows)
            for offset in range(start + consumed, end, merged_reader_rows):
                stop = min(offset + merged_reader_rows, end)
                if all_indices is None:
                    indices = expand_qsa_selection(
                        metadata.positions[offset:stop],
                        None if groups is None else groups[offset - start:stop - start], topk, ratio, width)
                else:
                    indices = all_indices[offset - start:stop - start]
                kernel(query[offset:stop], key_data, val_data, indices, metadata.block_table,
                       metadata.token_to_request[offset:stop], not metadata.is_decoding, output[offset:stop], 1.0, 1.0,
                       output_gate=gate[offset:stop], k_sf=key_scales, v_sf=val_scales, backend='default')
                del indices
            del all_indices, fused_indices
        return output

    def forward(self, hidden_states, rotary_pos_emb, attn_metadata):
        """Project and cache the current tokens, then apply gated sparse
        attention."""
        context = get_step_ctx_manager().current_context()
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        cos, sin = (x.reshape(-1, self.rotary_dim).contiguous() for x in rotary_pos_emb)
        group = self._step_meta_group
        metadata = None if group is None else attn_metadata.kernel_metadata[group]
        if metadata is None and context.is_dummy:
            # Profiling inputs can alias a reserved physical block across
            # requests. They never publish index or K/V rows.
            return self.o_proj(torch.zeros((hidden_states.size(0), self.num_heads * self.head_dim),
                                           dtype=hidden_states.dtype, device=hidden_states.device)).reshape(shape)
        if metadata is None:
            raise RuntimeError('Qwen4 QSA step metadata was not registered.')

        packed = self._packed_qkv_idx()
        if (packed is not None and self.hopper_reference and not torch.is_grad_enabled()
                and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(hidden_states.device) == (9, 0)
                and _has_no_global_hooks()
                and all(_is_unhooked_module(m) for m in (
                    self.q_norm, self.k_norm, self.indexer, self.indexer.q_layernorm))):
            from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import fused_qsa_prepare, update_qsa_index_cache
            from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear

            kernel = _get_flashinfer_qsa(hidden_states.device)
            key_cache, value_cache, index_cache, pending = self._get_cache(context.block_caches)
            page_size = key_cache.size(1)
            proj = small_m_bf16_linear(hidden_states, packed) if hidden_states.size(0) <= 32 else None
            if proj is None:
                proj = torch.nn.functional.linear(hidden_states, packed)
            need_idx_q = metadata.max_kv_len // self.indexer.ratio > self.indexer.block_topk
            is_single_decode = (
                metadata.is_decoding and metadata.max_query_len == 1
                and self.indexer.ratio == 4 and cos.size(1) == 64
                and _is_unhooked_module(self.indexer.k_layernorm)
            )
            q, gate, index_query = fused_qsa_prepare(
                proj, self.q_norm.weight, self.k_norm.weight, self.indexer.q_layernorm.weight,
                cos, sin, metadata.slots, key_cache, value_cache,
                self.q_norm.eps, self.indexer.q_layernorm.eps, need_idx_q,
                idx_k_pending=pending if is_single_decode else None,
                idx_k_cache=index_cache if is_single_decode else None,
                idx_k_norm_w=self.indexer.k_layernorm.weight if is_single_decode else None,
                idx_k_eps=self.indexer.k_layernorm.eps,
            )
            if not is_single_decode:
                raw_idx_k = proj[:, 9728:]
                update_qsa_index_cache(
                    pending, index_cache, raw_idx_k, (cos, sin), self.indexer.k_layernorm.weight,
                    self.indexer.k_layernorm.eps, metadata.slots, metadata.token_to_request,
                    metadata.query_starts, page_size, self.indexer.ratio, bf16_index_rope=True,
                    is_decoding=False,
                )
            out = self._attend(kernel, q, gate, key_cache, value_cache, index_query, index_cache, metadata)
            return self.o_proj(out.flatten(1)).reshape(shape)

        q, gate = self.q_proj(hidden_states).unflatten(-1, (self.num_heads, 2, self.head_dim)).unbind(dim=2)
        k = self.k_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
        q = self.q_norm(q.contiguous())
        k = self.k_norm(k)
        self.rotary(q[..., :self.rotary_dim], k[..., :self.rotary_dim], cos, sin)
        kernel = _get_flashinfer_qsa(q.device)
        key_cache, value_cache, index_cache, pending = self._get_cache(context.block_caches)
        page_size = key_cache.size(1)

        from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import store_qsa_nvfp4

        index_query = self.indexer(hidden_states, (cos, sin), metadata, pending, index_cache, page_size)
        store_qsa_nvfp4(key_cache, metadata.slots, k)
        store_qsa_nvfp4(value_cache, metadata.slots, v)
        out = self._attend(kernel, q, gate.contiguous(), key_cache, value_cache, index_query, index_cache, metadata)
        return self.o_proj(out.flatten(1)).reshape(shape)
