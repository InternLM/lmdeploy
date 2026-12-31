# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend interfaces, metadata, and decode graph geometry for Qwen4 QSA."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheRequest, BlockCacheRequestContext
from lmdeploy.utils import get_logger

from .base import BuildSpec

logger = get_logger('lmdeploy')

QSA_K_CACHE = 'qwen4_qsa_k'
QSA_V_CACHE = 'qwen4_qsa_v'
QSA_INDEX_CACHE = 'qwen4_qsa_index'
QSA_PENDING_CACHE = 'qwen4_qsa_pending'
QSA_CACHE_NAMES = (QSA_K_CACHE, QSA_V_CACHE, QSA_INDEX_CACHE, QSA_PENDING_CACHE)

_COMPETITIVE_KV_BUCKETS = (4096, 8192, 12288, 16384, 20480)
_LONG_KV_BUCKETS = (65536, 131072, 196608, 262144)
_QSA_READER_TILE_BYTES = 32 * 1024**2


@cache
def qsa_graph_tile_size() -> int | None:
    """Use the NVFP4 split geometry supported by FlashInfer >= 0.7.6."""
    from packaging.version import Version

    try:
        import flashinfer
        from flashinfer.sparse import qsa_sparse_paged_attention  # noqa: F401
    except ImportError:
        return None
    if Version(flashinfer.__version__) < Version('0.7.6'):
        logger.warning(
            'Qwen4 decode CUDA graphs require FlashInfer >= 0.7.6 for NVFP4 split geometry. '
            'Using eager attention with FlashInfer %s.',
            flashinfer.__version__,
        )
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


def _score_workspace_bytes() -> int:
    """Use the sparse score memory budget reserved by the cache planner."""
    return _envs.dsa_indexer_max_logits_mb * (1 << 20)


def _workspace_row_bytes(width: int, score_width: int, topk: int) -> int:
    """Account for int32 logical indices, FP32 scores and selected groups."""
    return 4 * (width + 1 + (score_width + topk if score_width else 0))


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
    """Return the upper KV bound for long-KV decode CUDA graphs when
    enabled."""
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


def qsa_decode_graph_geometry(
    max_kv_len: int | None,
    cache_config,
    ratio: int,
    budget: int,
    *,
    long_upper: int | None = None,
) -> Qwen4DecodeGraphGeometry | None:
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
        return cls(
            block_table,
            query_starts,
            requests,
            positions,
            (positions + 1) // ratio,
            slots,
            max_query_len,
            max_kv_len,
            is_decoding,
        )


@dataclass(frozen=True)
class DefaultQSAAttentionMetaBuilder:
    """Device-agnostic QSA step metadata builder."""

    ratio: int
    budget: int
    max_position_embeddings: int | None = None

    @property
    def key(self):
        """Group layers with the same index compression ratio for shared step
        preparation."""
        return type(self), self.ratio, self.budget, self.max_position_embeddings

    def build(self, step_context, sequence_metadata=None):
        """Prepare request-relative QSA indices once for this step."""
        if step_context.is_dummy:
            return None
        cache_config = step_context.cache_config
        if cache_config.window_size > 0 or step_context.kv_quant_policy:
            raise ValueError('Qwen4 QSA requires the full block table and quant_policy=0.')
        if sequence_metadata is None:
            q_seqlens = step_context.q_seqlens
            cu_seqlens_q = F.pad(torch.cumsum(q_seqlens, dim=0, dtype=torch.int32), (1, 0))
            sequence_metadata = SimpleNamespace(
                block_offsets=step_context.block_offsets,
                cu_seqlens_q=cu_seqlens_q,
                q_seqlens=q_seqlens,
                kv_seqlens=step_context.kv_seqlens,
                max_kv_seqlen=step_context.max_kv_seqlen,
            )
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


def unpack_qsa_block_caches(
    block_caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack the four QSA cache tensors from a tuple or named mapping."""
    if isinstance(block_caches, Mapping):
        return tuple(block_caches[name] for name in QSA_CACHE_NAMES)
    key_cache, value_cache, index_cache, pending = block_caches
    return key_cache, value_cache, index_cache, pending


class QSAAttentionImpl(ABC):
    """Backend interface for Qwen4 QSA sparse paged attention."""

    def __init__(self, spec: 'QSAAttentionBuildSpec'):
        self.spec = spec
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.rotary_dim = spec.rotary_dim
        self.indexer_n_heads = spec.indexer_n_heads
        self.indexer_kv_heads = spec.indexer_kv_heads
        self.indexer_head_dim = spec.indexer_head_dim
        self.indexer_compress_ratio = spec.indexer_compress_ratio
        self.indexer_budget = spec.indexer_budget
        self.block_topk = spec.indexer_budget // spec.indexer_compress_ratio
        self.rms_norm_eps = spec.rms_norm_eps
        self.max_position_embeddings = spec.max_position_embeddings
        self.device = spec.device

    def register_step_metadata(self, owner_module) -> None:
        """Register step metadata ownership if required by this backend."""
        pass

    def get_step_metadata_provider(self) -> Any:
        """Return the step metadata builder for this backend."""
        return DefaultQSAAttentionMetaBuilder(
            self.indexer_compress_ratio,
            self.indexer_budget,
            max_position_embeddings=self.max_position_embeddings,
        )

    def get_block_cache_requests(self, context: BlockCacheRequestContext) -> tuple[BlockCacheRequest, ...]:
        """Describe the packed K/V, completed index groups and unfinished-group
        storage."""
        block_size = context.geometry.kernel_block_size
        ratio = self.indexer_compress_ratio
        if block_size != context.geometry.logical_block_size or block_size % ratio:
            raise ValueError('Qwen4 QSA requires matching logical/kernel block sizes divisible by the index ratio.')
        packed_dim = self.head_dim // 2 + self.head_dim // 16
        kv_shape = (block_size, self.num_kv_heads, packed_dim)
        groups_per_page = block_size // ratio
        pending_dim = (ratio - 1) * self.indexer_head_dim + self.rotary_dim
        return (
            BlockCacheRequest(QSA_K_CACHE, kv_shape, torch.uint8, per_row_contiguous=True),
            BlockCacheRequest(QSA_V_CACHE, kv_shape, torch.uint8, per_row_contiguous=True),
            BlockCacheRequest(QSA_INDEX_CACHE, (groups_per_page, self.indexer_head_dim), torch.float8_e4m3fn,
                              per_row_contiguous=True),
            BlockCacheRequest(QSA_PENDING_CACHE, (1, pending_dim), torch.bfloat16,
                              per_row_contiguous=True),
        )

    def update_weights(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        idx_qk_weight: torch.Tensor,
    ) -> None:
        """Refresh optional backend-side packed weight buffers after
        loading."""
        pass

    def release_graph_resources(self) -> None:
        """Release transient graph/scratch buffers while keeping packed
        weights."""
        pass

    def release_resources(self) -> None:
        """Release optional backend-owned scratch and packed buffers."""
        pass

    @abstractmethod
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
        """Project, cache, select, and compute gated sparse attention."""
        raise NotImplementedError


@dataclass(frozen=True)
class QSAAttentionBuildSpec(BuildSpec[QSAAttentionImpl]):
    """Immutable build specification for Qwen4 QSA attention operators."""

    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    indexer_budget: int
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int | None = None
    device: torch.device | None = None
