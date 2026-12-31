# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lmdeploy.pytorch.consts import V4_INDEX_SCALE_BYTES

from .base import BuildSpec

if TYPE_CHECKING:
    from ..engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequest


@dataclass
class V4CompressorMetadata:
    """DeepSeek V4 compressor metadata."""

    cu_q_seqlens: torch.Tensor
    kv_seqlens: torch.Tensor
    block_offsets: torch.Tensor
    block_size: int
    max_q_seqlen: int


class V4CompressorImpl(ABC):

    @abstractmethod
    def get_block_cache_requests(self, geometry: 'BlockCacheGeometry') -> tuple['BlockCacheRequest', ...]:
        """Describe block caches required by this compressor implementation."""
        raise NotImplementedError

    @abstractmethod
    def score_and_fill_state(
        self,
        kv: torch.Tensor,
        score: torch.Tensor,
        ape: torch.Tensor,
        kv_state: torch.Tensor,
        score_state: torch.Tensor,
        state_ids: torch.Tensor,
        meta: V4CompressorMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def write_compressed_kv(
        self,
        compressed_kv: torch.Tensor,
        block_caches: Mapping[str, torch.Tensor],
        meta: V4CompressorMetadata,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def rotate_activation(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass(frozen=True)
class V4CompressorBuildSpec(BuildSpec[V4CompressorImpl]):
    """Immutable requirements for constructing a DeepSeek-V4 compressor."""

    compress_ratio: int
    overlap: bool
    head_dim: int
    is_indexer: bool = False


class V41CompressorImpl(ABC):
    """Ratio-2 pooling and paged KV writes."""

    @abstractmethod
    def compress_r2(self, kv, score, state, state_ids, meta, out_dtype=torch.bfloat16, *, rollback_capture=None):
        raise NotImplementedError

    @abstractmethod
    def save_c2_internal_state(self, kv, score, state, dst_slots, save_offsets, cu_q_seqlens, start_pos):
        raise NotImplementedError

    @abstractmethod
    def fill_compressed_kv(self, compressed_kv, kv_cache, cu_q_seqlens, kv_seqlens, block_offsets,
                           compress_ratio, block_size, max_seqlen_q, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def get_packed_index_cache_views(self, index_cache, head_dim):
        raise NotImplementedError


@dataclass(frozen=True)
class V41CompressorBuildSpec(BuildSpec[V41CompressorImpl]):
    compress_ratio: int
    head_dim: int


def _get_v4_packed_index_cache_views(index_cache: torch.Tensor,
                                     head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP8 value and FP32 scale views of a packed V4 index cache."""
    if index_cache.dtype != torch.uint8:
        raise TypeError(f'Packed V4 index cache must be uint8, got {index_cache.dtype}.')
    if index_cache.dim() != 4 or index_cache.size(2) != 1:
        raise ValueError('Packed V4 index cache must have shape [num_blocks, entries, 1, head_dim + 4].')
    if index_cache.size(-1) != head_dim + V4_INDEX_SCALE_BYTES:
        raise ValueError(f'Packed V4 index cache last dim must be {head_dim + V4_INDEX_SCALE_BYTES}, '
                         f'got {index_cache.size(-1)}.')

    num_blocks = index_cache.size(0)
    entries_per_block = index_cache.size(1)
    flat = index_cache.view(num_blocks, -1)
    value_bytes = entries_per_block * head_dim
    scale_bytes = entries_per_block * V4_INDEX_SCALE_BYTES
    values = flat[:, :value_bytes].view(torch.float8_e4m3fn).view(
        num_blocks, entries_per_block, head_dim)
    scales = flat[:, value_bytes:value_bytes + scale_bytes].view(torch.float32).view(
        num_blocks, entries_per_block, 1)
    return values, scales
