# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .base import BuildSpec


@dataclass
class V4IndexerMetadata:
    """DeepSeek V4 indexer metadata."""

    block_offsets: torch.Tensor
    is_decoding: bool
    cu_q_seqlens: torch.Tensor = None
    kv_seqlens: torch.Tensor = None
    q_seqlens: torch.Tensor = None
    max_kv_seqlen: int = None
    max_q_seqlen: int = None
    block_size: int = None
    num_index: torch.Tensor = None
    num_index_r4: torch.Tensor = None
    num_index_r128: torch.Tensor = None


@dataclass
class V4IndexerOutput:
    """DeepSeek V4 indexer output."""

    indices_in_kvcache: torch.Tensor
    topk_length: torch.Tensor


class V4IndexerImpl(ABC):

    @abstractmethod
    def forward(self,
                query: torch.Tensor,
                weights: torch.Tensor,
                block_caches: Mapping[str, torch.Tensor],
                meta: V4IndexerMetadata) -> V4IndexerOutput:
        raise NotImplementedError


@dataclass(frozen=True)
class V4IndexerBuildSpec(BuildSpec[V4IndexerImpl]):
    """Immutable requirements for constructing a DeepSeek-V4 indexer."""

    index_top_k: int
    compress_ratio: int
    num_heads: int
    head_dim: int


class V41IndexerImpl(ABC):
    """Select logical compressed cache entries, optionally using candidate
    blocks."""

    _tp_shard_allowed: bool | None = None

    @abstractmethod
    def forward(self, q, weights, index_k_cache, meta, candidate_blocks=None, *, pre_sharded=False):
        raise NotImplementedError

    def get_prefill_tp_shard_spec(self, total_tokens, meta, device, candidate_blocks=None):
        return None

    def warmup_prefill(self, device):
        """Prepare optional MQA kernels."""

    def supports_prefill_contig_mqa(self, device) -> bool:
        return False

    def supports_candidate_wgmma_mqa(self, device) -> bool:
        return False


@dataclass(frozen=True)
class V41IndexerBuildSpec(BuildSpec[V41IndexerImpl]):
    index_topk: int
    compress_ratio: int
    num_heads: int
    head_dim: int
    is_candidate_source: bool = False
    uses_candidates: bool = False
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    deterministic: bool = False
