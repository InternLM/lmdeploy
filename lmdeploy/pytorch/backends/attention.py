# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, TypeVar

import torch

from lmdeploy.messages import QuantPolicy

from .base import BuildSpec


@dataclass
class AttentionMetadata:
    """Base Attention metadata."""
    is_decoding: bool
    block_offsets: torch.Tensor
    q_start_loc: torch.Tensor = None
    q_seqlens: torch.Tensor = None
    kv_seqlens: torch.Tensor = None
    fill_seqlens: torch.Tensor = None
    cu_seqlens_q: torch.Tensor = None
    cu_seqlens_k: torch.Tensor = None
    quant_policy: QuantPolicy = QuantPolicy.NONE


@dataclass
class V4AttentionMetadata:
    """DeepSeek V4 attention metadata base class.

    Built once per step from attn_metadata + step_ctx, then passed through all V4 sub-modules (Attention, Compressor,
    Indexer). Backends should subclass this to add their own pre-computed fields and override ``from_step_context``.
    """

    is_decoding: bool
    # [bsz, 1, topk] logical compressed KV indices; CUDA backend converts them to physical paged-cache indices.
    indices_in_kvcache: torch.Tensor = None
    topk_length: torch.Tensor = None              # [bsz] int32
    extra_indices_in_kvcache: torch.Tensor = None  # [bsz, 1, extra_topk] ring-buffer positions
    extra_topk_length: torch.Tensor = None        # [bsz] int32
    # Sequence-length metadata (from attn_metadata, pre-extracted once)
    block_offsets: torch.Tensor = None
    cu_q_seqlens: torch.Tensor = None
    kv_seqlens: torch.Tensor = None
    q_seqlens: torch.Tensor = None
    max_kv_seqlen: int = None
    max_q_seqlen: int = None
    block_size: int = 0
    cu_seqlens_k: torch.Tensor = None
    sum_kv_seqlen: int = None
    start_pos: torch.Tensor = None                      # [bsz] long
    causal: bool = True
    # Multi-row speculative blocks enter through the decode scheduler. Causal
    # target verification may use a packed rectangular-decode executor, while
    # non-causal draft blocks retain sparse prefill. Keep this distinction
    # after ``is_decoding`` is rewritten so graph metadata can use the fixed
    # rectangular token capacity without reading a CUDA scalar.
    is_rectangular_decode: bool = False

    @classmethod
    def from_step_context(cls, attn_metadata, step_ctx, **kwargs) -> 'V4AttentionMetadata':
        """Build V4AttentionMetadata from the scheduler's attn_metadata and
        step_ctx.

        Subclasses can accept additional keyword arguments for backend- specific pre-computation.
        """
        is_decoding = attn_metadata.is_decoding
        cache_config = step_ctx.cache_config
        max_kv_seqlen = (cache_config.block_size * cache_config.num_gpu_blocks
                         if is_decoding else step_ctx.max_kv_seqlen)
        kv_seqlens = attn_metadata.kv_seqlens
        q_seqlens = attn_metadata.q_seqlens

        return cls(
            is_decoding=is_decoding,
            block_offsets=attn_metadata.block_offsets,
            cu_q_seqlens=attn_metadata.cu_seqlens_q,
            kv_seqlens=kv_seqlens,
            q_seqlens=q_seqlens,
            max_kv_seqlen=max_kv_seqlen,
            max_q_seqlen=step_ctx.max_q_seqlen,
            block_size=cache_config.block_size,
            sum_kv_seqlen=step_ctx.sum_kv_seqlen,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            start_pos=(kv_seqlens.to(torch.long) - q_seqlens.to(torch.long)),
            causal=kwargs.get('causal', True),
        )

    def build_indexer_metadata(self):
        """Build backend-aware V4 indexer metadata for this step."""
        from lmdeploy.pytorch.backends.indexer import V4IndexerMetadata

        kv_seqlens = self.kv_seqlens
        return V4IndexerMetadata(
            block_offsets=self.block_offsets,
            is_decoding=self.is_decoding,
            cu_q_seqlens=self.cu_q_seqlens,
            kv_seqlens=kv_seqlens,
            q_seqlens=self.q_seqlens,
            max_kv_seqlen=self.max_kv_seqlen,
            max_q_seqlen=self.max_q_seqlen,
            block_size=self.block_size,
            num_index_r4=torch.div(kv_seqlens, 4, rounding_mode='floor').to(torch.int32),
            num_index_r128=torch.div(kv_seqlens, 128, rounding_mode='floor').to(torch.int32),
        )


class V4AttentionImpl(ABC):
    """DeepSeek-V4 attention implementation contract."""

    def build_cache_write_metadata(self, attn_metadata, position_ids: torch.Tensor,
                                   state_ids: torch.Tensor, num_tokens: int):
        """Return KV-only write metadata, or None when unsupported."""
        return None

    def write_cache(self, kv: torch.Tensor, window_state: torch.Tensor, metadata) -> None:
        """Materialize KV without evaluating attention (when metadata is
        supported)."""
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        attn_metadata: V4AttentionMetadata,
        caches: dict,
        slot: torch.Tensor,
        index_out=None,
    ) -> torch.Tensor:
        """Run sparse DeepSeek-V4 attention."""
        raise NotImplementedError


@dataclass(frozen=True)
class V4AttentionBuildSpec(BuildSpec[V4AttentionImpl]):
    """Immutable requirements for constructing DeepSeek-V4 attention."""

    head_dim: int
    scale: float
    window_size: int
    ring_storage_capacity: int
    compress_ratio: int


T = TypeVar('T', bound=AttentionMetadata)


class AttentionImpl(ABC, Generic[T]):
    """Attention implementation."""

    def set_block_anchor_window(self, window: int) -> None:
        """Require a common history cutoff for all rows of a causal draft
        block."""
        raise NotImplementedError('Block-anchored draft sliding attention requires the CUDA FA3 backend.')

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float = None,
        num_kv_heads: int = None,
        v_head_size: int = None,
        alibi: bool = None,
        sliding_window: int | tuple[int, int] | None = None,
        logit_softcapping: float = 0.0,
        causal: bool = True,
        use_flash_mla: bool = False,
        **kwargs,
    ) -> None:
        if scale is None:
            scale = 1.0 / (head_size**0.5)

        if num_kv_heads is None:
            num_kv_heads = num_heads

        if v_head_size is None:
            v_head_size = head_size

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.v_head_size = v_head_size
        self.alibi = alibi
        self.sliding_window = sliding_window
        self.logit_softcapping = logit_softcapping
        self.causal = causal
        self.use_flash_mla = use_flash_mla
        self.alibi_slopes = None

    @staticmethod
    @lru_cache(maxsize=4)
    def make_alibi_slopes(head_start: int, head_end: int, num_heads: int, alibi_scale: float, dtype: torch.dtype,
                          device: torch.device):
        """Make alibi slopes."""
        head_ids = torch.arange(head_start, head_end, dtype=dtype, device=device)
        num_heads_tensor = head_ids.new_full([1], num_heads)
        num_heads_p2 = num_heads_tensor.log2().to(torch.int64).exp2()

        # update head_ids and closest_power_of_2
        mask = head_ids < num_heads_p2
        head_ids = torch.where(mask, head_ids, (head_ids - num_heads_p2) * 2)
        closest_power_of_2 = torch.where(mask, num_heads_p2, num_heads_p2 * 2)

        # get slope
        start = torch.sub(3, closest_power_of_2.log2()).exp2().neg()
        start = start.exp2()
        ratio = start
        return start * torch.pow(ratio, head_ids) * alibi_scale

    def set_alibi_slopes(self, slopes: torch.Tensor):
        self.alibi_slopes = slopes

    def fill_and_flatten_latent_kv_cache(
        self,
        key: torch.Tensor,
        k_cache: torch.Tensor,
        attn_metadata: T,
        out_dtype: torch.dtype = None,
        k_scales_zeros: torch.Tensor = None,
        v_scales_zeros: torch.Tensor = None,
    ) -> torch.Tensor:
        """Append latent KV and return the request-major prefill view."""
        raise NotImplementedError(f'{type(self).__name__} does not support latent KV cache flattening.')

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_metadata: T,
        k_scales_zeros: torch.Tensor = None,
        v_scales_zeros: torch.Tensor = None,
        learnable_sink: torch.Tensor = None,
        nsa_indices: torch.Tensor = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class PagedAttentionBuildSpec(BuildSpec[AttentionImpl[AttentionMetadata]]):
    """Immutable requirements for constructing paged attention."""

    num_heads: int
    head_dim: int
    scale: float | None
    num_kv_heads: int
    v_head_dim: int
    alibi: bool
    sliding_window: int | tuple[int, int] | None
    logit_softcapping: float
    causal: bool
    use_flash_mla: bool
    mla_index_topk: int | None
    learnable_sink: bool
    block_sparse_size: int
