# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Generic, TypeVar

import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.consts import V41_MAX_VERIFY_Q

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
    compress_ratio: int


@dataclass
class V41AttentionMetadata(V4AttentionMetadata):
    """Backend-independent lengths and cache boundaries for DeepSeek V4.1."""

    # Keep the existing positional layout. Backends specialize the opaque
    # precomputed records without changing the scheduler-facing fields.
    decode_window: object = None
    decode_window_topk_length_cute: torch.Tensor | None = None
    decode_verify: object = None
    prefill_window: object = None
    prefill_shared: object = None
    prefill_swa: object = None
    prefill_swa_fp8_buf: torch.Tensor | None = None
    prefill_index_k_cache: dict = field(default_factory=dict)
    ratio_meta: dict = field(default_factory=dict)
    kv_floor: torch.Tensor | None = None
    write_floor: torch.Tensor | None = None
    sum_q_seqlen: int | None = None
    decode_ones: torch.Tensor | None = None
    decode_zeros: torch.Tensor | None = None
    decode_comp_cache: dict = field(default_factory=dict)
    flash_mla_sched_cache: dict = field(default_factory=dict)
    ring_storage_capacity: int | None = None
    bidirectional: bool = False
    window_snapshot_fn: object = None
    force_exact_swa: bool = False
    num_decode_seqs: int = 0
    decode_part: 'V41AttentionMetadata | None' = None
    prefill_part: 'V41AttentionMetadata | None' = None
    replay_slots: torch.Tensor | None = None
    replay_placeholder: bool = False

    def _split_mixed(self, step_ctx, window_size, slot):
        """Build local attention domains using the active backend's metadata
        class.

        The verifier occupies the packed prefix. Only the prompt suffix can allocate flattened KV, and each domain owns
        its indexer caches.
        """
        layout = step_ctx.prefill_layout
        k = self.num_decode_seqs = step_ctx.num_decode_seqs
        batch = self.q_seqlens.numel()
        prompt_tokens = sum(layout.lengths)
        n = self.sum_q_seqlen - prompt_tokens
        if not 0 < k < batch or len(layout.lengths) != batch - k or n < k:
            raise ValueError('Invalid mixed verifier geometry.')
        width = getattr(step_ctx, 'mixed_decode_max_q', 0) or min(V41_MAX_VERIFY_Q, n - k + 1)
        if width > V41_MAX_VERIFY_Q or n > k * width or slot is None:
            raise ValueError('Mixed verification requires valid state slots and a supported query width.')

        def build_part(decode, rows, tokens, bound):
            starts = None if decode else getattr(step_ctx, 'swa_start_pos', None)
            local_ctx = SimpleNamespace(
                cache_config=step_ctx.cache_config, is_decoding=decode, max_q_seqlen=bound,
                max_kv_seqlen=(max(s + q for s, q in zip(starts, layout.lengths, strict=True))
                               if starts else self.max_kv_seqlen),
                sum_kv_seqlen=sum(starts) + tokens if starts else self.sum_kv_seqlen,
                is_chunk=not decode, is_last_chunk=False,
                swa_sum_uncompressed_kv=getattr(step_ctx, 'swa_sum_uncompressed_kv', None))
            attn = AttentionMetadata(is_decoding=decode, block_offsets=self.block_offsets[rows],
                                     q_seqlens=self.q_seqlens[rows], kv_seqlens=self.kv_seqlens[rows])
            return type(self).from_step_context(
                attn, local_ctx, window_size, slot[rows], ring_storage_capacity=self.ring_storage_capacity,
                kv_floor=None if decode or self.kv_floor is None else self.kv_floor[rows],
                write_floor=None if decode or self.write_floor is None else self.write_floor[rows],
                total_tokens=tokens, force_exact_swa=self.force_exact_swa)

        self.decode_part = build_part(True, slice(k), n, width)
        self.prefill_part = build_part(False, slice(k, None), prompt_tokens, max(layout.lengths))

    def get_ratio_meta(self, ratio: int):
        return self.ratio_meta.get(ratio)

    @staticmethod
    def paged_prefill_enabled(*args, **kwargs):
        return False

    @property
    def is_single_decode(self):
        return self.is_decoding and self.max_q_seqlen in (None, 1) and not self.bidirectional

    @classmethod
    def from_step_context(cls, attn_metadata, step_ctx, window_size=128, slot=None, *, ring_storage_capacity=None,
                          kv_floor=None, write_floor=None, bidirectional=False, window_snapshot_fn=None,
                          total_tokens=None, force_exact_swa=False):
        is_decoding = bool(attn_metadata.is_decoding)
        kv_seqlens = attn_metadata.kv_seqlens
        q_seqlens = attn_metadata.q_seqlens
        if q_seqlens is None:
            if not is_decoding:
                raise ValueError('attn_metadata.q_seqlens is required for prefill.')
            q_seqlens = torch.ones_like(kv_seqlens)
        cu_q_seqlens = attn_metadata.cu_seqlens_q
        if cu_q_seqlens is None and is_decoding:
            cu_q_seqlens = torch.nn.functional.pad(q_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
        cache_config = step_ctx.cache_config
        max_kv_seqlen = (cache_config.block_size * cache_config.num_gpu_blocks
                         if is_decoding else step_ctx.max_kv_seqlen)
        meta = cls(
            is_decoding=is_decoding,
            block_offsets=attn_metadata.block_offsets,
            cu_q_seqlens=cu_q_seqlens,
            kv_seqlens=kv_seqlens,
            q_seqlens=q_seqlens,
            max_kv_seqlen=max_kv_seqlen,
            max_q_seqlen=step_ctx.max_q_seqlen,
            block_size=cache_config.block_size,
            sum_kv_seqlen=step_ctx.sum_kv_seqlen,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            start_pos=(kv_seqlens.to(torch.long) - q_seqlens.to(torch.long)).clamp_min(0),
        )
        meta.ring_storage_capacity = ring_storage_capacity
        meta.kv_floor = kv_floor if kv_floor is not None else getattr(step_ctx, 'swa_kv_floor', None)
        meta.write_floor = write_floor if write_floor is not None else getattr(step_ctx, 'swa_write_floor', None)
        meta.bidirectional = bidirectional
        meta.window_snapshot_fn = window_snapshot_fn
        if meta.cu_q_seqlens is None:
            meta.cu_q_seqlens = torch.nn.functional.pad(meta.q_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
        if total_tokens is None:
            ids = getattr(step_ctx, 'input_ids', None)
            total_tokens = ids.numel() if ids is not None else getattr(step_ctx, 'sum_q_seqlen', None)
        meta.sum_q_seqlen = total_tokens
        meta.force_exact_swa = bool(force_exact_swa or getattr(step_ctx, 'force_exact_swa', False))
        if getattr(step_ctx, 'is_mixed_batch', False):
            meta._split_mixed(step_ctx, window_size, slot)
        return meta

    @classmethod
    def build_replay(cls, meta, kept_q_seqlens, kv_floor, slot, window_size=128, *, max_q_seqlen=None,
                     sum_uncompressed_kv=None, sum_q_seqlen=None):
        if meta.is_decoding:
            raise ValueError('Replay requires prefill metadata.')
        if meta.kv_floor is not None:
            kv_floor = torch.maximum(kv_floor, meta.kv_floor)
        cu = torch.nn.functional.pad(kept_q_seqlens.cumsum(0, dtype=torch.int32), (1, 0))
        return replace(meta, q_seqlens=kept_q_seqlens, cu_q_seqlens=cu, start_pos=meta.kv_seqlens - kept_q_seqlens,
                       kv_floor=kv_floor, max_q_seqlen=max_q_seqlen, sum_q_seqlen=sum_q_seqlen,
                       prefill_index_k_cache={}, ratio_meta={}, decode_comp_cache={}, flash_mla_sched_cache={})


class V41AttentionImpl(ABC):
    """Sparse MLA, window cache and optional speculative state transactions."""

    @abstractmethod
    def forward(self, q, kv, attn_sink, meta, window_state_fp8, compressed_kv_cache, slot, index_out=None, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def pack_window_tokens_fp8(self, kv_tokens, window_state_fp8_cache, slot, positions, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def copy_ring_to_replica_fp8(self, window_state_fp8, replica_buf, src_slot, dst_slot, attach_pos, **kwargs):
        raise NotImplementedError

    def warmup_attention(self, device, head_dim, num_local_heads):
        """Prepare optional accelerated kernels."""

    def supports_spec_transaction(self, state_offsets) -> bool:
        return False

    def begin_spec_transaction(self, *args, **kwargs):
        return None

    def commit_spec_state(self, *args, **kwargs):
        raise NotImplementedError('This backend uses model-managed state snapshots.')


@dataclass(frozen=True)
class V41AttentionBuildSpec(BuildSpec[V41AttentionImpl]):
    head_dim: int
    scale: float
    window_size: int
    compress_ratio: int
    deterministic: bool = False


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
