# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA sparse MLA attention metadata and runner for DeepSeek-V4.1.

Reuses the 584 B V4 split-page FP8 layout and Triton helpers
(``pack_window_tokens_fp8``, ``flatten_v4_kv``, ``build_*_sparse_indices``)
with DeepSeek-V4.1's compression ratios ``(0, 1, 2)`` and ``block_size = 64``
(``entries_per_block = 64`` for ``r = 1``, ``32`` for ``r = 2``).

Decode & multi-token verify dispatch:
  - ``h_q in {8, 16, 32}`` (``h_q < 64``, TP8/TP4/TP2): unpadded SM80/SM90
    CuTe DSL sparse MLA (``v41_sparse_mla_cute``), avoiding 64-head zero
    padding and FlashMLA scheduler overhead (falls back cleanly to padded
    FlashMLA if ``cutlass.cute`` is unavailable or ``LMDEPLOY_V41_UNPADDED_MLA=0``).
  - ``h_q == 64`` (DP8): native 64-head FlashMLA ``flash_mla_with_kvcache``
    (zero head padding, Hopper WGMMA), including multi-token decode verify
    flattened to ``[T, 1, 64, 512]`` per-query rows.
  - Supports single-token decode (``s_q = 1``), fixed multi-token speculative
    verify (``s_q = 1..6``), packed variable ``q_lens`` verify
    (``T = sum(q_lens)``), and bidirectional draft mode (unified ring or
    Region A SWA + Region B ephemeral KV).

Prefill reads the old window into compact FP8 pages or a flat BF16 buffer
before taking snapshots and updating the persistent ring.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

from lmdeploy.pytorch.backends.attention import V41AttentionImpl
from lmdeploy.pytorch.backends.attention import V41AttentionMetadata as BaseV41AttentionMetadata
from lmdeploy.pytorch.backends.cuda.attention.v4 import (
    _V4DecodeCompressMeta,
    _V4DecodeWindowMeta,
    _V4IndexScoreMeta,
    _V4PrefillRatioMeta,
    _V4PrefillSharedMeta,
    _V4PrefillWindowMeta,
    _V4RatioMeta,
)
from lmdeploy.pytorch.backends.cuda.attention.v4_utils import build_prefill_token_meta
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_D_ROPE,
    V4_FLASHMLA_NUM_TILES,
    V4_FLASHMLA_TILE_SIZE,
    V4_PACKED_TOKEN_DIM,
    V41_BLOCK_SIZE,
    V41_PAD_SLOT_ID,
    V41_SWA_RING_CAPACITY,
    V41_WINDOW_KV_CACHE_NAME,
    V41_WINDOW_SIZE,
)
from lmdeploy.pytorch.kernels.cuda.v4_pack_window import (
    _quantize_window_nope,
    copy_ring_to_replica_fp8,
    pack_prefill_swa_fp8,
    pack_window_tokens_fp8,
)
from lmdeploy.pytorch.kernels.cuda.v4_sparse_indices import (
    build_decode_compressed_sparse_indices,
    build_decode_prefix_compressed_sparse_indices,
    build_decode_verify_compressed_sparse_indices,
    build_decode_verify_prefix_compressed_sparse_indices,
    build_decode_verify_window_sparse_indices,
    build_decode_window_sparse_indices,
    build_prefill_sparse_indices,
    build_prefill_swa_sparse_indices,
)
from lmdeploy.pytorch.kernels.cuda.v41_indexer import (
    V41_INDEX_MAX_SCORE_BYTES,
    deep_gemm_paged_mqa_supported,
    deep_gemm_prefill_mqa_supported,
)
from lmdeploy.pytorch.kernels.cuda.v41_sparse_mla_cute import (
    can_launch_v41_sparse_mla_cute,
    is_v41_sparse_mla_cute_available,
    v41_sparse_mla_cute,
    warmup_v41_sparse_mla_cute,
)
from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import (
    begin_v41_spec_transaction,
    commit_v41_spec_state,
    copy_window_ring_to_scratch_fp8,
)


def _unpadded_mla_env_mode() -> str:
    """Read the environment setting controlling unpadded Sparse MLA execution
    mode."""
    raw = os.environ.get('LMDEPLOY_V41_UNPADDED_MLA', '1').strip().lower()
    if raw in ('0', 'false', 'off', 'no'):
        return 'off'
    if raw == 'force':
        return 'force'
    return 'auto'


@dataclass
class V41IndexScoreMeta(_V4IndexScoreMeta):
    """Per-ratio index-score metadata with optional cached chunk schedules.

    On prefill, ``_block_offsets`` stays ``None`` and ``seq_block_offsets`` +
    ``token_seq`` defer expanding the ``[num_tokens, max_blocks]`` page table
    until a paged-MQA or Triton fallback actually needs it.
    """

    entries_per_block: int = 0
    chunk_schedule_metadata: list | None = None
    chunk_size: int | None = None
    seq_block_offsets: torch.Tensor | None = None
    token_seq: torch.Tensor | None = None
    _block_offsets: torch.Tensor | None = field(default=None, init=False, repr=False)
    _shared_block_offsets: list[torch.Tensor | None] | None = field(default=None, init=False, repr=False)

    @property
    def num_block_cols(self) -> int:
        """Return page-table block column count without triggering lazy
        expansion."""
        if self._block_offsets is not None:
            return int(self._block_offsets.size(1))
        if self.seq_block_offsets is not None:
            return int(self.seq_block_offsets.size(1))
        return 0

    def resolve_block_offsets(self) -> torch.Tensor | None:
        """Materialize and cache the per-row int32 contiguous page table on
        demand."""
        if self._block_offsets is None and self._shared_block_offsets is not None:
            self._block_offsets = self._shared_block_offsets[0]
        if self._block_offsets is None and self.seq_block_offsets is not None and self.token_seq is not None:
            if self.token_seq.numel() > 0:
                expanded = self.seq_block_offsets.index_select(0, self.token_seq)
            else:
                expanded = self.seq_block_offsets.new_empty((0, self.seq_block_offsets.size(1)))
            if expanded.dtype != torch.int32:
                expanded = expanded.to(torch.int32)
            if not expanded.is_contiguous():
                expanded = expanded.contiguous()
            self._block_offsets = expanded
            if self._shared_block_offsets is not None:
                self._shared_block_offsets[0] = expanded
        return self._block_offsets

    @property
    def block_offsets(self) -> torch.Tensor | None:
        return self.resolve_block_offsets()

    @block_offsets.setter
    def block_offsets(self, value: torch.Tensor | None) -> None:
        if isinstance(value, property):
            value = None
        self._block_offsets = value

    def __repr__(self) -> str:
        return (
            f'V41IndexScoreMeta(max_k_seqlen={self.max_k_seqlen!r}, '
            f'entries_per_block={self.entries_per_block!r}, '
            f'num_block_cols={self.num_block_cols!r}, '
            f'materialized={self._block_offsets is not None})'
        )


@dataclass
class _V41DecodeVerifyMeta:
    """Precomputed per-token metadata for multi-token verify or bidirectional
    draft."""

    token_seq: torch.Tensor
    token_pos: torch.Tensor
    write_slot: torch.Tensor
    write_pos: torch.Tensor
    window_indices: torch.Tensor
    window_topk_length: torch.Tensor
    window_topk_length_flashmla: torch.Tensor
    disabled_indices: torch.Tensor
    disabled_topk_length: torch.Tensor
    is_padded_token: torch.Tensor
    decode_cu_q_rows: torch.Tensor
    needs_window_scratch: bool = False
    scratch_ring_cap: int = 0
    scratch_write_slot: torch.Tensor | None = None
    scratch_write_pos: torch.Tensor | None = None
    scratch_buf: torch.Tensor | None = None


@dataclass
class _V41PrefillSwaMeta:
    """Layer-invariant mapping from query rows to compact SWA pages."""

    swa_cu: torch.Tensor
    swa_lens: torch.Tensor
    total_swa_tokens: int
    max_swa_len: int
    swa_indices: torch.Tensor
    swa_topk_len_cute: torch.Tensor
    swa_topk_len_fm: torch.Tensor
    is_padded_tok: torch.Tensor


@dataclass
class V41AttentionMetadata(BaseV41AttentionMetadata):
    """Step-level DeepSeek-V4.1 attention metadata shared across all layers."""

    decode_window: _V4DecodeWindowMeta | None = None
    decode_verify: _V41DecodeVerifyMeta | None = None
    prefill_window: _V4PrefillWindowMeta | None = None
    prefill_shared: _V4PrefillSharedMeta | None = None
    prefill_swa: _V41PrefillSwaMeta | None = None
    prefill_index_k_cache: dict[
        tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = field(default_factory=dict)
    ratio_meta: dict[int, _V4RatioMeta] = field(default_factory=dict)
    decode_comp_cache: dict[
        tuple[int, int],
        tuple[V4IndexerOutput, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ] = field(default_factory=dict)
    window_snapshot_fn: Callable[[torch.Tensor, torch.Tensor, V41AttentionMetadata], None] | None = None

    @staticmethod
    def paged_prefill_enabled(*args, **kwargs):
        """Return whether paged V4.1 prefill attention is enabled for the given
        context."""
        return V41AttentionRunner.paged_prefill_enabled(*args, **kwargs)

    @property
    def is_single_decode(self) -> bool:
        """True only for 1-token/seq decode (not multi-token speculative
        verify)."""
        return self.is_decoding and (self.max_q_seqlen is None or self.max_q_seqlen == 1) and not self.bidirectional

    def get_ratio_meta(self, ratio: int) -> _V4RatioMeta:
        """Return or lazily allocate per-compression-ratio attention
        metadata."""
        ratio_meta = self.ratio_meta.get(ratio)
        if ratio_meta is None:
            ratio_meta = _V4RatioMeta()
            self.ratio_meta[ratio] = ratio_meta
        return ratio_meta

    @classmethod
    def from_step_context(
        cls,
        attn_metadata,
        step_ctx,
        window_size: int = V41_WINDOW_SIZE,
        slot: torch.Tensor | None = None,
        *,
        ring_storage_capacity: int | None = None,
        kv_floor: torch.Tensor | None = None,
        write_floor: torch.Tensor | None = None,
        bidirectional: bool = False,
        window_snapshot_fn: Callable[[torch.Tensor, torch.Tensor, V41AttentionMetadata], None] | None = None,
        total_tokens: int | None = None,
        force_exact_swa: bool = False,
    ) -> V41AttentionMetadata:
        """Precompute metadata for ``ratio in (0, 1, 2)`` once per step.

        Uses ``step_ctx.is_decoding`` explicitly so 1-token prefill chunks
        (``T == B == 1``) are never misrouted as decode. When ``is_decoding``
        is True and ``max_q_seqlen > 1`` (or ``bidirectional=True``), builds
        zero-sync per-token verify/draft metadata supporting both fixed
        ``s_q = 1..6`` and packed variable ``q_seqlens``.
        """
        is_decoding = bool(step_ctx.is_decoding)
        cache_config = step_ctx.cache_config
        block_size = int(cache_config.block_size)
        if block_size <= 0 or block_size % 2 != 0:
            raise ValueError(f'DeepSeek-V4.1 requires a positive even block_size, got {block_size}.')

        kv_seqlens = attn_metadata.kv_seqlens
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device
        block_offsets = attn_metadata.block_offsets
        if ring_storage_capacity is None:
            caches = getattr(step_ctx, 'named_state_caches', None)
            if caches is None or (isinstance(caches, Mapping) and V41_WINDOW_KV_CACHE_NAME not in caches):
                window = None
            elif hasattr(caches, 'layer'):
                window = caches.layer(V41_WINDOW_KV_CACHE_NAME, 0)
            else:
                window = caches[V41_WINDOW_KV_CACHE_NAME]
            if window is not None:
                ring_storage_capacity = window.size(-2)  # [L, S, R, 584] or [S, R, 584]
            else:
                default = V41_SWA_RING_CAPACITY if window_size == V41_WINDOW_SIZE else window_size
                ring_storage_capacity = getattr(getattr(step_ctx, 'model_config', None),
                                                'v4_ring_storage_capacity', None) or default
        ring_cap = int(ring_storage_capacity)
        if window_size > 0 and ring_cap < window_size:
            raise ValueError(f'ring_storage_capacity ({ring_cap}) must be >= window_size ({window_size}).')

        if kv_floor is None:
            kv_floor = getattr(step_ctx, 'swa_kv_floor', None)
            if kv_floor is None:
                kv_floor = getattr(step_ctx, 'kv_floor', None)
        if write_floor is None:
            write_floor = getattr(step_ctx, 'swa_write_floor', None)
            if write_floor is None:
                write_floor = getattr(step_ctx, 'write_floor', None)
        for name, floor in (('kv_floor', kv_floor), ('write_floor', write_floor)):
            if floor is not None and (floor.shape != (bsz,) or floor.dtype not in (torch.int32, torch.int64)):
                raise ValueError(f'{name} must be an int32/int64 tensor of shape ({bsz},).')
        if kv_floor is not None:
            kv_floor = kv_floor.to(device=device, dtype=torch.long).clamp_min(0).contiguous()
        if write_floor is not None:
            write_floor = write_floor.to(device=device).contiguous()

        q_seqlens = attn_metadata.q_seqlens
        q_seqlens_was_none = q_seqlens is None
        if q_seqlens is None:
            if not is_decoding:
                raise ValueError('attn_metadata.q_seqlens is required for prefill.')
            q_seqlens = torch.ones_like(kv_seqlens)

        cu_q_seqlens = attn_metadata.cu_seqlens_q
        explicit_total_tokens = int(total_tokens) if total_tokens is not None else None
        sum_q_seqlen = (
            explicit_total_tokens if explicit_total_tokens is not None else getattr(step_ctx, 'sum_q_seqlen', None)
        )
        if not is_decoding and total_tokens is None:
            # sum_q_seqlen alone may be an allocation bound, not the packed size.
            ids = getattr(step_ctx, 'input_ids', None)
            if ids is not None:
                total_tokens = ids.numel()
            elif cu_q_seqlens is not None:
                total_tokens = int(cu_q_seqlens[-1])
            else:
                total_tokens = int(q_seqlens.sum())
            if sum_q_seqlen is not None and sum_q_seqlen < total_tokens:
                raise ValueError(f'Inconsistent sum_q_seqlen={sum_q_seqlen} < actual token count {total_tokens}')
            sum_q_seqlen = total_tokens

        if is_decoding:
            max_kv_seqlen = block_offsets.size(1) * block_size
            sum_kv_seqlen = step_ctx.sum_kv_seqlen
            input_ids = getattr(step_ctx, 'input_ids', None)
            if sum_q_seqlen is None and input_ids is not None:
                sum_q_seqlen = input_ids.numel()
            raw_max_q = getattr(step_ctx, 'max_q_seqlen', None) or getattr(attn_metadata, 'max_q_seqlen', None)
            if raw_max_q is None:
                if q_seqlens_was_none or sum_q_seqlen == bsz:
                    raw_max_q = 1
                elif bsz == 1 and sum_q_seqlen is not None:
                    raw_max_q = sum_q_seqlen
                else:
                    raise ValueError('Packed decode requires a host max_q_seqlen bound.')
            max_q_seqlen = int(raw_max_q)
            if sum_q_seqlen is None:
                if max_q_seqlen > 1 and bsz:
                    raise ValueError('Multi-token decode requires input_ids or the packed token count.')
                sum_q_seqlen = bsz
            sum_q_seqlen = int(sum_q_seqlen)
            if slot is not None:
                # A prefetched verify may include already stopped rows. Keep
                # the table readable while suppressing all owner writes.
                if write_floor is None:
                    write_floor = torch.zeros_like(slot)
                    write_floor.masked_fill_(slot < 0, torch.iinfo(slot.dtype).max)
                else:
                    write_floor = write_floor.masked_fill(slot < 0, torch.iinfo(write_floor.dtype).max)
            if cu_q_seqlens is None:
                if max_q_seqlen == 1 and sum_q_seqlen == bsz:
                    cu_q_seqlens = torch.arange(bsz + 1, dtype=torch.int32, device=device)
                else:
                    cu_q_seqlens = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
                    torch.cumsum(q_seqlens, dim=0, out=cu_q_seqlens[1:])
        else:
            if cu_q_seqlens is None:
                cu_q_seqlens = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
                if bsz > 0:
                    torch.cumsum(q_seqlens.to(torch.int32), dim=0, out=cu_q_seqlens[1:])
            if explicit_total_tokens is not None:
                if cu_q_seqlens.is_cuda:
                    if not torch.cuda.is_current_stream_capturing():
                        torch._assert_async(cu_q_seqlens[-1] == explicit_total_tokens,
                                            'Inconsistent total_tokens vs cu_q_seqlens[-1]')
                elif int(cu_q_seqlens[-1]) != explicit_total_tokens:
                    raise ValueError(
                        f'Inconsistent total_tokens={explicit_total_tokens} != '
                        f'cu_q_seqlens[-1]={int(cu_q_seqlens[-1])}')
            max_kv_seqlen = step_ctx.max_kv_seqlen
            if max_kv_seqlen is None:
                max_kv_seqlen = int(kv_seqlens.max().item()) if bsz > 0 else 0
            max_q_seqlen = step_ctx.max_q_seqlen
            if max_q_seqlen is None:
                max_q_seqlen = int(q_seqlens.max().item()) if bsz > 0 else 0
            sum_kv_seqlen = step_ctx.sum_kv_seqlen
            if sum_kv_seqlen is None:
                sum_kv_seqlen = int(kv_seqlens.sum().item()) if bsz > 0 else 0

        start_pos = (kv_seqlens.to(torch.long) - q_seqlens.to(torch.long)).clamp_min(0)
        if write_floor is not None and not is_decoding and not getattr(step_ctx, 'is_dummy', False):
            # Validate once before launching any owner layer. Non-final chunks
            # may end inside the immutable prefix, even exactly at its end.
            active = q_seqlens > 0
            if slot is not None:
                active = active & (slot >= 0)
            final_mask = getattr(step_ctx, 'prefill_is_last_chunk', None)
            if final_mask is not None:
                torch._assert_async(((~active) | (~final_mask) | (kv_seqlens > write_floor)).all(),
                                    'Final prefill must extend beyond write_floor.')
            elif not getattr(step_ctx, 'is_chunk', False) or getattr(step_ctx, 'is_last_chunk', False):
                torch._assert_async(((~active) | (kv_seqlens > write_floor)).all(),
                                    'Final prefill must extend beyond write_floor.')
            if kv_floor is not None:
                # An even replay start keeps the first r2 pair wholly in this
                # chunk. Later chunks may start odd and use the runtime state.
                first = active & (start_pos == kv_floor) & (start_pos < write_floor)
                torch._assert_async(((~first) | (((start_pos | write_floor) & 1) == 0)).all(),
                                    'Ratio-2 replay requires even start_pos and write_floor.')
        meta = cls(
            is_decoding=is_decoding,
            block_offsets=block_offsets,
            cu_q_seqlens=cu_q_seqlens,
            kv_seqlens=kv_seqlens,
            q_seqlens=q_seqlens,
            max_kv_seqlen=max_kv_seqlen,
            max_q_seqlen=max_q_seqlen,
            block_size=block_size,
            sum_kv_seqlen=sum_kv_seqlen,
            cu_seqlens_k=getattr(attn_metadata, 'cu_seqlens_k', None),
            start_pos=start_pos,
            sum_q_seqlen=sum_q_seqlen,
            ring_storage_capacity=ring_cap,
            kv_floor=kv_floor,
            write_floor=write_floor,
            bidirectional=bool(bidirectional),
            window_snapshot_fn=window_snapshot_fn,
            force_exact_swa=bool(force_exact_swa or getattr(step_ctx, 'force_exact_swa', False)),
        )

        if getattr(step_ctx, 'is_mixed_batch', False):
            meta._split_mixed(step_ctx, window_size, slot)
            return meta

        if window_size > 0 and slot is not None:
            if is_decoding:
                if max_q_seqlen > 1 or bidirectional:
                    cls._precompute_decode_verify(meta, window_size, slot, ring_cap)
                else:
                    cls._precompute_decode(meta, window_size, slot, ring_cap)
            else:
                cls._precompute_prefill(meta, window_size, slot.to(torch.long), kv_floor=kv_floor,
                                        sum_uncompressed_kv=getattr(step_ctx, 'swa_sum_uncompressed_kv', None))
        return meta

    @classmethod
    def build_replay(
        cls,
        meta: V41AttentionMetadata,
        kept_q_seqlens: torch.Tensor,
        kv_floor: torch.Tensor,
        slot: torch.Tensor,
        window_size: int = V41_WINDOW_SIZE,
        *,
        max_q_seqlen: int | None = None,
        sum_uncompressed_kv: int | None = None,
        sum_q_seqlen: int | None = None,
    ) -> V41AttentionMetadata:
        """Build trimmed prefill metadata for decoder SWA bounded replay.

        Retains full ``kv_seqlens`` and ``block_offsets`` for compressed KV and
        indexer scoring while replacing ``q_seqlens`` with ``kept_q_seqlens``
        and flooring sliding-window reads at ``kv_floor`` so trimmed sequences
        do not read skipped ring-buffer slots in ``window_state_fp8``.
        """
        if meta.is_decoding:
            raise ValueError('V41AttentionMetadata.build_replay is only supported for prefill.')
        if window_size <= 0:
            raise ValueError(f'window_size must be positive, got {window_size}.')

        kv_seqlens = meta.kv_seqlens
        device = kv_seqlens.device
        bsz = kv_seqlens.numel()
        kept_q = kept_q_seqlens.to(device=device, dtype=meta.q_seqlens.dtype).contiguous()
        if kept_q.numel() != bsz:
            raise ValueError(f'kept_q_seqlens length {kept_q.numel()} != batch size {bsz}.')
        kv_floor_t = kv_floor.to(device=device, dtype=torch.long).clamp_min(0).contiguous()
        if kv_floor_t.shape != (bsz,):
            raise ValueError(f'kv_floor must be a vector of length {bsz}.')

        # Trimming can only raise the existing read floor. In a ragged batch
        # an untrimmed row may still be replaying without a restored ring.
        if meta.kv_floor is not None:
            kv_floor_t = torch.maximum(kv_floor_t, meta.kv_floor)

        cu_q = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
        if bsz > 0:
            torch.cumsum(kept_q.to(torch.int32), dim=0, out=cu_q[1:])
        if max_q_seqlen is None:
            max_q_seqlen = int(kept_q.max().item()) if bsz > 0 else 0
        start_pos = (kv_seqlens.to(torch.long) - kept_q.to(torch.long)).clamp_min(0)

        replay = cls(
            is_decoding=False,
            block_offsets=meta.block_offsets,
            cu_q_seqlens=cu_q,
            kv_seqlens=kv_seqlens,
            q_seqlens=kept_q,
            max_kv_seqlen=meta.max_kv_seqlen,
            max_q_seqlen=int(max_q_seqlen),
            block_size=meta.block_size,
            sum_kv_seqlen=meta.sum_kv_seqlen,
            cu_seqlens_k=meta.cu_seqlens_k,
            sum_q_seqlen=sum_q_seqlen,
            start_pos=start_pos,
            ring_storage_capacity=meta.ring_storage_capacity,
            write_floor=meta.write_floor,
            window_snapshot_fn=meta.window_snapshot_fn,
            force_exact_swa=meta.force_exact_swa,
        )
        cls._precompute_prefill(
            replay,
            window_size,
            slot.to(device=device, dtype=torch.long),
            kv_floor=kv_floor_t,
            sum_uncompressed_kv=sum_uncompressed_kv,
        )
        return replay

    @staticmethod
    def _build_index_score_meta(
        meta: V41AttentionMetadata,
        ratio: int,
        topk_seqlens: torch.Tensor,
        page_table: torch.Tensor | None,
        *,
        seq_block_offsets: torch.Tensor | None = None,
        token_seq: torch.Tensor | None = None,
        shared_block_offsets: list[torch.Tensor | None] | None = None,
    ) -> V41IndexScoreMeta:
        """Build int32 page-table and sequence metadata for sparse indexer
        scoring."""
        if page_table is not None:
            if page_table.dtype != torch.int32:
                page_table = page_table.to(torch.int32)
            if not page_table.is_contiguous():
                page_table = page_table.contiguous()
        if seq_block_offsets is not None:
            if seq_block_offsets.dtype != torch.int32:
                seq_block_offsets = seq_block_offsets.to(torch.int32)
            if not seq_block_offsets.is_contiguous():
                seq_block_offsets = seq_block_offsets.contiguous()

        entries_per_block = meta.block_size // ratio
        topk_seqlens = topk_seqlens.to(torch.int32)
        # DeepGEMM's metadata scheduler cannot represent an all-empty workload.
        # Clamping to 1 reads a dummy slot that top-k / candidate selection
        # discards using the true ``topk_seqlens``.
        context_lens = topk_seqlens.clamp_min(1).unsqueeze(-1)
        n_rows = topk_seqlens.numel()
        if page_table is not None:
            max_blocks = page_table.size(1)
        elif seq_block_offsets is not None:
            max_blocks = seq_block_offsets.size(1)
        else:
            max_blocks = 0
        if max_blocks == 0 or n_rows == 0:
            max_k_seqlen = 0
        else:
            max_kv = (max_blocks * meta.block_size if meta.is_decoding or meta.max_kv_seqlen is None
                      else min(meta.max_kv_seqlen, max_blocks * meta.block_size))
            max_k_seqlen = max(max_kv // ratio, 1)

        schedule_metadata = None
        use_prefill_contig = (not meta.is_decoding and deep_gemm_prefill_mqa_supported(topk_seqlens.device))
        if (not use_prefill_contig and n_rows > 0 and max_k_seqlen > 0 and max_blocks > 0
                and n_rows * max_k_seqlen * 4 <= V41_INDEX_MAX_SCORE_BYTES
                and deep_gemm_paged_mqa_supported(topk_seqlens.device, entries_per_block)):
            import deep_gemm

            schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, entries_per_block, deep_gemm.get_num_sms())

        score_meta = V41IndexScoreMeta(
            context_lens=context_lens,
            topk_seqlens=topk_seqlens,
            block_offsets=page_table,
            schedule_metadata=schedule_metadata,
            max_k_seqlen=max_k_seqlen,
            entries_per_block=entries_per_block,
            seq_block_offsets=seq_block_offsets,
            token_seq=token_seq,
        )
        score_meta._shared_block_offsets = shared_block_offsets
        return score_meta

    @staticmethod
    def _precompute_decode(
        meta: V41AttentionMetadata,
        window_size: int,
        slot: torch.Tensor,
        ring_cap: int,
    ) -> None:
        """Precompute decode SWA ring and long-term page metadata for the
        current step."""
        kv_seqlens = meta.kv_seqlens
        block_offsets = meta.block_offsets
        block_size = meta.block_size
        is_padded = slot < 0
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device

        window_indices, window_topk_length, window_pos, disabled_indices, disabled_topk_length = (
            build_decode_window_sparse_indices(
                kv_seqlens, meta.start_pos, is_padded, window_size, ring_capacity=ring_cap))
        if bsz > 0:
            # Offset window indices once per step so decode indexes window_state_fp8
            # directly as extra_k_cache without a per-layer index_select copy.
            slot_safe = slot.clamp_min(0).to(torch.int32)
            batch_idx = torch.arange(bsz, dtype=torch.int32, device=device)
            delta = (slot_safe - batch_idx).view(bsz, 1, 1) * ring_cap
            window_indices = torch.where(window_indices >= 0, window_indices + delta, window_indices)
        meta.decode_ones = torch.ones((bsz, ), dtype=torch.int32, device=device)
        meta.decode_zeros = torch.zeros((bsz, ), dtype=torch.int32, device=device)
        meta.decode_window_topk_length_cute = torch.where(is_padded, meta.decode_zeros, window_topk_length)
        meta.decode_window = _V4DecodeWindowMeta(
            is_padded=is_padded,
            window_pos=window_pos,
            indices=window_indices,
            topk_length=window_topk_length,
            disabled_indices=disabled_indices,
            disabled_topk_length=disabled_topk_length,
        )

        # Ensure ratio 0 entry exists so callers can read it uniformly.
        meta.get_ratio_meta(0)

        max_blocks = block_offsets.size(1)
        for ratio in (1, 2):
            entries_per_block = block_size // ratio
            num_compressed = torch.div(kv_seqlens, ratio, rounding_mode='floor').to(torch.int32)
            num_compressed = torch.where(is_padded, torch.zeros_like(num_compressed), num_compressed)
            if max_blocks > 0:
                num_compressed = num_compressed.clamp(min=0, max=max_blocks * entries_per_block)
            else:
                num_compressed = torch.zeros_like(num_compressed)
            ratio_meta = meta.get_ratio_meta(ratio)
            ratio_meta.decode = _V4DecodeCompressMeta(
                indices=None,
                topk_length=num_compressed,
            )
            ratio_meta.index_score_meta = V41AttentionMetadata._build_index_score_meta(
                meta, ratio, num_compressed, block_offsets)

    @staticmethod
    def _precompute_decode_verify(
        meta: V41AttentionMetadata,
        window_size: int,
        slot: torch.Tensor,
        ring_cap: int,
    ) -> None:
        """Precompute zero-sync per-token metadata for multi-token verify or
        bidirectional draft."""
        kv_seqlens = meta.kv_seqlens
        q_seqlens = meta.q_seqlens
        start_pos = meta.start_pos
        block_offsets = meta.block_offsets
        block_size = meta.block_size
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device
        total_tokens = int(meta.sum_q_seqlen or 0)
        max_q = int(meta.max_q_seqlen or 1)
        cu_q = meta.cu_q_seqlens

        if bsz > 0 and total_tokens > 0:
            tok_idx = torch.arange(total_tokens, dtype=torch.int32, device=device)
            # Zero-sync mapping from packed token index to (seq_id, local_pos);
            # trailing graph-padded tokens get local_pos >= q_seqlens[seq_id]
            # and are masked as padded in the index builder.
            token_seq = torch.searchsorted(cu_q[1:], tok_idx, right=True).clamp(0, bsz - 1).to(torch.long)
            token_pos = tok_idx.to(torch.long) - cu_q.index_select(0, token_seq).to(torch.long)
        else:
            token_seq = torch.empty((0, ), dtype=torch.long, device=device)
            token_pos = torch.empty((0, ), dtype=torch.long, device=device)

        # Causal multi-token verify needs ring_cap >= window_size + max_q - 1
        # so writing later tokens never overwrites older window tokens still
        # visible to earlier tokens in the same step. When ring_cap is smaller
        # (e.g. legacy 128-row ring), stage into a collision-free per-batch scratch ring.
        needs_scratch = (not meta.bidirectional) and (max_q > 1) and (ring_cap < window_size + max_q - 1)
        scratch_ring_cap = window_size + max_q if needs_scratch else ring_cap
        attn_ring_cap = scratch_ring_cap if needs_scratch else ring_cap

        (
            window_indices,
            window_topk_length,
            window_topk_length_fm,
            attn_write_slot,
            attn_write_pos,
            disabled_indices,
            disabled_topk_length,
            is_padded_token,
        ) = build_decode_verify_window_sparse_indices(
            kv_seqlens,
            start_pos,
            q_seqlens,
            token_seq,
            token_pos,
            slot,
            window_size,
            ring_capacity=attn_ring_cap,
            bidirectional=meta.bidirectional,
            use_batch_as_slot=needs_scratch,
        )

        if needs_scratch:
            scratch_write_slot = attn_write_slot
            scratch_write_pos = attn_write_pos
            if total_tokens > 0:
                tok_slot = slot.index_select(0, token_seq).to(torch.int32)
                tok_abs = start_pos.index_select(0, token_seq) + token_pos
                write_slot = torch.where(is_padded_token, V41_PAD_SLOT_ID, tok_slot)
                write_pos = torch.where(is_padded_token, V41_PAD_SLOT_ID, (tok_abs % ring_cap).to(torch.int32))
            else:
                write_slot = attn_write_slot
                write_pos = attn_write_pos
        else:
            write_slot = attn_write_slot
            write_pos = attn_write_pos
            scratch_write_slot = None
            scratch_write_pos = None

        meta.decode_ones = torch.ones((total_tokens, ), dtype=torch.int32, device=device)
        meta.decode_zeros = torch.zeros((total_tokens, ), dtype=torch.int32, device=device)
        meta.decode_verify = _V41DecodeVerifyMeta(
            token_seq=token_seq,
            token_pos=token_pos,
            write_slot=write_slot,
            write_pos=write_pos,
            window_indices=window_indices,
            window_topk_length=window_topk_length,
            window_topk_length_flashmla=window_topk_length_fm,
            disabled_indices=disabled_indices,
            disabled_topk_length=disabled_topk_length,
            is_padded_token=is_padded_token,
            decode_cu_q_rows=torch.arange(total_tokens + 1, dtype=torch.int32, device=device),
            needs_window_scratch=needs_scratch,
            scratch_ring_cap=scratch_ring_cap,
            scratch_write_slot=scratch_write_slot,
            scratch_write_pos=scratch_write_pos,
        )

        # Ensure ratio 0 entry exists uniformly.
        meta.get_ratio_meta(0)

        max_blocks = block_offsets.size(1)
        page_table = (block_offsets.index_select(0, token_seq) if total_tokens > 0
                      else block_offsets.new_empty((0, max_blocks)))

        for ratio in (1, 2):
            entries_per_block = block_size // ratio
            num_compressed_seq = torch.div(kv_seqlens.to(torch.long), ratio, rounding_mode='floor')
            if total_tokens > 0:
                if meta.bidirectional:
                    visible_raw = kv_seqlens.to(torch.long).index_select(0, token_seq)
                else:
                    visible_raw = start_pos.index_select(0, token_seq) + token_pos + 1
                row_cl = torch.div(visible_raw, ratio, rounding_mode='floor')
                row_cl = torch.minimum(row_cl, num_compressed_seq.index_select(0, token_seq))
                max_cap = max_blocks * entries_per_block
                row_cl = row_cl.clamp(min=0, max=max_cap).to(torch.int32)
                row_cl = torch.where(is_padded_token, torch.zeros_like(row_cl), row_cl)
            else:
                row_cl = torch.empty((0, ), dtype=torch.int32, device=device)

            ratio_meta = meta.get_ratio_meta(ratio)
            ratio_meta.decode = _V4DecodeCompressMeta(
                indices=None,
                topk_length=row_cl,
            )
            ratio_meta.index_score_meta = V41AttentionMetadata._build_index_score_meta(
                meta, ratio, row_cl, page_table)

    @staticmethod
    def _precompute_prefill(
        meta: V41AttentionMetadata,
        window_size: int,
        slot: torch.Tensor,
        kv_floor: torch.Tensor | None = None,
        sum_uncompressed_kv: int | None = None,
    ) -> None:
        """Precompute prefill SWA window and compressed-KV metadata for the
        current step."""
        kv_seqlens = meta.kv_seqlens
        q_seqlens = meta.q_seqlens
        start_pos = meta.start_pos
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device
        ring_cap = meta.ring_storage_capacity or window_size

        if kv_floor is not None:
            prev_window_lens = (start_pos - kv_floor).clamp(min=0, max=window_size)
            meta.kv_floor = kv_floor
        else:
            prev_window_lens = start_pos.clamp(max=window_size)
            meta.kv_floor = None
        raw_kv_lens = q_seqlens.to(torch.long)
        uncompressed_kv_lens = prev_window_lens + raw_kv_lens

        max_kv = meta.max_kv_seqlen or 0
        sum_kv = meta.sum_kv_seqlen or 0
        max_q = meta.max_q_seqlen or 0
        max_unkv = min(window_size, max_kv) + max_q

        if bsz > 0 and max_q > 0:
            token_meta = build_prefill_token_meta(q_seqlens, meta.cu_q_seqlens, total_tokens=meta.sum_q_seqlen)
            token_seq = token_meta.seq_id.to(torch.long)
            token_pos = token_meta.token_pos.to(torch.long)
        else:
            token_seq = torch.empty((0, ), dtype=torch.long, device=device)
            token_pos = torch.empty((0, ), dtype=torch.long, device=device)

        actual_q = token_seq.numel()
        if meta.sum_q_seqlen is not None and meta.sum_q_seqlen < actual_q:
            raise ValueError(f'Inconsistent sum_q_seqlen={meta.sum_q_seqlen} < actual token count {actual_q}')

        if sum_uncompressed_kv is not None:
            sum_uncomp = min(sum_kv, max(int(sum_uncompressed_kv), 0))
        else:
            sum_uncomp = min(sum_kv, actual_q + bsz * window_size)

        meta.prefill_shared = _V4PrefillSharedMeta(
            token_seq=token_seq,
            token_pos=token_pos,
            uncompressed_kv_lens=uncompressed_kv_lens,
        )

        flat_kv_lens_r0 = uncompressed_kv_lens.to(torch.int32)
        cu_seqlens_k_r0 = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
        if bsz > 0:
            torch.cumsum(flat_kv_lens_r0, dim=0, out=cu_seqlens_k_r0[1:])
        meta.get_ratio_meta(0).prefill = _V4PrefillRatioMeta(
            max_flat_kv_len=max_unkv,
            total_flat_kv_tokens=sum_uncomp,
            flat_kv_lens=flat_kv_lens_r0,
            cu_seqlens_k=cu_seqlens_k_r0,
        )

        is_padded = slot < 0
        token_padded = is_padded.index_select(0, token_seq) if token_seq.numel() > 0 else None
        seq_page_table = meta.block_offsets
        if seq_page_table.dtype != torch.int32:
            seq_page_table = seq_page_table.to(torch.int32)
        if not seq_page_table.is_contiguous():
            seq_page_table = seq_page_table.contiguous()
        max_blocks = seq_page_table.size(1)
        shared_page_table: list[torch.Tensor | None] = [None]

        for ratio in (1, 2):
            entries_per_block = meta.block_size // ratio
            num_compressed = torch.div(kv_seqlens.to(torch.long), ratio, rounding_mode='floor')
            flat_kv_lens = (uncompressed_kv_lens + num_compressed).to(torch.int32)
            cu_seqlens_k = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
            if bsz > 0:
                torch.cumsum(flat_kv_lens, dim=0, out=cu_seqlens_k[1:])
            ratio_meta = meta.get_ratio_meta(ratio)
            ratio_meta.prefill = _V4PrefillRatioMeta(
                max_flat_kv_len=max_unkv + max_kv // ratio,
                total_flat_kv_tokens=sum_uncomp + sum_kv // ratio,
                compress_width=max_kv // ratio,
                flat_kv_lens=flat_kv_lens,
                cu_seqlens_k=cu_seqlens_k,
            )

            if token_seq.numel() > 0:
                visible_raw = start_pos.index_select(0, token_seq) + token_pos + 1
                row_cl = torch.div(visible_raw, ratio, rounding_mode='floor')
                row_cl = torch.minimum(row_cl, num_compressed.index_select(0, token_seq))
                max_cap = max_blocks * entries_per_block
                row_cl = row_cl.clamp(min=0, max=max_cap)
                row_cl = torch.where(token_padded, torch.zeros_like(row_cl), row_cl)
            else:
                row_cl = torch.empty((0, ), dtype=torch.int32, device=device)

            ratio_meta.index_score_meta = V41AttentionMetadata._build_index_score_meta(
                meta, ratio, row_cl, None, seq_block_offsets=seq_page_table, token_seq=token_seq,
                shared_block_offsets=shared_page_table)

        if token_seq.numel() > 0:
            token_slot = slot.index_select(0, token_seq)
            token_abs_pos = start_pos.index_select(0, token_seq) + token_pos
            cutoff_pos = (kv_seqlens.to(torch.long).index_select(0, token_seq) - window_size).clamp_min(0)
            ring_pos = torch.remainder(token_abs_pos, ring_cap)
            invalid = (token_slot < 0) | (token_abs_pos < cutoff_pos)
            meta.prefill_window = _V4PrefillWindowMeta(
                slot=token_slot,
                ring_pos=torch.where(invalid, V41_PAD_SLOT_ID, ring_pos),
            )
        else:
            meta.prefill_window = _V4PrefillWindowMeta(
                slot=torch.empty((0, ), dtype=torch.long, device=device),
                ring_pos=torch.empty((0, ), dtype=torch.long, device=device),
            )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=['num_tokens', 'stride_q_t'])
    def _pad_q_and_sink_kernel(
        q_ptr,
        sink_ptr,
        out_q_ptr,
        out_s_ptr,
        stride_q_t,
        stride_q_h: tl.constexpr,
        stride_oq_t: tl.constexpr,
        stride_oq_h: tl.constexpr,
        num_tokens,
        NUM_HEADS: tl.constexpr,
        PADDED_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Copy query heads and zero-pad ``attn_sink`` in one fused Triton
        launch."""
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        if tok >= num_tokens:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        val = tl.load(q_ptr + tok * stride_q_t + head * stride_q_h + offs_d, mask=mask_d, other=0.0)
        tl.store(out_q_ptr + tok * stride_oq_t + head * stride_oq_h + offs_d, val, mask=mask_d)
        if tok == 0 and head == 0:
            offs_s = tl.arange(0, PADDED_HEADS)
            s_val = tl.load(sink_ptr + offs_s, mask=offs_s < NUM_HEADS, other=0.0)
            tl.store(out_s_ptr + offs_s, s_val)

    @triton.jit(do_not_specialize=['stride_kv_n', 'stride_kv_d', 'stride_out_n', 'stride_out_d'])
    def _quant_dequant_swa_kv_fp8_kernel(
        kv_ptr,
        out_ptr,
        stride_kv_n,
        stride_kv_d,
        stride_out_n,
        stride_out_d,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        NUM_TILES: tl.constexpr,
    ):
        """Quantize-dequantize SWA KV rows in the ring FP8 layout for chunk
        invariance."""
        token_id = tl.program_id(0).to(tl.int64)
        kv_row = kv_ptr + token_id * stride_kv_n
        out_row = out_ptr + token_id * stride_out_n

        rope_offs = tl.arange(0, D_ROPE)
        rope_vals = tl.load(kv_row + (D_NOPE + rope_offs) * stride_kv_d).to(tl.bfloat16)
        tl.store(out_row + (D_NOPE + rope_offs) * stride_out_d, rope_vals)

        tile_ids = tl.arange(0, 8)
        tile_mask = tile_ids < NUM_TILES
        col_offs = tl.arange(0, TILE_SIZE)
        d_offs = tile_ids[:, None] * TILE_SIZE + col_offs[None, :]
        nope_vals = tl.load(kv_row + d_offs * stride_kv_d, mask=tile_mask[:, None], other=0.0)
        quantized, scale_bytes = _quantize_window_nope(nope_vals)
        scale_bits = scale_bytes.to(tl.int32) << 23
        scale_f32 = tl.cast(scale_bits, tl.float32, bitcast=True)
        dequant = (quantized.to(tl.float32) * scale_f32[:, None]).to(tl.bfloat16)
        tl.store(out_row + d_offs * stride_out_d, dequant, mask=tile_mask[:, None])


def _quantize_dequantize_swa_kv_fp8(raw_kv: torch.Tensor) -> torch.Tensor:
    """Round current-chunk 512-dim SWA KV through ring FP8 (448 NoPE group=64
    UE8M0 + 64 BF16 RoPE)."""
    out = torch.empty(raw_kv.shape, dtype=torch.bfloat16, device=raw_kv.device)
    if raw_kv.size(0) == 0:
        return out
    if raw_kv.is_cuda and _HAS_TRITON:
        _quant_dequant_swa_kv_fp8_kernel[(raw_kv.size(0), )](
            raw_kv,
            out,
            raw_kv.stride(0),
            raw_kv.stride(1),
            out.stride(0),
            out.stride(1),
            D_NOPE=V4_FLASHMLA_D_NOPE,
            D_ROPE=V4_FLASHMLA_D_ROPE,
            TILE_SIZE=V4_FLASHMLA_TILE_SIZE,
            NUM_TILES=V4_FLASHMLA_NUM_TILES,
        )
        return out
    nope = raw_kv[:, :V4_FLASHMLA_D_NOPE].float().reshape(-1, V4_FLASHMLA_NUM_TILES, V4_FLASHMLA_TILE_SIZE)
    scale_inv = (nope.abs().amax(dim=-1) / 448.0).clamp_min(1e-4)
    ceil_log2 = torch.ceil(torch.log2(scale_inv))
    scale_bytes = (ceil_log2.to(torch.int32) + 127).to(torch.uint8)
    scale_f32 = (scale_bytes.to(torch.int32) << 23).view(torch.float32)
    quantized = (nope / scale_f32.unsqueeze(-1)).to(torch.float8_e4m3fn)
    out[:, :V4_FLASHMLA_D_NOPE] = (quantized.float() * scale_f32.unsqueeze(-1)).to(torch.bfloat16).reshape(
        -1, V4_FLASHMLA_D_NOPE)
    out[:, V4_FLASHMLA_D_NOPE:] = raw_kv[:, V4_FLASHMLA_D_NOPE:].to(torch.bfloat16)
    return out


def _pad_query_heads(query: torch.Tensor, attn_sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad query heads to 64 or 128 for FlashMLA SM90 sparse kernels."""
    num_heads = query.size(2) if query.dim() == 4 else query.size(1)
    if num_heads in (64, 128):
        return query, attn_sink, num_heads
    if num_heads < 64:
        padded_heads = 64
    elif num_heads < 128:
        padded_heads = 128
    else:
        raise RuntimeError(f'Unsupported h_q for FlashMLA sparse attention: {num_heads}.')

    head_dim = query.size(-1)
    if query.dim() == 4:
        padded_q = torch.empty(query.size(0), query.size(1), padded_heads, head_dim,
                               dtype=query.dtype, device=query.device)
        q_3d = query.reshape(-1, num_heads, head_dim)
        oq_3d = padded_q.view(-1, padded_heads, head_dim)
    else:
        padded_q = torch.empty(query.size(0), padded_heads, head_dim,
                               dtype=query.dtype, device=query.device)
        q_3d = query
        oq_3d = padded_q
    padded_s = torch.empty(padded_heads, dtype=attn_sink.dtype, device=attn_sink.device)
    num_tokens = q_3d.size(0)
    if num_tokens == 0 or not _HAS_TRITON or not query.is_cuda:
        if num_tokens > 0:
            oq_3d[:, :num_heads].copy_(q_3d)
            oq_3d[:, num_heads:].zero_()
        padded_s[:num_heads].copy_(attn_sink)
        padded_s[num_heads:].zero_()
        return padded_q, padded_s, num_heads
    if q_3d.stride(-1) != 1:
        q_3d = q_3d.contiguous()
    _pad_q_and_sink_kernel[(num_tokens, num_heads)](
        q_3d,
        attn_sink,
        oq_3d,
        padded_s,
        q_3d.stride(0),
        q_3d.stride(1),
        oq_3d.stride(0),
        oq_3d.stride(1),
        num_tokens,
        NUM_HEADS=num_heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return padded_q, padded_s, num_heads


def _pad_extra_indices_for_flashmla(indices: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Format ``[T, (1,) K]`` int32 indices to ``[T, 1, padded_K]`` for
    FlashMLA."""
    idx = indices.unsqueeze(1) if indices.dim() == 2 else indices
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    width = idx.size(-1)
    padded = ((max(width, 1) + block - 1) // block) * block
    if width == padded and idx.is_contiguous():
        return idx
    out = torch.full((idx.size(0), 1, padded), -1, dtype=torch.int32, device=idx.device)
    if width > 0:
        out[:, :, :width].copy_(idx)
    return out


class V41AttentionRunner:
    """DeepSeek-V4.1 sparse MLA attention runner (CuTe unpadded + FlashMLA).

    Computes a single softmax over ``concat(swa_window, selected_compressed_kv)``
    plus ``attn_sink`` without deduplicating overlapping positions. When
    ``compress_ratio == 0`` (L0, L1, or draft layers), executes pure SWA +
    ``attn_sink`` (plus optional Region-B ``extra_kv_cache`` for bidirectional
    draft attention).
    """

    def __init__(
        self,
        head_dim: int = 512,
        scale: float = 512**-0.5,
        window_size: int = V41_WINDOW_SIZE,
        compress_ratio: int = 0,
        deterministic: bool = False,
    ) -> None:
        if compress_ratio not in (0, 1, 2):
            raise ValueError(f'V41AttentionRunner supports compress_ratio in (0, 1, 2), got {compress_ratio}.')
        self.head_dim = head_dim
        self.scale = scale
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.deterministic = deterministic
        self._flash_mla = None
        self._flatten_v4_kv_fn = None
        self._pack_window_fp8_fn = None

    @property
    def flash_mla(self):
        """Access or override the lazily imported FlashMLA module."""
        if self._flash_mla is None:
            import flash_mla

            self._flash_mla = flash_mla
        return self._flash_mla

    @flash_mla.setter
    def flash_mla(self, value) -> None:
        """Access or override the lazily imported FlashMLA module."""
        self._flash_mla = value

    @property
    def _flatten_v4_kv(self):
        """Access or override the CUDA kernel that flattens packed V4.1 KV
        pages."""
        if self._flatten_v4_kv_fn is None:
            from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv

            # Only explicit overrides should disable paged prefill on later steps.
            return flatten_v4_kv
        return self._flatten_v4_kv_fn

    @_flatten_v4_kv.setter
    def _flatten_v4_kv(self, value) -> None:
        """Access or override the CUDA kernel that flattens packed V4.1 KV
        pages."""
        self._flatten_v4_kv_fn = value

    @property
    def _pack_window_fp8(self):
        """Access or override the CUDA kernel that packs SWA window tokens to
        FP8."""
        if self._pack_window_fp8_fn is None:
            self._pack_window_fp8_fn = pack_window_tokens_fp8
        return self._pack_window_fp8_fn

    @_pack_window_fp8.setter
    def _pack_window_fp8(self, value) -> None:
        """Access or override the CUDA kernel that packs SWA window tokens to
        FP8."""
        self._pack_window_fp8_fn = value

    def _should_use_cute(
        self,
        num_heads: int,
        num_tokens: int,
        device: torch.device,
        max_stride: int = 0,
    ) -> bool:
        """Select unpadded CuTe sparse MLA vs Hopper WGMMA FlashMLA (Pareto-
        optimal on H200).

        H200 CG measurements (W=128 + topk=512, r=1):
          - ``h_q <= 8`` (TP8): CuTe wins 1.26x-1.66x across all ``T`` (2 CTAs/SM, zero pad).
          - ``h_q <= 16`` (TP4): CuTe wins 1.04x-1.30x for ``T <= 64``; FlashMLA WGMMA wins above.
          - ``h_q <= 32`` (TP2): CuTe wins 1.08x-1.21x for ``T <= 16``; FlashMLA WGMMA wins above.
          - ``h_q == 64`` (DP8): native 64-head FlashMLA always wins (zero head padding).
        """
        if num_heads >= 64 or self.head_dim != 512:
            return False
        if not can_launch_v41_sparse_mla_cute(num_tokens, max_stride):
            return False
        mode = _unpadded_mla_env_mode()
        if mode == 'off':
            return False
        if not is_v41_sparse_mla_cute_available(device):
            return False
        if mode == 'force' or num_heads <= 8:
            return True
        if num_heads <= 16:
            return num_tokens <= 64
        return num_tokens <= 16

    def _get_flash_mla_sched_meta(
        self,
        meta: V41AttentionMetadata,
        padded_heads: int,
        num_rows: int,
        page_block_size: int,
        extra_page_block_size: int,
        *,
        topk_length: torch.Tensor | None = None,
        extra_topk_length: torch.Tensor | None = None,
    ):
        # Paged prefill lengths can vary by indexer. Both tensors stay alive in
        # the step metadata, so identity is sufficient without a device read.
        """Retrieve or build cached FlashMLA tile scheduling metadata for
        decode."""
        key = (self.compress_ratio, padded_heads, num_rows, page_block_size, extra_page_block_size,
               id(topk_length), id(extra_topk_length))
        sched_meta = meta.flash_mla_sched_cache.get(key)
        if sched_meta is None:
            sched_meta, _ = self.flash_mla.get_mla_metadata()
            meta.flash_mla_sched_cache[key] = sched_meta
            ratio_meta = meta.get_ratio_meta(self.compress_ratio)
            if ratio_meta.flash_mla_sched_meta is None:
                ratio_meta.flash_mla_sched_meta = sched_meta
        return sched_meta

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None,
        *,
        write_window: bool = True,
        extra_kv_cache: torch.Tensor | None = None,
        extra_kv_indices: torch.Tensor | None = None,
        extra_kv_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Sparse MLA plus SWA decode attention on CUDA."""
        bsz = meta.kv_seqlens.numel()
        num_heads = q.size(-2)
        if bsz == 0:
            return q.new_empty((1, 0, num_heads, self.head_dim))

        q_dec = q.reshape(bsz, 1, num_heads, self.head_dim)
        if not q_dec.is_contiguous():
            q_dec = q_dec.contiguous()
        kv_dec = kv.reshape(bsz, self.head_dim)

        decode_window = meta.decode_window
        if meta.window_snapshot_fn is not None:
            meta.window_snapshot_fn(window_state_fp8, slot, meta)
        if write_window:
            # Pass unclamped slot so pack_window_tokens_fp8 skips padded (slot < 0)
            # rows without overwriting slot 0's ring buffer. Index the global ring
            # buffer directly via slot-offset decode_window.indices (zero copy).
            self._pack_window_fp8(kv_dec, window_state_fp8, slot, decode_window.window_pos)

        is_padded = decode_window.is_padded
        cute_max_stride = max(
            q_dec.stride(0),
            decode_window.indices.stride(0),
            decode_window.indices.size(-1),
            window_state_fp8.size(0),
            window_state_fp8.size(1),
            compressed_kv_cache.size(0) if compressed_kv_cache is not None else 0,
            compressed_kv_cache.size(1) if compressed_kv_cache is not None else 0,
            extra_kv_cache.size(0) if extra_kv_cache is not None else 0,
            extra_kv_cache.size(1) if extra_kv_cache is not None else 0,
            extra_kv_indices.stride(0) if extra_kv_indices is not None else 0,
            extra_kv_indices.size(-1) if extra_kv_indices is not None else 0,
        )
        use_cute = self._should_use_cute(num_heads, bsz, q_dec.device, max_stride=cute_max_stride)
        has_secondary = False
        sec_cache = None
        sec_indices = None
        sec_lens_fm = None
        sec_lens_cute = None

        if self.compress_ratio and meta.block_offsets.size(1) > 0:
            if compressed_kv_cache is None:
                raise ValueError(f'compressed_kv_cache is required for compress_ratio={self.compress_ratio}.')
            block_offsets = meta.block_offsets
            block_size = meta.block_size
            ones_b = meta.decode_ones
            zeros_b = meta.decode_zeros
            if index_out is not None:
                cache_key = (id(index_out), self.compress_ratio)
                cached = meta.decode_comp_cache.get(cache_key)
                if cached is not None and cached[0] is index_out:
                    _, sec_indices, sec_lens_fm, sec_lens_cute = cached
                    if use_cute and sec_lens_cute is None:
                        z = zeros_b if zeros_b is not None else torch.zeros_like(index_out.topk_length)
                        sec_lens_cute = torch.where(is_padded, z, index_out.topk_length)
                        meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
                    elif (not use_cute) and sec_lens_fm is None:
                        o = ones_b if ones_b is not None else torch.ones_like(index_out.topk_length)
                        sec_lens_fm = torch.where(is_padded, o, index_out.topk_length)
                        meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
                else:
                    logical = index_out.indices_in_kvcache.unsqueeze(1)
                    sec_indices = build_decode_compressed_sparse_indices(
                        logical, block_offsets, block_size, self.compress_ratio)
                    if use_cute:
                        z = zeros_b if zeros_b is not None else torch.zeros_like(index_out.topk_length)
                        sec_lens_cute = torch.where(is_padded, z, index_out.topk_length)
                    else:
                        o = ones_b if ones_b is not None else torch.ones_like(index_out.topk_length)
                        sec_lens_fm = torch.where(is_padded, o, index_out.topk_length)
                    meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
            else:
                decode_ratio = meta.get_ratio_meta(self.compress_ratio).decode
                raw_len = decode_ratio.topk_length
                sec_indices = decode_ratio.indices
                if sec_indices is None:
                    sec_indices = build_decode_prefix_compressed_sparse_indices(
                        raw_len, block_offsets, block_size, self.compress_ratio)
                    decode_ratio.indices = sec_indices
                if use_cute:
                    z = zeros_b if zeros_b is not None else torch.zeros_like(raw_len)
                    sec_lens_cute = torch.where(is_padded, z, raw_len)
                else:
                    o = ones_b if ones_b is not None else torch.ones_like(raw_len)
                    sec_lens_fm = torch.where(is_padded, o, raw_len)
            sec_cache = compressed_kv_cache
            has_secondary = True
        elif extra_kv_cache is not None:
            if extra_kv_indices is None or extra_kv_lens is None:
                raise ValueError('extra_kv_indices and extra_kv_lens are required with extra_kv_cache.')
            sec_cache = extra_kv_cache
            sec_indices = extra_kv_indices
            if use_cute:
                z = meta.decode_zeros if meta.decode_zeros is not None else torch.zeros_like(extra_kv_lens)
                sec_lens_cute = torch.where(is_padded, z, extra_kv_lens)
            else:
                o = meta.decode_ones if meta.decode_ones is not None else torch.ones_like(extra_kv_lens)
                sec_lens_fm = torch.where(is_padded, o, extra_kv_lens)
            has_secondary = True

        if use_cute and has_secondary and sec_indices is not None:
            if not can_launch_v41_sparse_mla_cute(
                bsz, max(cute_max_stride, sec_indices.stride(0), sec_indices.size(-1))
            ):
                use_cute = False
                if sec_lens_fm is None:
                    o = meta.decode_ones if meta.decode_ones is not None else torch.ones_like(sec_lens_cute)
                    sec_lens_fm = torch.where(is_padded, o, sec_lens_cute)

        if use_cute:
            swa_lens_cute = (meta.decode_window_topk_length_cute if meta.decode_window_topk_length_cute is not None
                             else torch.where(is_padded, torch.zeros_like(decode_window.topk_length),
                                              decode_window.topk_length))
            out_3d = v41_sparse_mla_cute(
                q_dec.view(bsz, num_heads, self.head_dim),
                window_state_fp8,
                decode_window.indices,
                swa_lens_cute,
                compressed_cache=sec_cache if has_secondary else None,
                compressed_indices=sec_indices if has_secondary else None,
                compressed_lens=sec_lens_cute if has_secondary else None,
                attn_sink=attn_sink,
                scale=self.scale,
            )
            return out_3d.unsqueeze(0)

        extra_k_cache = window_state_fp8.unsqueeze(2) if window_state_fp8.dim() == 3 else window_state_fp8
        if has_secondary:
            k_cache = sec_cache if sec_cache.dim() == 4 else sec_cache.unsqueeze(2)
            indices_in_kvcache = (sec_indices if self.compress_ratio
                                  else _pad_extra_indices_for_flashmla(sec_indices))
            topk_length = sec_lens_fm
            page_block_size = k_cache.size(1)
        else:
            indices_in_kvcache = decode_window.disabled_indices
            topk_length = decode_window.disabled_topk_length
            k_cache = extra_k_cache
            page_block_size = extra_k_cache.size(1)

        padded_q, padded_sink, orig_heads = _pad_query_heads(q_dec, attn_sink)
        sched_meta = self._get_flash_mla_sched_meta(meta, padded_q.size(2), bsz, page_block_size, extra_k_cache.size(1))

        output, _ = self.flash_mla.flash_mla_with_kvcache(
            padded_q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=self.head_dim,
            tile_scheduler_metadata=sched_meta,
            softmax_scale=self.scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices_in_kvcache,
            attn_sink=padded_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=decode_window.indices,
            topk_length=topk_length,
            extra_topk_length=decode_window.topk_length,
        )
        return output[:, :, :orig_heads].transpose(0, 1).contiguous()

    def _forward_decode_verify(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None,
        *,
        write_window: bool = True,
        extra_kv_cache: torch.Tensor | None = None,
        extra_kv_indices: torch.Tensor | None = None,
        extra_kv_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multi-token speculative verify (fixed ``s_q`` or packed variable
        ``q_lens``) and bidirectional draft."""
        q_3d = q.flatten(0, 1) if q.dim() == 4 else q
        total_tokens, num_heads, _ = q_3d.shape
        if total_tokens == 0:
            return q.new_empty((1, 0, num_heads, self.head_dim))
        if not q_3d.is_contiguous():
            q_3d = q_3d.contiguous()
        kv_2d = kv.reshape(total_tokens, self.head_dim)

        verify = meta.decode_verify
        assert verify is not None
        if meta.window_snapshot_fn is not None:
            meta.window_snapshot_fn(window_state_fp8, slot, meta)

        if verify.needs_window_scratch:
            # Reuse one per-step scratch ring across all 40 sequential layers so the
            # buffer stays resident in L2 (and avoids 40x allocator churn in CG capture).
            bsz_s = slot.numel()
            if (verify.scratch_buf is None or verify.scratch_buf.dtype != window_state_fp8.dtype
                    or verify.scratch_buf.device != window_state_fp8.device
                    or tuple(verify.scratch_buf.shape) != (bsz_s, verify.scratch_ring_cap, window_state_fp8.size(-1))):
                verify.scratch_buf = torch.empty(
                    (bsz_s, verify.scratch_ring_cap, window_state_fp8.size(-1)),
                    dtype=window_state_fp8.dtype,
                    device=window_state_fp8.device,
                )
            swa_cache_attn = copy_window_ring_to_scratch_fp8(
                window_state_fp8, slot, meta.start_pos, self.window_size, verify.scratch_ring_cap,
                out=verify.scratch_buf,
            )
            if write_window:
                # Quantize kv_2d once and write to both scratch and main window ring in one launch.
                self._pack_window_fp8(
                    kv_2d,
                    swa_cache_attn,
                    verify.scratch_write_slot,
                    verify.scratch_write_pos,
                    dst2_cache=window_state_fp8,
                    slot2=verify.write_slot,
                    positions2=verify.write_pos,
                )
        else:
            swa_cache_attn = window_state_fp8
            if write_window:
                self._pack_window_fp8(kv_2d, window_state_fp8, verify.write_slot, verify.write_pos)

        is_padded_tok = verify.is_padded_token
        cute_max_stride = max(
            q_3d.stride(0),
            verify.window_indices.stride(0),
            verify.window_indices.size(-1),
            swa_cache_attn.size(0),
            swa_cache_attn.size(1),
            compressed_kv_cache.size(0) if compressed_kv_cache is not None else 0,
            compressed_kv_cache.size(1) if compressed_kv_cache is not None else 0,
            extra_kv_cache.size(0) if extra_kv_cache is not None else 0,
            extra_kv_cache.size(1) if extra_kv_cache is not None else 0,
            extra_kv_indices.stride(0) if extra_kv_indices is not None else 0,
            extra_kv_indices.size(-1) if extra_kv_indices is not None else 0,
        )
        use_cute = self._should_use_cute(num_heads, total_tokens, q_3d.device, max_stride=cute_max_stride)
        ones_t = meta.decode_ones
        zeros_t = meta.decode_zeros
        has_secondary = False
        sec_cache = None
        sec_indices = None
        sec_lens_fm = None
        sec_lens_cute = None

        if self.compress_ratio and meta.block_offsets.size(1) > 0:
            if compressed_kv_cache is None:
                raise ValueError(f'compressed_kv_cache is required for compress_ratio={self.compress_ratio}.')
            block_offsets = meta.block_offsets
            block_size = meta.block_size
            if index_out is not None:
                cache_key = (id(index_out), self.compress_ratio)
                cached = meta.decode_comp_cache.get(cache_key)
                if cached is not None and cached[0] is index_out:
                    _, sec_indices, sec_lens_fm, sec_lens_cute = cached
                    if use_cute and sec_lens_cute is None:
                        z = zeros_t if zeros_t is not None else torch.zeros_like(index_out.topk_length)
                        sec_lens_cute = torch.where(is_padded_tok, z, index_out.topk_length)
                        meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
                    elif (not use_cute) and sec_lens_fm is None:
                        o = ones_t if ones_t is not None else torch.ones_like(index_out.topk_length)
                        sec_lens_fm = torch.where(is_padded_tok, o, index_out.topk_length)
                        meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
                else:
                    sec_indices = build_decode_verify_compressed_sparse_indices(
                        index_out.indices_in_kvcache, block_offsets, verify.token_seq, block_size, self.compress_ratio)
                    if use_cute:
                        z = zeros_t if zeros_t is not None else torch.zeros_like(index_out.topk_length)
                        sec_lens_cute = torch.where(is_padded_tok, z, index_out.topk_length)
                    else:
                        o = ones_t if ones_t is not None else torch.ones_like(index_out.topk_length)
                        sec_lens_fm = torch.where(is_padded_tok, o, index_out.topk_length)
                    meta.decode_comp_cache[cache_key] = (index_out, sec_indices, sec_lens_fm, sec_lens_cute)
            else:
                decode_ratio = meta.get_ratio_meta(self.compress_ratio).decode
                raw_len = decode_ratio.topk_length
                sec_indices = decode_ratio.indices
                if sec_indices is None:
                    sec_indices = build_decode_verify_prefix_compressed_sparse_indices(
                        raw_len, block_offsets, verify.token_seq, block_size, self.compress_ratio)
                    decode_ratio.indices = sec_indices
                if use_cute:
                    z = zeros_t if zeros_t is not None else torch.zeros_like(raw_len)
                    sec_lens_cute = torch.where(is_padded_tok, z, raw_len)
                else:
                    o = ones_t if ones_t is not None else torch.ones_like(raw_len)
                    sec_lens_fm = torch.where(is_padded_tok, o, raw_len)
            sec_cache = compressed_kv_cache
            has_secondary = True
        elif extra_kv_cache is not None:
            if extra_kv_indices is None or extra_kv_lens is None:
                raise ValueError('extra_kv_indices and extra_kv_lens are required with extra_kv_cache.')
            sec_cache = extra_kv_cache
            sec_indices = extra_kv_indices
            if use_cute:
                z = zeros_t if zeros_t is not None else torch.zeros_like(extra_kv_lens)
                sec_lens_cute = torch.where(is_padded_tok, z, extra_kv_lens)
            else:
                o = ones_t if ones_t is not None else torch.ones_like(extra_kv_lens)
                sec_lens_fm = torch.where(is_padded_tok, o, extra_kv_lens)
            has_secondary = True

        if use_cute and has_secondary and sec_indices is not None:
            if not can_launch_v41_sparse_mla_cute(
                total_tokens, max(cute_max_stride, sec_indices.stride(0), sec_indices.size(-1))
            ):
                use_cute = False
                if sec_lens_fm is None:
                    o = ones_t if ones_t is not None else torch.ones_like(sec_lens_cute)
                    sec_lens_fm = torch.where(is_padded_tok, o, sec_lens_cute)

        if use_cute:
            out_3d = v41_sparse_mla_cute(
                q_3d,
                swa_cache_attn,
                verify.window_indices,
                verify.window_topk_length,
                compressed_cache=sec_cache if has_secondary else None,
                compressed_indices=sec_indices if has_secondary else None,
                compressed_lens=sec_lens_cute if has_secondary else None,
                attn_sink=attn_sink,
                scale=self.scale,
            )
            return out_3d.unsqueeze(0)

        extra_k_cache = swa_cache_attn.unsqueeze(2) if swa_cache_attn.dim() == 3 else swa_cache_attn
        if has_secondary:
            k_cache = sec_cache if sec_cache.dim() == 4 else sec_cache.unsqueeze(2)
            indices_in_kvcache = (sec_indices if self.compress_ratio
                                  else _pad_extra_indices_for_flashmla(sec_indices))
            topk_length = sec_lens_fm
            page_block_size = k_cache.size(1)
        else:
            indices_in_kvcache = verify.disabled_indices
            topk_length = verify.disabled_topk_length
            k_cache = extra_k_cache
            page_block_size = extra_k_cache.size(1)

        q_4d = q_3d.unsqueeze(1)
        padded_q, padded_sink, orig_heads = _pad_query_heads(q_4d, attn_sink)
        sched_meta = self._get_flash_mla_sched_meta(
            meta, padded_q.size(2), total_tokens, page_block_size, extra_k_cache.size(1))

        output, _ = self.flash_mla.flash_mla_with_kvcache(
            padded_q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=self.head_dim,
            tile_scheduler_metadata=sched_meta,
            softmax_scale=self.scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices_in_kvcache,
            attn_sink=padded_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=verify.window_indices,
            topk_length=topk_length,
            extra_topk_length=verify.window_topk_length_flashmla,
        )
        return output[:, 0, :orig_heads].unsqueeze(0).contiguous()

    @staticmethod
    def paged_prefill_enabled(
        max_kv_seqlen: int | None,
        total_tokens: int | None = None,
        *,
        compress_ratio: int = 1,
        sum_kv_seqlen: int | None = None,
    ) -> bool:
        """Host-only Pareto dispatch policy shared with the replay-tail graph
        key.

        H200 measurements show paged FP8 ``flash_mla_with_kvcache`` beats
        ``flatten_v4_kv + flash_mla_sparse_fwd`` by 1.1x-2.41x when compressed
        entries per query token ``(sum_kv // ratio) / total_tokens >= 48``
        (e.g., YOCO L20..39 128-tok replay tails and 125K AgentX mixed chunks),
        while full 2K-8K prefill chunks stay faster on ``flash_mla_sparse_fwd``.
        """
        mode = os.getenv('LMDEPLOY_V41_PAGED_PREFILL_MLA', '1').strip().lower()
        if mode in ('0', 'false', 'off', 'no'):
            return False
        min_kv = int(os.getenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_KV', '4096'))
        if (max_kv_seqlen or 0) < min_kv:
            return False
        if min_kv <= 0 or total_tokens is None or total_tokens <= 0:
            return True
        min_ratio = int(os.getenv('LMDEPLOY_V41_PAGED_PREFILL_MIN_RATIO', '48'))
        if min_ratio <= 0:
            return True
        kv_total = sum_kv_seqlen if sum_kv_seqlen is not None else (max_kv_seqlen or 0)
        comp_entries = kv_total // max(compress_ratio, 1)
        return comp_entries >= min_ratio * total_tokens

    def _should_use_paged_prefill(self, meta, q_3d, index_out) -> bool:
        """Decide whether prefill should execute via the paged sparse attention
        path."""
        total_tokens = q_3d.size(0) if hasattr(q_3d, 'size') else getattr(meta, 'sum_q_seqlen', None)
        return (self.compress_ratio > 0 and index_out is not None and not self.deterministic
                and not getattr(meta, 'force_exact_swa', False)
                and q_3d.is_cuda and self.head_dim == 512 and self._flatten_v4_kv_fn is None
                and meta.block_offsets.size(1) > 0
                and self.paged_prefill_enabled(
                    meta.max_kv_seqlen,
                    total_tokens,
                    compress_ratio=self.compress_ratio,
                    sum_kv_seqlen=getattr(meta, 'sum_kv_seqlen', None),
                ))

    def _get_prefill_swa(self, meta: V41AttentionMetadata, slot: torch.Tensor) -> _V41PrefillSwaMeta:
        """Return cached or freshly built SWA metadata for a prefill step."""
        if meta.prefill_swa is not None:
            return meta.prefill_swa
        shared = meta.prefill_shared
        r0 = meta.ratio_meta.get(0)
        flat = r0.prefill if r0 is not None else None
        if flat is not None:
            lens, cu = flat.flat_kv_lens, flat.cu_seqlens_k
            total, max_len = flat.total_flat_kv_tokens, flat.max_flat_kv_len
        else:
            # Static replay binds only r1. Record the prefix sum in the graph
            # so live window lengths can change within the same capture bucket.
            lens = shared.uncompressed_kv_lens.to(torch.int32)
            cu = lens.new_zeros(lens.numel() + 1)
            torch.cumsum(lens, dim=0, out=cu[1:])
            total = (meta.sum_q_seqlen or shared.token_seq.numel()) + lens.numel() * self.window_size
            max_len = min(self.window_size, meta.max_kv_seqlen or 0) + (meta.max_q_seqlen or 0)
        indices, cute, fm, padded = build_prefill_swa_sparse_indices(
            meta.start_pos, meta.q_seqlens, shared.token_seq, shared.token_pos, slot, cu,
            self.window_size, kv_floor=meta.kv_floor)
        meta.prefill_swa = _V41PrefillSwaMeta(cu, lens, total, max_len, indices, cute, fm, padded)
        return meta.prefill_swa

    def _forward_prefill_paged(
        self,
        q_3d: torch.Tensor,
        raw_kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor,
        slot: torch.Tensor,
        index_out: V4IndexerOutput,
        *,
        write_window: bool = True,
    ) -> torch.Tensor:
        """Attend directly to compressed pages and a compact per-layer SWA
        buffer."""
        swa = self._get_prefill_swa(meta, slot)
        # Read the old ring before snapshot and mutation. The next layer can
        # overwrite these pages once attention has consumed them on this stream.
        swa_fp8 = pack_prefill_swa_fp8(
            window_state_fp8, raw_kv, slot, meta.start_pos, meta.cu_q_seqlens, swa.swa_cu, swa.swa_lens,
            self.window_size, swa.total_swa_tokens, swa.max_swa_len, kv_floor=meta.kv_floor,
            out=meta.prefill_swa_fp8_buf)
        meta.prefill_swa_fp8_buf = swa_fp8
        if meta.window_snapshot_fn is not None:
            meta.window_snapshot_fn(window_state_fp8, slot, meta)
        if write_window:
            window = meta.prefill_window
            self._pack_window_fp8(raw_kv, window_state_fp8, window.slot, window.ring_pos)

        key = (id(index_out), self.compress_ratio)
        cached = meta.decode_comp_cache.get(key)
        if cached is not None and cached[0] is index_out:
            _, comp_indices, comp_lens_fm, comp_lens_cute = cached
        else:
            comp_indices = build_decode_verify_compressed_sparse_indices(
                index_out.indices_in_kvcache, meta.block_offsets, meta.prefill_shared.token_seq,
                meta.block_size, self.compress_ratio)
            # FlashMLA processes one sentinel on padded rows. CuTe can skip them.
            comp_indices[:, 0, 0].masked_fill_(swa.is_padded_tok, -1)
            comp_lens_fm = index_out.topk_length.masked_fill(swa.is_padded_tok, 1)
            comp_lens_cute = index_out.topk_length.masked_fill(swa.is_padded_tok, 0)
            meta.decode_comp_cache[key] = (index_out, comp_indices, comp_lens_fm, comp_lens_cute)

        tokens, heads, _ = q_3d.shape
        max_stride = max(q_3d.stride(0), swa.swa_indices.stride(0), comp_indices.stride(0),
                         swa_fp8.size(0), swa_fp8.size(1), compressed_kv_cache.size(0), compressed_kv_cache.size(1))
        if self._should_use_cute(heads, tokens, q_3d.device, max_stride=max_stride):
            out = v41_sparse_mla_cute(
                q_3d, swa_fp8, swa.swa_indices, swa.swa_topk_len_cute,
                compressed_cache=compressed_kv_cache, compressed_indices=comp_indices,
                compressed_lens=comp_lens_cute, attn_sink=attn_sink, scale=self.scale)
            return out.unsqueeze(0)

        k_cache = compressed_kv_cache if compressed_kv_cache.dim() == 4 else compressed_kv_cache.unsqueeze(2)
        q_4d, sink, orig_heads = _pad_query_heads(q_3d.unsqueeze(1), attn_sink)
        sched = self._get_flash_mla_sched_meta(
            meta, q_4d.size(2), tokens, k_cache.size(1), swa_fp8.size(1),
            topk_length=comp_lens_fm, extra_topk_length=swa.swa_topk_len_fm)
        output, _ = self.flash_mla.flash_mla_with_kvcache(
            q_4d, k_cache=k_cache, block_table=None, cache_seqlens=None, head_dim_v=self.head_dim,
            tile_scheduler_metadata=sched, softmax_scale=self.scale, causal=False, is_fp8_kvcache=True,
            indices=comp_indices, attn_sink=sink, topk_length=comp_lens_fm, extra_k_cache=swa_fp8,
            extra_indices_in_kvcache=swa.swa_indices, extra_topk_length=swa.swa_topk_len_fm)
        return output[:, 0, :orig_heads].unsqueeze(0).contiguous()

    def _deterministic_swa_fp8_enabled(self, meta=None) -> bool:
        """Return whether flatten prefill should quantize current-chunk SWA KV
        to match the ring buffer FP8 format."""
        if self.deterministic or getattr(meta, 'force_exact_swa', False):
            return True
        raw = os.environ.get('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '').strip().lower()
        if raw in ('1', 'true', 'on', 'yes'):
            return True
        if raw in ('0', 'false', 'off', 'no'):
            return False
        return False

    def _forward_prefill(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None,
        *,
        write_window: bool = True,
    ) -> torch.Tensor:
        """Run Sparse MLA plus SWA prefill attention on CUDA."""
        q_3d = q.flatten(0, 1) if q.dim() == 4 else q
        total_tokens, num_heads, _ = q_3d.shape
        if total_tokens == 0:
            return q.new_empty((1, 0, num_heads, self.head_dim))

        raw_kv = kv.reshape(total_tokens, self.head_dim)
        if self.compress_ratio and compressed_kv_cache is None:
            raise ValueError(f'compressed_kv_cache is required for compress_ratio={self.compress_ratio}.')
        if self._should_use_paged_prefill(meta, q_3d, index_out):
            return self._forward_prefill_paged(
                q_3d.contiguous(), raw_kv, attn_sink, meta, window_state_fp8, compressed_kv_cache, slot,
                index_out, write_window=write_window)

        prefill_ratio = meta.get_ratio_meta(self.compress_ratio).prefill
        if self.compress_ratio:
            fp8_comp = compressed_kv_cache.squeeze(2) if compressed_kv_cache.dim() == 4 else compressed_kv_cache
            if index_out is not None:
                compress_topk = index_out.indices_in_kvcache
                compress_width = compress_topk.size(1)
            else:
                compress_topk = None
                compress_width = prefill_ratio.compress_width
        else:
            fp8_comp = None
            compress_topk = None
            compress_width = 0

        # Mandatory ordering:
        #   flatten_v4_kv -> snapshot_window_slots_fp8 -> pack_window_tokens_fp8 -> attention
        # Flatten reads the pre-chunk window; snapshot captures pre-mutation
        # window slots before pack_window_tokens_fp8 writes new tokens.
        flat_raw_kv = (
            _quantize_dequantize_swa_kv_fp8(raw_kv)
            if (self._deterministic_swa_fp8_enabled(meta)
                and raw_kv.size(-1) == V4_FLASHMLA_D_NOPE + V4_FLASHMLA_D_ROPE)
            else raw_kv
        )
        flat_kv, cu_seqlens_k = self._flatten_v4_kv(
            window_state_fp8,
            meta.block_offsets,
            meta.kv_seqlens,
            self.window_size,
            self.compress_ratio,
            prefill_ratio.total_flat_kv_tokens,
            prefill_ratio.max_flat_kv_len,
            cu_seqlens_k=prefill_ratio.cu_seqlens_k,
            flat_kv_lens=prefill_ratio.flat_kv_lens,
            cu_q_seqlens=meta.cu_q_seqlens,
            fp8_compressed_kv_cache=fp8_comp,
            slot=slot,
            raw_kv=flat_raw_kv,
            raw_kv_lens=meta.q_seqlens,
            start_pos=meta.start_pos,
            kv_floor=meta.kv_floor,
        )

        if meta.window_snapshot_fn is not None:
            meta.window_snapshot_fn(window_state_fp8, slot, meta)

        if write_window:
            prefill_window = meta.prefill_window
            self._pack_window_fp8(raw_kv, window_state_fp8, prefill_window.slot, prefill_window.ring_pos)

        prefill_shared = meta.prefill_shared
        topk_indices, topk_length = build_prefill_sparse_indices(
            start_pos=meta.start_pos,
            total_lens=meta.kv_seqlens,
            token_seq=prefill_shared.token_seq,
            token_pos=prefill_shared.token_pos,
            cu_seqlens_k=cu_seqlens_k,
            uncompressed_kv_lens=prefill_shared.uncompressed_kv_lens,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            compress_topk=compress_topk,
            compress_width=compress_width,
            kv_floor=meta.kv_floor,
        )

        q_flat, padded_sink, orig_heads = _pad_query_heads(q_3d, attn_sink)
        if not q_flat.is_contiguous():
            q_flat = q_flat.contiguous()
        out = self.flash_mla.flash_mla_sparse_fwd(
            q_flat,
            flat_kv,
            topk_indices,
            sm_scale=self.scale,
            attn_sink=padded_sink,
            topk_length=topk_length,
        )
        return out[0][:, :orig_heads].unsqueeze(0)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None = None,
        *,
        write_window: bool = True,
        extra_kv_cache: torch.Tensor | None = None,
        extra_kv_indices: torch.Tensor | None = None,
        extra_kv_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run DeepSeek-V4.1 sparse attention, returning ``[1, T, H, D]``."""
        if meta.ring_storage_capacity is not None and window_state_fp8.size(1) != meta.ring_storage_capacity:
            raise ValueError(f'Window cache has {window_state_fp8.size(1)} rows but attention indices '
                             f'were built for ring_storage_capacity={meta.ring_storage_capacity}.')
        if attn_sink.dtype != torch.float32:
            attn_sink = attn_sink.to(torch.float32)
        if not attn_sink.is_contiguous():
            attn_sink = attn_sink.contiguous()
        if meta.is_decoding:
            if meta.decode_verify is not None:
                return self._forward_decode_verify(
                    q,
                    kv,
                    attn_sink,
                    meta,
                    window_state_fp8,
                    compressed_kv_cache,
                    slot,
                    index_out,
                    write_window=write_window,
                    extra_kv_cache=extra_kv_cache,
                    extra_kv_indices=extra_kv_indices,
                    extra_kv_lens=extra_kv_lens,
                )
            return self._forward_decode(
                q,
                kv,
                attn_sink,
                meta,
                window_state_fp8,
                compressed_kv_cache,
                slot,
                index_out,
                write_window=write_window,
                extra_kv_cache=extra_kv_cache,
                extra_kv_indices=extra_kv_indices,
                extra_kv_lens=extra_kv_lens,
            )
        return self._forward_prefill(
            q,
            kv,
            attn_sink,
            meta,
            window_state_fp8,
            compressed_kv_cache,
            slot,
            index_out,
            write_window=write_window,
        )

    __call__ = forward


def warmup_v41_attn_kernels(
    device: torch.device | str | int | None = None,
    *,
    heads: int | tuple[int, ...] = (8, ),
    window_size: int = V41_WINDOW_SIZE,
    block_size: int = V41_BLOCK_SIZE,
    index_topk: int = 512,
    candidate_topk_blocks: int = 2048,
    candidate_block_size: int = 8,
) -> None:
    """Pre-compile V4.1 attention, indexer, compressor, and mHC kernels ahead
    of first request.

    Eliminates cold-start Triton/TileLang/CuTe/CUDA JIT compilation spikes on
    the first prefill (``8K``/``32K``) and candidate-selection requests. Safe
    to call on any CUDA device (no-op on CPU).
    """
    if not torch.cuda.is_available():
        return
    if device is None:
        dev = torch.device('cuda', torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device('cuda', device)
    else:
        dev = torch.device(device)
    if dev.type != 'cuda':
        return

    with torch.cuda.device(dev):
        # 1. Shifted mHC decode (1-kernel CUDA + fallback) & prefill kernels.
        try:
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import (
                hc_mixes_prefill,
                hc_post_expand_aux_mean,
                hc_post_expand_rms_norm,
                split_hc_fn_bf16x2,
                warmup_shifted_mhc_5120,
            )

            warmup_shifted_mhc_5120(dev)
            fn_w = torch.zeros((24, 20480), dtype=torch.float32, device=dev)
            hi_w, lo_w = split_hc_fn_bf16x2(fn_w)
            sc_w = torch.zeros((3, ), dtype=torch.float32, device=dev)
            bs_w = torch.zeros((24, ), dtype=torch.float32, device=dev)
            nw_w = torch.ones((5120, ), dtype=torch.bfloat16, device=dev)
            x_h = torch.zeros((1, 160, 4, 5120), dtype=torch.bfloat16, device=dev)
            hc_mixes_prefill(x_h, hi_w, lo_w, sc_w, bs_w)
            sub_o = torch.zeros((1, 1, 5120), dtype=torch.bfloat16, device=dev)
            res_o = torch.zeros((1, 1, 4, 5120), dtype=torch.bfloat16, device=dev)
            pre_o = torch.full((1, 1, 4), 0.25, dtype=torch.float32, device=dev)
            post_o = torch.ones((1, 1, 4), dtype=torch.float32, device=dev)
            comb_o = torch.eye(4, dtype=torch.float32, device=dev).view(1, 1, 4, 4)
            hc_post_expand_aux_mean(sub_o, res_o, post_o, comb_o)
            hc_post_expand_rms_norm(sub_o, res_o, post_o, comb_o, pre_o, nw_w, return_aux_mean=True)
        except Exception:
            pass

        # 2. Unpadded CuTe sparse MLA + head padding + window packing + flatten + sparse indices.
        try:
            warmup_v41_sparse_mla_cute(dev, heads=heads)
        except Exception:
            pass

        try:
            from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
            from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import (
                is_sparse_index_topk_supported,
                sparse_index_topk,
            )
            from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
            from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
            from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
            from lmdeploy.pytorch.kernels.cuda.v41_indexer import (
                _fill_prefix_topk_kernel,
                _select_from_candidates,
                gather_paged_index_k,
                select_candidate_blocks,
            )
            from lmdeploy.pytorch.kernels.cuda.v41_mqa_logits import (
                candidate_fp8_paged_mqa_logits,
                r2_fp8_paged_mqa_logits,
                sm90_wgmma_mqa_supported,
            )

            h0 = heads[0] if isinstance(heads, (tuple, list)) else int(heads)
            if h0 < 64:
                _pad_query_heads(
                    torch.zeros((4, h0, 512), dtype=torch.bfloat16, device=dev),
                    torch.zeros((h0, ), dtype=torch.float32, device=dev),
                )

            ring_cap = V41_SWA_RING_CAPACITY if window_size == V41_WINDOW_SIZE else window_size
            win_fp8 = torch.zeros((2, ring_cap, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=dev)
            kv_tok = torch.zeros((4, 512), dtype=torch.bfloat16, device=dev)
            slot_4 = torch.zeros((4, ), dtype=torch.long, device=dev)
            pos_4 = torch.arange(4, dtype=torch.long, device=dev)
            pack_window_tokens_fp8(kv_tok, win_fp8, slot_4, pos_4)
            pack_window_tokens_fp8(kv_tok, win_fp8, slot_4, pos_4, dst2_cache=win_fp8, slot2=slot_4, positions2=pos_4)

            slot_1 = torch.zeros((1, ), dtype=torch.long, device=dev)
            bo_1 = torch.zeros((1, 2), dtype=torch.int32, device=dev)
            cu_q_pre = torch.tensor([0, 4], dtype=torch.int32, device=dev)
            kv_len_4 = torch.tensor([4], dtype=torch.int32, device=dev)
            q_len_4 = torch.tensor([4], dtype=torch.int32, device=dev)
            start_0 = torch.tensor([0], dtype=torch.long, device=dev)
            cu_q_dec = torch.tensor([0, 1], dtype=torch.int32, device=dev)
            kv_len_dec = torch.tensor([2], dtype=torch.int32, device=dev)

            class _WarmMeta:
                def __init__(self, is_dec: bool, cu_q: torch.Tensor, kv_l: torch.Tensor, max_q: int):
                    self.is_decoding = is_dec
                    self.cu_q_seqlens = cu_q
                    self.kv_seqlens = kv_l
                    self.max_q_seqlen = max_q

            c2_state = torch.zeros((2, 2, 2, 512), dtype=torch.float32, device=dev)
            kv_f32 = torch.zeros((4, 512), dtype=torch.float32, device=dev)
            c2_compress_and_update_state(kv_f32, kv_f32, c2_state, slot_1, _WarmMeta(False, cu_q_pre, kv_len_4, 4))
            c2_compress_and_update_state(
                kv_f32[:1], kv_f32[:1], c2_state, slot_1, _WarmMeta(True, cu_q_dec, kv_len_dec, 1))

            write_floor = torch.zeros((1,), dtype=torch.int32, device=dev)
            for ratio in (1, 2):
                epb = block_size // ratio
                comp_fp8 = torch.zeros((2, epb, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=dev)
                idx_cache = torch.zeros((2, epb, 1, 132), dtype=torch.uint8, device=dev)
                k_vals, k_scales = _get_v4_packed_index_cache_views(idx_cache, 128)
                idx_k_bf16 = torch.zeros((4, 128), dtype=torch.bfloat16, device=dev)
                for floor in (None, write_floor):
                    fill_compressed_kv(kv_tok, None, cu_q_pre, kv_len_4, bo_1, ratio, block_size, 4,
                                       fp8_cache=comp_fp8, is_decoding=False, write_floor=floor)
                    fill_compressed_kv(idx_k_bf16, k_vals, cu_q_pre, kv_len_4, bo_1, ratio, block_size, 4,
                                       kv_scale_cache=k_scales, is_decoding=False, write_floor=floor)
                fill_compressed_kv(kv_tok[:1], None, cu_q_dec, kv_len_dec, bo_1, ratio, block_size, 1,
                                   fp8_cache=comp_fp8, is_decoding=True)
                fill_compressed_kv(idx_k_bf16[:1], k_vals, cu_q_dec, kv_len_dec, bo_1, ratio, block_size, 1,
                                   kv_scale_cache=k_scales, is_decoding=True)
                flatten_v4_kv(
                    win_fp8, bo_1, kv_len_4, window_size, ratio, 4 + 4 // ratio, 4 + 4 // ratio,
                    cu_q_seqlens=cu_q_pre, fp8_compressed_kv_cache=comp_fp8, slot=slot_1,
                    raw_kv=kv_tok, raw_kv_lens=q_len_4, start_pos=start_0,
                )
                gather_paged_index_k(idx_cache, bo_1, kv_len_4, ratio, 4 // ratio, sum_kv_seqlen=4)

            flatten_v4_kv(
                win_fp8, bo_1, kv_len_4, window_size, 0, 4, 4,
                cu_q_seqlens=cu_q_pre, slot=slot_1, raw_kv=kv_tok, raw_kv_lens=q_len_4, start_pos=start_0,
            )

            # Sparse index builders (prefill + decode).
            tok_seq = torch.zeros((4, ), dtype=torch.long, device=dev)
            tok_pos = torch.arange(4, dtype=torch.long, device=dev)
            cu_k_pre = torch.tensor([0, 8], dtype=torch.int32, device=dev)
            unkv_l = torch.tensor([4], dtype=torch.long, device=dev)
            ctopk = torch.zeros((4, index_topk), dtype=torch.int32, device=dev)
            build_prefill_sparse_indices(start_0, kv_len_4, tok_seq, tok_pos, cu_k_pre, unkv_l,
                                         window_size, 1, compress_topk=ctopk, compress_width=index_topk)
            build_prefill_sparse_indices(start_0, kv_len_4, tok_seq, tok_pos, cu_k_pre, unkv_l,
                                         window_size, 0, compress_topk=None, compress_width=0)
            build_decode_window_sparse_indices(kv_len_dec, start_0, torch.zeros((1, ), dtype=torch.bool, device=dev),
                                               window_size, ring_capacity=ring_cap)
            build_decode_compressed_sparse_indices(ctopk[:1].unsqueeze(1), bo_1, block_size, 1)
            build_decode_compressed_sparse_indices(ctopk[:1].unsqueeze(1), bo_1, block_size, 2)
            build_decode_prefix_compressed_sparse_indices(torch.tensor([2], dtype=torch.int32, device=dev),
                                                          bo_1, block_size, 1)
            build_decode_prefix_compressed_sparse_indices(torch.tensor([2], dtype=torch.int32, device=dev),
                                                          bo_1, block_size, 2)
            build_decode_verify_window_sparse_indices(
                kv_len_4, start_0, q_len_4, tok_seq, tok_pos, slot_1, window_size, ring_capacity=ring_cap)
            build_decode_verify_compressed_sparse_indices(ctopk[:2], bo_1, tok_seq[:2], block_size, 1)
            build_decode_verify_compressed_sparse_indices(ctopk[:2], bo_1, tok_seq[:2], block_size, 2)
            build_decode_verify_prefix_compressed_sparse_indices(
                torch.tensor([2, 2], dtype=torch.int32, device=dev), bo_1, tok_seq[:2], block_size, 1)
            build_decode_verify_prefix_compressed_sparse_indices(
                torch.tensor([2, 2], dtype=torch.int32, device=dev), bo_1, tok_seq[:2], block_size, 2)

            # Speculative rollback / scratch-copy kernels (both ROWS_PER_CTA=1 and 4).
            copy_window_ring_to_scratch_fp8(win_fp8, slot_1, start_0, window_size, window_size + 4)
            copy_window_ring_to_scratch_fp8(
                win_fp8,
                torch.zeros((16, ), dtype=torch.long, device=dev),
                torch.zeros((16, ), dtype=torch.long, device=dev),
                window_size,
                window_size + 4,
            )
            win_4d = win_fp8.unsqueeze(0)
            r2_5d = c2_state.unsqueeze(0)
            eng_h = torch.zeros((1, 2, 3), dtype=torch.int64, device=dev)
            tx_w = begin_v41_spec_transaction(
                slot_1, start_0, 2,
                window_state_fp8=win_4d, r2_state=r2_5d, engram_history=eng_h,
            )
            commit_v41_spec_state(
                torch.ones((1, ), dtype=torch.int32, device=dev), tx_w,
                window_state_fp8=win_4d, r2_state=r2_5d, engram_history=eng_h,
                verify_compressed_ids=torch.zeros((2, ), dtype=torch.int64, device=dev),
            )

            # Short-context prefix topk bypass kernel.
            if _HAS_TRITON:
                prefix_out = torch.empty((2, index_topk), dtype=torch.int32, device=dev)
                _fill_prefix_topk_kernel[(2, triton.cdiv(index_topk, min(256, triton.next_power_of_2(index_topk))))](
                    torch.tensor([4, 2], dtype=torch.int32, device=dev),
                    prefix_out,
                    4,
                    prefix_out.stride(0),
                    TOPK=index_topk,
                    BLOCK_K=min(256, triton.next_power_of_2(index_topk)),
                    num_warps=4,
                )

            # Indexer scoring, candidate selection, gather, and TileLang radix topk (k=512 & k=2048).
            ones_2 = torch.ones((2, ), dtype=torch.int32, device=dev)
            if is_sparse_index_topk_supported(index_topk):
                sc_512 = torch.zeros((2, index_topk + 16), dtype=torch.float32, device=dev)
                sl_512 = torch.full((2, ), index_topk + 16, dtype=torch.int32, device=dev)
                sparse_index_topk(sc_512, ones_2, sl_512, k=index_topk, fill=-1, descending=True)
            if is_sparse_index_topk_supported(candidate_topk_blocks):
                sc_2048 = torch.zeros((2, candidate_topk_blocks + 16), dtype=torch.float32, device=dev)
                sl_2048 = torch.full((2, ), candidate_topk_blocks + 16, dtype=torch.int32, device=dev)
                sparse_index_topk(sc_2048, ones_2, sl_2048, k=candidate_topk_blocks, fill=-1, descending=True)
            logits_c = torch.zeros((2, 64), dtype=torch.float32, device=dev)
            cl_c = torch.full((2, ), 64, dtype=torch.int32, device=dev)
            cand_b = select_candidate_blocks(logits_c, cl_c, topk_blocks=4, block_size=candidate_block_size)
            _select_from_candidates(logits_c, cand_b, cl_c, index_topk=min(index_topk, 32),
                                    block_size=candidate_block_size, ones_q=ones_2)

            if deep_gemm_prefill_mqa_supported(dev, 32):
                import deep_gemm

                q_mqa = torch.zeros((4, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
                k_mqa = torch.zeros((16, 128), dtype=torch.float8_e4m3fn, device=dev)
                ks_mqa = torch.ones((16, ), dtype=torch.float32, device=dev)
                w_mqa = torch.ones((4, 32), dtype=torch.float32, device=dev)
                st_mqa = torch.zeros((4, ), dtype=torch.int32, device=dev)
                en_mqa = torch.full((4, ), 16, dtype=torch.int32, device=dev)
                deep_gemm.fp8_mqa_logits(q_mqa, (k_mqa, ks_mqa), w_mqa, st_mqa, en_mqa, False, 16)

            if sm90_wgmma_mqa_supported(dev, 128, 32):
                q_w = torch.zeros((2, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
                ws_w = torch.ones((2, 32), dtype=torch.float32, device=dev)
                bo_w = torch.zeros((2, 2), dtype=torch.int32, device=dev)
                cl_w = torch.full((2, ), 16, dtype=torch.int32, device=dev)
                idx_r2 = torch.zeros((2, 32, 1, 132), dtype=torch.uint8, device=dev)
                r2_fp8_paged_mqa_logits(q_w, ws_w, idx_r2, bo_w, cl_w, 32, is_decoding=True)
                r2_fp8_paged_mqa_logits(q_w, ws_w, idx_r2, bo_w, cl_w, 32, is_decoding=False)
                idx_r1 = torch.zeros((2, 64, 1, 132), dtype=torch.uint8, device=dev)
                cb_w = torch.zeros((2, 2), dtype=torch.int32, device=dev)
                candidate_fp8_paged_mqa_logits(q_w, ws_w, idx_r1, bo_w, cb_w, cl_w,
                                               candidate_block_size=candidate_block_size,
                                               is_decoding=True, max_k_seqlen=64)
                candidate_fp8_paged_mqa_logits(q_w, ws_w, idx_r1, bo_w, cb_w, cl_w,
                                               candidate_block_size=candidate_block_size,
                                               is_decoding=False, max_k_seqlen=64)
        except Exception:
            pass
        torch.cuda.synchronize(dev)


class CudaV41AttentionImpl(V41AttentionRunner, V41AttentionImpl):
    """Use the runner directly, retaining its dispatch and per-layer kernel
    caches."""

    pack_window_tokens_fp8 = staticmethod(pack_window_tokens_fp8)
    copy_ring_to_replica_fp8 = staticmethod(copy_ring_to_replica_fp8)
    begin_spec_transaction = staticmethod(begin_v41_spec_transaction)
    commit_spec_state = staticmethod(commit_v41_spec_state)

    def warmup_attention(self, device, head_dim, num_local_heads):
        """Warm up CUDA attention and SWA kernels for the configured head
        layout."""
        warmup_v41_attn_kernels(device, heads=(num_local_heads,), window_size=self.window_size,
                                block_size=V41_BLOCK_SIZE)

    def supports_spec_transaction(self, state_offsets):
        """Return whether speculative KV transaction rollback is supported on
        this device."""
        return state_offsets.is_cuda
