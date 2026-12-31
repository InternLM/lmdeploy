# Copyright (c) OpenMMLab. All rights reserved.
"""CANN PoolKeyIndexer inputs shared by the GLM sparse attention layers."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from .utils import SocVersion


@lru_cache(maxsize=1)
def _get_indexer():
    try:
        import cann_ops_transformer  # noqa: F401
        return torch.ops.cann_ops_transformer.pool_key_indexer
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None


def prefill_lengths(meta):
    """Copy ragged request lengths once per forward, shared by all sparse
    layers."""
    lengths = getattr(meta, 'kpool_prefill_lengths', None)
    if lengths is None:
        lengths = (meta.q_seqlens.tolist(), meta.kv_seqlens.tolist())
    return lengths


@dataclass(frozen=True)
class PoolKeyMetadata:
    """Describe the visible pools and causal tail for each query in a packed
    batch."""
    query_ends: torch.Tensor
    pool_counts: torch.Tensor
    tails: torch.Tensor
    block_table: torch.Tensor
    visible: torch.Tensor

    @classmethod
    def for_prefill(cls, meta, tokens, pool_size, topk):
        """Build ragged prefill metadata or return None for the fallback
        selector."""
        # TND requires queries and at least one complete pool per request.
        # Prefill runs outside graph capture. Inspect the ragged batch once.
        q_lens, kv_lens = prefill_lengths(meta)
        if (not q_lens or len(q_lens) != len(kv_lens) or sum(q_lens) != tokens or max(kv_lens) <= topk
                or any(q <= 0 or kv < max(q, pool_size) for q, kv in zip(q_lens, kv_lens))):
            return None
        lengths = meta.kv_seqlens.long()
        ends = meta.q_seqlens.cumsum(0, dtype=torch.int64)
        request = torch.arange(len(q_lens), dtype=torch.int32, device=lengths.device)
        request = request.repeat_interleave(meta.q_seqlens, output_size=tokens)
        visible = (lengths - ends).int()[request.long()]
        visible = visible + torch.arange(1, tokens + 1, dtype=torch.int32, device=lengths.device)
        return cls(ends, lengths // pool_size, lengths % pool_size, meta.block_offsets.int().contiguous(), visible)

    @classmethod
    def for_decode(cls, meta, width, pool_size):
        """Prepare fixed-width decode metadata with empty attention for padding
        rows."""
        # Use the live device buffers on every replay. CANN needs a nonempty
        # pool even for dummy rows, but no dummy tokens may enter attention.
        lengths = meta.kv_seqlens.long()
        safe = lengths.clamp_min(pool_size)
        table = meta.block_offsets.masked_fill(lengths[:, None] < pool_size, 0)
        ends = torch.arange(1, lengths.numel() + 1, device=lengths.device, dtype=torch.int64) * width
        offsets = torch.arange(1, width + 1, device=lengths.device, dtype=torch.int64)
        visible = (lengths[:, None] - width + offsets).clamp_min(0).int().flatten()
        return cls(ends, safe // pool_size, safe % pool_size, table.int().contiguous(), visible)


def build_pool_key_metadata(meta, tokens, pool_size, topk):
    """Use native selection for long prefills and four-token MTP windows."""
    if (pool_size != 4 or topk != 2048 or meta is None
            or getattr(meta, 'block_size', None) != 64 or not tokens or not SocVersion.is_A3()
            or _get_indexer() is None):
        return None
    if meta.is_decoding or meta.is_multi_token_decoding:
        if tokens != 4 * meta.kv_seqlens.numel():
            return None
        return PoolKeyMetadata.for_decode(meta, 4, pool_size)
    return PoolKeyMetadata.for_prefill(meta, tokens, pool_size, topk)


def select_pool_keys(query, gate, cache, metadata, topk, pool_size, softmax_scale):
    """Run the per-head CANN selector and restore the causal token tail."""
    if (query.shape != (metadata.visible.numel(), 32, 128) or gate.shape != query.shape[:2]
            or cache.shape[1:] != (16, 1, 128) or cache.dtype != torch.bfloat16 or not cache.is_contiguous()):
        return None
    from .triton_ops.kpool import append_causal_tail

    # CANN applies D**-0.5 before the per-head ReLU. Preserve signed gates
    # until after the activation and account for that built-in scale once.
    weights = (gate.float() * (softmax_scale * query.size(-1)**0.5)).to(cache.dtype)
    indices, _ = _get_indexer()(
        query.to(cache.dtype).contiguous(), cache, weights.contiguous(), metadata.tails,
        actual_seq_q=metadata.query_ends, actual_seq_k=metadata.pool_counts,
        block_table=metadata.block_table, layout_q='TND', layout_k='PA_BBND',
        topk=topk, pool_size=pool_size, mask_mode=3)
    return append_causal_tail(indices, metadata.visible, topk, pool_size)


@dataclass(frozen=True)
class PrefillPlan:
    """Per-step metadata shared by all Ascend GLM attention layers."""

    selection: PoolKeyMetadata | None
    update: object | None
    dense: object | None


def pack_pool_indices(indices, pool_size):
    """Retain one index per complete group and one for a partial causal
    tail."""
    return torch.div(indices[:, ::pool_size], pool_size, rounding_mode='floor').contiguous()
