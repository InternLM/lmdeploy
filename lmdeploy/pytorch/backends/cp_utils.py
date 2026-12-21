# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass

import torch

from .attention import use_sparse_mla_prefill


def get_dcp_topk_workspace_size(num_rows: int, topk: int, dcp_size: int) -> int:
    """Per-rank candidate bytes for cache sizing, not a top-k chunk limit."""
    # Two INT32 index buffers (8 bytes), local pairs (8), gathered pairs (8 * D).
    return num_rows * topk * (16 + 8 * dcp_size)



def get_dcp_prefill_workspace_size(*, batch_size: int, kv_width: int, block_size: int, dcp_size: int) -> int:
    """Per-rank prefix KV budget shared by chunk planning and cache sizing.

    Target 64 MiB, enlarged if one virtual block per request needs more. FP8 caches also gather dequantized BF16 KV.
    """
    # Simultaneous BF16 buffers: one local block, D gathered, D reordered.
    minimum = batch_size * block_size * (1 + 2 * dcp_size) * kv_width * 2
    return max(64 << 20, minimum)


def _attention_state_bytes(num_tokens: int, num_heads: int, head_dim: int, dtype: torch.dtype, sparse: bool) -> int:
    """Old, partial and merged attention outputs with FP32 LSE."""
    if sparse:
        # Sparse FlashMLA slices retain storage padded to 64-head multiples.
        num_heads = (num_heads + 63) // 64 * 64
    return num_tokens * num_heads * 3 * (head_dim * dtype.itemsize + 4)


def _dcp_mha_bytes(model_config, num_queries: int, num_kv: int) -> tuple[int, int]:
    """Return fixed and per-head bytes for dense KPool prefill."""
    text = model_config.llm_config
    heads, _ = model_config.get_num_qkv_head_by_tp()
    itemsize = model_config.dtype.itemsize
    # The restored latent KV, final output and current attention tile coexist.
    shared = num_kv * text.kv_lora_rank + num_queries * heads * text.v_head_dim
    per_head = num_kv * (text.qk_nope_head_dim + text.v_head_dim) + num_queries * text.v_head_dim
    if num_queries * heads * text.qk_nope_head_dim > 1 << 31:
        # A strided query view would still use the original, oversized row stride.
        per_head += num_queries * text.qk_nope_head_dim
    return shared * itemsize, per_head * itemsize


def get_kpool_attention_state_bytes(model_config, max_prefill_tokens: int, max_batches: int) -> int:
    """Size the shared budget for sparse and dense KPool attention."""
    heads, _ = model_config.get_num_qkv_head_by_tp()
    sparse = _attention_state_bytes(max_prefill_tokens, heads, model_config.head_dim, model_config.dtype, sparse=True)
    # A single new query can restore up to index_topk KV rows per request.
    shared, one_head = _dcp_mha_bytes(model_config, max_prefill_tokens, max_batches * model_config.kpool_topk)
    return max(sparse, shared + one_head)


def _dcp_mha_heads_per_chunk(model_config, cache_config, num_queries: int, num_kv: int) -> int:
    """Choose the largest group of local heads that fits the budget."""
    heads, _ = model_config.get_num_qkv_head_by_tp()
    budget = get_kpool_attention_state_bytes(model_config, cache_config.max_prefill_token_num, cache_config.max_batches)
    shared, per_head = _dcp_mha_bytes(model_config, num_queries, num_kv)
    # Cache sizing always reserves at least one head. Also bound Triton's INT32 KV offsets.
    capacity = max(1, (budget - shared) // per_head)
    text = model_config.llm_config
    kv_elements = num_kv * (text.qk_nope_head_dim + text.v_head_dim)
    capacity = min(capacity, (1 << 31) // kv_elements)
    if capacity < 1:
        raise ValueError('A single dense attention head exceeds the INT32 KV offset range')
    if capacity >= heads:
        return heads
    # Use a small set of projection shapes and avoid a short last group for power-of-two head counts.
    return 1 << (capacity.bit_length() - 1)


def get_dcp_workspace_size(*, num_prefill_tokens: int, num_decode_tokens: int,
                           batch_size: int, num_heads: int, head_dim: int,
                           dtype: torch.dtype, block_size: int, dcp_size: int,
                           topk: int | None, score_workspace_bytes: int,
                           kv_width: int, candidate_topk: int | None = None,
                           kpool_state_bytes: int | None = None) -> int:
    """Estimate per-rank peak temporary bytes for enabled DCP.

    ``num_heads`` is the rank-local query-head count before DCP gathering. Reserve max(indexer, attention) plus final
    indices shared by both phases.
    ``kv_width`` counts both K and V elements per cached token for GQA, or the shared
    latent width for MLA. Flattened indexer KV relies on memory headroom.
    """
    # Prefix KV: local, gathered, and reordered buffers.
    attention_workspace = get_dcp_prefill_workspace_size(
        batch_size=batch_size,
        kv_width=kv_width,
        block_size=block_size,
        dcp_size=dcp_size,
    )
    if kpool_state_bytes is None:
        attention_workspace += _attention_state_bytes(num_prefill_tokens, num_heads, head_dim, dtype,
                                                      sparse=topk is not None)
    else:
        attention_workspace += kpool_state_bytes
    if topk is None:
        return attention_workspace

    # Cover both prefill and MTP verification.
    max_rows = max(num_prefill_tokens, num_decode_tokens)
    # Indexer: scores, top-k ids, and local/gathered candidate pairs.
    indexer_workspace = score_workspace_bytes + get_dcp_topk_workspace_size(max_rows, candidate_topk or topk, dcp_size)
    # Final INT32 ids survive into attention; other buffers are phase-local.
    index_bytes = max_rows * topk * 4
    return index_bytes + max(indexer_workspace, attention_workspace)


@dataclass(frozen=True)
class DCPPrefixChunk:
    """Metadata for one bounded chunk of cached prefix KV gathered across DCP
    ranks."""

    start: int
    size: int
    kv_seqlens: torch.Tensor
    cu_seqlens: torch.Tensor
    local_kv_seqlens: torch.Tensor  # [dcp_size, requests]
    local_cu_seqlens: torch.Tensor  # current rank
    interleave: int = 1

    @property
    def local_capacity(self) -> int:
        """Padded token capacity per rank, identical across the DCP group."""
        return self.kv_seqlens.numel() * self.size // self.local_kv_seqlens.size(0)

    def local_block_slice(self, block_size: int) -> slice:
        """Select local cache blocks for this globally aligned chunk."""
        virtual_block_size = block_size * self.local_kv_seqlens.size(0)
        start = self.start // virtual_block_size
        return slice(start, start + self.size // virtual_block_size)


def build_dcp_prefix_chunks(*, prefix_lens: torch.Tensor, prefix_limit: int, block_size: int, kv_width: int,
                             dcp_world_rank: tuple[int, int], interleave: int = 1) -> tuple[DCPPrefixChunk, ...]:
    """Plan identical collective shapes on all ranks without device sync."""
    if prefix_limit <= 0:
        return ()
    dcp_size, dcp_rank = dcp_world_rank
    batch_size = prefix_lens.numel()
    workspace_bytes = get_dcp_prefill_workspace_size(batch_size=batch_size,
                                                     kv_width=kv_width,
                                                     block_size=block_size,
                                                     dcp_size=dcp_size)
    virtual_block_size = block_size * dcp_size
    bytes_per_block = batch_size * block_size * (1 + 2 * dcp_size) * kv_width * 2
    # Longer prefixes add chunks rather than enlarge the gather buffers.
    chunk_size = (workspace_bytes // bytes_per_block) * virtual_block_size
    ranks = torch.arange(dcp_size, device=prefix_lens.device, dtype=prefix_lens.dtype)[:, None]
    chunks = []
    for start in range(0, prefix_limit, chunk_size):
        # Bound the last allocation too, preserving the virtual-block alignment.
        size = min(chunk_size,
                   ((prefix_limit - start + virtual_block_size - 1) // virtual_block_size) * virtual_block_size)
        lengths = (prefix_lens - start).clamp(min=0, max=size)
        local_lengths = get_dcp_local_seq_lens(lengths[None, :], (dcp_size, ranks), interleave)
        cu_lens = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        local_cu_lens = torch.nn.functional.pad(local_lengths[dcp_rank].cumsum(0, dtype=torch.int32), (1, 0))
        chunks.append(DCPPrefixChunk(start, size, lengths, cu_lens, local_lengths, local_cu_lens, interleave))
    return tuple(chunks)


def get_dcp_kv_width(model_config) -> int:
    """Elements per cached token: shared MLA latent or combined rank-local GQA K/V."""
    if model_config.use_flash_mla:
        return model_config.head_dim
    _, num_kv_heads = model_config.get_num_qkv_head_by_tp()
    return num_kv_heads * (model_config.k_head_dim + model_config.v_head_dim)


def get_dcp_local_seq_lens(seq_lens: torch.Tensor,
                           dcp_world_rank: tuple[int, int], interleave: int = 1) -> torch.Tensor:
    """Return interleaved per-rank lengths for global sequence lengths."""
    dcp_world_size, dcp_rank = dcp_world_rank
    if dcp_world_size == 1:
        return seq_lens
    if interleave > 1:
        span = interleave * dcp_world_size
        lengths = seq_lens.clamp_min(0)
        return lengths // span * interleave + (lengths % span - dcp_rank * interleave).clamp(0, interleave)
    numer = seq_lens + dcp_world_size - 1 - dcp_rank
    return torch.clamp(torch.div(numer, dcp_world_size, rounding_mode='floor'),
                       min=0)


def get_dcp_local_causal_seq_lens(kv_seqlens: torch.Tensor, query_len: int,
                                  dcp_world_rank: tuple[int, int], interleave: int = 1) -> torch.Tensor:
    """Return rank-local causal lengths, flattened in request/query order."""
    if query_len > 1:
        offsets = torch.arange(1 - query_len, 1, device=kv_seqlens.device, dtype=kv_seqlens.dtype)
        kv_seqlens = (kv_seqlens[:, None] + offsets).flatten()
    return get_dcp_local_seq_lens(kv_seqlens, dcp_world_rank, interleave)


def get_dcp_local_cu_seqlens(
        seq_lens: torch.Tensor,
        dcp_world_rank: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return local lengths and their INT32 cumulative offsets."""
    local_lens = get_dcp_local_seq_lens(seq_lens, dcp_world_rank)
    cu_lens = torch.nn.functional.pad(
        torch.cumsum(local_lens, dim=0, dtype=torch.int32), (1, 0))
    return local_lens, cu_lens


def update_dcp_metadata(attn_metadata, step_context) -> None:
    """Populate DCP lengths and shared prefill metadata from common sequence
    fields.

    Without DCP, local lengths alias global lengths. Decode needs only local lengths; cached prefill additionally plans
    bounded KV chunks and, for sparse MLA, a request mapping shared across partitions and layers.
    """
    from lmdeploy.pytorch.distributed import get_dcp_world_rank

    dcp_world_rank = get_dcp_world_rank()
    interleave = getattr(step_context.model_config, 'dcp_interleave', 1) if dcp_world_rank[0] > 1 else 1
    attn_metadata.dcp_interleave = interleave
    attn_metadata.dcp_local_kv_seqlens = get_dcp_local_seq_lens(attn_metadata.kv_seqlens, dcp_world_rank, interleave)
    attn_metadata.dcp_prefix_chunks = ()
    attn_metadata.dcp_full_kv_chunks = ()
    attn_metadata.dcp_mha_heads_per_chunk = None
    attn_metadata.dcp_prefill_request_ids = None
    if dcp_world_rank[0] == 1 or attn_metadata.is_decoding:
        return

    num_tokens = step_context.input_ids.numel()
    prefix_total = attn_metadata.kv_flatten_size - num_tokens
    max_kv = attn_metadata.max_kv_seqlen
    kpool_topk = getattr(step_context.model_config, 'kpool_topk', None)
    topk = kpool_topk if kpool_topk is not None else step_context.model_config.mla_index_topk
    sparse = topk is not None and use_sparse_mla_prefill(max_kv, topk)
    dense_kpool = kpool_topk is not None and not sparse
    if dense_kpool:
        if not max_kv:
            return
        # Cold BF16 prefill skips the gather, but still projects KV with the same offset limits.
        attn_metadata.dcp_mha_heads_per_chunk = _dcp_mha_heads_per_chunk(
            step_context.model_config, step_context.cache_config, num_tokens, attn_metadata.kv_flatten_size)
        if not prefix_total and not step_context.model_config.use_mla_fp8_cache:
            return
        lengths, limit = attn_metadata.kv_seqlens, max_kv
    else:
        if not prefix_total:
            return
        lengths = attn_metadata.kv_seqlens - attn_metadata.q_seqlens
        limit = min(prefix_total, max(0, max_kv - 1))
    chunks = build_dcp_prefix_chunks(
        prefix_lens=lengths,
        prefix_limit=limit,
        block_size=step_context.cache_config.block_size,
        kv_width=get_dcp_kv_width(step_context.model_config),
        dcp_world_rank=dcp_world_rank,
        interleave=interleave,
    )
    if dense_kpool:
        attn_metadata.dcp_full_kv_chunks = chunks
        return
    attn_metadata.dcp_prefix_chunks = chunks
    if chunks and sparse:
        # Map query rows to requests once, reused across chunks and layers.
        # E.g. q_seqlens=[2, 3] -> request_ids=[0, 0, 1, 1, 1].
        attn_metadata.dcp_prefill_request_ids = torch.repeat_interleave(
            torch.arange(attn_metadata.q_seqlens.numel(), dtype=torch.int32, device=attn_metadata.q_seqlens.device),
            attn_metadata.q_seqlens,
            output_size=num_tokens)
