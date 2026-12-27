# Copyright (c) OpenMMLab. All rights reserved.
"""BF16 KPool reference implementation for Ascend sparse MLA."""

import torch
from torch import Tensor

from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import prefill_lengths
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.pytorch.nn.kpool import (
    _finish_compressed_pool,
    _validate_compress_inputs,
    kpool_decode_update,
    kpool_expand_selected_groups,
    kpool_partition_update,
)


def build_pool_key_metadata(meta, tokens, pool_size, topk):
    """Prepare a single CANN selection plan per target or draft forward."""
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import build_pool_key_metadata as build

    if meta is not None and not (meta.is_decoding or meta.is_multi_token_decoding):
        meta.kpool_prefill_lengths = (meta.q_seqlens.tolist(), meta.kv_seqlens.tolist())
    return build(meta, tokens, pool_size, topk)


def update_mtp_cache(indexer, cache, hidden_states, attn_metadata):
    """Reconstruct the draft pool tail and overwrite rejected token slots."""
    block_size = cache.size(1)
    history = (attn_metadata.kv_seqlens - attn_metadata.q_seqlens).long().clamp_min(0)
    tail_length = history.remainder(indexer.index_kpool)
    slots = torch.arange(indexer.index_kpool, device=history.device)
    positions = history[:, None] - tail_length[:, None] + slots
    block_offsets = attn_metadata.block_offsets.long()
    blocks = block_offsets.gather(1, positions.div(block_size, rounding_mode='floor'))
    valid = attn_metadata.cache_write_mask
    blocks = blocks.masked_fill(~valid[:, None], 0)
    tails = cache[blocks, positions.remainder(block_size)]
    tails = tails.masked_fill((slots >= tail_length[:, None])[..., None, None], 0)
    rows = torch.arange(history.numel(), device=history.device)
    state_ids = rows.masked_fill(~valid, -1)
    key = indexer.project_key(hidden_states)[0]
    score = indexer.project_compress_score(hidden_states)[0]
    tail_state = (tails[:, :, 0].contiguous(), tails[:, :, 1].contiguous())
    result = update_cache(indexer, (key, score), tail_state, state_ids, attn_metadata)
    total_tokens = hidden_states.size(1)
    batch = rows.repeat_interleave(attn_metadata.q_seqlens, output_size=total_tokens)
    token_ids = torch.arange(total_tokens, device=history.device)
    positions = history[batch] + token_ids - attn_metadata.cu_seqlens_q[batch]
    blocks = block_offsets[batch, positions.div(block_size, rounding_mode='floor')]
    _store_slots(cache, blocks, positions.remainder(block_size), torch.stack((key, score), dim=1), valid[batch])
    return result


def kpool_compress_bf16(closed_keys: Tensor, closed_scores: Tensor, ape: Tensor) -> Tensor:
    """Reduce a closed BF16 pool across all slots in FP32."""
    _validate_compress_inputs(closed_keys, closed_scores, ape)
    scores = closed_scores.float() + ape.float()
    weights = (scores - scores.amax(dim=1, keepdim=True)).exp()
    pooled = (closed_keys.float() * weights).sum(dim=1) / weights.sum(dim=1)
    return _finish_compressed_pool(pooled, rotate=False)


def _write_pools(cache, table, ids, keys):
    entries = cache.size(1)
    pages = table.long().index_select(0, ids.long() // entries)
    cache[pages, ids % entries, 0] = keys


def _store_slots(cache, rows, slots, values, valid):
    if cache.device.type == 'npu':
        from lmdeploy.pytorch.kernels.ascend.triton_ops.cache_scatter import store_slots

        store_slots(cache, rows.masked_fill(~valid, -1), slots, values)
    else:
        cache[rows[valid], slots[valid]] = values[valid]


def _write_decode_pools(cache, table, ids, keys, valid):
    """Keep the existing value for rows that have not closed a pool."""
    entries = cache.size(1)
    columns = (ids.long() // entries).clamp(0, table.size(1) - 1)
    pages = table.long().gather(1, columns[:, None]).squeeze(1)
    slots = ids % entries
    _store_slots(cache[:, :, 0], pages, slots, keys, valid)


def kpool_score_bf16(
    query: Tensor,
    head_gate: Tensor,
    pooled_keys: Tensor,
    softmax_scale: float | None = None,
) -> Tensor:
    """Score shared or per-query BF16 pools using FP32 accumulation.

    The indexer clips each head's dot product before applying its weight.
    ``head_gate`` already includes the head-count scaling factor.
    """
    if query.ndim != 3:
        raise ValueError('query must have shape [rows, heads, head_dim].')
    rows, heads, head_dim = query.shape
    if head_gate.shape != (rows, heads):
        raise ValueError(f"head_gate must have shape {(rows, heads)}, got {tuple(head_gate.shape)}.")
    if (
        pooled_keys.ndim not in (2, 3)
        or pooled_keys.size(-1) != head_dim
        or (pooled_keys.ndim == 3 and pooled_keys.size(0) != rows)
    ):
        raise ValueError('pooled_keys must have shape [groups, head_dim] or [rows, groups, head_dim].')
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    query_weight = head_gate.float() * softmax_scale
    query = query.float()
    key_transpose = pooled_keys.float().transpose(-1, -2)
    per_head = torch.matmul(query, key_transpose).relu_()
    return per_head.mul_(query_weight.unsqueeze(-1)).sum(dim=1)


def update_cache(indexer, projections, tail_state, state_ids, attn_metadata):
    """Update closed pools and the incomplete per-request suffix."""
    pool_size = indexer.index_kpool
    tail_k_state, tail_score_state = tail_state
    if tail_k_state.ndim not in (3, 4):
        raise RuntimeError(
            'Ascend KPool tail state must be [state, pool, head_dim] or '
            f"[state, ring, pool, head_dim], got "
            f"{tuple(tail_k_state.shape)}."
        )
    ring = tail_k_state.size(1) if tail_k_state.ndim == 4 else 0
    history_lengths = (attn_metadata.kv_seqlens - attn_metadata.q_seqlens).clamp_min(0)
    indexer_k_cache = indexer.get_block_cache()
    key, score = projections
    is_decode = attn_metadata.is_decoding or bool(getattr(attn_metadata, 'is_multi_token_decoding', False))
    if is_decode:
        state_ids = state_ids.masked_fill(attn_metadata.kv_seqlens <= 0, -1)
        batch_size = state_ids.numel()
        if not batch_size or key.size(0) % batch_size:
            raise RuntimeError('KPool decode rows must be divisible by request count.')
        steps = key.size(0) // batch_size
        if key.device.type == 'npu' and pool_size == 4:
            from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import update_pools

            if update_pools(key, score, tail_k_state, tail_score_state, state_ids, history_lengths,
                            indexer_k_cache, attn_metadata.block_offsets, indexer.index_kpool_compress_ape, steps):
                return indexer_k_cache
        key = key.unflatten(0, (batch_size, steps))
        score = score.unflatten(0, (batch_size, steps))
        safe_state_ids = state_ids.to(torch.int64).clamp_min(0)
        row_ids = torch.arange(batch_size, dtype=torch.int64, device=state_ids.device)
        valid = state_ids >= 0
        for step in range(steps):
            if ring:
                read_slots = (history_lengths + step).remainder(ring)
                step_k = tail_k_state[safe_state_ids, read_slots]
                step_score = tail_score_state[safe_state_ids, read_slots]
                state_index = row_ids
            else:
                step_k, step_score = tail_k_state, tail_score_state
                state_index = state_ids
            update = kpool_decode_update(
                key[:, step], score[:, step], step_k, step_score, state_index, history_lengths + step, pool_size
            )
            pooled = kpool_compress_bf16(update.closed_keys, update.closed_scores, indexer.index_kpool_compress_ape)
            closed = update.should_close & valid
            _write_decode_pools(indexer_k_cache, attn_metadata.block_offsets, update.group_ids, pooled, closed)
            if ring:
                write_slots = torch.remainder(history_lengths + step + 1, ring)
                _store_slots(tail_k_state, safe_state_ids, write_slots, update.next_tail_keys, valid)
                _store_slots(tail_score_state, safe_state_ids, write_slots, update.next_tail_scores, valid)
            else:
                slots = torch.zeros_like(safe_state_ids)
                _store_slots(tail_k_state.unsqueeze(1), safe_state_ids, slots, update.next_tail_keys, valid)
                _store_slots(tail_score_state.unsqueeze(1), safe_state_ids, slots, update.next_tail_scores, valid)
        return indexer_k_cache

    # Unlike decode, prefill has ragged lengths and runs outside graph capture.
    q_seqlens, kv_seqlens = prefill_lengths(attn_metadata)
    if len(q_seqlens) != len(kv_seqlens):
        raise RuntimeError('KPool query/KV batch lengths do not match.')
    if state_ids.numel() != len(q_seqlens):
        raise RuntimeError('KPool state id count does not match the request batch.')

    token_offset = 0
    for batch_idx, (q_len, kv_len, state_id) in enumerate(zip(q_seqlens, kv_seqlens, state_ids.tolist())):
        history_len = kv_len - q_len
        if history_len < 0:
            raise RuntimeError(f"KPool received q_len={q_len} greater than kv_len={kv_len}.")
        previous_tail_len = history_len % pool_size
        if state_id >= 0:
            slot_k = tail_k_state[state_id] if not ring else tail_k_state[state_id, history_len % ring]
            slot_s = tail_score_state[state_id] if not ring else tail_score_state[state_id, history_len % ring]
            previous_tail_k = slot_k[:previous_tail_len]
            previous_tail_score = slot_s[:previous_tail_len]
        else:
            previous_tail_k = key.new_zeros(previous_tail_len, indexer.head_dim)
            previous_tail_score = score.new_zeros(previous_tail_len, indexer.head_dim)

        token_end = token_offset + q_len
        update = kpool_partition_update(
            key[token_offset:token_end],
            score[token_offset:token_end],
            history_length=history_len,
            pool_size=pool_size,
            tail_keys=previous_tail_k,
            tail_scores=previous_tail_score,
        )
        if state_id >= 0 and update.closed_group_ids.numel():
            pooled = kpool_compress_bf16(
                update.closed_keys,
                update.closed_scores,
                indexer.index_kpool_compress_ape,
            )
            _write_pools(
                indexer_k_cache,
                attn_metadata.block_offsets[batch_idx],
                update.closed_group_ids,
                pooled,
            )

        if state_id >= 0:
            slot_k = tail_k_state[state_id] if not ring else tail_k_state[state_id, kv_len % ring]
            slot_s = tail_score_state[state_id] if not ring else tail_score_state[state_id, kv_len % ring]
            slot_k.zero_()
            slot_s.zero_()
            tail_len = update.tail_keys.size(0)
            if tail_len:
                slot_k[:tail_len].copy_(update.tail_keys)
                slot_s[:tail_len].copy_(update.tail_scores)
        token_offset = token_end

    if token_offset != key.size(0):
        raise RuntimeError(f"KPool metadata accounts for {token_offset} tokens, but projections contain {key.size(0)}.")
    return indexer_k_cache


def _select(query, gates, cache, table, lengths, pool_size, topk, num_groups, scale):
    """Select complete pools and append the causal tail for each query row."""
    rows = lengths.numel()
    group_lengths = lengths // pool_size
    budget = topk // pool_size
    best = None
    if num_groups > budget:
        scores = []
        # Tile the BF16 gather and FP32 dots to bound graph workspace.
        tile = max(1, (32 << 20) // (rows * (6 * cache.size(-1) + 4 * query.size(1))))
        for start in range(0, num_groups, tile):
            ids = torch.arange(start, min(start + tile, num_groups), device=query.device)
            pages = table.index_select(-1, ids // cache.size(1))
            invalid = ids[None] >= group_lengths[:, None]
            # Padding columns in a replay table need not name allocated pages.
            # During prefill a single, bounded table is shared by all queries.
            if table.ndim == 2:
                pages = pages.masked_fill(invalid, 0)
            keys = cache[pages.long(), ids % cache.size(1), 0]
            logits = kpool_score_bf16(query, gates, keys, scale)
            scores.append(logits.masked_fill(invalid, -torch.inf))
        best = torch.cat(scores, dim=-1).topk(budget, dim=-1, sorted=False).indices
    if query.device.type == 'npu' and rows and pool_size == 4 and topk == 2048:
        from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import expand_indices

        return expand_indices(best, lengths, topk, pool_size)
    ranks = torch.arange(budget, device=query.device).expand(rows, -1)
    groups = ranks.masked_fill(ranks >= group_lengths[:, None], -1)
    if best is not None:
        groups = torch.where(group_lengths[:, None] > budget, best, groups)
    return kpool_expand_selected_groups(groups, group_lengths, pool_size, topk, seq_lens=lengths)


def select_indices(indexer, hidden_states, q_lora, cache, meta, topk, selection=None):
    """Prefill uses ragged requests.

    Decode keeps a fixed shape for graph replay.
    """
    query = indexer.project_query(q_lora)[0]
    gates = indexer.project_head_gate(hidden_states)[0]
    pool_size = indexer.index_kpool
    if selection is not None:
        from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import select_pool_keys

        indices = select_pool_keys(query, gates, cache, selection, topk, pool_size, indexer.softmax_scale)
        if indices is not None:
            return indices
    table = meta.block_offsets
    if meta.is_decoding or meta.is_multi_token_decoding:
        width = query.size(0) // table.size(0)
        steps = torch.arange(width, device=query.device)
        lengths = (meta.kv_seqlens.long()[:, None] - width + 1 + steps).flatten().clamp_min(0)
        # Bound only the fallback score tiles. The graph and cache writers
        # need the complete page table, including speculative reservations.
        config = get_step_ctx_manager().current_context().cache_config
        num_groups = table.size(1) * cache.size(1)
        if config.max_session_len:
            limit = config.max_session_len + config.decode_lookahead
            num_groups = min(num_groups, (limit + pool_size - 1) // pool_size)
            table = table[:, :(num_groups + cache.size(1) - 1) // cache.size(1)]
        if width > 1:
            table = table.repeat_interleave(width, dim=0)
        return _select(query, gates, cache, table, lengths, pool_size, topk, num_groups, indexer.softmax_scale)

    results = []
    offset = 0
    for i, (q, kv) in enumerate(zip(*prefill_lengths(meta))):
        for start in range(0, q, 128):
            end = min(start + 128, q)
            rows = slice(offset + start, offset + end)
            lengths = torch.arange(kv - q + start + 1, kv - q + end + 1, device=query.device)
            results.append(
                _select(
                    query[rows],
                    gates[rows],
                    cache,
                    table[i],
                    lengths,
                    pool_size,
                    topk,
                    kv // pool_size,
                    indexer.softmax_scale,
                )
            )
        offset += q
    return torch.cat(results)
