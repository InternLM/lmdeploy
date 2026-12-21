# Copyright (c) OpenMMLab. All rights reserved.
"""LMDeploy CUDA adapters for pooled DSA selection."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass

import torch
from torch import Tensor

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.distributed import get_dcp_world_rank, get_dist_manager
from lmdeploy.pytorch.kernels.cuda.fill_kv_cache import fill_indexed_key_cache
from lmdeploy.pytorch.kernels.cuda.flatten_kv_cache import flatten_kv_cache
from lmdeploy.pytorch.kernels.cuda.kpool import (
    compress_kpool,
    gather_kpool_token_tail,
    kpool_prefill_metadata,
    partition_kpool,
    prepare_kpool_decode_metadata,
    rotate_kpool_query,
    update_kpool,
    update_raw_kpool,
    write_kpool_token_cache,
)
from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import (
    is_sparse_index_topk_supported,
    sparse_index_topk,
)
from lmdeploy.pytorch.nn.kpool import (
    KPOOL_PAGE_SIZE,
    kpool_compress,
    kpool_expand_selected_groups,
    kpool_packed_cache_views,
    kpool_pooled_block_offsets,
    kpool_quantize_fp8,
)

from .nsa import _get_max_score_rows

# Fuse the existing integer index expansion instead of materializing its
# [tokens, topk] masks and int64 temporaries separately during prefill or decode.
kpool_expand_groups_cuda = torch.compile(kpool_expand_selected_groups, dynamic=True, fullgraph=True)
kpool_rotate_query_cuda = rotate_kpool_query


@dataclass(frozen=True)
class KPoolDecodeMetadata:
    """Layer-independent metadata owned by one eager or captured forward."""

    seq_lens: Tensor
    group_lengths: Tensor
    context_lens: Tensor
    block_table: Tensor
    schedule: Tensor | None
    dense_indices: Tensor | None = None


@dataclass(frozen=True)
class KPoolPrefillMetadata:
    """Layer-independent pooled lengths and page layout for one prefill."""

    counts: Tensor
    starts: Tensor
    seq_lens: Tensor
    group_lengths: Tensor
    local_group_lengths: Tensor
    query_starts: Tensor
    query_ends: Tensor
    block_table: Tensor


def kpool_prefill_metadata_cuda(q_seqlens, kv_seqlens, block_offsets, rows, pool_size, *, page_size=64):
    """Share causal bounds and cache addressing across prefill layers."""
    dcp_world_rank = get_dcp_world_rank()
    counts, starts, seq, lengths, query_starts, query_ends = kpool_prefill_metadata(
        q_seqlens, kv_seqlens, rows, pool_size, dcp_world_rank)
    # Score rank-local pools, but expand the selected IDs against global causal lengths.
    local_lengths = lengths if dcp_world_rank[0] == 1 else query_ends - query_starts
    blocks = kpool_pooled_block_offsets(block_offsets, pool_size, page_size).contiguous()
    # Sum(floor(kv / pool)) can be up to batch - 1 below floor(sum(kv) / pool).
    # Give the flatten kernel enough pages to zero this padded tail.
    tail_pages = (counts.numel() + page_size - 1) // page_size
    if tail_pages > blocks.size(1):
        blocks = torch.nn.functional.pad(blocks, (0, tail_pages - blocks.size(1)))
    return KPoolPrefillMetadata(counts, starts, seq, lengths, local_lengths, query_starts, query_ends, blocks)


def kpool_should_score() -> bool:
    """Every DCP rank scores its shard.

    Replicated pools only need attention TP rank zero.
    """
    ctx = get_dist_manager().current_context()
    return ctx.dist_config.dcp > 1 or ctx.attn_tp_group.rank == 0


def kpool_decode_metadata_cuda(attn_metadata, rows, pool_size, with_scores=True, *, page_size=64,
                               dense_topk: int | None = None):
    """Prepare decode metadata once; graph replay refills the same buffers."""
    seq, groups, context, schedule_lengths, table = prepare_kpool_decode_metadata(
        attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
        attn_metadata.block_offsets, rows, pool_size, with_scores,
        page_step=page_size * pool_size // KPOOL_PAGE_SIZE, dcp_world_rank=get_dcp_world_rank())
    schedule = None
    if with_scores and table.size(1) and page_size == 64:
        deep_gemm = _get_deep_gemm()
        schedule = deep_gemm.get_paged_mqa_logits_metadata(
            schedule_lengths, 64, deep_gemm.get_num_sms())
    indices = None
    if dense_topk is not None:
        columns = torch.arange(dense_topk + pool_size - 1, device=seq.device, dtype=torch.int32)
        indices = torch.where(columns < seq[:, None], columns, -1)
    return KPoolDecodeMetadata(seq, groups, context, table, schedule, indices)


def kpool_dense_indices_cuda(q_seqlens, kv_seqlens, rows, pool_size, topk):
    """Reuse causal expansion when every prefill group fits in the budget."""
    _, _, seq, lengths, _, _ = kpool_prefill_metadata(q_seqlens, kv_seqlens, rows, pool_size)
    groups = torch.arange(topk // pool_size, device=q_seqlens.device, dtype=torch.int32)
    return kpool_expand_groups_cuda(groups.expand(rows, -1), lengths, pool_size, topk, seq_lens=seq)


def kpool_gather_token_tail_cuda(cache, block_offsets, q_seqlens, kv_seqlens, pool_size):
    """Restore the accepted draft tail from the local KPool shard."""
    return gather_kpool_token_tail(cache, block_offsets, q_seqlens, kv_seqlens, pool_size,
                                   dcp_world_rank=get_dcp_world_rank())


def kpool_write_token_cache_cuda(cache, keys, scores, block_offsets, q_seqlens,
                                 kv_seqlens, cu_seqlens_q, *, pool_size=4):
    """Keep draft projections on the rank that owns their pool."""
    write_kpool_token_cache(cache, keys, scores, block_offsets, q_seqlens,
                            kv_seqlens, cu_seqlens_q, pool_size=pool_size,
                            dcp_world_rank=get_dcp_world_rank())


def kpool_decode_update_cuda(keys, scores, tail_keys, tail_scores, state_ids,
                             history_lengths, packed_cache, block_offsets,
                             ape, pool_size, round_scale, *, q_seqlens=None, kv_seqlens=None):
    """Batch verification updates and reuse indexed cache writes."""
    cache_keys, cache_scales = kpool_packed_cache_views(packed_cache, keys.size(-1))
    closed_keys, closed_scores, groups, valid = update_kpool(
        keys, scores, tail_keys, tail_scores, state_ids, history_lengths, pool_size,
        q_seqlens=q_seqlens, kv_seqlens=kv_seqlens)
    compress = (compress_kpool if torch.cuda.get_device_capability(keys.device)[0] >= 9
                else kpool_compress_quantize_cuda)
    values, scales = compress(
        closed_keys, closed_scores, ape, mode='decode', round_scale=round_scale,
        valid=valid, out_dtype=cache_keys.dtype)
    fill_indexed_key_cache(values, scales, groups, valid, block_offsets,
                           cache_keys, cache_scales,
                           page_step=cache_keys.size(1) * pool_size // KPOOL_PAGE_SIZE,
                           dcp_world_rank=get_dcp_world_rank())


def kpool_raw_decode_update_cuda(keys, scores, raw_keys, raw_scores, state_ids, q_seqlens, kv_seqlens,
                                  cu_seqlens_q, packed_cache, block_offsets, ape, pool_size, round_scale):
    """Fuse raw-ring decode state updates while retaining compact cache
    addressing."""
    cache_keys, cache_scales = kpool_packed_cache_views(packed_cache, keys.size(-1))
    closed_keys, closed_scores, groups, valid = update_raw_kpool(
        keys, scores, raw_keys, raw_scores, state_ids, q_seqlens, kv_seqlens, cu_seqlens_q, pool_size)
    values, scales = kpool_compress_quantize_cuda(
        closed_keys, closed_scores, ape, mode='decode', round_scale=round_scale,
        valid=valid, out_dtype=cache_keys.dtype)
    fill_indexed_key_cache(values, scales, groups, valid, block_offsets,
                           cache_keys, cache_scales,
                           page_step=cache_keys.size(1) * pool_size // KPOOL_PAGE_SIZE,
                           dcp_world_rank=get_dcp_world_rank())


def kpool_prefill_update_cuda(keys, scores, tail_keys, tail_scores, state_ids,
                              q_seqlens, kv_seqlens, packed_cache, block_offsets,
                              ape, pool_size, round_scale):
    """Batch ragged pool assembly without a host read or cache-arena copy."""
    cache_keys, cache_scales = kpool_packed_cache_views(packed_cache, keys.size(-1))
    closed_keys, closed_scores, group_ids, requests, valid = partition_kpool(
        keys, scores, tail_keys, tail_scores, state_ids, q_seqlens, kv_seqlens, pool_size)
    if closed_keys.size(0):
        values, scales = kpool_compress_quantize_cuda(
            closed_keys, closed_scores, ape, mode='extend', round_scale=round_scale,
            valid=valid, out_dtype=cache_keys.dtype)
        fill_indexed_key_cache(values, scales, group_ids, valid, block_offsets,
                               cache_keys, cache_scales, page_step=cache_keys.size(1) * pool_size // KPOOL_PAGE_SIZE,
                               request_ids=requests, dcp_world_rank=get_dcp_world_rank())


def kpool_write_decode_cuda(packed_cache, block_offsets, group_ids, values, scales, pool_size, valid):
    """Masked scatter for one decode step, with no read-modify-write.

    The scheduler gives live requests private writable owners. Thus at most
    one valid row writes each destination in this launch. Keep MTP steps in
    separate launches: different steps may close the same logical pool.
    """
    cache_keys, cache_scales = kpool_packed_cache_views(packed_cache, values.size(-1))
    fill_indexed_key_cache(values, scales, group_ids, valid, block_offsets,
                           cache_keys, cache_scales,
                           page_step=cache_keys.size(1) * pool_size // KPOOL_PAGE_SIZE,
                           dcp_world_rank=get_dcp_world_rank())


@functools.lru_cache
def _get_deep_gemm():
    try:
        import deep_gemm
    except ImportError as error:
        raise RuntimeError(
            'GLM-5.3 KPool scoring requires DeepGEMM.') from error
    required = (
        'fp8_mqa_logits',
        'fp8_paged_mqa_logits',
        'get_paged_mqa_logits_metadata',
        'get_num_sms',
    )
    missing = [name for name in required if not hasattr(deep_gemm, name)]
    if missing:
        raise RuntimeError(
            f'GLM-5.3 KPool requires DeepGEMM APIs: {missing}.')
    return deep_gemm


@functools.lru_cache
def _mqa_has_local_columns() -> bool:
    """New DeepGEMM can return compact, request-local logits columns.

    Older pybind wheels expose only their signature docstring. Conservatively use the shared absolute-column API when no
    compact signature is advertised.
    """
    func = _get_deep_gemm().fp8_mqa_logits
    try:
        return 'max_seqlen_k' in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return 'max_seqlen_k' in (func.__doc__ or '')


def kpool_compress_quantize_cuda(
    slot_k: Tensor,
    slot_score: Tensor,
    ape: Tensor,
    *,
    mode: str,
    round_scale: bool,
    valid: Tensor | None = None,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[Tensor, Tensor]:
    """Compress prefill/decode pools to the destination cache precision."""
    if out_dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError(f'Unsupported KPool value dtype: {out_dtype}')
    if slot_k.is_cuda and torch.cuda.get_device_capability(slot_k.device)[0] >= 9:
        return compress_kpool(slot_k, slot_score, ape, mode=mode, round_scale=round_scale,
                              valid=valid, out_dtype=out_dtype)
    if valid is not None:
        slot_k = torch.where(valid[:, None, None], slot_k, 0)
        slot_score = torch.where(valid[:, None, None], slot_score, 0)
    pooled = kpool_compress(slot_k, slot_score, ape, mode=mode, rotate=out_dtype != torch.bfloat16)
    if out_dtype == torch.bfloat16:
        return pooled, torch.ones((*pooled.shape[:-1], 1), device=pooled.device, dtype=torch.float32)
    return kpool_quantize_fp8(
        pooled,
        block_size=pooled.size(-1),
        round_scale=round_scale,
    )


def kpool_select_prefill_cuda(query_fp8, query_weight, packed_cache,
                              q_seqlens, kv_seqlens, block_offsets, kv_flatten_size,
                              pool_size, topk, *, return_groups=False, metadata=None, dcp_manager=None):
    """Score and select all ragged prefill requests without host length
    reads."""
    _validate_query(query_fp8, query_weight, allow_bf16=True)
    rows = query_fp8.size(0)
    if not rows:
        return torch.empty((0, topk // pool_size if return_groups else topk + pool_size - 1),
                           device=query_fp8.device, dtype=torch.int32)
    keys, scales = kpool_packed_cache_views(packed_cache, query_fp8.size(-1))
    if metadata is None:
        metadata = kpool_prefill_metadata_cuda(
            q_seqlens, kv_seqlens, block_offsets, rows, pool_size, page_size=keys.size(1))
    local_lengths = metadata.local_group_lengths
    if query_fp8.dtype == torch.bfloat16:
        tables = metadata.block_table.repeat_interleave(q_seqlens.long(), dim=0, output_size=rows)
        selected = kpool_select_paged_cuda(query_fp8, query_weight, packed_cache, local_lengths, tables,
                                           group_topk=topk // pool_size, dcp_manager=dcp_manager)
        if return_groups:
            return selected
        return kpool_expand_groups_cuda(selected, metadata.group_lengths, pool_size, topk,
                                        seq_lens=metadata.seq_lens)
    counts, starts = metadata.counts, metadata.starts
    seq, lengths = metadata.seq_lens, metadata.group_lengths
    query_starts, query_ends = metadata.query_starts, metadata.query_ends
    blocks = metadata.block_table
    # Reuse the same-dtype flatten operator by copying both fields as bytes.
    flat_size = kv_flatten_size // pool_size
    if dcp_manager is not None:
        flat_size = min(flat_size, flat_size // dcp_manager.world_size + counts.numel())
    flat_keys, flat_scales = flatten_kv_cache(
        keys.view(torch.uint8).unsqueeze(2), scales.view(torch.uint8).unsqueeze(2),
        counts, blocks, start_loc=starts, out_size=max(1, flat_size))
    max_groups = block_offsets.size(1) * KPOOL_PAGE_SIZE // pool_size
    local_columns = _mqa_has_local_columns()
    score_columns = max_groups if local_columns else flat_keys.size(1)
    max_rows = _get_max_score_rows(
        score_columns, _envs.dsa_indexer_max_logits_mb * (1 << 20), num_heads=query_fp8.size(1))
    flat_kv = (flat_keys[0].view(torch.float8_e4m3fn), flat_scales[0].view(torch.float32).flatten())
    selected = None
    if rows > max_rows:
        selected = torch.empty((rows, topk // pool_size), device=query_fp8.device, dtype=torch.int32)
    for start in range(0, rows, max_rows):
        row_slice = slice(start, min(start + max_rows, rows))
        logits = _get_deep_gemm().fp8_mqa_logits(
            query_fp8[row_slice].contiguous(), flat_kv, query_weight[row_slice].contiguous(),
            query_starts[row_slice], query_ends[row_slice],
            clean_logits=False, **({'max_seqlen_k': max_groups} if local_columns else {}))
        # Keep request-local causal lengths and deterministic Top-K unchanged.
        chunk = kpool_select_groups_cuda(
            logits, local_lengths[row_slice], group_topk=topk // pool_size, dcp_manager=dcp_manager,
            row_starts=None if local_columns else query_starts[row_slice],
            max_group_length=min(max_groups, logits.size(1)))
        if selected is None:
            selected = chunk
        else:
            selected[row_slice].copy_(chunk)
        # Release before allocating the next score chunk, including its padding.
        del logits, chunk
    if return_groups:
        return selected
    return kpool_expand_groups_cuda(selected, lengths, pool_size, topk, seq_lens=seq)


def validate_kpool_group_topk(group_topk: int) -> None:
    """Check the configured number of closed pools against the CUDA
    selector."""
    if not is_sparse_index_topk_supported(group_topk):
        raise ValueError(f'GLM-5.3 index_topk selects {group_topk} pools, which the CUDA selector does not support.')


def prepare_kpool_selection(group_topk: int, device: torch.device | str | None) -> None:
    """Check the CUDA selector and prepare the shared candidate buffer before
    graph capture."""
    if device is not None and torch.device(device).type == 'cuda':
        validate_kpool_group_topk(group_topk)
    if get_dcp_world_rank()[0] > 1:
        from .attention.cp import get_dcp_manager
        get_dcp_manager().prepare_candidate_gather(group_topk)


def kpool_select_groups_cuda(
    logits: Tensor,
    group_lengths: Tensor,
    *,
    group_topk: int,
    row_starts: Tensor | None = None,
    max_group_length: int | None = None,
    dcp_manager=None,
) -> Tensor:
    """Select pooled groups with LMDeploy's shared sparse-index Top-K
    kernel."""
    validate_kpool_group_topk(group_topk)
    if logits.ndim != 2 or logits.dtype != torch.float32:
        raise ValueError(
            'KPool logits must be a two-dimensional float32 tensor, got '
            f'shape={tuple(logits.shape)}, dtype={logits.dtype}.')
    if logits.stride(-1) != 1:
        raise ValueError('KPool logits must be contiguous on the group axis.')
    if group_lengths.shape != (logits.size(0), ):
        raise ValueError('group_lengths must contain one value per logits row.')
    if row_starts is not None and row_starts.shape != (logits.size(0), ):
        raise ValueError('row_starts must contain one value per logits row.')
    if max_group_length is None:
        max_group_length = logits.size(1)
    if max_group_length < 0 or max_group_length > logits.size(1):
        raise ValueError(
            'max_group_length must be inside the logits width, got '
            f'{max_group_length} for width={logits.size(1)}.')
    lengths = group_lengths.to(
        device=logits.device, dtype=torch.int32).contiguous()
    if row_starts is not None:
        row_starts = row_starts.to(
            device=logits.device, dtype=torch.int32).contiguous()
    score_window = logits[:, :max_group_length]
    if max_group_length and row_starts is not None:
        columns = torch.arange(
            max_group_length, dtype=torch.int64, device=logits.device)
        gather_ids = row_starts.to(torch.int64)[:, None] + columns[None]
        gather_ids = gather_ids.clamp(max=logits.size(1) - 1)
        score_window = logits.gather(1, gather_ids)
    if max_group_length:
        q_seqlens = torch.ones_like(lengths)
        indices = sparse_index_topk(
            score_window, q_seqlens, lengths.clamp(max=max_group_length), group_topk,
            fill=-1, descending=True, sorted=False, deterministic=True)
    else:
        indices = lengths.new_full((logits.size(0), group_topk), -1)
    if dcp_manager is None:
        return indices
    from lmdeploy.pytorch.kernels.cuda.sparse_index_dcp_topk import pack_dcp_topk_candidates, sparse_dcp_global_topk
    packed = pack_dcp_topk_candidates(
        score_window, indices, dcp_world_rank=(dcp_manager.world_size, dcp_manager.rank))
    indices = sparse_dcp_global_topk(dcp_manager.gather_candidates(packed), group_topk)
    # Sparse MLA consumes selected pools in token order, with padding last.
    padding = torch.iinfo(indices.dtype).max
    ordered = indices.masked_fill(indices < 0, padding).sort(dim=-1).values
    return ordered.masked_fill_(ordered == padding, -1)


def _validate_query(query_fp8: Tensor, query_weight: Tensor, *, allow_bf16: bool = False) -> None:
    if query_fp8.ndim != 3:
        raise ValueError('query_fp8 must have shape [rows, heads, head_dim].')
    if query_weight.shape != query_fp8.shape[:2]:
        raise ValueError(
            'query_weight must have shape [rows, heads], got '
            f'{tuple(query_weight.shape)} for query {tuple(query_fp8.shape)}.')
    if query_fp8.dtype != torch.float8_e4m3fn and not (allow_bf16 and query_fp8.dtype == torch.bfloat16):
        expected = 'float8_e4m3fn or bfloat16' if allow_bf16 else 'float8_e4m3fn'
        raise TypeError(
            f'query_fp8 must use {expected}, got {query_fp8.dtype}.')
    if query_weight.dtype != torch.float32:
        raise TypeError(
            f'query_weight must use float32, got {query_weight.dtype}.')


def kpool_score_contiguous_cuda(
    query_fp8: Tensor,
    query_weight: Tensor,
    pooled_key_fp8: Tensor,
    pooled_key_scale: Tensor,
    group_lengths: Tensor,
) -> Tensor:
    """Score ragged history with FP8 DeepGEMM or the BF16 Torch reference."""
    _validate_query(query_fp8, query_weight, allow_bf16=True)
    rows = query_fp8.size(0)
    if pooled_key_fp8.ndim != 2 or pooled_key_fp8.size(1) != query_fp8.size(2):
        raise ValueError(
            'pooled_key_fp8 must have shape [groups, query_head_dim].')
    if pooled_key_scale.shape == (pooled_key_fp8.size(0), 1):
        pooled_key_scale = pooled_key_scale.squeeze(1)
    if pooled_key_scale.shape != (pooled_key_fp8.size(0), ):
        raise ValueError('pooled_key_scale must contain one scale per group.')
    if group_lengths.shape != (rows, ):
        raise ValueError('group_lengths must contain one value per query row.')
    if pooled_key_fp8.size(0) == 0:
        return torch.empty(
            (rows, 0), dtype=torch.float32, device=query_fp8.device)

    if query_fp8.dtype == torch.bfloat16:
        if pooled_key_fp8.dtype != torch.bfloat16:
            raise ValueError('KPool query/key precision must match')
        dots = torch.einsum('rhd,kd->rhk', query_fp8.float(), pooled_key_fp8.float()).relu()
        logits = (dots * query_weight[..., None]).sum(1) * pooled_key_scale.flatten()[None]
        return logits.masked_fill(torch.arange(logits.size(1), device=logits.device)[None] >= group_lengths[:, None],
                                  -float('inf'))
    starts = torch.zeros(rows, dtype=torch.int32, device=query_fp8.device)
    ends = group_lengths.to(device=query_fp8.device,
                            dtype=torch.int32).contiguous()
    return _get_deep_gemm().fp8_mqa_logits(
        query_fp8.contiguous(),
        (pooled_key_fp8.contiguous(), pooled_key_scale.contiguous()),
        query_weight.contiguous(),
        starts,
        ends,
        clean_logits=True,
    )


def kpool_score_paged_cuda(
    query_fp8: Tensor,
    query_weight: Tensor,
    packed_cache: Tensor,
    group_lengths: Tensor,
    pooled_block_offsets: Tensor,
    page_size: int = 64,
    *,
    metadata: KPoolDecodeMetadata | None = None,
) -> Tensor:
    """Score BF16/compact16 with Triton, or FP8 legacy64 with DeepGEMM.

    Only columns below group_lengths are defined in either path. Pass the same lengths to the selector so graph padding
    is never consumed.
    """
    _validate_query(query_fp8, query_weight, allow_bf16=True)
    rows = query_fp8.size(0)
    if packed_cache.dtype != torch.uint8 or packed_cache.ndim != 4:
        raise ValueError(
            'packed_cache must be a uint8 [blocks, entries, 1, width] tensor.')
    if packed_cache.size(1) != page_size or packed_cache.size(2) != 1:
        raise ValueError(
            f'packed_cache must contain [{page_size}, 1] entries per page.')
    if group_lengths.shape != (rows, ):
        raise ValueError('group_lengths must contain one value per query row.')
    if pooled_block_offsets.ndim != 2:
        raise ValueError('pooled_block_offsets must have shape [rows, pages].')
    if pooled_block_offsets.size(0) == 1 and rows != 1:
        pooled_block_offsets = pooled_block_offsets.expand(rows, -1)
    if pooled_block_offsets.size(0) != rows:
        raise ValueError(
            'pooled_block_offsets must have one row per query row.')
    if pooled_block_offsets.size(1) == 0:
        return torch.empty(
            (rows, 0), dtype=torch.float32, device=query_fp8.device)

    if packed_cache.size(-1) != query_fp8.size(-1) * query_fp8.element_size() + 4:
        raise ValueError('KPool query precision must match packed cache precision')
    if page_size not in (16, 64):
        raise ValueError(f'Unsupported KPool storage page size: {page_size}')
    if not rows:
        return torch.empty((0, pooled_block_offsets.size(1) * page_size),
                           dtype=torch.float32, device=query_fp8.device)
    if page_size == 16 or query_fp8.dtype == torch.bfloat16:
        from lmdeploy.pytorch.kernels.cuda.kpool import score_paged
        return score_paged(query_fp8, query_weight, packed_cache,
                           group_lengths, pooled_block_offsets)
    if page_size != 64:
        raise ValueError(f'Unsupported KPool storage page size: {page_size}.')

    deep_gemm = _get_deep_gemm()
    if metadata is None:
        context_lens = group_lengths.to(
            device=query_fp8.device, dtype=torch.int32).contiguous().view(-1, 1)
        block_table = pooled_block_offsets.to(
            device=query_fp8.device, dtype=torch.int32).contiguous()
        schedule = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens.clamp(min=1), page_size, deep_gemm.get_num_sms())
    else:
        context_lens = metadata.context_lens
        block_table = metadata.block_table
        schedule = metadata.schedule
    return deep_gemm.fp8_paged_mqa_logits(
        query_fp8.contiguous().unsqueeze(1),
        packed_cache,
        query_weight.contiguous(),
        context_lens,
        block_table,
        schedule,
        block_table.size(1) * page_size,
        clean_logits=False,
    )


def kpool_select_paged_cuda(query_fp8: Tensor, query_weight: Tensor, packed_cache: Tensor,
                            group_lengths: Tensor, pooled_block_offsets: Tensor, *, group_topk: int,
                            metadata: KPoolDecodeMetadata | None = None, dcp_manager=None) -> Tensor:
    """Bound paged logits through local selection and the DCP candidate
    gather."""
    rows = query_fp8.size(0)
    page_size = packed_cache.size(1)
    # The graph table width is common to all ranks. Local lengths can differ on every replay.
    score_stride = pooled_block_offsets.size(1) * page_size
    if page_size == 64 and query_fp8.dtype == torch.float8_e4m3fn:
        # DeepGEMM pads each paged FP32 score row to 256 elements.
        score_stride = (score_stride + 255) // 256 * 256
    # The local Top-K kernel uses signed INT32 element offsets.
    budget = min(_envs.dsa_indexer_max_logits_mb << 20, (1 << 31) * 4)
    if rows and score_stride * 4 > budget:
        raise ValueError(f'One KPool score row needs {score_stride * 4} bytes, exceeding the '
                         f'{budget}-byte score budget. Check LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB.')
    max_rows = _get_max_score_rows(score_stride, budget)
    if not score_stride or rows <= max_rows:
        logits = kpool_score_paged_cuda(query_fp8, query_weight, packed_cache, group_lengths,
                                       pooled_block_offsets, page_size=page_size, metadata=metadata)
        return kpool_select_groups_cuda(logits, group_lengths, group_topk=group_topk, dcp_manager=dcp_manager)

    selected = torch.empty((rows, group_topk), device=query_fp8.device, dtype=torch.int32)
    pooled_block_offsets = pooled_block_offsets.expand(rows, -1)
    for start in range(0, rows, max_rows):
        rs = slice(start, start + max_rows)
        # A DeepGEMM schedule prepared for the full batch cannot be reused for a slice.
        logits = kpool_score_paged_cuda(query_fp8[rs], query_weight[rs], packed_cache,
                                       group_lengths[rs], pooled_block_offsets[rs], page_size=page_size)
        selected[rs] = kpool_select_groups_cuda(logits, group_lengths[rs],
                                               group_topk=group_topk, dcp_manager=dcp_manager)
        del logits
    return selected


class CudaKPoolAttention:
    """Sequence-dependent KPool/MLA execution between captured projections.

    The supplied attention operation owns model math and cache updates; this CUDA adapter owns raw-token slicing and its
    PCG output bridge. It never captures the dense/sparse decision or request-local state indexing.
    """

    def __init__(self, attention):
        from .step_metadata import register_piecewise_graph_impl
        self.forward = attention
        self._piecewise_forward = None
        register_piecewise_graph_impl(self)

    def supports_piecewise_cuda_graph(self) -> bool:
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        if self._piecewise_forward is not None:
            return
        from .graph_runner.piecewise import (
            ViewTolerantPaddedAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )
        original = self.forward

        @eager_boundary(adapter_factory=ViewTolerantPaddedAdapter, reuse_bridge_after_next_step=True)
        def run_eager(hidden_states, q_lora, query, key, value, **kwargs):
            count = get_piecewise_graph_execution().raw_tokens
            return original(hidden_states[:, :count], q_lora[:, :count],
                            query[:count], key[:count], value[:count], **kwargs)

        def forward(hidden_states, q_lora, query, key, value, **kwargs):
            if get_piecewise_graph_execution() is None:
                return original(hidden_states, q_lora, query, key, value, **kwargs)
            return run_eager(hidden_states, q_lora, query, key, value, **kwargs)

        self._piecewise_forward = forward
        self.forward = forward
