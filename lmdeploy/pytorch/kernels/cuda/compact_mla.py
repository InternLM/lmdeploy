# Copyright (c) OpenMMLab. All rights reserved.
"""Paged NCP MLA with per-head key normalization on Hopper."""
from dataclasses import dataclass, replace
from functools import lru_cache
from inspect import signature
from itertools import accumulate

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.attention import AttentionMetadata

from .compact_mla_prefill import ExpandedHistory, expanded_prefill, prepare_expansion


@triton.jit(do_not_specialize=['table_stride'], do_not_specialize_on_alignment=['table_stride'])
def _append(records, scales, pages, scale_pages, table, starts, lengths, totals,
            table_stride, width: tl.constexpr, heads: tl.constexpr):
    request = tl.program_id(0)
    token = tl.program_id(1)
    count = tl.load(lengths + request)
    total = tl.load(totals + request)
    if token < count and total >= count:
        row = tl.load(starts + request) + token
        pos = total - count + token
        page = tl.load(table + request * table_stride + pos // width).to(tl.int64)
        dst = page * width + pos % width
        d = tl.arange(0, 1024)
        tl.store(pages + dst * 576 + d, tl.load(records + row * 576 + d, d < 576, 0), d < 576)
        h = tl.arange(0, triton.next_power_of_2(heads))
        tl.store(scale_pages + dst * heads + h, tl.load(scales + row * heads + h, h < heads, 0), h < heads)


def append_compact_kv(record, scale, pages, scales, meta):
    """Append new positions only.

    A padded decode request has no visible KV.
    """
    _append[(meta.block_offsets.size(0), meta.max_q_seqlen)](
        record, scale, pages, scales, meta.block_offsets, meta.q_start_loc,
        meta.q_seqlens, meta.kv_seqlens, meta.block_offsets.stride(0), pages.size(1), scale.size(1))


def _flash_mla_block_table(table, page_size):
    if page_size <= 64:
        return table
    ratio = page_size // 64
    subpages = torch.arange(ratio, device=table.device, dtype=table.dtype)
    return (table.unsqueeze(-1) * ratio + subpages).flatten(1)


def prepare_compact_decode(metadata, page_size):
    try:
        from ncp_flash_mla import prepare_ncp_decode_metadata
    except ImportError:
        return None
    table = _flash_mla_block_table(metadata.block_offsets, page_size)
    return prepare_ncp_decode_metadata(table, metadata.kv_seqlens, min(64, page_size))


def _use_compact_append(history, length, page_size, batch):
    """Hopper: native 64-position tiles amortize the compact read over longer histories."""
    if not history:
        return False
    if length <= 128:
        return True
    if page_size < 64:
        return False
    return (history >= 8192 and length <= 160) or (batch == 1 and history >= 32768 and length <= 192)


@dataclass(frozen=True)
class _PrefillGroup:
    rows: slice | torch.Tensor
    metadata: AttentionMetadata
    history: tuple[int, ...]
    lengths: tuple[int, ...]
    block_table: torch.Tensor | None
    padded_rows: torch.Tensor | None = None
    expansion: ExpandedHistory | None = None


def prepare_compact_prefill(metadata, page_size, history, lengths):
    """Select short appends before projection and share their row/page maps
    across layers."""
    if not any(history) or not _supports_multi_query():
        return None
    compact = [_use_compact_append(h, q, page_size, len(lengths)) for h, q in zip(history, lengths)]
    short = [i for i, selected in enumerate(compact) if selected]

    device = metadata.block_offsets.device
    offsets = tuple(accumulate(lengths, initial=0))
    # Avoid a large rectangular buffer for a batch with one much longer suffix.
    buckets = {}
    split = bool(short) and len(short) * max(lengths[i] for i in short) > 2 * sum(lengths[i] for i in short)
    for i in short:
        bucket = (lengths[i] - 1).bit_length() if split else 0
        buckets.setdefault(bucket, []).append(i)
    remaining = [i for i, selected in enumerate(compact) if not selected]
    if remaining:
        buckets[-1] = remaining

    groups = []
    for bucket, ids in buckets.items():
        hs = tuple(history[i] for i in ids)
        qs = tuple(lengths[i] for i in ids)
        width = max(qs)
        if ids[-1] - ids[0] + 1 == len(ids):
            rows = slice(offsets[ids[0]], offsets[ids[-1] + 1])
            requests = slice(ids[0], ids[-1] + 1)
        else:
            rows = torch.tensor([row for i in ids for row in range(offsets[i], offsets[i + 1])], device=device)
            requests = torch.tensor(ids, device=device)

        meta = metadata
        if len(ids) != len(lengths):
            cu = torch.tensor(tuple(accumulate(qs, initial=0)), device=device, dtype=torch.int32)
            meta = replace(metadata, block_offsets=metadata.block_offsets[requests], q_start_loc=cu[:-1],
                           q_seqlens=metadata.q_seqlens[requests], kv_seqlens=metadata.kv_seqlens[requests],
                           cu_seqlens_q=cu, max_q_seqlen=width)

        table = padded = None
        if bucket >= 0:
            longest = max(h + q for h, q in zip(hs, qs))
            columns = triton.cdiv(longest, page_size)
            table = _flash_mla_block_table(meta.block_offsets[:, :columns], page_size).contiguous()
            if min(qs) != width:
                padded = torch.tensor([b * width + t for b, q in enumerate(qs) for t in range(q)], device=device)
        expansion = prepare_expansion(meta, hs, qs, page_size) if bucket == -1 and any(hs) else None
        groups.append(_PrefillGroup(rows, meta, hs, qs, table, padded, expansion))
    return groups


@lru_cache
def _supports_multi_query():
    from ncp_flash_mla import flash_mla_with_kvcache, get_mla_metadata
    # The shipped multi-query ABI supports both left-aligned query rows and the host length hint.
    return ('query_lengths' in signature(flash_mla_with_kvcache).parameters
            and 'kv_length_hint' in signature(get_mla_metadata).parameters)


def _absorb_query(query, key_weight, gain):
    content, pos = query.split((key_weight.size(1), query.size(-1) - key_weight.size(1)), dim=-1)
    absorbed = torch.bmm((content * gain).transpose(0, 1), key_weight).transpose(0, 1)
    return torch.cat((absorbed, pos), dim=-1)


def _restore_value(latent, value_weight):
    return torch.bmm(latent.transpose(0, 1), value_weight.transpose(1, 2)).transpose(0, 1)


def compact_append(query, pages, scales, group, key_weight, value_weight, gain):
    """Attend to each request's appended suffix using its own causal KV
    bound."""
    from ncp_flash_mla import flash_mla_with_kvcache, get_mla_metadata

    packed = _absorb_query(query, key_weight, gain)
    batch, width = len(group.lengths), group.metadata.max_q_seqlen
    if group.padded_rows is not None:
        padded = packed.new_zeros((batch * width, *packed.shape[1:]))
        padded.index_copy_(0, group.padded_rows, packed)
        packed = padded
    q = packed.reshape(batch, width, *packed.shape[1:])
    page_width = min(64, pages.size(1))
    hint = group.history[0] + width if batch == 1 else None
    plan, _ = get_mla_metadata(kv_length_hint=hint)
    latent, _ = flash_mla_with_kvcache(
        q, pages.view(-1, page_width, 1, q.size(-1)), group.block_table, group.metadata.kv_seqlens,
        key_weight.size(-1), plan, softmax_scale=1 / 16, causal=True,
        k_content_scale=scales.view(-1, page_width, q.size(2)),
        query_lengths=group.metadata.q_seqlens if group.padded_rows is not None else None)
    latent = latent.flatten(0, 1)
    if group.padded_rows is not None:
        latent = latent.index_select(0, group.padded_rows)
    return _restore_value(latent, value_weight)


def compact_decode(query, pages, scales, meta, key_weight, value_weight, gain, decode_plan=None):
    absorbed = _absorb_query(query, key_weight, gain)
    return decode_absorbed_query(absorbed, pages, scales, meta, value_weight, decode_plan)


def decode_absorbed_query(query, pages, scales, meta, value_weight, decode_plan=None, *, restore=None):
    """Run single-query attention and restore V into contiguous token-major
    rows."""
    from .compact_mla_decode import paged_decode_hopper, restore_decode_value

    heads, _, rank = value_weight.shape
    query = query.unsqueeze(1)
    width = min(64, pages.size(1))
    kv = pages.view(-1, width, 1, query.size(-1))
    scale_view = scales.view(-1, width, heads)
    plan_table = getattr(decode_plan, 'block_table', None)
    plan_lengths = getattr(decode_plan, 'tiled_lengths', None)
    if (plan_table is not None and plan_lengths is not None and plan_table.size(0) == query.size(0)
            and plan_table.size(1) * width >= 4096
            and (query.size(0) != 1 or width == 16 or plan_table.size(1) * width >= 32768)
            and getattr(decode_plan, 'page_size', None) == width
            and query.size(0) >= 1 and query.is_cuda and query.dtype == torch.bfloat16
            and query.stride(-1) == 1 and query.shape[1:] == (1, 24, 576) and rank == 512
            and width in (16, 64) and kv.is_contiguous() and kv.dtype == query.dtype
            and kv.device == query.device and (width != 64 or kv.data_ptr() % 16 == 0)
            and scale_view.shape == (kv.size(0), width, 24) and scale_view.is_contiguous()
            and scale_view.dtype == torch.float32 and scale_view.device == query.device
            and plan_lengths.device == query.device
            and torch.cuda.get_device_capability(query.device) == (9, 0)):
        latent, _ = paged_decode_hopper(query, kv, scale_view, plan_table, plan_lengths, 1 / 16)
    else:
        from ncp_flash_mla import flash_mla_with_kvcache, get_mla_metadata
        if decode_plan is None:
            table = _flash_mla_block_table(meta.block_offsets, pages.size(1))
            lengths = meta.kv_seqlens.clamp_min(1)
            decode_plan, _ = get_mla_metadata()
        else:
            table = lengths = None
        latent, _ = flash_mla_with_kvcache(
            query, kv, table, lengths,
            rank, decode_plan, softmax_scale=1 / 16, causal=True,
            k_content_scale=scale_view)
    restore = restore_decode_value if restore is None else restore
    return restore(latent[:, 0], value_weight, meta.kv_seqlens)


def compact_prefill(query, key, value, pages, scales, meta, history, lengths, weights, plan=None):
    from flash_attn_interface import flash_attn_varlen_func

    if not any(history):
        return flash_attn_varlen_func(query, key, value, meta.cu_seqlens_q, meta.cu_seqlens_q,
                                      meta.max_q_seqlen, meta.max_q_seqlen, causal=True, softmax_scale=1 / 16)
    if plan is None:
        plan = prepare_expansion(meta, history, lengths, pages.size(1))
    return expanded_prefill(query, key, value, pages, scales, weights, meta, plan)
