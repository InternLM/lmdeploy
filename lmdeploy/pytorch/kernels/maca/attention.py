# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA attention kernels backed by MetaX flash_attn."""

import math

import torch
from torch import Tensor

from .fill_kv_cache import flatten_kv_cache


def _normalize_window_size(window_size: int | tuple[int, int] | None) -> tuple[int, int]:
    if window_size is None:
        return (-1, -1)
    if isinstance(window_size, int):
        if window_size <= 0:
            return (-1, -1)
        return (window_size - 1, 0)
    return (int(window_size[0]), int(window_size[1]))


def _normalize_softcap(softcap: float | None) -> float:
    if softcap is None or softcap <= 0:
        return 0.0
    return float(softcap)


def _validate_maca_head_dims(head_dim_k: int, head_dim_v: int) -> None:
    if head_dim_k > 256 and head_dim_k != 512:
        raise NotImplementedError(
            f'MACA FlashAttention does not support head_dim={head_dim_k} (supported: <= 256 or 512).'
        )
    if head_dim_v > head_dim_k:
        raise NotImplementedError(
            f'MACA FlashAttention requires v_head_dim <= k_head_dim, got {head_dim_v} > {head_dim_k}.'
        )


def _is_prefix_view(prefix: Tensor, full: Tensor) -> bool:
    """Return True when ``prefix`` is a zero-copy leading slice of ``full``."""
    if (
        prefix.dim() != full.dim()
        or prefix.shape[:-1] != full.shape[:-1]
        or not (0 < prefix.size(-1) < full.size(-1))
        or prefix.dtype != full.dtype
        or prefix.device != full.device
        or prefix.data_ptr() != full.data_ptr()
    ):
        return False
    if prefix.stride(-1) != 1 or full.stride(-1) != 1:
        return False
    return all(
        ps == fs or sz == 1
        for ps, fs, sz in zip(prefix.stride()[:-1], full.stride()[:-1], prefix.shape[:-1])
    )


def _pad_v_if_mla(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, int]:
    del q
    head_dim_k = k.size(-1)
    head_dim_v = v.size(-1)
    _validate_maca_head_dims(head_dim_k, head_dim_v)
    if head_dim_k == head_dim_v:
        return v, head_dim_v
    if _is_prefix_view(v, k):
        return k, head_dim_v
    v_padded = torch.nn.functional.pad(v, (0, head_dim_k - head_dim_v), value=0.0)
    return v_padded, head_dim_v


def flash_attention_fwd(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    window_size: int | tuple[int, int] | None = None,
    softcap: float | None = None,
    alibi_slopes: Tensor | None = None,
) -> Tensor:
    """Varlen FlashAttention forward on MACA (supports causal and
    noncausal)."""
    from flash_attn import flash_attn_varlen_func

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(query.size(-1))

    q_in = query.contiguous()
    v_head_dim = value.size(-1)
    _validate_maca_head_dims(key.size(-1), v_head_dim)
    if key.size(-1) != v_head_dim and _is_prefix_view(value, key):
        k_in = key.contiguous()
        v_in = k_in
    else:
        k_in = key.contiguous()
        v_in, v_head_dim = _pad_v_if_mla(q_in, k_in, value.contiguous())
    cu_q = cu_seqlens_q.to(torch.int32).contiguous()
    cu_k = cu_seqlens_k.to(torch.int32).contiguous()

    out = flash_attn_varlen_func(
        q_in,
        k_in,
        v_in,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=int(max_seqlen_q),
        max_seqlen_k=int(max_seqlen_k),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window_size=_normalize_window_size(window_size),
        softcap=_normalize_softcap(softcap),
        alibi_slopes=alibi_slopes,
    )
    if out.size(-1) != v_head_dim:
        out = out[..., :v_head_dim].contiguous()
    return out


def paged_attention_fwd(
    query: Tensor,
    key: Tensor | None,
    value: Tensor | None,
    k_cache: Tensor,
    v_cache: Tensor,
    block_offsets: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    kv_start_loc: Tensor,
    kv_seqlens: Tensor,
    max_q_seqlen: int,
    max_kv_seqlen: int,
    kv_flatten_size: int,
    is_decoding: bool,
    is_prefill_no_cache: bool,
    softmax_scale: float | None = None,
    causal: bool = True,
    window_size: int | tuple[int, int] | None = None,
    softcap: float | None = None,
    alibi_slopes: Tensor | None = None,
) -> Tensor:
    """Unified paged decode and prefill attention on MACA.

    - Fresh prefill (`is_prefill_no_cache` and `key`/`value` provided): runs
      `flash_attn_varlen_func` directly on live Q/K/V (supports `causal=False`
      for Sage-Decision-1.5 bidirectional attention).
    - Cached/chunked prefill: flattens paged KV cache into `shd` layout and
      runs `flash_attn_varlen_func`.
    - Decode (`is_decoding`): runs `flash_attn_with_kvcache` directly against
      paged KV cache (100% CUDAGraph-capturable).
    """
    from flash_attn import flash_attn_with_kvcache

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(query.size(-1))

    if is_decoding:
        batch_size = kv_seqlens.size(0)
        q_len = query.size(0) // batch_size
        q_4d = query.contiguous().view(batch_size, q_len, query.size(-2), query.size(-1))
        k_head_dim = k_cache.size(-1)
        v_head_dim = v_cache.size(-1)
        _validate_maca_head_dims(k_head_dim, v_head_dim)
        if k_head_dim != v_head_dim:
            if _is_prefix_view(v_cache, k_cache):
                # Reuse k_cache directly with zero allocation; output is sliced to [:v_head_dim].
                v_cache_in = k_cache
            else:
                v_cache_in = torch.nn.functional.pad(v_cache, (0, k_head_dim - v_head_dim), value=0.0)
        else:
            v_cache_in = v_cache

        out = flash_attn_with_kvcache(
            q=q_4d,
            k_cache=k_cache,
            v_cache=v_cache_in,
            block_table=block_offsets.to(torch.int32),
            cache_seqlens=kv_seqlens.to(torch.int32),
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            window_size=_normalize_window_size(window_size),
            softcap=_normalize_softcap(softcap),
            alibi_slopes=alibi_slopes,
        )
        out = out.view(-1, out.size(-2), out.size(-1))
        if out.size(-1) != v_head_dim:
            out = out[..., :v_head_dim].contiguous()
        return out

    # Prefill path
    if is_prefill_no_cache and key is not None and value is not None:
        return flash_attention_fwd(
            query=query,
            key=key,
            value=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=max_q_seqlen,
            max_seqlen_k=max_q_seqlen,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
        )

    # Paged prefill with prefix cache / chunked prefill
    flat_k, flat_v = flatten_kv_cache(
        k_caches=k_cache,
        v_caches=v_cache,
        seqlens=kv_seqlens,
        block_offsets=block_offsets,
        start_loc=kv_start_loc,
        out_size=max(1, int(kv_flatten_size)),
        out_dtype=query.dtype,
    )
    return flash_attention_fwd(
        query=query,
        key=flat_k,
        value=flat_v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_q_seqlen,
        max_seqlen_k=max_kv_seqlen,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
    )
