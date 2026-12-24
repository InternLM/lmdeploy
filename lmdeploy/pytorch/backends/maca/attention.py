# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA paged attention metadata and operator implementation."""

from dataclasses import dataclass
from typing import Any

import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.backends.attention import AttentionImpl, AttentionMetadata


@dataclass
class MacaAttentionMetadata(AttentionMetadata):
    """Attention metadata for native MACA backend.

    Exposes all fields expected by ``CudaGraphMixin`` and ``CUDAGraphRunner``
    so decode CUDA graphs work without monkey-patching.
    """

    is_decoding: bool
    block_offsets: torch.Tensor
    q_start_loc: torch.Tensor | None = None
    q_seqlens: torch.Tensor | None = None
    kv_start_loc: torch.Tensor | None = None
    kv_seqlens: torch.Tensor | None = None
    quant_policy: QuantPolicy = QuantPolicy.NONE
    kv_flatten_size: int | None = None
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_kv_seqlen: int | None = None
    max_q_seqlen: int | None = None
    is_prefill_no_cache: bool = False
    is_multi_token_decoding: bool = False
    has_initial_state: torch.Tensor | None = None
    spec_conv_offsets: tuple[torch.Tensor, torch.Tensor] | None = None
    spec_state_offsets: tuple[torch.Tensor, torch.Tensor] | None = None
    cache_seqlens: torch.Tensor | None = None
    dcp_local_kv_seqlens: torch.Tensor | None = None
    kernel_metadata: tuple[Any, ...] = ()


class MacaAttentionImpl(AttentionImpl[MacaAttentionMetadata]):
    """Native MACA paged attention backed by Triton KV fill + MetaX
    flash_attn."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float | None = None,
        num_kv_heads: int | None = None,
        v_head_size: int | None = None,
        alibi: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        logit_softcapping: float = 0.0,
        causal: bool = True,
        use_flash_mla: bool = False,
        mla_index_topk: int | None = None,
        learnable_sink: bool = False,
        block_sparse_size: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            v_head_size=v_head_size,
            alibi=alibi,
            sliding_window=sliding_window,
            logit_softcapping=logit_softcapping,
            causal=causal,
            use_flash_mla=use_flash_mla,
            **kwargs,
        )
        self.mla_index_topk = mla_index_topk
        self.learnable_sink = learnable_sink
        self.block_sparse_size = block_sparse_size
        if block_sparse_size != 1:
            raise NotImplementedError(
                f'MACA attention does not support block-sparse attention '
                f'(block_sparse_size={block_sparse_size}); only block_sparse_size=1 is supported.'
            )
        if use_flash_mla or mla_index_topk is not None:
            raise NotImplementedError('MACA attention does not support FlashMLA / absorbed MLA yet.')
        if learnable_sink:
            raise NotImplementedError('MACA attention does not support learnable attention sinks yet.')
        if self.head_size > 256 and self.head_size != 512:
            raise NotImplementedError(
                f'MACA FlashAttention does not support head_size={self.head_size} (supported: <= 256 or 512).'
            )
        if self.v_head_size > self.head_size:
            raise NotImplementedError(
                f'MACA FlashAttention requires v_head_size <= head_size, '
                f'got {self.v_head_size} > {self.head_size}.'
            )

    def _get_max_q_seqlen(self, query: torch.Tensor, attn_metadata: MacaAttentionMetadata) -> int:
        if attn_metadata.is_decoding:
            if attn_metadata.is_multi_token_decoding:
                if attn_metadata.max_q_seqlen is not None:
                    return int(attn_metadata.max_q_seqlen)
                if attn_metadata.q_seqlens is not None and attn_metadata.q_seqlens.numel() > 0:
                    return max(1, query.size(0) // attn_metadata.q_seqlens.size(0))
            return 1
        if attn_metadata.max_q_seqlen is not None:
            return int(attn_metadata.max_q_seqlen)
        return query.numel() // (query.size(-1) * query.size(-2))

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_metadata: MacaAttentionMetadata,
        k_scales_zeros: torch.Tensor | None = None,
        v_scales_zeros: torch.Tensor | None = None,
        learnable_sink: torch.Tensor | None = None,
        nsa_indices: torch.Tensor | None = None,
        inplace: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Fill paged KV cache and run MetaX FlashAttention."""
        del inplace, kwargs
        if learnable_sink is not None:
            raise NotImplementedError('MACA attention does not support learnable attention sinks yet.')
        if nsa_indices is not None:
            raise NotImplementedError('MACA attention does not support NSA sparse indices yet.')

        from lmdeploy.pytorch.kernels.maca.attention import paged_attention_fwd
        from lmdeploy.pytorch.kernels.maca.fill_kv_cache import fill_kv_cache

        max_q_seqlen = self._get_max_q_seqlen(query, attn_metadata)
        if key is not None and value is not None:
            fill_kv_cache(
                key,
                value,
                k_cache,
                v_cache,
                q_start_loc=attn_metadata.q_start_loc,
                q_seq_length=attn_metadata.q_seqlens,
                kv_seq_length=attn_metadata.kv_seqlens,
                max_q_seq_length=max_q_seqlen,
                block_offsets=attn_metadata.block_offsets,
                k_scales_zeros=k_scales_zeros,
                v_scales_zeros=v_scales_zeros,
                quant_policy=int(attn_metadata.quant_policy),
            )

        return paged_attention_fwd(
            query=query,
            key=key,
            value=value,
            k_cache=k_cache,
            v_cache=v_cache,
            block_offsets=attn_metadata.block_offsets,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            kv_start_loc=attn_metadata.kv_start_loc,
            kv_seqlens=attn_metadata.kv_seqlens,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=int(attn_metadata.max_kv_seqlen or 0),
            kv_flatten_size=int(attn_metadata.kv_flatten_size or 0),
            is_decoding=attn_metadata.is_decoding,
            is_prefill_no_cache=attn_metadata.is_prefill_no_cache,
            softmax_scale=self.scale,
            causal=self.causal,
            window_size=self.sliding_window,
            softcap=self.logit_softcapping,
            alibi_slopes=self.alibi_slopes,
        )
