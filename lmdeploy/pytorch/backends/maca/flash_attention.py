# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA non-paged FlashAttention implementation (used by vision
encoders)."""

import torch
import torch.nn.functional as F
from torch import Tensor

from ..flash_attention import FlashAttentionImpl


class MacaFlashAttentionImpl(FlashAttentionImpl):
    """MACA varlen FlashAttention implementation."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float | None = None,
        num_kv_heads: int | None = None,
        v_head_dim: int | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        logit_softcapping: float | None = None,
    ):
        if scale is None:
            scale = 1.0 / (head_dim**0.5)
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if v_head_dim is None:
            v_head_dim = head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.v_head_dim = v_head_dim
        self.causal = causal
        self.sliding_window = sliding_window
        self.logit_softcapping = logit_softcapping
        if self.head_dim > 256 and self.head_dim != 512:
            raise NotImplementedError(
                f'MACA FlashAttention does not support head_dim={self.head_dim} (supported: <= 256 or 512).'
            )
        if self.v_head_dim > self.head_dim:
            raise NotImplementedError(
                f'MACA FlashAttention requires v_head_dim <= head_dim, '
                f'got {self.v_head_dim} > {self.head_dim}.'
            )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        q_start_loc: Tensor,
        q_seqlens: Tensor,
        kv_start_loc: Tensor,
        kv_seqlens: Tensor,
        max_q_seqlen: int | None = None,
    ) -> Tensor:
        """Run varlen FlashAttention without paging."""
        del q_start_loc, kv_start_loc
        from lmdeploy.pytorch.kernels.maca.attention import flash_attention_fwd

        if q_seqlens.numel() == 0:
            return query.new_empty(query.shape[:-1] + (self.v_head_dim, ))

        cu_seqlens_q = F.pad(torch.cumsum(q_seqlens, dim=0, dtype=torch.int32), (1, 0))
        max_q = int(q_seqlens.max().item()) if max_q_seqlen is None else min(
            int(max_q_seqlen), int(q_seqlens.max().item())
        )
        if kv_seqlens is q_seqlens:
            cu_seqlens_k = cu_seqlens_q
            max_k = max_q
        else:
            cu_seqlens_k = F.pad(torch.cumsum(kv_seqlens, dim=0, dtype=torch.int32), (1, 0))
            max_k = int(kv_seqlens.max().item())

        return flash_attention_fwd(
            query=query,
            key=key,
            value=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            softmax_scale=self.scale,
            causal=self.causal,
            window_size=self.sliding_window,
            softcap=self.logit_softcapping,
        )
