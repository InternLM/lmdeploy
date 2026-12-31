# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from ..flash_attention import FlashAttentionBuildSpec, FlashAttentionImpl


class FA3FlashAttentionImpl(FlashAttentionImpl):
    """Non-causal self-attention over packed sequences."""

    def __init__(self, spec: FlashAttentionBuildSpec):
        if spec.causal or spec.sliding_window is not None or spec.logit_softcapping or spec.v_head_dim != spec.head_dim:
            raise ValueError('FA3 packed attention requires non-causal full attention with equal Q/K/V head dimensions')
        from .attention import use_fa3
        if not use_fa3:
            raise RuntimeError('FA3 packed attention requires FlashAttention-3 on a supported CUDA device')
        from lmdeploy.pytorch.third_party.flash_attn_interface import flash_attn_varlen_func
        self.flash_attention_fwd = flash_attn_varlen_func
        self.scale = spec.head_dim**-0.5 if spec.scale is None else spec.scale

    def forward(self, *args, **kwargs):
        raise ValueError('FA3 packed attention requires forward_packed with cu_seqlens')

    def forward_packed(self, query: Tensor, key: Tensor, value: Tensor, cu_seqlens: Tensor, max_seqlen: int):
        return self.flash_attention_fwd(query,
                                        key,
                                        value,
                                        cu_seqlens_q=cu_seqlens,
                                        cu_seqlens_k=cu_seqlens,
                                        max_seqlen_q=max_seqlen,
                                        max_seqlen_k=max_seqlen,
                                        softmax_scale=self.scale,
                                        causal=False,
                                        num_splits=1)


class TritonFlashAttentionImpl(FlashAttentionImpl):
    """Triton flash attention implementation."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float = None,
        num_kv_heads: int = None,
        v_head_dim: int = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        logit_softcapping: float = None,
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

        from lmdeploy.pytorch.kernels.cuda import flash_attn_varlen_func
        self.flash_attention_fwd = flash_attn_varlen_func

    def forward(self,
                query: Tensor,
                key: Tensor,
                value: Tensor,
                q_start_loc: Tensor,
                q_seqlens: Tensor,
                kv_start_loc: Tensor,
                kv_seqlens: Tensor,
                max_q_seqlen: int = None):
        """forward."""
        out = self.flash_attention_fwd(
            query,
            key,
            value,
            q_start_loc=q_start_loc,
            q_seqlens=q_seqlens,
            kv_start_loc=kv_start_loc,
            kv_seqlens=kv_seqlens,
            max_seqlen_q=max_q_seqlen,
            window_size=self.sliding_window,
            softmax_scale=self.scale,
            softcap=self.logit_softcapping,
            causal=self.causal,
            kv_layout='shd',
        )

        return out
