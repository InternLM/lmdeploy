# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from lmdeploy.pytorch.consts import (
    GDN_CONV_STATE_CACHE_NAME,
    GDN_REPLAY_BETA_CACHE_NAME,
    GDN_REPLAY_CHECKPOINT_CACHE_NAME,
    GDN_REPLAY_CURSOR_CACHE_NAME,
    GDN_REPLAY_D_CACHE_NAME,
    GDN_REPLAY_G_CACHE_NAME,
    GDN_REPLAY_K_CACHE_NAME,
    GDN_REPLAY_RAW_K_CACHE_NAME,
    GDN_REPLAY_RAW_V_CACHE_NAME,
    GDN_REPLAY_SHARED_CONV_CACHE_NAME,
    GDN_REPLAY_SHARED_STATE_CACHE_NAME,
)
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from .base import BuildSpec


@dataclass(frozen=True)
class GatedDeltaReplayCursor:
    """Shared fixed-address ReplaySSM cursor storage."""

    packed_cursor: torch.Tensor
    L: int
    R: int
    Tmax: int

    WRITE_POS: ClassVar[int] = 0
    CACHE_BASE: ClassVar[int] = 1
    IS_FLUSH: ClassVar[int] = 2


@dataclass(frozen=True)
class GatedDeltaReplayState:
    """Layer-local state views; cursor.Tmax records the configured verification
    capacity.

    A speculative model remains speculative when verifying only one input. Current q_len must never select the
    checkpoint/ring lifecycle.
    """

    conv_state: torch.Tensor
    checkpoint: torch.Tensor
    d_ring: torch.Tensor
    k_ring: torch.Tensor
    g_ring: torch.Tensor
    cursor: GatedDeltaReplayCursor
    raw_v_ring: torch.Tensor | None = None
    raw_k_ring: torch.Tensor | None = None
    beta_ring: torch.Tensor | None = None
    force_flush: torch.Tensor | None = None
    shared_checkpoint: torch.Tensor | None = None
    shared_conv_state: torch.Tensor | None = None


def _named_layer(caches: Mapping[str, torch.Tensor], name: str, layer_id: int):
    if hasattr(caches, 'layer'):
        return caches.layer(name, layer_id)
    return caches[name][layer_id]


def build_gated_delta_replay_state(caches: Mapping[str, torch.Tensor],
                                   layer_id: int,
                                   buffer_len: int,
                                   tmax: int,
                                   force_flush: torch.Tensor | None = None) -> GatedDeltaReplayState:
    """Build cheap tensor views for one global GDN layer."""
    cursor = GatedDeltaReplayCursor(caches[GDN_REPLAY_CURSOR_CACHE_NAME],
                                    L=buffer_len,
                                    R=buffer_len,
                                    Tmax=tmax)
    kwargs = {}
    if tmax > 1:
        kwargs = dict(
            raw_v_ring=_named_layer(caches, GDN_REPLAY_RAW_V_CACHE_NAME, layer_id),
            raw_k_ring=_named_layer(caches, GDN_REPLAY_RAW_K_CACHE_NAME, layer_id),
            beta_ring=_named_layer(caches, GDN_REPLAY_BETA_CACHE_NAME, layer_id),
        )
    if GDN_REPLAY_SHARED_STATE_CACHE_NAME in caches:
        kwargs.update(shared_checkpoint=_named_layer(caches, GDN_REPLAY_SHARED_STATE_CACHE_NAME, layer_id),
                      shared_conv_state=_named_layer(caches, GDN_REPLAY_SHARED_CONV_CACHE_NAME, layer_id))
    return GatedDeltaReplayState(
        conv_state=_named_layer(caches, GDN_CONV_STATE_CACHE_NAME, layer_id),
        checkpoint=_named_layer(caches, GDN_REPLAY_CHECKPOINT_CACHE_NAME, layer_id),
        d_ring=_named_layer(caches, GDN_REPLAY_D_CACHE_NAME, layer_id),
        k_ring=_named_layer(caches, GDN_REPLAY_K_CACHE_NAME, layer_id),
        g_ring=_named_layer(caches, GDN_REPLAY_G_CACHE_NAME, layer_id),
        cursor=cursor,
        force_flush=force_flush,
        **kwargs,
    )


class GatedDeltaMeta:
    """Step metadata shared by causal-convolution and gated-delta ops."""

    def __init__(self, num_tokens: int, conv_kernel_size: int, state_ids: torch.Tensor, attn_metadata: Any):
        self.is_decoding = attn_metadata.is_decoding
        self.cu_seqlens = attn_metadata.cu_seqlens_q
        self.q_seqlens = attn_metadata.q_seqlens
        self.cache_seqlens = None
        self.num_spec_tokens = get_step_ctx_manager().build_ctx.num_spec_tokens
        self.spec_conv_offsets = None
        self.spec_state_offsets = None

        device = self.cu_seqlens.device

        seqlens = attn_metadata.q_seqlens
        batch_size = seqlens.numel()
        batch_idx = torch.arange(0, batch_size, dtype=torch.int32, device=device)
        self.seq_idx = torch.repeat_interleave(batch_idx, seqlens, output_size=num_tokens)[None]

        range_idx = torch.arange(-conv_kernel_size, 0, device=device)
        self.conv_idx = self.cu_seqlens[1:, None] + range_idx[None]
        if not self.is_decoding:
            self.conv_history_mask = self.conv_idx < self.cu_seqlens[:-1, None]
            self.conv_history_idx = (seqlens[:, None] + range_idx[None] + conv_kernel_size - 1).clamp(
                0, conv_kernel_size - 2).long()
        self.conv_idx = self.conv_idx.clamp_min(0)

        self.is_init = None
        self.is_init_token = None
        if not self.is_decoding:
            self.is_init = (attn_metadata.kv_seqlens - attn_metadata.q_seqlens) == 0
            self.is_init_token = self.is_init.new_zeros(num_tokens, dtype=torch.bool)
            self.is_init_token.scatter_(0, self.cu_seqlens[:-1].long(), self.is_init)

        if self.num_spec_tokens > 0:
            self.cache_seqlens = (attn_metadata.kv_seqlens - attn_metadata.q_seqlens).to(torch.int32)
            if not self.is_decoding:
                state_len = conv_kernel_size + self.num_spec_tokens
                read_conv_offsets = torch.remainder(self.cache_seqlens[:, None] + range_idx[1:][None], state_len)
                write_conv_offsets = torch.remainder(attn_metadata.kv_seqlens[:, None] + range_idx[None], state_len)
                self.spec_conv_offsets = (read_conv_offsets, write_conv_offsets)

                read_state_offsets = torch.remainder(self.cache_seqlens, 1 + self.num_spec_tokens)
                write_state_offsets = torch.remainder(attn_metadata.kv_seqlens, 1 + self.num_spec_tokens)
                self.spec_state_offsets = (read_state_offsets, write_state_offsets)

        self.conv_state_indices = state_ids.to(torch.int32)
        self.valid_state = state_ids >= 0
        self.origin_state_ids = state_ids
        self.state_ids = state_ids.clamp(0)


class GatedDeltaMetaImpl(ABC):
    """Gated-delta metadata construction API."""

    @abstractmethod
    def forward(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        """Build metadata for one model forward."""
        raise NotImplementedError

@dataclass(frozen=True)
class GatedDeltaMetaBuildSpec(BuildSpec[GatedDeltaMetaImpl]):
    """Request construction of a gated-delta metadata operator."""
    indexed_state: bool = False
    use_kda: bool = False


class GatedDeltaRuleImpl(ABC):
    """Gated Delta Rule implementation api."""

    def prepare_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool = False,
        is_decoding: bool = False,
        init_token_mask: torch.Tensor | None = None,
        repeat_kv: bool = True,
    ):
        """Prepare q/k/g/beta for gated delta rule."""
        if b.dim() == 4:
            beta = b.sigmoid().flatten(-2, -1)
            a = a.float().flatten(-2, -1)
        else:
            beta = b.sigmoid()
            a = a.float()
        g = a_log_exp * F.softplus(a + dt_bias)
        if not is_decoding and init_token_mask is not None:
            g = g.masked_fill(init_token_mask[None, :, None], -1.0e6)
        if repeat_kv and kv_ratio > 1:
            q = q.repeat_interleave(kv_ratio, dim=-2)
            k = k.repeat_interleave(kv_ratio, dim=-2)
        return q, k, g, beta, False

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        """Run the prefill rule and update the recurrent-state cache."""
        meta = gated_delta_meta
        query, key, g, beta, qk_l2norm_done = self.prepare_inputs(
            query,
            key,
            b,
            a,
            dt_bias,
            a_log_exp,
            kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_decoding=False,
            init_token_mask=meta.is_init_token,
        )
        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            state_indices=meta.state_ids,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel and not qk_l2norm_done,
            cu_seqlens=meta.cu_seqlens,
            spec_state_offsets=meta.spec_state_offsets,
            transpose_state_layout=True,
        )
        return core_attn_out

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        """Run the recurrent decode rule and update its state cache."""
        meta = gated_delta_meta
        query, key, g, beta, qk_l2norm_done = self.prepare_inputs(
            query,
            key,
            b,
            a,
            dt_bias,
            a_log_exp,
            kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_decoding=True,
            init_token_mask=meta.is_init_token,
        )
        batch_size = meta.state_ids.size(0)
        core_attn_out, _ = self.fused_recurrent_gated_delta_rule(
            query[0].unflatten(0, (batch_size, -1)).contiguous(),
            key[0].unflatten(0, (batch_size, -1)).contiguous(),
            value[0].unflatten(0, (batch_size, -1)).contiguous(),
            g=g[0].unflatten(0, (batch_size, -1)).contiguous(),
            beta=beta[0].unflatten(0, (batch_size, -1)).contiguous(),
            initial_state=recurrent_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel and not qk_l2norm_done,
            state_indices=meta.origin_state_ids,
            cache_seqlens=meta.cache_seqlens,
            transpose_state_layout=True,
        )
        return core_attn_out.flatten(0, 1).unsqueeze(0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        """Dispatch gated-delta execution by inference phase."""
        if gated_delta_meta.is_decoding:
            return self.decode(
                query,
                key,
                value,
                b,
                a,
                dt_bias,
                a_log_exp,
                recurrent_state,
                gated_delta_meta,
                kv_ratio,
                use_qk_l2norm_in_kernel,
            )
        return self.prefill(
            query,
            key,
            value,
            b,
            a,
            dt_bias,
            a_log_exp,
            recurrent_state,
            gated_delta_meta,
            kv_ratio,
            use_qk_l2norm_in_kernel,
        )

    def forward_mixer(
        self,
        mixed_qkv: torch.Tensor,
        conv_fn: Callable[[torch.Tensor, torch.Tensor | GatedDeltaReplayState, GatedDeltaMeta], torch.Tensor],
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_activation: str,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        key_dim: int,
        value_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
        allow_fused_prefill: bool = False,
    ) -> torch.Tensor:
        """Run causal convolution, QKV split, and gated-delta recurrence."""
        del conv_weight, conv_bias, conv_activation, allow_fused_prefill
        mixed_qkv = conv_fn(mixed_qkv, conv_state, gated_delta_meta)
        tp = (key_dim * 2 + value_dim) // mixed_qkv.size(-1)
        query, key, value = torch.split(
            mixed_qkv,
            [
                key_dim // tp,
                key_dim // tp,
                value_dim // tp,
            ],
            dim=-1,
        )
        query = query.unflatten(-1, (-1, head_k_dim))
        key = key.unflatten(-1, (-1, head_k_dim))
        value = value.unflatten(-1, (-1, head_v_dim))
        return self.forward(
            query,
            key,
            value,
            b,
            a,
            dt_bias,
            a_log_exp,
            recurrent_state,
            gated_delta_meta,
            kv_ratio,
            use_qk_l2norm_in_kernel,
        )

    @staticmethod
    def hopper_chunk_gdn():
        """Return the native SM90 chunk gated-delta-rule entrypoint when
        available."""
        return None

    @staticmethod
    def supports_periodic_checkpoints() -> bool:
        """Return whether native prefill supports periodic checkpoint
        export."""
        return False

    def update_weights(
        self,
        in_proj_qkv_w: torch.Tensor | None,
        in_proj_z_w: torch.Tensor | None,
        in_proj_ba_w: torch.Tensor | None,
    ) -> None:
        """Build or refresh optional packed projection buffers after loading or
        reload."""

    def invalidate_packed_cache(self) -> None:
        """Drop any cached packed projection buffers owned by this
        implementation."""

    def release_resources(self) -> None:
        """Release any cached buffers or execution resources owned by this
        implementation."""
        self.invalidate_packed_cache()

    def forward_compact(
        self,
        hidden_states: torch.Tensor,
        in_proj_qkv_w: torch.Tensor | None,
        in_proj_z_w: torch.Tensor | None,
        in_proj_ba_w: torch.Tensor | None,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_activation: str,
        a_log: torch.Tensor,
        a_log_exp: torch.Tensor | None,
        dt_bias: torch.Tensor,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        is_chunk: bool = False,
        fallback_qkvzba_fn: Callable[
            [torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run compact-state projection, conv1d, and recurrence returning
        ``(core_out, z)``, or ``None``."""
        return None

    @abstractmethod
    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        output_final_state: bool = False,
        spec_state_offsets: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
    ):
        """forward."""
        raise NotImplementedError

    @abstractmethod
    def fused_recurrent_gated_delta_rule(self,
                                         q: torch.Tensor,
                                         k: torch.Tensor,
                                         v: torch.Tensor,
                                         g: torch.Tensor | None = None,
                                         beta: torch.Tensor | None = None,
                                         initial_state: torch.Tensor | None = None,
                                         state_indices: torch.Tensor | None = None,
                                         scale: float | None = None,
                                         use_qk_l2norm_in_kernel: bool = False,
                                         output_final_state: bool = False,
                                         cache_seqlens: torch.Tensor | None = None,
                                         transpose_state_layout: bool = False):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class GatedDeltaRuleBuildSpec(BuildSpec[GatedDeltaRuleImpl]):
    """Request construction of a gated-delta-rule operator."""
    indexed_state: bool = False
