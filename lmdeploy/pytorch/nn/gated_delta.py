# Copyright (c) OpenMMLab. All rights reserved.

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from torch.profiler import record_function

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.causal_conv1d import CausalConv1dBuildSpec
from lmdeploy.pytorch.backends.gated_delta_rule import (
    GatedDeltaMeta,
    GatedDeltaMetaBuildSpec,
    GatedDeltaReplayState,
    GatedDeltaRuleBuildSpec,
)
from lmdeploy.pytorch.distributed import get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader


class GatedDeltaMetaBuilder:
    """Build shared gated-delta metadata through the selected backend."""

    def __init__(self, *, use_kda: bool = False) -> None:
        self.impl = get_backend().build_op(
            GatedDeltaMetaBuildSpec(indexed_state=get_build_model_context().state_cache_is_indexed, use_kda=use_kda),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    def __call__(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        return self.impl.forward(num_tokens, conv_kernel_size, state_ids, attn_metadata)


class CausalConv1dFunc:

    def __init__(self, activation: str = 'silu'):
        self.impl = get_backend().build_op(
            CausalConv1dBuildSpec(indexed_state=get_build_model_context().state_cache_is_indexed),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )
        self.activation = activation

    @record_function('causal_conv1d')
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
    ):
        return self.impl.forward(x, weight, bias, conv_state, gated_delta_meta, activation=self.activation)


class GatedDelta:

    def __init__(self, use_qk_l2norm_in_kernel: bool = True):
        self.impl = get_backend().build_op(
            GatedDeltaRuleBuildSpec(indexed_state=get_build_model_context().state_cache_is_indexed),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )
        self.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int = 1,
    ):
        """call."""
        return self.impl.forward(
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
            self.use_qk_l2norm_in_kernel,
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
        kv_ratio: int = 1,
        allow_fused_prefill: bool = False,
    ) -> torch.Tensor:
        """Run the combined convolution + gated-delta mixer."""
        return self.impl.forward_mixer(
            mixed_qkv,
            conv_fn,
            conv_weight,
            conv_bias,
            conv_activation,
            b,
            a,
            dt_bias,
            a_log_exp,
            conv_state,
            recurrent_state,
            gated_delta_meta,
            key_dim,
            value_dim,
            head_k_dim,
            head_v_dim,
            kv_ratio,
            self.use_qk_l2norm_in_kernel,
            allow_fused_prefill,
        )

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
        """Run compact-state projection, conv1d, and recurrence when
        supported."""
        return self.impl.forward_compact(
            hidden_states,
            in_proj_qkv_w,
            in_proj_z_w,
            in_proj_ba_w,
            conv_weight,
            conv_bias,
            conv_activation,
            a_log,
            a_log_exp,
            dt_bias,
            conv_state,
            recurrent_state,
            gated_delta_meta,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_kernel_size=conv_kernel_size,
            is_chunk=is_chunk,
            fallback_qkvzba_fn=fallback_qkvzba_fn,
        )

    def pack_weights(
        self,
        in_proj_qkv_w: torch.Tensor | None,
        in_proj_z_w: torch.Tensor | None,
        in_proj_ba_w: torch.Tensor | None,
    ) -> None:
        """Build or refresh optional packed projection buffers in the backend
        impl."""
        self.impl.update_weights(in_proj_qkv_w, in_proj_z_w, in_proj_ba_w)

    def invalidate_packed_cache(self) -> None:
        """Invalidate any cached packed projection buffer in the backend
        impl."""
        self.impl.invalidate_packed_cache()

    def release_resources(self) -> None:
        """Release any backend-owned cached buffers or streams."""
        self.impl.release_resources()


class CausalConv1d(nn.Module):
    """Causal conv1d wrapper."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int],
        split: Sequence[int],
        groups: int = 1,
        bias: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        tp, rank = get_tp_world_rank()
        self.tp = tp
        self.rank = rank
        in_channels = in_channels // tp
        out_channels = out_channels // tp
        groups = groups // tp
        assert len(split) == 3
        self.split = split

        weight, w_bias = self.make_weight(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            groups=groups,
            bias=bias,
            device=device,
            dtype=dtype,
        )

        self.register_weight(weight, w_bias)
        self.causal_conv1d_func = CausalConv1dFunc(activation='silu')

    @staticmethod
    def make_weight(
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int],
        groups: int = 1,
        bias: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        weight_shape = (out_channels, in_channels // groups,
                        kernel_size if isinstance(kernel_size, int) else kernel_size[0])
        bias_shape = (out_channels, ) if bias else None

        weight = torch.empty(weight_shape, device=device, dtype=dtype)
        if bias_shape is not None:
            w_bias = torch.empty(bias_shape, device=device, dtype=dtype)
        else:
            w_bias = None
        return weight, w_bias

    def register_weight(self, weight: torch.Tensor, w_bias: torch.Tensor | None = None):
        self.register_parameter('weight', nn.Parameter(weight))
        self.weight.weight_loader = self.weight_loader
        if w_bias is not None:
            self.register_parameter('bias', nn.Parameter(w_bias))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter('bias', None)

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader."""
        q, k, v = loaded_weight.split(self.split, dim=0)
        q = q.chunk(self.tp, dim=0)[self.rank]
        k = k.chunk(self.tp, dim=0)[self.rank]
        v = v.chunk(self.tp, dim=0)[self.rank]
        loaded_weight = torch.cat([q, k, v], dim=0)
        default_weight_loader(param, loaded_weight)

    def forward(self, x: torch.Tensor, conv_state: torch.Tensor | GatedDeltaReplayState,
                gated_delta_meta: GatedDeltaMeta):
        """forward."""
        return self.causal_conv1d_func(x, self.weight, self.bias, conv_state, gated_delta_meta)
