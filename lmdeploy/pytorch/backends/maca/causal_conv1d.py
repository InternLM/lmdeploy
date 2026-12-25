# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA implementation for LMDeploy's causal-convolution BuildSpec."""

import torch

from ..causal_conv1d import CausalConv1dImpl
from ..gated_delta_rule import GatedDeltaMeta


class MacaCausalConv1dImpl(CausalConv1dImpl):
    """Wrap LMDeploy's native MACA causal-convolution kernels."""

    @staticmethod
    def _weight_2d(weight: torch.Tensor) -> torch.Tensor:
        if weight.dim() == 3:
            assert weight.size(1) == 1
            weight = weight[:, 0]
        return weight

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.maca.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

        weight = self._weight_2d(weight)
        x_2d = x.squeeze(0)

        if gated_delta_meta.is_decoding or getattr(gated_delta_meta, 'is_multi_token_decoding', False):
            batch_size = gated_delta_meta.conv_state_indices.size(0)
            q_len = x_2d.size(0) // batch_size
            if q_len == 1:
                out = causal_conv1d_update(
                    x_2d,
                    conv_state,
                    weight,
                    bias,
                    activation=activation,
                    conv_state_indices=gated_delta_meta.conv_state_indices,
                    cache_seqlens=gated_delta_meta.cache_seqlens,
                )
                return out.unsqueeze(0)

            x_3d = x_2d.unflatten(0, (batch_size, q_len)).transpose(1, 2).contiguous()
            out_3d = causal_conv1d_update(
                x_3d,
                conv_state,
                weight,
                bias,
                activation=activation,
                conv_state_indices=gated_delta_meta.conv_state_indices,
                cache_seqlens=gated_delta_meta.cache_seqlens,
            )
            return out_3d.transpose(1, 2).flatten(0, 1).unsqueeze(0)

        read_conv_offsets = None
        write_conv_offsets = None
        if gated_delta_meta.spec_conv_offsets is not None:
            read_conv_offsets, write_conv_offsets = gated_delta_meta.spec_conv_offsets

        has_initial_state = getattr(gated_delta_meta, 'has_initial_state', None)
        if has_initial_state is None and getattr(gated_delta_meta, 'is_init', None) is not None:
            has_initial_state = ~gated_delta_meta.is_init

        out = causal_conv1d_fn(
            x_2d.transpose(0, 1).contiguous(),
            weight,
            bias,
            activation=activation,
            conv_states=conv_state,
            has_initial_state=has_initial_state,
            cache_indices=gated_delta_meta.conv_state_indices,
            query_start_loc=gated_delta_meta.cu_seqlens,
            read_conv_offsets=read_conv_offsets,
            write_conv_offsets=write_conv_offsets,
        )
        return out.transpose(0, 1).unsqueeze(0)

    def conv1d_fn(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        initial_states: torch.Tensor | None = None,
        return_final_states: bool = False,
        activation: str | None = None,
    ):
        del x, weight, bias, seq_idx, initial_states, return_final_states, activation
        raise NotImplementedError('MacaCausalConv1dImpl.conv1d_fn is not implemented; use forward().')

    def update_fn(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        conv_state_indices: torch.Tensor | None = None,
        cache_seqlens: torch.Tensor | None = None,
    ):
        from lmdeploy.pytorch.kernels.maca.causal_conv1d import causal_conv1d_update

        return causal_conv1d_update(
            x,
            conv_state,
            self._weight_2d(weight),
            bias=bias,
            activation=activation,
            conv_state_indices=conv_state_indices,
            cache_seqlens=cache_seqlens,
        )
