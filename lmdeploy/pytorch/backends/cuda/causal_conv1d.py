# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Callable
from functools import lru_cache, partial

import torch

from ..causal_conv1d import CausalConv1dImpl
from ..gated_delta_rule import GatedDeltaMeta, GatedDeltaReplayState
from .step_metadata import register_piecewise_graph_impl
from .utils import has_tilelang


def update_prefill_conv_state(x, conv_state, gated_delta_meta):
    """Write each row's final window and return its chronological input
    history."""
    state_ids = gated_delta_meta.state_ids
    final_state = x[0, gated_delta_meta.conv_idx].transpose(-2, -1)
    if gated_delta_meta.spec_conv_offsets is not None:
        read_offsets, write_offsets = gated_delta_meta.spec_conv_offsets
        channels = torch.arange(conv_state.size(1), device=conv_state.device)[None, :, None]
        all_inits = conv_state[state_ids[:, None, None], channels, read_offsets[:, None, :]]
    else:
        all_inits = conv_state[state_ids, :, 1:]

    all_inits.masked_fill_(gated_delta_meta.is_init[:, None, None], 0.0)
    # A short prefill keeps its own history, including when that history
    # was restored into a speculative ring buffer.
    history = all_inits.gather(2, gated_delta_meta.conv_history_idx[:, None, :].expand(
        -1, all_inits.size(1), -1))
    final_state = torch.where(gated_delta_meta.conv_history_mask[:, None, :], history, final_state)
    if gated_delta_meta.spec_conv_offsets is not None:
        conv_state[state_ids[:, None, None], channels, write_offsets[:, None, :]] = final_state
    else:
        conv_state.index_copy_(0, state_ids, final_state)

    return all_inits


class CausalConv1dTilelangImpl(CausalConv1dImpl):
    """CausalConv1d update implementation."""

    def __init__(self, indexed_state: bool = False):
        self.indexed_state = indexed_state
        from lmdeploy.pytorch.kernels.cuda.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        self.causal_conv1d_fn = causal_conv1d_fn
        self.causal_conv1d_update = causal_conv1d_update
        self._piecewise_forward: Callable[..., torch.Tensor] | None = None
        register_piecewise_graph_impl(self)

    def _prefill(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        assert x.dim() == 3
        if weight.dim() == 3:
            assert weight.size(1) == 1
            weight = weight[:, 0]

        all_inits = update_prefill_conv_state(x, conv_state, gated_delta_meta)
        output = self.conv1d_fn(
            x.transpose(-2, -1),
            weight,
            bias,
            seq_idx=gated_delta_meta.seq_idx,
            initial_states=all_inits,
            return_final_states=False,
            activation=activation,
        )
        return output.transpose(-2, -1)

    def enable_piecewise_cuda_graph(self) -> None:
        """Install the phase-dispatching causal-convolution boundary.

        Wraps ``forward`` (the decode/prefill dispatcher) so a replaying plan
        runs the phase-appropriate convolution eagerly from live metadata. This
        keeps decode requests on the decode kernel for batch-invariant outputs
        while still letting DP hybrid decode ranks share the prefill plan.
        Mirrors the CUDA attention boundary.
        """
        if self._piecewise_forward is not None:
            return

        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            PaddedTensorOutputAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        original_forward = self.forward

        @eager_boundary(
            adapter_factory=partial(PaddedTensorOutputAdapter, token_axis=1),
            reuse_bridge_after_next_step=True,
        )
        def run_eager(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            conv_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            activation: str,
        ) -> torch.Tensor:
            execution = get_piecewise_graph_execution()
            assert execution is not None
            return original_forward(
                x[:, :execution.raw_tokens],
                weight,
                bias,
                conv_state,
                gated_delta_meta,
                activation,
            )

        def piecewise_forward(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            conv_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            activation: str,
        ) -> torch.Tensor:
            if get_piecewise_graph_execution() is None:
                return original_forward(x, weight, bias, conv_state, gated_delta_meta, activation)
            return run_eager(x, weight, bias, conv_state, gated_delta_meta, activation)

        self._piecewise_forward = piecewise_forward
        self.forward = piecewise_forward

    def decode(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        """Run the fixed-shape decode update."""
        meta = gated_delta_meta
        if weight.dim() == 3:
            assert weight.size(1) == 1
            weight = weight[:, 0]
        batch_size = meta.conv_state_indices.size(0)
        q_seqlen = x.size(1) // batch_size
        is_spec_decoding = q_seqlen != 1
        x = x.squeeze(0)
        if is_spec_decoding:
            x = x.unflatten(0, (batch_size, q_seqlen)).transpose(1, 2).contiguous()
        output = self.update_fn(
            x,
            conv_state,
            weight,
            bias,
            activation=activation,
            conv_state_indices=meta.conv_state_indices,
            cache_seqlens=meta.cache_seqlens,
        )
        if is_spec_decoding:
            output = output.transpose(1, 2).flatten(0, 1)
        return output[None]

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        """Dispatch causal convolution by state layout and inference phase."""
        if isinstance(conv_state, GatedDeltaReplayState):
            return self.forward_replay(x, weight, bias, conv_state, gated_delta_meta, activation)
        if self.indexed_state:
            return self.forward_indexed(x, weight, bias, conv_state, gated_delta_meta, activation)
        if gated_delta_meta.is_decoding:
            return self.decode(x, weight, bias, conv_state, gated_delta_meta, activation)
        return self._prefill(x, weight, bias, conv_state, gated_delta_meta, activation)

    def forward_replay(self, x, weight, bias, state, metadata, activation):
        from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import replay_conv_boundaries
        if not metadata.is_decoding:
            replay_conv_boundaries(x, state, metadata, weight.shape[-1])
            return self._prefill(x, weight, bias, state.conv_state, metadata, activation)
        output = self.decode(x, weight, bias, state.conv_state, metadata, activation)
        if state.cursor.Tmax == 1:
            replay_conv_boundaries(x, state, metadata, weight.shape[-1])
        return output

    @staticmethod
    def forward_indexed(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        metadata: GatedDeltaMeta,
        activation: str,
        *,
        pcg_prefill: bool = False,
    ) -> torch.Tensor:
        """Shared indexed Qwen/KDA convolution; inputs/outputs are unit
        views."""
        from lmdeploy.pytorch.kernels.cuda.causal_conv1d import causal_conv1d_update, indexed_causal_conv1d_fwd
        if weight.ndim == 3:
            if weight.size(1) != 1:
                raise ValueError('Depthwise convolution weight must have shape [C,1,K].')
            weight = weight[:, 0]
        ssm_state_meta = metadata.ssm_state_meta
        if metadata.is_decoding:
            batch, width = ssm_state_meta.output_state_ids.shape
            values = x[0].unflatten(0, (batch, width)).transpose(1, 2)
            output = causal_conv1d_update(values, conv_state, weight, bias=bias, activation=activation,
                                         conv_state_indices=ssm_state_meta.input_state_ids,
                                         output_state_indices=ssm_state_meta.output_state_ids,
                                         channel_contiguous=True)
            return output.transpose(1, 2).flatten(0, 1).unsqueeze(0)
        ssm_prefill_meta = metadata.ssm_prefill_meta
        output = indexed_causal_conv1d_fwd(
            x.transpose(1, 2), weight, conv_state,
            ssm_state_meta.input_state_ids, ssm_state_meta.output_state_ids[:, 0],
            seq_idx=ssm_prefill_meta.seq_idx, cu_seqlens=ssm_prefill_meta.cu_seqlens,
            bias=bias, activation=activation, pcg_prefill=pcg_prefill,
            checkpoint_ids=ssm_prefill_meta.checkpoint_ids, checkpoint_offsets=ssm_prefill_meta.checkpoint_offsets)
        return output.transpose(1, 2)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Return whether this selected CUDA implementation supports PCG."""
        return True

    def conv1d_fn(self,
                  x: torch.Tensor,
                  weight: torch.Tensor,
                  bias: torch.Tensor | None = None,
                  seq_idx: torch.Tensor | None = None,
                  initial_states: torch.Tensor | None = None,
                  return_final_states: bool = False,
                  activation: str | None = None):
        return self.causal_conv1d_fn(x,
                                     weight,
                                     bias=bias,
                                     seq_idx=seq_idx,
                                     initial_states=initial_states,
                                     return_final_states=return_final_states,
                                     activation=activation)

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
        """Update conv state."""
        return self.causal_conv1d_update(
            x,
            conv_state,
            weight,
            bias=bias,
            activation=activation,
            conv_state_indices=conv_state_indices,
            cache_seqlens=cache_seqlens,
        )


class CausalConv1dDaoImpl(CausalConv1dTilelangImpl):

    def __init__(self):
        self.indexed_state = False
        self._piecewise_forward = None
        try:
            import causal_conv1d
            self.causal_conv1d_fn = causal_conv1d.causal_conv1d_fn
            self.causal_conv1d_update = causal_conv1d.causal_conv1d_update
        except Exception:
            raise RuntimeError(
                'causal_conv1d is not installed, please refer to https://github.com/Dao-AILab/causal-conv1d')
        register_piecewise_graph_impl(self)

    def conv1d_fn(self,
                  x: torch.Tensor,
                  weight: torch.Tensor,
                  bias: torch.Tensor | None = None,
                  seq_idx: torch.Tensor | None = None,
                  initial_states: torch.Tensor | None = None,
                  return_final_states: bool = False,
                  activation: str | None = None):
        # Dao's kernel: seq_idx and initial_states are mutually exclusive.
        return self.causal_conv1d_fn(x,
                                     weight,
                                     bias=bias,
                                     seq_idx=seq_idx,
                                     initial_states=None,
                                     return_final_states=return_final_states,
                                     activation=activation)


@lru_cache
def has_dao():
    try:
        import causal_conv1d  # noqa: F401
        causal_conv1d_fn = causal_conv1d.causal_conv1d_fn  # noqa: F841
        causal_conv1d_update = causal_conv1d.causal_conv1d_update  # noqa: F841
        return True
    except Exception:
        return False


def _build_causal_conv1d(indexed_state: bool = False) -> CausalConv1dImpl:
    """Build the best available CUDA causal-convolution implementation."""
    if has_tilelang():
        return CausalConv1dTilelangImpl(indexed_state=indexed_state)
    if not indexed_state and has_dao():
        return CausalConv1dDaoImpl()
    raise RuntimeError('No available implementation for CausalConv1d, '
                       'please install https://tilelang.com/ or https://github.com/Dao-AILab/causal-conv1d')
