# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA KDA backend composed from FLA and shared LMDeploy operators.

KDA is distinct from LMDeploy's gated-delta rule, but its CUDA implementation does not need copied GLM kernels. This
adapter owns only LMDeploy cache/state semantics, supports legacy rings and indexed state units, and shares the TileLang
recurrent kernel with gated-delta rule for both AR and MTP decode.
"""

from copy import copy
from functools import partial
from typing import Any

import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState
from lmdeploy.pytorch.backends.kda import KdaImpl

from .gated_delta_rule import GatedDeltaStepMetaUpdater, _state_scatter, _state_select
from .step_metadata import register_step_metadata_impl


def _select_state(state: torch.Tensor, metadata: Any) -> torch.Tensor:
    valid = metadata.valid_state
    if metadata.is_init is not None:
        valid = valid & ~metadata.is_init
    ids = torch.where(valid, metadata.state_ids, -1)
    # Treat the ordinary AR bank as a one-slot ring; share the same masked
    # gather/scatter kernels with GDN and speculative state checkpoints.
    return _state_select(state.unsqueeze(1), ids, torch.zeros_like(ids))


def _store_state(state: torch.Tensor, value: torch.Tensor,
                 metadata: Any) -> None:
    ids = torch.where(metadata.valid_state, metadata.state_ids, -1)
    _state_scatter(state.unsqueeze(1), ids, torch.zeros_like(ids), value)


def _can_write_kda_bridge(bridge: torch.Tensor, meta: Any) -> bool:
    """Check live compact metadata against the graph-owned storage."""
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    from .gated_delta_rule import CudaCompactGatedDeltaMeta

    if (type(meta) is not CudaCompactGatedDeltaMeta or meta.is_decoding
            or type(meta.ssm_state_meta) is not SSMStateMetadata
            or type(meta.ssm_prefill_meta) is not SSMPrefillMetadata):
        return False
    storage = bridge.untyped_storage()
    begin = storage.data_ptr()
    end = begin + storage.nbytes()
    device = bridge.device
    for record in (meta, meta.ssm_state_meta, meta.ssm_prefill_meta):
        for value in vars(record).values():
            if type(value) is torch.Tensor:
                if value.layout != torch.strided or value.device != device:
                    return False
                buf = value.untyped_storage()
                address = buf.data_ptr()
                if address < end and begin < address + buf.nbytes():
                    return False
            elif (value is not None and type(value) not in (int, float, bool)
                  and value is not meta.ssm_state_meta and value is not meta.ssm_prefill_meta):
                return False
    return True


class CudaKdaImpl(KdaImpl):
    """FLA prefill and shared channelwise gated-delta decode."""

    def __init__(self, indexed_state: bool = False):
        self.indexed_state = indexed_state
        self.flashkda_prefill = None
        self.flashkda_supports_checkpoints = False
        if indexed_state and (envs.flash_kda_lib or envs.fla_flash_kda):
            capability = torch.cuda.get_device_capability()
            if envs.flash_kda_lib and capability == (9, 0):
                from .flashkda import load_flashkda_prefill
                self.flashkda_prefill = load_flashkda_prefill(envs.flash_kda_lib_path)
                self.flashkda_supports_checkpoints = True
            elif envs.fla_flash_kda and capability in ((9, 0), (10, 0), (10, 3), (12, 0)):
                from .flashkda import load_fla_flashkda_prefill
                self.flashkda_prefill = load_fla_flashkda_prefill()
        try:
            from fla.modules.conv.triton.ops import (
                causal_conv1d_fwd,
                causal_conv1d_update,
            )
            from fla.ops.kda import chunk_kda
            from fla.ops.kda.gate import kda_gate_fwd
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                'GLM-5.3 KDA requires flash-linear-attention==0.6.0.'
            ) from exc
        self.causal_conv1d_fwd = causal_conv1d_fwd
        self.causal_conv1d_update = causal_conv1d_update
        self.chunk_kda = chunk_kda
        from lmdeploy.pytorch.kernels.cuda.causal_conv1d import causal_conv1d_update as shared_conv_update
        from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule
        self.shared_conv_update = shared_conv_update
        self.kda_gate = kda_gate_fwd
        self.recurrent_func = fused_recurrent_gated_delta_rule
        self.fused_recurrent_kda = self._decode_recurrent
        self._piecewise_forward = None
        self._graph_execution = None
        register_step_metadata_impl(self)

    def get_step_metadata_provider(self):
        """Select preparation for the construction-time state layout."""
        return GatedDeltaStepMetaUpdater(indexed_state=self.indexed_state)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Keep recurrence, convolution and live state updates eager."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Bind current KDA metadata between captured projection pieces."""
        if self._piecewise_forward is not None:
            return
        from .graph_runner.piecewise import (
            ViewTolerantPaddedAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        original_forward = self.forward

        class KdaOutputAdapter(ViewTolerantPaddedAdapter):

            validated_replay_kwarg = 'metadata'

            @staticmethod
            def validate_replay_output(bridge, _args, kwargs):
                execution = get_piecewise_graph_execution()
                # Reading the state tables costs more than a copy on small chunks.
                return (execution.raw_tokens == execution.token_bucket >= 4096
                        and bridge.layout == torch.strided and bridge.is_contiguous()
                        and _can_write_kda_bridge(bridge, kwargs['metadata']))

        direct = self.indexed_state and self.flashkda_supports_checkpoints
        self._graph_execution = get_piecewise_graph_execution if direct else None

        @eager_boundary(
            adapter_factory=partial(KdaOutputAdapter, token_axis=1),
            reuse_bridge_after_next_step=True,
            replay_out_kwarg='pcg_out' if direct else None,
        )
        def run_eager(mixed_qkv, raw_gate, raw_beta, *args, pcg_out=None, **kwargs):
            execution = get_piecewise_graph_execution()
            assert execution is not None
            rows = execution.raw_tokens
            if pcg_out is not None:
                return self.forward_indexed(mixed_qkv, raw_gate, raw_beta, *args, pcg_out=pcg_out, **kwargs)
            return original_forward(mixed_qkv[:, :rows], raw_gate[:, :rows], raw_beta[:, :rows], *args, **kwargs)

        def piecewise_forward(mixed_qkv, raw_gate, raw_beta, *args, **kwargs):
            if get_piecewise_graph_execution() is None:
                return original_forward(mixed_qkv, raw_gate, raw_beta, *args, **kwargs)
            return run_eager(mixed_qkv, raw_gate, raw_beta, *args, **kwargs)

        self._piecewise_forward = piecewise_forward
        self.forward = piecewise_forward

    def _forward_spec(self, mixed_qkv, raw_gate, raw_beta, conv_state,
                      recurrent_state, metadata, replay_state=None, **kwargs):
        """Checkpoint every verified token at its accepted-history ring slot.

        State is addressed by accepted history length, not the last proposed length. The ring therefore also handles
        zero/partial acceptance and request reordering without a scheduler-side rollback hook.
        """
        if metadata.is_decoding:
            return self._forward_spec_decode(mixed_qkv, raw_gate, raw_beta,
                                             conv_state, recurrent_state, metadata, **kwargs)
        history = metadata.cache_seqlens.long()
        ring_size = metadata.num_spec_tokens + 1
        ids = torch.where(metadata.valid_state, metadata.state_ids, -1).long()
        read_slot = history.remainder(ring_size)
        # FLA prefill consumes a chronological window; the persistent cache
        # uses the same compact token ring as Qwen3.5's causal convolution.
        conv_cache = _select_state(conv_state, metadata)
        width = kwargs['conv_weight'].shape[-1]
        offsets = torch.arange(-width, 0, device=ids.device)
        read_offsets = (history[:, None] + offsets).remainder(conv_state.size(-1))
        conv = conv_cache.gather(2, read_offsets[:, None].expand(-1, conv_cache.size(1), -1))
        recurrent = (_select_state(recurrent_state, metadata) if replay_state is not None
                     else _state_select(recurrent_state, ids, read_slot))
        local = copy(metadata)
        local.num_spec_tokens = 0
        local.spec_state_offsets = None
        local.spec_conv_offsets = None
        local.state_ids = torch.arange(ids.numel(), device=ids.device)

        def store(state, values, lengths):
            slots = lengths.remainder(ring_size)
            _state_scatter(state, ids, slots, values)

        output = self.forward(mixed_qkv, raw_gate, raw_beta,
                              conv_state=conv, recurrent_state=recurrent,
                              metadata=local, **kwargs)
        lengths = history + metadata.cu_seqlens.diff()
        write_offsets = (lengths[:, None] + offsets).remainder(conv_state.size(-1))
        conv_cache.scatter_(2, write_offsets[:, None].expand(-1, conv_cache.size(1), -1), conv)
        _store_state(conv_state, conv_cache, metadata)
        if replay_state is not None:
            _store_state(recurrent_state, recurrent, metadata)
        else:
            store(recurrent_state, recurrent, lengths)
        return output

    def _forward_replay(self, mixed_qkv, raw_gate, raw_beta, metadata, state, **kwargs):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import (
            fold_gdn_replayssm_standard_history,
            fused_recurrent_gdn_replayssm_decode,
        )
        from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import (
            fold_gdn_replayssm_mtp_history,
            fused_recurrent_gdn_replayssm_spec,
            make_gdn_replayssm_spec_workspace,
        )
        from lmdeploy.pytorch.kernels.cuda.kda_replayssm import prepare_kda_replay_gates

        conv_state, recurrent_state = state.conv_state, state.checkpoint
        ids = metadata.origin_state_ids
        if not metadata.is_decoding:
            if state.shared_checkpoint is not None:
                return self._prefill_replay_indexed(mixed_qkv, raw_gate, raw_beta, metadata, state, **kwargs)
            if state.cursor.Tmax > 1:
                fold_gdn_replayssm_mtp_history(state, ids)
                # Reuse the original convolution ring/prefill path, but select
                # and store a single recurrent checkpoint instead of Tmax states.
                return self._forward_spec(mixed_qkv, raw_gate, raw_beta, conv_state,
                                          recurrent_state, metadata, replay_state=state, **kwargs)
            fold_gdn_replayssm_standard_history(
                state.checkpoint, state.d_ring, state.k_ring, state.g_ring,
                state.cursor.packed_cursor, ids)
            return self.forward(mixed_qkv, raw_gate, raw_beta, conv_state=conv_state,
                                recurrent_state=recurrent_state, metadata=metadata, **kwargs)

        batch = ids.numel()
        steps = mixed_qkv.size(1) // batch
        heads, dim = kwargs['num_heads'], kwargs['head_dim']
        if state.cursor.Tmax > 1:
            # Keep upstream's tentative convolution ring and accepted-history
            # addressing; only the recurrent-state representation changes.
            weight = kwargs['conv_weight']
            if weight.ndim == 3:
                weight = weight.squeeze(1)
            mixed = self.shared_conv_update(
                mixed_qkv.reshape(batch, steps, -1).transpose(1, 2), conv_state, weight,
                bias=kwargs['conv_bias'], activation='silu',
                conv_state_indices=ids.to(torch.int32), cache_seqlens=metadata.cache_seqlens)
            # Replay verify reads stride-T channels directly, avoiding a
            # full Q/K/V pack while preserving upstream convolution state.
            mixed = mixed.transpose(1, 2)
        else:
            mixed = self._conv(mixed_qkv, kwargs['conv_weight'], kwargs['conv_bias'],
                               conv_state, metadata).reshape(batch, steps, -1)
        q, k, v = [x.reshape(batch, steps, heads, dim)
                   for x in mixed.split(heads * dim, dim=-1)]
        g, beta = prepare_kda_replay_gates(
            raw_gate.reshape(batch, steps, heads, dim).contiguous(),
            raw_beta.reshape(batch, steps, heads).contiguous(),
            kwargs['a_log'], kwargs['dt_bias'], kwargs['lower_bound'])
        if state.cursor.Tmax == 1:
            output, _ = fused_recurrent_gdn_replayssm_decode(
                q, k, v, g, beta, state.checkpoint, state.d_ring, state.k_ring,
                state.g_ring, state.cursor.packed_cursor, ids, force_flush=state.force_flush)
        else:
            # Retain every capture bucket's workspace addresses until release.
            # Scratch uses batch rows, independent of persistent prefix slots.
            # Geometry/dtype/device are fixed for this operator's model lifetime.
            capacity = 1 << (batch - 1).bit_length()
            if not hasattr(self, '_replayssm_workspaces'):
                self._replayssm_workspaces = {}
            if capacity not in self._replayssm_workspaces:
                self._replayssm_workspaces[capacity] = make_gdn_replayssm_spec_workspace(state, capacity)
            output, _ = fused_recurrent_gdn_replayssm_spec(
                q, k, v, g, beta, state, ids, metadata.q_seqlens,
                workspace=self._replayssm_workspaces[capacity])
        if state.cursor.Tmax == 1 and state.shared_checkpoint is not None:
            from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import (
                export_replay_checkpoint,
                replay_conv_boundaries,
            )
            export_replay_checkpoint(state, metadata)
            replay_conv_boundaries(mixed_qkv, state, metadata, kwargs['conv_weight'].shape[-1])
        return output.reshape(1, batch * steps, heads, dim)

    def _prefill_replay_indexed(self, mixed_qkv, raw_gate, raw_beta, metadata, state, **kwargs):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import fold_gdn_replayssm_standard_history
        from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import fold_gdn_replayssm_mtp_history
        from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda
        from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import restore_replay_checkpoint

        from .causal_conv1d import CausalConv1dTilelangImpl

        restore_replay_checkpoint(state, metadata)
        if state.cursor.Tmax > 1:
            fold_gdn_replayssm_mtp_history(state, metadata.origin_state_ids)
        else:
            fold_gdn_replayssm_standard_history(state.checkpoint, state.d_ring, state.k_ring, state.g_ring,
                                                state.cursor.packed_cursor, metadata.origin_state_ids)
        # The same conv boundary handles Qwen GDN and GLM KDA Replay layouts.
        if not hasattr(self, '_replay_conv'):
            self._replay_conv = CausalConv1dTilelangImpl(indexed_state=True)
        mixed = self._replay_conv.forward_replay(mixed_qkv, kwargs['conv_weight'], kwargs['conv_bias'],
                                                state, metadata, 'silu')
        heads, dim = kwargs['num_heads'], kwargs['head_dim']
        q, k, v = [x.unflatten(-1, (heads, dim)) for x in mixed.split(heads * dim, dim=-1)]
        prefill = metadata.ssm_prefill_meta
        return indexed_chunk_kda(
            q, k, v, raw_gate.unflatten(-1, (heads, dim)), raw_beta, state.checkpoint,
            metadata.origin_state_ids, metadata.origin_state_ids,
            A_log=kwargs['a_log'], dt_bias=kwargs['dt_bias'], use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True,
            lower_bound=kwargs['lower_bound'], state_v_first=True,
            cu_seqlens=prefill.cu_seqlens, chunk_indices=prefill.chunk_indices,
            chunk_offsets=prefill.chunk_offsets, checkpoint_ids=prefill.checkpoint_ids,
            checkpoint_offsets=prefill.checkpoint_offsets, checkpoint_pool=state.shared_checkpoint)

    def _decode_recurrent(self, q, k, v, g, beta, A_log, dt_bias, initial_state,
                          output_final_state=True, lower_bound=None, state_indices=None, cache_seqlens=None,
                          output_state_indices=None,  **kwargs):
        """Keep AR and MTP on the same recurrence and gate arithmetic."""
        gate_args = {}
        if lower_bound is not None:
            gate_args = dict(a_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        else:
            g = self.kda_gate(g, A_log, dt_bias)
            beta = beta.float().sigmoid()
        return self.recurrent_func(q, k, v, g=g, beta=beta,
                                   initial_state=initial_state, output_final_state=output_final_state,
                                   use_qk_l2norm_in_kernel=True, transpose_state_layout=True,
                                   state_indices=state_indices, cache_seqlens=cache_seqlens,
                                   output_state_indices=output_state_indices,
                                   **gate_args)

    def _forward_spec_decode(self, mixed_qkv, raw_gate, raw_beta, conv_state,
                             recurrent_state, metadata, **kwargs):
        """Reuse causal-convolution token rings and one verification
        recurrence.

        The recurrence is parallel across state tiles, not across causally dependent timesteps. Each timestep is saved
        for partial acceptance.
        """
        ids = metadata.state_ids.long()
        batch = ids.numel()
        steps = mixed_qkv.size(1) // batch
        ring = metadata.num_spec_tokens + 1
        if steps > ring:
            raise ValueError('KDA verification exceeds the configured state ring.')
        history = metadata.cache_seqlens
        signed_ids = torch.where(metadata.valid_state, ids, -1)
        values = mixed_qkv.reshape(batch, steps, -1).transpose(1, 2)
        weight = kwargs['conv_weight']
        if weight.ndim == 3:
            if weight.size(1) != 1:
                raise ValueError('KDA depthwise convolution weight must have shape [D, 1, K].')
            weight = weight.squeeze(1)
        mixed = self.shared_conv_update(values, conv_state, weight,
                                        bias=kwargs['conv_bias'], activation='silu',
                                        conv_state_indices=signed_ids.to(torch.int32),
                                        cache_seqlens=history)
        mixed = mixed.transpose(1, 2)
        heads, dim = kwargs['num_heads'], kwargs['head_dim']
        q, k, v = [x.reshape(batch, steps, heads, dim)
                   for x in mixed.split(heads * dim, dim=-1)]
        output, _ = self._decode_recurrent(
            q, k, v, g=raw_gate.reshape(batch, steps, heads, dim).contiguous(),
            beta=raw_beta.reshape(batch, steps, heads).contiguous(),
            A_log=kwargs['a_log'], dt_bias=kwargs['dt_bias'], lower_bound=kwargs['lower_bound'],
            initial_state=recurrent_state, state_indices=signed_ids, cache_seqlens=history,
            output_final_state=True)
        return output.reshape(1, batch * steps, heads, dim)

    def _conv(
        self,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        metadata: Any,
    ) -> torch.Tensor:
        selected_state = _select_state(conv_state, metadata)
        if conv_weight.dim() == 3:
            if conv_weight.size(1) != 1:
                raise ValueError(
                    'KDA depthwise convolution weight must have shape '
                    '[D, 1, K].')
            conv_weight = conv_weight.squeeze(1)
        if metadata.is_decoding:
            mixed_qkv, final_state = self.causal_conv1d_update(
                x=mixed_qkv,
                cache=selected_state,
                weight=conv_weight,
                bias=conv_bias,
                activation='silu',
            )
        else:
            mixed_qkv, final_state = self.causal_conv1d_fwd(
                x=mixed_qkv,
                weight=conv_weight,
                bias=conv_bias,
                residual=None,
                initial_state=selected_state,
                output_final_state=True,
                activation='silu',
                cu_seqlens=metadata.cu_seqlens,
            )
        _store_state(conv_state, final_state, metadata)
        return mixed_qkv

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        metadata: Any,
        num_heads: int,
        head_dim: int,
        lower_bound: float,
    ) -> torch.Tensor:
        if isinstance(recurrent_state, GatedDeltaReplayState):
            return self._forward_replay(
                mixed_qkv, raw_gate, raw_beta, metadata, recurrent_state, conv_weight=conv_weight, conv_bias=conv_bias,
                a_log=a_log, dt_bias=dt_bias, num_heads=num_heads,
                head_dim=head_dim, lower_bound=lower_bound)
        if self.indexed_state:
            return self.forward_indexed(
                mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias, a_log, dt_bias,
                conv_state, recurrent_state, metadata, num_heads, head_dim, lower_bound)
        if (getattr(metadata, 'num_spec_tokens', 0) or 0) > 0:
            return self._forward_spec(
                mixed_qkv, raw_gate, raw_beta, conv_state, recurrent_state,
                metadata, conv_weight=conv_weight, conv_bias=conv_bias,
                a_log=a_log, dt_bias=dt_bias, num_heads=num_heads,
                head_dim=head_dim, lower_bound=lower_bound)
        batch_size = metadata.state_ids.numel()
        if metadata.is_decoding:
            query_length = mixed_qkv.size(1) // batch_size
            if query_length != 1:
                raise NotImplementedError(
                    'GLM-5.3 KDA supports single-token autoregressive decode only.')

        mixed_qkv = self._conv(mixed_qkv, conv_weight, conv_bias,
                               conv_state, metadata)
        q, k, v = mixed_qkv.split(num_heads * head_dim, dim=-1)
        q = q.unflatten(-1, (num_heads, head_dim))
        k = k.unflatten(-1, (num_heads, head_dim))
        v = v.unflatten(-1, (num_heads, head_dim))
        raw_gate = raw_gate.unflatten(
            -1, (num_heads, head_dim)).contiguous()
        raw_beta = raw_beta.contiguous()
        selected_state = _select_state(recurrent_state, metadata)

        if metadata.is_decoding:
            def decode_view(x: torch.Tensor) -> torch.Tensor:
                return x.squeeze(0).unflatten(
                    0, (batch_size, 1))

            output, final_state = self.fused_recurrent_kda(
                q=decode_view(q),
                k=decode_view(k),
                v=decode_view(v),
                g=decode_view(raw_gate),
                beta=decode_view(raw_beta),
                A_log=a_log,
                dt_bias=dt_bias,
                initial_state=selected_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=lower_bound,
                state_v_first=True,
            )
            output = output.flatten(0, 1).unsqueeze(0)
        else:
            output, final_state = self.chunk_kda(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=raw_gate,
                beta=raw_beta,
                A_log=a_log,
                dt_bias=dt_bias,
                initial_state=selected_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=True,
                lower_bound=lower_bound,
                state_v_first=True,
                cu_seqlens=metadata.cu_seqlens,
            )
        _store_state(recurrent_state, final_state, metadata)
        return output


    def forward_indexed(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        metadata: Any,
        num_heads: int,
        head_dim: int,
        lower_bound: float,
        *,
        pcg_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .causal_conv1d import CausalConv1dTilelangImpl
        ids = metadata.ssm_state_meta
        # Warmup and capture have no KDA output bridge yet. The convolution
        # writes its own output and can already use the exact-bucket kernel.
        execution = self._graph_execution() if self._graph_execution is not None and not metadata.is_decoding else None
        pcg_prefill = execution is not None and execution.raw_tokens == execution.token_bucket
        mixed = CausalConv1dTilelangImpl.forward_indexed(
            mixed_qkv, conv_weight, conv_bias, conv_state, metadata, 'silu', pcg_prefill=pcg_prefill)
        q, k, v = [x.unflatten(-1, (num_heads, head_dim))
                   for x in mixed.split(num_heads * head_dim, dim=-1)]
        gate = raw_gate.unflatten(-1, (num_heads, head_dim)).contiguous()
        beta = raw_beta.contiguous()
        if metadata.is_decoding:
            batch, width = ids.output_state_ids.shape
            q, k, v = [x[0].unflatten(0, (batch, width)) for x in (q, k, v)]
            gate, beta = [x[0].unflatten(0, (batch, width)).contiguous() for x in (gate, beta)]
            output, _ = self._decode_recurrent(
                q, k, v, g=gate, beta=beta, A_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound,
                initial_state=recurrent_state, output_final_state=True,
                state_indices=ids.input_state_ids, output_state_indices=ids.output_state_ids)
            return output.flatten(0, 1).unsqueeze(0)
        prefill = metadata.ssm_prefill_meta
        if (self.flashkda_prefill is not None and head_dim == 128 and q.dtype == torch.bfloat16
                and recurrent_state.dtype in (torch.float32, torch.bfloat16) and lower_bound is not None
                and recurrent_state[0].is_contiguous()
                and (prefill.checkpoint_ids is None or self.flashkda_supports_checkpoints)):
            if (pcg_out is not None and self.flashkda_supports_checkpoints
                    and pcg_out.shape == gate.shape and pcg_out.dtype == gate.dtype and pcg_out.device == gate.device):
                return self.flashkda_prefill(q, k, v, gate, beta, recurrent_state, ids.input_state_ids,
                                             ids.output_state_ids[:, 0], prefill, a_log, dt_bias, lower_bound,
                                             out=pcg_out)
            return self.flashkda_prefill(q, k, v, gate, beta, recurrent_state, ids.input_state_ids,
                                         ids.output_state_ids[:, 0], prefill, a_log, dt_bias, lower_bound)
        # indexed_chunk_kda normalizes projection views for FLA's chunk math.
        from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda
        return indexed_chunk_kda(
            q, k, v, gate, beta, recurrent_state, ids.input_state_ids, ids.output_state_ids[:, 0],
            A_log=a_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=lower_bound, state_v_first=True,
            cu_seqlens=prefill.cu_seqlens, chunk_indices=prefill.chunk_indices,
            chunk_offsets=prefill.chunk_offsets, checkpoint_ids=prefill.checkpoint_ids,
            checkpoint_offsets=prefill.checkpoint_offsets)
