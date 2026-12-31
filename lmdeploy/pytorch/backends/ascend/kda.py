# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any

import torch

from lmdeploy.pytorch.backends.kda import KdaImpl

# fla_npu recurrent_kda.h validates each sequence before processing the batch.
_MAX_RECURRENT_STEPS = 8


def _store_ring(state, ids, slots, values):
    if state.device.type == 'npu' and state[0, 0].is_contiguous():
        from lmdeploy.pytorch.kernels.ascend.triton_ops.cache_scatter import store_slots

        store_slots(state, ids, slots, values)
    else:
        valid = ids >= 0
        state[ids[valid], slots[valid]] = values[valid]


def _flat_state(state: torch.Tensor):
    """Expose [request, slot, H, V, K] as rows without copying neighboring
    layers."""
    size = state.shape[2:].numel()
    if (not state.numel() or not state[0].is_contiguous() or state.stride(0) % size
            or state.stride(0) < state.size(1) * size):
        return None, 0
    stride = state.stride(0) // size
    span = (state.size(0) - 1) * stride + state.size(1)
    return state.as_strided((span, *state.shape[2:]), state.stride()[1:]), stride


def _window_slots(ids, history, stride, ring, steps):
    """Column zero holds the input state and is overwritten by the first
    output."""
    rows = ids.clamp_min(0) * stride
    offset = torch.arange(1, steps + 1, device=ids.device)
    table = rows[:, None] + (history[:, None] + offset).remainder(ring)
    dst = table[:, 0].masked_fill(ids < 0, -1)
    return table, rows + history.remainder(ring), dst


def _load_ops():
    """Load the public AscendC KDA provider used by vLLM-Ascend."""
    try:
        from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
    except ImportError as exc:
        raise RuntimeError('Ascend KDA operators are unavailable; install flash-linear-attention-npu.') from exc
    return chunk_kda_fwd, recurrent_kda


class AscendKdaImpl(KdaImpl):
    """KDA with a checkpoint for every speculative position."""

    def __init__(self):
        self.chunk_kda_fwd, self.recurrent_kda = _load_ops()
        from .causal_conv1d import AscendCausalConv1dImpl

        self.conv = AscendCausalConv1dImpl(use_kda=True)

    @staticmethod
    def _heads(x: torch.Tensor, heads: int, dim: int) -> torch.Tensor:
        return x.unflatten(-1, (heads, dim)).contiguous()

    @staticmethod
    def _select_state(
        recurrent_state: torch.Tensor, state_ids: torch.Tensor, metadata: Any
    ) -> tuple[torch.Tensor, int | None, torch.Tensor | None]:
        state_ids = state_ids.to(torch.int64).clamp_min(0)
        if recurrent_state.dim() == 5:
            ring = recurrent_state.size(1)
            offsets = getattr(metadata, 'spec_state_offsets', None)
            history = getattr(metadata, 'cache_seqlens', None)
            if offsets is not None:
                read_slots = offsets[0].to(torch.int64).remainder(ring)
            elif history is not None:
                read_slots = history.to(torch.int64).remainder(ring)
            else:
                read_slots = torch.zeros_like(state_ids)
            if recurrent_state.device.type == 'npu':
                flat, stride = _flat_state(recurrent_state)
                if flat is not None:
                    from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

                    initial = flat.new_empty((state_ids.numel(), *flat.shape[1:]))
                    copy_state_rows(flat, initial, src_ids=state_ids * stride + read_slots)
                    return initial, ring, read_slots
            initial = recurrent_state[state_ids, read_slots].contiguous()
            return initial, ring, read_slots
        return recurrent_state.index_select(0, state_ids).contiguous(), None, None

    @staticmethod
    def _write_state(
        recurrent_state: torch.Tensor,
        state_ids: torch.Tensor,
        final_state: torch.Tensor,
        metadata: Any,
        ring: int | None,
        read_slots: torch.Tensor | None,
        *,
        prefill: bool,
    ) -> None:
        state_ids = state_ids.to(torch.int64)
        final_state = final_state.to(recurrent_state.dtype)
        if ring is None:
            _store_ring(recurrent_state.unsqueeze(1), state_ids, torch.zeros_like(state_ids), final_state)
            return
        offsets = getattr(metadata, 'spec_state_offsets', None)
        history = getattr(metadata, 'cache_seqlens', None)
        if offsets is not None:
            write_slots = offsets[1].to(torch.int64)
        else:
            start = history if history is not None else read_slots
            if start is None:
                start = torch.zeros_like(state_ids)
            advance = metadata.q_seqlens if prefill else 1
            write_slots = start.to(torch.int64) + advance
        _store_ring(recurrent_state, state_ids, write_slots.remainder(ring), final_state)

    def forward(
        self,
        mixed_qkv,
        raw_gate,
        raw_beta,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        conv_state,
        recurrent_state,
        metadata,
        num_heads,
        head_dim,
        lower_bound,
    ):
        """Run KDA and save each speculative state so decoding can resume after
        a rejection."""
        ids = getattr(metadata, 'ssm_state_meta', None)
        mixed_qkv = self.conv.forward(mixed_qkv, conv_weight, conv_bias, conv_state, metadata, activation='silu')
        q, k, v = mixed_qkv.split(num_heads * head_dim, dim=-1)
        q = self._heads(q, num_heads, head_dim)
        k = self._heads(k, num_heads, head_dim)
        v = self._heads(v, num_heads, head_dim)
        gate = raw_gate.unflatten(-1, (num_heads, head_dim)).contiguous()
        beta = raw_beta.unflatten(-1, (num_heads,)).contiguous()
        cu = metadata.cu_seqlens
        state_ids = metadata.state_ids.long()
        decode = metadata.is_decoding or metadata.is_multi_token_decoding
        pool = None
        if ids is not None:
            from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

            from .kda_state import recurrent_rows

            flat, stride = recurrent_rows(recurrent_state)
            # All layers share the same packed unit stride and submitted IDs.
            if not hasattr(metadata, 'kda_unit_rows'):
                src = ids.input_state_ids.clamp_min(0) * stride
                table = ids.output_state_ids * stride
                dst = table[:, 0].masked_fill(table[:, 0] <= 0, -1)
                metadata.kda_unit_rows = src, dst, table.clamp_min(0)
            src, dst, indices = metadata.kda_unit_rows
            if decode:
                # AscendC consumes the first destination as input. Never
                # stage into a shared checkpoint or a padded destination.
                copy_state_rows(flat, flat, src, dst)
                pool = flat
        elif metadata.is_decoding and recurrent_state.dim() == 4:
            pool, indices = recurrent_state, metadata.conv_state_indices.clamp_min(0)
        elif decode and recurrent_state.dim() == 5 and recurrent_state.device.type == 'npu':
            # The AscendC recurrent op supports a table of output slots, one
            # column per draft position. Stage the history one slot ahead to
            # preserve the accepted prefix through speculative verification.
            steps = q.size(1) // state_ids.numel()
            ring = recurrent_state.size(1)
            flat, stride = _flat_state(recurrent_state)
            if flat is not None and 1 < steps <= min(ring, _MAX_RECURRENT_STEPS) and (
                    steps * state_ids.numel() == q.size(1)):
                from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

                slots = getattr(metadata, 'kda_window_slots', None)
                key = (stride, ring, steps)
                if slots is None or slots[0] != key:
                    slots = (key, _window_slots(state_ids, metadata.cache_seqlens, stride, ring, steps))
                    metadata.kda_window_slots = slots
                indices, src, dst = slots[1]
                copy_state_rows(flat, flat, src, dst)
                pool = flat
        if pool is not None:
            output, _ = self.recurrent_kda(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                gate.contiguous(),
                beta.contiguous(),
                pool,
                cu_seqlens=cu,
                ssm_state_indices=indices,
                A_log=a_log.reshape(-1).contiguous(),
                dt_bias=dt_bias.contiguous(),
                layout='BSND',
                scale=head_dim**-0.5,
                output_final_state=False,
                inplace_final_state=True,
                state_v_first=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=lower_bound is not None,
                lower_bound=lower_bound if lower_bound is not None else -5.0,
            )
            return output
        if (
            recurrent_state.dim() == 5  # per-step ring pool
            and (metadata.is_decoding or metadata.is_multi_token_decoding)
        ):
            orig = q.shape
            ids = state_ids.clamp_min(0)
            reqs = ids.numel()
            steps = orig[1] // reqs
            ring = recurrent_state.size(1)
            # Tokens are request-blocked (metadata.cu_seqlens = [0, steps,
            # 2*steps, ...]) while each call yields [1, 1, reqs, ...] per step
            # and reuses the state buffer it leaves behind, so only the first
            # step gathers from the pool and the outputs are interleaved with
            # stack, not concatenated.
            window = torch.arange(1, reqs + 1, device=q.device, dtype=torch.int32)
            step_cu = torch.arange(reqs + 1, device=q.device, dtype=torch.int32)
            history = metadata.cache_seqlens.to(torch.int64).clamp_min(0)
            outs, padded = [], None
            for step in range(steps):
                if padded is None:
                    initial = recurrent_state[ids, (history + step).remainder(ring)].contiguous()
                    padded = torch.cat([torch.zeros_like(initial[:1]), initial], dim=0)
                out, _ = self.recurrent_kda(
                    q[:, step::steps].contiguous(),
                    k[:, step::steps].contiguous(),
                    v[:, step::steps].contiguous(),
                    gate[:, step::steps].contiguous(),
                    beta[:, step::steps].contiguous(),
                    padded,
                    cu_seqlens=step_cu,
                    ssm_state_indices=window,
                    A_log=a_log.reshape(-1).contiguous(),
                    dt_bias=dt_bias.contiguous(),
                    layout='BSND',
                    scale=head_dim**-0.5,
                    output_final_state=False,
                    inplace_final_state=True,
                    state_v_first=True,
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    safe_gate=lower_bound is not None,
                    lower_bound=lower_bound if lower_bound is not None else -5.0,
                )
                outs.append(out)
                write = (history + step + 1).remainder(ring)
                _store_ring(recurrent_state, state_ids, write, padded[1:].to(recurrent_state.dtype))
            return torch.stack(outs, dim=2).reshape(orig)

        if ids is None:
            initial, ring, read_slots = self._select_state(recurrent_state, state_ids, metadata)
        else:
            initial = flat.new_empty((src.numel(), *flat.shape[1:]))
            copy_state_rows(flat, initial, src_ids=src)

        if getattr(metadata, 'has_initial_state', None) is not None:
            initial = initial.clone()
            initial[~metadata.has_initial_state.to(torch.bool)] = 0

        # Share host offsets across all KDA layers in this prefill step.
        cu_host = getattr(metadata, 'kda_cu_seqlens', None)
        if cu_host is None:
            offsets = getattr(metadata, 'cu_seqlens_q_cpu', None)
            cu_host = (cu if offsets is None else offsets).tolist()
            metadata.kda_cu_seqlens = cu_host
        output, final_state, *_ = self.chunk_kda_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            gate.contiguous(),
            beta.float().sigmoid().contiguous(),
            head_dim**-0.5,
            chunk_size=64,
            layout='BSND',
            initial_state=initial.float().contiguous(),
            output_final_state=True,
            cu_seqlens=cu_host,
            chunk_indices=None,
            safe_gate=lower_bound is not None,
            lower_bound=lower_bound if lower_bound is not None else -5.0,
            use_gate_in_kernel=True,
            A_log=a_log.reshape(-1).contiguous(),
            dt_bias=dt_bias.contiguous(),
            state_v_first=True,
            use_qk_l2norm_in_kernel=True,
        )
        if ids is None:
            self._write_state(recurrent_state, state_ids, final_state, metadata, ring, read_slots, prefill=True)
        else:
            copy_state_rows(final_state.contiguous(), flat, dst_ids=dst)
        return output
