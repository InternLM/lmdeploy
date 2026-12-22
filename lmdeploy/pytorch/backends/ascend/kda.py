# Copyright (c) OpenMMLab. All rights reserved.
import os
from typing import Any

import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.kda import KdaImpl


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
    return table, rows + history.remainder(ring), table[:, 0].contiguous()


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
            if envs.ascend_kda_window and recurrent_state.device.type == 'npu':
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
        state_ids = state_ids.to(torch.int64).clamp_min(0)
        final_state = final_state.to(recurrent_state.dtype)
        if ring is None:
            recurrent_state.index_copy_(0, state_ids, final_state)
            return
        offsets = getattr(metadata, 'spec_state_offsets', None)
        history = getattr(metadata, 'cache_seqlens', None)
        if offsets is not None:
            write_slots = offsets[1].to(torch.int64)
        elif history is not None:
            write_slots = history.to(torch.int64) + (0 if prefill else 1)
        else:
            write_slots = read_slots if read_slots is not None else torch.zeros_like(state_ids)
        write_slots = write_slots.remainder(ring)
        if envs.ascend_kda_window and recurrent_state.device.type == 'npu' and final_state.is_contiguous():
            flat, stride = _flat_state(recurrent_state)
            if flat is not None:
                from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

                copy_state_rows(final_state, flat, dst_ids=state_ids * stride + write_slots)
                return
        recurrent_state[state_ids, write_slots] = final_state

    def _ascendc_conv_mtp(self, mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias,
                          a_log, dt_bias, conv_state, recurrent_state, metadata,
                          num_heads, head_dim, lower_bound):
        if (not metadata.is_multi_token_decoding or mixed_qkv.device.type != 'npu'
                or getattr(recurrent_state, 'ndim', None) != 5 or num_heads not in (8, 16, 32) or head_dim != 128
                or lower_bound != -5.0 or conv_bias is not None
                or not isinstance(recurrent_state, torch.Tensor)
                or recurrent_state.dtype != torch.float32
                or not isinstance(conv_state, torch.Tensor) or conv_state.ndim != 3
                or conv_state.dtype != torch.bfloat16
                or mixed_qkv.ndim != 3 or mixed_qkv.shape[0] != 1
                or mixed_qkv.dtype != torch.bfloat16
                or raw_gate.dtype != torch.bfloat16 or raw_beta.dtype != torch.bfloat16
                or a_log.dtype != torch.float32 or dt_bias.dtype != torch.float32
                or not all(t.is_contiguous() for t in (mixed_qkv, raw_gate, raw_beta,
                                                        a_log, dt_bias))):
            return None

        history = metadata.cache_seqlens
        live = getattr(metadata, 'kda_live_lengths', None)
        cu = metadata.cu_seqlens
        ids = metadata.conv_state_indices
        if any(t is None or t.dtype != torch.int32 or not t.is_contiguous()
               for t in (history, live, cu, ids)):
            return None

        flat, row_stride = _flat_state(recurrent_state)
        requests = metadata.state_ids.numel()
        tokens = mixed_qkv.size(1)
        channels = num_heads * head_dim
        if (flat is None or flat.shape[1:] != (num_heads, head_dim, head_dim)
                or flat.stride()[1:] != (head_dim * head_dim, head_dim, 1)
                or not requests or not tokens or tokens % requests
                or mixed_qkv.size(-1) != 3 * channels
                or raw_gate.numel() != tokens * channels or raw_beta.numel() != tokens * num_heads
                or a_log.numel() != num_heads or dt_bias.numel() != channels
                or cu.shape != (requests + 1,)
                or any(t.shape != (requests,) for t in (history, live, ids))):
            return None

        steps = tokens // requests
        ring = recurrent_state.size(1)
        conv_stride, token_stride, channel_stride = conv_state.stride()
        if (not 1 <= steps <= 4 or steps > ring or conv_state.size(1) < steps + 3
                or conv_state.size(2) != 3 * channels or channel_stride != 1
                or token_stride < 3 * channels or conv_stride < conv_state.size(1) * token_stride
                or token_stride % 16 or conv_stride % 16 or conv_stride > 2**31 - 1
                or conv_weight.dtype not in (torch.bfloat16, torch.float32)
                or conv_weight.size(-1) != 4 or conv_weight.numel() != 3 * channels * 4):
            return None

        slots = getattr(metadata, 'kda_window_slots', None)
        key = (row_stride, ring, steps)
        if slots is None or slots[0] != key:
            table = _window_slots(metadata.state_ids.long(), history, row_stride, ring, steps)
            slots = metadata.kda_window_slots = (key, table)
        writes, reads, _ = slots[1]
        if (writes.shape != (requests, steps) or reads.shape != (requests,)
                or writes.dtype != torch.int64 or reads.dtype != torch.int64
                or not writes.is_contiguous() or not reads.is_contiguous()):
            return None

        from lmdeploy.pytorch.kernels.ascend.ascendc.mega_kda import recurrent_decode

        weights = self.conv._weight_2d(conv_weight).t().contiguous()
        try:
            result = recurrent_decode(
                mixed_qkv, raw_gate.view(1, tokens, num_heads, head_dim),
                raw_beta.view(1, tokens, num_heads), a_log.view(num_heads), dt_bias.view(num_heads, head_dim),
                cu, reads, writes, flat, lower_bound, tile_v=128, live_lengths=live,
                conv=(weights, conv_state, ids, history))
        except (OSError, AttributeError, ValueError):
            # Library load, symbol and layout checks all precede launch.
            return None
        return result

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
        if os.getenv('LMDEPLOY_ASCEND_MEGA_KDA') == '1':
            result = self._ascendc_conv_mtp(
                mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias,
                a_log, dt_bias, conv_state, recurrent_state, metadata,
                num_heads, head_dim, lower_bound)
            if result is not None:
                return result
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
        if metadata.is_decoding and recurrent_state.dim() == 4:
            pool, indices = recurrent_state, metadata.conv_state_indices
        elif decode and recurrent_state.dim() == 5 and envs.ascend_kda_window and recurrent_state.device.type == 'npu':
            # The AscendC recurrent op supports a table of output slots, one
            # column per draft position. Stage the history one slot ahead to
            # preserve the accepted prefix through speculative verification.
            steps = q.size(1) // state_ids.numel()
            ring = recurrent_state.size(1)
            flat, stride = _flat_state(recurrent_state)
            if flat is not None and 1 < steps <= ring and steps * state_ids.numel() == q.size(1):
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
            ids = state_ids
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
            history = metadata.cache_seqlens.to(torch.int64)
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
                recurrent_state[ids, write] = padded[1:].to(recurrent_state.dtype)
            return torch.stack(outs, dim=2).reshape(orig)

        initial, ring, read_slots = self._select_state(recurrent_state, state_ids, metadata)

        if getattr(metadata, 'has_initial_state', None) is not None:
            initial = initial.clone()
            initial[~metadata.has_initial_state.to(torch.bool)] = 0

        # The AscendC chunk wrapper accepts host sequence offsets.
        cu_host = cu.to(device='cpu', dtype=torch.int32).tolist()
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
        self._write_state(recurrent_state, state_ids, final_state, metadata, ring, read_slots, prefill=True)
        return output
