# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-PyTorch reference implementations for Gated DeltaNet metadata, causal
conv1d, and recurrence."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from ..causal_conv1d import CausalConv1dImpl
from ..gated_delta_rule import (
    GatedDeltaMeta,
    GatedDeltaMetaImpl,
    GatedDeltaReplayState,
    GatedDeltaRuleImpl,
)


def _apply_conv_activation(x: torch.Tensor, activation: str | None) -> torch.Tensor:
    if activation in ('silu', 'swish'):
        return F.silu(x)
    if activation in (None, '', 'none', 'identity'):
        return x
    raise ValueError(f'Unsupported causal conv1d activation: {activation}')


class DefaultCompactGatedDeltaMeta(GatedDeltaMeta):
    """Backend-neutral compact indexed gated-delta metadata."""

    def __init__(
        self,
        num_tokens: int,
        is_decoding: bool,
        ssm_state_meta: SSMStateMetadata,
        ssm_prefill_meta: SSMPrefillMetadata | None,
    ) -> None:
        self.is_decoding = is_decoding
        self.ssm_state_meta = ssm_state_meta
        self.ssm_prefill_meta = ssm_prefill_meta
        self.is_init_token = None
        batch, width = ssm_state_meta.output_state_ids.shape
        if is_decoding:
            if num_tokens != batch * width or ssm_prefill_meta is not None:
                raise ValueError('Compact decode requires one destination per input token and no prefill plan.')
        else:
            if (width != 1 or ssm_prefill_meta is None or ssm_prefill_meta.cu_seqlens.numel() != batch + 1
                    or ssm_prefill_meta.seq_idx.numel() != num_tokens
                    or ssm_prefill_meta.cu_seqlens.device != ssm_state_meta.input_state_ids.device):
                raise ValueError('Compact prefill requires matching packed metadata and one final destination.')
            self.is_init_token = ssm_prefill_meta.is_init_token


class DefaultGatedDeltaMetaImpl(GatedDeltaMetaImpl):
    """Pure-PyTorch metadata builder for standard and indexed gated-delta
    ops."""

    def __init__(self, indexed_state: bool = False, use_kda: bool = False) -> None:
        self.indexed_state = indexed_state
        self.use_kda = use_kda

    def forward(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        if self.indexed_state:
            context = get_step_ctx_manager().current_context()
            if getattr(context, 'ssm_state_meta', None) is not None:
                return DefaultCompactGatedDeltaMeta(
                    num_tokens,
                    attn_metadata.is_decoding,
                    context.ssm_state_meta,
                    context.ssm_prefill_meta,
                )
        return GatedDeltaMeta(num_tokens, conv_kernel_size, state_ids, attn_metadata)


class DefaultCausalConv1dImpl(CausalConv1dImpl):
    """Pure-PyTorch reference depthwise causal conv1d implementation."""

    def __init__(self, indexed_state: bool = False):
        self.indexed_state = indexed_state

    @staticmethod
    def _squeeze_weight(weight: torch.Tensor) -> torch.Tensor:
        if weight.ndim == 3:
            if weight.size(1) != 1:
                raise ValueError('Depthwise convolution weight must have shape [C, 1, K].')
            return weight[:, 0]
        return weight

    def conv1d_fn(self,
                  x: torch.Tensor,
                  weight: torch.Tensor,
                  bias: torch.Tensor | None = None,
                  seq_idx: torch.Tensor | None = None,
                  initial_states: torch.Tensor | None = None,
                  return_final_states: bool = False,
                  activation: str | None = None):
        """Run causal depthwise conv1d on ``[B, C, L]`` inputs in FP32."""
        w = self._squeeze_weight(weight)
        channels, kernel_size = w.shape
        hist_len = kernel_size - 1
        w_f32 = w.float().unsqueeze(1)
        b_f32 = None if bias is None else bias.float()

        if x.ndim != 3:
            raise ValueError(f'Expected 3D input [B, C, L], got shape {tuple(x.shape)}.')
        bsz, _, length = x.shape
        out = x.new_empty(x.shape)
        final_states = None

        if seq_idx is not None and bsz == 1:
            seq_idx_1d = seq_idx.reshape(-1)
            unique_seqs = torch.unique_consecutive(seq_idx_1d)
            finals = [] if return_final_states else None
            pos = 0
            for seq_val in unique_seqs.tolist():
                end = pos
                while end < length and int(seq_idx_1d[end].item()) == seq_val:
                    end += 1
                seg = x[0, :, pos:end]
                if initial_states is not None and seq_val < initial_states.size(0):
                    init = initial_states[seq_val]
                    if init.size(-1) > hist_len:
                        init = init[:, -hist_len:]
                else:
                    init = x.new_zeros((channels, hist_len))
                padded = torch.cat((init, seg), dim=1)
                y = F.conv1d(padded.float().unsqueeze(0), w_f32, b_f32, groups=channels)[0]
                out[0, :, pos:end] = _apply_conv_activation(y, activation).to(x.dtype)
                if finals is not None:
                    finals.append(padded[:, -hist_len:])
                pos = end
            if finals is not None:
                final_states = torch.stack(finals, dim=0)
        else:
            finals = [] if return_final_states else None
            for b in range(bsz):
                seg = x[b]
                if initial_states is not None:
                    init = initial_states[b]
                    if init.size(-1) > hist_len:
                        init = init[:, -hist_len:]
                else:
                    init = x.new_zeros((channels, hist_len))
                padded = torch.cat((init, seg), dim=1)
                y = F.conv1d(padded.float().unsqueeze(0), w_f32, b_f32, groups=channels)[0]
                out[b] = _apply_conv_activation(y, activation).to(x.dtype)
                if finals is not None:
                    finals.append(padded[:, -hist_len:])
            if finals is not None:
                final_states = torch.stack(finals, dim=0)

        if return_final_states:
            return out, final_states
        return out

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
        """Run decode conv1d update on ``[B, C]`` or ``[B, C, L]`` inputs."""
        del cache_seqlens
        w = self._squeeze_weight(weight)
        _, kernel_size = w.shape
        w_f32 = w.float()
        b_f32 = None if bias is None else bias.float()

        squeeze_l = x.ndim == 2
        x_3d = x.unsqueeze(-1) if squeeze_l else x
        bsz, channels, q_len = x_3d.shape
        out = x_3d.new_empty(x_3d.shape)
        state_width = conv_state.size(-1)
        hist_len = kernel_size - 1
        units = conv_state.size(0)

        for b in range(bsz):
            idx = b if conv_state_indices is None else int(conv_state_indices[b].item())
            if idx < 0 or idx >= units:
                out[b].zero_()
                continue
            hist = conv_state[idx, :, -hist_len:].clone() if hist_len > 0 else x_3d.new_empty((channels, 0))
            for step in range(q_len):
                cur = x_3d[b, :, step:step + 1]
                window = torch.cat((hist, cur), dim=-1)
                y = (window.float() * w_f32).sum(dim=-1)
                if b_f32 is not None:
                    y = y + b_f32
                out[b, :, step] = _apply_conv_activation(y, activation).to(x.dtype)
                hist = window[:, 1:] if hist_len > 0 else hist
                if state_width >= kernel_size:
                    conv_state[idx, :, -kernel_size:].copy_(window.to(conv_state.dtype))
                else:
                    conv_state[idx, :, -hist_len:].copy_(hist.to(conv_state.dtype))

        return out.squeeze(-1) if squeeze_l else out

    def _forward_indexed(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor,
        meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        w = self._squeeze_weight(weight)
        channels, kernel_size = w.shape
        hist_len = kernel_size - 1
        w_f32 = w.float()
        b_f32 = None if bias is None else bias.float()
        ids = meta.ssm_state_meta
        units = conv_state.size(0)

        if meta.is_decoding:
            batch, width = ids.output_state_ids.shape
            x_bw = x[0].reshape(batch, width, channels)
            out = x_bw.new_empty(x_bw.shape)
            src_ids = ids.input_state_ids.tolist()
            dst_ids = ids.output_state_ids.tolist()
            # Snapshot input histories before writing destinations to handle aliasing cleanly.
            init_hists = [
                conv_state[src, :, -hist_len:].clone() if (0 < src < units) else x.new_zeros((channels, hist_len))
                for src in src_ids
            ]
            for b in range(batch):
                src = src_ids[b]
                if src < 0 or src >= units:
                    out[b].zero_()
                    continue
                hist = init_hists[b]
                for step in range(width):
                    cur = x_bw[b, step].unsqueeze(-1)
                    window = torch.cat((hist, cur), dim=-1)
                    y = (window.float() * w_f32).sum(dim=-1)
                    if b_f32 is not None:
                        y = y + b_f32
                    out[b, step] = _apply_conv_activation(y, activation).to(x.dtype)
                    hist = window[:, 1:]
                    dst = dst_ids[b][step]
                    if 0 < dst < units:
                        conv_state[dst, :, -hist_len:].copy_(hist.to(conv_state.dtype))
            return out.reshape(1, batch * width, channels)

        prefill = meta.ssm_prefill_meta
        cu_seqlens = prefill.cu_seqlens.tolist()
        src_ids = ids.input_state_ids.tolist()
        dst_ids = ids.output_state_ids[:, 0].tolist()
        ckpt_ids = None if prefill.checkpoint_ids is None else prefill.checkpoint_ids.tolist()
        ckpt_offsets = None if prefill.checkpoint_offsets is None else prefill.checkpoint_offsets.tolist()
        out = x.new_empty(x.shape)
        init_hists = [
            conv_state[src, :, -hist_len:].clone() if (0 < src < units) else x.new_zeros((channels, hist_len))
            for src in src_ids
        ]
        w_conv = w_f32.unsqueeze(1)
        for b in range(len(src_ids)):
            start, end = cu_seqlens[b], cu_seqlens[b + 1]
            seq_len = end - start
            if seq_len <= 0:
                continue
            src = src_ids[b]
            dst = dst_ids[b]
            if src < 0 or src >= units:
                out[0, start:end].zero_()
                continue
            seq_x = x[0, start:end].transpose(0, 1)
            padded = torch.cat((init_hists[b], seq_x), dim=1)
            y = F.conv1d(padded.float().unsqueeze(0), w_conv, b_f32, groups=channels)[0]
            out[0, start:end] = _apply_conv_activation(y, activation).to(x.dtype).transpose(0, 1)
            if 0 < dst < units:
                conv_state[dst, :, -hist_len:].copy_(padded[:, -hist_len:].to(conv_state.dtype))
            if ckpt_ids is not None and ckpt_offsets is not None:
                cid = ckpt_ids[b]
                coff = ckpt_offsets[b]
                if 0 < cid < units and cid != src and cid != dst and 0 < coff <= seq_len:
                    conv_state[cid, :, -hist_len:].copy_(padded[:, coff:coff + hist_len].to(conv_state.dtype))
        return out

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        activation: str,
    ) -> torch.Tensor:
        if isinstance(conv_state, GatedDeltaReplayState):
            raise NotImplementedError('DefaultCausalConv1dImpl does not support ReplaySSM state.')
        if getattr(gated_delta_meta, 'ssm_state_meta', None) is not None:
            return self._forward_indexed(x, weight, bias, conv_state, gated_delta_meta, activation)

        w = self._squeeze_weight(weight)
        if gated_delta_meta.is_decoding:
            batch_size = gated_delta_meta.conv_state_indices.size(0)
            q_seqlen = x.size(1) // batch_size
            x_in = x.squeeze(0)
            if q_seqlen != 1:
                x_in = x_in.unflatten(0, (batch_size, q_seqlen)).transpose(1, 2).contiguous()
            out = self.update_fn(
                x_in,
                conv_state,
                w,
                bias=bias,
                activation=activation,
                conv_state_indices=gated_delta_meta.conv_state_indices,
                cache_seqlens=gated_delta_meta.cache_seqlens,
            )
            if q_seqlen != 1:
                out = out.transpose(1, 2).flatten(0, 1)
            return out.unsqueeze(0)

        # Legacy prefill path
        state_ids = gated_delta_meta.state_ids
        hist_len = w.size(-1) - 1
        all_inits = conv_state[state_ids, :, -hist_len:].clone()
        if gated_delta_meta.is_init is not None:
            all_inits.masked_fill_(gated_delta_meta.is_init[:, None, None], 0.0)
        cu_seqlens = gated_delta_meta.cu_seqlens.tolist()
        out = x.new_empty(x.shape)
        w_f32 = w.float().unsqueeze(1)
        b_f32 = None if bias is None else bias.float()
        state_width = conv_state.size(-1)
        for b in range(state_ids.numel()):
            start, end = cu_seqlens[b], cu_seqlens[b + 1]
            seq_len = end - start
            if seq_len <= 0:
                continue
            seq_x = x[0, start:end].transpose(0, 1)
            padded = torch.cat((all_inits[b], seq_x), dim=1)
            y = F.conv1d(padded.float().unsqueeze(0), w_f32, b_f32, groups=w.size(0))[0]
            out[0, start:end] = _apply_conv_activation(y, activation).to(x.dtype).transpose(0, 1)
            tail = padded[:, -state_width:] if padded.size(1) >= state_width else F.pad(
                padded, (state_width - padded.size(1), 0))
            conv_state[int(state_ids[b].item())].copy_(tail.to(conv_state.dtype))
        return out


def _run_sequence_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: float | None,
    use_qk_l2norm_in_kernel: bool,
    checkpoint_step: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run FP32 gated-delta recurrence on one sequence ``[T, H, D]`` with state
    ``[H, V, K]``."""
    seq_len, num_heads, head_k = q.shape
    head_v = v.shape[-1]
    q_f32 = q.float()
    k_f32 = k.float()
    v_f32 = v.float()
    g_f32 = g.float()
    beta_f32 = beta.float()

    if use_qk_l2norm_in_kernel:
        q_f32 = q_f32 * torch.rsqrt(q_f32.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_f32 = k_f32 * torch.rsqrt(k_f32.square().sum(dim=-1, keepdim=True) + 1e-6)

    q_scale = (head_k ** -0.5) if scale is None else scale
    q_f32 = q_f32 * q_scale
    decay = torch.exp(g_f32)

    cur_state = state.float().clone()
    out = torch.empty((seq_len, num_heads, head_v), device=q.device, dtype=torch.float32)
    ckpt_state = None
    for t in range(seq_len):
        cur_state = cur_state * decay[t][:, None, None]
        kv_mem = torch.einsum('hvk,hk->hv', cur_state, k_f32[t])
        delta = (v_f32[t] - kv_mem) * beta_f32[t][:, None]
        cur_state = cur_state + delta[:, :, None] * k_f32[t][:, None, :]
        out[t] = torch.einsum('hvk,hk->hv', cur_state, q_f32[t])
        if checkpoint_step is not None and t + 1 == checkpoint_step:
            ckpt_state = cur_state.clone()
    return out.to(v.dtype), cur_state, ckpt_state


class DefaultGatedDeltaRuleImpl(GatedDeltaRuleImpl):
    """Pure-PyTorch reference implementation of Gated Delta Rule (CPU &
    CUDA)."""

    def __init__(self, indexed_state: bool = False):
        self.indexed_state = indexed_state
        self._conv_impl = DefaultCausalConv1dImpl(indexed_state=indexed_state)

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
        assert initial_state is not None
        assert g is not None and beta is not None
        if cu_seqlens is None:
            cu_seqlens = torch.tensor([0, q.size(1)], dtype=torch.int64, device=q.device)
        cu_list = cu_seqlens.tolist()
        batch = len(cu_list) - 1
        out = torch.empty_like(v)
        finals = []

        if spec_state_offsets is not None:
            read_offs, write_offs = spec_state_offsets
            inits = [initial_state[int(state_indices[b].item()), int(read_offs[b].item())].clone()
                     for b in range(batch)]
        else:
            inits = [initial_state[int(state_indices[b].item())].clone() for b in range(batch)]

        for b in range(batch):
            start, end = cu_list[b], cu_list[b + 1]
            state_b = inits[b]
            if not transpose_state_layout:
                state_b = state_b.transpose(-1, -2)
            if end > start:
                out_b, final_b, _ = _run_sequence_recurrence(
                    q[0, start:end],
                    k[0, start:end],
                    v[0, start:end],
                    g[0, start:end],
                    beta[0, start:end],
                    state_b,
                    scale=scale,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
                out[0, start:end] = out_b
            else:
                final_b = state_b.float()
            if not transpose_state_layout:
                final_b = final_b.transpose(-1, -2)
            finals.append(final_b.to(initial_state.dtype))

        last_state = torch.stack(finals, dim=0)
        if spec_state_offsets is not None:
            _, write_offs = spec_state_offsets
            for b in range(batch):
                initial_state[int(state_indices[b].item()), int(write_offs[b].item())].copy_(last_state[b])
        else:
            for b in range(batch):
                initial_state[int(state_indices[b].item())].copy_(last_state[b])
        if not output_final_state:
            last_state = None
        return out, last_state

    def fused_recurrent_gated_delta_rule(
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
        output_final_state: bool = False,
        cache_seqlens: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
    ):
        del cache_seqlens
        assert initial_state is not None
        assert g is not None and beta is not None
        batch, seq_len = q.shape[:2]
        out = torch.empty_like(v)
        units = initial_state.size(0)
        finals = []

        idx_list = list(range(batch)) if state_indices is None else state_indices.tolist()
        for b in range(batch):
            idx = idx_list[b]
            if idx < 0 or idx >= units:
                out[b].zero_()
                finals.append(torch.zeros_like(initial_state[0]))
                continue
            state_b = initial_state[idx].clone()
            if not transpose_state_layout:
                state_b = state_b.transpose(-1, -2)
            out_b, final_b, _ = _run_sequence_recurrence(
                q[b],
                k[b],
                v[b],
                g[b],
                beta[b],
                state_b,
                scale=scale,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            out[b] = out_b
            if not transpose_state_layout:
                final_b = final_b.transpose(-1, -2)
            final_cast = final_b.to(initial_state.dtype)
            initial_state[idx].copy_(final_cast)
            finals.append(final_cast)

        last_state = torch.stack(finals, dim=0) if output_final_state else None
        return out, last_state

    def _forward_indexed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor,
        meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        ids = meta.ssm_state_meta
        query, key, g, beta, _ = self.prepare_inputs(
            query,
            key,
            b,
            a,
            dt_bias,
            a_log_exp,
            kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_decoding=meta.is_decoding,
            init_token_mask=None,
        )
        units = recurrent_state.size(0)
        src_ids = ids.input_state_ids.tolist()

        if meta.is_decoding:
            batch, width = ids.output_state_ids.shape
            dst_ids = ids.output_state_ids.tolist()
            q_bw = query[0].unflatten(0, (batch, width))
            k_bw = key[0].unflatten(0, (batch, width))
            v_bw = value[0].unflatten(0, (batch, width))
            g_bw = g[0].unflatten(0, (batch, width))
            beta_bw = beta[0].unflatten(0, (batch, width))
            out = torch.empty_like(v_bw)
            inits = [
                recurrent_state[src].clone() if (0 < src < units) else torch.zeros_like(recurrent_state[0])
                for src in src_ids
            ]
            for row in range(batch):
                src = src_ids[row]
                if src < 0 or src >= units:
                    out[row].zero_()
                    continue
                cur_state = inits[row]
                for step in range(width):
                    out_step, cur_state, _ = _run_sequence_recurrence(
                        q_bw[row, step:step + 1],
                        k_bw[row, step:step + 1],
                        v_bw[row, step:step + 1],
                        g_bw[row, step:step + 1],
                        beta_bw[row, step:step + 1],
                        cur_state,
                        scale=None,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                    out[row, step] = out_step[0]
                    dst = dst_ids[row][step]
                    if 0 < dst < units:
                        recurrent_state[dst].copy_(cur_state.to(recurrent_state.dtype))
            return out.flatten(0, 1).unsqueeze(0)

        prefill = meta.ssm_prefill_meta
        cu_list = prefill.cu_seqlens.tolist()
        dst_ids = ids.output_state_ids[:, 0].tolist()
        ckpt_ids = None if prefill.checkpoint_ids is None else prefill.checkpoint_ids.tolist()
        ckpt_offsets = None if prefill.checkpoint_offsets is None else prefill.checkpoint_offsets.tolist()
        out = torch.empty_like(value)
        inits = [
            recurrent_state[src].clone() if (0 < src < units) else torch.zeros_like(recurrent_state[0])
            for src in src_ids
        ]
        for row in range(len(src_ids)):
            start, end = cu_list[row], cu_list[row + 1]
            seq_len = end - start
            if seq_len <= 0:
                continue
            src = src_ids[row]
            dst = dst_ids[row]
            if src < 0 or src >= units:
                out[0, start:end].zero_()
                continue
            ckpt_step = None
            cid = -1
            if ckpt_ids is not None and ckpt_offsets is not None:
                cid = ckpt_ids[row]
                coff = ckpt_offsets[row]
                if 0 < cid < units and cid != src and cid != dst and 0 < coff <= seq_len:
                    ckpt_step = coff
            out_row, final_state, ckpt_state = _run_sequence_recurrence(
                query[0, start:end],
                key[0, start:end],
                value[0, start:end],
                g[0, start:end],
                beta[0, start:end],
                inits[row],
                scale=None,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                checkpoint_step=ckpt_step,
            )
            out[0, start:end] = out_row
            if 0 < dst < units:
                recurrent_state[dst].copy_(final_state.to(recurrent_state.dtype))
            if ckpt_state is not None and 0 < cid < units:
                recurrent_state[cid].copy_(ckpt_state.to(recurrent_state.dtype))
        return out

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
        if isinstance(recurrent_state, GatedDeltaReplayState):
            raise NotImplementedError('DefaultGatedDeltaRuleImpl does not support ReplaySSM state.')
        if getattr(gated_delta_meta, 'ssm_state_meta', None) is not None:
            return self._forward_indexed(
                query, key, value, b, a, dt_bias, a_log_exp, recurrent_state,
                gated_delta_meta, kv_ratio, use_qk_l2norm_in_kernel,
            )
        return super().forward(
            query, key, value, b, a, dt_bias, a_log_exp, recurrent_state,
            gated_delta_meta, kv_ratio, use_qk_l2norm_in_kernel,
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
        """Pure-PyTorch reference path matching SM90 compact GDN semantics."""
        del conv_kernel_size, is_chunk
        if (isinstance(conv_state, GatedDeltaReplayState)
                or isinstance(recurrent_state, GatedDeltaReplayState)
                or hidden_states.ndim != 3 or hidden_states.shape[0] != 1):
            return None

        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim
        kv_ratio = num_v_heads // num_k_heads

        if in_proj_qkv_w is not None and in_proj_z_w is not None and in_proj_ba_w is not None:
            mixed_qkv = F.linear(hidden_states, in_proj_qkv_w)
            z = F.linear(hidden_states, in_proj_z_w).unflatten(-1, (-1, head_v_dim))
            b, a = F.linear(hidden_states, in_proj_ba_w).split((num_v_heads, num_v_heads), dim=-1)
        elif fallback_qkvzba_fn is not None:
            mixed_qkv, z, b, a = fallback_qkvzba_fn(hidden_states)
            if mixed_qkv.ndim == 2:
                mixed_qkv = mixed_qkv.unsqueeze(0)
            if b.ndim == 2:
                b = b.unsqueeze(0)
            if a.ndim == 2:
                a = a.unsqueeze(0)
            if z.ndim == 2:
                z = z.unsqueeze(0).unflatten(-1, (-1, head_v_dim))
            elif z.ndim == 3:
                z = z.unflatten(-1, (-1, head_v_dim))
        else:
            return None

        filtered = self._conv_impl.forward(
            mixed_qkv, conv_weight, conv_bias, conv_state, gated_delta_meta, activation=conv_activation)
        query, key, value = torch.split(filtered, (key_dim, key_dim, value_dim), dim=-1)
        query = query.unflatten(-1, (num_k_heads, head_k_dim))
        key = key.unflatten(-1, (num_k_heads, head_k_dim))
        value = value.unflatten(-1, (num_v_heads, head_v_dim))
        if a_log_exp is None:
            a_log_exp = -a_log.float().exp()
        core = self.forward(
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
            use_qk_l2norm_in_kernel=True,
        )
        return core, z
