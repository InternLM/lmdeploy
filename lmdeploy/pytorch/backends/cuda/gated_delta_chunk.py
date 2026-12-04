# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from the vLLM NCP batched GDN execution, Copyright contributors to the vLLM project.
"""Packed GDN append using framework slots and one model-owned workspace."""
import torch
from torch.nn import functional as F

from ..gated_delta_chunk import GatedDeltaChunkImpl


class CudaGatedDeltaChunkImpl(GatedDeltaChunkImpl):
    def __init__(self, spec):
        self.spec = spec
        self.key_width = spec.num_key_heads * spec.key_head_dim
        self.value_width = spec.num_value_heads * spec.value_head_dim
        self.split_sizes = (self.key_width, self.key_width, self.value_width, self.value_width,
                            spec.num_value_heads, spec.num_value_heads)

    def _use_recurrent_append(self, plan):
        # Measured per clock on Hopper. Keep cold rows on chunk arithmetic,
        # including when they share a batch with a resumed request.
        return (plan.max_warm_append is not None and plan.max_warm_append <= 256 and plan.num_tokens <= 512
                and torch.cuda.get_device_capability(plan.state_ids.device) == (9, 0))

    def _project(self, q, k, v, weights):
        # Z and both gates use the routed Q stream.
        projections = weights.projection.split(self.split_sizes, dim=0)
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        value_linear = F.linear if len(q) >= 128 else packed_linear
        projected = [value_linear(x, w) for x, w in zip((q, k, v, q), projections[:4])]
        gate_linear = F.linear if self.spec.clock == 'concept' else packed_linear
        return [*projected, gate_linear(q, projections[4]), gate_linear(q, projections[5])]

    def _prepare(self, convolved, beta, alpha, weights):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import unit_l2
        spec = self.spec
        qk, value = convolved.split((2 * self.key_width, self.value_width), dim=-1)
        qk = unit_l2(qk.reshape(1, -1, 2 * spec.num_key_heads, spec.key_head_dim))
        query, key = qk.split(spec.num_key_heads, dim=2)
        repeats = spec.num_value_heads // spec.num_key_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
        value = value.reshape(1, -1, spec.num_value_heads, spec.value_head_dim)
        neg_exp_a = weights.neg_exp_a_log if weights.neg_exp_a_log is not None else -weights.a_log.float().exp()
        decay = neg_exp_a * F.softplus(alpha.float() + weights.dt_bias)
        return query, key, value, decay.unsqueeze(0), beta.sigmoid().unsqueeze(0)

    def _cold_prepare(self, raw, beta, alpha, weights, state, row_ids, cu, cold_slots):
        from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import conv_prepare
        q, k, v, beta, g = conv_prepare(
            raw[None], weights.convolution, state.conv_state, row_ids, cu, cold_slots,
            beta[None], alpha[None], weights.dt_bias,
            weights.neg_exp_a_log if weights.neg_exp_a_log is not None else -weights.a_log.float().exp(),
            head_dim=self.spec.key_head_dim, ratio=self.spec.num_value_heads // self.spec.num_key_heads,
            expand_qk=True)
        return q, k, v, g, beta

    def _finish(self, core, z, weights, *, decode=False):
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        if decode:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import gated_rms_norm
            hidden = gated_rms_norm(core, z, weights.output_norm, self.spec.norm_eps)
        else:
            from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
            norm = zero_centered_rms_norm(core, weights.output_norm, self.spec.norm_eps)
            hidden = (norm.float() * F.silu(z.reshape_as(core).float())).to(core.dtype)
        rows = len(hidden)
        flat = hidden.flatten(-2)
        use_hopper_bmm = (flat.is_cuda and flat.dtype == torch.bfloat16
                          and weights.output.dtype == flat.dtype
                          and weights.output.device == flat.device
                          and torch.cuda.get_device_capability(flat.device) == (9, 0))
        if rows >= 128 or (weights.output.shape == (4096, 4096)
                           and (rows == 64 or (rows > 64 and not use_hopper_bmm))):
            return F.linear(flat, weights.output)
        tile_n = 32 if decode and rows <= 48 else None
        return packed_linear(flat, weights.output, tile_n=tile_n)

    def _decode(self, q, k, v, weights, cache, slots):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import conv_update
        from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
        from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule

        # Z and the two gates use the routed Q input and occupy adjacent weight rows.
        if ((0 < len(q) <= 32 or (32 < len(q) <= 64 and torch.cuda.is_current_stream_capturing()))
                and self.split_sizes == (2048, 2048, 4096, 4096, 32, 32)
                and weights.projection.shape == (12352, 4096) and weights.projection.is_contiguous()
                and q.dtype == k.dtype == v.dtype == weights.projection.dtype == torch.bfloat16
                and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
                and torch.cuda.get_device_capability(q.device) == (9, 0)):
            from lmdeploy.pytorch.kernels.cuda.gdn_projection import grouped_gdn_projection
            query, key, value, gates = grouped_gdn_projection(q, k, v, weights.projection)
        else:
            q_weight, k_weight, v_weight, gate_weight = weights.projection.split(
                (*self.split_sizes[:3], sum(self.split_sizes[3:])), dim=0)
            query = F.linear(q, q_weight)
            key = F.linear(k, k_weight)
            value = F.linear(v, v_weight)
            gates = F.linear(q, gate_weight)
        z, beta, alpha = gates.split(self.split_sizes[3:], dim=-1)
        convolved, _ = conv_update(query.unsqueeze(1), cache.conv_state, weights.convolution, slots,
                                   key=key, value=value)
        query, key, value = convolved.split((self.key_width, self.key_width, self.value_width), dim=-1)
        spec = self.spec
        query = query.reshape(1, -1, spec.num_key_heads, spec.key_head_dim)
        key = key.reshape_as(query)
        value = value.reshape(1, -1, spec.num_value_heads, spec.value_head_dim)
        query, key, beta, decay = gated_delta_preprocess(
            query, key, beta.unsqueeze(0), alpha.unsqueeze(0), weights.dt_bias,
            weights.neg_exp_a_log if weights.neg_exp_a_log is not None else -weights.a_log.float().exp(),
            spec.num_value_heads // spec.num_key_heads, apply_qk_l2norm=False)
        values = query, key, value, decay, beta
        # Keep the singleton time stride independent of batch size in the JIT signature.
        query, key, value, decay, beta = (tensor.squeeze(0).unsqueeze(1) for tensor in values)
        core, _ = fused_recurrent_gated_delta_rule(
            query, key, value, decay, beta, initial_state=cache.recurrent_state,
            state_indices=slots, output_state_indices=slots[:, None], output_final_state=True,
            transpose_state_layout=True, use_qk_l2norm_in_kernel=True)
        return self._finish(core[:, 0], z, weights, decode=True)

    def forward_cold(self, q, k, v, weights, cache, binding):
        """Compute pure-cold output and publish the two states to bound
        slots."""

        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule

        query, key, value, z, beta, alpha = self._project(q, k, v, weights)
        raw = torch.cat((query, key, value), dim=-1)
        values = self._cold_prepare(raw, beta, alpha, weights, cache, binding.conv_rows, binding.cu, binding.cold_slots)
        core, final = chunk_delta_rule(*(x.contiguous() for x in values), None, binding.cu, None,
                                      binding.chunks, binding.offsets)
        if binding.packed:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import store_packed_cold_states
            store_packed_cold_states(raw, final, binding.cu, binding.slots, cache.conv_state, cache.recurrent_state)
        else:
            history_len = cache.conv_state.size(-1)
            requests = len(binding.slots)
            if binding.padding_chunks is None and requests == 1 and len(q) >= history_len:
                tail = raw[-history_len:].T.unsqueeze(0)
            else:
                live_cu = binding.cu[:requests + 1]
                indices = live_cu[1:, None] + torch.arange(-history_len, 0, device=q.device)
                tail = raw.index_select(0, indices.clamp_min(0).flatten()).reshape(-1, history_len, raw.size(1))
                tail = torch.where((indices >= live_cu[:-1, None]).unsqueeze(-1), tail, 0.).transpose(1, 2)
            cache.conv_state.index_copy_(0, binding.slots, tail)
            recurrent = final[:requests].transpose(-1, -2).to(cache.recurrent_state.dtype)
            cache.recurrent_state.index_copy_(0, binding.slots, recurrent)
        binding.output.copy_(self._finish(core[0], z, weights))

    @torch.inference_mode()
    def forward(self, q, k, v, weights, cache, plan, workspace):
        from fla.modules.conv.triton.ops import causal_conv1d_fwd, causal_conv1d_update_states

        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule, conv_append, conv_update

        from ..gated_delta_chunk import GatedDeltaDecodeMetadata
        if isinstance(plan, GatedDeltaDecodeMetadata):
            return self._decode(q, k, v, weights, cache, plan.slots)
        w, spec = workspace, self.spec
        slots = plan.state_ids
        n, count = len(plan.starts), plan.num_tokens
        if (q.ndim != 2 or q.shape != k.shape or q.shape != v.shape or len(q) != count
                or count > w.max_rows or n > w.max_requests
                or q.device != slots.device or q.device != w.raw.device
                or q.dtype != torch.bfloat16 or q.dtype != k.dtype or q.dtype != v.dtype
                or q.shape[-1] != weights.projection.shape[-1]):
            raise ValueError('GDN rows, devices or projection dimensions violate the workspace contract.')
        if plan.state_ids_cpu and max(plan.state_ids_cpu) >= cache.conv_state.shape[0]:
            raise ValueError('GDN state ID exceeds the framework slot allocation.')
        if not count:
            return q.new_empty((0, weights.output.shape[0]))
        if spec.conv_kernel_size != 4 or spec.key_head_dim != 128 or spec.value_head_dim != 128:
            raise ValueError('Chunk GDN currently supports four-tap convolution and 128-wide key/value heads.')
        checkpoint = plan.checkpoint
        if (checkpoint is not None and
                checkpoint.max_slot >= min(cache.conv_state.size(0), cache.recurrent_state.size(0))):
            raise ValueError('GDN checkpoint exceeds the framework state allocation.')
        if plan.decode_only:
            result = self._decode(q, k, v, weights, cache, slots)
            if checkpoint is not None:
                checkpoint.copy_final(cache)
            return result
        query, key, value, z, beta, alpha = self._project(q, k, v, weights)
        raw = w.raw[:count]
        torch.cat((query, key, value), dim=-1, out=raw)
        if checkpoint is not None:
            for start, length, src, dst in checkpoint.short_conv_spans:
                history = cache.conv_state[dst, :, :-length]
                if src:
                    history.copy_(cache.conv_state[src, :, length:])
                else:
                    history.zero_()
                cache.conv_state[dst, :, -length:].copy_(raw[start:start + length].T)
        convolved = w.convolved[:count]
        prepared = None
        for group in plan.convolutions:
            if group.kind == 'initial' and group.rows is None:
                row_ids, cold_slots = plan.cold_conv_rows
                prepared = self._cold_prepare(raw, beta, alpha, weights, cache, row_ids, plan.cu_seqlens, cold_slots)
                final = causal_conv1d_update_states(raw, cache.conv_state.size(-1), cu_seqlens=group.cu_seqlens)
                cache.conv_state.index_copy_(0, group.slots, final)
                break
            selected = raw if group.rows is None else raw.index_select(0, group.rows)
            if group.kind == 'decode':
                result, _ = conv_update(selected.unsqueeze(1), cache.conv_state, weights.convolution, group.slots)
            elif group.kind == 'append':
                result = conv_append(selected, cache.conv_state, weights.convolution, group)
            else:
                result, _ = causal_conv1d_fwd(selected.unsqueeze(0), weights.convolution, None, None,
                                              activation='silu', cu_seqlens=group.cu_seqlens,
                                              cu_seqlens_cpu=group.cu_seqlens_cpu)
                final = causal_conv1d_update_states(selected, cache.conv_state.size(-1), cu_seqlens=group.cu_seqlens)
                cache.conv_state.index_copy_(0, group.slots, final)
            if group.rows is None:
                convolved = result.reshape_as(raw)
            else:
                convolved.index_copy_(0, group.rows, result.reshape(-1, raw.shape[-1]))
        if self._use_recurrent_append(plan):
            from lmdeploy.pytorch.kernels.cuda.gated_delta_append import recurrent_append
            core = recurrent_append(convolved, alpha, beta, weights.a_log, weights.dt_bias, cache.recurrent_state,
                                    plan, self.spec)
        else:
            values = prepared if prepared is not None else self._prepare(convolved, beta, alpha, weights)
            values = tuple(x.contiguous() for x in values)
            if plan.input_slots is None:
                core, final = chunk_delta_rule(*values, None, plan.cu_seqlens, plan.cu_seqlens_cpu,
                                              chunk_indices=plan.chunk_indices)
                cache.recurrent_state.index_copy_(0, slots, final.transpose(-1, -2).to(cache.recurrent_state.dtype))
            else:
                core, _ = chunk_delta_rule(
                    *values, None, plan.cu_seqlens, plan.cu_seqlens_cpu, plan.chunk_indices, plan.chunk_offsets,
                    state_pool=cache.recurrent_state.transpose(-1, -2),
                    input_slots=plan.input_slots, output_slots=slots,
                    checkpoint_ids=checkpoint.ids if checkpoint is not None else None,
                    checkpoint_offsets=checkpoint.offsets if checkpoint is not None else None,
                    partial_checkpoint=checkpoint is not None and checkpoint.partial_chunk)
            core = core[0]
        if checkpoint is not None:
            checkpoint.copy_final(cache)
            for end, dest in checkpoint.conv_spans:
                cache.conv_state[dest].copy_(raw[end - cache.conv_state.size(-1):end].T)
        return self._finish(core, z, weights)
