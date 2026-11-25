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
        decay = -weights.a_log.float().exp() * F.softplus(alpha.float() + weights.dt_bias)
        return query, key, value, decay.unsqueeze(0), beta.sigmoid().unsqueeze(0)

    def _finish(self, core, z, weights, *, decode=False):
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        if decode:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import gated_rms_norm
            hidden = gated_rms_norm(core, z, weights.output_norm, self.spec.norm_eps)
        else:
            from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
            norm = zero_centered_rms_norm(core, weights.output_norm, self.spec.norm_eps)
            hidden = (norm.float() * F.silu(z.reshape_as(core).float())).to(core.dtype)
        out_linear = F.linear if len(hidden) >= 128 else packed_linear
        return out_linear(hidden.flatten(-2), weights.output)

    def _decode(self, q, k, v, weights, cache, slots):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import conv_update
        from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
        from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule

        # Z and the two gates use the routed Q input and occupy adjacent weight rows.
        q_weight, k_weight, v_weight, gate_weight = weights.projection.split(
            (*self.split_sizes[:3], sum(self.split_sizes[3:])), dim=0)
        query = F.linear(q, q_weight)
        key = F.linear(k, k_weight)
        value = F.linear(v, v_weight)
        z, beta, alpha = F.linear(q, gate_weight).split(self.split_sizes[3:], dim=-1)
        convolved, _ = conv_update(query.unsqueeze(1), cache.conv_state, weights.convolution, slots,
                                   key=key, value=value)
        query, key, value = convolved.split((self.key_width, self.key_width, self.value_width), dim=-1)
        spec = self.spec
        query = query.reshape(1, -1, spec.num_key_heads, spec.key_head_dim)
        key = key.reshape_as(query)
        value = value.reshape(1, -1, spec.num_value_heads, spec.value_head_dim)
        query, key, beta, decay = gated_delta_preprocess(
            query, key, beta.unsqueeze(0), alpha.unsqueeze(0), weights.dt_bias, -weights.a_log.float().exp(),
            spec.num_value_heads // spec.num_key_heads, apply_qk_l2norm=False)
        values = query, key, value, decay, beta
        # Keep the singleton time stride independent of batch size in the JIT signature.
        query, key, value, decay, beta = (tensor.squeeze(0).unsqueeze(1) for tensor in values)
        core, _ = fused_recurrent_gated_delta_rule(
            query, key, value, decay, beta, initial_state=cache.recurrent_state,
            state_indices=slots, output_state_indices=slots[:, None], output_final_state=True,
            transpose_state_layout=True, use_qk_l2norm_in_kernel=True)
        return self._finish(core[:, 0], z, weights, decode=True)

    @torch.inference_mode()
    def forward(self, q, k, v, weights, cache, plan, workspace):
        from fla.modules.conv.triton.ops import causal_conv1d_fwd

        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule, conv_update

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
        if plan.decode_only:
            return self._decode(q, k, v, weights, cache, slots)
        query, key, value, z, beta, alpha = self._project(q, k, v, weights)
        raw = w.raw[:count]
        torch.cat((query, key, value), dim=-1, out=raw)
        conv_state = w.conv_state[:n]
        torch.index_select(cache.conv_state, 0, slots, out=conv_state)
        convolved = w.convolved[:count]
        for group in plan.convolutions:
            selected = raw.index_select(0, group.rows)
            previous = None if group.kind == 'initial' else conv_state.index_select(0, group.members)
            if group.kind == 'decode':
                result, final = conv_update(selected.unsqueeze(1), previous, weights.convolution)
            else:
                result, final = causal_conv1d_fwd(
                    selected.unsqueeze(0), weights.convolution, None, None, initial_state=previous,
                    output_final_state=True, activation='silu', cu_seqlens=group.cu_seqlens,
                    cu_seqlens_cpu=group.cu_seqlens_cpu)
            convolved.index_copy_(0, group.rows, result.reshape(-1, raw.shape[-1]))
            conv_state.index_copy_(0, group.members, final)
        values = self._prepare(convolved, beta, alpha, weights)
        initial = w.initial_state[:n]
        # Chunk prefill consumes FP32 [K, V]. Decode keeps each request in BF16 [V, K].
        initial.copy_(cache.recurrent_state.index_select(0, slots).transpose(-1, -2))
        initial.index_fill_(0, plan.initial, 0)
        core, final = chunk_delta_rule(*(x.contiguous() for x in values), initial, plan.cu_seqlens,
                                      plan.cu_seqlens_cpu)
        result = self._finish(core[0], z, weights)
        cache.conv_state.index_copy_(0, slots, conv_state)
        cache.recurrent_state.index_copy_(0, slots, final.transpose(-1, -2).to(cache.recurrent_state.dtype))
        return result
