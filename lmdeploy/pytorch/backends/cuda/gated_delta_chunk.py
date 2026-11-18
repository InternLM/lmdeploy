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

    def _project(self, q, k, v, weights, workspace, gate_rows):
        weights = weights.projection.split(self.split_sizes, dim=0)
        count = len(q)
        outputs = []
        # Four projection branches, never one Python iteration per request.
        for rows, weight in zip((q, k, v, q), weights[:4]):
            if count < 128:
                shaped = workspace.projection_input[:128]
                shaped[:count].copy_(rows)
            else:
                shaped = rows
            outputs.append(F.linear(shaped, weight)[:count])
        gate_outputs = [[], []]
        for rows in q.split(gate_rows):
            scratch = workspace.projection_input[:gate_rows]
            scratch[:len(rows)].copy_(rows)
            for parts, weight in zip(gate_outputs, weights[4:]):
                parts.append(F.linear(scratch, weight)[:len(rows)])
        outputs.extend(torch.cat(parts) if len(parts) > 1 else parts[0] for parts in gate_outputs)
        return outputs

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

    def _finish(self, core, z, weights):
        from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
        norm = zero_centered_rms_norm(core, weights.output_norm, self.spec.norm_eps)
        hidden = (norm.float() * F.silu(z.reshape_as(core).float())).to(core.dtype)
        return F.linear(hidden.flatten(-2), weights.output)

    @torch.inference_mode()
    def forward(self, q, k, v, weights, cache, plan, workspace, gate_rows):
        from fla.modules.conv.triton.ops import causal_conv1d_fwd

        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule, conv_update
        w, spec = workspace, self.spec
        slots = plan.state_ids
        n, count = len(plan.starts), plan.num_tokens
        if (q.ndim != 2 or q.shape != k.shape or q.shape != v.shape or len(q) != count
                or count > w.max_rows or n > w.max_requests or plan.replay_tokens > w.max_replay_rows
                or q.device != slots.device or q.device != w.raw.device
                or q.dtype != torch.bfloat16 or q.dtype != k.dtype or q.dtype != v.dtype
                or q.shape[-1] != weights.projection.shape[-1]
                or gate_rows not in (2048, 8192) or gate_rows > w.projection_input.shape[0]):
            raise ValueError('GDN rows, devices or numerical projection shapes violate the workspace contract.')
        if plan.state_ids_cpu and max(plan.state_ids_cpu) >= cache.conv_state.shape[0]:
            raise ValueError('GDN state ID exceeds the framework slot allocation.')
        if not count:
            return q.new_empty((0, weights.output.shape[0]))
        if spec.conv_kernel_size != 4 or spec.key_head_dim != 128 or spec.value_head_dim != 128:
            raise ValueError('Chunk GDN currently supports four-tap convolution and 128-wide key/value heads.')
        query, key, value, z, beta, alpha = self._project(q, k, v, weights, w, gate_rows)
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
        storages = (cache.tail_query, cache.tail_key, cache.tail_value, cache.tail_decay, cache.tail_beta)
        replay = w.replay(plan.replay_tokens)
        old_slots = slots.index_select(0, plan.old_members)
        for target, storage, new in zip(replay, storages, values):
            if plan.old_members.numel():
                target.index_copy_(0, plan.old_destinations, storage[old_slots, plan.old_positions])
            target.index_copy_(0, plan.new_destinations, new[0])
        boundary = w.boundary[:n]
        torch.index_select(cache.boundary_state, 0, slots, out=boundary)
        boundary.index_fill_(0, plan.initial, 0)
        output = w.core[:count]
        for group in plan.chunks:
            if group.kind == 'decode':
                inputs, initial = replay, boundary
            else:
                inputs = w.chunk(group.rows.numel())
                for src, dst in zip(replay, inputs):
                    torch.index_select(src, 0, group.rows, out=dst)
                initial = w.initial_state[:group.members.numel()]
                torch.index_select(boundary, 0, group.members, out=initial)
            core, final = chunk_delta_rule(
                *(x.unsqueeze(0) for x in inputs), initial,
                group.cu_seqlens, group.cu_seqlens_cpu)
            if group.kind == 'complete':
                boundary.index_copy_(0, group.members, final)
            elif group.kind == 'decode':
                boundary.index_copy_(0, plan.boundary_commit, final.index_select(0, plan.boundary_commit))
            output.index_copy_(0, group.output_destinations, core[0].index_select(0, group.output_rows))
        rows = max(128, count)
        core = w.core[:rows]
        padded_z = w.finish_z[:rows]
        padded_z[:count].copy_(z)
        core[count:].zero_()
        padded_z[count:].zero_()
        result = self._finish(core.unsqueeze(0), padded_z.unsqueeze(0), weights)[0, :count]
        # Publish after the complete layer calculation. Request progress comes
        # from host metadata; no device flags are read back to infer positions.
        cache.conv_state.index_copy_(0, slots, conv_state)
        commit_slots = slots.index_select(0, plan.boundary_commit)
        cache.boundary_state.index_copy_(0, commit_slots, boundary.index_select(0, plan.boundary_commit))
        initial_slots = slots.index_select(0, plan.initial)
        tail_slots = slots.index_select(0, plan.tail_members)
        for storage, source in zip(storages, replay):
            storage.index_fill_(0, initial_slots, 0)
            storage[tail_slots, plan.tail_positions] = source.index_select(0, plan.tail_sources)
        cache.tail_lengths.index_copy_(0, slots, plan.tail_lengths)
        cache.initialized.index_fill_(0, slots, True)
        return result
