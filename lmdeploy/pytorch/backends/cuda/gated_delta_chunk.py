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

    def _finish(self, core, z, weights):
        from lmdeploy.pytorch.kernels.cuda.norm_linear import zero_centered_rms_norm
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        norm = zero_centered_rms_norm(core, weights.output_norm, self.spec.norm_eps)
        hidden = (norm.float() * F.silu(z.reshape_as(core).float())).to(core.dtype)
        out_linear = F.linear if len(hidden) >= 128 else packed_linear
        return out_linear(hidden.flatten(-2), weights.output)

    def _decode(self, q, k, v, weights, cache, plan, workspace):
        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule, conv_update
        from lmdeploy.pytorch.kernels.cuda.gated_delta_decode import (
            commit_decode_boundary,
            pack_decode_tail,
            store_decode_rows,
        )

        slots = plan.slots
        query, key, value, z, beta, alpha = self._project(q, k, v, weights)
        raw = torch.cat((query, key, value), dim=-1)
        convolved, conv_state = conv_update(raw.unsqueeze(1), cache.conv_state.index_select(0, slots),
                                            weights.convolution)
        values = self._prepare(convolved.flatten(0, 1), beta, alpha, weights)
        tails = (cache.tail_query, cache.tail_key, cache.tail_value, cache.tail_decay, cache.tail_beta)
        replay = workspace.replay(64 * len(slots))
        for storage, new, packed in zip(tails, values, replay):
            pack_decode_tail(storage, new, packed, slots, plan.offsets)
        core, final = chunk_delta_rule(*(x.unsqueeze(0) for x in replay), cache.boundary_state.index_select(0, slots),
                                      plan.offsets, None, plan.chunk_indices, plan.chunk_offsets)
        result = self._finish(core[0].index_select(0, plan.last_rows), z, weights)
        store_decode_rows(cache.conv_state, conv_state, slots)
        commit_decode_boundary(cache.boundary_state, final, slots, plan.offsets)
        for storage, new in zip(tails, values):
            store_decode_rows(storage, new[0], slots, plan.positions)
        store_decode_rows(cache.tail_lengths, (plan.positions + 1) % 64, slots)
        store_decode_rows(cache.initialized, torch.ones_like(slots, dtype=torch.bool), slots)
        return result

    @torch.inference_mode()
    def forward(self, q, k, v, weights, cache, plan, workspace):
        from fla.modules.conv.triton.ops import causal_conv1d_fwd

        from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import chunk_delta_rule, conv_update

        from ..gated_delta_chunk import GatedDeltaDecodeMetadata
        if isinstance(plan, GatedDeltaDecodeMetadata):
            return self._decode(q, k, v, weights, cache, plan, workspace)
        w, spec = workspace, self.spec
        slots = plan.state_ids
        n, count = len(plan.starts), plan.num_tokens
        if (q.ndim != 2 or q.shape != k.shape or q.shape != v.shape or len(q) != count
                or count > w.max_rows or n > w.max_requests or plan.replay_tokens > w.max_replay_rows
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
        result = self._finish(output, z, weights)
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
