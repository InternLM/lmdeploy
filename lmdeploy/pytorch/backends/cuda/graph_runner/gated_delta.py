# Copyright (c) OpenMMLab. All rights reserved.
"""Warmup-owned GDN layer graphs inside a piecewise prefill stage."""
from dataclasses import dataclass

import torch

from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkMetadata
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill


@dataclass
class _Binding:
    cu: torch.Tensor
    chunks: torch.Tensor
    offsets: torch.Tensor
    slots: torch.Tensor
    output: torch.Tensor
    padding_chunks: torch.Tensor | None = None

    def update(self, plan):
        if self.padding_chunks is None:
            if len(plan.starts) > 1:
                self.cu.copy_(plan.cu_seqlens)
                self.chunks.copy_(plan.chunk_indices)
                self.offsets.copy_(plan.chunk_offsets)
        else:
            used = len(plan.chunk_indices)
            spare = len(self.chunks) - used
            self.cu[:-1].copy_(plan.cu_seqlens)
            # Assign unused chunk launches to a trailing, slotless sequence.
            # It needs one live row in its final chunk. Other dense rows are ignored.
            self.cu[-1] = plan.num_tokens + max(0, (spare - 1) * 64 + 1)
            self.offsets[:-1].copy_(plan.chunk_offsets)
            self.chunks[:used].copy_(plan.chunk_indices)
            if spare:
                self.chunks[used:].copy_(self.padding_chunks[:spare])
        self.slots.copy_(plan.state_ids)

    @classmethod
    def padded(cls, plan, output, count):
        requests = len(plan.starts)
        index = torch.arange(count, device=output.device, dtype=plan.chunk_indices.dtype)
        padding = torch.stack((torch.full_like(index, requests), index), dim=1)
        offsets = plan.chunk_offsets.new_empty(requests + 2)
        offsets[-1] = count
        return cls(torch.empty_like(offsets), torch.empty_like(padding), offsets,
                   torch.empty_like(plan.state_ids), output, padding)


class ColdGatedDeltaGraphs:
    """Capture exact and padded variants against stable stage inputs at
    startup."""

    def __init__(self, max_rows, pool):
        self.pool = pool
        self.max_rows = max_rows
        self.reset()

    def reset(self):
        self.graphs = {}
        self.bindings = {}
        self.chunk_capacities = {}
        self.active = None
        self.prepare_extra = None

    def bind(self, plan, example, capacity=None):
        """Bind the real request slots and the stage's prewarmed row
        capacity."""
        self.active = self.prepare_extra = None
        if (not isinstance(plan, GatedDeltaChunkMetadata) or example.device.type != 'cuda'
                or example.dtype != torch.bfloat16 or plan.input_slots is not None or len(plan.convolutions) != 1
                or plan.convolutions[0].kind != 'initial' or plan.convolutions[0].rows is not None):
            return
        rows, requests, chunks = plan.num_tokens, len(plan.starts), len(plan.chunk_indices)
        capacity = len(example) if capacity is None else capacity
        if not rows <= capacity <= self.max_rows:
            return
        layout = capacity, requests
        exact = capacity == rows
        key = (*layout, chunks, exact)
        preparing = is_preparing_prefill()
        if not exact:
            # ceil(spare_rows / 64) extra chunk descriptors can fit in this bucket.
            limit = chunks + (capacity - rows + 63) // 64
            options = self.chunk_capacities.get(layout, ())
            count = next((n for n in options if chunks <= n <= limit), None)
            if count is None:
                if not preparing:
                    return
                count = max(chunks, (capacity + 63) // 64)
            key = (*layout, count, False)
        binding = self.bindings.get(key)
        if binding is None:
            if not preparing or torch.cuda.get_device_capability(example.device) != (9, 0):
                return
            count = key[2]
            padded_key = (*layout, count, False)
            padded = self.bindings.get(padded_key)
            output = padded.output if padded else example.new_empty((capacity, example.size(-1)))
            if capacity > requests and padded is None:
                padded = _Binding.padded(plan, output, count)
                self.bindings[padded_key] = padded
                self.chunk_capacities[layout] = sorted((*self.chunk_capacities.get(layout, ()), count))
            if exact:
                binding = _Binding(plan.cu_seqlens.clone(), plan.chunk_indices.clone(), plan.chunk_offsets.clone(),
                                   plan.state_ids.clone(), output)
                self.bindings[key] = binding
            else:
                binding = padded
        binding.update(plan)
        if preparing and exact and capacity > requests:
            padded_key = (*layout, chunks, False)
            padded = self.bindings[padded_key]
            padded.update(plan)
            self.prepare_extra = padded_key, padded
        self.active = key, binding, plan.checkpoint, max(plan.state_ids_cpu)

    def _graph(self, impl, shape, binding, args, addresses):
        key = (impl, shape)
        entry = self.graphs.get(key)
        if entry is None:
            if not is_preparing_prefill():
                return None
            impl.forward_cold(*args, binding)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool, capture_error_mode='thread_local')
            try:
                impl.forward_cold(*args, binding)
            finally:
                graph.capture_end()
            self.graphs[key] = addresses, graph
            return graph
        expected, graph = entry
        return graph if expected == addresses else None

    def run(self, impl, q, k, v, weights, state):
        """Replay against stage-owned inputs and the current request slots."""
        if self.active is None:
            return None
        shape, binding, checkpoint, max_slot = self.active
        if max_slot >= min(len(state.conv_state), len(state.recurrent_state)):
            raise ValueError('GDN request slot exceeds the framework allocation.')
        if checkpoint is not None and checkpoint.max_slot >= min(len(state.conv_state), len(state.recurrent_state)):
            raise ValueError('GDN checkpoint slot exceeds the framework allocation.')
        if len(q) != shape[0]:
            return None
        addresses = (q.data_ptr(), k.data_ptr(), v.data_ptr(), state.conv_state.data_ptr(),
                     state.recurrent_state.data_ptr(), weights.projection.data_ptr(), weights.convolution.data_ptr(),
                     weights.a_log.data_ptr(), weights.dt_bias.data_ptr(), weights.output_norm.data_ptr(),
                     weights.output.data_ptr())
        args = (q, k, v, weights, state)
        if self.prepare_extra is not None:
            self._graph(impl, *self.prepare_extra, args, addresses)
        graph = self._graph(impl, shape, binding, args, addresses)
        if graph is None:
            return None
        graph.replay()
        if checkpoint is not None:
            checkpoint.copy_final(state)
        return binding.output
