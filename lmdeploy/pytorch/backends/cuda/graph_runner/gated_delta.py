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


class ColdGatedDeltaGraphs:
    """Share temporary graph storage between sequential layers of one stage.

    Each graph writes its result outside the shared pool. The enclosing piecewise plan immediately copies it into its
    own boundary bridge.
    """

    def __init__(self, max_rows, pool):
        self.pool = pool
        self.max_rows = max_rows
        self.reset()

    def reset(self):
        self.graphs = {}
        self.bindings = {}
        self.active = None

    def bind(self, plan, example):
        """Bind only initial sequences.

        All other state operations stay eager.
        """
        self.active = None
        if (not isinstance(plan, GatedDeltaChunkMetadata) or example.device.type != 'cuda'
                or example.dtype != torch.bfloat16 or plan.num_tokens > self.max_rows
                or plan.input_slots is not None or len(plan.convolutions) != 1
                or plan.convolutions[0].kind != 'initial' or plan.convolutions[0].rows is not None):
            return
        # Internal checkpoint export and every non-cold row require input_slots.
        key = (plan.num_tokens, len(plan.starts), len(plan.chunk_indices))
        binding = self.bindings.get(key)
        if binding is None:
            if not is_preparing_prefill() or torch.cuda.get_device_capability(example.device) != (9, 0):
                return
            binding = _Binding(plan.cu_seqlens.clone(), plan.chunk_indices.clone(), plan.chunk_offsets.clone(),
                               plan.state_ids.clone(), torch.empty_like(example))
            self.bindings[key] = binding
        else:
            if len(plan.starts) > 1:
                binding.cu.copy_(plan.cu_seqlens)
                binding.chunks.copy_(plan.chunk_indices)
                binding.offsets.copy_(plan.chunk_offsets)
            binding.slots.copy_(plan.state_ids)
        self.active = key, binding, plan.checkpoint, max(plan.state_ids_cpu)

    def run(self, impl, q, k, v, weights, state):
        """Replay against stage-owned inputs and the current request slots."""
        if self.active is None:
            return None
        shape, binding, checkpoint, max_slot = self.active
        if max_slot >= min(len(state.conv_state), len(state.recurrent_state)):
            raise ValueError('GDN request slot exceeds the framework allocation.')
        if checkpoint is not None and checkpoint.max_slot >= min(len(state.conv_state), len(state.recurrent_state)):
            raise ValueError('GDN checkpoint slot exceeds the framework allocation.')
        key = (impl, shape)
        # A different outer plan or replaced cache/weight storage needs its own capture.
        addresses = (q.data_ptr(), k.data_ptr(), v.data_ptr(), state.conv_state.data_ptr(),
                     state.recurrent_state.data_ptr(), weights.projection.data_ptr(), weights.convolution.data_ptr(),
                     weights.a_log.data_ptr(), weights.dt_bias.data_ptr(), weights.output_norm.data_ptr(),
                     weights.output.data_ptr())
        entry = self.graphs.get(key)
        if entry is None:
            if not is_preparing_prefill():
                return None
            args = (q, k, v, weights, state, binding)
            impl.forward_cold(*args)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool, capture_error_mode='thread_local')
            try:
                impl.forward_cold(*args)
            finally:
                graph.capture_end()
            self.graphs[key] = addresses, graph
        else:
            expected, graph = entry
            if addresses != expected:
                return None
        graph.replay()
        if checkpoint is not None:
            checkpoint.copy_final(state)
        return binding.output
