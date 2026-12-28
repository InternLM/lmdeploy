# Copyright (c) OpenMMLab. All rights reserved.
"""Fixed-width DFlash2 decode: local context writes, not the query graph."""

import torch
from torch.nn import functional as F

from ...model_inputs import StepContext


class ContextKV:
    """A rank-local plan owned by the serving proposer, rebuilt during
    warmup."""

    def __init__(self, model, cache):
        self.model = model
        self.generation = getattr(model, '_kv_generation', 0)
        self.fc_in_features = int(model.fc.in_features)
        self.cache = cache
        self.keys, self.values = zip(*cache)
        self.graphs = {}
        # ``fused`` is the projection method; this flag just says the kernel may run.
        self.fused_kernel = self.supported(model, cache)

    @staticmethod
    def model_supported(model):
        """Return whether the draft model can repack its K/V rows.

        Cache-free, so workers can report it before any physical pages are allocated.
        """
        check = getattr(model, 'context_kv_packable', None)
        return bool(check()) if check is not None else False

    @staticmethod
    def weights_supported(model, cache):
        """Return whether the repacked rows address this exact draft cache.

        Both the fused kernel and the PyTorch projection consume this layout; the reference path does not need the
        kernel-specific dtype, stride or device checks below.
        """
        if not ContextKV.model_supported(model):
            return False
        if not len(cache) or len(model.layers) != len(cache):
            return False
        if len(cache[0]) != 2 or cache[0][0].ndim != 4:
            return False
        page_size, heads, head_dim = (int(x) for x in cache[0][0].shape[1:])
        if page_size <= 0 or heads <= 0 or head_dim <= 0:
            return False
        width = heads * head_dim
        for layer, pair in zip(model.layers, cache):
            if layer.self_attn.k_norm.weight.shape != (head_dim, ) or len(pair) != 2:
                return False
            # Packed rows per layer are [K, V] slices of this model's width.
            if int(layer.self_attn.qkv_proj.weight.shape[0]) != 6 * width:
                return False
            if any(x.shape[1:] != (page_size, heads, head_dim) for x in pair):
                return False
        return True

    @staticmethod
    def supported(model, cache):
        """Return whether the fused kernel and its graph replay can run.

        Callers that fail this keep the reference projection path instead of treating it as a configuration error.
        """
        if not ContextKV.weights_supported(model, cache):
            return False
        page_size, heads, head_dim = (int(x) for x in cache[0][0].shape[1:])
        width = heads * head_dim
        # The kernel reshapes and splits one power-of-two head slice per program.
        if head_dim < 16 or head_dim & (head_dim - 1):
            return False
        # The writable RoPE table must cover exactly one head.
        if int(getattr(getattr(model, 'rotary_emb', None), 'dim', head_dim)) != head_dim:
            return False
        for layer, pair in zip(model.layers, cache):
            proj = layer.self_attn.qkv_proj
            if (
                layer.self_attn.k_norm.weight.dtype != torch.bfloat16
                or proj.weight.dtype != torch.bfloat16
                or any(
                    x.shape[1:] != (page_size, heads, head_dim)
                    or x.dtype != torch.bfloat16
                    or x.stride() != (cache[0][0].stride(0), width, head_dim, 1)
                    for x in pair
                )
            ):
                return False
        return torch.cuda.get_device_capability(proj.weight.device) == (9, 0)

    def run(self, model, inputs, hidden, valid, cache_config):
        _, pos = StepContext.get_mask_and_position_ids(inputs)
        history = inputs.history_lengths
        if cache_config.window_size > 0:
            history = history - inputs.num_ignored_history
        blocks = inputs.block_offsets
        bucket = self.graphs.get(valid.numel())
        if (bucket is None or blocks.dtype != torch.int32 or blocks.size(1) > bucket[1][-1].size(1)
                or bucket[1][0].shape != hidden.shape):
            return self.fused(model, hidden, pos.flatten(), history.contiguous(), valid.contiguous(), blocks)
        graph, (h, p, hist, lens, table) = bucket
        h.copy_(hidden)
        p.copy_(pos.flatten())
        hist.copy_(history)
        lens.copy_(valid)
        # The kernel never addresses columns past this step's logical table.
        table[:, :blocks.size(1)].copy_(blocks)
        graph.replay()

    def matches(self, model, cache):
        return self.cache is cache and self.generation == getattr(model, '_kv_generation', 0)

    def fused(self, model, hidden, pos, history, valid, blocks):
        from ...kernels.cuda.dflash_context_kv import launch_context_kv

        kv, rope = model.context_kv_project(hidden, pos)
        _, norm, eps = model.context_kv_weights()
        launch_context_kv(kv, rope, norm, eps, self.keys, self.values, history, blocks, valid)

    def capture(self, model, inputs, hidden, ring):
        """Warmup only.

        Zero valid lengths prevent writes to live pages.
        """
        batch = inputs.seq_length.numel()
        if (batch in self.graphs or batch > 16 or hidden.dtype != torch.bfloat16
                or hidden.shape != (batch * inputs.max_q_seqlen, self.fc_in_features)):
            return
        buffers = (
            torch.zeros_like(hidden),
            hidden.new_zeros(batch * inputs.max_q_seqlen, dtype=torch.long),
            hidden.new_zeros(batch, dtype=torch.long),
            hidden.new_zeros(batch, dtype=torch.long),
            hidden.new_zeros((batch, ring.pages), dtype=torch.int32),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.fused(model, *buffers)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.fused(model, *buffers)
        self.graphs[batch] = graph, buffers
