# Copyright (c) OpenMMLab. All rights reserved.
"""Stage-local CUDA graphs and state bindings for single-token NCP decode."""
from dataclasses import dataclass, fields, replace

import torch

from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill

from .layers import NCPMLAMetadata
from .metadata import build_concept_metadata


def page_capacity(columns):
    return max(32, 1 << (columns - 1).bit_length())


def _prepare_clock(stage, attention, offsets, page_size, rotary, graphs):
    if not stage.num_tokens:
        return [(None, None)] * len(graphs)
    # A one-token query needs only the pages through its write position. A
    # different clock may be advancing a shorter subset of these requests.
    columns = max(stage.history_lengths) // page_size + 1 if graphs[0] is not None else offsets.size(1)
    if columns > offsets.size(1):
        raise ValueError('Decode history exceeds the supplied page table.')
    width = page_capacity(columns)
    pages = offsets[:, :width]
    if pages.size(1) < width:
        pages = torch.nn.functional.pad(pages, (0, width - pages.size(1)))

    plans = {}
    stages = []
    for graph in graphs:
        capacity = graph.capacity(stage.num_tokens, width) if graph is not None else stage.num_tokens
        if capacity not in plans:
            pad = capacity - stage.num_tokens
            padding = (0,) * pad
            gdn = GatedDeltaDecodeMetadata.build(stage.history_lengths + padding, stage.state_ids + padding,
                                                 offsets.device)
            mla = attention.prepare_metadata(stage, pages, page_size, rotary, decode_padding=pad)
            plans[capacity] = gdn, mla
        stages.append(plans[capacity])
    return stages


def prepare_decode(model, inputs, stage_graphs=None):
    metadata = inputs['ncp_metadata']
    offsets = inputs['block_offsets']
    block = inputs['kernel_block_size']
    encoder, predictor, decoder = stage_graphs or (None, None, None)
    text = _prepare_clock(metadata.text, model.model.encoder.layers[3].attention, offsets, block,
                          model.rotary, (encoder, decoder))
    concept, = _prepare_clock(metadata.concept, model.model.predictor.layers[3].attention, offsets, block // 4,
                              model.rotary, (predictor,))
    # Encoder and Decoder share metadata whenever their selected capacities agree.
    gdn, mla = zip(text[0], concept, text[1])
    return metadata, build_concept_metadata(metadata, offsets.device), gdn, mla


def bind_decode(stable, current):
    _, old_concept, old_gdn, old_mla = stable
    _, concept, gdn, mla = current
    for field in fields(concept):
        getattr(old_concept, field.name).copy_(getattr(concept, field.name))
    for dst, src, old_attn, new_attn in zip(old_gdn[:2], gdn, old_mla, mla):
        if src is None:
            continue
        bind_stage(dst, src, old_attn, new_attn)


def bind_stage(dst, src, old_attn, new_attn):
    dst.slots.copy_(src.slots)
    dst.offsets.copy_(src.offsets)
    dst.last_rows.copy_(src.last_rows)
    dst.positions.copy_(src.positions)
    old_attn.positions.copy_(new_attn.positions)
    for name in ('kv_seqlens', 'block_offsets', 'scheduler_metadata'):
        value = getattr(new_attn.attention, name)
        if value is not None:
            getattr(old_attn.attention, name).copy_(value)


@dataclass
class _StageReplay:
    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    gdn: GatedDeltaDecodeMetadata
    mla: NCPMLAMetadata
    output: tuple[torch.Tensor, tuple[torch.Tensor, ...]]


class NCPDecodeStageGraph:
    """Replay one stack by its own clock, keeping attention and GDN inside the
    graph."""

    def __init__(self, stack, sizes):
        self.stack = stack
        self.sizes = tuple(sizes)
        self.plans = {}
        self.pool = torch.cuda.graph_pool_handle()

    def reset(self):
        self.plans.clear()
        self.pool = torch.cuda.graph_pool_handle()

    def capacity(self, rows, page_columns):
        preparing = is_preparing_prefill()
        return next((size for size in self.sizes if size >= rows
                     and (preparing or (size, page_columns) in self.plans)), rows)

    def __call__(self, rows, routes, layout, gdn, mla, states, blocks, workspace, banks=(), aligned=None):
        if gdn is None:
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned)
        n = layout.num_rows
        capacity = len(gdn.slots)
        key = capacity, mla.attention.block_offsets.size(1)
        plan = self.plans.get(key)
        if plan is None and not is_preparing_prefill():
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned)

        inputs = (rows, *(v for bank in banks for v in bank))
        if aligned is not None:
            inputs += (aligned,)
        if plan is None:
            static = tuple(x.new_zeros((capacity, x.size(1))) for x in inputs)
            for dst, src in zip(static, inputs):
                dst[:n].copy_(src)
            start = 1
            sources = []
            for bank in banks:
                sources.append(static[start:start + len(bank)])
                start += len(bank)
            args = (static[0], routes, replace(layout, num_rows=capacity), gdn, mla, states, blocks,
                    workspace, tuple(sources), static[-1] if aligned is not None else None)
            # Only the warmup executes on the borrowed state; capture records the next operation.
            hidden, history = self.stack(*args)
            stream = torch.cuda.current_stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                output = self.stack(*args)
            self.plans[key] = _StageReplay(graph, static, gdn, mla, output)
        else:
            for dst, src in zip(plan.inputs, inputs):
                dst[:n].copy_(src)
            bind_stage(plan.gdn, gdn, plan.mla, mla)
            plan.graph.replay()
            hidden, history = plan.output
        return hidden[:n], tuple(x[:n] for x in history)
