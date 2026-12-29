# Copyright (c) OpenMMLab. All rights reserved.
"""Shape selection and state bindings for whole-model NCP decode graphs."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin

from .metadata import NCPRowLayout, build_concept_metadata


@cache
def text_capture_sizes(max_batch):
    """Bound text padding to seven rows above batch eight."""
    return sorted({min(size, max_batch) for size in (1, 2, 4, *range(8, max_batch + 8, 8))})


def concept_capacity(rows):
    """Round active Predictor rows up to a power of two, preserving zero."""
    return 1 << (rows - 1).bit_length() if rows else 0


def page_capacity(columns):
    """Round KV page-table width up to a power of two with at least 32
    columns."""
    return max(32, 1 << (columns - 1).bit_length())


def _page_columns(stage, page_size, reserved_pages=0):
    if not stage.num_tokens:
        return 0
    required = max(stage.history_lengths) // page_size + 1
    return page_capacity(max(required, reserved_pages))


def decode_key(metadata, block_size, reserved_pages=0):
    """Keep both clocks in one graph as their KV page tables grow."""
    return (concept_capacity(metadata.concept.num_tokens), _page_columns(metadata.text, block_size, reserved_pages),
            _page_columns(metadata.concept, block_size // 4, reserved_pages))


def covering_page_graph(key, resident):
    """Pick the resident layout that writes the fewest page-table entries."""
    text_rows, concept_rows = key[0], key[-3]
    prefix, text_width, concept_width = key[:-2], key[-2], key[-1]
    covering = (shape for shape in resident if shape[:-2] == prefix
                and shape[-2] >= text_width and shape[-1] >= concept_width)
    return min(covering, key=lambda s: (text_rows * s[-2] + concept_rows * s[-1], s[-2], s[-1]), default=None)


def warmup_decode_samples(sizes):
    """Yield one-token decode samples spanning the text and concept capture
    buckets."""
    # Keep room for serving-time captures, including wider page tables.
    remaining = 66
    for text in sizes:
        if text > 64:
            break
        concepts = sorted({min(text, concept_capacity(n)) for n in range(text + 1)})
        if len(concepts) > remaining:
            break
        for active in concepts:
            # Exactly these requests cross a four-token pooling boundary.
            yield (7,) * active + (4,) * (text - active), (1,) * text, True
        remaining -= len(concepts)


def _prepare_clock(stage, attention, offsets, page_size, rotary, rows, reserved_pages=0):
    if not stage.num_tokens:
        return None, None
    columns = max(stage.history_lengths) // page_size + 1
    if columns > offsets.size(1):
        raise ValueError('Decode history exceeds the supplied page table.')
    width = page_capacity(max(columns, reserved_pages))
    pages = offsets[:, :width]
    if pages.size(1) < width:
        pages = torch.nn.functional.pad(pages, (0, width - pages.size(1)))
    pad = rows - stage.num_tokens
    padding = (0,) * pad
    gdn = GatedDeltaDecodeMetadata(torch.tensor(stage.state_ids + padding, device=offsets.device))
    mla = attention.prepare_metadata(stage, pages, page_size, rotary, decode_padding=pad)
    return gdn, mla


def prepare_decode(model, inputs, text_capacity=None, reserved_pages=0):
    """Build row layouts, pooling indices and attention metadata for both
    decode clocks.

    Without a capture capacity each stage uses its live rows. During capture or replay, the text and concept layouts
    include the padding required by their respective graph buckets.
    """
    metadata = inputs['ncp_metadata']
    offsets = inputs['block_offsets']
    block = inputs['kernel_block_size']
    text_rows = metadata.text.num_tokens
    concept_rows = metadata.concept.num_tokens
    if text_capacity is None:
        text_capacity, concepts = text_rows, concept_rows
    else:
        if text_capacity < text_rows:
            raise ValueError('The graph text capacity must cover all decode requests.')
        concepts = concept_capacity(concept_rows)
    text = _prepare_clock(metadata.text, model.model.encoder.mla_attention, offsets, block,
                          model.rotary, text_capacity, reserved_pages)
    concept = _prepare_clock(metadata.concept, model.model.predictor.mla_attention, offsets,
                             block // 4, model.rotary, concepts, reserved_pages)
    layouts = (NCPRowLayout('encoder', text_capacity), NCPRowLayout('predictor', concepts),
               NCPRowLayout('decoder', text_capacity))
    routing = build_concept_metadata(metadata, offsets.device, pad_text=text_capacity - text_rows,
                                     pad_concept=concepts - concept_rows)
    gdn, mla = zip(text, concept, text)
    return layouts, routing, gdn, mla


@dataclass
class NCPDecodeGraphInputs:
    """Per-graph storage for both decode clocks.

    Only the request records cross from host to GPU.
    """
    step: tuple
    records: torch.Tensor
    schedulers: tuple[Callable | None, ...]

    @classmethod
    def allocate(cls, model, inputs, text_capacity, reserved_pages=0):
        layouts, routing, gdn, mla = prepare_decode(model, inputs, text_capacity, reserved_pages)
        # The engine can lend a view of its current page table. Captured destinations must own
        # their storage even when every request and every page column happened to fit at capture.
        encoder, predictor, decoder = (stack.mla_attention for stack in
                                       (model.model.encoder, model.model.predictor, model.model.decoder))
        compact = (encoder.compact_cache and decoder.compact_cache, predictor.compact_cache)
        clocks, schedulers = [], []
        for clock, layer, use_compact in zip(mla[:2], (encoder, predictor), compact):
            scheduler = None
            if clock is not None:
                pages = torch.empty_like(clock.attention.block_offsets, memory_format=torch.contiguous_format)
                attention = replace(clock.attention, block_offsets=pages)
                if use_compact:
                    # FlashMLA computes its own schedule inside the graph.
                    attention.scheduler_metadata = None
                elif attention.scheduler_metadata is not None:
                    scheduler = layer.attention.build_paged_scheduler
                clock = replace(clock, attention=attention)
            clocks.append(clock)
            schedulers.append(scheduler)
        text, concept = clocks
        routing = replace(routing, carry_slots=gdn[0].slots)
        if concept is not None:
            routing = replace(routing, pool_slots=gdn[1].slots, latest_slots=gdn[1].slots)
        step = (layouts, routing, gdn, (text, concept, text))
        capacity = text_capacity + layouts[1].num_rows
        return cls(step, inputs['block_offsets'].new_empty((capacity, 4), dtype=torch.long), tuple(schedulers))

    def fill(self, inputs):
        from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_ncp_decode_inputs import fill_ncp_decode_clock

        metadata = inputs['ncp_metadata']
        pages = inputs['block_offsets']
        block_size = inputs['kernel_block_size']
        layouts, routing, gdn, mla = self.step
        text, concepts = [], []
        for row, (request, history, slot) in enumerate(zip(metadata.text.request_indices,
                                                         metadata.text.history_lengths, metadata.text.state_ids)):
            index = -slot - 1
            if history % 4 == 3:
                index = len(concepts)
                concepts.append((request, history // 4, slot, row))
            text.append((request, history, slot, index))
        if len(text) > layouts[0].num_rows or concept_capacity(len(concepts)) != layouts[1].num_rows:
            raise ValueError('Decode requests exceed the captured row layout.')
        if max(metadata.text.history_lengths) // block_size >= pages.size(1):
            raise ValueError('Decode history exceeds the supplied page table.')
        # A fresh host tensor lets the next submission proceed without mutating in-flight host data.
        records = torch.tensor(text + concepts, dtype=torch.long, device='cpu')
        self.records[:len(records)].copy_(records, non_blocking=True)
        fill_ncp_decode_clock(self.records[:len(text)], pages, mla[0], gdn[0].slots,
                              routing.carry_rows, routing.aligned_rows, concept=False)
        if concepts:
            fill_ncp_decode_clock(self.records[len(text):len(records)], pages, mla[1], gdn[1].slots,
                                  routing.pool_rows, routing.last_rows, concept=True)
        for scheduler, clock in zip(self.schedulers, mla):
            if scheduler is not None:
                meta = clock.attention
                meta.scheduler_metadata.copy_(scheduler(meta))


class NCPGraphMixin(CudaGraphMixin):
    """CUDA graph capture, bucket compatibility and warmup callbacks for
    NCP."""

    decode_graph_limit = 96
    decode_graph_min_uses = 8

    @staticmethod
    def get_default_decode_capture_sizes(max_batch):
        """Return whole-model decode capture sizes in text requests."""
        return text_capture_sizes(max_batch)

    def get_stateful_graph_samples(self, max_batch, prefill_cap, decode_sizes=None):
        """Yield prefill lengths and paired text and concept decode warmup
        samples."""
        if prefill_cap:
            from .prefill_graph import packed_prefill_samples, prefill_capture_sizes

            prefill_cap = min(prefill_cap, self.model.gdn_workspace.max_rows)
            for rows in prefill_capture_sizes(prefill_cap):
                yield (0,), (rows,), False
            for lengths in packed_prefill_samples(max_batch, prefill_cap):
                yield (0,) * len(lengths), lengths, False
        if decode_sizes is None:
            decode_sizes = self.get_default_decode_capture_sizes(max_batch)
        yield from warmup_decode_samples(decode_sizes)

    def create_prefill_stage_graphs(self, max_tokens):
        """Create one prefill graph manager per stack using its own row
        budget."""
        from .prefill_graph import NCPStageGraph, packed_prefill_limit

        max_tokens = min(max_tokens, self.model.gdn_workspace.max_rows)
        # Stages run sequentially against one workspace. Cold GDN captures
        # leave only temporary allocations in this shared pool.
        gdn_pool = torch.cuda.graph_pool_handle()
        packed_limit = packed_prefill_limit(self.model.gdn_workspace.max_requests, max_tokens)
        return tuple(NCPStageGraph(stack, self.model.mudd.routes[stack.stage],
                                   max(1, max_tokens // (4 if stack.stage == 'predictor' else 1)), gdn_pool,
                                   max_packed_tokens=packed_limit)
                     for stack in (self.model.encoder, self.model.predictor, self.model.decoder))

    def create_prefill_stage_graphs_ascend(self, max_tokens):
        """Ascend piecewise prefill stage graphs (NCP_PREFILL_PIECEWISE=1).

        Mirrors the CUDA factory without the CUDA-only cold-GDN pool;
        ``NCP_PREFILL_STAGES`` selects which stacks get plans: all (default
        since gate_stagesall_20261226) or encoder.
        """
        if get_backend().get_name() != 'ascend':
            return None
        from lmdeploy.pytorch.backends.ascend.graph_runner.piecewise import piecewise_enabled, piecewise_stages
        if not piecewise_enabled():
            return None
        from .prefill_graph_ascend import AscendNCPStageGraph

        stages = piecewise_stages()
        max_tokens = min(max_tokens, self.model.gdn_workspace.max_rows)
        # NCPModel.forward unpacks exactly (encoder, predictor, decoder);
        # non-enabled stages keep their raw stacks (plain eager path).
        return tuple(AscendNCPStageGraph(stack, self.model.mudd.routes[stack.stage],
                                         max(1, max_tokens // (4 if stack.stage == 'predictor' else 1)))
                     if stages == 'all' or stack.stage == stages else stack
                     for stack in (self.model.encoder, self.model.predictor, self.model.decoder))

    # Whole-model decode buffers/hooks (make_buffers_cudagraph /
    # fill_buffers_cudagraph / update_context_cudagraph) are backend-agnostic:
    # on ascend the base CudaGraphMixin already dispatches them to the ascend
    # graph runner (models/utils/cudagraph.py is_ascend branches), so the gate
    # only needs to check the request-shape conditions below.
    _graph_backends = ('cuda', 'ascend')

    def _dynamic_window_eligible(self) -> bool:
        """Whether the compact MLA decode path will actually dispatch the
        dynamic-window kernel inside the captured graph (device kv_seqlens /
        block-table). Mirrors the MLA dispatch predicate so the graph gate can
        never admit a long-context graph when Triton/the dynamic kernel is
        unavailable and the static read-window path would truncate KV."""
        config = getattr(self, 'config', None)
        if config is None:
            return False
        from lmdeploy.pytorch.backends.default.mla_projection import (
            dynamic_window_decode_available,
        )
        rank = int(getattr(config, 'kv_lora_rank', 0) or 0)
        pos_dim = int(getattr(config, 'qk_pos_emb_head_dim', 0) or 0)
        return dynamic_window_decode_available(rank, pos_dim, device_type='npu',
                                               dtype=torch.bfloat16)

    def support_cuda_graph(self, **kwargs):
        """Check that all text requests and active concept requests can use
        whole-model decode."""
        if get_backend().get_name() not in self._graph_backends:
            return False
        data = kwargs.get('ncp_metadata')
        info = kwargs.get('sequence_info')
        if info is not None and info.state_checkpoints:
            return False
        if data is None or kwargs.get('is_dummy') or kwargs.get('inputs_embeds') is not None:
            return False
        if get_backend().get_name() == 'ascend':
            # With the dynamic-window MLA decode kernels the captured graph
            # reads the fill-refreshed device kv_seqlens/blocks at replay, so
            # sequence length is no longer part of the graph key (only the
            # page-table capacity must fit the captured buffer). Keep the
            # legacy static read-window gate for shapes/configs that do not
            # take the dynamic path or when explicitly disabled.
            if not self._dynamic_window_eligible():
                from lmdeploy.pytorch.backends.default.graph_utils import graph_read_window
                window = graph_read_window()
                if max(data.text.history_lengths, default=0) + 1 > window:
                    return False
                if max(data.concept.history_lengths, default=0) + 1 > window:
                    return False
        return (kwargs['input_ids'].numel() == len(data.text.query_lengths)
                and all(q == 1 for q in data.text.query_lengths)
                and min(data.text.history_lengths, default=0) > 0
                and all(h > 0 for h in data.concept.history_lengths))

    def _decode_graph_pages(self, pages_per_request, block_size):
        # Size the page *indices* for the equal share of this worker's KV pool.
        # A skewed batch can still select a wider bucket for either clock.
        stages = (self.model.encoder, self.model.predictor, self.model.decoder)
        if not all(stack.mla_attention.compact_cache for stack in stages):
            return 0
        max_pages = (self.config.max_position_embeddings + block_size - 1) // block_size
        return min(pages_per_request, max_pages)

    def get_cudagraph_extra_key(self, ncp_metadata, kernel_block_size, *, pages_per_request=0, **kwargs):
        """Distinguish concept and page-table capacities within a text batch
        bucket."""
        reserved_pages = self._decode_graph_pages(pages_per_request, kernel_block_size)
        return decode_key(ncp_metadata, kernel_block_size, reserved_pages)

    def find_compatible_decode_graph(self, key, runners):
        """Reuse compact MLA page buffers when all execution dimensions
        match."""
        stacks = (self.model.encoder, self.model.predictor, self.model.decoder)
        if not all(stack.mla_attention.compact_cache for stack in stacks):
            return None
        return covering_page_graph(key, runners)

    def make_buffers_cudagraph(self, graph_meta, input_ids, **kwargs):
        """Allocate fixed input storage for this text/concept graph bucket."""
        graph_meta.step_meta_plan = None
        pages_per_request = (graph_meta.num_blocks + graph_meta.max_batchs - 1) // graph_meta.max_batchs
        reserved_pages = self._decode_graph_pages(pages_per_request, kwargs['kernel_block_size'])
        return dict(ids=input_ids.new_zeros((1, graph_meta.max_batchs)),
                    bindings=NCPDecodeGraphInputs.allocate(self, kwargs, graph_meta.max_batchs, reserved_pages))

    def fill_buffers_cudagraph(self, graph_meta, input_ids, **kwargs):
        """Refresh the current request records at the captured addresses."""
        buffers = graph_meta.input_buffers
        buffers['ids'][:, :input_ids.numel()].copy_(input_ids)
        bindings = buffers['bindings']
        bindings.fill(kwargs)
        return dict(kwargs, input_ids=buffers['ids'], decode_step=bindings.step)

    def update_context_cudagraph(self, graph_meta, context):
        """Use the bound decode step as the source of attention metadata on
        both clocks."""
        pass
