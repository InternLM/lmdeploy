# Copyright (c) OpenMMLab. All rights reserved.
"""Shape selection and state bindings for whole-model NCP decode graphs."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata

from .metadata import NCPRowLayout, build_concept_metadata


@lru_cache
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
    text = _prepare_clock(metadata.text, model.model.encoder.layers[3].attention, offsets, block,
                          model.rotary, text_capacity, reserved_pages)
    concept = _prepare_clock(metadata.concept, model.model.predictor.layers[3].attention, offsets,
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
        encoder, predictor, decoder = (stack.layers[3].attention for stack in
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
