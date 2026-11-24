# Copyright (c) OpenMMLab. All rights reserved.
"""Shape selection and state bindings for whole-model NCP decode graphs."""
from dataclasses import fields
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


def _page_columns(stage, page_size):
    if not stage.num_tokens:
        return 0
    return page_capacity(max(stage.history_lengths) // page_size + 1)


def decode_key(metadata, block_size):
    """Extend the text batch key with concept rows and both KV page-table
    widths."""
    # The framework already keys the graph by the text batch bucket.
    return (concept_capacity(metadata.concept.num_tokens), _page_columns(metadata.text, block_size),
            _page_columns(metadata.concept, block_size // 4))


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


def _prepare_clock(stage, attention, offsets, page_size, rotary, rows):
    if not stage.num_tokens:
        return None, None
    columns = max(stage.history_lengths) // page_size + 1
    if columns > offsets.size(1):
        raise ValueError('Decode history exceeds the supplied page table.')
    width = page_capacity(columns)
    pages = offsets[:, :width]
    if pages.size(1) < width:
        pages = torch.nn.functional.pad(pages, (0, width - pages.size(1)))
    pad = rows - stage.num_tokens
    padding = (0,) * pad
    gdn = GatedDeltaDecodeMetadata.build(stage.history_lengths + padding, stage.state_ids + padding, offsets.device)
    mla = attention.prepare_metadata(stage, pages, page_size, rotary, decode_padding=pad)
    return gdn, mla


def prepare_decode(model, inputs, text_capacity=None):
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
                          model.rotary, text_capacity)
    concept = _prepare_clock(metadata.concept, model.model.predictor.layers[3].attention, offsets,
                             block // 4, model.rotary, concepts)
    layouts = (NCPRowLayout('encoder', text_capacity), NCPRowLayout('predictor', concepts),
               NCPRowLayout('decoder', text_capacity))
    routing = build_concept_metadata(metadata, offsets.device, pad_text=text_capacity - text_rows,
                                     pad_concept=concepts - concept_rows)
    gdn, mla = zip(text, concept, text)
    return layouts, routing, gdn, mla


def bind_decode(stable, current):
    """Copy this step's routing and attention metadata into the captured
    tensors."""
    _, old_concept, old_gdn, old_mla = stable
    _, concept, gdn, mla = current
    for field in fields(concept):
        getattr(old_concept, field.name).copy_(getattr(concept, field.name))
    # Encoder and Decoder share the same text bindings.
    for dst, src, old_attn, new_attn in zip(old_gdn[:2], gdn, old_mla, mla):
        if src is None:
            continue
        for name in ('slots', 'offsets', 'last_rows', 'positions'):
            getattr(dst, name).copy_(getattr(src, name))
        old_attn.positions.copy_(new_attn.positions)
        for name in ('kv_seqlens', 'block_offsets', 'scheduler_metadata'):
            value = getattr(new_attn.attention, name)
            if value is not None:
                getattr(old_attn.attention, name).copy_(value)
