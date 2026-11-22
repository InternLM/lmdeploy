# Copyright (c) OpenMMLab. All rights reserved.
"""Stable model inputs for a pure NCP decode graph."""
from dataclasses import fields

import torch

from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata

from .metadata import build_concept_metadata


def page_capacity(columns):
    return max(32, 1 << (columns - 1).bit_length())


def prepare_decode(model, inputs):
    metadata = inputs['ncp_metadata']
    offsets = inputs['block_offsets']
    pages = torch.nn.functional.pad(offsets, (0, page_capacity(offsets.size(1)) - offsets.size(1)))
    kernel_block = inputs['kernel_block_size']
    concept = build_concept_metadata(metadata, offsets.device)
    gdn, mla = [], []
    for stage, stack, divisor in ((metadata.text, model.model.encoder, 1),
                                  (metadata.concept, model.model.predictor, 4)):
        if stage.num_tokens:
            gdn.append(GatedDeltaDecodeMetadata.build(stage.history_lengths, stage.state_ids, offsets.device))
            mla.append(stack.layers[3].attention.prepare_metadata(stage, pages, kernel_block // divisor, model.rotary))
        else:
            gdn.append(None)
            mla.append(None)
    return metadata, concept, gdn, mla


def bind_decode(stable, current):
    _, old_concept, old_gdn, old_mla = stable
    _, concept, gdn, mla = current
    for field in fields(concept):
        getattr(old_concept, field.name).copy_(getattr(concept, field.name))
    for dst, src, old_attn, new_attn in zip(old_gdn, gdn, old_mla, mla):
        if src is None:
            continue
        dst.slots.copy_(src.slots)
        dst.offsets.copy_(src.offsets)
        dst.last_rows.copy_(src.last_rows)
        dst.positions.copy_(src.positions)
        old_attn.positions.copy_(new_attn.positions)
        for name in ('kv_seqlens', 'block_offsets', 'scheduler_metadata'):
            value = getattr(new_attn.attention, name)
            if value is not None:
                getattr(old_attn.attention, name).copy_(value)
