# Copyright (c) OpenMMLab. All rights reserved.
"""Native Ascend adapters for the shared GLM KDA unit pool."""

from dataclasses import replace

import torch

from ...consts import (
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from ...disagg.config import EngineRole
from .kda import _MAX_RECURRENT_STEPS


def configure_indexed_kda(cache, model, spec):
    """Select the indexed target before the executor sizes or binds state.

    AscendC consumes token-major four-tap convolution and a table of recurrent rows. KPool retains its original request-
    private ring.
    """
    if (cache.role != EngineRole.Hybrid or not cache.needs_prefix_cache_identity
            or spec is None or spec.method != 'deepseek_mtp' or model.enable_replayssm
            or cache.prefix_cache_decode_save_first or cache.prefix_cache_decode_state_interval
            or cache.num_cpu_blocks or model.state_cache_is_indexed):
        return
    width = spec.num_speculative_tokens + 1
    specs = model.state_cache_specs
    if not 1 < width <= _MAX_RECURRENT_STEPS or tuple(s.name for s in specs) != (
            GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE, GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE):
        return
    conv, rec, *tails = specs
    if (len(rec.shape) != 5 or rec.shape[1] != width or rec.dtype != torch.float32
            or any(s.layer_ids is not None or s.store_cacheable != (i < 2) or s.prefix_checkpoint != (i < 2)
                   for i, s in enumerate(specs))):
        return
    layers, _, heads, dim, value_dim = rec.shape
    channels = 3 * heads * dim
    if (dim != value_dim or conv.shape != (layers, 3 + width, channels) or conv.dtype != torch.bfloat16):
        return

    # Make the packed unit stride an integral number of recurrent rows.
    # The AscendC table then addresses each layer directly without repacking
    # the pool. Store transfers only the two fields, excluding padding.
    row_bytes = heads * dim * value_dim * rec.dtype.itemsize
    model.state_cache_specs = [
        replace(conv, shape=(layers, 3, channels), alignment=row_bytes),
        replace(rec, shape=(layers, heads, dim, value_dim), alignment=row_bytes),
        *tails,
    ]
    model.states_shapes = [(s.shape, s.dtype) for s in model.state_cache_specs]
    model.state_cache_is_indexed = True


def recurrent_rows(state):
    """View a single layer of the packed pool as an AscendC row table."""
    size = state[0].numel()
    stride, remainder = divmod(state.stride(0), size)
    if remainder or not state[0].is_contiguous() or stride < 1:
        raise ValueError('Indexed Ascend KDA requires a whole recurrent row stride.')
    span = (state.size(0) - 1) * stride + 1
    return state.as_strided((span, *state.shape[1:]), (size, *state.stride()[1:])), stride
