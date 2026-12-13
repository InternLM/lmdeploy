# Copyright (c) OpenMMLab. All rights reserved.
"""Dispatch bounds for Qwen4's measured Hopper long-prefill arithmetic."""

from functools import cache, reduce
from inspect import signature
from itertools import accumulate
from math import gcd

import torch

from .model_inputs import get_step_ctx_manager

LONG_PREFILL_TOKENS = range(512, 16385)
MULTIMODAL_PREFILL_TOKENS = range(49, LONG_PREFILL_TOKENS.stop)


def qwen4_prefill_tokens(context=None):
    """Return the native prefill range for the current request batch."""
    if context is None:
        manager = get_step_ctx_manager()
        context = manager.current_context() if manager is not None else None
    if getattr(getattr(context, 'model_config', None), 'use_mrope', False) and not context.is_chunk:
        # Image prompts commonly fall between the short and long text paths
        # even before image spans are packed with other requests.
        return MULTIMODAL_PREFILL_TOKENS
    return LONG_PREFILL_TOKENS


@cache
def hopper_chunk_gdn():
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except (ImportError, OSError):
        return None
    required = {'initial_state', 'cu_seqlens', 'output_final_state', 'backend'}
    if required <= signature(chunk_gated_delta_rule).parameters.keys():
        return chunk_gated_delta_rule
    return None


@cache
def _supports_periodic_checkpoints():
    scan = hopper_chunk_gdn()
    required = {'state_checkpoints', 'checkpoint_cu_starts', 'checkpoint_every_n_tokens'}
    return scan is not None and required <= signature(scan).parameters.keys()


def plan_qwen4_prefill_checkpoints(lengths, histories, steps, *, is_chunk, prefill_tokens=LONG_PREFILL_TOKENS):
    """Plan native exports without changing the packed forward.

    The SM90 API exports every N tokens. Use at most one FP32 scratch row per input row for the batch, including exports
    that will be discarded. If a common period would exceed that budget, prefer the latest offset and skip incompatible
    reservations. Short and chunked indexed prefills export their own exact offsets.
    """
    if is_chunk or sum(lengths) not in prefill_tokens:
        return steps, {}
    offsets = tuple(step - history if history < step < history + length else 0
                    for length, history, step in zip(lengths, histories, steps, strict=True))
    if not any(offsets):
        return steps, {}
    final_steps = tuple(0 if offset else step for offset, step in zip(offsets, steps, strict=True))
    if not _supports_periodic_checkpoints():
        return final_steps, {}

    interval = reduce(gcd, offsets)
    starts = list(accumulate((length // interval for length in lengths), initial=0))
    if starts[-1] > len(lengths):
        interval = max(offsets)
        starts = list(accumulate((length // interval for length in lengths), initial=0))
        if starts[-1] > len(lengths):
            return final_steps, {}

    requests = [-1] * starts[-1]
    planned_steps = list(final_steps)
    for row, offset in enumerate(offsets):
        if offset and offset % interval == 0:
            requests[starts[row] + offset // interval - 1] = row
            planned_steps[row] = steps[row]
    return tuple(planned_steps), dict(checkpoint_interval=interval,
                                      checkpoint_cu_starts=torch.tensor(starts, dtype=torch.int32),
                                      checkpoint_requests=torch.tensor(requests, dtype=torch.int64))


def plan_qwen4_prefill_dispatch(lengths, histories, steps, *, is_chunk, indexed_restores,
                                prefill_tokens=LONG_PREFILL_TOKENS):
    """Keep a short batch of indexed restores on the indexed GDN path."""
    tokens = sum(lengths)
    use_indexed = 0 < tokens <= 48 and bool(indexed_restores) and all(indexed_restores)
    native_shape = not is_chunk and (0 < tokens <= 48 or tokens in prefill_tokens)
    planned, metadata = plan_qwen4_prefill_checkpoints(lengths, histories, steps, is_chunk=is_chunk,
                                                       prefill_tokens=prefill_tokens)
    metadata['use_indexed_gdn'] = use_indexed
    indexed_checkpoint = use_indexed or not native_shape or hopper_chunk_gdn() is None
    return planned, metadata, indexed_checkpoint


def is_qwen4_long_prefill(tokens: int) -> bool:
    """Select a complete, bounded prefill backed by the compact state plan."""
    if not 49 <= tokens < LONG_PREFILL_TOKENS.stop:
        return False
    manager = get_step_ctx_manager()
    context = manager.current_context() if manager is not None else None
    if context is None or context.is_decoding or context.is_chunk:
        return False
    return context.ssm_prefill_meta is not None and tokens in qwen4_prefill_tokens(context)
