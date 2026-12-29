# Copyright (c) OpenMMLab. All rights reserved.
"""Dispatch and prefill checkpoint planning for Qwen4."""

from inspect import signature
from itertools import accumulate
from math import gcd

import torch

from .backends import get_backend
from .model_inputs import get_step_ctx_manager

LONG_PREFILL_TOKENS = range(1, 16385)
MULTIMODAL_PREFILL_TOKENS = LONG_PREFILL_TOKENS


def qwen4_prefill_tokens(context=None):
    """Return the native prefill range for Qwen4."""
    return LONG_PREFILL_TOKENS


def hopper_chunk_gdn():
    """Return truthy capability when the active backend supports native packed GDN prefill."""
    return get_backend().supports_native_chunk_gdn() or None


def _supports_periodic_checkpoints():
    """Check whether the active backend supports periodic interior GDN checkpoints."""
    scan = hopper_chunk_gdn()
    if scan is True:
        return get_backend().supports_gdn_periodic_checkpoints()
    if not callable(scan):
        return False
    required = {'state_checkpoints', 'checkpoint_cu_starts', 'checkpoint_every_n_tokens'}
    return required <= signature(scan).parameters.keys()


def plan_qwen4_prefill_checkpoints(lengths, histories, steps, *, is_chunk, prefill_tokens=LONG_PREFILL_TOKENS):
    """Plan native periodic checkpoint exports without changing packed prefill.

    The native scan exports every N tokens using at most one FP32 scratch row
    per input row in the batch. When a common period exceeds that budget, keep
    the largest compatible subset within budget rather than dropping all rows.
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

    nonzero = sorted({offset for offset in offsets if offset})
    candidates: set[int] = set()
    for offset in nonzero:
        candidates.update(gcd(offset, prev) for prev in tuple(candidates))
        candidates.add(offset)
    chosen_interval = None
    chosen_starts = None
    best_score = (-1, -1)
    for interval in sorted(candidates):
        starts = list(accumulate((length // interval for length in lengths), initial=0))
        if starts[-1] <= len(lengths):
            matched = sum(1 for o in offsets if o and o % interval == 0)
            score = (matched, interval)
            if score > best_score:
                best_score = score
                chosen_interval = interval
                chosen_starts = starts
    if chosen_interval is None:
        return final_steps, {}

    requests = [-1] * chosen_starts[-1]
    planned_steps = list(final_steps)
    for row, offset in enumerate(offsets):
        if offset and offset % chosen_interval == 0:
            requests[chosen_starts[row] + offset // chosen_interval - 1] = row
            planned_steps[row] = steps[row]
    return tuple(planned_steps), dict(checkpoint_interval=chosen_interval,
                                      checkpoint_cu_starts=torch.tensor(chosen_starts, dtype=torch.int32),
                                      checkpoint_requests=torch.tensor(requests, dtype=torch.int64))


def plan_qwen4_prefill_dispatch(lengths, histories, steps, *, is_chunk, indexed_restores,
                                prefill_tokens=LONG_PREFILL_TOKENS):
    """Select native or indexed GDN prefill dispatch and checkpoint plan."""
    tokens = sum(lengths)
    use_indexed = (
        0 < tokens <= 48
        and bool(indexed_restores)
        and any(indexed_restores)
        and all(ir or h == 0 for ir, h in zip(indexed_restores, histories, strict=True))
    )
    native_available = _supports_periodic_checkpoints() or hopper_chunk_gdn() is not None
    native_shape = not is_chunk and tokens in prefill_tokens
    if native_available and native_shape and not use_indexed:
        planned, metadata = plan_qwen4_prefill_checkpoints(lengths, histories, steps, is_chunk=is_chunk,
                                                           prefill_tokens=prefill_tokens)
    else:
        planned, metadata = steps, {}
    metadata['use_indexed_gdn'] = use_indexed
    indexed_checkpoint = use_indexed or not native_shape or not native_available
    return planned, metadata, indexed_checkpoint


def is_qwen4_long_prefill(tokens: int) -> bool:
    """Select bounded prefill backed by the compact state plan (including chunks)."""
    if tokens <= 0:
        return False
    manager = get_step_ctx_manager()
    context = manager.current_context() if manager is not None else None
    if context is None or context.is_decoding:
        return False
    return context.ssm_prefill_meta is not None
