# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper BF16 Self-MUDD scoring, source mixing and residual writeback."""
from __future__ import annotations

import torch

from .hopper_large_plans import LargeRowInnerPlan, LargeRowPlan, prepare_prefill_layout
from .hopper_small_plans import (
    FourOutputBfloatPlan,
    FourOutputPlan,
    SingleOutputPrefetchPlan,
    SmallRowPlan,
)

__all__ = ['prepare_prefill_layout', 'self_mudd']

_LARGE_ROW_WORK_THRESHOLD = 132


def self_mudd(current, history, weights, clock, *, phase='decode', prepare_only=False):
    """Mix ``history`` and ``current`` into four BF16 Self-MUDD output streams.

    Computes per-token inverse RMS on ``current``, projects through
    ``router_w1 -> GELU -> router_w2``, adds ``static_weight``, and applies
    softmax along the source dimension (``sources = (*history, current)``).
    Each source is normalized with its own inverse RMS before mixing:

    - For ``S == 2``, routing probabilities are rounded to BF16 prior to mixing.
    - For ``S == 4``, output inverse RMS is computed from the unrounded weighted
      sum before rounding the sum to BF16 and applying ``post_norm``.
    - Every output stream adds the residual ``current``. Stage-final layers
      (``R == 1``) compute one stream and return four references to it.

    With ``prepare_only=True``, returns the zero-argument callable plan bound to
    the supplied tensor addresses for repeated execution or benchmarking.
    """
    row_count = current.shape[0]
    output_count, source_count = weights['static_weight'].shape

    # Contiguous 16-byte-aligned tensors are read directly. Strided or unaligned
    # inputs allocate one staging buffer refreshed before every invocation so
    # CUDA graph replays still read fresh activations.
    copies_before_run = []
    kernel_inputs = []
    for source in (current, *history):
        if source.is_contiguous() and source.data_ptr() % 16 == 0:
            kernel_inputs.append(source)
        else:
            buffer = torch.empty(source.shape, dtype=source.dtype, device=source.device)
            copies_before_run.append((source, buffer))
            kernel_inputs.append(buffer)
    kernel_current, *kernel_history = kernel_inputs
    kernel_history = tuple(kernel_history)

    # Dispatch by total (rows * output roles): above 132 use the large-row plan
    # (fused mid-size kernels for M<=512, two-phase router + mix for larger M).
    if row_count * output_count > _LARGE_ROW_WORK_THRESHOLD:
        inner = LargeRowInnerPlan(kernel_current, kernel_history, weights, clock)
        plan = LargeRowPlan(inner, weights['prefill_layout'])
    elif output_count == 4 and source_count >= 4:
        # Small-row ordinary S=4/S=5 layers: one role/CTA with exact packed BF16 expansion.
        plan = FourOutputBfloatPlan(kernel_current, kernel_history, weights, clock)
    elif output_count == 4:
        # Pair two adjacent output roles per CTA for decode S=3/R=4 at M=32 or concept M=8.
        pair_outputs = phase == 'decode' and source_count == 3 and (
            row_count == 32 or (clock == 'concept' and row_count == 8)
        )
        plan = FourOutputPlan(
            kernel_current,
            kernel_history,
            weights,
            clock,
            roles_per_cta=2 if pair_outputs else 1,
        )
    elif output_count == 1 and source_count >= 5:
        # Five-source stage final (R=1): prefetch W1 while current inverse RMS settles.
        plan = SingleOutputPrefetchPlan(kernel_current, kernel_history, weights, clock, early=True)
    else:
        # Remaining small shape (text S=3 stage final): one CTA per row, shared 4-tuple alias.
        plan = SmallRowPlan(kernel_current, kernel_history, weights, clock)

    if copies_before_run:
        def run():
            for source, buffer in copies_before_run:
                buffer.copy_(source)
            return plan()
    else:
        run = plan
    return run if prepare_only else run()
