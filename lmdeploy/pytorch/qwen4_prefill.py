# Copyright (c) OpenMMLab. All rights reserved.
"""Dispatch bounds for Qwen4's measured Hopper long-prefill arithmetic."""

from .model_inputs import get_step_ctx_manager

LONG_PREFILL_TOKENS = range(512, 4353)


def is_qwen4_long_prefill(tokens: int) -> bool:
    """Select a complete, bounded prefill backed by the compact state plan."""
    if tokens not in LONG_PREFILL_TOKENS:
        return False
    manager = get_step_ctx_manager()
    context = manager.current_context() if manager is not None else None
    if context is None or context.is_decoding or context.is_chunk:
        return False
    prefill = context.ssm_prefill_meta
    return prefill is not None and not prefill.needs_interior_checkpoint
