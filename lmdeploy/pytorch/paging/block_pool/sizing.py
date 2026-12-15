# Copyright (c) OpenMMLab. All rights reserved.
"""Unified block pool sizing rules (DESIGN.md v8 §3.1 / §3.6).

Pure functions: no torch, no device queries. Off-mode behavior is untouched
(the unified entry points are only called on the unified path).
"""
from lmdeploy.utils import get_logger

__all__ = ['unified_pool_budget_bytes', 'compute_unified_num_gpu_blocks',
           'check_pinned_num_gpu_blocks_floor']

logger = get_logger('lmdeploy')

_MIN_BLOCKS_ENGINE_GATE = 16


def unified_pool_budget_bytes(free_bytes: int, state_reserve_bytes: int, cache_max_entry_count: float) -> int:
    """Unified pool bytes: what off mode would spend on KV *plus* its separate
    state pool (DESIGN §3.6: state slots live inside the shared pool).

    Off mode sizes KV as ``(free - state_reserve) * entry_count`` and keeps the
    state pool outside that budget. The unified pool must therefore be
    ``(free - state_reserve) * entry_count + state_reserve``: with a bare
    ``free * entry_count`` the pool is only ~20% larger while every running
    request still carves its state slot out of it, so small budgets let state
    dominate and resident tokens drop below off mode (L3 saturation gate).

    When ``free_bytes < state_reserve_bytes`` the off-mode fixed state pool
    does not fit in free memory at all; the unified pool then degrades to the
    entire free memory (state slots are allocated on demand inside the pool),
    so the result is clamped to ``free_bytes``.
    """
    if free_bytes < 0:
        raise ValueError(f'free_bytes must be non-negative, got {free_bytes}.')
    if state_reserve_bytes < 0:
        raise ValueError(f'state_reserve_bytes must be non-negative, got {state_reserve_bytes}.')
    if not 0 < cache_max_entry_count <= 1:
        raise ValueError(f'cache_max_entry_count must be in (0, 1], got {cache_max_entry_count}.')
    return min(free_bytes,
               int((free_bytes - state_reserve_bytes) * cache_max_entry_count) + state_reserve_bytes)


def compute_unified_num_gpu_blocks(available_bytes: int,
                                   page_bytes: int,
                                   pages_per_block: int,
                                   *,
                                   num_state_families: int,
                                   explicit_num_gpu_blocks: int = 0) -> int:
    """Compute ``num_gpu_blocks`` (page count) for the unified pool.

    Auto sizing: deduct one zero block first, then floor to whole unified
    blocks. Explicit pinning is rounded down to a multiple of
    ``pages_per_block`` with an info log; rounding to zero raises.
    """
    if pages_per_block <= 0:
        raise ValueError(f'pages_per_block must be positive, got {pages_per_block}.')
    if page_bytes <= 0:
        raise ValueError(f'page_bytes must be positive, got {page_bytes}.')
    if available_bytes < 0:
        raise ValueError(f'available_bytes must be non-negative, got {available_bytes}.')
    if num_state_families < 0:
        raise ValueError(f'num_state_families must be non-negative, got {num_state_families}.')

    block_bytes = pages_per_block * page_bytes
    # Minimum allocatable blocks: one KV block + one per state family, so
    # N_B = 1 + num_allocatable >= 1 + num_state_families + 1.
    min_allocatable_blocks = num_state_families + 1

    if explicit_num_gpu_blocks < 0:
        raise ValueError(f'num_gpu_blocks must be >= 0, got {explicit_num_gpu_blocks}.')

    if explicit_num_gpu_blocks > 0:
        rounded = (explicit_num_gpu_blocks // pages_per_block) * pages_per_block
        if rounded == 0:
            raise ValueError(f'num_gpu_blocks={explicit_num_gpu_blocks} rounds down to 0 pages '
                             f'with unified block size {block_bytes} bytes '
                             f'({pages_per_block} pages per unified block, B/页={pages_per_block}). '
                             'Increase num_gpu_blocks or unset it for auto sizing.')
        if rounded != explicit_num_gpu_blocks:
            logger.info('Rounding pinned num_gpu_blocks down to a multiple of the unified '
                        f'block: {explicit_num_gpu_blocks} -> {rounded} pages '
                        f'({pages_per_block} pages per unified block).')
        if rounded // pages_per_block < min_allocatable_blocks:
            raise ValueError(f'num_gpu_blocks={explicit_num_gpu_blocks} yields only '
                             f'{rounded // pages_per_block} unified blocks; the unified pool needs '
                             f'at least {min_allocatable_blocks} (1 KV block + '
                             f'{num_state_families} state families, plus the zero block).')
        return rounded

    # Auto sizing (explicit_num_gpu_blocks == 0): deduct the zero block, then
    # floor to whole unified blocks.
    usable_bytes = available_bytes - block_bytes
    if usable_bytes < min_allocatable_blocks * block_bytes:
        raise RuntimeError(
            'Insufficient GPU memory for the unified block pool: '
            f'{available_bytes} bytes available, one zero block of {block_bytes} bytes plus '
            f'{min_allocatable_blocks} more unified blocks required '
            f'(page_bytes={page_bytes}, pages_per_block={pages_per_block}).')
    num_allocatable_blocks = usable_bytes // block_bytes
    return num_allocatable_blocks * pages_per_block


def check_pinned_num_gpu_blocks_floor(num_gpu_blocks: int,
                                      *,
                                      pages_per_block: int | None = None,
                                      unified: bool = False) -> None:
    """Mirror the ``engine_checker`` <16 gate for pinned pool sizes.

    Off mode: identical semantics to ``engine_checker.py`` (<16 rejects).
    Unified mode: a pinned value that rounds down to zero unified blocks, or
    below the same 16-page floor, is rejected cleanly here so startup fails
    with a clear message instead of deep inside the engine.
    """
    if num_gpu_blocks <= 0:
        return
    if not unified:
        if num_gpu_blocks < _MIN_BLOCKS_ENGINE_GATE:
            raise ValueError(f'num_gpu_blocks should be greater than '
                             f'{_MIN_BLOCKS_ENGINE_GATE - 1}, but got {num_gpu_blocks}. '
                             'Set num_gpu_blocks to 0 to automatically determine the number '
                             'of GPU blocks based on the model size and device memory.')
        return

    if pages_per_block is None or pages_per_block <= 0:
        raise ValueError(f'unified mode requires pages_per_block, got {pages_per_block}.')
    rounded_blocks = num_gpu_blocks // pages_per_block
    if rounded_blocks == 0:
        raise ValueError(f'num_gpu_blocks={num_gpu_blocks} rounds down to 0 unified blocks '
                         f'({pages_per_block} pages per unified block). Increase num_gpu_blocks '
                         'or unset it for auto sizing.')
    if num_gpu_blocks < _MIN_BLOCKS_ENGINE_GATE:
        raise ValueError(f'num_gpu_blocks={num_gpu_blocks} is below the minimum of '
                         f'{_MIN_BLOCKS_ENGINE_GATE} pages. Set num_gpu_blocks to 0 to '
                         'automatically determine the number of GPU blocks based on the model '
                         'size and device memory.')
