# Copyright (c) OpenMMLab. All rights reserved.
"""Runtime guards for page-major unified block pools (PR-B).

All checks are explicit ``if ...: raise ValueError(...)`` guards immune to
``python -O`` / ``NDEBUG``. Guards take primitive int parameters and never
import the paging block pool, keeping ``cache_engine`` self-contained.
"""

from collections.abc import Sequence

import torch

from .layout import TMA_ALIGNMENT_BYTES, CacheAllocation
from .schema import CacheTensorSpec


def assert_page_major_specs_eligible(tensor_specs: Sequence[CacheTensorSpec],
                                     *,
                                     device_type: str = 'cuda') -> None:
    """Reject specs and devices that cannot enter the page-major pool."""
    if device_type != 'cuda':
        raise ValueError(f'Page-major pools require CUDA devices, got {device_type!r}.')
    for spec in tensor_specs:
        if spec.per_row_contiguous:
            raise ValueError(f'{spec.name} is per-row contiguous (DSA/V4 packed index or FP8 '
                             'compressed cache) and cannot enter the page-major pool.')
        if spec.consumer_rows is not None:
            raise ValueError(f'{spec.name} binds consumer rows; only uniform-layer KV specs may '
                             'enter the page-major pool.')


def assert_flatten_kv_cache_strided_compatible(k_caches: torch.Tensor,
                                               v_caches: torch.Tensor,
                                               *,
                                               kv_layout: str = 'bshd') -> None:
    """Validate page-major KV tensors before handing them to flatten kernels.

    Inner (s, h, d) axes must be contiguous within each physical page, stride(d) must be 1, and each page stride must be
    16B aligned. MLA caches with a zero-size value head dim skip strict value inner-axis checks.
    """
    if kv_layout not in ('bshd', 'bhsd'):
        raise ValueError(f'Unsupported kv_layout {kv_layout!r}.')
    inner_axes = (1, 2, 3)
    for name, cache in (('k_caches', k_caches), ('v_caches', v_caches)):
        if cache.dim() != 4:
            raise ValueError(f'{name} must be 4D, got {cache.dim()}D.')
        if cache.size(inner_axes[-1]) == 0:
            # MLA zero head-dim value cache: only the page stride carries data.
            continue
        if cache.stride(inner_axes[-1]) != 1:
            raise ValueError(f'{name} head-dim stride must be 1.')
        expected = 1
        for axis in reversed(inner_axes):
            if cache.stride(axis) != expected:
                raise ValueError(f'{name} inner axes {inner_axes} must be contiguous within '
                                 'each page.')
            expected *= cache.size(axis)
        if (cache.stride(0) * cache.element_size()) % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'{name} page stride is not {TMA_ALIGNMENT_BYTES}B aligned.')


def resolve_page_table_width(num_logical_blocks: int,
                             block_size: int,
                             kernel_block_size: int,
                             *,
                             unified_mode: bool) -> int:
    """Resolve the kernel page-table width for one logical block count.

    In unified mode logical blocks expand to physical kernel pages so the
    page-table width matches the expanded ``block_offsets``; off mode returns
    the logical width unchanged.
    """
    if block_size <= 0 or kernel_block_size <= 0:
        raise ValueError('block_size and kernel_block_size must be positive.')
    if block_size % kernel_block_size != 0:
        raise ValueError(f'block_size {block_size} must be a multiple of kernel_block_size '
                         f'{kernel_block_size}.')
    if num_logical_blocks < 0:
        raise ValueError('num_logical_blocks must be non-negative.')
    if unified_mode:
        return num_logical_blocks * (block_size // kernel_block_size)
    return num_logical_blocks


def assert_no_separate_checkpoint_pool(runtime_pool: torch.Tensor,
                                       checkpoint_pool: torch.Tensor | None,
                                       *,
                                       unified_mode: bool = False) -> None:
    """Forbid separate checkpoint pools that alias or accompany the runtime
    pool."""
    if checkpoint_pool is None:
        return
    if unified_mode:
        raise ValueError('Unified pools must not carry a separate checkpoint pool.')
    if (checkpoint_pool.untyped_storage().data_ptr() == runtime_pool.untyped_storage().data_ptr()
            and checkpoint_pool.untyped_storage().data_ptr() != 0):
        raise ValueError('Separate checkpoint and runtime pools must not share storage.')


def assert_num_gpu_blocks_page_semantics(num_gpu_blocks: int,
                                         *,
                                         kv_view_pages: int,
                                         kernel_blocks_per_logical_block: int = 1,
                                         pages_per_unified_block: int | None = None,
                                         unified_mode: bool = False) -> None:
    """Assert ``num_gpu_blocks`` stays a physical-page count across
    consumers."""
    if kernel_blocks_per_logical_block <= 0:
        raise ValueError('kernel_blocks_per_logical_block must be positive.')
    if num_gpu_blocks * kernel_blocks_per_logical_block != kv_view_pages:
        raise ValueError(f'num_gpu_blocks {num_gpu_blocks} x '
                         f'kernel_blocks_per_logical_block {kernel_blocks_per_logical_block} '
                         f'does not match kv_view_pages {kv_view_pages}.')
    if unified_mode:
        if pages_per_unified_block is None or pages_per_unified_block < 1:
            raise ValueError('Unified mode requires pages_per_unified_block >= 1.')
        if kv_view_pages % pages_per_unified_block != 0:
            raise ValueError(f'kv_view_pages {kv_view_pages} must be a multiple of '
                             f'pages_per_unified_block {pages_per_unified_block}.')


def assert_zero_block_reservation(raw_pool: torch.Tensor,
                                  kv_allocation: CacheAllocation,
                                  *,
                                  block_bytes: int,
                                  num_reserved_gpu_blocks: int) -> None:
    """Check the Scheme A zero-block contract between Block 0 and KV pages."""
    if num_reserved_gpu_blocks < 1:
        raise ValueError('Unified pools must reserve at least one GPU block (KV page 0 dummy '
                         'sink).')
    if block_bytes <= 0:
        raise ValueError('block_bytes must be positive.')
    if block_bytes % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(f'block_bytes {block_bytes} is not {TMA_ALIGNMENT_BYTES}B aligned.')
    if len(kv_allocation.pools) != 1:
        raise ValueError('Zero-block reservation expects exactly one KV pool.')
    kv_pool = kv_allocation.pools[0].tensor
    expected_bytes = block_bytes + kv_pool.numel() * kv_pool.element_size()
    if raw_pool.numel() != expected_bytes:
        raise ValueError(f'raw_pool holds {raw_pool.numel()} bytes; expected zero block '
                         f'({block_bytes}) plus KV pages ({expected_bytes}).')
    if raw_pool.device.type != 'meta':
        if kv_pool.data_ptr() != raw_pool.data_ptr() + block_bytes:
            raise ValueError('KV page range must start immediately after the zero block; '
                             'Block 0 and KV pages must be strictly disjoint.')
        if torch.count_nonzero(raw_pool[:block_bytes]) != 0:
            raise ValueError('Zero block (Block 0) must stay all-zero.')
