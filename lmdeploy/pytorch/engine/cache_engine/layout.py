# Copyright (c) OpenMMLab. All rights reserved.
"""Default physical cache allocation and owning-pool metadata."""

import math
from dataclasses import dataclass
from typing import Protocol

import torch

from .schema import CacheTensorSpec


class BlockCacheLayout(Protocol):
    """Realize a physical block-cache allocation."""

    def allocate(self, num_blocks: int, device: torch.device | str) -> 'CacheAllocation':
        """Allocate physical kernel blocks on one device."""
        ...


@dataclass(frozen=True)
class CachePool:
    """Own one storage tensor used for cache movement and accounting."""

    tensor: torch.Tensor
    # Axis indexing independently movable entries: physical kernel pages for
    # block-cache pools or state slots for state-cache pools. Every other axis
    # forms the payload moved with one entry.
    entry_axis: int
    # Byte (offset, size) ranges within each entry's trailing payload.
    # None transfers the whole payload; () keeps the pool local. Outer rows
    # repeat these ranges. Allocation and local copies always own all bytes.
    transfer_ranges: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        if self.entry_axis < 0 or self.entry_axis >= self.tensor.dim():
            raise ValueError(f'entry_axis {self.entry_axis} is invalid for a {self.tensor.dim()}D cache pool.')

    @property
    def nbytes(self) -> int:
        """Return the number of owning storage bytes."""
        return self.tensor.numel() * self.tensor.element_size()


@dataclass(frozen=True)
class CacheAllocation:
    """Own cache pools and retain typed tensor views in cache-spec order."""

    pools: tuple[CachePool, ...]
    tensor_views: tuple[torch.Tensor, ...]

    @property
    def nbytes(self) -> int:
        """Count owning pools without double-counting cache views."""
        return sum(pool.nbytes for pool in self.pools)


def _packed_transfer_ranges(tensor_specs: tuple[CacheTensorSpec, ...]) -> tuple[tuple[int, int], ...] | None:
    """Coalesce adjacent Store payloads without changing the packed layout."""
    if all(spec.store_cacheable for spec in tensor_specs):
        return None

    ranges = []
    offset = 0
    for spec in tensor_specs:
        size = spec.desc.aligned_size
        if spec.store_cacheable and size:
            if ranges and ranges[-1][0] + ranges[-1][1] == offset:
                start, length = ranges[-1]
                ranges[-1] = (start, length + size)
            else:
                ranges.append((offset, size))
        offset += size
    return tuple(ranges)


@dataclass(frozen=True)
class PackedBlockCacheLayout:
    """Pack uniform-layer block-cache tensors into one owning pool."""

    tensor_specs: tuple[CacheTensorSpec, ...]
    num_layers: int

    def allocate(self, num_blocks: int, device: torch.device | str) -> CacheAllocation:
        """Realize the layout for a block count and device."""
        pool_size = sum(spec.desc.aligned_size for spec in self.tensor_specs)
        pool_tensor = torch.zeros((self.num_layers, num_blocks, pool_size), dtype=torch.uint8, device=device)

        tensor_views = []
        offset = 0
        for spec in self.tensor_specs:
            desc = spec.desc
            cache = pool_tensor[:, :, offset:offset + desc.size].view(desc.dtype)
            cache = cache.view((self.num_layers, num_blocks, *desc.shape))
            tensor_views.append(cache)
            offset += desc.aligned_size

        return CacheAllocation(pools=(CachePool(pool_tensor, entry_axis=1,
                                               transfer_ranges=_packed_transfer_ranges(self.tensor_specs)), ),
                               tensor_views=tuple(tensor_views))


@dataclass(frozen=True)
class RowBlockCacheLayout:
    """Give every row-scoped block-cache tensor its own compact-row pool."""

    tensor_specs: tuple[CacheTensorSpec, ...]

    def __post_init__(self):
        if any(spec.consumer_rows is None for spec in self.tensor_specs):
            raise ValueError('Row block layouts require consumer rows for every tensor spec.')

    def allocate(self, num_blocks: int, device: torch.device | str) -> CacheAllocation:
        """Realize the layout for a block count and device."""
        pools = []
        tensor_views = []
        for spec in self.tensor_specs:
            desc = spec.desc
            pool_tensor = torch.zeros((spec.num_rows, num_blocks, desc.aligned_size),
                                      dtype=torch.uint8,
                                      device=device)
            cache = pool_tensor[:, :, :desc.size].view(desc.dtype)
            cache = cache.view((spec.num_rows, num_blocks, *desc.shape))
            pools.append(CachePool(pool_tensor, entry_axis=1,
                                   transfer_ranges=None if spec.store_cacheable else ()))
            tensor_views.append(cache)

        return CacheAllocation(pools=tuple(pools), tensor_views=tuple(tensor_views))


@dataclass(frozen=True)
class ContiguousBlockCacheLayout:
    """Give every cache-tensor spec an independent contiguous tensor."""

    tensor_specs: tuple[CacheTensorSpec, ...]
    num_layers: int

    def allocate(self, num_blocks: int, device: torch.device | str) -> CacheAllocation:
        """Allocate contiguous cache tensors for one block count."""
        if not self.tensor_specs:
            empty = torch.empty((self.num_layers, num_blocks, 0), dtype=torch.uint8, device=device)
            return CacheAllocation(pools=(CachePool(empty, entry_axis=1), ), tensor_views=())

        pools = []
        tensor_views = []
        for spec in self.tensor_specs:
            num_rows = len(spec.consumer_rows) if spec.consumer_rows is not None else self.num_layers
            cache = torch.zeros((num_rows, num_blocks, *spec.desc.shape),
                                dtype=spec.desc.dtype,
                                device=device)
            pools.append(CachePool(cache, entry_axis=1,
                                   transfer_ranges=None if spec.store_cacheable else ()))
            tensor_views.append(cache)

        return CacheAllocation(pools=tuple(pools), tensor_views=tuple(tensor_views))


@dataclass(frozen=True)
class CompositeBlockCacheLayout:
    """Combine ordered child layouts into one allocation."""

    layouts: tuple[BlockCacheLayout, ...]

    def allocate(self, num_blocks: int, device: torch.device | str) -> CacheAllocation:
        """Allocate child layouts and preserve their cache-tensor order."""
        allocations = [layout.allocate(num_blocks, device) for layout in self.layouts]
        pools = tuple(pool for allocation in allocations for pool in allocation.pools)
        tensor_views = tuple(cache for allocation in allocations for cache in allocation.tensor_views)
        return CacheAllocation(pools=pools, tensor_views=tensor_views)


@dataclass(frozen=True)
class PackedStateCacheLayout:
    """Pack state-cache tensors behind one state-slot entry axis."""

    tensor_specs: tuple[CacheTensorSpec, ...]

    def allocate(self, num_caches: int, device: torch.device | str) -> CacheAllocation:
        """Realize the layout for a state-slot count and device."""
        if len(self.tensor_specs) == 0 or num_caches == 0:
            return CacheAllocation(pools=(), tensor_views=())

        pool_size = sum(spec.desc.aligned_size for spec in self.tensor_specs)
        pool_tensor = torch.zeros((num_caches, pool_size), dtype=torch.uint8, device=device)

        tensor_views = []
        offset = 0
        for spec in self.tensor_specs:
            desc = spec.desc
            cache = pool_tensor[:, offset:offset + desc.size].view(desc.dtype)
            cache = cache.view((num_caches, *desc.shape))
            if spec.layer_rows is not None:
                dims = list(range(cache.dim()))
                cache = cache.permute(1, 0, *dims[2:])
            tensor_views.append(cache)
            offset += desc.aligned_size

        return CacheAllocation(pools=(CachePool(pool_tensor, entry_axis=0,
                                               transfer_ranges=_packed_transfer_ranges(self.tensor_specs)), ),
                               tensor_views=tuple(tensor_views))


@dataclass(frozen=True)
class ContiguousStateCacheLayout:
    """Give every state-cache spec an independent contiguous tensor."""

    tensor_specs: tuple[CacheTensorSpec, ...]

    def allocate(self, num_caches: int, device: torch.device | str) -> CacheAllocation:
        """Allocate contiguous state tensors for one slot count."""
        if not self.tensor_specs or num_caches == 0:
            return CacheAllocation(pools=(), tensor_views=())

        pools = []
        tensor_views = []
        for spec in self.tensor_specs:
            if spec.layer_rows is None:
                cache_shape = (num_caches, *spec.desc.shape)
                entry_axis = 0
            else:
                assert spec.desc.shape[0] == spec.num_rows
                cache_shape = (spec.num_rows, num_caches, *spec.desc.shape[1:])
                entry_axis = 1
            cache = torch.zeros(cache_shape, dtype=spec.desc.dtype, device=device)
            pools.append(CachePool(cache, entry_axis=entry_axis,
                                   transfer_ranges=None if spec.store_cacheable else ()))
            tensor_views.append(cache)
        return CacheAllocation(pools=tuple(pools), tensor_views=tuple(tensor_views))


# Minimum byte alignment required by TMA load/store paths.
TMA_ALIGNMENT_BYTES = 16


def check_tma_16b_alignment(*values: int,
                            tensors: tuple[torch.Tensor, ...] = (),
                            page_axis: int = 0) -> None:
    """Validate byte offsets, strides, and tensor layouts for TMA paths.

    Runtime guard immune to ``python -O``: any integer byte value that is not
    16B aligned raises ``ValueError``; any supplied non-meta, non-empty tensor
    must carry a 16B-aligned base address and 16B-aligned page stride.
    """
    for value in values:
        if value % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'Byte value {value} is not {TMA_ALIGNMENT_BYTES}B aligned.')
    for tensor in tensors:
        if tensor.is_meta or tensor.numel() == 0:
            continue
        if tensor.data_ptr() % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'Tensor base address is not {TMA_ALIGNMENT_BYTES}B aligned.')
        if (tensor.stride(page_axis) * tensor.element_size()) % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f'Tensor page-axis {page_axis} stride is not {TMA_ALIGNMENT_BYTES}B aligned.')


@dataclass(frozen=True)
class PageMajorLayoutDescriptor:
    """Describe the page-major byte addressing of one KV pool view."""

    num_layers: int
    page_bytes: int
    layer_stride_bytes: int
    spec_offsets: tuple[int, ...]
    spec_names: tuple[str, ...]
    # Byte offset of the KV page view inside the owning pool: 0 in standalone
    # mode, one unified block in Scheme A unified mode (permanent zero block).
    kv_base_offset_bytes: int = 0
    # Unified block size B; defaults to page_bytes in standalone mode.
    block_bytes: int = 0
    is_page_major: bool = True


@dataclass(frozen=True)
class PageMajorBlockCacheLayout:
    """Lay uniform-layer block-cache tensors out one physical page at a time.

    Page p occupies byte range ``[p * page_bytes, (p + 1) * page_bytes)``;
    layer l starts at ``l * layer_stride_bytes``. The owning pool is a flat
    uint8 buffer whose KV page view starts at ``kv_base_offset_bytes`` (0 in
    standalone mode, one unified block in Scheme A unified mode).
    """

    tensor_specs: tuple[CacheTensorSpec, ...]
    num_layers: int
    kv_base_offset_bytes: int = 0
    block_bytes: int | None = None

    def __post_init__(self):
        if self.num_layers < 0:
            raise ValueError(f'num_layers must be non-negative, got {self.num_layers}.')
        if self.tensor_specs and self.num_layers == 0:
            raise ValueError('num_layers must be positive when tensor specs are supplied.')
        if any(spec.per_row_contiguous for spec in self.tensor_specs):
            raise ValueError('Per-row-contiguous specs (DSA/V4 packed index, FP8 compressed '
                             'caches) cannot enter the page-major pool.')
        if any(spec.consumer_rows is not None for spec in self.tensor_specs):
            raise ValueError('Only uniform-layer KV specs may enter the page-major pool.')

        layer_stride_bytes = sum(spec.desc.aligned_size for spec in self.tensor_specs)
        page_bytes = self.num_layers * layer_stride_bytes
        if self.kv_base_offset_bytes < 0:
            raise ValueError('kv_base_offset_bytes must be non-negative.')
        check_tma_16b_alignment(self.kv_base_offset_bytes)
        if self.tensor_specs and page_bytes > 0:
            check_tma_16b_alignment(layer_stride_bytes, page_bytes)
            offset = 0
            for spec in self.tensor_specs:
                itemsize = spec.desc.dtype.itemsize
                if offset % TMA_ALIGNMENT_BYTES != 0:
                    raise ValueError(f'{spec.name} intra-layer byte offset {offset} is not '
                                     f'{TMA_ALIGNMENT_BYTES}B aligned.')
                if offset % itemsize != 0:
                    raise ValueError(f'{spec.name} intra-layer byte offset {offset} is not '
                                     f'{itemsize}B (dtype) aligned.')
                offset += spec.desc.aligned_size
        if self.block_bytes is not None:
            if self.block_bytes <= 0:
                raise ValueError('block_bytes must be positive.')
            check_tma_16b_alignment(self.block_bytes)
            if page_bytes > 0 and self.block_bytes % page_bytes != 0:
                raise ValueError(f'block_bytes {self.block_bytes} must be a multiple of '
                                 f'page_bytes {page_bytes}.')

    @property
    def layer_stride_bytes(self) -> int:
        """Return one layer's byte span inside one physical page."""
        return sum(spec.desc.aligned_size for spec in self.tensor_specs)

    @property
    def page_bytes(self) -> int:
        """Return one physical page's byte span across all layers."""
        return self.num_layers * self.layer_stride_bytes

    @property
    def descriptor(self) -> PageMajorLayoutDescriptor:
        """Return the frozen byte-addressing descriptor for this layout."""
        return PageMajorLayoutDescriptor(
            num_layers=self.num_layers,
            page_bytes=self.page_bytes,
            layer_stride_bytes=self.layer_stride_bytes,
            spec_offsets=tuple(self._spec_offsets()),
            spec_names=tuple(spec.name for spec in self.tensor_specs),
            kv_base_offset_bytes=self.kv_base_offset_bytes,
            block_bytes=(self.block_bytes if self.block_bytes is not None else self.page_bytes),
            is_page_major=True)

    def _spec_offsets(self):
        """Yield each spec's byte offset inside one layer."""
        offset = 0
        for spec in self.tensor_specs:
            yield offset
            offset += spec.desc.aligned_size

    def build_kv_views(self, kv_pool_bytes: torch.Tensor, num_blocks: int) -> tuple[torch.Tensor, ...]:
        """Build typed (num_layers, num_blocks, *shape) views on the page-major
        pool."""
        if not kv_pool_bytes.is_contiguous() or kv_pool_bytes.dtype != torch.uint8:
            raise ValueError('kv_pool_bytes must be a contiguous uint8 tensor.')
        if tuple(kv_pool_bytes.shape) != (num_blocks, self.page_bytes):
            raise ValueError(f'kv_pool_bytes shape {tuple(kv_pool_bytes.shape)} does not match '
                             f'({num_blocks}, {self.page_bytes}).')
        check_tma_16b_alignment(tensors=(kv_pool_bytes, ), page_axis=0)

        views = []
        for spec, spec_offset_bytes in zip(self.tensor_specs, self._spec_offsets()):
            desc = spec.desc
            itemsize = desc.dtype.itemsize
            if self.page_bytes % itemsize != 0 or self.layer_stride_bytes % itemsize != 0:
                raise ValueError(f'Page or layer byte spans are not {itemsize}B aligned for '
                                 f'{spec.name}.')
            layer_stride_elems = self.layer_stride_bytes // itemsize
            page_stride_elems = self.page_bytes // itemsize
            inner_strides = []
            stride = 1
            for dim in reversed(desc.shape):
                inner_strides.append(stride)
                stride *= dim
            inner_strides.reverse()
            strides = (layer_stride_elems, page_stride_elems, *inner_strides)
            shape = (self.num_layers, num_blocks, *desc.shape)
            flat = kv_pool_bytes.view(desc.dtype)
            view = torch.as_strided(flat, shape, strides,
                                    flat.storage_offset() + spec_offset_bytes // itemsize)
            if not (view.is_meta or view.numel() == 0):
                check_tma_16b_alignment(self.layer_stride_bytes, tensors=(view, ), page_axis=1)
            views.append(view)
        return tuple(views)

    def allocate_with_backing(self, num_blocks: int,
                              device: torch.device | str) -> tuple[torch.Tensor, CacheAllocation]:
        """Allocate one zeroed uint8 backing buffer and its typed KV views.

        The returned backing buffer spans ``kv_base_offset_bytes`` bytes of
        unified-pool headroom (Scheme A zero block) followed by the page-major
        KV page range.
        """
        page_bytes = self.page_bytes
        raw_pool = torch.zeros(self.kv_base_offset_bytes + num_blocks * page_bytes,
                               dtype=torch.uint8,
                               device=device)
        kv_pool_bytes = raw_pool[self.kv_base_offset_bytes:].view(num_blocks, page_bytes)
        kv_views = self.build_kv_views(kv_pool_bytes, num_blocks)
        pool = CachePool(kv_pool_bytes,
                         entry_axis=0,
                         transfer_ranges=_packed_transfer_ranges(self.tensor_specs))
        return raw_pool, CacheAllocation(pools=(pool, ), tensor_views=kv_views)

    def allocate(self, num_blocks: int, device: torch.device | str) -> CacheAllocation:
        """Realize the layout for a block count and device."""
        return self.allocate_with_backing(num_blocks, device)[1]


def build_unified_state_view(raw_pool: torch.Tensor,
                             *,
                             g_bytes: int,
                             slot_shape: tuple[int, ...],
                             dtype: torch.dtype,
                             num_units: int,
                             intra_slot_offset_bytes: int = 0) -> torch.Tensor:
    """Build a typed (num_units, *slot_shape) view over one unified pool.

    Unit id u starts at byte ``u * g_bytes + intra_slot_offset_bytes``; slot 0
    of every family is the permanent zero block (Scheme A).
    """
    if raw_pool.dtype != torch.uint8:
        raise ValueError('raw_pool must be a uint8 tensor.')
    if not raw_pool.is_contiguous():
        raise ValueError('raw_pool must be contiguous.')
    if g_bytes < TMA_ALIGNMENT_BYTES or g_bytes % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(f'g_bytes {g_bytes} must be at least {TMA_ALIGNMENT_BYTES} and '
                         f'{TMA_ALIGNMENT_BYTES}B aligned.')
    if intra_slot_offset_bytes < 0 or intra_slot_offset_bytes % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(f'intra_slot_offset_bytes {intra_slot_offset_bytes} must be non-negative '
                         f'and {TMA_ALIGNMENT_BYTES}B aligned.')
    if g_bytes % dtype.itemsize != 0:
        raise ValueError(f'g_bytes {g_bytes} is not {dtype.itemsize}B (dtype) aligned.')
    if intra_slot_offset_bytes % dtype.itemsize != 0:
        raise ValueError(f'intra_slot_offset_bytes {intra_slot_offset_bytes} is not '
                         f'{dtype.itemsize}B (dtype) aligned.')
    if not (raw_pool.is_meta or raw_pool.numel() == 0):
        if raw_pool.data_ptr() % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'State pool base address is not {TMA_ALIGNMENT_BYTES}B aligned.')
    if raw_pool.numel() % dtype.itemsize != 0:
        raise ValueError(f'raw_pool byte size {raw_pool.numel()} is not a multiple of '
                         f'{dtype.itemsize}B (dtype).')
    slot_bytes = math.prod(slot_shape) * dtype.itemsize
    if num_units > 0:
        required = (num_units - 1) * g_bytes + intra_slot_offset_bytes + slot_bytes
        if required > raw_pool.numel():
            raise ValueError(f'State view needs {required} bytes; raw_pool holds {raw_pool.numel()}.')

    inner_strides = []
    stride = 1
    for dim in reversed(slot_shape):
        inner_strides.append(stride)
        stride *= dim
    inner_strides.reverse()
    flat = raw_pool.view(dtype)
    view = torch.as_strided(flat, (num_units, *slot_shape),
                            (g_bytes // dtype.itemsize, *inner_strides),
                            flat.storage_offset() + intra_slot_offset_bytes // dtype.itemsize)
    if not (view.is_meta or view.numel() == 0):
        check_tma_16b_alignment(g_bytes, tensors=(view, ), page_axis=0)
    return view
