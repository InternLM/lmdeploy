# Copyright (c) OpenMMLab. All rights reserved.
"""State-cache allocation and slot lifecycle."""

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from operator import index as as_index

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.utils import get_logger

from ...config import CacheConfig, ModelConfig, SSMStateCapacity, StateCacheSpec
from ...kv_connector.base import KVCachePool
from .layout import CacheAllocation, CachePool, PackedStateCacheLayout
from .schema import CacheTensorSpec, build_state_cache_tensor_specs
from .view import NamedCacheView

logger = get_logger('lmdeploy')


def _allocate_state_caches(tensor_specs: Sequence[CacheTensorSpec], num_caches: int,
                           device: torch.device | str) -> CacheAllocation:
    """Realize state-cache tensor specs through the selected backend layout."""
    layout = get_backend().get_cache_backend().build_state_layout(tensor_specs)
    return layout.allocate(num_caches=num_caches, device=device)


def _allocate_state_cache_groups(tensor_specs: Sequence[CacheTensorSpec],
                                 state_specs: Sequence[StateCacheSpec] | None,
                                 num_caches: int,
                                 device: torch.device | str) -> tuple[CacheAllocation, tuple[CachePool, ...]]:
    """Keep runtime-only state out of physical checkpoint-copy pools."""
    checkpoint_flags = [spec.prefix_checkpoint for spec in state_specs] if state_specs else [True] * len(tensor_specs)
    if all(checkpoint_flags):
        allocation = _allocate_state_caches(tensor_specs, num_caches, device)
        return allocation, allocation.pools

    # Packed layouts copy owning pools, not named views. Partition before
    # layout construction, then restore the model-facing declaration order.
    views = [None] * len(tensor_specs)
    pools = []
    checkpoint_pools = ()
    for checkpoint in (True, False):
        indices = [i for i, flag in enumerate(checkpoint_flags) if flag == checkpoint]
        if not indices:
            continue
        allocation = _allocate_state_caches([tensor_specs[i] for i in indices], num_caches, device)
        pools.extend(allocation.pools)
        if checkpoint:
            checkpoint_pools = allocation.pools
        for i, view in zip(indices, allocation.tensor_views):
            views[i] = view
    return CacheAllocation(pools=tuple(pools), tensor_views=tuple(views)), checkpoint_pools


class SSMStatePlan:
    """Compile compact-unit and request-private auxiliary layouts once.

    Callers must supply explicit *single-boundary* declarations, never legacy ring shapes. Model/backend capability
    selection remains outside this plan. Both allocations use the existing backend layout and owning-byte accounting;
    auxiliary entries are indexed by request slots, not compact unit IDs. The model storage contract wires this plan to
    indexed execution; non-indexed model consumers retain their existing allocation.
    """

    @classmethod
    def from_model_config(cls, model_config: ModelConfig, capacity: SSMStateCapacity) -> 'SSMStatePlan':
        """Select declared single-boundary shapes, never guess legacy ring
        axes.

        Stateless target/draft models retain zero resources on every backend. Stateful unknown models/backends keep
        their legacy path unless a caller explicitly requests this plan, in which case unsupported input fails.
        """
        specs = model_config.state_cache_specs
        if not specs and model_config.states_shapes:
            raise ValueError('Model does not declare compact state payloads.')
        if specs and get_backend().get_name() != 'cuda':
            raise ValueError('Compact state execution currently requires the CUDA backend.')
        if specs and not model_config.state_cache_is_indexed:
            raise ValueError('Model does not declare indexed state payloads.')
        plan = cls(specs, capacity)
        plan.model_declarations = tuple(deepcopy(specs))
        return plan

    def __init__(self, state_specs: Sequence[StateCacheSpec], capacity: SSMStateCapacity):
        self.capacity = capacity
        self.model_declarations = None  # only model-compiled plans may bind StateCacheEngine
        if any(spec.prefix_checkpoint != spec.store_cacheable for spec in state_specs):
            raise ValueError('Compact state requires matching local and Store recovery fields.')
        if len({spec.name for spec in state_specs}) != len(state_specs):
            raise ValueError('Compact state declarations must have unique names.')
        unit_specs = [spec for spec in state_specs if spec.prefix_checkpoint]
        auxiliary_specs = [spec for spec in state_specs if not spec.prefix_checkpoint]
        if bool(unit_specs) != bool(capacity.num_units):
            raise ValueError('Compact capacity and recoverable state declarations must agree.')
        if auxiliary_specs and not capacity.request_slots:
            raise ValueError('Auxiliary state requires request capacity.')
        self.tensor_specs = build_state_cache_tensor_specs((), state_specs=state_specs)
        self.unit_specs = build_state_cache_tensor_specs((), state_specs=unit_specs)
        self.auxiliary_specs = build_state_cache_tensor_specs((), state_specs=auxiliary_specs)
        backend = get_backend().get_cache_backend() if self.tensor_specs else None
        self._unit_layout = backend.build_state_layout(self.unit_specs) if self.unit_specs else None
        self._auxiliary_layout = backend.build_state_layout(self.auxiliary_specs) if self.auxiliary_specs else None

    def allocate(self, device: torch.device | str) -> tuple[CacheAllocation, CacheAllocation]:
        """Return unified-unit storage and independent request auxiliary
        storage."""
        empty = CacheAllocation(pools=(), tensor_views=())
        units = (self._unit_layout.allocate(self.capacity.num_units, device)
                 if self._unit_layout is not None else empty)
        if isinstance(self._unit_layout, PackedStateCacheLayout):
            offset, ranges = 0, []
            for spec in self.unit_specs:
                if ranges and ranges[-1][0] + ranges[-1][1] == offset:
                    start, size = ranges[-1]
                    ranges[-1] = (start, size + spec.desc.size)
                else:
                    ranges.append((offset, spec.desc.size))
                offset += spec.desc.aligned_size
            units = CacheAllocation(pools=(replace(units.pools[0], transfer_ranges=tuple(ranges)),),
                                    tensor_views=units.tensor_views)
        auxiliary = (self._auxiliary_layout.allocate(self.capacity.request_slots, device)
                     if self._auxiliary_layout is not None else empty)
        return units, auxiliary

    def get_nbytes(self) -> tuple[int, int]:
        """Exact owning bytes, excluding future ID metadata and kernel
        scratch."""
        units, auxiliary = self.allocate('meta')
        return units.nbytes, auxiliary.nbytes


class StateCacheEngine:
    """Own state-cache allocation and state-slot transitions."""

    def __init__(self, cache_config: CacheConfig, model_config: ModelConfig,
                 *, compact_plan: SSMStatePlan | None = None):
        self.cache_config = cache_config
        self.compact_plan = compact_plan
        self._host_pool: _HostCheckpointPool | None = None
        tensor_specs = build_state_cache_tensor_specs(cache_config.states_shapes,
                                                      state_specs=model_config.state_cache_specs)

        # Non-CUDA integrations patch the canonical device in the legacy path.
        # An explicitly selected compact plan replaces that allocation entirely;
        # sizing and real allocation retain the same backend-compiled plan.
        if compact_plan is None:
            self.allocation, checkpoint_pools = _allocate_state_cache_groups(
                tensor_specs, model_config.state_cache_specs, cache_config.num_state_caches, device='cuda')
            self.unit_allocation = self.auxiliary_allocation = None
        else:
            if tuple(model_config.state_cache_specs) != compact_plan.model_declarations:
                raise ValueError('Compact plan does not match model state bindings.')
            tensor_specs = compact_plan.tensor_specs
            self.unit_allocation, self.auxiliary_allocation = compact_plan.allocate('cuda')
            by_name = {
                spec.name: view
                for specs, allocation in ((compact_plan.unit_specs, self.unit_allocation),
                                          (compact_plan.auxiliary_specs, self.auxiliary_allocation))
                for spec, view in zip(specs, allocation.tensor_views)
            }
            checkpoint_pools = self.unit_allocation.pools
            self.allocation = CacheAllocation(
                pools=self.unit_allocation.pools + self.auxiliary_allocation.pools,
                tensor_views=tuple(by_name[spec.name] for spec in tensor_specs))
            if ((cache_config.host_checkpoint_budget or 0) > 0 and self.unit_allocation.pools
                    and self.unit_allocation.pools[0].tensor.is_cuda):
                if len(self.unit_allocation.pools) != 1:
                    raise ValueError('Compact host checkpoint offload requires a single packed unit pool.')
                self._host_pool = _HostCheckpointPool(
                    self.unit_allocation.pools[0].tensor,
                    cache_config.host_checkpoint_budget,
                )
        self._cache_tensors = list(self.allocation.tensor_views)
        self._slot_tensors = tuple((pool.tensor, pool.entry_axis) for pool in self.allocation.pools)
        self._checkpoint_slot_tensors = tuple((pool.tensor, pool.entry_axis) for pool in checkpoint_pools)
        if any(spec.layer_rows is not None for spec in tensor_specs):
            self._named_state_caches = NamedCacheView(tensor_specs, self._cache_tensors)
        else:
            self._named_state_caches = {
                spec.name: cache
                for spec, cache in zip(tensor_specs, self._cache_tensors)
            }

    @staticmethod
    def get_state_slot_nbytes(state_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]],
                              state_specs: Sequence[StateCacheSpec] | None = None) -> int:
        """Return owning storage bytes required by one state slot."""
        tensor_specs = build_state_cache_tensor_specs(state_shapes, state_specs=state_specs)
        allocation, _ = _allocate_state_cache_groups(tensor_specs, state_specs, num_caches=1, device='meta')
        return allocation.nbytes

    @property
    def state_caches(self) -> Sequence[torch.Tensor]:
        """Return state-cache tensors in model-facing order."""
        return self._cache_tensors

    @property
    def named_state_caches(self) -> Mapping[str, torch.Tensor]:
        """Return model-facing state-cache tensors keyed by semantic name."""
        return self._named_state_caches

    @property
    def connector_state_cache_pools(self) -> tuple[KVCachePool, ...]:
        """Return owning pools and the slot bytes persisted by the Store."""
        pools = self.unit_allocation.pools if self.compact_plan is not None else self.allocation.pools
        return tuple(KVCachePool(pool.tensor, pool.entry_axis, pool.transfer_ranges) for pool in pools)

    def zero_slots(self, slot_ids: torch.Tensor | None, zero_mask: torch.Tensor) -> None:
        """Zero the selected state slots in every physical tensor."""
        if self.compact_plan is not None:
            raise RuntimeError('Compact inputs are read-only; legacy slot zeroing is not allowed.')
        if slot_ids is None or not self._cache_tensors:
            return

        num_slots = self.cache_config.num_state_caches
        slot_mask = torch.zeros((num_slots, ), dtype=torch.bool, device=slot_ids.device)
        slot_mask.index_copy_(0, slot_ids, zero_mask)
        for tensor, slot_axis in self._slot_tensors:
            mask_shape = [1] * tensor.dim()
            mask_shape[slot_axis] = num_slots
            tensor.masked_fill_(slot_mask.view(mask_shape), 0)

    @staticmethod
    def _normalize_slot_ids(slot_ids: int | Sequence[int]) -> list[int]:
        """Normalize one or more host-side state-slot ids."""
        if isinstance(slot_ids, torch.Tensor):
            raise TypeError('State slot ids must be host integers, not torch.Tensor.')
        if isinstance(slot_ids, (str, bytes)):
            raise TypeError('State slot ids must be an int or a sequence of ints.')
        try:
            return [as_index(slot_ids)]
        except TypeError:
            pass
        if not isinstance(slot_ids, Sequence):
            raise TypeError('State slot ids must be an int or a sequence of ints.')
        if any(isinstance(slot_id, torch.Tensor) for slot_id in slot_ids):
            raise TypeError('State slot ids must be host integers, not torch.Tensor.')
        return [as_index(slot_id) for slot_id in slot_ids]

    @staticmethod
    def _validate_slot_ids(slot_ids: Sequence[int], num_slots: int) -> None:
        """Check that normalized state-slot ids index allocated storage."""
        for slot_id in slot_ids:
            if slot_id < 0 or slot_id >= num_slots:
                raise ValueError(f'State slot {slot_id} is out of range [0, {num_slots}).')

    @staticmethod
    def _coalesce_copy_ranges(src_slots: list[int], dst_slots: list[int]) -> Iterator[tuple[int, int, int]]:
        """Yield contiguous copy ranges as ``(src_start, dst_start,
        length)``."""
        pairs = sorted(zip(src_slots, dst_slots))
        if len(pairs) == 0:
            return
        start_src = prev_src = pairs[0][0]
        start_dst = prev_dst = pairs[0][1]
        length = 1
        for src, dst in pairs[1:]:
            if src == prev_src + 1 and dst == prev_dst + 1:
                prev_src = src
                prev_dst = dst
                length += 1
                continue
            yield start_src, start_dst, length
            start_src = prev_src = src
            start_dst = prev_dst = dst
            length = 1
        yield start_src, start_dst, length

    def copy_slots(self, src_slots: int | Sequence[int], dst_slots: int | Sequence[int],
                   *, checkpoint_only: bool = False) -> None:
        """Copy non-overlapping slots, optionally excluding runtime-only state.

        Excluded state is left untouched on both save and restore. Its model must not read stale contents when resuming
        at a prefix boundary.
        """
        if self.compact_plan is not None:
            raise RuntimeError('Compact checkpoints share units; legacy state copying is not allowed.')
        if not self._cache_tensors:
            return

        src_slots = self._normalize_slot_ids(src_slots)
        dst_slots = self._normalize_slot_ids(dst_slots)
        if len(src_slots) != len(dst_slots):
            raise ValueError('src_slots and dst_slots must have the same number of elements.')
        if len(src_slots) == 0:
            return

        num_slots = self.cache_config.num_state_caches
        self._validate_slot_ids(src_slots, num_slots)
        self._validate_slot_ids(dst_slots, num_slots)
        if len(set(dst_slots)) != len(dst_slots):
            raise ValueError('dst_slots must not contain duplicate entries.')
        if not set(src_slots).isdisjoint(dst_slots):
            raise ValueError('src_slots and dst_slots must not overlap for stream-ordered state copies.')

        copy_ranges = tuple(self._coalesce_copy_ranges(src_slots, dst_slots))
        slot_tensors = self._checkpoint_slot_tensors if checkpoint_only else self._slot_tensors
        for tensor, slot_axis in slot_tensors:
            for src, dst, length in copy_ranges:
                src_tensor = tensor.narrow(slot_axis, src, length)
                dst_tensor = tensor.narrow(slot_axis, dst, length)
                dst_tensor.copy_(src_tensor, non_blocking=True)

    def copy_decode_slots(self, plan: torch.Tensor, copy_mask: torch.Tensor) -> None:
        """Freeze accepted state rings before the next forward can overwrite
        them."""
        get_backend().get_cache_backend().copy_decode_slots(self._checkpoint_slot_tensors, plan, copy_mask)

    @property
    def has_pending_unit_d2h(self) -> bool:
        return self._host_pool is not None and self._host_pool.has_pending_unit_d2h

    def wait_pending_unit_d2h(self, stream: torch.cuda.Stream) -> None:
        if self._host_pool is not None:
            self._host_pool.wait_pending_unit_d2h(stream)

    def restore_host_checkpoints(self, pairs: tuple[tuple[int, int], ...], stream: torch.cuda.Stream) -> None:
        if self._host_pool is not None and pairs:
            self._host_pool.restore(pairs, stream)

    def save_host_checkpoints(self, pairs: tuple[tuple[int, int], ...], stream: torch.cuda.Stream) -> None:
        if self._host_pool is not None and pairs:
            self._host_pool.save(pairs, stream)


class _HostCheckpointPool:
    """Pinned host RAM tier for spilled and intermediate compact state units."""

    _SLAB_SLOTS = 16
    _INITIAL_SLABS = 8

    def __init__(self, gpu_pool: torch.Tensor, max_slots: int):
        if gpu_pool.ndim != 2 or gpu_pool.dtype != torch.uint8:
            raise ValueError(
                f'_HostCheckpointPool requires a packed 2D uint8 GPU pool, got shape={tuple(gpu_pool.shape)} '
                f'dtype={gpu_pool.dtype}.')
        self._gpu_pool = gpu_pool
        self._unit_nbytes = int(gpu_pool.shape[1])
        self._max_slots = max(0, int(max_slots))
        self._slab_size = min(self._SLAB_SLOTS, max(1, self._max_slots))
        self._slabs: list[torch.Tensor] = []
        self._disabled = self._max_slots <= 0
        self._warned_unpinned = False
        self._d2h_stream = torch.cuda.Stream(device=gpu_pool.device)
        self._host_d2h_events: dict[int, torch.cuda.Event] = {}
        self._host_h2d_events: dict[int, torch.cuda.Event] = {}
        self._unit_d2h_events: dict[int, torch.cuda.Event] = {}
        if self._max_slots > 0:
            max_slabs = (self._max_slots + self._slab_size - 1) // self._slab_size
            try:
                for _ in range(min(self._INITIAL_SLABS, max_slabs)):
                    self._allocate_slab(allow_unpinned=False)
            except (RuntimeError, MemoryError) as exc:
                logger.error('Failed to allocate initial compact host checkpoint slab: %s', exc)
                self._slabs.clear()
                raise

    @property
    def disabled(self) -> bool:
        return self._disabled

    def _allocate_slab(self, *, allow_unpinned: bool = True) -> None:
        slots = min(self._slab_size, self._max_slots - len(self._slabs) * self._slab_size)
        if slots <= 0:
            raise RuntimeError('Host checkpoint pool capacity exhausted.')
        try:
            self._slabs.append(torch.empty((slots, self._unit_nbytes), dtype=torch.uint8, pin_memory=True))
            return
        except (RuntimeError, MemoryError) as exc:
            if not allow_unpinned:
                raise
            if not self._warned_unpinned:
                logger.warning(
                    'Pinned host checkpoint slab allocation failed (%s); falling back to pageable host memory.', exc)
                self._warned_unpinned = True
            try:
                self._slabs.append(torch.empty((slots, self._unit_nbytes), dtype=torch.uint8))
            except (RuntimeError, MemoryError) as fallback_exc:
                logger.error('Host checkpoint slab allocation failed (%s).', fallback_exc)
                raise

    def _host_row(self, host_slot: int) -> torch.Tensor:
        if self._disabled:
            raise RuntimeError('Host checkpoint pool is disabled.')
        if host_slot < 0 or host_slot >= self._max_slots:
            raise ValueError(f'Host checkpoint slot {host_slot} out of range [0, {self._max_slots}).')
        slab_idx = host_slot // self._slab_size
        row_idx = host_slot % self._slab_size
        while slab_idx >= len(self._slabs):
            self._allocate_slab(allow_unpinned=True)
        return self._slabs[slab_idx][row_idx]

    @property
    def has_pending_unit_d2h(self) -> bool:
        return bool(self._unit_d2h_events)

    def wait_pending_unit_d2h(self, stream: torch.cuda.Stream) -> None:
        for uid, ev in list(self._unit_d2h_events.items()):
            if ev.query():
                self._unit_d2h_events.pop(uid, None)
            else:
                stream.wait_event(ev)

    def restore(self, pairs: tuple[tuple[int, int], ...], stream: torch.cuda.Stream) -> None:
        if self._disabled:
            return
        for host_slot, gpu_unit_id in pairs:
            host_row = self._host_row(host_slot)
            ev = self._host_d2h_events.get(host_slot)
            if ev is not None:
                if ev.query():
                    self._host_d2h_events.pop(host_slot, None)
                else:
                    stream.wait_event(ev)
            uev = self._unit_d2h_events.get(gpu_unit_id)
            if uev is not None:
                if uev.query():
                    self._unit_d2h_events.pop(gpu_unit_id, None)
                else:
                    stream.wait_event(uev)
            with torch.cuda.stream(stream):
                self._gpu_pool[gpu_unit_id].copy_(host_row, non_blocking=True)
            h2d_ev = torch.cuda.Event()
            h2d_ev.record(stream)
            self._host_h2d_events[host_slot] = h2d_ev

    def save(self, pairs: tuple[tuple[int, int], ...], stream: torch.cuda.Stream) -> None:
        if self._disabled:
            return
        compute_ev = torch.cuda.Event()
        compute_ev.record(stream)
        self._d2h_stream.wait_event(compute_ev)
        for gpu_unit_id, host_slot in pairs:
            host_row = self._host_row(host_slot)
            for ev_map in (self._host_d2h_events, self._host_h2d_events):
                ev = ev_map.get(host_slot)
                if ev is not None:
                    if ev.query():
                        ev_map.pop(host_slot, None)
                    else:
                        self._d2h_stream.wait_event(ev)
            with torch.cuda.stream(self._d2h_stream):
                host_row.copy_(self._gpu_pool[gpu_unit_id], non_blocking=True)
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
            self._host_d2h_events[host_slot] = done_ev
            self._unit_d2h_events[gpu_unit_id] = done_ev
