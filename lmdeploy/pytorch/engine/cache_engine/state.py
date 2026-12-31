# Copyright (c) OpenMMLab. All rights reserved.
"""State-cache allocation and slot lifecycle."""

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from operator import index as as_index

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.consts import V4_PACKED_TOKEN_DIM, V41_HOT_SWA_LAYERS, V41_REPLICA_ROWS, V41_WINDOW_KV_CACHE_NAME
from lmdeploy.utils import get_logger

from ...config import CacheConfig, ModelConfig, SSMStateCapacity, StateCacheSpec
from ...kv_connector.base import KVCachePool
from .layout import CacheAllocation, CachePool, PackedStateCacheLayout
from .schema import CacheTensorSpec, build_state_cache_tensor_specs
from .view import NamedCacheView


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

        self.hot_swa = None
        if getattr(cache_config, 'hot_swa_enabled', False):
            window = self._named_state_caches[V41_WINDOW_KV_CACHE_NAME]
            self.hot_swa = V41HotSWAStorage(
                window.size(1), cache_config.hot_swa_pool_slots, cache_config.hot_swa_pool_backend,
                device=window.device, num_layers=cache_config.hot_swa_layers)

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
        if not self.cache_config.has_store_checkpoints:
            return ()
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

    def _v4_transaction_row_views(self, name: str) -> tuple[torch.Tensor, ...]:
        cache = self.named_state_caches[name]
        if name != 'v4_window_kv_fp8':
            return (cache, )
        from ...consts import V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_PACKED_TOKEN_DIM

        # FlashMLA stores all token payloads before all scales, not 584-byte rows.
        layers, slots, rows, _ = cache.shape
        payload_bytes = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE
        flat = cache.view(torch.uint8).view(layers, slots, rows * V4_PACKED_TOKEN_DIM)
        return (flat[..., :rows * payload_bytes].view(layers, slots, rows, payload_bytes),
                flat[..., rows * payload_bytes:].view(layers, slots, rows, V4_PACKED_TOKEN_DIM - payload_bytes))

    def begin_v4_speculative_transaction(self, state_offsets: torch.Tensor,
                                         start_positions: torch.Tensor,
                                         q_seqlens: torch.Tensor,
                                         max_q_seqlen: int):
        """Snapshot V4 circular rows before speculative verification."""
        state_offsets = state_offsets.to(dtype=torch.long)
        start_positions = start_positions.to(dtype=torch.long)
        q_seqlens = q_seqlens.to(dtype=torch.long)
        max_q_seqlen = int(max_q_seqlen)
        # Fixed-shape reads may use slot zero for padding; masked restoration
        # below never writes these rows. Avoid CUDA nonzero/boolean selection.
        safe_state_offsets = state_offsets.clamp_min(0)
        offsets = torch.arange(max_q_seqlen, device=q_seqlens.device)
        positions = start_positions.unsqueeze(1) + offsets.unsqueeze(0)
        snapshots = {}
        v4_names = (
            'v4_window_kv_fp8',
            'v4_compress_state_r4',
            'v4_compress_state_r4_idx',
            'v4_compress_state_r128',
        )
        for name in v4_names:
            if name not in self.named_state_caches:
                continue
            cache = self.named_state_caches[name]
            num_rows = cache.size(2)
            if name == 'v4_window_kv_fp8':
                capacity = num_rows
                rows = torch.remainder(positions, capacity)
            elif name in ('v4_compress_state_r4',
                          'v4_compress_state_r4_idx'):
                capacity = num_rows // 2
                rows = torch.remainder(positions + 4, capacity)
                rows = torch.cat([rows, rows + capacity], dim=1)
            else:
                capacity = num_rows // 2
                rows = torch.remainder(positions, capacity)
                rows = torch.cat([rows, rows + capacity], dim=1)
            if max_q_seqlen > capacity:
                raise RuntimeError(
                    'V4 speculative transaction cannot disambiguate multiple '
                    f'writes to one {name!r} ring row: query length '
                    f'{max_q_seqlen}, capacity {capacity}.')

            # Snapshot physical row views, including both FlashMLA partitions.
            before = tuple(view[:, safe_state_offsets[:, None], rows].clone()
                           for view in self._v4_transaction_row_views(name))
            snapshots[name] = (rows, before)
        if not snapshots:
            return None
        return dict(state_offsets=state_offsets,
                    q_seqlens=q_seqlens,
                    max_q_seqlen=max_q_seqlen,
                    snapshots=snapshots)

    def finish_v4_speculative_transaction(self, transaction,
                                          num_rejected_tokens: torch.Tensor):
        """Restore V4 circular rows written only by rejected candidates."""
        if transaction is None:
            return
        state_offsets = transaction['state_offsets']
        q_seqlens = transaction['q_seqlens']
        snapshots = transaction['snapshots']
        accepted = (q_seqlens - num_rejected_tokens.to(q_seqlens)).clamp(
            min=0)
        max_q = transaction['max_q_seqlen']
        offsets = torch.arange(max_q, device=q_seqlens.device)
        valid = offsets.unsqueeze(0) < q_seqlens.unsqueeze(1)
        rejected = valid & (offsets.unsqueeze(0) >= accepted.unsqueeze(1))

        for name, (rows, saved_views) in snapshots.items():
            mask = rejected
            if rows.size(1) == 2 * max_q:
                mask = torch.cat([mask, mask], dim=1)
            for cache, before in zip(self._v4_transaction_row_views(name), saved_views):
                if cache.is_cuda:
                    from lmdeploy.pytorch.kernels.cuda.copy_cache import restore_state_rows
                    restore_state_rows(cache, before, state_offsets, rows, mask)
                    continue
                # CPU/reference path may compact; CUDA uses fixed-shape masked IO.
                active = state_offsets >= 0
                slots = state_offsets[active]
                active_rows = rows[active]
                current = cache[:, slots[:, None], active_rows]
                row_mask = mask[active].unsqueeze(0)
                while row_mask.dim() < current.dim():
                    row_mask = row_mask.unsqueeze(-1)
                restored = torch.where(row_mask, before[:, active], current)
                cache[:, slots[:, None], active_rows] = restored

    def copy_decode_slots(self, plan: torch.Tensor, copy_mask: torch.Tensor) -> None:
        """Freeze accepted state rings before the next forward can overwrite
        them."""
        get_backend().get_cache_backend().copy_decode_slots(self._checkpoint_slot_tensors, plan, copy_mask)


class _HostSWAPool:
    """Lazy, page-locked 2D byte slabs.

    Slot numbers are assigned by the scheduler.
    """

    def __init__(self, capacity: int, row_bytes: int, slab_size: int = 64):
        self.capacity = capacity
        self.row_bytes = row_bytes
        self.slab_size = slab_size
        self.slabs: list[torch.Tensor] = []
        self._pageable = False

    def row(self, slot: int) -> torch.Tensor:
        if not 0 <= slot < self.capacity:
            raise IndexError(f'Hot SWA slot {slot} outside pool capacity {self.capacity}.')
        slab, row = divmod(slot, self.slab_size)
        while len(self.slabs) <= slab:
            count = min(self.slab_size, self.capacity - len(self.slabs) * self.slab_size)
            shape = (count, self.row_bytes)
            try:
                data = torch.empty(shape, dtype=torch.uint8, device='cpu', pin_memory=not self._pageable)
            except (RuntimeError, MemoryError) as exc:
                if self._pageable:
                    raise
                get_logger('lmdeploy').warning('Hot SWA pinned allocation failed (%s). Using pageable RAM.', exc)
                self._pageable = True
                data = torch.empty(shape, dtype=torch.uint8, device='cpu')
            self.slabs.append(data)
        return self.slabs[slab][row]


class V41HotSWAStorage:
    """One canonical replica per live sequence and a separate immutable
    checkpoint tier."""

    @staticmethod
    def slot_bytes(num_layers: int = V41_HOT_SWA_LAYERS) -> int:
        return num_layers * V41_REPLICA_ROWS * V4_PACKED_TOKEN_DIM

    def __init__(self, num_runtime_slots: int, pool_slots: int, backend: str = 'host', *,
                 device='cuda', num_layers: int = V41_HOT_SWA_LAYERS):
        if backend not in ('hbm', 'host') or pool_slots < 0:
            raise ValueError('Invalid Hot SWA pool configuration.')
        self.num_layers = num_layers
        self.backend = backend
        self.pool_slots = pool_slots
        shape = (num_layers, V41_REPLICA_ROWS, V4_PACKED_TOKEN_DIM)
        self.replica_buf = torch.empty((num_runtime_slots, *shape), device=device, dtype=torch.float8_e4m3fn)
        self.device = self.replica_buf.device
        self.hbm_pool = self.host_pool = self.d2h_stream = None
        if backend == 'hbm':
            self.hbm_pool = torch.empty((pool_slots, *shape), device=device, dtype=torch.float8_e4m3fn)
        else:
            self.host_pool = _HostSWAPool(pool_slots, self.slot_bytes(num_layers))
            if self.replica_buf.is_cuda:
                self.d2h_stream = torch.cuda.Stream(device=self.device)
        self.host_d2h_events = {}
        self.host_h2d_events = {}
        self.replica_d2h_events = {}

    def wait_replica_d2h(self, runtime_slots, stream):
        """GPU wait before reusing a replica.

        Decode has only device-side slot IDs.
        """
        pending = self.replica_d2h_events
        if not pending:
            return
        for slot in tuple(pending) if runtime_slots is None else runtime_slots:
            event = pending.pop(slot, None)
            if event is not None:
                stream.wait_event(event)

    def commit_replica(self, pairs: Sequence[tuple[int, int]], stream=None):
        """Queue (runtime, pool) copies after the last producer on the compute
        stream."""
        if not pairs:
            return
        if any(not 0 <= src < self.replica_buf.size(0) or not 0 <= dst < self.pool_slots for src, dst in pairs):
            raise IndexError('Invalid Hot SWA commit slot.')
        if not self.replica_buf.is_cuda:
            for src, dst in pairs:
                target = self.host_pool.row(dst) if self.host_pool else self.hbm_pool[dst].view(torch.uint8)
                target.copy_(self.replica_buf[src].view(torch.uint8).view_as(target))
            return
        stream = stream or torch.cuda.current_stream(self.device)
        transfer = self.d2h_stream or stream
        if self.d2h_stream is not None:
            transfer.wait_event(stream.record_event())
            self.replica_buf.record_stream(transfer)
        with torch.cuda.stream(transfer):
            for src, dst in pairs:
                for events in (self.host_h2d_events, self.host_d2h_events):
                    previous = events.pop(dst, None)
                    if previous is not None:
                        transfer.wait_event(previous)
                if self.host_pool is None:
                    self.hbm_pool[dst].copy_(self.replica_buf[src], non_blocking=True)
                else:
                    self.host_pool.row(dst).copy_(self.replica_buf[src].view(torch.uint8).flatten(), non_blocking=True)
                done = transfer.record_event()
                self.host_d2h_events[dst] = done
                self.replica_d2h_events[src] = done

    def restore_to_ring(self, pairs: Sequence[tuple[int, int, int]], window_state_fp8, stream=None, *,
                        also_seed_replica: Sequence[tuple[int, int, int]] = ()):
        """Stage host pages directly into request replicas, then scatter all
        layers once."""
        if not pairs:
            return
        from contextlib import nullcontext

        from lmdeploy.pytorch.kernels.cuda.v4_pack_window import restore_replica_to_ring_fp8

        cuda = self.replica_buf.is_cuda
        if cuda:
            stream = stream or torch.cuda.current_stream(self.device)
        with torch.cuda.stream(stream) if cuda else nullcontext():
            self.wait_replica_d2h((d for _, d, _ in pairs), stream)
            seeds = set(also_seed_replica)
            indices = []
            for src, dst, step in pairs:
                if not 0 <= src < self.pool_slots or not 0 <= dst < self.replica_buf.size(0):
                    raise IndexError('Invalid Hot SWA restore slot.')
                event = self.host_d2h_events.get(src)
                if event is not None:
                    stream.wait_event(event)
                if self.host_pool is not None:
                    self.replica_buf[dst].view(torch.uint8).flatten().copy_(self.host_pool.row(src), non_blocking=True)
                    indices.append((dst, dst, step))
                else:
                    if (src, dst, step) in seeds:
                        self.replica_buf[dst].copy_(self.hbm_pool[src], non_blocking=True)
                    indices.append((src, dst, step))
            # One small pinned transfer, independent of layer count. The copy
            # kernel accepts strided slot vectors, so unbind needs no copies.
            use_pinned = cuda and (self.host_pool is None or not self.host_pool._pageable)
            try:
                plan = torch.tensor(indices, dtype=torch.int64, device='cpu', pin_memory=use_pinned)
            except (RuntimeError, MemoryError):
                if not use_pinned:
                    raise
                get_logger('lmdeploy').warning('Hot SWA restore plan could not be pinned. Using pageable memory.')
                if self.host_pool is not None:
                    self.host_pool._pageable = True
                plan = torch.tensor(indices, dtype=torch.int64, device='cpu')
            src, dst, step = plan.to(self.device, non_blocking=True).unbind(1)
            source = self.replica_buf if self.host_pool is not None else self.hbm_pool
            restore_replica_to_ring_fp8(source, window_state_fp8, src, dst, step, num_layers=self.num_layers)
            if cuda:
                done = stream.record_event()
                for src, _, _ in pairs:
                    self.host_h2d_events[src] = done

    def drain_events(self):
        """Retire transfers for the old weights before invalidating their slot
        identities."""
        for events in (self.host_d2h_events, self.host_h2d_events, self.replica_d2h_events):
            for event in events.values():
                event.synchronize()
            events.clear()

    def capture_decode(self, window, slots, history_lengths, accepted_lengths, stream=None):
        """Capture the last crossed boundary after speculative rollback, with
        no D2H predicate."""
        from lmdeploy.pytorch.kernels.cuda.v4_pack_window import copy_ring_to_replica_fp8

        if self.replica_buf.is_cuda and stream is None:
            stream = torch.cuda.current_stream(self.device)
        self.wait_replica_d2h(None, stream)
        end = history_lengths + accepted_lengths
        step = end - end % V41_REPLICA_ROWS
        attach = torch.where((step > history_lengths) & (slots >= 0), step, 0)
        copy_ring_to_replica_fp8(window, self.replica_buf, slots, slots, attach, num_layers=self.num_layers)
