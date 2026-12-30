# Copyright (c) OpenMMLab. All rights reserved.
"""Asynchronous Mooncake Store KV-cache transfer workers."""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from .data import (
    PUBLICATION_ID_BYTES,
    MooncakeStoreCompactStateSave,
    MooncakeStoreKeyMetadata,
    MooncakeStoreLoadRequest,
    MooncakeStoreRegistration,
    MooncakeStoreSaveRequest,
    MooncakeStoreStateRegistration,
    build_store_key,
)

logger = get_logger('lmdeploy')


class _GPUFenceError(RuntimeError):
    """GPU ownership could not be proven terminal; keep scheduler leases."""


def _wait_for_gpu(event) -> None:
    try:
        event.synchronize()
    except RuntimeError as error:
        raise _GPUFenceError('Mooncake transfer GPU fence failed') from error


@dataclass(frozen=True)
class _LoadTask:
    request: MooncakeStoreLoadRequest
    enqueue_time: float
    ready_event: Any = None


@dataclass(frozen=True)
class _SaveTask:
    request: MooncakeStoreSaveRequest
    ready_event: Any
    enqueue_time: float


@dataclass(frozen=True)
class _SaveEntry:
    """A Store key bound to a physical FA block or linear-state snapshot."""

    key: str
    cache_kind: Literal['full_attention', 'linear_attention', 'routed_experts']
    source_index: int


def _scatter_block(
    registrations: tuple[MooncakeStoreRegistration, ...],
    row_block_sizes: tuple[int, ...],
    num_gpu_blocks: int,
    block_id: int,
) -> tuple[list[int], list[int]]:
    """Resolve one physical block to its registered row fragments."""
    if block_id < 0 or block_id >= num_gpu_blocks:
        raise ValueError(
            f'physical block ID {block_id} is outside [0, {num_gpu_blocks})')
    addresses = [
        registration.address + block_id * block_size
        for registration, block_size in zip(
            registrations,
            row_block_sizes,
            strict=True,
        )
    ]
    return addresses, list(row_block_sizes)


def _append_swa(rows, pages, boundary, addresses, sizes, ring=None):
    """Append immutable draft pages in logical order to the same Store state
    object."""
    if not rows and not pages:
        return
    from ....spec_decode.swa import DEFAULT_RING
    ring = ring or DEFAULT_RING
    page, window = ring.page, ring.window
    if (not rows or boundary % page or len(pages) != min(window // page, boundary // page)
            or len(set(pages)) != len(pages)):
        raise ValueError('Incomplete SWA checkpoint')
    for base, stride, count in rows:
        for page in pages:
            if not 0 <= page < count:
                raise ValueError('SWA page outside registered pool')
            addresses.append(base + page * stride)
            sizes.append(stride)


def _state_row_layout(
    registrations: tuple[MooncakeStoreStateRegistration, ...],
) -> tuple[tuple[int, int, int], ...]:
    """Resolve state fragments as (base address, slot stride, payload size).

    Packed pools have one row of slots; layer-major pools have one per layer. Persisted ranges remain inside the
    registered storage, but need not fill the physical slot stride. Save and load use the same fragment order.
    """
    rows = []
    for region in registrations:
        row_size = region.slot_count * region.slot_size
        ranges = region.transfer_ranges
        if ranges is None:
            ranges = ((0, region.slot_size),)
        for row in range(region.size // row_size):
            base = region.address + row * row_size
            rows.extend((base + offset, region.slot_size, size) for offset, size in ranges)
    return tuple(rows)


def _scatter_state(
    rows: tuple[tuple[int, int, int], ...],
    num_slots: int,
    slot: int,
) -> tuple[list[int], list[int]]:
    """Resolve the persisted fragments of one physical state slot."""
    if slot < 0 or slot >= num_slots:
        raise ValueError(f'state slot {slot} is outside [0, {num_slots})')
    addresses = [base + slot * stride for base, stride, _ in rows]
    return addresses, [size for _, _, size in rows]


def _new_replicate_config() -> Any:
    """Create Mooncake's optional put policy only when a save is issued."""
    try:
        from mooncake.store import ReplicateConfig
    except ImportError as e:
        raise ImportError(
            'Mooncake KV-cache save requires ReplicateConfig from the '
            'mooncake-transfer-engine package.') from e
    return ReplicateConfig()


class KVCacheStoreSendingThread(threading.Thread):
    """Store immutable scheduler-pinned GPU blocks in the background."""

    _STOP = object()

    def __init__(
        self,
        *,
        store: Any,
        registrations: tuple[MooncakeStoreRegistration, ...],
        row_block_sizes: tuple[int, ...],
        num_gpu_blocks: int,
        key_metadata: MooncakeStoreKeyMetadata,
        global_rank: int,
        tp_rank: int,
        tp_size: int,
        completion_callback: Callable[[int, bool], None],
        replicate_config: Any = None,
        state_registrations: tuple[MooncakeStoreStateRegistration, ...] = (),
        routed_experts_cache: torch.Tensor | None = None,
        publication_buffer: np.ndarray | None = None,
    ) -> None:
        super().__init__(name='MooncakeKVCacheStoreSender', daemon=True)
        if not registrations or len(registrations) != len(row_block_sizes):
            raise ValueError('Mooncake sender requires one block size per registered region')
        if tp_rank < 0 or tp_rank >= tp_size:
            raise ValueError(f'tp_rank must be in [0, {tp_size}), got {tp_rank}')
        if key_metadata.tp_size != tp_size:
            raise ValueError('sender tp_size must match Mooncake key metadata')

        if key_metadata.tagged_shards and (publication_buffer is None or publication_buffer.dtype != np.uint8
                                          or not publication_buffer.flags.c_contiguous
                                          or publication_buffer.shape[-1] != PUBLICATION_ID_BYTES):
            raise ValueError('Tagged Store shards require registered publication scratch buffers.')
        self.publication_buffer = publication_buffer
        self.store = store
        self.registrations = registrations
        self.row_block_sizes = row_block_sizes
        self.num_gpu_blocks = num_gpu_blocks
        self.key_metadata = key_metadata
        self.global_rank = global_rank
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.key_rank = tp_rank // key_metadata.kv_head_replica_num
        self.replica_rank = tp_rank % key_metadata.kv_head_replica_num
        self.completion_callback = completion_callback
        self.replicate_config = replicate_config
        self.routed_experts_cache = routed_experts_cache
        self.state_rows = _state_row_layout(state_registrations)
        self.num_state_slots = state_registrations[0].slot_count if state_registrations else 0
        self.request_queue: queue.Queue[_SaveTask | object] = queue.Queue()
        self._state_lock = threading.Lock()
        self._closed = False
        self.fatal_error: _GPUFenceError | None = None

    def add_request(
        self,
        request: MooncakeStoreSaveRequest,
        ready_event: Any,
    ) -> None:
        """Enqueue a save without synchronizing the model's compute stream."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError('Mooncake KV-cache sender is closed')
            self.request_queue.put(
                _SaveTask(
                    request=request,
                    ready_event=ready_event,
                    enqueue_time=time.perf_counter(),
                ))
        logger.info(
            'Mooncake KV save enqueued: global_rank=%d tp_rank=%d tp_size=%d '
            'save_id=%d request_id=%s blocks=%d state_boundary=%s state_bytes=%d',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.save_id,
            request.request_id,
            len(request.block_ids),
            request.state.boundary_tokens if request.state is not None else None,
            sum(size for _, _, size in self.state_rows) if request.state is not None else 0,
        )

    def _owned_entries(
        self,
        request: MooncakeStoreSaveRequest,
    ) -> list[_SaveEntry]:
        if not (len(request.block_ids) == len(request.block_hashes)
                == len(request.logical_block_ids)):
            raise ValueError('Mooncake save request block fields must have equal lengths')

        replica_num = self.key_metadata.kv_head_replica_num
        entries = []
        for suffix_index, (block_id, block_hash) in enumerate(
                zip(request.block_ids, request.block_hashes, strict=True)):
            absolute_block = request.start_block + suffix_index
            if absolute_block % replica_num != self.replica_rank:
                continue
            entries.append(_SaveEntry(
                key=build_store_key(self.key_metadata, self.key_rank, block_hash),
                cache_kind='full_attention',
                source_index=block_id,
            ))
        if self.routed_experts_cache is not None:
            # The output rank owns every R3 block, even when replicated KV
            # heads assign that block's KV write to a different rank.
            entries.extend(_SaveEntry(build_store_key(self.key_metadata, 0, digest, group_id=2),
                                      'routed_experts', block_id)
                           for block_id, digest in zip(request.block_ids, request.block_hashes, strict=True))
        if request.state is not None:
            # State uses every attention TP rank. It must not inherit FA's
            # replicated-KV-head ownership rule.
            state = request.state
            compact = isinstance(state, MooncakeStoreCompactStateSave)
            if compact != (self.key_metadata.state_schema is not None):
                raise ValueError('Store save state source does not match registered schema mode.')
            block_size = self.key_metadata.block_size
            boundary_index = state.boundary_tokens // block_size - 1 - request.start_block
            if compact:
                if (state.boundary_tokens % block_size
                        or (request.start_block + len(request.block_ids)) * block_size > state.forward_end):
                    raise ValueError('Compact save needs an aligned checkpoint and completed KV blocks.')
                if (0 <= boundary_index < len(request.block_hashes)
                        and state.boundary_hash != request.block_hashes[boundary_index]):
                    raise ValueError('Compact state identity differs from its checkpoint prefix.')
                block_hash, source = state.boundary_hash, state.unit_id
            else:
                if state.boundary_tokens % block_size or not 0 <= boundary_index < len(request.block_hashes):
                    raise ValueError('State checkpoint must match an aligned KV block in the save.')
                block_hash, source = request.block_hashes[boundary_index], state.snapshot_slot
            entries.append(_SaveEntry(
                key=build_store_key(self.key_metadata, self.tp_rank, block_hash, group_id=1),
                cache_kind='linear_attention',
                source_index=source,
            ))
        return entries

    def _find_missing(self, request: MooncakeStoreSaveRequest, keys: list[str]) -> list[int]:
        logger.info(
            'Mooncake Store interaction before: operation=save_batch_is_exist '
            'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s keys=%d',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.save_id,
            request.request_id,
            len(keys),
        )
        start = time.perf_counter()
        try:
            states = list(self.store.batch_is_exist(keys))
            if len(states) != len(keys):
                raise ValueError(
                    f'batch_is_exist returned {len(states)} states for {len(keys)} keys')
            if any(isinstance(state, bool) or not isinstance(state, int)
                   or state not in (0, 1) for state in states):
                raise TypeError('batch_is_exist returned a state other than integer 0 or 1')
        except Exception as error:
            logger.error(
                'Mooncake Store interaction after: operation=save_batch_is_exist '
                'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s '
                'status=error keys=%d elapsed_ms=%.3f error=%s',
                self.global_rank,
                self.tp_rank,
                self.tp_size,
                request.save_id,
                request.request_id,
                len(keys),
                (time.perf_counter() - start) * 1000,
                error,
                exc_info=True,
            )
            raise
        missing = [index for index, state in enumerate(states) if state == 0]
        logger.info(
            'Mooncake Store interaction after: operation=save_batch_is_exist '
            'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s '
            'status=ok keys=%d missing=%d elapsed_ms=%.3f',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.save_id,
            request.request_id,
            len(keys),
            len(missing),
            (time.perf_counter() - start) * 1000,
        )
        return missing

    def _put_missing(
        self,
        request: MooncakeStoreSaveRequest,
        entries: list[_SaveEntry],
        missing: list[int],
    ) -> bool:
        if self.key_metadata.tagged_shards:
            if len(request.publication_id) != PUBLICATION_ID_BYTES:
                raise ValueError('Invalid Store publication ID length.')
            self.publication_buffer[:] = np.frombuffer(request.publication_id, dtype=np.uint8)
        missing_entries = [entries[index] for index in missing]
        missing_keys = [entry.key for entry in missing_entries]
        addresses = []
        sizes = []
        for entry in missing_entries:
            if entry.cache_kind == 'full_attention':
                block_addresses, block_sizes = _scatter_block(
                    self.registrations, self.row_block_sizes, self.num_gpu_blocks, entry.source_index)
            elif entry.cache_kind == 'routed_experts':
                block = self.routed_experts_cache[entry.source_index]
                block_addresses, block_sizes = [block.data_ptr()], [block.numel() * block.element_size()]
            else:
                block_addresses, block_sizes = _scatter_state(
                    self.state_rows, self.num_state_slots, entry.source_index)
                _append_swa(getattr(self, 'swa_rows', ()), getattr(request.state, 'swa_pages', ()),
                            request.state.boundary_tokens, block_addresses, block_sizes,
                            getattr(self, 'swa_ring', None))
            if self.key_metadata.tagged_shards:
                block_addresses.append(self.publication_buffer.ctypes.data)
                block_sizes.append(PUBLICATION_ID_BYTES)
            addresses.append(block_addresses)
            sizes.append(block_sizes)

        total_bytes = sum(sum(block_sizes) for block_sizes in sizes)
        logger.info(
            'Mooncake Store interaction before: operation=save_batch_put_from_multi_buffers '
            'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s '
            'keys=%d fragments=%d bytes=%d',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.save_id,
            request.request_id,
            len(missing_keys),
            sum(len(parts) for parts in addresses),
            total_bytes,
        )
        start = time.perf_counter()
        try:
            if self.replicate_config is None:
                self.replicate_config = _new_replicate_config()
            results = list(
                self.store.batch_put_from_multi_buffers(
                    missing_keys,
                    addresses,
                    sizes,
                    self.replicate_config,
                ))
            if len(results) != len(missing_keys):
                raise ValueError(
                    f'batch_put_from_multi_buffers returned {len(results)} results '
                    f'for {len(missing_keys)} keys')
            if any(isinstance(result, bool) or not isinstance(result, int)
                   for result in results):
                raise TypeError('batch_put_from_multi_buffers returned a non-integer result')
        except Exception as error:
            logger.error(
                'Mooncake Store interaction after: '
                'operation=save_batch_put_from_multi_buffers '
                'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s '
                'status=error keys=%d bytes=%d elapsed_ms=%.3f error=%s',
                self.global_rank,
                self.tp_rank,
                self.tp_size,
                request.save_id,
                request.request_id,
                len(missing_keys),
                total_bytes,
                (time.perf_counter() - start) * 1000,
                error,
                exc_info=True,
            )
            raise
        failed = [result for result in results if result < 0]
        log = logger.info if not failed else logger.error
        log(
            'Mooncake Store interaction after: operation=save_batch_put_from_multi_buffers '
            'global_rank=%d tp_rank=%d tp_size=%d save_id=%d request_id=%s '
            'status=%s keys=%d failed=%d bytes=%d elapsed_ms=%.3f',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.save_id,
            request.request_id,
            'ok' if not failed else 'partial_failure',
            len(missing_keys),
            len(failed),
            total_bytes,
            (time.perf_counter() - start) * 1000,
        )
        return not failed

    def _save(self, task: _SaveTask) -> bool:
        request = task.request
        missing = None
        try:
            entries = self._owned_entries(request)
            keys = [entry.key for entry in entries]
            missing = self._find_missing(request, keys) if keys else []
        finally:
            # Waiting also on lookup failure keeps completion ordering tied to
            # this model step, which makes lease release deterministic.
            _wait_for_gpu(task.ready_event)

        # The query does not touch KV memory and can overlap the forward. The
        # direct GPU read must wait until all preceding compute-stream writes
        # are visible.
        if missing:
            return self._put_missing(request, entries, missing)
        return True

    def run(self) -> None:
        while True:
            item = self.request_queue.get()
            try:
                if item is self._STOP:
                    return
                assert isinstance(item, _SaveTask)
                request = item.request
                logger.info(
                    'Mooncake KV save dequeued: global_rank=%d tp_rank=%d tp_size=%d '
                    'save_id=%d request_id=%s queue_wait_ms=%.3f',
                    self.global_rank,
                    self.tp_rank,
                    self.tp_size,
                    request.save_id,
                    request.request_id,
                    (time.perf_counter() - item.enqueue_time) * 1000,
                )
                if self.fatal_error is not None:
                    continue
                success = False
                try:
                    success = self._save(item)
                except _GPUFenceError as error:
                    self.fatal_error = error
                    continue
                except Exception:
                    logger.exception(
                        'Mooncake KV save reached terminal failure: '
                        'global_rank=%d tp_rank=%d save_id=%d request_id=%s',
                        self.global_rank,
                        self.tp_rank,
                        request.save_id,
                        request.request_id,
                    )
                self.completion_callback(request.save_id, success)
                logger.info(
                    'Mooncake KV save completed: global_rank=%d tp_rank=%d tp_size=%d '
                    'save_id=%d request_id=%s status=%s',
                    self.global_rank,
                    self.tp_rank,
                    self.tp_size,
                    request.save_id,
                    request.request_id,
                    'ok' if success else 'error',
                )
            finally:
                self.request_queue.task_done()

    def close(self) -> None:
        """Drain accepted saves and stop the sender exactly once."""
        with self._state_lock:
            if self._closed:
                if self.fatal_error is not None:
                    raise self.fatal_error
                return
            self._closed = True
        self.request_queue.join()
        self.request_queue.put(self._STOP)
        self.request_queue.join()
        self.join()
        if self.fatal_error is not None:
            raise self.fatal_error


class KVCacheStoreRecvingThread(threading.Thread):
    """Read Mooncake values into private FA blocks and runtime state."""

    _STOP = object()

    def __init__(
        self,
        *,
        store: Any,
        registrations: tuple[MooncakeStoreRegistration, ...],
        row_block_sizes: tuple[int, ...],
        num_gpu_blocks: int,
        key_metadata: MooncakeStoreKeyMetadata,
        global_rank: int,
        tp_rank: int,
        tp_size: int,
        completion_callback: Callable[..., None],
        state_registrations: tuple[MooncakeStoreStateRegistration, ...] = (),
        routed_experts_cache: torch.Tensor | None = None,
        publication_buffer: np.ndarray | None = None,
    ) -> None:
        super().__init__(name='MooncakeKVCacheStoreReceiver', daemon=True)
        if not registrations or len(registrations) != len(row_block_sizes):
            raise ValueError('Mooncake receiver requires one block size per registered region')
        if tp_rank < 0 or tp_rank >= tp_size:
            raise ValueError(f'tp_rank must be in [0, {tp_size}), got {tp_rank}')
        if key_metadata.tp_size != tp_size:
            raise ValueError('receiver tp_size must match Mooncake key metadata')

        if key_metadata.tagged_shards and (publication_buffer is None or publication_buffer.dtype != np.uint8
                                          or not publication_buffer.flags.c_contiguous
                                          or publication_buffer.shape[-1] != PUBLICATION_ID_BYTES):
            raise ValueError('Tagged Store shards require registered publication scratch buffers.')
        self.publication_buffer = publication_buffer
        self.store = store
        self.registrations = registrations
        self.row_block_sizes = row_block_sizes
        self.num_gpu_blocks = num_gpu_blocks
        self.key_metadata = key_metadata
        self.global_rank = global_rank
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.key_rank = tp_rank // key_metadata.kv_head_replica_num
        self.completion_callback = completion_callback
        self.routed_experts_cache = routed_experts_cache
        self.state_rows = _state_row_layout(state_registrations)
        self.num_state_slots = state_registrations[0].slot_count if state_registrations else 0
        self.request_queue: queue.Queue[_LoadTask | object] = queue.Queue()
        self._state_lock = threading.Lock()
        self._closed = False
        self.fatal_error: _GPUFenceError | None = None

    def add_request(self, request: MooncakeStoreLoadRequest, ready_event: Any = None) -> None:
        """Enqueue a load without waiting for Store I/O."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError('Mooncake KV-cache receiver is closed')
            self.request_queue.put(_LoadTask(request, time.perf_counter(), ready_event))
        logger.info(
            'Mooncake KV load enqueued: global_rank=%d tp_rank=%d tp_size=%d '
            'request_id=%s blocks=%d state_slot=%s state_boundary=%s',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.request_id,
            len(request.block_ids),
            request.state_destination,
            (request.remote_block_count * self.key_metadata.block_size
             if request.state_destination is not None else None),
        )

    def _scatter_block(self, block_id: int) -> tuple[list[int], list[int]]:
        return _scatter_block(
            self.registrations,
            self.row_block_sizes,
            self.num_gpu_blocks,
            block_id,
        )

    def _load_entries(self, request: MooncakeStoreLoadRequest):
        keys = [
            build_store_key(self.key_metadata, self.key_rank, block_hash)
            for block_hash in request.block_hashes
        ]
        addresses = []
        sizes = []
        for block_id in request.block_ids:
            block_addresses, block_sizes = self._scatter_block(block_id)
            addresses.append(block_addresses)
            sizes.append(block_sizes)

        if self.routed_experts_cache is not None:
            for block_id, digest in zip(request.block_ids, request.block_hashes, strict=True):
                block = self.routed_experts_cache[block_id]
                keys.append(build_store_key(self.key_metadata, 0, digest, group_id=2))
                addresses.append([block.data_ptr()])
                sizes.append([block.numel() * block.element_size()])

        if request.state_destination is not None:
            if (request.state_unit_id is not None) != (self.key_metadata.state_schema is not None):
                raise ValueError('Store load state destination does not match registered schema mode.')
            if request.state_destination <= 0:
                raise ValueError('Mooncake load cannot write the reserved state slot')
            state_addresses, state_sizes = _scatter_state(
                self.state_rows, self.num_state_slots, request.state_destination)
            _append_swa(getattr(self, 'swa_rows', ()), request.swa_pages,
                        request.remote_block_count * self.key_metadata.block_size, state_addresses, state_sizes,
                        getattr(self, 'swa_ring', None))
            keys.append(build_store_key(self.key_metadata, self.tp_rank, request.block_hashes[-1], group_id=1))
            addresses.append(state_addresses)
            sizes.append(state_sizes)

        if self.key_metadata.tagged_shards:
            if len(keys) > len(self.publication_buffer):
                raise ValueError('Store load exceeds registered publication scratch capacity.')
            for index, (parts, lengths) in enumerate(zip(addresses, sizes, strict=True)):
                parts.append(self.publication_buffer[index].ctypes.data)
                lengths.append(PUBLICATION_ID_BYTES)

        return keys, addresses, sizes

    def _load(self, request: MooncakeStoreLoadRequest, ready_event: Any = None) -> bool:
        self.publication_digest = None
        self.state_publication_mismatch = False
        ready_wait_ms = 0.0
        try:
            keys, addresses, sizes = self._load_entries(request)
        finally:
            # Failed preparation must also drain previous users of these blocks.
            if ready_event is not None:
                start = time.perf_counter()
                _wait_for_gpu(ready_event)
                ready_wait_ms = (time.perf_counter() - start) * 1000
        total_bytes = sum(sum(block_sizes) for block_sizes in sizes)
        logger.info(
            'Mooncake Store interaction before: operation=load_batch_get_into_multi_buffers '
            'global_rank=%d tp_rank=%d tp_size=%d request_id=%s keys=%d '
            'fragments=%d bytes=%d state_slot=%s',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.request_id,
            len(keys),
            sum(len(parts) for parts in addresses),
            total_bytes,
            request.state_destination,
        )
        start = time.perf_counter()
        try:
            results = self.store.batch_get_into_multi_buffers(keys, addresses, sizes)
            results = list(results)
            if len(results) != len(keys):
                raise ValueError(
                    f'batch_get_into_multi_buffers returned {len(results)} results '
                    f'for {len(keys)} keys')
            if any(isinstance(result, bool) or not isinstance(result, int) for result in results):
                raise TypeError('batch_get_into_multi_buffers returned a non-integer result')
        except Exception as error:
            logger.error(
                'Mooncake Store interaction after: operation=load_batch_get_into_multi_buffers '
                'global_rank=%d tp_rank=%d tp_size=%d request_id=%s status=error '
                'keys=%d elapsed_ms=%.3f ready_wait_ms=%.3f error=%s',
                self.global_rank,
                self.tp_rank,
                self.tp_size,
                request.request_id,
                len(keys),
                (time.perf_counter() - start) * 1000,
                ready_wait_ms,
                error,
                exc_info=True,
            )
            return False

        # A short object leaves part of the destination stale, for every group.
        failed = [result != sum(parts) for result, parts in zip(results, sizes, strict=True)]
        num_failed = sum(failed)
        state_failed = request.state_destination is not None and failed[-1]
        log = logger.info if not num_failed else logger.error
        log(
            'Mooncake Store interaction after: operation=load_batch_get_into_multi_buffers '
            'global_rank=%d tp_rank=%d tp_size=%d request_id=%s status=%s '
            'keys=%d failed=%d state_failed=%s bytes=%d elapsed_ms=%.3f ready_wait_ms=%.3f',
            self.global_rank,
            self.tp_rank,
            self.tp_size,
            request.request_id,
            'ok' if not num_failed else 'partial_failure',
            len(keys),
            num_failed,
            state_failed,
            total_bytes,
            (time.perf_counter() - start) * 1000,
            ready_wait_ms,
        )
        if num_failed:
            return False
        if self.key_metadata.tagged_shards:
            tags = self.publication_buffer[:len(keys)]
            num_blocks = len(request.block_ids)
            kv_tags = tags[:num_blocks]
            # R3 objects exist only on the output rank, not in the common TP digest.
            if self.routed_experts_cache is not None and not np.array_equal(
                    kv_tags, tags[num_blocks:2 * num_blocks]):
                logger.warning('Rejecting mixed Store KV/R3 publications: request_id=%s', request.request_id)
                return False
            common_tags = kv_tags.tobytes()
            if request.state_destination is not None:
                # A shared prefix can acquire its state after the boundary KV was written.
                if not num_blocks:
                    return False
                if _envs.mooncake_store_strict_state_publication and not np.array_equal(tags[-1], kv_tags[-1]):
                    self.state_publication_mismatch = True
                    logger.warning('Rejecting mixed Store KV/state publications: request_id=%s tp_rank=%d',
                                   request.request_id, self.tp_rank)
                    return False
                # Always include state in the cross-TP consistency check.
                common_tags += tags[-1].tobytes()
            self.publication_digest = hashlib.sha256(common_tags).digest()
        return True

    def _copy_routes(self, request: MooncakeStoreLoadRequest) -> np.ndarray:
        """Finish the API history copy before releasing the load's blocks.

        This runs on the receiver thread and its own stream. The returned NumPy array owns a CPU tensor; no view into
        the GPU pool escapes.
        """
        cache = self.routed_experts_cache
        with torch.cuda.device(cache.device):
            stream = torch.cuda.Stream()
            routes = torch.empty((len(request.block_ids), *cache.shape[1:]),
                                 dtype=cache.dtype, device='cpu', pin_memory=True)
            with torch.cuda.stream(stream):
                try:
                    for index, block_id in enumerate(request.block_ids):
                        routes[index].copy_(cache[block_id], non_blocking=True)
                finally:
                    _wait_for_gpu(stream)
        return routes.view(-1, *cache.shape[-2:]).numpy()

    def run(self) -> None:
        while True:
            item = self.request_queue.get()
            try:
                if item is self._STOP:
                    return
                assert isinstance(item, _LoadTask)
                request = item.request
                logger.info(
                    'Mooncake KV load dequeued: global_rank=%d tp_rank=%d tp_size=%d '
                    'request_id=%s queue_wait_ms=%.3f',
                    self.global_rank,
                    self.tp_rank,
                    self.tp_size,
                    request.request_id,
                    (time.perf_counter() - item.enqueue_time) * 1000,
                )
                if self.fatal_error is not None:
                    continue
                try:
                    success = self._load(request, item.ready_event)
                    routes = None
                    if success and request.return_routed_experts and self.routed_experts_cache is not None:
                        routes = self._copy_routes(request)
                except _GPUFenceError as error:
                    self.fatal_error = error
                    continue
                except Exception:
                    success = False
                    logger.exception(
                        'Mooncake KV load failed before Store completion: '
                        'global_rank=%d tp_rank=%d request_id=%s',
                        self.global_rank,
                        self.tp_rank,
                        request.request_id,
                    )
                if success:
                    args = [request.request_id, success]
                    kwargs = {}
                    if routes is not None:
                        args.append(routes)
                    if self.publication_digest is not None:
                        kwargs['publication_digest'] = self.publication_digest
                    self.completion_callback(*args, **kwargs)
                elif self.state_publication_mismatch:
                    self.completion_callback(request.request_id, False, state_publication_mismatch=True)
                else:
                    self.completion_callback(request.request_id, success)
                logger.info(
                    'Mooncake KV load completed: global_rank=%d tp_rank=%d tp_size=%d '
                    'request_id=%s status=%s',
                    self.global_rank,
                    self.tp_rank,
                    self.tp_size,
                    request.request_id,
                    'ok' if success else 'error',
                )
            finally:
                self.request_queue.task_done()

    def close(self) -> None:
        """Drain accepted loads and stop the receiver exactly once."""
        with self._state_lock:
            if self._closed:
                if self.fatal_error is not None:
                    raise self.fatal_error
                return
            self._closed = True
        self.request_queue.join()
        self.request_queue.put(self._STOP)
        self.request_queue.join()
        self.join()
        if self.fatal_error is not None:
            raise self.fatal_error
