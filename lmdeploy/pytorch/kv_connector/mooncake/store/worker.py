# Copyright (c) OpenMMLab. All rights reserved.
"""Worker-side implementation for the Mooncake Store connector."""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.kv_connector.base import KVCachePool, KVCacheValue, KVConnectorOutput, RequestId
from lmdeploy.utils import get_logger

from .data import (
    PUBLICATION_ID_BYTES,
    MooncakeStoreCompactStateSave,
    MooncakeStoreConfig,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreKeyMetadata,
    MooncakeStoreRegistration,
    MooncakeStoreStateRegistration,
    build_rl_store_cache_prefix,
    build_store_key,
)
from .lookup import LookupKeyServer
from .transfer_backend import TransferBackend, build_transfer_backend
from .worker_threads import KVCacheStoreRecvingThread, KVCacheStoreSendingThread

if TYPE_CHECKING:
    import numpy as np

    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.config import CacheConfig

logger = get_logger('lmdeploy')

StoreFactory = Callable[[], Any]


def _load_mooncake_store_factory() -> StoreFactory:
    """Import Mooncake only in a worker that actually enables the connector."""
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError as e:
        raise ImportError(
            'MooncakeStoreConnector requires the mooncake-transfer-engine package. '
            'Install it before enabling the connector.') from e
    return MooncakeDistributedStore


def _get_local_hostname() -> str:
    """Resolve the local address selected by the host routing table."""
    candidates = (
        (socket.AF_INET, ('8.8.8.8', 80)),
        (socket.AF_INET6, ('2001:4860:4860::8888', 80)),
    )
    for family, remote_address in candidates:
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect(remote_address)
                return str(sock.getsockname()[0])
        except OSError:
            continue
    raise RuntimeError('cannot determine the local hostname for Mooncake Store')


def _resolve_device_backend(extra_config: Mapping[str, Any], device_type: str) -> str:
    """Resolve the Mooncake transfer backend from the engine device.

    ``device_backend`` may be set explicitly in ``kv_connector_extra_config`` to
    ``'cuda'`` or ``'ascend'``, and must match ``CacheConfig.device_type``: a
    mismatched override would hand device addresses of one kind to a Store built
    for the other. The default ``'auto'`` follows the engine device so the same
    configuration works on both H200 and A3 without changes.
    """
    expected = 'ascend' if device_type == 'ascend' else 'cuda'
    backend = extra_config.get('device_backend', 'auto')
    if backend not in ('auto', 'cuda', 'ascend'):
        raise ValueError(
            "device_backend must be one of 'auto', 'cuda', 'ascend', "
            f'got {backend!r}')
    if backend == 'auto':
        return expected
    if backend != expected:
        raise ValueError(
            f'device_backend={backend!r} does not match the engine device {device_type!r}; '
            f"use device_backend={expected!r} or 'auto'")
    return backend


@dataclass
class StoreSession:
    """Detached segment and its wire identity; never owns cache tensors or
    threads."""

    store: Any
    backend: TransferBackend
    config: MooncakeStoreConfig
    ranks: tuple[int, int, int]
    role: str
    metadata: MooncakeStoreKeyMetadata
    layout: str

    def close(self) -> None:
        try:
            ret = self.backend.close_store(self.store)
            if ret not in (None, 0):
                logger.warning('Closing detached Mooncake Store returned %s', ret)
        finally:
            self.backend.close()


class MooncakeStoreWorker:
    """Worker-side component of the Mooncake Store connector."""

    _probe_incompatible = False

    def __init__(
        self,
        cache_config: CacheConfig,
        *,
        global_rank: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        kv_head_replica_num: int = 1,
        store_factory: StoreFactory | None = None,
        replicate_config: Any = None,
        session: StoreSession | None = None,
    ) -> None:
        kv_transfer_config = cast('KVTransferConfig', cache_config.kv_transfer_config)
        if global_rank < 0:
            raise ValueError('global_rank must be non-negative')
        if tp_size <= 0:
            raise ValueError('tp_size must be greater than 0')
        if tp_rank < 0 or tp_rank >= tp_size:
            raise ValueError(f'tp_rank must be in [0, {tp_size}), got {tp_rank}')
        if cache_config.window_size > 1:
            raise ValueError('Mooncake Store does not support sliding-window KV caches')
        if (_envs.mooncake_store_strict_state_publication and kv_transfer_config.is_kv_consumer
                and cache_config.has_store_checkpoints and cache_config.compact_state_capacity is None):
            raise ValueError('LMDEPLOY_MOONCAKE_STORE_STRICT_STATE_PUBLICATION=1 requires tagged compact '
                             'state shards. This hybrid reader uses untagged legacy shards.')

        self._cache_config = cache_config
        self.kv_role = kv_transfer_config.kv_role
        self.global_rank = global_rank
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.lookup_server: LookupKeyServer | None = None
        self.kv_recv_thread: KVCacheStoreRecvingThread | None = None
        self.kv_send_thread: KVCacheStoreSendingThread | None = None
        self._registered_regions: tuple[MooncakeStoreRegistration, ...] | None = None
        self._row_block_sizes: tuple[int, ...] | None = None
        self._registered_state_regions: tuple[MooncakeStoreStateRegistration, ...] = ()
        self._replicate_config = replicate_config
        self._completion_lock = threading.Lock()
        self._inflight_loads: set[RequestId] = set()
        self._completed_loads: dict[RequestId, bool] = {}
        self._completed_routes: dict[RequestId, np.ndarray] = {}
        self._routed_experts_cache: torch.Tensor | None = None
        self._completed_digests: dict[RequestId, bytes] = {}
        self._state_publication_mismatches: set[RequestId] = set()
        self._publication_buffer: np.ndarray | None = None
        self._inflight_save_ids: set[int] = set()
        self._completed_saves: dict[int, bool] = {}

        extra_config = kv_transfer_config.kv_connector_extra_config
        self._store_routes = bool(extra_config.get('store_routed_experts', False))
        cache_prefix = extra_config.get('cache_prefix', '')
        if extra_config.get('rl_weight_versioning', False):
            cache_prefix = build_rl_store_cache_prefix(cache_prefix, extra_config.get('weight_version'))
        self.key_metadata = MooncakeStoreKeyMetadata(
            model_name=extra_config.get('model_name', 'unnamed-model'),
            cache_prefix=cache_prefix,
            tp_size=tp_size,
            block_size=cache_config.block_size,
            kv_head_replica_num=kv_head_replica_num,
            store_routed_experts=self._store_routes,
        )

        if extra_config.get('rl_weight_versioning', False):
            logger.info('Mooncake Store namespace: model=%s cache_prefix=%s',
                        self.key_metadata.model_name, self.key_metadata.cache_prefix)

        config_path = extra_config.get('mooncake_config_path')
        self.store_config = MooncakeStoreConfig.load_from_config(config_path)
        self._registered_addresses: list[int] = []
        self._layout = None
        self._resume_metadata = None
        backend = _resolve_device_backend(extra_config, cache_config.device_type)
        if session is not None:
            device_type = 'npu' if backend == 'ascend' else backend
            if (session.config != self.store_config or session.ranks != self._rank_fields()
                    or session.role != self.kv_role or session.backend.device_type != device_type
                    or not extra_config.get('rl_weight_versioning')):
                raise RuntimeError('Mooncake Store configuration or rank changed during sleep')
            self._resume_metadata = session.metadata
            self._layout = session.layout
            self._transfer_backend = session.backend
            self.store = session.store
            return

        self._transfer_backend = build_transfer_backend(backend)
        if self._transfer_backend.device_type == 'cuda' and self.store_config.protocol == 'ascend':
            raise ValueError(
                "device_backend='cuda' is incompatible with protocol='ascend'; "
                "use device_backend='ascend' or an 'rdma'/'tcp' protocol in the "
                'Mooncake config')
        local_hostname = _get_local_hostname()
        factory = store_factory if store_factory is not None else _load_mooncake_store_factory()
        self.store: Any | None = self._create_store(factory)
        if (_envs.mooncake_store_selective_lease and cache_config.has_store_checkpoints
                and kv_transfer_config.is_kv_consumer and not callable(getattr(self.store, 'batch_probe_key', None))):
            raise RuntimeError('Selective state leases require MooncakeDistributedStore.batch_probe_key. '
                               'Upgrade Mooncake or set LMDEPLOY_MOONCAKE_STORE_SELECTIVE_LEASE=0.')
        self._setup_store(self.store, local_hostname)
        # Put placement is left to the master (or a caller-supplied policy).
        # Cross-segment transfers are handled natively by fabric-mem mode
        # (ASCEND_ENABLE_USE_FABRIC_MEM=1), the only supported Ascend path: the
        # HIXL fabric segment is reachable from every process, so a put landing
        # on another worker's segment no longer needs the CANN RTS IPC + HCCL
        # device-memory export that fails on this stack.  The earlier
        # per-worker preferred_segment pin is therefore removed; caller-supplied
        # replicate policies are still respected untouched.
        if getattr(self._transfer_backend, 'use_fabric_mem', False):
            logger.info(
                'Mooncake Store fabric-mem mode active (HIXL fabric segments); '
                'master placement is unrestricted and cross-segment transfers '
                'use the fabric path')

    def _rank_fields(self) -> tuple[int, int, int]:
        return self.global_rank, self.tp_rank, self.tp_size

    def _start_lookup_server(self) -> None:
        if (self.kv_role in ('kv_consumer', 'kv_both')
                and self.tp_rank == 0 and self.lookup_server is None):
            self.lookup_server = LookupKeyServer(self, self._cache_config)

    def _prepare_transfer_layout(
        self,
        registrations: tuple[MooncakeStoreRegistration, ...],
    ) -> tuple[int, ...]:
        num_gpu_blocks = self._cache_config.num_gpu_blocks
        if num_gpu_blocks <= 0:
            raise ValueError('Mooncake Store requires num_gpu_blocks greater than 0')
        row_block_sizes = []
        for registration in registrations:
            block_size, remainder = divmod(registration.size, num_gpu_blocks * registration.num_rows)
            if remainder != 0:
                raise ValueError(
                    f'registered region {registration.name!r} size '
                    f'{registration.size} is not divisible by num_gpu_blocks '
                    f'{num_gpu_blocks} blocks x {registration.num_rows} rows')
            if block_size <= 0:
                raise ValueError(
                    f'registered region {registration.name!r} has an empty block')
            row_block_sizes.append(block_size)
        return tuple(row_block_sizes)

    def _mark_load_finished(
        self,
        request_id: RequestId,
        success: bool,
        routed_experts: np.ndarray | None = None,
        publication_digest: bytes | None = None,
        state_publication_mismatch: bool = False,
    ) -> None:
        with self._completion_lock:
            self._inflight_loads.discard(request_id)
            self._completed_loads[request_id] = success
            if state_publication_mismatch:
                self._state_publication_mismatches.add(request_id)
            if routed_experts is not None:
                self._completed_routes[request_id] = routed_experts
            if success and publication_digest is not None:
                self._completed_digests[request_id] = publication_digest

    def _mark_save_finished(self, save_id: int, success: bool) -> None:
        with self._completion_lock:
            self._inflight_save_ids.discard(save_id)
            self._completed_saves[save_id] = success

    def _start_receiver(self) -> None:
        if self.kv_role not in ('kv_consumer', 'kv_both') or self.kv_recv_thread is not None:
            return
        registrations = self._registered_regions
        row_block_sizes = self._row_block_sizes
        if registrations is None or row_block_sizes is None:
            raise RuntimeError('Mooncake receiver cannot start before KV cache registration')
        store = self.store
        if store is None:
            raise RuntimeError('Mooncake Store is closed')

        receiver = KVCacheStoreRecvingThread(
            store=store,
            registrations=registrations,
            row_block_sizes=row_block_sizes,
            num_gpu_blocks=self._cache_config.num_gpu_blocks,
            key_metadata=self.key_metadata,
            global_rank=self.global_rank,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            completion_callback=self._mark_load_finished,
            publication_buffer=self._publication_buffer[1:] if self._publication_buffer is not None else None,
            state_registrations=self._registered_state_regions,
            routed_experts_cache=self._routed_experts_cache,
        )
        receiver.start()
        self.kv_recv_thread = receiver

    def _start_sender(self) -> None:
        if self.kv_role not in ('kv_producer', 'kv_both') or self.kv_send_thread is not None:
            return
        registrations = self._registered_regions
        row_block_sizes = self._row_block_sizes
        if registrations is None or row_block_sizes is None:
            raise RuntimeError('Mooncake sender cannot start before KV cache registration')
        store = self.store
        if store is None:
            raise RuntimeError('Mooncake Store is closed')

        sender = KVCacheStoreSendingThread(
            store=store,
            registrations=registrations,
            row_block_sizes=row_block_sizes,
            num_gpu_blocks=self._cache_config.num_gpu_blocks,
            key_metadata=self.key_metadata,
            global_rank=self.global_rank,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            completion_callback=self._mark_save_finished,
            publication_buffer=self._publication_buffer[0] if self._publication_buffer is not None else None,
            replicate_config=self._replicate_config,
            state_registrations=self._registered_state_regions,
            routed_experts_cache=self._routed_experts_cache,
        )
        sender.start()
        self.kv_send_thread = sender

    def _create_store(self, store_factory: StoreFactory) -> Any:
        logger.info(
            'Mooncake Store interaction before: operation=create global_rank=%d tp_rank=%d tp_size=%d',
            *self._rank_fields(),
        )
        start = time.perf_counter()
        store = store_factory()
        logger.info(
            'Mooncake Store interaction after: operation=create global_rank=%d tp_rank=%d tp_size=%d '
            'status=ok elapsed_ms=%.3f',
            *self._rank_fields(),
            (time.perf_counter() - start) * 1000,
        )
        return store

    def _setup_store(self, store: Any, local_hostname: str) -> None:
        config = self.store_config
        logger.info(
            'Mooncake Store interaction before: operation=setup global_rank=%d tp_rank=%d tp_size=%d '
            'local_hostname=%s metadata_server=%s global_segment_size=%d local_buffer_size=%d protocol=%s '
            'device_name=%s master_server_address=%s',
            *self._rank_fields(),
            local_hostname,
            config.metadata_server,
            config.global_segment_size,
            config.local_buffer_size,
            config.protocol,
            config.device_name,
            config.master_server_address,
        )
        start = time.perf_counter()
        ret = self._transfer_backend.setup_store(store, config, local_hostname)

        status = 'ok' if ret == 0 else 'error'
        log = logger.info if ret == 0 else logger.error
        log(
            'Mooncake Store interaction after: operation=setup global_rank=%d tp_rank=%d tp_size=%d '
            'status=%s elapsed_ms=%.3f ret=%s',
            *self._rank_fields(),
            status,
            (time.perf_counter() - start) * 1000,
            ret,
        )
        if ret != 0:
            raise RuntimeError(f'MooncakeDistributedStore.setup failed with return code {ret}')

    @staticmethod
    def _iter_cache_rows(kv_caches: Mapping[str, KVCacheValue]):
        for cache_name, value in kv_caches.items():
            if not isinstance(cache_name, str) or not cache_name:
                raise ValueError('KV cache names must be non-empty strings')
            if torch.is_tensor(value):
                yield cache_name, value
                continue
            if not isinstance(value, Sequence):
                raise TypeError(f'KV cache {cache_name!r} must be a tensor or a sequence of tensors')
            if not value:
                raise ValueError(f'KV cache {cache_name!r} contains no rows')
            for index, row in enumerate(value):
                if not torch.is_tensor(row):
                    raise TypeError(f'KV cache {cache_name!r} row {index} is not a tensor')
                yield f'{cache_name}[{index}]', row

    @classmethod
    def _build_registrations(
        cls,
        kv_caches: Mapping[str, KVCacheValue],
        *,
        owner_blocks: int | None = None,
    ) -> tuple[tuple[MooncakeStoreRegistration, ...], int]:
        registrations = []
        backing_storages = set()
        for name, row in cls._iter_cache_rows(kv_caches):
            # Accept both real tensors (``row.device`` is a ``torch.device``) and
            # the string-device fakes used in tests; normalize to a bare type
            # such as 'cuda' or 'npu' before validating.
            device_type = str(row.device).split(':')[0]
            if device_type not in ('cuda', 'npu') and not row.is_cuda:
                raise ValueError(
                    f'KV cache row {name!r} must be a CUDA tensor or NPU tensor, '
                    f'got device {device_type!r}')
            if not row.is_contiguous():
                raise ValueError(f'KV cache row {name!r} must be contiguous')
            num_rows = 1
            if owner_blocks is not None:
                if row.dim() < 3 or row.shape[1] != owner_blocks or not row.shape[0]:
                    raise ValueError(f'Expected owner {name!r} with shape [rows, {owner_blocks}, ...].')
                num_rows = row.shape[0]
            registrations.append(
                MooncakeStoreRegistration(
                    name=name,
                    address=int(row.data_ptr()),
                    size=int(row.numel()) * int(row.element_size()),
                    num_rows=num_rows,
                ))
            backing_storages.add(int(row.untyped_storage().data_ptr()))
        return tuple(registrations), len(backing_storages)

    @staticmethod
    def _build_state_registrations(
        state_cache_pools: Sequence[KVCachePool],
    ) -> tuple[tuple[MooncakeStoreStateRegistration, ...], int]:
        registrations = []
        backing_storages = set()
        for index, pool in enumerate(state_cache_pools):
            if pool.transfer_ranges == ():
                continue
            tensor = pool.tensor
            if not torch.is_tensor(tensor):
                raise TypeError(f'state cache pool {index} must be a tensor')
            # Same device rule as KV rows above: NPU state pools register like
            # CUDA ones, and CUDA-only host-memory test doubles keep working.
            device_type = str(tensor.device).split(':')[0]
            if device_type not in ('cuda', 'npu') and not tensor.is_cuda:
                raise ValueError(
                    f'state cache pool {index} must be a CUDA or NPU tensor, '
                    f'got device {device_type!r}')
            if not tensor.is_contiguous():
                raise ValueError(f'state cache pool {index} must be contiguous')
            entry_axis = int(pool.entry_axis)
            if entry_axis < 0 or entry_axis >= tensor.dim():
                raise ValueError(
                    f'state cache pool {index} entry_axis {entry_axis} is invalid for a '
                    f'{tensor.dim()}D tensor')
            storage = tensor.untyped_storage()
            storage_address = int(storage.data_ptr())
            if storage_address in backing_storages:
                continue
            slot_count = int(tensor.shape[entry_axis])
            slot_size = int(tensor.stride(entry_axis)) * int(tensor.element_size())
            if slot_count <= 0 or slot_size <= 0:
                raise ValueError(f'state cache pool {index} must contain non-empty slots')
            registrations.append(
                MooncakeStoreStateRegistration(
                    name=f'state_pool.{index}',
                    address=storage_address,
                    size=int(storage.nbytes()),
                    slot_count=slot_count,
                    slot_size=slot_size,
                    transfer_ranges=pool.transfer_ranges,
                ))
            backing_storages.add(storage_address)
        return tuple(registrations), len(backing_storages)

    def _register_buffer(
        self,
        registration: MooncakeStoreRegistration,
        index: int,
        total: int,
    ) -> None:
        logger.info(
            'Mooncake Store interaction before: operation=register_buffer global_rank=%d tp_rank=%d tp_size=%d '
            'index=%d/%d name=%s addr=%#x bytes=%d',
            *self._rank_fields(),
            index,
            total,
            registration.name,
            registration.address,
            registration.size,
        )
        start = time.perf_counter()
        ret = self._transfer_backend.register_buffer(self.store, registration)

        status = 'ok' if ret == 0 else 'error'
        log = logger.info if ret == 0 else logger.error
        log(
            'Mooncake Store interaction after: operation=register_buffer global_rank=%d tp_rank=%d tp_size=%d '
            'index=%d/%d name=%s status=%s elapsed_ms=%.3f ret=%s',
            *self._rank_fields(),
            index,
            total,
            registration.name,
            status,
            (time.perf_counter() - start) * 1000,
            ret,
        )
        if ret != 0:
            raise RuntimeError(
                f'Mooncake register_buffer failed for {registration.name!r} with return code {ret}')
        if self._layout is not None:
            self._registered_addresses.append(registration.address)

    def _layout_fingerprint(self, kv_caches, state_registrations, row_block_sizes, cache_schema):
        """Identify the wire format, not addresses, capacities, or cache
        policy."""
        config = self._cache_config
        layout = dict(
            protocol='lmdeploy-mooncake-full-state-v1',
            schema=cache_schema,
            tp_size=self.tp_size,
            kv_head_replica_num=self.key_metadata.kv_head_replica_num,
            block_size=config.block_size,
            kernel_block_size=config.kernel_block_size,
            dcp=config.dcp,
            quant_policy=int(config.quant_policy),
            token_lookahead=config.prefix_cache_token_lookahead,
            replay_buffer_len=config.replayssm_buffer_len if config.enable_replayssm else None,
            states_shapes=config.states_shapes if config.has_store_checkpoints else [],
            kv_rows=[(name, str(row.dtype), size)
                     for (name, row), size in zip(self._iter_cache_rows(kv_caches), row_block_sizes)],
            state_rows=[(r.name, r.size // (r.slot_count * r.slot_size), r.slot_size, r.transfer_ranges)
                        for r in state_registrations],
        )
        if config.bounded_swa:
            layout['protocol'] = 'lmdeploy-mooncake-owner-blocks-v1'
            layout['owner_rows'] = [tensor.shape[0] for _, tensor in self._iter_cache_rows(kv_caches)]
        return hashlib.sha256(json.dumps(layout, sort_keys=True, default=str).encode()).hexdigest()

    def register_kv_caches(
        self,
        kv_caches: Mapping[str, KVCacheValue],
        *,
        state_cache_pools: Sequence[KVCachePool] = (),
        cache_schema: str = '',
        state_cache_schema: str | None = None,
        routed_experts_cache: torch.Tensor | None = None,
    ) -> None:
        """Register standard KV rows and owning linear-attention pools."""
        bounded = self._cache_config.bounded_swa
        if bounded:
            state_cache_pools = ()
        if not kv_caches and not state_cache_pools:
            raise ValueError(
                'No KV cache rows or state pools were provided for Mooncake Store registration')

        compact = self._cache_config.compact_state_capacity is not None
        if compact != (state_cache_schema is not None):
            raise ValueError('Compact Store registration requires its explicit state schema; legacy must omit it.')
        if compact:
            capacity = self._cache_config.compact_state_capacity
            if len(state_cache_pools) != 1:
                raise ValueError('Compact Store requires one owning packed unit pool.')
            pool = state_cache_pools[0]
            tensor = pool.tensor
            if (pool.entry_axis != 0 or tensor.ndim != 2 or tensor.dtype != torch.uint8
                    or tensor.shape[0] != capacity.num_units
                    or tensor.data_ptr() != tensor.untyped_storage().data_ptr()
                    or tensor.numel() * tensor.element_size() != tensor.untyped_storage().nbytes()):
                raise ValueError('Compact Store must register the entire unified owning unit pool.')
            ranges = pool.transfer_ranges
            end = 0
            if not ranges:
                raise ValueError('Compact Store requires explicit padding-free field ranges.')
            for offset, size in ranges:
                if offset < end or size <= 0 or offset + size > tensor.stride(0):
                    raise ValueError('Compact Store field ranges must be ordered, disjoint and within each unit.')
                end = offset + size
        route_shape = None
        route_registrations = ()
        if self._store_routes and self.tp_rank == 0:
            if routed_experts_cache is None:
                raise ValueError('R3 Store requires a GPU block pool on the output rank.')
            if (routed_experts_cache.dtype != torch.uint16 or routed_experts_cache.ndim != 4
                    or tuple(routed_experts_cache.shape[:2]) !=
                    (self._cache_config.num_gpu_blocks, self._cache_config.block_size)):
                raise ValueError('R3 pool must have shape [blocks, block_size, layers, topk] and dtype uint16.')
            route_registrations, _ = self._build_registrations({'routed_experts': routed_experts_cache})
            route_shape = tuple(routed_experts_cache.shape[-2:])
        elif routed_experts_cache is not None:
            raise ValueError('Only the output rank may register an enabled R3 pool.')
        self._routed_experts_cache = routed_experts_cache
        self.key_metadata = replace(self.key_metadata, state_schema=state_cache_schema,
                                    routed_experts_shape=route_shape)
        registrations, backing_storages = (
            self._build_registrations(kv_caches, owner_blocks=self._cache_config.num_gpu_blocks if bounded else None)
            if kv_caches else ((), 0))
        state_registrations, state_backing_storages = self._build_state_registrations(state_cache_pools)
        row_block_sizes = self._prepare_transfer_layout(registrations) if registrations else ()
        # Publish the same immutable identity to lookup and both transfer threads.
        extra = self._cache_config.kv_transfer_config.kv_connector_extra_config
        # Check layouts even without a wire fingerprint, without changing existing Store keys.
        reusable = self.store_config.global_segment_size > 0 and extra.get('rl_weight_versioning')
        publish_layout = cache_schema or self._cache_config.swa_alignment
        if publish_layout or reusable:
            layout = self._layout_fingerprint(kv_caches, state_registrations, row_block_sizes, cache_schema)
            if self._resume_metadata is not None and layout != self._layout:
                raise RuntimeError('Mooncake Store cache layout changed during sleep')
            if reusable:
                self._layout = layout
            if publish_layout:
                self.key_metadata = replace(self.key_metadata, layout_fingerprint=layout)
        publication_registration = ()
        if compact:
            # Registered host tags avoid GPU copies/synchronization in the I/O threads.
            # Sender and receiver use disjoint rows; GET needs one extra row for state.
            load_rows = self._cache_config.num_gpu_blocks * (2 if route_shape else 1) + 1
            rows = 1 + (load_rows if self.kv_role != 'kv_producer' else 0)
            buf = np.empty((rows, PUBLICATION_ID_BYTES), dtype=np.uint8)
            self._publication_buffer = buf
            publication_registration = (MooncakeStoreRegistration('publication_ids', buf.ctypes.data, buf.nbytes),)
            self.key_metadata = replace(self.key_metadata, tagged_shards=True)
        if self._resume_metadata is not None and self.key_metadata != self._resume_metadata:
            raise RuntimeError('Mooncake Store namespace or schema changed during sleep')
        total = len(registrations) + len(state_registrations) + len(route_registrations) + len(publication_registration)
        total_bytes = sum(registration.size for registration in registrations)
        total_bytes += sum(registration.size for registration in state_registrations)
        total_bytes += sum(registration.size for registration in route_registrations)
        for index, registration in enumerate(registrations, start=1):
            self._register_buffer(registration, index, total)
        for index, registration in enumerate(state_registrations, start=len(registrations) + 1):
            self._register_buffer(
                MooncakeStoreRegistration(registration.name, registration.address, registration.size),
                index,
                total,
            )
        for registration in publication_registration:
            self._register_buffer(registration, len(registrations) + len(state_registrations) + 1, total)
            total_bytes += registration.size
        self._registered_regions = registrations
        for index, registration in enumerate(route_registrations, start=total - len(route_registrations) + 1):
            self._register_buffer(registration, index, total)
        self._row_block_sizes = row_block_sizes
        self._registered_state_regions = state_registrations
        if registrations:
            self._start_receiver()
            self._start_sender()
        self._start_lookup_server()
        logger.info(
            'Mooncake KV cache registration complete: global_rank=%d tp_rank=%d tp_size=%d '
            'backing_storages=%d registered_regions=%d state_regions=%d bytes=%d',
            *self._rank_fields(),
            backing_storages + state_backing_storages,
            total,
            len(state_registrations),
            total_bytes,
        )

    def start_load_kv(self, connector_metadata: MooncakeStoreConnectorMetadata) -> None:
        """Submit each new request to the background receiver once."""
        for request in connector_metadata.load_requests:
            if request.state_destination is not None:
                if self._cache_config.bounded_swa:
                    raise ValueError('Block-only Store cannot load an auxiliary state checkpoint.')
                if (request.state_unit_id is not None) != (self.key_metadata.state_schema is not None):
                    raise ValueError('Store load state destination does not match registered schema mode.')
        receiver = self.kv_recv_thread
        if connector_metadata.load_requests and receiver is None:
            raise RuntimeError('Mooncake KV-cache receiver is not initialized')
        ready_event = None
        if connector_metadata.load_requests:
            ready_event = self._transfer_backend.make_ready_event()
            ready_event.record()
        for request in connector_metadata.load_requests:
            request_id = request.request_id
            with self._completion_lock:
                if request_id in self._inflight_loads or request_id in self._completed_loads:
                    continue
                self._inflight_loads.add(request_id)
            assert receiver is not None
            try:
                receiver.add_request(request, ready_event)
            except Exception:
                ready_event.synchronize()
                self._mark_load_finished(request_id, False)
                raise

    def start_save_kv(self, connector_metadata: MooncakeStoreConnectorMetadata) -> None:
        """Fence the compute stream and submit immutable full-block saves."""
        requests = connector_metadata.save_requests
        if not requests:
            return
        for request in requests:
            if request.state is not None:
                if self._cache_config.bounded_swa:
                    raise ValueError('Block-only Store cannot save an auxiliary state checkpoint.')
                direct = isinstance(request.state, MooncakeStoreCompactStateSave)
                if direct != (self.key_metadata.state_schema is not None):
                    raise ValueError('Store save state source does not match registered schema mode.')
        sender = self.kv_send_thread
        if sender is None:
            raise RuntimeError('Mooncake KV-cache sender is not initialized')

        ready_event = self._transfer_backend.make_ready_event()
        ready_event.record()
        for request in requests:
            save_id = request.save_id
            with self._completion_lock:
                if save_id in self._inflight_save_ids or save_id in self._completed_saves:
                    continue
                self._inflight_save_ids.add(save_id)
            try:
                sender.add_request(request, ready_event)
            except Exception:
                ready_event.synchronize()
                self._mark_save_finished(save_id, False)
                raise

    def get_finished(self) -> KVConnectorOutput:
        """Return rank-local terminal transfer progress since the last poll."""
        for thread in (self.kv_send_thread, self.kv_recv_thread):
            if thread is not None and thread.fatal_error is not None:
                raise thread.fatal_error
        with self._completion_lock:
            completed_loads = set(self._completed_loads)
            failed_receiving = {request_id for request_id, success in self._completed_loads.items() if not success}
            self._completed_loads.clear()
            routed_experts = self._completed_routes
            self._completed_routes = {}
            digests, self._completed_digests = self._completed_digests, {}
            mismatches, self._state_publication_mismatches = self._state_publication_mismatches, set()
            completed_save_ids = set(self._completed_saves)
            failed_save_ids = {save_id for save_id, success in self._completed_saves.items() if not success}
            self._completed_saves.clear()
        return KVConnectorOutput(
            completed_save_ids=completed_save_ids or None,
            finished_receiving=completed_loads or None,
            publication_digests=digests,
            failed_receiving=failed_receiving,
            state_publication_mismatches=mismatches,
            failed_save_ids=failed_save_ids,
            routed_experts=routed_experts,
        )

    def _probe_state_keys(self, candidates: list[str]) -> list[int]:
        """Native bindings need not expose an inspectable signature."""
        try:
            return self.store.batch_probe_key(candidates, policy='LastHitOnly', candidate_size=self.tp_size)
        except TypeError:
            # Lease every candidate now and use a single combined RPC thereafter.
            self._probe_incompatible = True
            logger.warning('Mooncake batch_probe_key rejected policy/candidate_size. '
                           'Falling back to batch_is_exist for this worker.')
            return self.store.batch_is_exist(candidates)

    def lookup(self, token_len: int, block_hashes: Sequence[bytes], *, recompute_blocks: int = 0,
               coverage_limit: int = 0) -> int | tuple[int, int]:
        """Find the deepest recoverable prefix.

        With a coverage limit, also return the deepest recoverable state at or below that limit. Both results use the
        same Store existence query.
        """
        store = self.store
        if store is None:
            return (0, 0) if coverage_limit else 0

        key_metadata = self.key_metadata
        if self._cache_config.compact_state_capacity is not None and key_metadata.state_schema is None:
            raise RuntimeError('Compact Store lookup requires registered recovery schema.')
        block_size = key_metadata.block_size
        full_blocks = min(token_len // block_size, len(block_hashes))
        is_hybrid = self._cache_config.has_store_checkpoints
        lookup_alignment = (self._cache_config.state_lookup_alignment if is_hybrid
                            else getattr(self._cache_config, 'lookup_alignment', block_size))
        align_blocks = max(1, lookup_alignment // block_size)
        # Keep the draft recompute margin outside the reusable boundary.
        full_blocks = max(0, full_blocks - recompute_blocks) // align_blocks * align_blocks + recompute_blocks
        if full_blocks <= recompute_blocks:
            return (0, 0) if coverage_limit else 0

        unique_kv_ranks = key_metadata.num_kv_head_shards
        keys = [
            build_store_key(key_metadata, rank, block_hashes[block_index])
            for block_index in range(full_blocks)
            for rank in range(unique_kv_ranks)
        ]

        def state_keys(blocks: int) -> list[str]:
            # Each candidate has all TP ranks, even if FA KV heads are replicated.
            return [
                build_store_key(key_metadata, rank, block_hashes[index], group_id=1)
                for index in range(align_blocks - 1, blocks, align_blocks)
                for rank in range(self.tp_size)
            ]

        # Lease the entire FA prefix during existence lookup, including any
        # GPU hits. Only recurrent checkpoints can be skipped during recovery.
        selective = is_hybrid and _envs.mooncake_store_selective_lease and not self._probe_incompatible
        if is_hybrid and not selective:
            keys.extend(state_keys(full_blocks - recompute_blocks))
        route_offset = len(keys)
        if self._store_routes:
            keys.extend(build_store_key(key_metadata, 0, digest, group_id=2)
                        for digest in block_hashes[:full_blocks - recompute_blocks])
        logger.info(
            'Mooncake Store interaction before: operation=lookup_batch_is_exist '
            'global_rank=%d tp_rank=%d tp_size=%d token_len=%d blocks=%d candidate_keys=%d',
            *self._rank_fields(),
            token_len,
            full_blocks,
            len(keys),
        )
        start = time.perf_counter()
        try:
            exists_states = store.batch_is_exist(keys)
            if len(exists_states) != len(keys):
                raise ValueError(
                    f'batch_is_exist returned {len(exists_states)} states for {len(keys)} keys')
        except Exception as e:
            logger.error(
                'Mooncake Store interaction after: operation=lookup_batch_is_exist '
                'global_rank=%d tp_rank=%d tp_size=%d token_len=%d blocks=%d candidate_keys=%d '
                'status=error elapsed_ms=%.3f error=%s',
                *self._rank_fields(),
                token_len,
                full_blocks,
                len(keys),
                (time.perf_counter() - start) * 1000,
                e,
                exc_info=True,
            )
            return (0, 0) if coverage_limit else 0

        matched_blocks = 0
        for block_index in range(full_blocks):
            offset = block_index * unique_kv_ranks
            if not all(
                    exists_states[offset + rank] == 1
                    for rank in range(unique_kv_ranks)):
                break
            matched_blocks += 1
        fa_matched_tokens = matched_blocks * block_size
        # The final MTP row depends on the following token. Apply the sequence's
        # rewind policy once, before choosing an exact recurrent-state boundary.
        matched_blocks = max(0, matched_blocks - recompute_blocks)
        if self._store_routes:
            for block_index in range(matched_blocks):
                if exists_states[route_offset + block_index] != 1:
                    matched_blocks = block_index
                    break
        if not is_hybrid:
            matched_blocks = matched_blocks // align_blocks * align_blocks
        matched_tokens = matched_blocks * block_size
        predecessor = 0
        probed_keys = 0
        if is_hybrid:
            matched_tokens = 0
            state_offset = full_blocks * unique_kv_ranks
            if selective and matched_blocks >= align_blocks:
                # Probe only reachable boundaries. LastHitOnly rechecks and leases
                # the deepest complete group, returning coverage for earlier ones.
                candidates = state_keys(matched_blocks)
                probed_keys = len(candidates)
                state_offset = 0
                try:
                    exists_states = self._probe_state_keys(candidates)
                    if len(exists_states) != len(candidates) or any(value not in (0, 1) for value in exists_states):
                        raise ValueError('Invalid batch_probe_key result')
                except Exception:
                    logger.exception('Mooncake Store lookup_batch_probe_key failed for %d state keys', len(candidates))
                    return (0, 0) if coverage_limit else 0
            # Only the state at the resume boundary is required. Earlier state
            # checkpoints may be absent even when the FA prefix is complete.
            for state_index in range(matched_blocks // align_blocks - 1, -1, -1):
                offset = state_offset + state_index * self.tp_size
                if all(exists_states[offset + rank] == 1 for rank in range(self.tp_size)):
                    step = (state_index + 1) * align_blocks * block_size
                    if not matched_tokens:
                        matched_tokens = step
                    if not coverage_limit:
                        break
                    if step <= coverage_limit:
                        predecessor = step
                        break
        logger.info(
            'Mooncake Store interaction after: operation=%s '
            'global_rank=%d tp_rank=%d tp_size=%d token_len=%d blocks=%d candidate_keys=%d '
            'status=ok fa_matched_tokens=%d matched_tokens=%d elapsed_ms=%.3f',
            'lookup_batch_is_exist+batch_probe_key' if probed_keys and not self._probe_incompatible
            else 'lookup_batch_is_exist',
            *self._rank_fields(),
            token_len,
            full_blocks,
            len(keys) + probed_keys,
            fa_matched_tokens,
            matched_tokens,
            (time.perf_counter() - start) * 1000,
        )
        return (matched_tokens, predecessor) if coverage_limit else matched_tokens

    def _stop_io(self) -> None:
        lookup_server = self.lookup_server
        self.lookup_server = None
        if lookup_server is not None:
            lookup_server.close()

        receiver = self.kv_recv_thread
        if receiver is not None:
            receiver.close()
            self.kv_recv_thread = None

        sender = self.kv_send_thread
        if sender is not None:
            sender.close()
            self.kv_send_thread = None

    def suspend(self) -> StoreSession | None:
        """Drain I/O and return only the self-hosted segment, never its old
        addresses."""
        if self._layout is None:
            self.shutdown()
            return None
        self._stop_io()
        try:
            for address in self._registered_addresses:
                ret = self._transfer_backend.unregister_buffer(self.store, address)
                if ret != 0:
                    raise RuntimeError(f'Mooncake unregister_buffer failed with return code {ret}')
        except Exception:
            self.shutdown()
            raise
        session = StoreSession(self.store, self._transfer_backend, self.store_config, self._rank_fields(),
                               self.kv_role, self.key_metadata, self._layout)
        self.store = None
        self._routed_experts_cache = None
        self._publication_buffer = None
        return session

    def shutdown(self) -> None:
        """Drain and close unless ownership passed to a detached session."""
        self._stop_io()
        store = self.store
        self.store = None
        if store is not None:
            logger.info('Mooncake Store interaction before: operation=close global_rank=%d tp_rank=%d tp_size=%d',
                        *self._rank_fields())
            start = time.perf_counter()
            ret = self._transfer_backend.close_store(store)
            status = 'ok' if ret in (None, 0) else 'error'
            log = logger.info if status == 'ok' else logger.warning
            log('Mooncake Store interaction after: operation=close global_rank=%d tp_rank=%d tp_size=%d '
                'status=%s elapsed_ms=%.3f ret=%s',
                *self._rank_fields(), status, (time.perf_counter() - start) * 1000, ret)
            self._transfer_backend.close()
        self._routed_experts_cache = None
        self._publication_buffer = None
