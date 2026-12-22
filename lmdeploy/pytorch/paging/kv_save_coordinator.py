# Copyright (c) OpenMMLab. All rights reserved.
"""Paging ownership for asynchronous external KV-cache saves.

Save workers read GPU cache after the model forward has been queued.  A request
may finish, be evicted, or release its own blocks before that asynchronous read
completes.  The connector cannot safely solve this with physical block IDs:
those locations may be reassigned by paging.  Instead, connector metadata
returns logical block leases, and this coordinator holds one paging reference
per save operation until every TP rank reaches a terminal state.

Lifecycle:

1. ``Scheduler.build_connector_meta`` asks the connector for save metadata.
2. :meth:`acquire` pins all logical blocks before metadata reaches workers.
3. Worker output is aggregated by the connector into completed operation IDs.
4. :meth:`release_completed_leases` releases the matching logical references.
5. Engine shutdown drains transfer queues before :meth:`clear` releases any
   leases whose final outputs were intentionally discarded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lmdeploy.pytorch.kv_connector import KVConnectorMetadata, KVOperationId

from .block_pool.contracts import HOLDER_KIND_STORE_UPLOAD, HolderRef

if TYPE_CHECKING:
    from .block_manager import BaseBlockManager


class KVSaveCoordinator:
    """Keep immutable GPU block snapshots alive until all TP ranks finish.

    Connectors own save planning and remote I/O. This coordinator owns only paging references, indexed by the
    connector's unique save operation ID. It does not own connector metadata or perform tensor copies.

    The operation ID, rather than request ID, is the key because one request can produce several independent suffix
    saves over its lifetime.
    """

    def __init__(self, block_manager: BaseBlockManager) -> None:
        self.block_manager = block_manager
        self._leases: dict[KVOperationId, np.ndarray] = {}

    def acquire(self, metadata: KVConnectorMetadata) -> None:
        """Acquire every save lease before metadata reaches model workers.

        Pinning first closes the race in which sequence cleanup releases its last reference after scheduling but before
        a worker reads the physical cache slot. Logical IDs let the block manager keep ownership stable even if ordinary
        sequence ownership disappears.
        """
        block_manager = self.block_manager
        for lease in metadata.get_save_block_leases():
            if lease.operation_id in self._leases:
                # A decode snapshot acquires ownership when accepted, before
                # its metadata is dispatched on the next normal forward.
                continue
            logical_block_ids = np.asarray(lease.logical_block_ids, dtype=np.int64)
            block_manager.pin_logical_blocks(logical_block_ids,
                                             holder=HolderRef(HOLDER_KIND_STORE_UPLOAD, int(lease.operation_id)))
            self._leases[lease.operation_id] = logical_block_ids

    def release_completed_leases(self, completed_save_ids: frozenset[KVOperationId]) -> None:
        """Release operations that reached a terminal state on every TP
        rank."""
        block_manager = self.block_manager
        for operation_id in completed_save_ids:
            logical_block_ids = self._leases.pop(operation_id, None)
            if logical_block_ids is not None:
                block_manager.release_logical_blocks(
                    logical_block_ids, holder=HolderRef(HOLDER_KIND_STORE_UPLOAD, int(operation_id)))

    def has_pending(self) -> bool:
        return bool(self._leases)

    def clear(self) -> None:
        """Release all leases after worker-side transfer queues have drained.

        Engine sleep/shutdown can intentionally discard prefetched completion outputs. Once workers are drained they can
        no longer read these blocks, so explicit per-operation completion is no longer required.
        """
        block_manager = self.block_manager
        for operation_id, logical_block_ids in self._leases.items():
            block_manager.release_logical_blocks(logical_block_ids,
                                                 holder=HolderRef(HOLDER_KIND_STORE_UPLOAD, int(operation_id)))
        self._leases.clear()
