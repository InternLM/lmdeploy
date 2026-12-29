# Copyright (c) OpenMMLab. All rights reserved.
"""Base interfaces for external KV-cache connectors.

A connector has a scheduler-side instance and one worker-side instance per model worker. The scheduler instance
discovers external cache hits and builds serializable metadata for a model step. Worker instances consume that metadata
to load or save the GPU KV cache.

The interface intentionally contains only the lifecycle needed by lmdeploy's PyTorch engine.
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from lmdeploy.pytorch.prefix_cache_state import StorePrefix

if TYPE_CHECKING:
    import numpy as np

    from lmdeploy.pytorch.messages import SchedulerSequence
    from lmdeploy.pytorch.paging.compact_state import StateReference

RequestId = int
KVOperationId = int
KVCacheValue = torch.Tensor | Sequence[torch.Tensor]


@dataclass(frozen=True)
class KVCachePool:
    """One owning pool and its transferable byte ranges within each entry.

    ``transfer_ranges`` contains (offset, size) pairs within the trailing
    payload. None transfers the whole entry; an empty tuple transfers nothing.
    """

    tensor: torch.Tensor
    entry_axis: int
    transfer_ranges: tuple[tuple[int, int], ...] | None = None
    # Optional logical slot -> physical entry for variable-width state pools.
    slot_indices: tuple[int, ...] | None = None


class KVConnectorRole(enum.Enum):
    """Process role of a KV connector instance."""

    SCHEDULER = enum.auto()
    WORKER = enum.auto()


@dataclass
class KVConnectorStepInput:
    """Paging snapshot offered to a connector for one engine step."""

    running: list['SchedulerSequence'] = field(default_factory=list)
    connector_token_lens: tuple[int, ...] = ()
    connector_block_ids: tuple[tuple[int, ...], ...] = ()
    connector_logical_block_ids: tuple[tuple[int, ...], ...] = ()
    connector_state_ids: tuple[int, ...] = ()
    # Already copied snapshots transferred to the connector after acceptance.
    connector_snapshot_ids: tuple[int, ...] = ()
    is_decode_checkpoint: bool = False
    # Scheduler-local producer identities. Worker metadata serializes IDs only.
    compact_state_references: tuple['StateReference | None', ...] = ()


class KVConnectorMetadata(ABC):
    """Scheduler-to-worker metadata for one engine step.

    Implementations must remain serializable because distributed executors may send an instance to model workers through
    multiprocessing RPC.
    """

    def get_save_block_leases(self) -> tuple['KVSaveBlockLease', ...]:
        """Return scheduler-owned block leases required by this step."""
        return ()

    def get_state_save_copies(self) -> tuple[tuple[int, int], ...]:
        """Return host (runtime, snapshot) slot pairs copied after forward."""
        return ()


@dataclass(frozen=True)
class KVSaveBlockLease:
    """Logical blocks kept alive until one save operation completes."""

    operation_id: KVOperationId
    logical_block_ids: tuple[int, ...]


@dataclass
class KVConnectorOutput:
    """Worker connector progress returned by one executor step.

    Completion sets are rank-local until the executor aggregates every TP
    worker. Load completions use request IDs because a request is paused while
    its single active load completes. Save completions need operation IDs
    because chunked prefill can enqueue several concurrent saves for the same
    request. Save completion is terminal whether the Store write succeeded or
    failed, allowing the scheduler to release its block lease in either case.
    ``failed_save_ids`` and ``failed_receiving`` may arrive before all workers
    finish. The scheduler-side connector retains these failures until completion;
    state slots and FA block IDs need not share an address space.
    """

    completed_save_ids: set[KVOperationId] | None = None
    finished_receiving: set[RequestId] | None = None
    failed_receiving: set[RequestId] = field(default_factory=set)
    failed_save_ids: set[KVOperationId] = field(default_factory=set)
    # Independent CPU copies of only the suffix loaded by the output rank.
    routed_experts: dict[RequestId, 'np.ndarray'] = field(default_factory=dict)
    # Digest of the ordered object publications actually read by this worker.
    publication_digests: dict[RequestId, bytes] = field(default_factory=dict)
    # Subset of failed_receiving eligible for a shallower, strictly checked load.
    state_publication_mismatches: set[RequestId] = field(default_factory=set)


@dataclass(frozen=True)
class KVLoadResult:
    """Backend-neutral terminal result for one asynchronous KV load.

    Attributes:
        request_id: Key-like identity of the load. It is the owning
            ``SchedulerSequence.seq_id``; a request has at most one active
            external load, so no separate load-operation ID is needed.
        success: Value-like terminal status. ``True`` lets paging publish the
            loaded prefix, while ``False`` makes paging discard it and fall
            back to local computation.
    """

    request_id: RequestId
    success: bool
    routed_experts: 'np.ndarray | None' = None


@dataclass(frozen=True)
class KVConnectorResult:
    """Backend-neutral updates passed from a connector to paging.

    Attributes:
        load_results: Terminal load records. In each record,
            ``KVLoadResult.request_id`` is the key-like request identity and
            ``KVLoadResult.success`` is its value-like outcome.
        completed_save_ids: Terminal save operation IDs. Each element matches a ``KVSaveBlockLease``
            ``operation_id``; membership alone tells paging to release that
            operation's pinned logical blocks. There is no value because save
            completion is terminal whether the Store write succeeded or
            failed. One request may own several IDs during chunked prefill.
        num_failed_saves: Number of completed save operations that failed on
            at least one worker.
    """

    load_results: tuple[KVLoadResult, ...] = ()
    completed_save_ids: frozenset[KVOperationId] = frozenset()
    num_failed_saves: int = 0


class KVConnectorOutputAggregator:
    """Accumulate rank-local completions until every worker reports them.

    Worker connectors return only completions observed since their previous
    poll. TP workers may finish the same operation on different engine steps,
    so this executor-owned object remembers which worker slots have reported
    each ID. An ID is emitted once all ``world_size`` slots have reported it,
    then its accumulated state is removed.

    Save and load completions use different identities: saves use operation
    IDs because one request may have several concurrent save waves, while loads
    use request IDs because one request has at most one active external load.
    """

    def __init__(self, world_size: int) -> None:
        # Number of rank-local outputs required to publish one completion.
        self.world_size = world_size
        # Save operation ID -> executor worker slots that reported it terminal.
        # The slots are positions in ``outputs``, not distributed global ranks.
        self._saving_ranks: dict[KVOperationId, set[int]] = {}
        # Load request ID -> executor worker slots that finished receiving it.
        # Load success is carried separately by ``failed_receiving``.
        self._receiving_ranks: dict[RequestId, set[int]] = {}
        self._routed_experts: dict[RequestId, np.ndarray] = {}
        self._publication_digests: dict[RequestId, bytes | None] = {}

    def _aggregate_completions(
        self,
        rank_completions: Sequence[set[RequestId] | None],
        rank_state: dict[RequestId, set[int]],
    ) -> set[RequestId] | None:
        """Return IDs newly reported by every worker slot.

        ``rank_completions[rank]`` contains the IDs newly reported by that
        worker slot. ``rank_state`` maps each ID to all slots accumulated over
        previous calls. Completed IDs are removed from ``rank_state`` after
        being returned. Although the annotation uses ``RequestId``, the same
        integer-ID logic is also used for save operation IDs.
        """
        completed = set()
        for rank, request_ids in enumerate(rank_completions):
            for request_id in request_ids or ():
                ranks = rank_state.setdefault(request_id, set())
                ranks.add(rank)
                if len(ranks) == self.world_size:
                    completed.add(request_id)
        for request_id in completed:
            rank_state.pop(request_id, None)
        return completed or None

    def aggregate(
        self,
        outputs: Sequence[KVConnectorOutput | None],
    ) -> KVConnectorOutput:
        """Merge one rank-local output per worker into all-rank progress.

        Save/load completions wait for every worker. Failures are published immediately and retained by the scheduler
        until every worker has stopped accessing the operation's buffers.
        """
        if len(outputs) != self.world_size:
            raise ValueError(
                f'expected {self.world_size} TP connector outputs, got {len(outputs)}')
        saving_by_rank: list[set[KVOperationId] | None] = []
        receiving_by_rank: list[set[RequestId] | None] = []
        failed_receiving = set()
        state_publication_mismatches = set()
        failed_save_ids = set()
        for output in outputs:
            if output is None:
                saving_by_rank.append(None)
                receiving_by_rank.append(None)
                continue
            saving_by_rank.append(output.completed_save_ids)
            receiving_by_rank.append(output.finished_receiving)
            failed_receiving.update(output.failed_receiving)
            state_publication_mismatches.update(output.state_publication_mismatches)
            failed_save_ids.update(output.failed_save_ids)
            self._routed_experts.update(output.routed_experts)
            for req_id in output.finished_receiving or ():
                if req_id in output.failed_receiving:
                    continue
                digest = output.publication_digests.get(req_id)
                if self._publication_digests.setdefault(req_id, digest) != digest:
                    from lmdeploy.utils import get_logger
                    get_logger('lmdeploy').warning('Rejecting mixed Store shard publications: request_id=%s', req_id)
                    failed_receiving.add(req_id)
        finished_receiving = self._aggregate_completions(receiving_by_rank, self._receiving_ranks)
        for req_id in finished_receiving or ():
            self._publication_digests.pop(req_id, None)
        return KVConnectorOutput(
            completed_save_ids=self._aggregate_completions(
                saving_by_rank,
                self._saving_ranks,
            ),
            finished_receiving=finished_receiving,
            failed_receiving=failed_receiving,
            state_publication_mismatches=state_publication_mismatches,
            failed_save_ids=failed_save_ids,
            routed_experts={request_id: self._routed_experts.pop(request_id)
                            for request_id in finished_receiving or () if request_id in self._routed_experts},
        )

    def clear(self) -> None:
        """Discard partial completions when pending executor work is reset."""
        self._saving_ranks.clear()
        self._receiving_ranks.clear()
        self._routed_experts.clear()
        self._publication_digests.clear()


class KVConnectorBase(ABC):
    """Common scheduler- and worker-side contract for KV connectors."""

    def __init__(self, role: KVConnectorRole) -> None:
        if not isinstance(role, KVConnectorRole):
            raise TypeError(f'role must be a KVConnectorRole, got {type(role).__name__}')
        self._connector_metadata: KVConnectorMetadata | None = None

    # Worker-side metadata lifecycle.

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Bind scheduler metadata before executing one model step."""
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self) -> None:
        """Clear scheduler metadata after executing one model step."""
        self._connector_metadata = None

    def _get_connector_metadata(self) -> KVConnectorMetadata:
        """Return currently bound metadata for use inside a connector."""
        assert self._connector_metadata is not None, 'connector metadata is not bound'
        return self._connector_metadata

    # Worker-side methods.

    def register_kv_caches(
        self,
        kv_caches: Mapping[str, KVCacheValue],
        *,
        state_cache_pools: Sequence[KVCachePool] = (),
        cache_schema: str = '',
        state_cache_schema: str | None = None,
        routed_experts_cache: torch.Tensor | None = None,
    ) -> None:
        """Register GPU KV-cache tensors with the external store.

        ``state_cache_pools`` contains owning pools for non-paged state caches.
        ``cache_schema`` describes logical layouts hidden by packed byte pools.
        This is a no-op for connectors that do not require memory registration.
        Implementations must not retain temporary tensor views in a way that
        changes ownership of the underlying cache allocation.
        """
        return None

    def start_load_kv(self) -> None:
        """Submit loads described by the currently bound metadata."""
        return None

    def start_save_kv(self) -> None:
        """Submit saves after the current model forward has been queued."""
        return None

    def get_finished(self) -> KVConnectorOutput:
        """Return rank-local terminal transfer progress since the last poll."""
        return KVConnectorOutput()

    def shutdown(self) -> None:
        """Drain asynchronous work and release connector resources."""
        return None

    # Scheduler-side methods.

    def prefetch_lookups(self, requests: Sequence['SchedulerSequence']) -> None:
        """Start bounded metadata-only queries for waiting prefill candidates.

        Results remain connector-owned until ordinary admission consumes them. This must not allocate or pin paging
        resources, or change sequence state. Connectors without an asynchronous lookup path may ignore this hint.
        """
        return None

    @abstractmethod
    def get_num_new_matched_tokens(
        self,
        request: 'SchedulerSequence',
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Return the external prefix hit beyond local computed tokens.

        The first value is ``None`` while an asynchronous lookup is pending.
        The second value indicates that loading will continue asynchronously
        across scheduler steps; it must be false when the hit length is zero.
        This method may be called repeatedly. An implementation may submit one
        request-local lookup, but repeated polls must not duplicate that work
        or mutate paging state before a result is available.
        """
        raise NotImplementedError

    @abstractmethod
    def update_state_after_alloc(
        self,
        request: 'SchedulerSequence',
        block_ids: Sequence[int],
        num_external_tokens: int,
    ) -> None:
        """Update connector state after GPU blocks are allocated for a request.

        ``block_ids`` are physical scheduler block IDs. A connector is
        responsible for translating them to the cache engine's kernel-page
        layout when the two block sizes differ. For an asynchronous load they
        cover exactly the externally matched destination range.
        """
        raise NotImplementedError

    @abstractmethod
    def build_connector_meta(self, step_input: KVConnectorStepInput) -> KVConnectorMetadata | None:
        """Build serializable worker metadata for the current scheduler step.

        Implementations must not mutate ``step_input``. They may consume
        and reset connector-owned per-step bookkeeping while building the
        returned metadata.
        """
        raise NotImplementedError

    def on_new_request(self, request: 'SchedulerSequence') -> None:
        """Record a newly admitted request when connector bookkeeping needs
        it."""
        return None

    def reserve_decode_snapshot(self, request: 'SchedulerSequence') -> int:
        """Reserve a destination for a conditional decode copy, or return
        -1."""
        return -1

    def release_decode_snapshot(self, slot: int) -> None:
        """Release an unused decode snapshot after its forward completes."""
        raise NotImplementedError

    def get_store_prefix(self, request: 'SchedulerSequence') -> StorePrefix:
        """Capture FA coverage and any outstanding writes it depends on."""
        return StorePrefix()

    def queue_decode_save(self, step_input: KVConnectorStepInput) -> KVConnectorMetadata | None:
        """Adopt frozen snapshots and queue their saves on the next normal
        step."""
        return None

    def is_lookup_pending(self, request_id: RequestId) -> bool:
        """Whether admission already requires an unfinished lookup.

        Speculative queries must allow a first local match before blocking admission, since a full local hit can
        supersede the query.
        """
        return False

    def cancel_lookup(self, request_id: RequestId) -> None:
        """Discard scheduler-side lookup state for an aborted request."""
        return None

    def reject_load_result(self, request_id: RequestId) -> None:
        """Fall back to computation when paging rejects a terminal load."""
        return None

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> KVConnectorResult:
        """Consume all-TP worker progress and return backend-neutral
        updates."""
        return KVConnectorResult()

    def finish_transfers_after_worker_drain(self) -> None:
        """Drop scheduler-side transfer state after workers have drained."""
        return None

    def request_finished(
        self,
        request: 'SchedulerSequence',
    ) -> None:
        """Discard connector-owned state when a request is removed."""
        return None
