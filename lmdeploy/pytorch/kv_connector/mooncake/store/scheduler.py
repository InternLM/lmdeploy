# Copyright (c) OpenMMLab. All rights reserved.
"""Scheduler-side lookup, load, and save lifecycle for Mooncake Store."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from lmdeploy.messages import EngineEvent, EventType
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.kv_connector.base import (
    KVConnectorOutput,
    KVConnectorResult,
    KVConnectorStepInput,
    KVLoadResult,
    RequestId,
)
from lmdeploy.pytorch.long_context import get_last_prefill_save_step, store_grid_points
from lmdeploy.pytorch.paging.block_trie.hot_swa import bounded_store_step
from lmdeploy.pytorch.paging.state_manager import StateAllocator
from lmdeploy.pytorch.prefix_cache_state import StorePrefix, StoreWrite
from lmdeploy.trace import ENABLED as TRACE_ENABLED
from lmdeploy.utils import get_logger

from .data import (
    PUBLICATION_ID_BYTES,
    MooncakeStoreCompactStateSave,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreLoadRequest,
    MooncakeStoreSaveRequest,
    MooncakeStoreStateSave,
    build_prefix_block_hashes,
)
from .lookup import LookupKeyClient

logger = get_logger('lmdeploy')

_MAX_INFLIGHT_INTERVAL_SAVES = 2

if TYPE_CHECKING:
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.messages import SchedulerSequence
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager, StateAccess, StateBank


@dataclass
class _RequestHashTracker:
    """Stable hashes already computed for an append-only request prefix."""

    adapter_identity: str
    block_hashes: tuple[bytes, ...] = ()
    trace_lookup_pending: bool = False
    trace_events: list[EngineEvent] | None = None


@dataclass(frozen=True)
class _LookupPlan:
    """Positive lookup snapshot waiting for paging block allocation.

    The remote boundary has already excluded any recompute overlap. It and
    its block hashes must come from the same lookup.
    ``update_state_after_alloc`` consumes this snapshot exactly once after the
    paging scheduler has assigned destination GPU blocks.
    """

    remote_token_len: int
    block_hashes: tuple[bytes, ...]


@dataclass(slots=True)
class _CompactPublication:
    """Producer identity for one input turn in one runtime bank."""

    bank: StateBank
    input_end_pos: int
    publication_id: bytes
    # Only retain metadata for failed FA writes, never their I/O holds.
    failed_prefills: dict[int, MooncakeStoreSaveRequest] = field(default_factory=dict)

    def replacements(self, request: MooncakeStoreSaveRequest) -> list[int] | None:
        """Only a complete retry of the same pages can replace a failed PUT."""
        replaced = []
        for old in self.failed_prefills.values():
            start = old.start_block - request.start_block
            end = start + len(old.block_ids)
            if end <= 0 or start >= len(request.block_ids):
                continue
            if (start < 0 or end > len(request.block_ids)
                    or request.logical_block_ids[start:end] != old.logical_block_ids
                    or request.block_ids[start:end] != old.block_ids
                    or request.block_hashes[start:end] != old.block_hashes):
                return None
            replaced.append(old.save_id)
        return replaced


@dataclass
class _SaveOperation:
    """A dispatched suffix and the input turn its success may advance."""

    save: MooncakeStoreSaveRequest
    decode_request: SchedulerSequence | None
    input_end_pos: int
    failed: bool = False
    lease: StateAccess | None = None
    write: StoreWrite | None = None
    superseded: bool = False
    # CPU rollback needs the failed requests, never their old I/O leases.
    replaced_prefills: tuple[MooncakeStoreSaveRequest, ...] = ()


class MooncakeStoreScheduler:
    """Scheduler-side component of the Mooncake Store connector."""

    def __init__(self, cache_config: CacheConfig) -> None:
        kv_transfer_config = cache_config.kv_transfer_config
        if kv_transfer_config is None or not kv_transfer_config.is_kv_transfer_instance:
            raise ValueError('MooncakeStoreScheduler requires an enabled kv_transfer_config')
        if cache_config.window_size > 1:
            raise ValueError('Mooncake Store does not support sliding-window KV caches')

        if kv_transfer_config.is_kv_consumer:
            lookup_async = kv_transfer_config.kv_connector_extra_config.get('lookup_async', True)
            if lookup_async is not True:
                raise ValueError('Mooncake Store requires lookup_async=true')

        self._cache_config = cache_config
        self._kv_transfer_config = kv_transfer_config
        self._is_hybrid = cache_config.has_store_checkpoints
        cache_config.validate_decode_store_layout()
        if cache_config.defer_decode_store_save and not cache_config.enable_prefix_caching:
            raise ValueError('--prefix-cache-decode-store-last-only requires --enable-prefix-caching '
                             'to retain local decode checkpoints.')
        if self._is_hybrid and cache_config.prefill_save_alignment % cache_config.block_size != 0:
            raise ValueError('prefill_save_alignment must be a multiple of block_size')
        num_snapshots = cache_config.num_store_state_caches
        if not self._is_hybrid and num_snapshots:
            raise ValueError('Block-only Store cannot reserve state snapshots.')
        self._state_slots: StateAllocator | None = None
        self._compact_capacity = cache_config.compact_state_capacity
        self._compact_owner: SSMStateManager | None = None
        self._compact_loads: dict[RequestId, StateAccess] = {}
        if num_snapshots and self._compact_capacity is None:
            num_states = cache_config.num_state_caches
            if num_states is None or num_states <= num_snapshots:
                raise ValueError('Mooncake snapshot slots must be included in num_state_caches')
            self._state_slots = StateAllocator(num_snapshots, offset=num_states - num_snapshots)
        self._num_skipped_state_saves = 0
        self.client = LookupKeyClient(cache_config) if kv_transfer_config.is_kv_consumer else None
        self._request_hash_trackers: dict[int, _RequestHashTracker] = {}
        # Positive lookup snapshots keyed by request ID. A snapshot can survive
        # several schedule attempts while paging waits for allocation capacity.
        self._lookup_plans: dict[RequestId, _LookupPlan] = {}
        # A request cannot progress while its single active load is pending,
        # so the request ID also uniquely identifies the load operation.
        self._pending_loads: dict[RequestId, MooncakeStoreLoadRequest] = {}
        self._inflight_loads: dict[RequestId, MooncakeStoreLoadRequest] = {}
        # Failures may precede all-worker completion. Retain them both for
        # terminal rollback and to avoid retrying Store for this sequence.
        # A later conversation turn has a new request ID.
        self._failed_load_requests: set[RequestId] = set()
        self._state_publication_mismatches: set[RequestId] = set()
        self._retry_limits: dict[RequestId, int] = {}
        self.num_state_publication_mismatches = 0
        # Saves do not block request progress. Chunked prefill may therefore
        # create several in-flight saves for one request, each with its own ID.
        self._next_save_id = 0
        # FA and state can be published separately by the same bank in one turn.
        self._compact_publications: dict[RequestId, _CompactPublication] = {}
        # Prefill advances this frontier on dispatch to avoid resending each
        # chunk. Failure rewinds it; decode also covers unfinished earlier saves.
        self._next_save_block: dict[RequestId, int] = {}
        self._inflight_saves: dict[int, _SaveOperation] = {}
        # Bound pinned blocks while Store is slower than inference. A skipped
        # wave leaves the frontier retryable by the next accepted checkpoint.
        self._max_pending_saves = 2 * cache_config.max_batches
        self._ready_decode_saves: list[MooncakeStoreSaveRequest] = []
        self._store_routes = kv_transfer_config.kv_connector_extra_config.get('store_routed_experts', False)

    def bind_compact_state_manager(self, owner: SSMStateManager) -> None:
        """Inject paging's single unit owner before any compact Store
        admission.

        Connector construction precedes paging construction. This explicit bind avoids allocating a second owner or the
        legacy snapshot tail. Worker records still carry only integer IDs, never these scheduler handles.
        """
        if self._compact_capacity is None or owner.capacity != self._compact_capacity:
            raise ValueError('Compact Store binding must preserve the configured capacity.')
        if (self._compact_owner is not None or self._lookup_plans or self._pending_loads
                or self._inflight_loads or self._inflight_saves):
            raise ValueError('Compact Store owner must be bound exactly once before admission.')
        self._compact_owner = owner

    def _lookup_options(self, request: SchedulerSequence, recompute_blocks: int) -> dict[str, int]:
        """Ask for a coverage predecessor when the prompt has internal
        candidates."""
        interval = self._cache_config.store_checkpoint_interval
        options = dict(recompute_blocks=recompute_blocks)
        if interval:
            limit = (get_last_prefill_save_step(request) or 0) - interval
            if limit > 0:
                options['coverage_limit'] = limit
        return options

    def prefetch_lookups(self, requests: Sequence[SchedulerSequence]) -> None:
        """Query a bounded waiting window without touching paging ownership.

        Completed futures count toward the bound until admission consumes them. num_history_ids is only the already
        owned prefix; matching the local trie stays in admission, which can discard a now-unnecessary query.
        """
        client = self.client
        if client is None:
            return
        for request in requests:
            if len(client.queries) >= self._cache_config.max_batches:
                break
            req_id = int(request.seq_id)
            if (req_id in client.queries or req_id in self._lookup_plans
                    or req_id in self._pending_loads or req_id in self._inflight_loads):
                continue
            local = max(request.num_history_ids, getattr(request.prefix_cache, 'swa_write_floor', 0))
            token_len, recompute_blocks = self._lookup_range(request, local)
            if token_len == 0:
                continue
            hashes = self._get_request_block_hashes(request, req_id, token_len, self._cache_config.block_size)
            if TRACE_ENABLED:
                tracker = self._request_hash_trackers[req_id]
                if not tracker.trace_lookup_pending:
                    request.record_event(EventType.KV_LOOKUP_STARTED)
                    tracker.trace_lookup_pending = True
                    tracker.trace_events = request.engine_events
            try:
                client.submit(req_id, token_len, hashes, **self._lookup_options(request, recompute_blocks))
            except Exception:
                self._cancel_trace_lookup(req_id)
                raise

    def _lookup_range(self, request: SchedulerSequence, num_computed_tokens: int) -> tuple[int, int]:
        """Return the safe query boundary and recompute margin, or zeros."""
        if request.return_routed_experts and not self._store_routes:
            return 0, 0
        if not self._kv_transfer_config.is_kv_consumer:
            return 0, 0
        if self._compact_capacity is not None and self._compact_owner is None:
            raise RuntimeError('Compact Store lookup requires the paging state owner.')
        if len(request.history_embeddings) > 0:
            return 0, 0

        block_size = self._cache_config.block_size
        token_len = request.get_prefix_cache_max_candidate_step()
        lookahead = self._cache_config.prefix_cache_token_lookahead
        if lookahead:
            token_len = min(token_len, request.num_valid_ids - lookahead)
        token_len = request.clamp_prefix_cache_match_step(token_len)
        recompute_blocks = max(0, request.prefix_cache.recompute_overlap.recompute_blocks)
        recompute_tokens = recompute_blocks * block_size
        lookup_alignment = self._cache_config.lookup_alignment
        max_hit_tokens = max(0, token_len - recompute_tokens) // lookup_alignment * lookup_alignment
        if getattr(self._cache_config, 'bounded_swa', False):
            # Cap the reusable part before adding the draft verification margin.
            max_hit_tokens = bounded_store_step(request, self._cache_config, max_hit_tokens)
        retry_limit = self._retry_limits.get(int(request.seq_id))
        if retry_limit is not None:
            # Re-run normal lookup and lease the deepest reachable earlier
            # candidate. The MTP rewind margin is added back below.
            max_hit_tokens = min(max_hit_tokens, retry_limit)
        if max_hit_tokens == 0 or num_computed_tokens >= max_hit_tokens:
            return 0, 0
        # Check the rewind margin beyond the latest possible state boundary.
        # A matching FA block there can make that state reusable with MTP.
        token_len = max_hit_tokens + recompute_tokens

        if int(request.seq_id) in self._failed_load_requests:
            return 0, 0

        return token_len, recompute_blocks

    def get_num_new_matched_tokens(
        self,
        request: SchedulerSequence,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Poll the remote prefix beyond the locally matched GPU prefix.

        ``num_computed_tokens`` is an exact token position and may lie inside a
        block. The returned delta is therefore not necessarily block aligned;
        paging aligns the actual load range before calling
        ``update_state_after_alloc``.
        """
        if getattr(self._cache_config, 'bounded_swa', False):
            num_computed_tokens = max(num_computed_tokens, getattr(request.prefix_cache, 'swa_write_floor', 0))
        token_len, recompute_blocks = self._lookup_range(request, num_computed_tokens)
        req_id = int(request.seq_id)
        if token_len == 0:
            request.prefix_cache.store_prefill_predecessor = 0
            # A local match may supersede a speculative query before it finishes.
            self.cancel_lookup(req_id)
            return 0, False
        block_size = self._cache_config.block_size
        lookup_alignment = self._cache_config.lookup_alignment

        plan = self._lookup_plans.get(req_id)
        if plan is not None:
            # Allocation may have failed after an earlier positive lookup. Reuse
            # that result while it still extends the local prefix. Once local KV
            # catches up, discard the stale plan and lookup the current (possibly
            # longer) request prefix below.
            if getattr(self._cache_config, 'bounded_swa', False):
                limit = token_len - recompute_blocks * block_size
                step = bounded_store_step(request, self._cache_config, min(plan.remote_token_len, limit))
                if step != plan.remote_token_len:
                    plan = self._lookup_plans[req_id] = replace(plan, remote_token_len=step)
            if plan.remote_token_len > num_computed_tokens:
                self._cancel_trace_lookup(req_id)
                return plan.remote_token_len - num_computed_tokens, True
            self._lookup_plans.pop(req_id)

        block_hashes = self._get_request_block_hashes(
            request,
            req_id,
            token_len,
            block_size,
        )
        tracker = self._request_hash_trackers[req_id] if TRACE_ENABLED else None
        if tracker is not None and not tracker.trace_lookup_pending:
            request.record_event(EventType.KV_LOOKUP_STARTED)
            tracker.trace_lookup_pending = True
            tracker.trace_events = request.engine_events
        try:
            remote_token_len = self.client.lookup(
                req_id,
                token_len,
                block_hashes,
                non_block=True,
                **self._lookup_options(request, recompute_blocks),
            )
        except Exception:
            self._cancel_trace_lookup(req_id)
            raise
        # ``None`` means the asynchronous RPC is still running; zero is a
        # completed lookup with no remotely reusable suffix.
        if remote_token_len is None:
            return None, False

        request.prefix_cache.store_prefill_predecessor = 0
        predecessor = 0
        if isinstance(remote_token_len, tuple):
            remote_token_len, predecessor = remote_token_len

        if self._is_hybrid:
            # Save excludes boundaries inside multimodal spans, whose full
            # extents also participate in the hash. A matching state must be
            # safe as-is; shortening it would select an unverified checkpoint.
            if (remote_token_len % lookup_alignment != 0
                    or request.clamp_prefix_cache_match_step(remote_token_len) != remote_token_len):
                logger.error('Mooncake hybrid lookup returned an invalid state boundary: request_id=%s boundary=%d',
                             req_id, remote_token_len)
                if tracker is not None and tracker.trace_lookup_pending:
                    request.record_event(EventType.KV_LOOKUP_FINISHED, value=0)
                    tracker.trace_lookup_pending = False
                    tracker.trace_events = None
                return 0, False
            if (predecessor and predecessor % lookup_alignment == 0
                    and request.is_prefix_cache_boundary_safe(predecessor)):
                request.prefix_cache.store_prefill_predecessor = predecessor
        elif getattr(self._cache_config, 'bounded_swa', False):
            limit = token_len - recompute_blocks * block_size
            remote_token_len = bounded_store_step(request, self._cache_config, min(remote_token_len, limit))
        else:
            # FA can reuse a shorter prefix if the hit ends inside a media span.
            remote_token_len = request.clamp_prefix_cache_match_step(remote_token_len)

        # Keep the exact token delta for scheduler accounting. If the local
        # position is inside a block, paging expands the load start down to the
        # previous block boundary and loads that whole block.
        num_external_tokens = max(0, int(remote_token_len) - int(num_computed_tokens))
        if tracker is not None and tracker.trace_lookup_pending:
            request.record_event(EventType.KV_LOOKUP_FINISHED, value=num_external_tokens)
            tracker.trace_lookup_pending = False
            tracker.trace_events = None
        if num_external_tokens == 0:
            if self._kv_transfer_config.is_kv_producer:
                self._next_save_block[req_id] = int(remote_token_len) // block_size
            return 0, False
        # Retain the boundary and hashes together until paging binds this lookup
        # result to concrete destination block IDs.
        self._lookup_plans[req_id] = _LookupPlan(
            remote_token_len=int(remote_token_len),
            block_hashes=block_hashes,
        )
        return num_external_tokens, True

    def _get_request_block_hashes(
        self,
        request: SchedulerSequence,
        req_id: int,
        token_len: int,
        block_size: int,
    ) -> tuple[bytes, ...]:
        """Return cached hashes, extending them only for newly full blocks."""
        num_blocks = token_len // block_size
        adapter_identity = request.adapter_name or ''
        tracker = self._request_hash_trackers.get(req_id)
        if tracker is None or tracker.adapter_identity != adapter_identity:
            tracker = _RequestHashTracker(adapter_identity=adapter_identity)
            self._request_hash_trackers[req_id] = tracker

        if num_blocks <= len(tracker.block_hashes):
            return tracker.block_hashes[:num_blocks]

        block_extras = {}
        lookahead = self._cache_config.prefix_cache_token_lookahead
        if request.prefix_cache.multimodal_spans:
            for block_index in range(len(tracker.block_hashes), num_blocks):
                start = block_index * block_size
                end = start + block_size
                spans = request.get_prefix_cache_multimodal_identity(start, end + lookahead)
                identity = [(span.modality, span.content_hash, span.start - start, span.end - start)
                            for span in spans]
                if identity:
                    block_extras[block_index] = json.dumps(identity, separators=(',', ':')).encode('utf-8')

        tracker.block_hashes = build_prefix_block_hashes(
            request.valid_ids[:token_len + lookahead],
            block_size,
            extra_identity=adapter_identity,
            previous_hashes=tracker.block_hashes,
            block_extra_identities=block_extras,
            token_lookahead=lookahead,
        )
        return tracker.block_hashes

    def update_state_after_alloc(
        self,
        request: SchedulerSequence,
        block_ids: Sequence[int],
        num_external_tokens: int,
    ) -> None:
        """Bind a positive lookup to its scheduler-allocated destinations."""
        if num_external_tokens <= 0:
            return
        req_id = int(request.seq_id)
        plan = self._lookup_plans[req_id]
        block_size = self._cache_config.block_size
        remote_token_len = plan.remote_token_len
        local_token_len = remote_token_len - int(num_external_tokens)
        if (local_token_len < 0 or local_token_len % block_size != 0
                or remote_token_len % block_size != 0):
            raise ValueError('Mooncake load token bounds must be non-negative and block aligned')
        if getattr(self._cache_config, 'bounded_swa', False) and (
            remote_token_len % self._cache_config.lookup_alignment
            or local_token_len < getattr(request.prefix_cache, 'swa_write_floor', 0)
        ):
            raise ValueError('Invalid Store extension of immutable SWA owner blocks.')
        if req_id in self._pending_loads or req_id in self._inflight_loads:
            raise RuntimeError(f'request {req_id} already has an asynchronous load')

        local_block = local_token_len // block_size
        remote_block = remote_token_len // block_size
        block_hashes = plan.block_hashes[local_block:remote_block]
        if len(block_ids) != len(block_hashes):
            raise ValueError(
                f'allocated load blocks ({len(block_ids)}) do not match external hashes '
                f'({len(block_hashes)})')

        state_slot = state_unit_id = None
        load_access = None
        if self._compact_capacity is not None:
            if self._compact_owner is None:
                raise RuntimeError('Compact Store requires the paging state owner before load admission.')
            bank = self._compact_owner.bank_for(request)
            # Remaining record validation precedes the owner lease below.
            load_access = self._compact_owner.submit_load(bank, remote_token_len)
            state_unit_id = load_access._writes[0].unit_id
        elif self._is_hybrid:
            state_slot = int(request.logical_state)
            runtime_pool_end = self._cache_config.num_state_caches - self._cache_config.num_store_state_caches
            if not 0 < state_slot < runtime_pool_end:
                raise ValueError('Mooncake hybrid load requires an allocated runtime state slot')

        load_request = MooncakeStoreLoadRequest(
            request_id=req_id,
            block_ids=block_ids,
            block_hashes=block_hashes,
            remote_block_count=remote_block,
            state_slot=state_slot,
            state_unit_id=state_unit_id,
            return_routed_experts=request.return_routed_experts,
        )
        # Commit only after every destination has been validated. A failed
        # binding leaves the lookup available for a later allocation attempt.
        self._lookup_plans.pop(req_id)
        self._pending_loads[req_id] = load_request
        if load_access is not None:
            self._compact_loads[req_id] = load_access

    def _prefill_save_limit(self, seq: SchedulerSequence) -> int:
        """Last row whose key depends only on prompt tokens, even during
        replay."""
        config = self._cache_config
        lookahead = config.prefix_cache_token_lookahead
        # If the prefill snapshot precedes an aligned save-first boundary,
        # leave its last page for the paired final save, even with AR.
        if (config.prefill_save_last_only and config.prefix_cache_decode_save_first
                and seq.input_end_pos % config.prefill_save_alignment == 0):
            lookahead = max(lookahead, 1)
        return max(0, seq.input_end_pos - lookahead)

    def _build_save_requests(
        self,
        step_input: KVConnectorStepInput,
    ) -> tuple[MooncakeStoreSaveRequest, ...]:
        """Build immutable suffixes and track unconfirmed decode snapshots."""
        token_lens = step_input.connector_token_lens
        if not self._kv_transfer_config.is_kv_producer or not token_lens:
            return ()

        if self._compact_capacity is not None:
            return self._build_compact_save_requests(step_input)

        running = step_input.running
        block_ids = step_input.connector_block_ids
        logical_block_ids = step_input.connector_logical_block_ids
        if not (len(running) == len(token_lens) == len(block_ids) == len(logical_block_ids)):
            raise ValueError('connector save fields must contain one value per running request')
        if self._is_hybrid and len(step_input.connector_state_ids) != len(running):
            raise ValueError('hybrid saves require one runtime state slot per running request')

        block_size = self._cache_config.block_size
        lookahead = self._cache_config.prefix_cache_token_lookahead
        # A terminal suffix has no later checkpoint at which to retry. Its
        # logical leases provide backpressure until the sender completes.
        terminal_blocks = step_input.is_decode_checkpoint and getattr(self._cache_config, 'bounded_swa', False)
        save_requests = []
        for index, (request, token_len, request_blocks, request_logical_blocks) in enumerate(zip(
                running, token_lens, block_ids, logical_block_ids, strict=True)):
            if len(self._inflight_saves) >= self._max_pending_saves and not terminal_blocks:
                break
            if len(request.history_embeddings) > 0:
                continue
            request_id = int(request.seq_id)
            full_blocks = int(token_len) // block_size
            if lookahead:
                # The final prefill's sampled successor is not known yet on
                # the host. Never key its draft row with an absent or proposed
                # token; a later save can extend this accepted prefix.
                full_blocks = min(full_blocks, max(0, request.num_valid_ids - lookahead) // block_size)
            first_block = self._next_save_block.get(request_id, 0)
            # Block-only saves have no mutable state snapshot. Use the existing
            # dispatch frontier, including outstanding prefill writes, and do
            # not set a request-wide pending flag that would block another turn.
            is_decode_save = (step_input.is_decode_checkpoint and not terminal_blocks) or (
                self._is_hybrid and self._cache_config.prefix_cache_decode_save_first
                and token_len == request.input_end_pos)
            if is_decode_save:
                if request.prefix_cache.decode_store_save_pending:
                    continue
                first_block = self._decode_save_start(request)
            if full_blocks <= first_block:
                continue
            if self._is_hybrid:
                if not step_input.is_decode_checkpoint:
                    if self._cache_config.prefill_save_last_only and token_len != get_last_prefill_save_step(request):
                        continue
                alignment = (self._cache_config.lookup_alignment if step_input.is_decode_checkpoint
                             else self._cache_config.prefill_save_alignment)
                if (token_len % alignment != 0
                        or not request.is_prefix_cache_boundary_safe(token_len)):
                    continue
                if lookahead and token_len + lookahead > request.num_valid_ids:
                    continue
                if step_input.connector_state_ids[index] <= 0:
                    raise ValueError('hybrid saves require an allocated runtime state slot')
                if not step_input.connector_snapshot_ids and self._state_slots.get_num_free() == 0:
                    self._num_skipped_state_saves += 1
                    logger.info('Mooncake state save skipped: request_id=%s boundary=%d slots=%d skipped=%d',
                                 request_id, token_len, self._state_slots.num_states, self._num_skipped_state_saves)
                    continue
            if full_blocks > len(request_blocks) or full_blocks > len(request_logical_blocks):
                raise RuntimeError(
                    f'request {request_id} has fewer connector blocks than its '
                    f'{full_blocks * block_size}-token save boundary')

            block_hashes = self._get_request_block_hashes(
                request,
                request_id,
                full_blocks * block_size,
                block_size,
            )
            save_id = self._next_save_id
            self._next_save_id += 1
            state = None
            if self._is_hybrid:
                snapshot_slot = (step_input.connector_snapshot_ids[index] if step_input.connector_snapshot_ids
                                 else int(self._state_slots.allocate()))
                state = MooncakeStoreStateSave(source_slot=step_input.connector_state_ids[index],
                                              snapshot_slot=snapshot_slot,
                                              boundary_tokens=int(token_len))
            save = MooncakeStoreSaveRequest(
                save_id=save_id,
                request_id=request_id,
                start_block=first_block,
                block_ids=tuple(request_blocks[first_block:full_blocks]),
                logical_block_ids=tuple(request_logical_blocks[first_block:full_blocks]),
                block_hashes=block_hashes[first_block:full_blocks],
                state=state,
            )
            save_requests.append(save)
            self._next_save_block[request_id] = full_blocks
            self._inflight_saves[save_id] = _SaveOperation(
                save, request if is_decode_save else None, request.input_end_pos if is_decode_save else 0)
            if is_decode_save:
                request.prefix_cache.decode_store_save_pending = True
        return tuple(save_requests)

    def reserve_decode_snapshot(self, request: SchedulerSequence) -> int:
        """Reserve a private Store slot before the worker verifies a
        candidate."""
        if (not self._kv_transfer_config.is_kv_producer or not self._is_hybrid
                or request.prefix_cache.decode_store_save_pending or self._state_slots.get_num_free() == 0):
            return -1
        return int(self._state_slots.allocate())

    def release_decode_snapshot(self, slot: int) -> None:
        self._state_slots.free(slot)

    def queue_decode_save(self, step_input: KVConnectorStepInput) -> MooncakeStoreConnectorMetadata | None:
        """Queue accepted owner blocks and any already frozen state
        snapshot."""
        saves = self._build_save_requests(step_input)
        if not saves:
            return None
        self._ready_decode_saves.extend(saves)
        return MooncakeStoreConnectorMetadata(save_requests=saves)

    def get_store_prefix(self, request: SchedulerSequence) -> StorePrefix:
        """Capture the attempted FA prefix and any gaps in its coverage."""
        request_id = int(request.seq_id)
        end = self._next_save_block.get(request_id, 0)
        writes = []
        publication = self._compact_publications.get(request_id)
        if publication is not None and publication.failed_prefills:
            # A terminal failure may have rewound the cursor before the
            # snapshot. Borrowers still need to know which pages were tried.
            attempted = max(s.start_block + len(s.block_ids) for s in publication.failed_prefills.values())
            if attempted > end:
                writes.append(StoreWrite(end, False))
                end = attempted
        if not end:
            return StorePrefix()
        for operation in self._inflight_saves.values():
            save = operation.save
            if save.request_id != request_id or not save.block_ids or save.start_block >= end or operation.superseded:
                continue
            if operation.write is None:
                operation.write = StoreWrite(save.start_block, False if operation.failed else None)
            writes.append(operation.write)
        return StorePrefix(end, tuple(writes))

    def _final_save_start(self, seq: SchedulerSequence) -> int | None:
        """Only newly computed pages belong to the final decode publication."""
        checkpoint = seq.prefix_cache.decode_checkpoint_node.state_checkpoint
        # Own writes stay ordered on the sender. A borrower must not
        # rely on an unresolved write from a different request.
        coverage = checkpoint.store_prefix
        own = self.get_store_prefix(seq).covered_blocks(include_pending=True)
        start = max(own, coverage.covered_blocks())
        # Only the original producer can retry a partially written prefix.
        producer = checkpoint.decode_producer
        borrowed = producer is not None and producer() is not seq
        required = coverage.blocks if borrowed else coverage.covered_blocks(include_pending=True)
        if start < checkpoint.deferred_start_block or start < required:
            return None
        return start

    def _decode_save_start(self, seq: SchedulerSequence) -> int:
        request_id = int(seq.seq_id)
        start = self._next_save_block.get(request_id, 0)
        # Immediate saves also cover outstanding writes in case an earlier wave fails.
        for operation in self._inflight_saves.values():
            if operation.save.request_id == request_id and operation.save.block_ids:
                start = min(start, operation.save.start_block)
        return start

    def _is_interval_save(self, seq, boundary: int) -> bool:
        interval = self._cache_config.store_checkpoint_interval
        if interval <= 0 or boundary <= 0:
            return False
        return boundary in store_grid_points(get_last_prefill_save_step(seq), interval, _envs.store_checkpoint_keep,
                                             seq.prefix_cache.store_prefill_predecessor)

    def _free_save_credits(self) -> int:
        return min(self._compact_owner.get_num_free_store_saves(), self._max_pending_saves - len(self._inflight_saves))

    def _free_interval_credits(self) -> int:
        inflight = sum(not op.save.block_ids for op in self._inflight_saves.values())
        return max(0, _MAX_INFLIGHT_INTERVAL_SAVES - inflight)

    def can_split_for_interval_save(self, seq: SchedulerSequence) -> bool:
        """Check optional capacity before shortening a prefill for a Store-only
        save."""
        owner = self._compact_owner
        if self._free_save_credits() <= 1 or not self._free_interval_credits():
            return False
        # Waiting requests still need a runtime bank. Its entire decode expansion
        # is protected as soon as prefill is admitted. Leave a unit for the ordinary save.
        runtime_units = 0 if owner.is_allocated(seq) else owner.capacity.bank_width
        return owner.get_num_free_optional() - runtime_units > 1

    def plan_compact_save_steps(self, running, token_lens, checkpoint_steps, *, skipped=None):
        """Select Store intent from the SAME c/e plan before reserving
        producers.

        No resource acquisition or high-water advancement occurs here. The CPU binder merges these intents with local
        Trie reservations, submits one producer per row, then hands its physical references back below.
        """
        if not self._kv_transfer_config.is_kv_producer or not token_lens:
            return (0,) * len(running)
        owner = self._compact_owner
        if owner is None:
            raise RuntimeError('Compact Store saves require the paging state owner.')
        if not (len(running) == len(token_lens) == len(checkpoint_steps)):
            raise ValueError('Compact Store save plans must match model rows.')
        credits = self._free_save_credits()
        interval_credits = 0
        free_units = 0
        if self._cache_config.store_checkpoint_interval:
            # Optional saves hold a checkpoint plus an asynchronous I/O lease.
            # Reserve most of each rank's Store credits for ordinary publication.
            interval_credits = self._free_interval_credits()
            free_units = owner.get_num_free_optional()
        steps = []
        block_size = self._cache_config.block_size
        for seq, end, boundary in zip(running, token_lens, checkpoint_steps):
            interval_save = self._is_interval_save(seq, boundary)
            pending = owner.bank_for(seq).pending_checkpoint
            if self._cache_config.defer_decode_store_save:
                end = min(end, self._prefill_save_limit(seq))
            eligible = ((pending is None or pending.phase == 'reserved')
                        and 0 < boundary <= end and not seq.history_embeddings
                        and (interval_save or not self._cache_config.prefill_save_last_only
                             or boundary == get_last_prefill_save_step(seq))
                        and boundary % self._cache_config.prefill_save_alignment == 0
                        and seq.is_prefix_cache_boundary_safe(boundary)
                        and boundary // block_size > self._next_save_block.get(int(seq.seq_id), 0))
            if not eligible:
                steps.append(0)
                continue
            # A pending local reservation already owns its physical unit.
            needs_unit = pending is None
            reason = None
            if interval_save and (credits <= 1 or interval_credits == 0):
                reason = 'interval_credit'
            elif interval_save and needs_unit and free_units <= 1:
                reason = 'interval_unit'
            elif credits == 0:
                reason = 'credit'
            if reason:
                if skipped is not None:
                    skipped.append((int(seq.seq_id), boundary, reason))
                steps.append(0)
                continue
            steps.append(boundary)
            credits -= 1
            free_units -= int(needs_unit)
            interval_credits -= int(interval_save)
        return tuple(steps)

    def record_compact_save_skips(self, skipped):
        """Count only committed preparation, never rolled-back CPU attempts."""
        for request_id, boundary, reason in skipped:
            self._num_skipped_state_saves += 1
            logger.info('Mooncake state save skipped: request_id=%s boundary=%d reason=%s skipped=%d',
                        request_id, boundary, reason, self._num_skipped_state_saves)

    def _compact_publication_id(self, seq: SchedulerSequence) -> bytes:
        """An interval or immediate save can split one producer across
        sends."""
        if not (self._cache_config.store_checkpoint_interval or self._cache_config.enable_decode_checkpoints):
            return os.urandom(PUBLICATION_ID_BYTES)
        request_id = int(seq.seq_id)
        bank = self._compact_owner.bank_for(seq)
        previous = self._compact_publications.get(request_id)
        if previous is None or previous.bank is not bank or previous.input_end_pos != seq.input_end_pos:
            previous = _CompactPublication(bank, seq.input_end_pos, os.urandom(PUBLICATION_ID_BYTES))
            self._compact_publications[request_id] = previous
        return previous.publication_id

    def _build_compact_save_requests(self, step_input):
        """Atomically retain direct producer outputs and build c-keyed
        saves."""
        owner = self._compact_owner
        if owner is None:
            raise RuntimeError('Compact Store saves require the paging state owner.')
        running, ends, references = (step_input.running, step_input.connector_token_lens,
                                      step_input.compact_state_references)
        blocks, logical = step_input.connector_block_ids, step_input.connector_logical_block_ids
        if not (len(running) == len(ends) == len(references) == len(blocks) == len(logical)):
            raise ValueError('Compact saves require one producer reference per model row.')
        if len({int(seq.seq_id) for seq in running}) != len(running):
            raise ValueError('Compact Store saves require distinct request rows.')
        block_size = self._cache_config.block_size
        requests, sources, producers = [], [], []
        replacements = {}
        for seq, end, reference, ids, logical_ids in zip(running, ends, references, blocks, logical):
            if len(self._inflight_saves) + len(requests) >= self._max_pending_saves:
                break
            if reference is None:
                continue
            boundary = reference.boundary
            alignment = (self._cache_config.lookup_alignment if step_input.is_decode_checkpoint
                         else self._cache_config.prefill_save_alignment)
            if (not reference.active or reference.phase not in ('submitted', 'ready')
                    or not 0 < boundary <= end or boundary % alignment
                    or seq.history_embeddings or not seq.is_prefix_cache_boundary_safe(boundary)):
                raise ValueError('Compact Store save requires an exact, safe, ordered-readable producer.')
            lookahead = self._cache_config.prefix_cache_token_lookahead
            if self._cache_config.defer_decode_store_save and not step_input.is_decode_checkpoint:
                # Keep an internal prompt checkpoint, but never publish the
                # replayed decode suffix before normal completion.
                end = min(end, self._prefill_save_limit(seq))
            full_blocks = min(int(end), seq.num_valid_ids - lookahead) // block_size
            if boundary // block_size > full_blocks:
                continue
            request_id = int(seq.seq_id)
            first_block = self._next_save_block.get(request_id, 0)
            is_decode_save = step_input.is_decode_checkpoint or (
                not self._cache_config.defer_decode_store_save and self._cache_config.prefix_cache_decode_save_first
                and boundary == seq.input_end_pos)
            state_only = not is_decode_save and self._is_interval_save(seq, boundary)
            final = self._cache_config.defer_decode_store_save and is_decode_save
            if is_decode_save:
                if seq.prefix_cache.decode_store_save_pending or owner.get_num_free_store_saves() <= len(sources):
                    continue
                first_block = self._final_save_start(seq) if final else self._decode_save_start(seq)
                if first_block is None:
                    continue
            allow_state_only = step_input.is_decode_checkpoint and not final
            if full_blocks < first_block or (full_blocks == first_block and not allow_state_only):
                continue
            if full_blocks > len(ids) or full_blocks > len(logical_ids):
                raise ValueError('Compact Store save KV extent exceeds allocated blocks.')
            hashes = self._get_request_block_hashes(seq, request_id, full_blocks * block_size, block_size)
            state = MooncakeStoreCompactStateSave(reference.unit_id, boundary, int(end),
                                                  hashes[boundary // block_size - 1])
            # The normal final checkpoint publishes FA. Intermediate snapshots
            # add just the recurrent state with that prefix's exact key.
            save_end = first_block if state_only else full_blocks
            request = MooncakeStoreSaveRequest(
                self._next_save_id + len(requests), request_id, first_block,
                tuple(ids[first_block:save_end]), tuple(logical_ids[first_block:save_end]),
                hashes[first_block:save_end], state,
                publication_id=os.urandom(PUBLICATION_ID_BYTES) if final else self._compact_publication_id(seq))
            publication = self._compact_publications.get(request_id)
            if request.block_ids and publication is not None and publication.failed_prefills:
                retries = publication.replacements(request)
                if retries is None:
                    continue
                if retries and final:
                    # Existing TP shards keep their tags. Only the original
                    # producer can extend that publication with its own pair.
                    producer = seq.prefix_cache.decode_checkpoint_node.state_checkpoint.decode_producer
                    if (producer is None or producer() is not seq or publication.input_end_pos != seq.input_end_pos
                            or publication.bank is not owner.bank_for(seq)):
                        continue
                    request = replace(request, publication_id=publication.publication_id)
                if retries:
                    replacements[request.save_id] = (publication, retries)
            requests.append(request)
            sources.append(reference)
            producers.append(seq if is_decode_save else None)
        leases = []
        try:
            for reference in sources:
                retained = owner.retain(reference, 'store')
                try:
                    producer = retained.pending_producer
                    waits = (producer,) if producer is not None else ()
                    # Actual worker ready-event wait is reused, not a new CUDA
                    # stream or RPC. The host dependency protects completion order.
                    leases.append(owner.submit_save(retained, stream=-1, wait_for=waits))
                except Exception:
                    owner.release_reference(retained)
                    raise
        except Exception:
            for lease in leases:
                owner.cancel_unsubmitted_save(lease)
            raise
        # Commit coverage only once all replacement leases are secured. A late
        # rank still releases its old I/O hold but cannot rewind the new write.
        for request, lease, seq in zip(requests, leases, producers):
            operation = _SaveOperation(request, seq, seq.input_end_pos if seq is not None else 0, lease=lease)
            if request.save_id in replacements:
                publication, keys = replacements[request.save_id]
                operation.replaced_prefills = tuple(publication.failed_prefills.pop(key) for key in keys)
                for key in keys:
                    old = self._inflight_saves.get(key)
                    if old is not None:
                        old.superseded = True
            self._inflight_saves[request.save_id] = operation
            if request.block_ids:
                self._next_save_block[request.request_id] = request.start_block + len(request.block_ids)
            if seq is not None:
                seq.prefix_cache.decode_store_save_pending = True
        self._next_save_id += len(requests)
        return tuple(requests)

    def rollback_compact_metadata(self, metadata):
        """Undo ONLY a failed local CPU packet, before any worker can see
        it."""
        if self._compact_owner is None:
            raise RuntimeError('Compact rollback requires the paging state owner.')
        for request in reversed(metadata.save_requests):
            operation = self._inflight_saves.pop(request.save_id)
            if operation.write is not None:
                operation.write.success = False
            self._compact_owner.cancel_unsubmitted_save(operation.lease)
            seq = operation.decode_request
            current_turn = seq is None or seq.input_end_pos == operation.input_end_pos
            if seq is not None and current_turn:
                seq.prefix_cache.decode_store_save_pending = False
            if operation.replaced_prefills:
                # A queued repair may outlive its turn. Never recreate an
                # ended publication or carry failures over to its successor.
                publication = self._compact_publications.get(request.request_id)
                if publication is None or publication.publication_id != request.publication_id:
                    continue
                for failed in operation.replaced_prefills:
                    publication.failed_prefills[failed.save_id] = failed
                    old = self._inflight_saves.get(failed.save_id)
                    if old is not None:
                        old.superseded = False
            # An earlier failed write may already have rewound this turn
            # further. A queued decode suffix cannot rewind a later turn.
            if current_turn and request.block_ids and request.request_id in self._next_save_block:
                self._next_save_block[request.request_id] = min(
                    self._next_save_block[request.request_id], request.start_block)
        for request in metadata.load_requests:
            self._pending_loads[request.request_id] = self._inflight_loads.pop(request.request_id)

    def build_connector_meta(
        self,
        step_input: KVConnectorStepInput,
    ) -> MooncakeStoreConnectorMetadata | None:
        """Dispatch new work and keep emitting polling steps while I/O runs."""
        save_requests = tuple(self._ready_decode_saves) + self._build_save_requests(step_input)
        self._ready_decode_saves.clear()
        if (not save_requests and not self._pending_loads
                and not self._inflight_loads and not self._inflight_saves):
            return None

        load_requests = tuple(self._pending_loads.values())
        self._inflight_loads.update(self._pending_loads)
        self._pending_loads.clear()
        return MooncakeStoreConnectorMetadata(
            load_requests=load_requests,
            save_requests=save_requests,
        )

    def on_new_request(self, request: SchedulerSequence) -> None:
        """Reset request-local lookup and save planning state."""
        request.prefix_cache.store_prefill_predecessor = 0
        req_id = int(request.seq_id)
        self._request_hash_trackers.pop(req_id, None)
        self._compact_publications.pop(req_id, None)
        self._lookup_plans.pop(req_id, None)
        self._failed_load_requests.discard(req_id)
        self._state_publication_mismatches.discard(req_id)
        self._retry_limits.pop(req_id, None)
        self._next_save_block.pop(req_id, None)

    def is_lookup_pending(self, request_id: int) -> bool:
        """Whether this request's admission is waiting for its lookup."""
        client = self.client
        return client is not None and client.is_pending(int(request_id))

    def cancel_lookup(self, request_id: int) -> None:
        """Cancel only the current lookup, retaining incremental hashes."""
        try:
            if self.client is not None:
                self.client.discard(int(request_id))
        finally:
            self._cancel_trace_lookup(request_id)

    def _cancel_trace_lookup(self, request_id: int) -> None:
        """Close only trace state; do not change lookup or paging decisions."""
        tracker = self._request_hash_trackers.get(int(request_id))
        if tracker is not None:
            if tracker.trace_lookup_pending and tracker.trace_events is not None:
                tracker.trace_events.append(EngineEvent.new_event(EventType.KV_LOOKUP_CANCELLED))
            tracker.trace_lookup_pending = False
            tracker.trace_events = None

    def reject_load_result(self, request_id: int) -> None:
        """Disable further remote loads for this request; recompute and
        resave."""
        req_id = int(request_id)
        self._failed_load_requests.add(req_id)
        self._compact_publications.pop(req_id, None)
        self._next_save_block.pop(req_id, None)

    def _fail_save(self, operation: _SaveOperation) -> None:
        """Record a failure as soon as the first TP rank reports it."""
        if operation.failed:
            return
        operation.failed = True
        if operation.write is not None:
            operation.write.success = False
        save = operation.save
        if self._cache_config.defer_decode_store_save and save.block_ids and operation.decode_request is None:
            publication = self._compact_publications.get(save.request_id)
            if publication is not None and publication.publication_id == save.publication_id:
                publication.failed_prefills[save.save_id] = save

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> KVConnectorResult:
        """Convert all-TP worker completion into backend-neutral updates."""
        for save_id in connector_output.failed_save_ids:
            operation = self._inflight_saves.get(save_id)
            if operation is not None:
                self._fail_save(operation)
        completed_save_ids = frozenset(
            save_id
            for save_id in connector_output.completed_save_ids or ()
            if save_id in self._inflight_saves
        )
        num_failed_saves = sum(self._inflight_saves[save_id].failed for save_id in completed_save_ids)
        self._finish_saves(completed_save_ids, confirmed=True)

        self._failed_load_requests.update(
            request_id for request_id in connector_output.failed_receiving
            if request_id in self._inflight_loads
        )
        self._state_publication_mismatches.update(
            connector_output.state_publication_mismatches & self._inflight_loads.keys())
        completed = connector_output.finished_receiving or set()
        results = []
        for req_id in sorted(completed):
            request = self._inflight_loads.pop(req_id, None)
            if request is None:
                continue
            failed = req_id in self._failed_load_requests
            access = self._compact_loads.pop(req_id, None)
            if access is not None:
                self._compact_owner.complete(access, success=not failed)
                failed = failed or access.failed
            if req_id in self._state_publication_mismatches:
                self._state_publication_mismatches.discard(req_id)
                self.num_state_publication_mismatches += 1
                # Paging must roll back the failed destination on every rank
                # first. Only the next admission may try a shorter prefix.
                boundary = request.remote_block_count * self._cache_config.block_size
                limit = boundary - self._cache_config.lookup_alignment
                if failed and limit > 0 and req_id not in self._retry_limits:
                    self._retry_limits[req_id] = limit
                    self._failed_load_requests.discard(req_id)
                else:
                    limit = 0
                logger.warning('Mooncake state publication mismatch: request_id=%s boundary=%d retry_limit=%d '
                               'total=%d', req_id, boundary, limit, self.num_state_publication_mismatches)
            if failed:
                if self._kv_transfer_config.is_kv_producer:
                    # Hybrid runtime state may be partially overwritten. Paging
                    # releases the whole request and retries local matching.
                    self._next_save_block[req_id] = (
                        0 if self._is_hybrid or getattr(self._cache_config, 'bounded_swa', False)
                        else request.remote_block_count - len(request.block_ids)
                    )
            else:
                self._failed_load_requests.discard(req_id)
                if self._kv_transfer_config.is_kv_producer:
                    self._next_save_block[req_id] = request.remote_block_count
            routes = connector_output.routed_experts.get(req_id)
            results.append(KVLoadResult(request_id=req_id, success=not failed,
                                        routed_experts=routes if not failed else None))
        return KVConnectorResult(
            load_results=tuple(results),
            completed_save_ids=completed_save_ids,
            num_failed_saves=num_failed_saves,
        )

    def request_finished(
        self,
        request: SchedulerSequence,
    ) -> None:
        """Discard request-local lookup and save-boundary state."""
        req_id = int(request.seq_id)

        self.cancel_lookup(req_id)
        self._retry_limits.pop(req_id, None)
        self._state_publication_mismatches.discard(req_id)
        self._request_hash_trackers.pop(req_id, None)
        self._compact_publications.pop(req_id, None)
        self._lookup_plans.pop(req_id, None)
        self._pending_loads.pop(req_id, None)
        if req_id in self._compact_loads:
            # Pending metadata has never been dispatched. An in-flight direct
            # destination, however, survives even a premature terminal callback.
            if req_id not in self._inflight_loads:
                self._compact_owner.complete(self._compact_loads.pop(req_id), success=False)
            else:
                self._failed_load_requests.add(req_id)
        else:
            self._inflight_loads.pop(req_id, None)
            self._failed_load_requests.discard(req_id)
        self._next_save_block.pop(req_id, None)
        return None

    def finish_transfers_after_worker_drain(self) -> None:
        """Forget completions whose worker outputs were discarded by sleep."""
        for access in self._compact_loads.values():
            self._compact_owner.complete(access, success=False)
        self._compact_loads.clear()
        self._lookup_plans.clear()
        if self.client is not None:
            self.client.discard_all()
        self._pending_loads.clear()
        self._inflight_loads.clear()
        self._retry_limits.clear()
        self._state_publication_mismatches.clear()
        self._ready_decode_saves.clear()
        self._finish_saves(tuple(self._inflight_saves), confirmed=False)

    def _finish_saves(self, save_ids: Iterable[int], *, confirmed: bool) -> None:
        """Release terminal saves; only confirmed success advances a turn."""
        for save_id in save_ids:
            operation = self._inflight_saves[save_id]
            save = operation.save
            if operation.lease is not None:
                # Keep the operation if completion validation fails: early rank results cannot release its reader.
                self._compact_owner.complete(operation.lease, success=confirmed and not operation.failed)
                if operation.lease.failed:
                    self._fail_save(operation)
                self._compact_owner.release_reference(operation.lease._store_reference)
            elif save.state is not None:
                self._state_slots.free(save.state.snapshot_slot)
            del self._inflight_saves[save_id]
            request = operation.decode_request
            current_turn = request is not None and request.input_end_pos == operation.input_end_pos
            if current_turn:
                request.prefix_cache.decode_store_save_pending = False
            success = confirmed and not operation.failed
            if operation.write is not None:
                operation.write.success = success
            # Ended requests still own I/O slots, but cannot recreate planning
            # state or advance a later request when their completions arrive.
            if operation.superseded or save.request_id not in self._next_save_block:
                continue
            if not success and save.block_ids:
                self._next_save_block[save.request_id] = min(
                    self._next_save_block[save.request_id], save.start_block)
            # Prefill may already cover all FA blocks of the first decode checkpoint.
            if success and current_turn and save.state is not None:
                request.prefix_cache.last_decode_save_step = max(
                    request.prefix_cache.last_decode_save_step, save.state.boundary_tokens)

    def shutdown(self) -> None:
        """Cancel pending lookups and release the scheduler client."""
        if self._compact_loads or (self._compact_owner is not None and self._inflight_saves):
            raise RuntimeError('Compact Store shutdown requires actual I/O completion or worker drain.')
        if self.client is not None:
            self.client.close()
        self._request_hash_trackers.clear()
        self._compact_publications.clear()
        self._lookup_plans.clear()
        self._pending_loads.clear()
        self._inflight_loads.clear()
        self._failed_load_requests.clear()
        self._retry_limits.clear()
        self._state_publication_mismatches.clear()
        self._next_save_block.clear()
        self._ready_decode_saves.clear()
        self._finish_saves(tuple(self._inflight_saves), confirmed=False)
