# Copyright (c) OpenMMLab. All rights reserved.
# modify from: https://github.com/vllm-project/vllm
"""Public paging scheduler and sequence-lifecycle facade."""

import time
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from torch.profiler import record_function

from lmdeploy.messages import ScheduleMetrics, SchedulerPressure
from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from ..config import CacheConfig, SchedulerConfig, SSMStateCapacity
from ..config import compute_mixed_prefill_budget as compute_mixed_prefill_budget
from ..disagg.config import EngineRole
from ..kv_connector import KVConnectorStepInput
from ..messages import MessageStatus, SchedulerSequence, SchedulerSession, SequenceManager, SequenceMeta
from .block_manager import build_block_manager
from .block_trie import BlockTrie
from .compact_state import SSMStateManager
from .decode_checkpoint import DecodeCheckpointCoordinator
from .eviction_helper import build_eviction_helper
from .kv_load_coordinator import KVLoadCoordinator
from .kv_save_coordinator import KVSaveCoordinator
from .pd_coordinator import PDCoordinator
from .prefill_scheduler import (
    _PrefillScheduler,
    _PrefillTurnPolicy,
    _TentativePrefixMatch,
)
from .seq_states import SequenceLifecycle
from .state_manager import build_state_manager

if TYPE_CHECKING:
    from lmdeploy.pytorch.kv_connector.base import KVConnectorBase

    from .block_trie.checkpoint_lifecycle import StateCheckpointLifecycle

logger = get_logger('lmdeploy')

MapType = dict[int, int]
SeqList = list[SchedulerSequence]


@dataclass
class SchedulerOutput:
    """Paging selection and connector snapshots for one model step."""

    running: SeqList
    swap_in_map: MapType
    swap_out_map: MapType
    copy_map: MapType
    # Absolute post-forward token boundary for each request. The connector
    # rounds it down to full blocks and saves only the suffix not saved before.
    connector_token_lens: tuple[int, ...] = ()
    # Current physical GPU block table for each request. Workers use these IDs
    # to locate KV tensors, but paging may reuse them after ownership is lost.
    connector_block_ids: tuple[tuple[int, ...], ...] = ()
    # Logical paging IDs corresponding to connector_block_ids. Save leases pin
    # these stable ownership handles until all TP ranks finish asynchronous I/O,
    # preventing their physical blocks from being reassigned too early.
    connector_logical_block_ids: tuple[tuple[int, ...], ...] = ()


class Scheduler:
    """Coordinate sequence lifecycle and paging-resource admission.

    Args:
        scheduler_config: Batch and eviction policy.
        cache_config: KV and state-cache configuration.
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        seq_meta: SequenceMeta | None = None,
        kv_connector: 'KVConnectorBase | None' = None,
    ) -> None:
        if cache_config.role != EngineRole.Hybrid and cache_config.window_size > 0:
            raise ValueError('PD disaggregation does not support sliding-window KV eviction: '
                             'handoffs require the complete prompt block table.')
        compact_capacity = cache_config.compact_state_capacity
        if compact_capacity is not None:
            if cache_config.use_mooncake_store or kv_connector is not None:
                if (not cache_config.use_mooncake_store
                        or not callable(getattr(kv_connector, 'bind_compact_state_manager', None))):
                    raise NotImplementedError('Compact scheduler requires the configured Store scheduler connector.')
            expected = SSMStateCapacity.from_cache_config(
                cache_config, compact_capacity.max_update_tokens, runtime_is_auxiliary=cache_config.enable_replayssm)
            if not cache_config.states_shapes or compact_capacity != expected:
                raise ValueError('Compact scheduler capacity must preserve the stateful request geometry.')
        self.scheduler_config = scheduler_config
        self.cache_config = cache_config
        self.sessions: dict[int, SchedulerSession] = OrderedDict()
        self.kv_connector = kv_connector
        self.is_ssm = bool(cache_config.states_shapes)
        seq_meta = seq_meta or SequenceMeta(self.cache_config.block_size)
        seq_meta.enable_prefix_caching = self.cache_config.enable_prefix_caching
        seq_meta.enable_mooncake_store = cache_config.use_mooncake_store
        seq_meta.prefill_save_alignment = (
            cache_config.prefill_save_alignment
            if cache_config.has_store_checkpoints
            and (cache_config.enable_prefix_caching or cache_config.num_store_state_caches) else 0)
        seq_meta.prefill_save_last_only = bool(seq_meta.prefill_save_alignment) and cache_config.prefill_save_last_only
        seq_meta.prefix_cache_decode_save_first = cache_config.prefix_cache_decode_save_first
        seq_meta.prefix_cache_decode_state_interval = cache_config.prefix_cache_decode_state_interval
        seq_meta.prefix_cache_checkpoint_block_size = (
            cache_config.block_size
            if cache_config.enable_prefix_caching and cache_config.prefix_cache_block_aligned else 0)
        seq_meta.prefix_reuse_alignment = cache_config.swa_alignment
        seq_meta.prefix_replay_tail = cache_config.swa_window_size if cache_config.bounded_swa else 1
        seq_meta.prefix_cache_token_lookahead = (
            cache_config.prefix_cache_token_lookahead
            if cache_config.enable_prefix_caching or cache_config.use_mooncake_store else 0)
        # Selected compact GDN/KDA backends export recurrent state at relative
        # 64-token chunk boundaries; conv supports these same boundaries.
        seq_meta.compact_prefill_checkpoint_stride = (
            64 if compact_capacity is not None and (cache_config.enable_prefix_caching
                                                   or cache_config.num_store_state_caches) else 0)
        seq_meta.internal_prefill_checkpoint_stride = (
            int(getattr(cache_config, 'internal_prefill_checkpoint_stride', 0) or 0)
            if compact_capacity is None and self.is_ssm and cache_config.enable_prefix_caching
            and not cache_config.use_mooncake_store else 0)
        seq_meta.store_checkpoint_interval = cache_config.store_checkpoint_interval
        seq_meta.mixed_prefill_min_final_chunk_tokens = (
            0 if cache_config.swa_alignment > 0 and not cache_config.bounded_swa
            else cache_config.mixed_prefill_min_final_chunk_tokens)
        self.seq_meta = seq_meta
        self.seq_manager = SequenceManager(seq_meta)

        self.state_manager = build_state_manager(self.cache_config)
        if compact_capacity is not None and kv_connector is not None:
            # The connector is constructed first; paging owns the only unit
            # allocator. Bind before creating any admission/lifecycle consumer.
            kv_connector.bind_compact_state_manager(self.state_manager)
        self.block_manager = build_block_manager(cache_config)
        transfer_config = cache_config.kv_transfer_config
        # A producer-only connector still needs the save path below, but must
        # not issue lookups. Hybrid loads also acquire a runtime state slot
        # before admitting the asynchronous write.
        external_lookup_enabled = (
            kv_connector is not None
            and transfer_config is not None
            and transfer_config.is_kv_consumer
        )
        checkpoint_state_manager = self.state_manager if self.is_ssm else None
        # Prefix hashes must align with the scheduler's DCP-wide blocks.
        scheduler_block_size = self.cache_config.block_size * self.cache_config.dcp
        self.block_trie = BlockTrie(allocator=self.block_manager.allocator,
                                   block_size=scheduler_block_size,
                                   enabled=self.cache_config.enable_prefix_caching,
                                   cache_config=cache_config,
                                   preserve_writable_blocks=bool(cache_config.num_store_state_caches),
                                   checkpoint_state_manager=checkpoint_state_manager)
        self.hot_swa = self.block_trie.hot_swa
        self.sequence_lifecycle = SequenceLifecycle(
            seq_manager=self.seq_manager,
            block_manager=self.block_manager,
            state_manager=self.state_manager,
            state_checkpoints=self.block_trie.state_checkpoints,
            hot_swa=self.hot_swa,
            prefix_cache_enabled=self.block_trie.enabled,
            is_ssm=self.is_ssm,
            connector=kv_connector,
        )

        # Load admission receives only paging owners plus request-local queue
        # candidates from its caller; it does not reach back through Scheduler.
        self.kv_load_coordinator = KVLoadCoordinator(
            lookup_enabled=external_lookup_enabled,
            connector=kv_connector,
            block_manager=self.block_manager,
            block_trie=self.block_trie,
            sessions=self.sessions,
            state_manager=self.state_manager if cache_config.has_store_checkpoints else None,
            cache_config=cache_config,
        )
        self.eviction_helper = build_eviction_helper(
            self.scheduler_config.eviction_type,
            block_manager=self.block_manager,
            block_trie=self.block_trie,
            state_manager=self.state_manager,
            load_coordinator=self.kv_load_coordinator,
            is_ssm=self.is_ssm,
        )
        self._prefill_scheduler = _PrefillScheduler(
            scheduler_config=self.scheduler_config,
            cache_config=self.cache_config,
            is_ssm=self.is_ssm,
            block_manager=self.block_manager,
            block_trie=self.block_trie,
            state_manager=self.state_manager,
            eviction_helper=self.eviction_helper,
            load_coordinator=self.kv_load_coordinator,
        )
        # Keep save call sites uniform even when the producer role is disabled.
        self.kv_save_coordinator = KVSaveCoordinator(self.block_manager)
        self._num_failed_kv_saves = 0
        self.decode_checkpoints = DecodeCheckpointCoordinator(
            block_manager=self.block_manager, block_trie=self.block_trie, state_manager=self.state_manager,
            connector=kv_connector, save_coordinator=self.kv_save_coordinator,
            store_last_only=cache_config.defer_decode_store_save)

        self.pd_coordinator = PDCoordinator(self.block_manager, self.state_manager)
        self.scheduler_tick = 0
        self._scheduler_id = uuid4().hex
        self._num_preemptions = 0

    def tick(self):
        """Mark one scheduler progress step (once per forward dispatch)."""
        self.scheduler_tick += 1

    def shutdown(self) -> None:
        """Release scheduler-side connector resources exactly once.

        Engine shutdown normally drains worker queues first. Clearing scheduler ownership here makes repeated shutdown
        harmless and prevents any later scheduling path from starting new external work.
        """
        self.pd_coordinator.require_drained()
        connector = self.kv_connector
        # Fail closed before dropping paging records if compact Store still
        # owns a destination. Shutdown is not itself a worker-drain proof.
        compact = self.cache_config.compact_state_capacity is not None
        if compact and connector is not None:
            connector.shutdown()
        self.kv_connector = None
        self.sequence_lifecycle.disable_connector()
        self.kv_load_coordinator.shutdown()
        self.decode_checkpoints.clear()
        self.kv_save_coordinator.clear()
        hot_swa = getattr(self, 'hot_swa', None)
        if hot_swa is not None:
            hot_swa.clear()
        if not compact and connector is not None:
            connector.shutdown()

    @property
    def last_schedule_had_pending_lookup(self) -> bool:
        """Whether the latest prefill turn encountered a pending lookup."""
        return self._prefill_scheduler.last_schedule_had_pending_lookup

    def has_waiting_long_prefill(self, token_budget: int | None = None):
        """Whether a waiting request would need a non-final prefill chunk."""
        return self._prefill_scheduler.has_waiting_long_prefill(self.waiting, token_budget)

    def reserve_long_context_chunk(self,
                                   seq: SchedulerSequence,
                                   chunk_size: int,
                                   prealloc_size: int = 0,
                                   is_last_chunk: bool = False):
        """Reserve KV blocks for the next chunk of a running long prefill."""
        return self._prefill_scheduler.reserve_long_context_chunk(
            seq,
            stopped=self.hanging,
            waiting=self.waiting,
            chunk_size=chunk_size,
            prealloc_size=prealloc_size,
            is_last_chunk=is_last_chunk,
        )

    # Remote-loading sequences are intentionally separate from WAITING: workers
    # may address their destination blocks, so ordinary scheduling/eviction
    # must not treat them as candidates until the coordinator publishes them.

    # Sequence views.
    @property
    def waiting(self) -> SeqList:
        return list(self.seq_manager.get_sequences(MessageStatus.WAITING).values())

    @property
    def hanging(self) -> SeqList:
        return list(self.seq_manager.get_sequences(MessageStatus.STOPPED).values())

    @property
    def migration_waiting(self) -> SeqList:
        return list(self.seq_manager.get_sequences(MessageStatus.MIGRATION_WAITING).values())

    @property
    def migration_done(self) -> SeqList:
        return list(self.seq_manager.get_sequences(MessageStatus.MIGRATION_DONE).values())

    # Sequence counts.
    def num_waiting(self) -> int:
        return self.seq_manager.num_sequences(MessageStatus.WAITING)

    def num_remote_loading(self) -> int:
        return self.seq_manager.num_sequences(MessageStatus.WAITING_FOR_REMOTE_KVS)

    def num_ready(self) -> int:
        return self.seq_manager.num_sequences(MessageStatus.READY)

    def num_running(self) -> int:
        return self.seq_manager.num_sequences(MessageStatus.RUNNING)

    # Non-empty status checks used by engine control flow.
    def has_waiting(self) -> bool:
        return self.seq_manager.num_sequences(MessageStatus.WAITING) > 0

    def has_remote_loading(self) -> bool:
        return self.seq_manager.num_sequences(MessageStatus.WAITING_FOR_REMOTE_KVS) > 0

    def has_ready(self) -> bool:
        return self.seq_manager.num_sequences(MessageStatus.READY) > 0

    def has_migration_waiting(self) -> bool:
        return self.seq_manager.num_sequences(MessageStatus.MIGRATION_WAITING) > 0

    def has_migration_done(self) -> bool:
        return self.seq_manager.num_sequences(MessageStatus.MIGRATION_DONE) > 0

    def add_session(self, session_id: int):
        """Add new session.

        Args:
            session_id (int): New session id.
        """
        assert session_id not in self.sessions
        session = SchedulerSession(session_id, seq_meta=self.seq_meta, lifecycle=self.sequence_lifecycle)
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: int) -> SchedulerSession | None:
        """Return one session owner, if it exists."""
        return self.sessions.get(session_id)

    def get_sessions(self) -> list[SchedulerSession]:
        """Return a snapshot of current session owners."""
        return list(self.sessions.values())

    def schedule_migration(self):
        """Admit waiting migration sequences to paging resources."""
        migration_ready: SeqList = []
        migration_waiting = sorted(
            self.migration_waiting,
            key=lambda seq: seq.arrive_time,
        )

        occupied = sum(self.seq_manager.num_sequences(status) for status in (
            MessageStatus.READY, MessageStatus.RUNNING, MessageStatus.MIGRATION_READY,
            MessageStatus.MIGRATION_RUNNING, MessageStatus.MIGRATION_DONE))
        max_batches = self.scheduler_config.max_batches - occupied
        while migration_waiting and len(migration_ready) < max_batches:
            seq = migration_waiting.pop(0)
            handoff = seq.migration_request.handoff
            if handoff is not None and not self.pd_coordinator.can_admit_receive(seq):
                continue
            # Reserve the target verification and draft tail before pinning a
            # receive, so a full prompt cannot strand D without decode space.
            prealloc_size = 2 * len(handoff.draft_token_ids) + 1 if handoff is not None else 0
            prefix_match = None
            if self.block_trie.enabled:
                prefix_match = _TentativePrefixMatch(
                    seq,
                    self.block_trie,
                    self.block_manager,
                    is_ssm=self.is_ssm,
                    preserve_existing_state=False,
                )
                prefix_match.match(pd_boundary=handoff.valid_token_count if handoff is not None else None)
            evictable = list(
                chain(
                    reversed(self.hanging),
                    reversed(migration_waiting),
                ))
            # A receive can fit the idle KV space yet starve the very
            # next growth of an active decode. Preempting it would force
            # the Decode worker to prefill its history again. Check room
            # for one growth per row, without assigning it to the transfer.
            active = occupied + len(migration_ready)
            if handoff is not None and self.cache_config.role == EngineRole.Decode:
                capacity_tokens = prealloc_size
                if active:
                    width = len(handoff.draft_token_ids) + 1
                    growth = max(2, self.scheduler_config.prefill_interval) * width
                    block = self.cache_config.block_size * self.cache_config.dcp
                    capacity_tokens += (active + 1) * ((growth + block - 1) // block) * block
                admitted = self.eviction_helper.try_make_capacity_for(
                    seq, evictable, capacity_tokens, require_all_blocks=True)
            else:
                admitted = self.eviction_helper.try_make_capacity_for(seq, evictable, prealloc_size)
            if not admitted:
                if prefix_match is not None:
                    prefix_match.rollback('migration capacity admission failed')
                break

            # allocate session memory
            self.block_manager.allocate(seq, prealloc_size)
            if self.is_ssm:
                self.state_manager.allocate(seq)
            if handoff is not None:
                self.pd_coordinator.prepare_receive(seq)
            self.block_trie.finalize_match(seq)
            if prefix_match is not None:
                prefix_match.commit()
            seq.state.activate()
            migration_ready.append(seq)

        return migration_ready

    def prefetch_kv_lookups(self) -> None:
        """Offer one waiting batch to metadata lookup without admitting it.

        Use arrival/registration order and a fixed lookahead bound. Local trie matching and all resource ownership
        remain in prefill admission.
        """
        if not self.kv_load_coordinator.lookup_enabled:
            return
        waiting = self.seq_manager.get_sequences(MessageStatus.WAITING).values()
        candidates = list(islice(waiting, self.scheduler_config.max_batches))
        self.kv_connector.prefetch_lookups([
            seq for seq in candidates
            if not seq.pd_metadata_only and not self.kv_load_coordinator.is_remote_ready(seq)
        ])

    def take_multimodal_requests(self) -> SeqList:
        """Drain admission's media requests, dropping cancelled sequences."""
        pending = self._prefill_scheduler.multimodal_requests
        self._prefill_scheduler.multimodal_requests = []
        return [seq for seq in pending if seq.status == MessageStatus.WAITING_FOR_MULTIMODALS]

    def schedule(self,
                 is_prefill: bool,
                 prealloc_size: int = 0,
                 allow_long_prefill: bool = True,
                 prefer_long_prefill: bool = False,
                 token_budget: int | None = None,
                 priority_seq: SchedulerSequence | None = None,
                 min_prealloc_size: int | None = None):
        """Select the next prefill batch.

        Decode capacity is admitted by :meth:`schedule_running`.
        """
        if not is_prefill:
            raise ValueError(
                'schedule only selects prefill work; use schedule_running '
                'for decode capacity admission')

        turn_policy = _PrefillTurnPolicy.from_flags(
            allow_long_prefill,
            prefer_long_prefill,
        )
        running = self._prefill_scheduler.schedule(
            waiting=self.waiting,
            stopped=self.hanging,
            num_ready=self.num_ready(),
            num_running=self.num_running(),
            turn_policy=turn_policy,
            prealloc_size=prealloc_size,
            token_budget=token_budget,
            priority_seq=priority_seq,
            min_prealloc_size=min_prealloc_size,
        )
        return SchedulerOutput(
            running=running,
            swap_in_map={},
            swap_out_map={},
            copy_map={},
        )

    def schedule_mixed_prefill(self, token_budget, max_seqs, prealloc_size=0, allow_nonfinal_long_prefill=True,
                               min_final_chunk_tokens=0, chunk_alignment=0, eligible_fn=None, token_capacity=None,
                               min_prealloc_size: int | None = None):
        """Admit new prompt rows after the decode allocation has been fixed."""
        available = self.scheduler_config.max_batches - self.num_ready() - self.num_running()
        return self._prefill_scheduler.schedule_mixed_prefill(
            self.waiting, self.hanging, token_budget, min(max_seqs, available), prealloc_size,
            allow_nonfinal_long_prefill, min_final_chunk_tokens, chunk_alignment, eligible_fn, token_capacity,
            min_prealloc_size=min_prealloc_size)

    @record_function('schedule_running')
    def schedule_running(self, running: SeqList, num_required_tokens: int = 1, prealloc_size: int = 1):
        """Admit KV growth for running sequences and return their validity."""
        assert len(running) > 0
        eviction_helper = self.eviction_helper

        valid_mask = [True] * len(running)
        for idx in reversed(range(len(running))):
            seq = running[idx]
            if seq.status != MessageStatus.RUNNING:
                valid_mask[idx] = False
                continue
            if isinstance(self.state_manager, SSMStateManager):
                # Prefill admission reserved expansion capacity. Do this even
                # when KV needs no new block; masking a live promotion failure
                # would send the completed prefill down the eviction path.
                bank = self.state_manager.bank_for(seq)
                if not self.state_manager.promote_to_decode(bank):
                    raise RuntimeError('Admitted compact decode expansion lost its reserved capacity.')
            num_required_blocks = self.block_manager.num_required_blocks(seq, num_required_tokens)
            if num_required_blocks == 0:
                continue

            # A prefill admitted with minimum headroom may reach another
            # page boundary before the next interval. Apply the same floor.
            allocation = prealloc_size
            evictable = self.hanging + self.waiting
            if not eviction_helper.try_make_capacity_for(seq, evictable, allocation):
                if (not self.cache_config.enable_mixed_prefill_decode or num_required_tokens >= allocation
                        or not eviction_helper.try_make_capacity_for(seq, evictable, num_required_tokens)):
                    if self.cache_config.role == EngineRole.Decode:
                        logger.warning('Decode KV growth failed, returning session %s to prefill '
                                       '(allocated_blocks=%d, free_blocks=%d, prealloc_tokens=%d).',
                                       seq.session_id, seq.num_blocks, self.block_manager.get_num_free_gpu_blocks(),
                                       prealloc_size)
                    self.preempt_seqs((seq, ))
                    valid_mask[idx] = False
                    continue
                allocation = num_required_tokens
            self.block_manager.allocate(seq, allocation)
            self.block_trie.allocate(seq)
        return valid_mask

    def finish_swa(self, seq: SchedulerSequence) -> None:
        """Queue short-lived local state and durable owner KV independently of
        each other."""
        if self.cache_config.swa_alignment and seq.prefix_cache.release_interrupted_swa(seq):
            return
        if self.hot_swa is not None:
            self.hot_swa.finish(seq)
        config = self.cache_config
        if (config.bounded_swa and self.kv_connector is not None and config.use_mooncake_store
                and config.kv_transfer_config.is_kv_producer):
            self.decode_checkpoints.save_owner_blocks(seq)

    def stop_session(self, session_id: int):
        """Stop session.

        Args:
            session_id (int): The session id.
        """
        assert session_id in self.sessions
        session = self.sessions[session_id]
        connector = self.kv_connector
        for seq in session.sequences.values():
            # A lookup owns no GPU destinations and can be cancelled directly.
            if connector is not None:
                connector.cancel_lookup(seq.seq_id)
            # An active load may still write GPU memory. Defer the state change
            # until all ranks terminate instead of making its blocks evictable.
            if self.pd_coordinator.defer_end(seq, stop=True):
                continue
            if self.kv_load_coordinator.defer_stop_if_loading(seq):
                continue
            self.finish_swa(seq)
            seq.state.stop()

    def end_session(self, session_id: int):
        """End session.

        Args:
            session_id (int): The session id.
        """
        if self.seq_meta.sampling_strategy is not None:
            self.seq_meta.sampling_strategy.on_session_end(session_id)
        session = self.sessions[session_id]
        seqs = list(session.sequences.values())
        connector = self.kv_connector
        for seq in seqs:
            if connector is not None:
                connector.cancel_lookup(seq.seq_id)
            # Session removal also frees sequence blocks, so it must be deferred
            # while a worker may still address an in-flight load destination.
            if self.pd_coordinator.defer_end(seq):
                continue
            if self.kv_load_coordinator.defer_end_if_loading(seq):
                continue
            # stop session so it won't get scheduled again
            self.finish_swa(seq)
            seq.state.stop()
            session.end_sequence(seq)
        if not session.sequences:
            self.sessions.pop(session_id)

    def has_unfinished(self):
        """Whether model, migration, load, or save ownership is outstanding.

        Remote-loading requests are outside the normal waiting queue, and save leases may outlive their request. Both
        must keep the engine alive until workers stop accessing paging-owned memory.
        """
        return (
            self.has_ready()
            or self.has_waiting()
            or self.has_remote_loading()
            or self.has_migration_done()
            or bool(getattr(self, 'hot_swa', None) and self.hot_swa.pending)
            or self.kv_save_coordinator.has_pending()
        )

    def build_connector_meta(
        self,
        running: SeqList,
        connector_token_lens: tuple[int, ...] = (),
        connector_state_ids: tuple[int, ...] = (),
        is_decode_checkpoint: bool = False,
        compact_state_references=(),
    ):
        """Build and lease one connector payload after work selection.

        This is called even when ``running`` is empty because connector-only
        executor steps submit pending transfers and poll completions. For a
        prefill save, block tables are snapshotted only after the model batch is
        fixed, then logical leases are acquired before metadata reaches workers.
        """
        connector = self.kv_connector
        if connector is None:
            return None
        if connector_token_lens:
            # Workers address the current physical cache slots, while save
            # leases pin logical block ownership across asynchronous I/O.
            logical_block_ids = tuple(
                tuple(int(block_id) for block_id in seq.logical_blocks.get_real_blocks())
                for seq in running
            )
            block_ids = tuple(
                tuple(int(block_id) for block_id in self.block_manager.get_block_table(seq))
                for seq in running
            )
        else:
            logical_block_ids = ()
            block_ids = ()
        step_input = KVConnectorStepInput(
            running=running,
            connector_token_lens=connector_token_lens,
            connector_block_ids=block_ids,
            connector_logical_block_ids=logical_block_ids,
            connector_state_ids=connector_state_ids,
            is_decode_checkpoint=is_decode_checkpoint,
            compact_state_references=compact_state_references,
        )
        metadata = connector.build_connector_meta(step_input)
        if metadata is not None:
            # Acquire before the caller queues metadata. Sequence cleanup may
            # otherwise release the last block reference before save starts.
            try:
                self.kv_save_coordinator.acquire(metadata)
            except Exception:
                if isinstance(self.state_manager, SSMStateManager):
                    self.rollback_compact_connector_meta(metadata)
                raise
        return metadata

    def rollback_compact_connector_meta(self, metadata):
        """Release a CPU packet's leases; never call after worker dispatch."""
        self.kv_connector.rollback_compact_metadata(metadata)
        self.kv_save_coordinator.release_completed_leases(
            frozenset(lease.operation_id for lease in metadata.get_save_block_leases()))

    def has_kv_connector(self) -> bool:
        """Whether connector work can be produced or polled."""
        return self.kv_connector is not None

    def update_connector_output(self, connector_output) -> None:
        """Convert all-TP worker progress into paging state transitions.

        The connector filters/aggregates rank-local output first. Paging then publishes or rolls back loads and releases
        only save operations known to be terminal across all ranks.
        """
        if connector_output is None or self.kv_connector is None:
            return
        result = self.kv_connector.update_connector_output(connector_output)
        self._num_failed_kv_saves += result.num_failed_saves
        self.kv_load_coordinator.apply_load_results(result.load_results)
        self.kv_save_coordinator.release_completed_leases(
            result.completed_save_ids)

    def release_completed_prefill_reservations(self, seqs: SeqList) -> None:
        """Release soft targets only after forward output advanced history."""
        self.kv_load_coordinator.release_completed_prefill_reservations(seqs)

    def finish_kv_transfers_after_worker_drain(self) -> None:
        """Release paging ownership after worker transfer queues have drained.

        Engine sleep may discard prefetched completion outputs. Worker drain is
        the alternate terminal proof: deferred ended loads can be removed and
        save leases can be released even without their normal output events.
        Full cache invalidation belongs to reset_cache_after_worker_drain,
        after these model/Store accesses and KV save leases have retired.
        """
        # The caller has proved BOTH model and connector quiescence. Deferred
        # sequence removal closes banks, but their physical I/O holds survive
        # until connector retirement; only then may compact host reset run.
        self.kv_load_coordinator.finish_deferred_loads_after_worker_drain()
        self.sequence_lifecycle.drain_pd_forwards()
        self.decode_checkpoints.clear()
        if isinstance(self.state_manager, SSMStateManager):
            if self.sessions:
                raise RuntimeError('Compact cache drain requires all scheduler sessions to be ended.')
            # Discarded model acknowledgments must retire before their Store
            # dependents; this phase cannot release any Store read/write hold.
            self.state_manager.finish_cancelled_forwards_after_worker_drain(preserve_store=True)
        if self.kv_connector is not None:
            self.kv_connector.finish_transfers_after_worker_drain()
        self.kv_save_coordinator.clear()
        hot_swa = getattr(self, 'hot_swa', None)
        if hot_swa is not None:
            hot_swa.clear()

    def reset_cache_after_worker_drain(self) -> None:
        """Invalidate local cache identity after sleep discards worker storage.

        Ended external loads and save leases must release their references first. Remote Store objects are not
        invalidated; future requests may restore them through the normal lookup/load completion protocol.
        """
        self.pd_coordinator.require_drained()
        self.finish_kv_transfers_after_worker_drain()
        if self.sessions:
            raise RuntimeError('Cannot reset cache before all sessions have ended.')
        if isinstance(self.state_manager, SSMStateManager):
            self.block_trie.reset_compact_after_worker_drain()
        else:
            self.block_trie.clear()
        self.pd_coordinator.reset()

    def get_block_tables(self, seqs: SeqList):
        """Get block tables for the sequences."""
        return [self.block_manager.get_block_table(seq) for seq in seqs]

    @property
    def state_checkpoints(self) -> 'StateCheckpointLifecycle':
        """Return the prefix-checkpoint lifecycle owner."""
        return self.block_trie.state_checkpoints

    def cache_routed_experts(self, seqs: SeqList) -> None:
        """Publish routed-expert history to reusable prefix nodes."""
        self.block_trie.cache_routed_experts(seqs)

    def resolve_gpu_block_offsets(self, logical_block_ids):
        """Resolve paging-owned logical ids for a forward cache-copy plan."""
        return self.block_manager.resolve_gpu_block_offsets(logical_block_ids)

    def activate_seqs(self, running: SeqList):
        """Mark a ready batch as running at the engine dispatch boundary."""
        for seq in running:
            if seq.status == MessageStatus.READY:
                seq.state.activate()

    def preempt_seqs(self, seqs: Iterable[SchedulerSequence]) -> None:
        """Return invalid decode sequences to their evictable queue states."""
        for seq in seqs:
            # Prefetch cleanup also visits finished rows and rows that were
            # already evicted by schedule_running in the same turn.
            active = seq.status in (MessageStatus.READY, MessageStatus.RUNNING)
            if seq.prefill_trace is not None:
                seq.prefill_trace.preempt()
            if seq.status == MessageStatus.RUNNING:
                seq.state.deactivate()
            # A prefill retry can roll back retained blocks before another
            # request reclaims them through the eviction helper.
            if self.block_trie.enabled or self.kv_connector is not None:
                seq.prefix_cache.suppress_match_stats = True
            self.finish_swa(seq)
            self.kv_load_coordinator.release_tracking(seq)
            seq.state.evict()
            if active and seq.status == MessageStatus.WAITING:
                self._num_preemptions += 1

    @contextmanager
    def seqs_migration_activation(self, running: SeqList):
        """Keep a migration batch running only while applying its output."""
        for seq in running:
            if seq.status == MessageStatus.MIGRATION_READY:
                seq.state.activate()
        try:
            yield running
        finally:
            for seq in running:
                if seq.status == MessageStatus.MIGRATION_RUNNING:
                    seq.state.deactivate()

    def resume_completed_migrations(self):
        """Move completed migration sequences back to the waiting queue."""
        for seq in self.migration_done:
            if not seq.pd_decode_pending:
                seq.state.activate()

    def schedule_pd_decode(self):
        """Admit complete remote prefills directly to their first decode."""
        available = self.scheduler_config.max_batches - self.num_ready() - self.num_running()
        if available <= 0:
            return []
        # Local prefills may have occupied the slots while RDMA was in flight.
        # Completed imports retain their allocations in MIGRATION_DONE until admitted.
        pending = sorted((seq for seq in self.migration_done if seq.pd_decode_pending),
                         key=lambda seq: seq.arrive_time)
        running = pending[:available]
        for seq in running:
            seq.state.activate()
            seq.state.activate()
            if isinstance(self.state_manager, SSMStateManager):
                if not self.state_manager.promote_to_decode(self.state_manager.bank_for(seq)):
                    raise RuntimeError('PD receive lost its reserved decode state capacity.')
        return running

    def _get_request_cache_blocks(self) -> int:
        """Return GPU KV blocks referenced by requests, counted once."""
        # Logical IDs span the full address space, including the reserved GPU range.
        num_logical_blocks = self.block_manager.num_gpu_blocks + self.block_manager.num_cpu_blocks
        request_block_mask = np.zeros(num_logical_blocks, dtype=np.bool_)
        seen_prefix_anchors = set()
        block_size = self.cache_config.block_size

        for seq in self.seq_manager.get_all_sequences():
            if seq.status == MessageStatus.STOPPED or seq.num_blocks == 0:
                continue

            logical_blocks = seq.logical_blocks.get_real_blocks()
            prefix_cache = seq.prefix_cache
            match_start = prefix_cache.match_start_step
            matched_end = match_start + seq.cached_tokens
            num_matched_blocks = matched_end // block_size
            can_group_prefix = (
                seq.cached_tokens > 0
                and match_start == seq.input_start_pos
                and match_start % block_size == 0
                and matched_end % block_size == 0
                and matched_end <= seq.num_history_ids
                and 0 < num_matched_blocks <= len(logical_blocks)
                and not prefix_cache.recompute_overlap.trie_block_map
            )
            if can_group_prefix:
                # A matched endpoint block identifies its canonical trie path.
                # Mark that path once, then only each request's private suffix.
                anchor = (num_matched_blocks, int(logical_blocks[num_matched_blocks - 1]))
                if anchor in seen_prefix_anchors:
                    logical_blocks = logical_blocks[num_matched_blocks:]
                else:
                    seen_prefix_anchors.add(anchor)

            request_block_mask[logical_blocks] = True

        logical_block_ids = np.flatnonzero(request_block_mask)
        return self.block_manager.allocator.count_gpu_blocks(logical_block_ids)

    @property
    def schedule_metrics(self):
        capacity = self.block_manager.num_gpu_blocks - self.cache_config.num_reserved_gpu_blocks
        allocated = capacity - self.block_manager.get_num_free_gpu_blocks()
        used = self._get_request_cache_blocks() if capacity and _envs.enable_request_cache_usage_metric else allocated
        cache_usage = used / capacity if capacity else 0.0
        external_stats = self.kv_load_coordinator.prefix_cache_stats
        external_prefix_cache_queries = (
            external_stats.num_query_tokens + self.pd_coordinator.external_prefix_cache_queries)
        external_prefix_cache_hits = (
            external_stats.num_hit_tokens + self.pd_coordinator.external_prefix_cache_hits)
        external_prefix_cache_enabled = self.cache_config.use_mooncake_store or external_prefix_cache_queries > 0
        external_prefix_cache_hit_rate = (
            external_prefix_cache_hits / external_prefix_cache_queries if external_prefix_cache_queries else 0.0
        ) if external_prefix_cache_enabled else None
        num_sequences = self.seq_manager.num_sequences
        pd_queued = num_sequences(MessageStatus.MIGRATION_WAITING)
        pd_receiving = (num_sequences(MessageStatus.MIGRATION_READY)
                        + num_sequences(MessageStatus.MIGRATION_RUNNING))
        pd_ready = num_sequences(MessageStatus.MIGRATION_DONE)
        waiting = (self.num_waiting() + self.num_ready() + self.num_remote_loading()
                   + num_sequences(MessageStatus.WAITING_FOR_MULTIMODALS)
                   + pd_queued + pd_receiving + pd_ready)
        # Queue entries are inserted in order, including re-admission after preemption.
        queue = self.seq_manager.get_sequences(MessageStatus.WAITING)
        oldest = next(iter(queue.values()), None)
        pressure = SchedulerPressure(
            capacity=capacity,
            allocated=allocated,
            used=used,
            preemptions=self._num_preemptions,
            oldest_waiting_seconds=time.monotonic() - oldest.waiting_since if oldest is not None else 0.0,
            scheduler_id=self._scheduler_id,
        )
        return ScheduleMetrics(
            pressure=pressure,
            active_seqs=self.num_running(),
            waiting_seqs=waiting,
            pd_queued_seqs=pd_queued,
            pd_receiving_seqs=pd_receiving,
            pd_ready_seqs=pd_ready,
            cache_usage=cache_usage,
            prefix_cache_hit_rate=self.block_trie.stats.hit_rate(),
            scheduler_tick=self.scheduler_tick,
            external_prefix_cache_hit_rate=external_prefix_cache_hit_rate,
            external_prefix_cache_queries=external_prefix_cache_queries,
            external_prefix_cache_hits=external_prefix_cache_hits,
            num_evicted_blocks=self.block_trie.num_evicted_blocks,
            external_prefix_cache_loaded_tokens=self.kv_load_coordinator.num_loaded_tokens,
            external_prefix_cache_load_failures=self.kv_load_coordinator.num_failed_loads,
            external_prefix_cache_save_failures=self._num_failed_kv_saves,
        )
