# Copyright (c) OpenMMLab. All rights reserved.
# modify from: https://github.com/vllm-project/vllm
"""Public paging scheduler and sequence-lifecycle facade."""

import os
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING

import numpy as np
from torch.profiler import record_function

from lmdeploy.messages import ScheduleMetrics
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.bi_evict_types import (
    BIEvictInOp,
    BIEvictOutOp,
    BIEvictStepOps,
)
from lmdeploy.utils import get_logger

from ..config import CacheConfig, SchedulerConfig, SSMStateCapacity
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


@dataclass(frozen=True, slots=True)
class _BIEvictRecord:
    num_history_ids: int
    num_blocks: int
    has_state: bool
    reserved_bytes: int = 0
    stopped: bool = False
    num_state_units: int = 0
    num_valid_ids: int = -1
    draft_tokens: tuple[int, ...] = ()
    model_meta: object = None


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
            if self.is_ssm and (cache_config.enable_prefix_caching or cache_config.num_store_state_caches) else 0)
        seq_meta.prefill_save_last_only = bool(seq_meta.prefill_save_alignment) and cache_config.prefill_save_last_only
        seq_meta.prefix_cache_decode_save_first = cache_config.prefix_cache_decode_save_first
        seq_meta.prefix_cache_decode_state_interval = cache_config.prefix_cache_decode_state_interval
        seq_meta.prefix_cache_checkpoint_block_size = (
            cache_config.block_size
            if cache_config.enable_prefix_caching and cache_config.prefix_cache_block_aligned else 0)
        seq_meta.prefix_cache_token_lookahead = (
            cache_config.prefix_cache_token_lookahead
            if cache_config.enable_prefix_caching or cache_config.use_mooncake_store else 0)
        # Selected compact GDN/KDA backends export recurrent state at relative
        # 64-token chunk boundaries; conv supports these same boundaries.
        seq_meta.compact_prefill_checkpoint_stride = (
            64 if compact_capacity is not None and (cache_config.enable_prefix_caching
                                                   or cache_config.num_store_state_caches) else 0)
        seq_meta.store_checkpoint_interval = cache_config.store_checkpoint_interval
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
                                   preserve_writable_blocks=bool(cache_config.num_store_state_caches),
                                   checkpoint_state_manager=checkpoint_state_manager)
        self.sequence_lifecycle = SequenceLifecycle(
            seq_manager=self.seq_manager,
            block_manager=self.block_manager,
            state_manager=self.state_manager,
            state_checkpoints=self.block_trie.state_checkpoints,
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
            state_manager=self.state_manager if self.is_ssm else None,
        )
        self._bi_evicted_seqs: dict[int, _BIEvictRecord] = {}
        self.bi_snapshot_blocked = False
        self._bi_snapshot_limit = (int(os.getenv('LMDEPLOY_BI_SNAPSHOT_MAX_BYTES', 4 << 30))
                                   if cache_config.enable_batch_invariant else 0)
        if self._bi_snapshot_limit < 0:
            raise ValueError('LMDEPLOY_BI_SNAPSHOT_MAX_BYTES must be nonnegative.')
        self._bi_reserved_bytes = 0
        self._bi_restoring_bytes = 0
        self._bi_limit_warned = False
        self._pending_bi_evict_out: list[BIEvictOutOp] = []
        self._pending_bi_evict_in: list[BIEvictInOp] = []
        self._pending_bi_evict_discard: list[int] = []
        self.eviction_helper = build_eviction_helper(
            self.scheduler_config.eviction_type,
            block_manager=self.block_manager,
            block_trie=self.block_trie,
            state_manager=self.state_manager,
            load_coordinator=self.kv_load_coordinator,
            is_ssm=self.is_ssm,
            on_bi_evict_out=self._record_bi_evict_out if self.cache_config.enable_batch_invariant else None,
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
            bi_evicted_seqs=self._bi_evicted_seqs,
            restore_bi_turn=self._restore_bi_turn,
            can_admit_bi=self._can_admit_bi if cache_config.enable_batch_invariant else None,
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

    def tick(self):
        """Mark one scheduler progress step (once per forward dispatch)."""
        self.scheduler_tick += 1

    def _record_bi_evict_out(self, seq: SchedulerSequence) -> bool | None:
        """Keep confirmed history for stopped turns, plus proposals for live
        decode."""
        stopped = seq.status == MessageStatus.STOPPED
        if (not self.cache_config.enable_batch_invariant
                or seq.resume_recompute_pending
                or getattr(seq, '_recompute_compact_on_resume', False)
                or (stopped and self.cache_config.enable_replayssm
                    and hasattr(seq, 'restore_bi_evict_draft_tokens'))
                or seq.num_history_ids <= 0
                or seq.num_blocks <= 0
                or len(seq.generated_ids) == 0):
            return
        draft_tokens: tuple[int, ...] = ()
        num_valid_ids = getattr(seq, 'num_valid_ids', None)
        if not stopped and num_valid_ids is not None:
            if len(seq.history_cache) > num_valid_ids:
                draft_tokens = tuple(int(t) for t in seq.history_cache[num_valid_ids:])
            else:
                draft_tokens = tuple(getattr(seq, '_bi_saved_draft_tokens', ()))
        logical_block_size = self.cache_config.block_size * self.cache_config.dcp
        used_tokens = seq.num_history_ids
        if not stopped:
            used_tokens += max(seq.num_token_ids, 1 + len(draft_tokens))
        used_blocks = (used_tokens + logical_block_size - 1) // logical_block_size
        phys_blocks = self.block_manager.get_block_table(seq)
        src_blocks = tuple(int(b) for b in phys_blocks[:min(len(phys_blocks), used_blocks)])
        if not src_blocks:
            return
        src_state = -1
        src_state_unit_ids: tuple[int, ...] = ()
        if self.is_ssm and seq.logical_state >= 0:
            if isinstance(self.state_manager, SSMStateManager):
                bank = self.state_manager.bank_for(seq)
                src_state = int(bank.auxiliary_id)
                src_state_unit_ids = tuple(int(u) for u in bank.unit_ids)
            else:
                src_state = int(seq.logical_state)
        size = len(src_blocks) * self.cache_config.bi_snapshot_block_bytes
        if src_state >= 0:
            size += self.cache_config.bi_snapshot_state_bytes
        if self._bi_reserved_bytes + size > self._bi_snapshot_limit:
            self.bi_snapshot_blocked = True
            if not self._bi_limit_warned:
                get_logger('lmdeploy').warning(
                    'BI snapshot budget full: reserved=%d requested=%d limit=%d bytes per worker. '
                    'Keeping GPU ownership. End idle sessions or increase LMDEPLOY_BI_SNAPSHOT_MAX_BYTES.',
                    self._bi_reserved_bytes, size, self._bi_snapshot_limit)
                self._bi_limit_warned = True
            return False
        self._bi_reserved_bytes += size
        self._pending_bi_evict_out.append(BIEvictOutOp(
            seq_id=int(seq.seq_id),
            src_block_ids=src_blocks,
            src_state_slot=src_state,
            src_state_unit_ids=src_state_unit_ids,
        ))
        cur_valid = int(num_valid_ids) if num_valid_ids is not None else len(seq.history_cache)
        self._bi_evicted_seqs[int(seq.seq_id)] = _BIEvictRecord(
            num_history_ids=int(seq.num_history_ids),
            num_blocks=len(src_blocks),
            has_state=src_state >= 0,
            num_valid_ids=cur_valid,
            stopped=stopped,
            reserved_bytes=size,
            num_state_units=len(src_state_unit_ids),
            draft_tokens=draft_tokens,
            model_meta=seq.model_meta,
        )

    def _discard_bi_evicted_seq(self, seq_id: int) -> None:
        rec = self._bi_evicted_seqs.pop(int(seq_id), None)
        if rec is not None:
            self._bi_reserved_bytes -= rec.reserved_bytes
            self._bi_limit_warned = False
            # A session may end before the worker receives the capture.
            self._pending_bi_evict_out = [op for op in self._pending_bi_evict_out if op.seq_id != seq_id]
            self._pending_bi_evict_discard.append(int(seq_id))

    def has_bi_evicted_seqs(self) -> bool:
        return bool(self._bi_evicted_seqs)

    def _restore_bi_turn(self, seq: SchedulerSequence) -> None:
        """Bind the saved history to the new turn's admitted prefill slots."""
        seq_id = int(seq.seq_id)
        rec = self._bi_evicted_seqs.pop(seq_id)
        self._bi_restoring_bytes += rec.reserved_bytes
        blocks = self.block_manager.get_block_table(seq)[:rec.num_blocks]
        units = ()
        if rec.has_state and isinstance(self.state_manager, SSMStateManager):
            bank = self.state_manager.bank_for(seq)
            if not self.state_manager.promote_to_decode(bank):
                raise RuntimeError('Missing reserved BI turn state capacity.')
            units = tuple(bank.unit_ids[:rec.num_state_units])
        self._pending_bi_evict_in.append(BIEvictInOp(
            seq_id, tuple(map(int, blocks)), int(seq.logical_state) if rec.has_state else -1, units))

    def _can_admit_bi(self, seq: SchedulerSequence, prealloc_size: int) -> bool:
        """Leave room for live decodes to finish when snapshots cannot cover
        growth."""
        count = self.num_ready() + self.num_running()
        if not count:
            return True
        cache = self.cache_config
        remaining = self._bi_snapshot_limit - self._bi_reserved_bytes
        if remaining >= (cache.num_gpu_blocks * cache.bi_snapshot_block_bytes
                         + (count + 1) * cache.bi_snapshot_state_bytes):
            return True
        block = cache.block_size * cache.dcp
        free = self.block_manager.get_num_free_gpu_blocks()
        # Avoid scanning live rows when even full-length requests fit.
        limit = self.scheduler_config.max_session_len
        if limit and free >= (count + 1) * ((limit + 2 * prealloc_size + block - 1) // block):
            return True
        for row in chain((seq,), self.seq_manager.get_sequences(MessageStatus.RUNNING).values(),
                         self.seq_manager.get_sequences(MessageStatus.READY).values()):
            left = max(0, row.sampling_param.max_new_tokens - row.num_new_tokens)
            peak = row.num_valid_ids + left + 2 * prealloc_size
            free -= max(0, (peak + block - 1) // block - row.num_blocks)
            if free < 0:
                return False
        return True

    def bi_stalled_request(self):
        """Only break a closed wait after all possible in-flight releases
        drain."""
        if (not self.bi_snapshot_blocked or self.num_running() or self.has_ready()
                or self.has_remote_loading() or self.last_schedule_had_pending_lookup
                or self.kv_save_coordinator.has_pending() or self.pd_coordinator.exports
                or self.migration_waiting or self.has_migration_done()):
            return None
        return next((seq for seq in reversed(self.waiting)
                     if seq.num_blocks and not self.kv_load_coordinator.is_remote_ready(seq)), None)

    def schedule_bi_evict_restore(self, prealloc_size: int = 1) -> SeqList:
        """Restore BI-evicted mid-decode sequences directly into decode without
        reprefill."""
        if not self.cache_config.enable_batch_invariant or not self._bi_evicted_seqs:
            return []
        max_batches = self.scheduler_config.max_batches - self.num_ready() - self.num_running()
        if max_batches <= 0:
            return []
        restored: SeqList = []
        for seq in list(self.waiting):
            if len(restored) >= max_batches:
                break
            seq_id = int(seq.seq_id)
            rec = self._bi_evicted_seqs.get(seq_id)
            if rec is None or rec.stopped:
                continue
            cur_valid = int(getattr(seq, 'num_valid_ids', len(seq.history_cache)))
            if rec.num_valid_ids >= 0 and cur_valid != rec.num_valid_ids:
                # New user turn tokens were appended after eviction: discard the
                # stale mid-decode snapshot and let normal prefill handle the turn.
                self._discard_bi_evicted_seq(seq_id)
                continue
            if not self._can_admit_bi(seq, prealloc_size):
                continue
            need_blocks = max(
                rec.num_blocks,
                self.block_manager.num_required_blocks(seq, prealloc_size + len(rec.draft_tokens)),
            )
            if self.block_manager.get_num_free_gpu_blocks() < need_blocks:
                self.block_trie.evict(need_blocks - self.block_manager.get_num_free_gpu_blocks())
            if self.block_manager.get_num_free_gpu_blocks() < need_blocks:
                continue
            if rec.has_state:
                if not self.block_trie.state_checkpoints.make_runtime_state_available():
                    continue
                if isinstance(self.state_manager, SSMStateManager):
                    if self.state_manager.get_num_free_runtime() == 0:
                        continue
                elif self.state_manager.get_num_free() == 0:
                    continue
            seq.set_step(rec.num_history_ids)
            if rec.draft_tokens and hasattr(seq, 'restore_bi_evict_draft_tokens'):
                seq.restore_bi_evict_draft_tokens(rec.draft_tokens)
            if rec.model_meta is not None:
                seq.model_meta = rec.model_meta
            self.block_manager.allocate(seq, prealloc_size)
            dst_blocks = tuple(int(b) for b in self.block_manager.get_block_table(seq)[:rec.num_blocks])
            if len(dst_blocks) < rec.num_blocks:
                self.block_manager.free(seq)
                seq.set_step(0)
                continue
            dst_state = -1
            dst_state_unit_ids: tuple[int, ...] = ()
            if rec.has_state:
                self.state_manager.allocate(seq)
                if isinstance(self.state_manager, SSMStateManager):
                    bank = self.state_manager.bank_for(seq)
                    if not self.state_manager.promote_to_decode(bank):
                        self.state_manager.free(seq)
                        self.block_manager.free(seq)
                        seq.set_step(0)
                        continue
                    dst_state = int(bank.auxiliary_id)
                    dst_state_unit_ids = tuple(int(u) for u in bank.unit_ids)
                else:
                    dst_state = int(seq.logical_state)
            self._bi_evicted_seqs.pop(seq_id)
            self._bi_restoring_bytes += rec.reserved_bytes
            self._pending_bi_evict_in.append(BIEvictInOp(
                seq_id=seq_id,
                dst_block_ids=dst_blocks,
                dst_state_slot=dst_state,
                dst_state_unit_ids=dst_state_unit_ids,
            ))
            seq.state.activate()
            restored.append(seq)
        return restored

    def take_bi_evict_ops(self) -> BIEvictStepOps | None:
        """Drain pending BI eviction snapshot ops for the upcoming worker
        step."""
        if not (self._pending_bi_evict_out or self._pending_bi_evict_in or self._pending_bi_evict_discard):
            return None
        ops = BIEvictStepOps(
            evict_out=tuple(self._pending_bi_evict_out),
            evict_in=tuple(self._pending_bi_evict_in),
            discard=tuple(self._pending_bi_evict_discard),
        )
        # Workers capture before restoring in each packet. Only the next
        # packet may spend reservations returned by this packet's restores.
        if self._bi_restoring_bytes:
            self._bi_reserved_bytes -= self._bi_restoring_bytes
            self._bi_restoring_bytes = 0
            self._bi_limit_warned = False
        self._pending_bi_evict_out.clear()
        self._pending_bi_evict_in.clear()
        self._pending_bi_evict_discard.clear()
        return ops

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
                 token_budget: int | None = None):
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
        self.bi_snapshot_blocked = False
        running = self._prefill_scheduler.schedule(
            waiting=self.waiting,
            stopped=self.hanging,
            num_ready=self.num_ready(),
            num_running=self.num_running(),
            turn_policy=turn_policy,
            prealloc_size=prealloc_size,
            token_budget=token_budget,
        )
        return SchedulerOutput(
            running=running,
            swap_in_map={},
            swap_out_map={},
            copy_map={},
        )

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

            if eviction_helper.try_make_capacity_for(
                seq,
                self.hanging + self.waiting,
                prealloc_size,
            ):
                self.block_manager.allocate(seq, prealloc_size)
                self.block_trie.allocate(seq)
                continue

            if self.cache_config.role == EngineRole.Decode:
                logger.warning('Decode KV growth failed, returning session %s to prefill '
                               '(allocated_blocks=%d, free_blocks=%d, prealloc_tokens=%d).',
                               seq.session_id, seq.num_blocks, self.block_manager.get_num_free_gpu_blocks(),
                               prealloc_size)
            self.preempt_seqs((seq, ))
            valid_mask[idx] = False
        return valid_mask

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
            self._discard_bi_evicted_seq(seq.seq_id)
            if connector is not None:
                connector.cancel_lookup(seq.seq_id)
            # An active load may still write GPU memory. Defer the state change
            # until all ranks terminate instead of making its blocks evictable.
            if self.pd_coordinator.defer_end(seq, stop=True):
                continue
            if self.kv_load_coordinator.defer_stop_if_loading(seq):
                continue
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
            self._discard_bi_evicted_seq(seq.seq_id)
            if connector is not None:
                connector.cancel_lookup(seq.seq_id)
            # Session removal also frees sequence blocks, so it must be deferred
            # while a worker may still address an in-flight load destination.
            if self.pd_coordinator.defer_end(seq):
                continue
            if self.kv_load_coordinator.defer_end_if_loading(seq):
                continue
            # stop session so it won't get scheduled again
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
            if seq.prefill_trace is not None:
                seq.prefill_trace.preempt()
            if seq.status == MessageStatus.RUNNING:
                seq.state.deactivate()
            # A prefill retry can roll back retained blocks before another
            # request reclaims them through the eviction helper.
            if self.block_trie.enabled or self.kv_connector is not None:
                seq.prefix_cache.suppress_match_stats = True
            self.kv_load_coordinator.release_tracking(seq)
            seq.state.evict()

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

    def _get_request_cache_usage(self, total_blocks: int):
        """Return GPU KV blocks referenced by requests, counted once."""
        if total_blocks == 0:
            return 0.0

        num_logical_blocks = total_blocks + self.block_manager.num_cpu_blocks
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
        num_request_gpu_blocks = self.block_manager.allocator.count_gpu_blocks(logical_block_ids)
        return float(num_request_gpu_blocks) / total_blocks

    @property
    def schedule_metrics(self):
        total_blocks = self.block_manager.num_gpu_blocks
        free_blocks = self.block_manager.get_num_free_gpu_blocks()
        cache_usage = 1.0 - free_blocks / total_blocks if total_blocks else 0.0
        if _envs.enable_request_cache_usage_metric:
            cache_usage = self._get_request_cache_usage(total_blocks)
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
        return ScheduleMetrics(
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
