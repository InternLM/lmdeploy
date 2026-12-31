# Copyright (c) OpenMMLab. All rights reserved.
"""Prefill ordering and prefix-cache admission.

Each candidate is checked against long-context and token-budget policy before acquiring KV or runtime-state resources.
Local trie matches remain tentative until those resources are available; rejected attempts restore the sequence's exact
pre-match state. External loads use a later rollback boundary once a worker may have written block-aligned destinations.
"""

import enum
import time
from collections import Counter
from collections.abc import Reversible
from copy import copy
from dataclasses import dataclass
from heapq import nsmallest
from typing import TYPE_CHECKING, Any

from torch.profiler import record_function

from lmdeploy.messages import EventType
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.long_context import (
    get_last_prefill_save_step,
    get_long_context_chunk_limit,
    mixed_chunk_budget,
    mixed_prefill_eligible,
    plan_long_context_chunk,
    refresh_store_checkpoint_split,
)
from lmdeploy.utils import get_logger

from ..config import CacheConfig, SchedulerConfig
from ..messages import SchedulerSequence
from .block_trie import BlockTrie
from .kv_load_coordinator import KVLoadAdmission, KVLoadCoordinator
from .state_manager import StateManager

if TYPE_CHECKING:
    from .block_manager.base_block_manager import BaseBlockManager
    from .eviction_helper.recompute_eviction_helper import RecomputeEvictionHelper

logger = get_logger('lmdeploy')

SeqList = list[SchedulerSequence]


@dataclass(frozen=True)
class _PrefillReorderInfo:
    """Immutable pre-admission metadata used only for waiting-list ordering."""

    prefill_token_count: int
    is_nonfinal_long_prefill: bool
    estimated_long_chunks: int


class _PrefillTurnPolicy(enum.Enum):
    """Complete internal policy derived from the public long-prefill flags."""

    STANDARD = (True, False)
    SHORT_ONLY = (False, False)
    LONG_FIRST = (True, True)
    # Preserve the fourth public flag combination: try a long-looking request
    # first, but admit it only if prefix matching makes this its final prefill.
    LONG_FIRST_IF_FINAL = (False, True)

    def __init__(self, allows_nonfinal_long_prefill: bool,
                 prefers_long_prefill: bool):
        self.allows_nonfinal_long_prefill = allows_nonfinal_long_prefill
        self.prefers_long_prefill = prefers_long_prefill

    @classmethod
    def from_flags(cls, allow_long_prefill: bool, prefer_long_prefill: bool):
        """Normalize the stable public flag pair at the scheduler boundary."""
        return cls((allow_long_prefill, prefer_long_prefill))


class _PrefillReorderer:
    """Order waiting prefills without applying scheduler side effects."""

    def __init__(self, prefill_scheduler: '_PrefillScheduler', token_budget: int | None = None):
        self.prefill_scheduler = prefill_scheduler
        self.token_budget = token_budget
        self._info_cache: dict[int, _PrefillReorderInfo] = {}

    def reorder(self,
                waiting: SeqList,
                turn_policy: _PrefillTurnPolicy):
        """Return waiting requests in the order the prefill loop should try."""
        waiting = sorted(waiting, key=lambda seq: seq.arrive_time)
        # A completed load already owns destination blocks and a soft prefill
        # reservation. Admit it first to shorten that ownership window.
        remote_ready = [
            seq for seq in waiting
            if self.prefill_scheduler.load_coordinator.is_remote_ready(seq)
        ]
        waiting = [
            seq for seq in waiting
            if not self.prefill_scheduler.load_coordinator.is_remote_ready(seq)
        ]
        if turn_policy.prefers_long_prefill:
            # Long-work turns choose one long waiter first. The size policy only
            # reorders this long lane; it is not global shortest-prefill-first
            # admission.
            long_turn_order = self._reorder_for_long_turn(waiting)
            if long_turn_order is not None:
                return remote_ready + self._warn_if_not_permutation(waiting, long_turn_order)

        if turn_policy.allows_nonfinal_long_prefill:
            return remote_ready + self._warn_if_not_permutation(waiting, waiting)

        reordered = self._reorder_for_short_turn(waiting)
        return remote_ready + self._warn_if_not_permutation(waiting, reordered)

    def _warn_if_not_permutation(self, original: SeqList, reordered: SeqList):
        """Warn if reorder drops, duplicates, or substitutes waiting
        sequences."""
        original_ids = [id(seq) for seq in original]
        reordered_ids = [id(seq) for seq in reordered]
        if len(original_ids) == len(reordered_ids) and Counter(original_ids) == Counter(reordered_ids):
            return reordered

        logger.warning('Unexpected prefill reorder result: original_len=%s reordered_len=%s '
                       'original_sample=%s reordered_sample=%s',
                       len(original), len(reordered), self._seq_id_sample(original), self._seq_id_sample(reordered))
        return reordered

    @staticmethod
    def _seq_id_sample(seqs: SeqList):
        return [(seq.session_id, seq.seq_id) for seq in seqs[:5]]

    def _get_reorder_info(self, seq: SchedulerSequence):
        """Return reorder-only info before prefix-cache side effects.

        Prefix-cache match/rollback mutates the remaining prompt. Keep this cache confined to waiting-list ordering and
        recompute fresh values in the admission path.
        """
        seq_key = id(seq)
        info = self._info_cache.get(seq_key)
        if info is not None:
            return info

        prefill = self.prefill_scheduler
        chunk_limit = prefill._long_context_chunk_limit(seq, self.token_budget)
        kv_token_limit = prefill._waiting_kv_token_limit(seq, self.token_budget)
        if kv_token_limit is None:
            info = _PrefillReorderInfo(prefill_token_count=seq.num_token_ids,
                                       is_nonfinal_long_prefill=False,
                                       estimated_long_chunks=1)
        else:
            info = _PrefillReorderInfo(
                prefill_token_count=max(0, kv_token_limit - seq.num_history_ids),
                is_nonfinal_long_prefill=True,
                estimated_long_chunks=self._estimate_long_chunks(seq, chunk_limit, kv_token_limit),
            )
        self._info_cache[seq_key] = info
        return info

    def _estimate_long_chunks(self, seq: SchedulerSequence, chunk_limit: int, first_chunk_end: int):
        """Estimate chunk count without walking the remaining text chunks.

        Legacy continuation accounts for save alignment. Direct compact exports use the normal token-budget estimate;
        unsupported internal offsets or future multimodal spans can add cuts. This is an ordering estimate, never an
        allocation or execution plan.
        """
        chunk_limit = max(1, chunk_limit)
        end = seq.num_history_ids + seq.num_token_ids
        remaining = end - first_chunk_end
        ordinary_chunks = 1 + (remaining + chunk_limit - 1) // chunk_limit
        if seq._seq_meta.compact_prefill_checkpoint_stride or seq._seq_meta.internal_prefill_checkpoint_stride:
            return ordinary_chunks
        if seq._seq_meta.prefill_save_last_only:
            save_step = get_last_prefill_save_step(seq)
            if save_step is None or save_step <= first_chunk_end:
                return ordinary_chunks
            before_save = (save_step - first_chunk_end + chunk_limit - 1) // chunk_limit
            after_save = (end - save_step + chunk_limit - 1) // chunk_limit
            return 1 + before_save + after_save
        alignment = seq._seq_meta.prefill_save_alignment
        if not alignment or len(seq.history_embeddings) > 0:
            return ordinary_chunks

        if chunk_limit >= alignment:
            # A forward can skip alignment points. After the next aligned end,
            # full chunks advance by the largest alignment multiple that fits.
            aligned_end = (end - int(seq._seq_meta.enable_prefix_caching)) // alignment * alignment
            next_end = min(aligned_end, first_chunk_end + chunk_limit) // alignment * alignment
            if next_end <= first_chunk_end:
                return 2  # Only the unaligned final tail remains.
            aligned_chunk_size = chunk_limit // alignment * alignment
            full_chunks = (aligned_end - next_end + aligned_chunk_size - 1) // aligned_chunk_size
            return 2 + full_chunks + int(aligned_end < end)

        # A forward cannot skip an alignment point. Count the partial first
        # interval, complete intervals, and the final tail separately.
        next_end = (first_chunk_end // alignment + 1) * alignment
        if next_end >= end:
            return ordinary_chunks
        intervals, tail = divmod(end - next_end, alignment)
        first_interval_chunks = (next_end - first_chunk_end + chunk_limit - 1) // chunk_limit
        chunks_per_interval = (alignment + chunk_limit - 1) // chunk_limit
        tail_chunks = (tail + chunk_limit - 1) // chunk_limit
        return 1 + first_interval_chunks + intervals * chunks_per_interval + tail_chunks

    def _long_priority_key(self, seq: SchedulerSequence, now: float):
        """Prefer smaller long prompts, with age credit to avoid starvation."""
        prefill = self.prefill_scheduler
        info = self._get_reorder_info(seq)
        wait_age = max(0.0, now - seq.arrive_time)
        age_credit = int(wait_age // prefill._long_prefill_aging_seconds_per_chunk)
        age_adjusted_chunks = info.estimated_long_chunks - age_credit
        return age_adjusted_chunks, info.estimated_long_chunks, seq.arrive_time

    def _split_by_prefill_kind(self, waiting: SeqList):
        """Split waiting requests into normal/final and non-final long
        prefill."""
        normal_waiting: SeqList = []
        long_waiting: SeqList = []
        for seq in waiting:
            if self._get_reorder_info(seq).is_nonfinal_long_prefill:
                long_waiting.append(seq)
            else:
                normal_waiting.append(seq)
        return normal_waiting, long_waiting

    def _sort_normal_prefills(self, waiting: SeqList):
        return sorted(waiting,
                      key=lambda seq: (self._get_reorder_info(seq).prefill_token_count, seq.arrive_time))

    def _sort_long_prefills(self, waiting: SeqList):
        prefill = self.prefill_scheduler
        if prefill._long_prefill_policy != 'size':
            return waiting
        now = time.perf_counter()
        return sorted(waiting, key=lambda seq: self._long_priority_key(seq, now))

    def _reorder_for_long_turn(self, waiting: SeqList):
        """Choose one long waiter, then fill the turn with normal prefills."""
        normal_waiting, long_waiting = self._split_by_prefill_kind(waiting)
        if len(long_waiting) == 0:
            return None

        long_waiting = self._sort_long_prefills(long_waiting)
        normal_waiting = self._sort_normal_prefills(normal_waiting)
        return [long_waiting[0]] + normal_waiting + long_waiting[1:]

    def _reorder_for_short_turn(self, waiting: SeqList):
        """Prioritize normal/final prefills while preserving long waiters."""
        normal_waiting, long_waiting = self._split_by_prefill_kind(waiting)
        return self._sort_normal_prefills(normal_waiting) + long_waiting


class _PrefillAdmissionAction(enum.Enum):
    ADMIT = enum.auto()
    SKIP = enum.auto()
    STOP = enum.auto()
    LOAD_STARTED = enum.auto()


@dataclass(frozen=True)
class _PrefillAdmissionResult:
    """Outcome from trying to admit one waiting prefill request."""

    action: _PrefillAdmissionAction
    prefill_token_count: int = 0

    @classmethod
    def admit(cls, prefill_token_count: int):
        return cls(action=_PrefillAdmissionAction.ADMIT,
                   prefill_token_count=prefill_token_count)

    @classmethod
    def skip(cls):
        return cls(action=_PrefillAdmissionAction.SKIP)

    @classmethod
    def stop(cls):
        return cls(action=_PrefillAdmissionAction.STOP)

    @classmethod
    def load_started(cls):
        return cls(action=_PrefillAdmissionAction.LOAD_STARTED)


@dataclass(frozen=True, slots=True)
class _PrefixMatchStateSnapshot:
    """Committed state restored when a tentative local match is rejected.

    Failures after worker writes are handled separately by the load coordinator.
    """

    # Committed sequence progress and block ownership before tentative match.
    num_history_ids: int
    num_blocks: int
    # Prefix-cache cursor, public hit accounting, and temporary overlap state.
    trie_cursor: Any
    match_start_step: int
    cached_tokens: int
    # Request-local allocation limit that a multi-turn attempt may carry.
    kv_token_limit: int | None
    # Temporary recompute-overlap identities created by local trie matching.
    fresh_block_range: range | None
    trie_block_map: dict[int, int]
    # Model state that must remain aligned with the committed history step.
    model_meta: Any

    @classmethod
    def capture(cls, seq: SchedulerSequence):
        overlap = seq.prefix_cache.recompute_overlap
        return cls(
            num_history_ids=int(seq.num_history_ids),
            num_blocks=int(seq.num_blocks),
            trie_cursor=seq.prefix_cache.trie_cursor,
            match_start_step=int(seq.prefix_cache.match_start_step),
            cached_tokens=int(seq.cached_tokens),
            kv_token_limit=seq.kv_token_limit,
            fresh_block_range=overlap.fresh_block_range,
            trie_block_map=dict(overlap.trie_block_map),
            model_meta=seq.model_meta,
        )


class _PrefixMatchPhase(enum.Enum):
    """Lifecycle of one request-local tentative prefix transaction."""

    IDLE = enum.auto()
    TRACKING = enum.auto()
    MATCHED = enum.auto()


class _TentativePrefixMatch:
    """Manage one request's tentative ``BlockTrie.match`` side effects."""

    __slots__ = (
        'seq',
        'block_trie',
        'block_manager',
        'is_ssm',
        '_preserve_existing_state',
        '_stats_snapshot',
        '_swa_snapshot',
        '_state_snapshot',
        '_phase',
    )

    def __init__(self,
                 seq: SchedulerSequence,
                 block_trie: BlockTrie,
                 block_manager,
                 *,
                 is_ssm: bool,
                 preserve_existing_state: bool):
        self.seq = seq
        self.block_trie = block_trie
        self.block_manager = block_manager
        self.is_ssm = is_ssm
        self._preserve_existing_state = preserve_existing_state
        self._stats_snapshot = None
        self._swa_snapshot = None
        self._state_snapshot: _PrefixMatchStateSnapshot | None = None
        self._phase = _PrefixMatchPhase.IDLE

    @property
    def is_matched(self) -> bool:
        return self._phase is _PrefixMatchPhase.MATCHED

    def begin(self) -> None:
        """Start the transaction before gates can mutate exact external state.

        Ordinary admission starts lazily from ``match``. External admission
        starts before gates so rollback can restore existing request state even
        when a private partial block prevents another trie match.
        """
        if self._phase is not _PrefixMatchPhase.IDLE or not self.block_trie.enabled:
            return
        self._stats_snapshot = self.block_trie.stats.snapshot()
        hot = getattr(self.block_trie, 'hot_swa', None)
        if hot is not None:
            index = hot.index
            pc = self.seq.prefix_cache
            self._swa_snapshot = (pc.swa_kv_floor, pc.swa_write_floor, pc.swa_decoder_start,
                                  index.hot_swa_hits, index.hot_swa_misses, index.encoder_bounded_replays)
        if self._preserve_existing_state:
            self._state_snapshot = _PrefixMatchStateSnapshot.capture(self.seq)
        self._phase = _PrefixMatchPhase.TRACKING

    def match(self, *, pd_boundary: int | None = None) -> None:
        """Apply one tentative match after capturing its rollback boundary."""
        assert not self.is_matched
        self.begin()
        assert self._phase is _PrefixMatchPhase.TRACKING
        if pd_boundary is None:
            self.block_trie.match(self.seq)
        else:
            self.block_trie.match_pd_prefix(self.seq, pd_boundary)
        self._phase = _PrefixMatchPhase.MATCHED

    def pin_restore(self) -> bool:
        """Pin an SSM restore selected by this tentative match."""
        restore = self.seq.prefix_cache.restore
        if not self.is_ssm or not restore.is_selected:
            return True
        return self.block_trie.state_checkpoints.pin_restore(self.seq)

    def commit(self) -> None:
        """Accept the match and discard request-local rollback state."""
        self._clear()

    def rollback(self, reason: str) -> None:
        """Undo the tentative prefix-cache transaction."""
        if self._phase is _PrefixMatchPhase.IDLE:
            return

        seq = self.seq
        logger.debug('Rollback tentative prefix-cache match: session_id=%s seq_id=%s reason=%s '
                     'num_history_ids=%s restore_state=%s', seq.session_id, seq.seq_id, reason, seq.num_history_ids,
                     seq.prefix_cache.restore.slot)
        hot = getattr(self.block_trie, 'hot_swa', None)
        if hot is not None:
            hot.release_restore(seq)
            index = hot.index
            pc = seq.prefix_cache
            (pc.swa_kv_floor, pc.swa_write_floor, pc.swa_decoder_start, index.hot_swa_hits,
             index.hot_swa_misses, index.encoder_bounded_replays) = self._swa_snapshot
        self.block_trie.stats.restore(self._stats_snapshot)
        snapshot = self._state_snapshot
        if snapshot is None:
            self._reset_to_unmatched()
        else:
            self._restore_snapshot(snapshot)
        self._clear()

    def _restore_snapshot(self, snapshot: _PrefixMatchStateSnapshot) -> None:
        seq = self.seq
        if self.is_ssm:
            # External lookup can reject a tentative SSM hit before its restore
            # is pinned. Neither the selection nor a pin belongs to the baseline.
            self.block_trie.state_checkpoints.unpin_restore(seq)
            seq.prefix_cache.restore.clear()
        if seq.num_blocks < snapshot.num_blocks:
            raise RuntimeError(
                'tentative prefix match removed sequence-owned baseline blocks')
        if seq.num_blocks > snapshot.num_blocks:
            self.block_manager.truncate(seq, snapshot.num_blocks)
        seq.set_step(snapshot.num_history_ids)
        seq.model_meta = snapshot.model_meta
        seq.kv_token_limit = snapshot.kv_token_limit
        prefix_cache = seq.prefix_cache
        prefix_cache.trie_cursor = snapshot.trie_cursor
        prefix_cache.match_start_step = snapshot.match_start_step
        overlap = prefix_cache.recompute_overlap
        overlap.fresh_block_range = snapshot.fresh_block_range
        overlap.trie_block_map.clear()
        overlap.trie_block_map.update(snapshot.trie_block_map)
        seq.cached_tokens = snapshot.cached_tokens

    def _reset_to_unmatched(self) -> None:
        seq = self.seq
        if self.is_ssm:
            self.block_trie.state_checkpoints.unpin_restore(seq)
        if seq.num_blocks > 0 or seq.logical_state >= 0:
            seq.state.release_paging_resources()
        elif seq.num_history_ids > 0:
            seq.set_step(0)
        seq.kv_token_limit = None
        prefix_cache = seq.prefix_cache
        prefix_cache.trie_cursor = None
        prefix_cache.restore.clear()
        prefix_cache.match_start_step = -1
        prefix_cache.recompute_overlap.clear_tracking()
        # Rejecting a replay attempt must not erase the original request hit.
        if not prefix_cache.suppress_match_stats:
            seq.cached_tokens = 0

    def _clear(self) -> None:
        self._stats_snapshot = None
        self._state_snapshot = None
        self._phase = _PrefixMatchPhase.IDLE


class _PrefillAdmissionAttempt:
    """Own one waiting sequence's tentative admission side effects."""

    def __init__(self,
                 prefill_scheduler: '_PrefillScheduler',
                 seq: SchedulerSequence,
                 stopped: SeqList,
                 evictable_waiting: Reversible[SchedulerSequence],
                 prealloc_size: int,
                 batch_prefill_tokens: int,
                 batch_has_prefill: bool,
                 turn_policy: _PrefillTurnPolicy,
                 token_budget: int | None = None,
                 min_prealloc_size: int | None = None):
        self.prefill_scheduler = prefill_scheduler
        self.token_budget = token_budget
        self.seq = seq
        self.stopped = stopped
        self.evictable_waiting = evictable_waiting
        self.prealloc_size = prealloc_size
        self.min_prealloc_size = min_prealloc_size
        self.batch_prefill_tokens = batch_prefill_tokens
        self.batch_has_prefill = batch_has_prefill
        self.load_coordinator = prefill_scheduler.load_coordinator
        self._load_ready = self.load_coordinator.is_remote_ready(seq)
        self.turn_policy = turn_policy
        self._effective_prealloc_size = prealloc_size
        self._prefix_match = _TentativePrefixMatch(
            seq,
            prefill_scheduler.block_trie,
            prefill_scheduler.block_manager,
            is_ssm=prefill_scheduler.is_ssm,
            preserve_existing_state=(
                self.load_coordinator.lookup_enabled and not self._load_ready),
        )
        self._resource_rollback_rejection: _PrefillAdmissionResult | None = None

    def run(self):
        """Apply policy, acquire resources, and commit one admission."""
        cache = self.prefill_scheduler.cache_config
        if getattr(cache, 'swa_alignment', 0) and not self._load_ready:
            from .block_trie.hot_swa import requires_exact
            pc = self.seq.prefix_cache
            if pc.release_interrupted_swa(self.seq):
                self.load_coordinator.release_tracking(self.seq)
            elif (cache.bounded_swa and self.seq.num_history_ids
                  and requires_exact(self.seq, cache.swa_allow_approx_in_exact)):
                self.seq.state.release_paging_resources()
            elif cache.bounded_swa and self.seq.num_history_ids and self.seq.logical_state >= 0:
                # Private partial pages can bypass trie.match on a live turn.
                pc.match_start_step = self.seq.num_history_ids
        if self.seq.replayssm_recompute_pending:
            # Accepted MTP inputs may extend beyond the retained stopped history,
            # including a folded checkpoint. Drop the entire private cache tuple.
            self.seq.state.release_paging_resources()
            self.seq.replayssm_recompute_pending = False
        if self.load_coordinator.lookup_enabled and not self._load_ready and not self.seq.pd_metadata_only:
            if self.load_coordinator.is_lookup_pending(self.seq):
                self.prefill_scheduler.last_schedule_had_pending_lookup = True
                return _PrefillAdmissionResult.skip()
            self._prefix_match.begin()

        refresh_store_checkpoint_split(self.seq, self.load_coordinator.connector)
        gate_result = self._apply_prefill_admission_gates()
        if gate_result is not None:
            return gate_result

        resource_result = self._admit_resources()
        if resource_result is not None:
            return resource_result

        # Resource admission may have rolled back a hit to release its pinned
        # state. Only the final replay boundary can authorize media-free input.
        media_result = self._defer_missing_pd_media()
        if media_result is not None:
            return media_result
        return self._allocate_and_commit()

    def _defer_missing_pd_media(self):
        """Materialize media only if replay still crosses an imported span."""
        seq = self.seq
        if not seq.pd_metadata_only:
            return None
        if all(span.end <= seq.num_history_ids for span in seq.prefix_cache.multimodal_spans):
            return None
        self._prefix_match.rollback('PD replay requires uncached media')
        seq.state.begin_multimodal_load()
        self.prefill_scheduler.multimodal_requests.append(seq)
        return _PrefillAdmissionResult.load_started()

    def _admit_resources(self):
        if self._load_ready and self.prefill_scheduler.cache_config.bounded_swa:
            # This is a published load, even without local APC. Keep its
            # blocks and any Hot SWA pin intact while waiting for a runtime slot.
            return self._admit_matched_resources()
        if self.prefill_scheduler.block_trie.enabled:
            return self._admit_prefix_cache_resources()
        media_result = self._defer_missing_pd_media()
        if media_result is not None:
            return media_result
        if self.load_coordinator.lookup_enabled and not self.seq.pd_metadata_only:
            load_result = self._try_external_load()
            if load_result is not None:
                return load_result
        if not self._prepare_and_make_capacity():
            return _PrefillAdmissionResult.stop()
        return None

    def _admit_prefix_cache_resources(self):
        """Resolve the prefix source, then admit its paging resources."""
        load_result = self._resolve_prefix_source()
        if load_result is not None:
            return load_result
        return self._admit_matched_resources()

    def _resolve_prefix_source(self):
        """Match local cache first, then try loading its remote extension."""
        if not self._prefix_match.is_matched:
            # A completed external load has already published the accepted
            # prefix. Matching again would lose its cached-token accounting.
            if not self._load_ready and not self._has_private_local_tail():
                self._prefix_match.match()

        media_result = self._defer_missing_pd_media()
        if media_result is not None:
            return media_result
        # Metadata-only replay reuses local cache only. Keep external lookup
        # behind media restoration, including its asynchronous failure path.
        if self.load_coordinator.lookup_enabled and not self.seq.pd_metadata_only:
            return self._try_external_load()
        return None

    def _admit_matched_resources(self):
        """Pin matched state, evict for KV, and reserve runtime state."""
        prefill = self.prefill_scheduler
        seq = self.seq
        had_ssm_restore = prefill.is_ssm and (seq.prefix_cache.restore.is_selected
                                              or getattr(seq.prefix_cache, 'hot_swa_restore', None) is not None)
        if not self._prefix_match.pin_restore():
            gate_rejection = self._rollback_match_after_resource_failure(
                'failed to pin SSM restore checkpoint')
            if gate_rejection is not None:
                return gate_rejection

        kv_result = self._admit_kv_resources(had_ssm_restore)
        if kv_result is not None:
            return kv_result
        return self._admit_runtime_state()

    def _admit_kv_resources(self, had_ssm_restore: bool):
        """Evict for KV, retrying once without a pinned SSM restore."""
        if self._prepare_and_make_capacity():
            return None

        if self._load_ready and self.prefill_scheduler.cache_config.bounded_swa:
            return _PrefillAdmissionResult.stop()

        reason = 'eviction failed'
        if had_ssm_restore:
            reason = 'eviction failed with pinned SSM restore'
        gate_rejection = self._rollback_match_after_resource_failure(reason)
        if gate_rejection is not None:
            return gate_rejection

        # The matched restore may pin the only checkpoint state that eviction
        # can free. Retrying after rollback preserves the unmatched fallback.
        if had_ssm_restore and self._prepare_and_make_capacity():
            return None
        return _PrefillAdmissionResult.stop()

    def _admit_runtime_state(self):
        """Admit an SSM runtime slot, retrying after match rollback."""
        prefill = self.prefill_scheduler
        seq = self.seq
        state_checkpoints = prefill.block_trie.state_checkpoints
        if (not prefill.is_ssm or prefill.state_manager.is_allocated(seq)
                or state_checkpoints.make_runtime_state_available()):
            return None

        if self._load_ready and prefill.cache_config.bounded_swa:
            seq.kv_token_limit = None
            return _PrefillAdmissionResult.stop()

        gate_rejection = self._rollback_match_after_resource_failure(
            'no runtime SSM state available')
        if gate_rejection is not None:
            return gate_rejection
        if not self._prepare_and_make_capacity():
            return _PrefillAdmissionResult.stop()
        if not state_checkpoints.make_runtime_state_available():
            seq.kv_token_limit = None
            return _PrefillAdmissionResult.stop()
        return None

    def _try_external_load(self):
        """Map connector/paging admission to prefill queue policy."""
        prefill = self.prefill_scheduler
        if self._load_ready:
            return None
        try:
            admission = self.load_coordinator.try_load(
                self.seq,
                prealloc_size=self.prealloc_size,
                evictable_seqs=self._evictable_sequences(),
                eviction_helper=prefill.eviction_helper,
            )
        except Exception:
            self._prefix_match.rollback('external load admission failed')
            raise
        if admission is KVLoadAdmission.NO_LOAD:
            return None
        if admission is KVLoadAdmission.PENDING:
            self._prefix_match.rollback('external lookup pending')
            prefill.last_schedule_had_pending_lookup = True
            return _PrefillAdmissionResult.skip()
        if admission is KVLoadAdmission.LOAD_STATE_UNAVAILABLE:
            self._prefix_match.rollback('shared load state unavailable')
            # Local work can still run on auxiliary state and release I/O pins.
            return _PrefillAdmissionResult.skip()
        if admission is KVLoadAdmission.STARTED:
            seq = self.seq
            if self._prefix_match.is_matched and not seq.prefix_cache.suppress_match_stats:
                # A remote extension overwrites the partial local FA block.
                # Like vLLM, attribute that tail to the external hit instead.
                partial_hit = min(seq.num_history_ids % seq.block_size,
                                  max(0, seq.num_history_ids - seq.prefix_cache.match_start_step))
                prefill.block_trie.stats.num_hit_tokens -= partial_hit
            self._prefix_match.commit()
            return _PrefillAdmissionResult.load_started()
        if admission is KVLoadAdmission.FULL_PREFILL_UNAVAILABLE:
            reason = 'full prefill capacity unavailable'
        else:
            assert admission is KVLoadAdmission.SOFT_BUDGET_UNAVAILABLE
            reason = 'soft prefill budget unavailable'
        # No worker has seen a destination on rejected admission, so the
        # request-local prefix transaction remains exactly reversible.
        self._prefix_match.rollback(reason)
        return _PrefillAdmissionResult.stop()

    def _evictable_sequences(self):
        """Iterate queue-owned eviction candidates in historical order."""
        yield from reversed(self.stopped)
        yield from reversed(self.evictable_waiting)

    def _try_match_prefix_for_prefill_gate(self) -> bool:
        """Tentatively match once so a request can be rechecked by a gate."""
        prefill = self.prefill_scheduler
        if self._load_ready:
            return False
        if not prefill.block_trie.enabled:
            return False
        if self._has_private_local_tail():
            return False
        self._prefix_match.match()
        return True

    def _accept_gate_enabling_match(self, rejection: _PrefillAdmissionResult) -> None:
        """Preserve a gate's outcome if resource admission loses its match."""
        assert self._prefix_match.is_matched
        self._resource_rollback_rejection = rejection

    def _rollback_match_after_resource_failure(
        self,
        reason: str,
    ) -> _PrefillAdmissionResult | None:
        """Undo the match and recover the rejection it allowed us to defer."""
        self._prefix_match.rollback(reason)
        return self._resource_rollback_rejection

    def _has_private_local_tail(self) -> bool:
        """Whether a local match would append shared blocks out of position.

        A block beyond ``history // block_size`` occupies the logical range
        that another shared match would append, misaligning table positions.
        Block-granular external load reuses the boundary block as its first
        destination.
        """
        seq = self.seq
        if seq.num_blocks > int(seq.num_history_ids) // seq.block_size:
            return True
        if not self.prefill_scheduler.is_ssm:
            return False
        # Decode can fill a private page without advancing the trie cursor.
        # A sparse hit appends from the cursor, even after preemption.
        cursor = seq.prefix_cache.trie_cursor
        cursor_step = cursor.prefix_len if cursor is not None else 0
        return cursor_step != seq.num_blocks * self.prefill_scheduler.block_trie.block_size

    def _token_budget_rejection(self):
        if self.turn_policy.allows_nonfinal_long_prefill:
            return _PrefillAdmissionResult.stop()
        return _PrefillAdmissionResult.skip()

    def _apply_prefill_admission_gates(self):
        """Apply long-prefill and token-budget admission gates."""
        result = self._apply_nonfinal_long_prefill_gate()
        if result is not None:
            return result
        return self._apply_prefill_token_budget_gate()

    def _apply_nonfinal_long_prefill_gate(self):
        """Keep non-final chunks exclusive, after resolving any prefix hit.

        Input construction only supports single-request chunks. A checkpoint cut can cost less than the token budget,
        but must not join an already selected final prefill. Matching may turn it into a final prefill; if resource
        admission later loses that match, retain this rejection.
        """
        prefill = self.prefill_scheduler
        seq = self.seq
        if ((self.turn_policy.allows_nonfinal_long_prefill and not self.batch_has_prefill)
                or prefill._prefill_kv_token_limit(seq, self.token_budget) is None):
            return None

        if not self._try_match_prefix_for_prefill_gate():
            return _PrefillAdmissionResult.skip()
        if prefill._prefill_kv_token_limit(seq, self.token_budget) is not None:
            self._prefix_match.rollback(
                'non-final chunk requires a dedicated prefill forward')
            return _PrefillAdmissionResult.skip()
        self._accept_gate_enabling_match(
            _PrefillAdmissionResult.skip())
        return None

    def _apply_prefill_token_budget_gate(self):
        """Reject a second prefill that exceeds this turn's token budget."""
        prefill = self.prefill_scheduler
        seq = self.seq
        prefill_token_count = prefill._prefill_admission_token_count(seq, self.token_budget)
        token_budget = (self.token_budget if self.token_budget is not None
                        else prefill.cache_config.max_prefill_token_num)
        if (not self.batch_has_prefill
                or self.batch_prefill_tokens + prefill_token_count
                <= token_budget):
            return None

        rejection = self._token_budget_rejection()
        if self._prefix_match.is_matched:
            self._prefix_match.rollback('still exceeds prefill token budget')
            return rejection

        if not self._try_match_prefix_for_prefill_gate():
            return rejection

        prefill_token_count = prefill._prefill_admission_token_count(seq, self.token_budget)
        if self.batch_prefill_tokens + prefill_token_count > token_budget:
            self._prefix_match.rollback('still exceeds prefill token budget')
            return rejection

        self._accept_gate_enabling_match(rejection)
        return None

    def _prepare_and_make_capacity(self):
        """Apply chunk allocation limits and reclaim prefill capacity."""
        prefill = self.prefill_scheduler
        seq = self.seq
        alloc_size = prefill._prepare_prefill_allocation(seq, self.prealloc_size, self.token_budget)
        self._effective_prealloc_size = alloc_size
        if self._try_make_capacity(alloc_size):
            return True
        # Retry in this transaction, before rolling back any prefix hit.
        # Only the work through the next decode admission needs guaranteed KV.
        if seq.kv_token_limit is None and self.min_prealloc_size is not None:
            minimum = self.min_prealloc_size if seq.sampling_param.max_new_tokens else 0
            if minimum < alloc_size and self._try_make_capacity(minimum):
                self._effective_prealloc_size = minimum
                return True
        seq.kv_token_limit = None
        return False

    def _try_make_capacity(self, alloc_size: int):
        """Reclaim stopped or skipped waiters until this sequence can run."""
        prefill = self.prefill_scheduler
        return prefill.eviction_helper.try_make_capacity_for(
            self.seq,
            self._evictable_sequences(),
            alloc_size,
        )

    def _allocate_and_commit(self):
        prefill = self.prefill_scheduler
        seq = self.seq
        # Prefix-cache matching can advance the sequence step and shrink the
        # remaining prefill tail. Charge the admitted batch with the
        # post-match/post-rollback cost, not the conservative pre-match
        # estimate used to decide whether this sequence is worth trying.
        prefill_token_count = prefill._prefill_admission_token_count(seq, self.token_budget)
        prefill.block_manager.allocate(seq, self._effective_prealloc_size)
        if prefill.block_trie.enabled:
            prefill.block_trie.allocate(seq)
        if prefill.is_ssm:
            prefill.state_manager.allocate(seq)
        if not self._load_ready and (prefill.block_trie.enabled or self.load_coordinator.connector is not None):
            self.load_coordinator.record_cache_query(seq, KVLoadCoordinator._local_kv_step(seq))
            prefill.block_trie.finalize_match(seq)
        self.load_coordinator.track_prefill(
            seq,
            prealloc_size=self.prealloc_size,
        )
        if self._load_ready:
            # Preserve the load record through the remaining prefill so its
            # reservation can be released only after model output advances the
            # sequence to the frozen completion target.
            self.load_coordinator.mark_prefill_scheduled(seq)
        self._prefix_match.commit()
        if seq.pd_metadata_only:
            logger.info('PD multimodal recompute reuses cached media: session=%s seq=%s cached_tokens=%s',
                        seq.session_id, seq.seq_id, seq.num_history_ids)
        return _PrefillAdmissionResult.admit(prefill_token_count)


class _PrefillScheduler:
    """Own prefill ordering, admission, and long-context reservation.

    Long-lived dependencies are the resource owners used by prefill. Queue
    contents and active-batch counts remain request-local inputs supplied by
    the public :class:`Scheduler` facade for each scheduling turn.
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        *,
        is_ssm: bool,
        block_manager: 'BaseBlockManager',
        block_trie: BlockTrie,
        state_manager: StateManager,
        eviction_helper: 'RecomputeEvictionHelper',
        load_coordinator: KVLoadCoordinator,
    ) -> None:
        self.scheduler_config = scheduler_config
        self.tail_floor = (0 if (getattr(cache_config, 'swa_alignment', 0) > 0
                                  and not getattr(cache_config, 'bounded_swa', False))
                           else cache_config.mixed_prefill_min_final_chunk_tokens)
        self.mixed_capacity = None
        self.chunk_alignment = cache_config.mixed_prefill_chunk_alignment
        self.cache_config = cache_config
        self.is_ssm = is_ssm
        self.block_manager = block_manager
        self.block_trie = block_trie
        self.state_manager = state_manager
        self.eviction_helper = eviction_helper
        self.load_coordinator = load_coordinator
        self.last_schedule_had_pending_lookup = False
        # Admission owns the transition; EngineLoop drains notifications once,
        # including when this turn has no runnable model inputs.
        self.multimodal_requests: SeqList = []
        self._long_prefill_policy = _envs.opt_ttft_policy
        self._long_prefill_aging_seconds_per_chunk = max(
            0.001,
            _envs.opt_ttft_aging_sec,
        )

    def _long_context_chunk_limit(self, seq: SchedulerSequence, token_budget: int | None = None):
        """Return the token budget for one long-context chunk."""
        budget = self.cache_config.max_prefill_token_num if token_budget is None else token_budget
        if self.mixed_capacity is not None:
            # Recompute after a prefix match or rollback changes the remaining suffix.
            budget = mixed_chunk_budget(seq, budget, self.tail_floor, self.chunk_alignment, self.mixed_capacity)
        return get_long_context_chunk_limit(seq, budget, self.tail_floor)

    def _next_long_context_chunk_end(
        self,
        seq: SchedulerSequence,
        max_prefill_num: int | None = None,
    ):
        """Return the exclusive absolute token end for the next chunk."""
        if max_prefill_num is None:
            max_prefill_num = self._long_context_chunk_limit(seq)
        plan = plan_long_context_chunk(
            seq,
            max_prefill_num,
            include_multimodals=False,
            min_final_chunk_tokens=self.tail_floor,
            chunk_alignment=self.chunk_alignment,
        )
        return plan.chunk_end

    def _prefill_kv_token_limit(self, seq: SchedulerSequence, token_budget: int | None = None):
        """Limit KV allocation for a non-final long-context prefill chunk."""
        max_prefill_num = self._long_context_chunk_limit(seq, token_budget)
        if seq.num_token_ids <= max_prefill_num and not seq._seq_meta.prefill_save_alignment:
            return None
        end = self._next_long_context_chunk_end(seq, max_prefill_num)
        return end if end < seq.num_history_ids + seq.num_token_ids else None

    def _prefill_admission_token_count(self, seq: SchedulerSequence, token_budget: int | None = None):
        """Return token budget cost for the next prefill or chunk."""
        kv_token_limit = self._prefill_kv_token_limit(seq, token_budget)
        if kv_token_limit is None:
            return seq.num_token_ids
        return max(0, kv_token_limit - seq.num_history_ids)

    def _prepare_prefill_allocation(
        self,
        seq: SchedulerSequence,
        prealloc_size: int,
        token_budget: int | None = None,
    ):
        """Apply chunk KV limit and return the effective prealloc size."""
        kv_token_limit = self._prefill_kv_token_limit(seq, token_budget)
        if kv_token_limit is None:
            seq.kv_token_limit = None
            return prealloc_size

        seq.kv_token_limit = kv_token_limit
        return 0

    def _waiting_kv_token_limit(self, seq: SchedulerSequence, token_budget: int | None = None):
        refresh_store_checkpoint_split(seq, self.load_coordinator.connector)
        return self._prefill_kv_token_limit(seq, token_budget)

    def has_waiting_long_prefill(self, waiting: SeqList, token_budget: int | None = None):
        """Whether a waiting request needs a non-final prefill chunk."""
        return any(
            self._waiting_kv_token_limit(seq, token_budget) is not None
            for seq in waiting
        )

    def reserve_long_context_chunk(
        self,
        seq: SchedulerSequence,
        *,
        stopped: SeqList,
        waiting: SeqList,
        chunk_size: int,
        prealloc_size: int = 0,
        is_last_chunk: bool = False,
    ):
        """Reserve KV blocks for the next chunk of a running long prefill."""
        old_kv_token_limit = seq.kv_token_limit
        if is_last_chunk:
            seq.kv_token_limit = None
        else:
            seq.kv_token_limit = seq.num_history_ids + chunk_size
            prealloc_size = 0

        evictable = stopped + waiting
        if not self.eviction_helper.try_make_capacity_for(
            seq,
            evictable,
            prealloc_size,
        ):
            seq.kv_token_limit = old_kv_token_limit
            return False

        self.block_manager.allocate(seq, prealloc_size)
        self.block_trie.allocate(seq)
        return True

    def schedule_mixed_prefill(self, waiting, stopped, token_budget, max_seqs, prealloc_size=0,
                               allow_nonfinal_long_prefill=True, min_final_chunk_tokens=0,
                               chunk_alignment=0, eligible_fn=None, token_capacity=None,
                               min_prealloc_size: int | None = None):
        """Give each candidate its own bounded turn in the existing admission
        transaction.

        A shared batch budget would trigger the legacy exclusive-chunk gate. The local view changes planning policy
        only. All resource owners are shared.
        """
        if max_seqs <= 0 or token_budget <= 0:
            return []
        planner = copy(self)
        planner.tail_floor = min_final_chunk_tokens or self.tail_floor
        planner.chunk_alignment = chunk_alignment or self.chunk_alignment
        planner.mixed_capacity = self.cache_config.max_prefill_token_num
        if token_capacity is not None:
            planner.mixed_capacity = min(planner.mixed_capacity, token_capacity)
        token_budget = min(token_budget, planner.mixed_capacity)
        policy = _PrefillTurnPolicy.from_flags(allow_nonfinal_long_prefill, False)
        # Cap expensive prefix matching and resource transactions. Queued
        # owners outside that window are still available for reclamation.
        eligible = (s for s in waiting if (eligible_fn is None or eligible_fn(s)) and mixed_prefill_eligible(s))
        candidates = nsmallest(max(64, 8 * max_seqs), eligible, key=lambda s: s.arrive_time)
        owners = {s.seq_id: s for s in waiting if (s.num_blocks or s.logical_state >= 0)
                  and (eligible_fn is None or eligible_fn(s))}
        admitted = []
        capacity_misses = 0
        for index, seq in enumerate(candidates):
            if len(admitted) >= max_seqs or token_budget <= 0:
                break
            slots = min(max_seqs - len(admitted), len(candidates) - index)
            share = max(1, token_budget // slots)
            # Finish short requests when possible rather than splitting their last few tokens.
            if seq.num_token_ids <= token_budget and seq.num_token_ids <= 2 * share:
                share = seq.num_token_ids
            if planner._prefill_admission_token_count(seq, share) > planner.mixed_capacity:
                continue
            owners.pop(seq.seq_id, None)
            attempt = _PrefillAdmissionAttempt(
                planner, seq, stopped=stopped, evictable_waiting=owners.values(),
                prealloc_size=prealloc_size, batch_prefill_tokens=0, batch_has_prefill=False,
                turn_policy=policy, token_budget=share, min_prealloc_size=min_prealloc_size)
            result = attempt.run()
            if result.action is _PrefillAdmissionAction.STOP:
                # Distinguish global exhaustion from a request that is too
                # large for the available pages. Bound failed transactions.
                capacity_misses += 1
                if capacity_misses >= 4 or (not owners and self.block_manager.get_num_free_gpu_blocks() == 0):
                    break
                if seq.num_blocks or seq.logical_state >= 0:
                    owners[seq.seq_id] = seq
                continue
            if result.action is not _PrefillAdmissionAction.ADMIT:
                if result.action is _PrefillAdmissionAction.SKIP and (seq.num_blocks or seq.logical_state >= 0):
                    owners[seq.seq_id] = seq
                continue
            seq.state.activate()
            seq.record_event(EventType.SCHEDULED)
            admitted.append(seq)
            token_budget -= result.prefill_token_count
            planner.mixed_capacity -= result.prefill_token_count
        return admitted

    @record_function('schedule_prefill')
    def schedule(
        self,
        *,
        waiting: SeqList,
        stopped: SeqList,
        num_ready: int,
        num_running: int,
        turn_policy: _PrefillTurnPolicy,
        prealloc_size: int = 0,
        token_budget: int | None = None,
        priority_seq: SchedulerSequence | None = None,
        min_prealloc_size: int | None = None,
    ):
        """Select and activate one prefill batch."""
        self.last_schedule_had_pending_lookup = False
        max_batches = self.scheduler_config.max_batches - num_ready - num_running
        running: SeqList = []
        batch_prefill_tokens = 0

        if max_batches <= 0 or not waiting:
            return running

        skipped_waiting: SeqList = []
        if priority_seq is not None:
            # Give the deferred waiter its own forward. Other waiters still
            # participate in normal eviction, but cannot take its place.
            skipped_waiting = [s for s in waiting if s is not priority_seq]
            waiting = [priority_seq]
        else:
            waiting = _PrefillReorderer(self, token_budget).reorder(waiting, turn_policy=turn_policy)
        while waiting and len(running) < max_batches:
            seq = waiting.pop(0)
            # Keep scoring-only (input logprobs or max_new_tokens <= 0) separate from
            # generation rows so host running_seqs and worker step_inputs never diverge.
            if running and (
                (seq.logprob_start_pos >= 0, seq.sampling_param.max_new_tokens <= 0)
                != (running[0].logprob_start_pos >= 0, running[0].sampling_param.max_new_tokens <= 0)
            ):
                skipped_waiting.append(seq)
                continue
            evictable_waiting = skipped_waiting + waiting
            admission = _PrefillAdmissionAttempt(
                self,
                seq,
                stopped=stopped,
                evictable_waiting=evictable_waiting,
                prealloc_size=prealloc_size,
                min_prealloc_size=min_prealloc_size,
                batch_prefill_tokens=batch_prefill_tokens,
                batch_has_prefill=bool(running),
                turn_policy=turn_policy,
                token_budget=token_budget,
            ).run()

            if admission.action is _PrefillAdmissionAction.LOAD_STARTED:
                # Remote KV or frontend media loading leaves WAITING without
                # using a model-batch slot or prefill token budget.
                continue
            if admission.action is _PrefillAdmissionAction.SKIP:
                skipped_waiting.append(seq)
                continue
            if admission.action is _PrefillAdmissionAction.STOP:
                break

            assert admission.action is _PrefillAdmissionAction.ADMIT
            seq.state.activate()
            running.append(seq)
            batch_prefill_tokens += admission.prefill_token_count
            seq.record_event(EventType.SCHEDULED)

            if seq.kv_token_limit is not None:
                break

        return running
