# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..block_pool.contracts import FAMILY_KV_PAGE
from ..block_trie.compact_checkpoint import SSMStateCheckpointLifecycle
from ...messages import SchedulerSequence

if TYPE_CHECKING:
    from ..block_manager import BaseBlockManager
    from ..block_pool.pool import BlockPool
    from ..block_trie import BlockTrie
    from ..kv_load_coordinator import KVLoadCoordinator
    from ..state_manager import StateManager


class RecomputeEvictionHelper:
    """Reclaim paging resources so a sequence can be recomputed."""

    def __init__(
        self,
        *,
        block_manager: BaseBlockManager,
        block_trie: BlockTrie,
        state_manager: StateManager,
        load_coordinator: KVLoadCoordinator,
        is_ssm: bool,
    ) -> None:
        self.block_manager = block_manager
        self.block_trie = block_trie
        self.state_manager = state_manager
        self.load_coordinator = load_coordinator
        self._is_ssm = is_ssm

    def try_make_capacity_for(
        self,
        seq: SchedulerSequence,
        evictable_seqs: Iterable[SchedulerSequence],
        prealloc_size: int,
    ) -> bool:
        """Try to reclaim enough paging capacity for one sequence."""
        if self._is_ssm:
            return self._try_make_ssm_capacity(
                seq,
                evictable_seqs,
                prealloc_size,
            )

        block_manager = self.block_manager
        num_required_blocks = block_manager.num_required_blocks(
            seq,
            prealloc_size,
        )
        if block_manager.get_num_free_gpu_blocks() >= num_required_blocks:
            return True

        for evict_seq in evictable_seqs:
            if not self._reclaim_candidate(evict_seq):
                continue
            if self._try_make_block_capacity(num_required_blocks):
                return True

        return self._try_make_block_capacity(num_required_blocks)

    def _try_make_ssm_capacity(
        self,
        seq: SchedulerSequence,
        evictable_seqs: Iterable[SchedulerSequence],
        prealloc_size: int,
    ) -> bool:
        """Try to make both KV-block and runtime-state capacity available."""
        if self._unified_pool() is not None:
            return self._try_make_ssm_capacity_unified(seq, evictable_seqs, prealloc_size)
        block_manager = self.block_manager
        state_manager = self.state_manager
        state_checkpoints = self.block_trie.state_checkpoints
        num_required_blocks = block_manager.num_required_blocks(
            seq,
            prealloc_size,
        )

        # A running long prefill can reuse its already allocated state.
        has_runtime_state = state_manager.is_allocated(seq)
        has_free_state = (
            has_runtime_state
            or state_checkpoints.make_runtime_state_available()
        )
        if (has_free_state
                and block_manager.get_num_free_gpu_blocks()
                >= num_required_blocks):
            return True

        for evict_seq in evictable_seqs:
            if not self._reclaim_candidate(evict_seq):
                continue
            has_free_state = (
                has_runtime_state
                or state_checkpoints.make_runtime_state_available()
            )
            if self._try_make_block_capacity(num_required_blocks):
                return has_free_state

        if not has_free_state:
            return False
        return self._try_make_block_capacity(num_required_blocks)

    # ------------------------------------------------------------------
    # Unified-mode bidirectional convergence (DESIGN §3.6, PR-C1b-ii)
    # ------------------------------------------------------------------
    def _unified_pool(self) -> 'BlockPool | None':
        """The pool when unified mode drives this helper, else ``None``."""
        pool = getattr(self.block_manager, 'block_pool', None)
        if pool is None or not pool.geometry.unified:
            return None
        if not hasattr(self.state_manager, 'runtime_bank_demands'):
            return None
        return pool

    def _joint_demands(self, num_required_blocks: int, has_runtime_state: bool) -> dict[str, int]:
        """Simultaneous family demands of admitting ``seq`` right now."""
        demands: dict[str, int] = {}
        if num_required_blocks > 0:
            demands[FAMILY_KV_PAGE] = num_required_blocks
        if not has_runtime_state:
            demands.update(self.state_manager.runtime_bank_demands())
        return demands

    def _is_joint_ready(self, num_required_blocks: int, has_runtime_state: bool) -> bool:
        """Whether KV pages and the runtime bank fit simultaneously."""
        state_manager = self.state_manager
        if not (has_runtime_state or state_manager.get_num_free_runtime_slots() > 0):
            return False
        pool = self._unified_pool()
        if pool is None:
            return False
        if not pool.can_reserve_joint(self._joint_demands(num_required_blocks, has_runtime_state)):
            return False
        if not has_runtime_state:
            return state_manager.allocator.get_num_free() >= state_manager.capacity.bank_width
        return True

    def _converge_cache(self, num_required_blocks: int, has_runtime_state: bool) -> bool:
        """Single eviction loop with same-segment rechecks (DESIGN §3.6).

        Deterministic step priority: frozen-tail checkpoints first (they
        free a KV page immediately), then LRU KV trie leaves, then
        non-frozen state checkpoints (they unlock a whole state block for
        KV repurposing); the state direction evicts LRU checkpoints and
        finally KV leaves until a repurposable block appears.
        """
        pool = self._unified_pool()
        state_manager = self.state_manager
        state_checkpoints = self.block_trie.state_checkpoints
        kv_lifecycle = self.block_trie._kv_lifecycle
        is_compact = isinstance(state_checkpoints, SSMStateCheckpointLifecycle)
        while True:
            if self._is_joint_ready(num_required_blocks, has_runtime_state):
                return True
            demands = self._joint_demands(num_required_blocks, has_runtime_state)
            need_kv = (num_required_blocks > 0
                       and not pool.can_reserve_joint({FAMILY_KV_PAGE: num_required_blocks}))
            need_state = (not has_runtime_state) and (not state_manager.can_reserve_runtime_bank())
            need_joint_block = ((not need_kv) and (not need_state)
                                and (not pool.can_reserve_joint(demands)))
            freed = 0
            if need_kv or need_joint_block:
                freed = state_checkpoints.evict_frozen_checkpoints(1)
                if not freed:
                    freed = kv_lifecycle.evict(1)
                if not freed and is_compact:
                    freed = state_checkpoints.evict_non_frozen_checkpoints(1)
            elif need_state:
                freed = state_checkpoints.evict(1)
                if not freed:
                    # State needs a repurposable block even though KV pages
                    # cover the current KV demand: free KV trie leaves one by
                    # one until the whole bank fits. A bank spans one block
                    # per family, so one empty block is not enough — stop
                    # only when the pool can place it.
                    while not self._is_joint_ready(num_required_blocks, has_runtime_state):
                        if pool.can_reserve_joint(state_manager.runtime_bank_demands()):
                            break
                        step = kv_lifecycle.evict(1)
                        if not step:
                            break
                        freed += step
            if not freed:
                break  # eviction candidates exhausted
        return self._is_joint_ready(num_required_blocks, has_runtime_state)

    def _try_make_ssm_capacity_unified(
        self,
        seq: SchedulerSequence,
        evictable_seqs: Iterable[SchedulerSequence],
        prealloc_size: int,
    ) -> bool:
        """Reclaim until KV demand and one runtime bank hold jointly."""
        num_required_blocks = self.block_manager.num_required_blocks(seq, prealloc_size)
        has_runtime_state = self.state_manager.is_allocated(seq)
        if self._converge_cache(num_required_blocks, has_runtime_state):
            return True
        for evict_seq in evictable_seqs:
            if not self._reclaim_candidate(evict_seq):
                continue
            if self._converge_cache(num_required_blocks, has_runtime_state):
                return True
        return self._is_joint_ready(num_required_blocks, has_runtime_state)

    def _reclaim_candidate(self, seq: SchedulerSequence) -> bool:
        """Release one eligible candidate's paging ownership."""
        # Completed remote KV is already transferred and awaits consumption.
        if self.load_coordinator.is_remote_ready(seq):
            return False
        if (seq.num_blocks == 0
                and (not self._is_ssm or seq.logical_state < 0)):
            return False

        if self.block_trie.enabled or self.load_coordinator.connector is not None:
            seq.prefix_cache.suppress_match_stats = True
        # Keep soft admission accounting aligned with released resources.
        self.load_coordinator.release_tracking(seq)
        seq.state.release_paging_resources()
        if seq.prefill_trace is not None:
            seq.prefill_trace.preempt()
        return True

    def _try_make_block_capacity(self, num_required_blocks: int) -> bool:
        """Evict cached trie blocks until the required capacity is free."""
        block_manager = self.block_manager
        num_missing_blocks = (
            num_required_blocks - block_manager.get_num_free_gpu_blocks()
        )
        if num_missing_blocks > 0:
            self.block_trie.evict(num_missing_blocks)
        return (
            num_required_blocks <= block_manager.get_num_free_gpu_blocks()
        )
