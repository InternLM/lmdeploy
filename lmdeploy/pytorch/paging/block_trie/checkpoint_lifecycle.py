# Copyright (c) OpenMMLab. All rights reserved.
"""Ownership lifecycle for node-backed SSM cache checkpoints.

The lifecycle owns state-slot reservation, optional frozen partial KV blocks,
publication, async-copy pins, and checkpoint-only eviction. It deliberately
does not own trie topology or normal trie KV blocks. :class:`BlockTrie`
supplies the exact-identity snapshot operation used during publication,
while ``KVBlockLifecycle`` consults this owner before evicting a
checkpoint-bearing KV leaf.
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lmdeploy.pytorch.long_context import get_last_prefill_save_step
from lmdeploy.pytorch.messages import SchedulerSequence
from lmdeploy.utils import get_logger

from .checkpoint import StateCheckpointIndex, checkpoint_anchor_step
from .node import Node, NodeStateCheckpoint

if TYPE_CHECKING:
    from ..block_manager.base_block_manager import LogicalAllocator
    from ..state_manager import StateManager
    from .checkpoint import StateCheckpointKey, StateCheckpointMatchData

logger = get_logger('lmdeploy')


@dataclass(frozen=True)
class CheckpointCopyPlan:
    """Logical state and KV copies owned by one checkpoint batch."""

    state_pairs: tuple[tuple[int, int], ...] = ()
    kv_block_pairs: tuple[tuple[int, int], ...] = ()


class StateCheckpointLifecycle:
    """Manage node-owned state and optional frozen partial-KV checkpoints.

    Trie nodes remain the source of truth: a node with checkpoint ownership
    holds a lazily allocated :class:`NodeStateCheckpoint`. This component
    coordinates that record with ``StateManager``, ``LogicalAllocator``, and
    ``StateCheckpointIndex``. Nodes own their monotonic attachment invariant;
    the injected snapshot operation keeps exact-identity policy in
    ``BlockTrie`` without giving the lifecycle a back-reference to the whole
    trie.
    """

    def __init__(self,
                 *,
                 prefix_cache_enabled: bool,
                 state_checkpoints_enabled: bool,
                 block_size: int,
                 allocator: LogicalAllocator,
                 state_manager: StateManager | None,
                 index: StateCheckpointIndex,
                 snapshot_match_data: Callable[[Node, SchedulerSequence], StateCheckpointMatchData]):
        self._prefix_cache_enabled = prefix_cache_enabled
        self._state_checkpoints_enabled = state_checkpoints_enabled
        self._block_size = block_size
        self._allocator = allocator
        self._state_manager = state_manager
        self._index = index
        self._snapshot_match_data = snapshot_match_data
        # Cumulative frozen partial-KV blocks released by evicting a
        # checkpoint. Only the shared eviction loop counts them, so discarding a
        # reservation, replacing a checkpoint, or clearing the trie does not.
        self.num_frozen_blocks_evicted = 0

    def prepare_restore_batch(self, seqs: list[SchedulerSequence]) -> CheckpointCopyPlan:
        """Pin selected restores and expose their logical copy pairs."""
        self.pin_restores(seqs)
        state_pairs = []
        kv_block_pairs = []
        for seq in seqs:
            restore = seq.prefix_cache.restore
            if not restore.is_selected:
                continue
            if not restore.pinned:
                raise RuntimeError('Failed to acquire SSM prefix-cache restore checkpoint.')

            state_pairs.append((int(restore.slot), int(seq.logical_state)))
            checkpoint = restore.node.state_checkpoint
            if checkpoint.frozen_block_id < 0:
                continue
            dst_block_idx = checkpoint.step // self._block_size
            if dst_block_idx >= len(seq.logical_blocks):
                raise RuntimeError('SSM prefix-cache restore destination block is missing.')
            kv_block_pairs.append((
                int(checkpoint.frozen_block_id),
                int(seq.logical_blocks[dst_block_idx]),
            ))
        return CheckpointCopyPlan(
            state_pairs=tuple(state_pairs),
            kv_block_pairs=tuple(kv_block_pairs),
        )

    def reserve_prefill_save_batch(
        self,
        seqs: list[SchedulerSequence],
        steps: tuple[int, ...] | None = None,
        *,
        extra_slots=(),
    ) -> CheckpointCopyPlan:
        """Reserve prefill checkpoints and expose their logical copy pairs."""
        if steps is not None and len(steps) != len(seqs):
            raise ValueError('steps must have one entry per prefill sequence.')
        if steps is None:
            state_offsets = [self.reserve_save(seq) for seq in seqs]
        else:
            state_offsets = [self.reserve_save(seq, step=step, extra=seq.logical_state in extra_slots)
                             for seq, step in zip(seqs, steps)]

        state_pairs = []
        kv_block_pairs = []
        for seq, state_idx in zip(seqs, state_offsets):
            if state_idx < 0:
                continue
            state_pairs.append((int(seq.logical_state), int(state_idx)))
            pending_save = seq.prefix_cache.pending_save
            checkpoint = pending_save.node.state_checkpoint
            if checkpoint.frozen_block_id < 0:
                continue
            src_block_idx = pending_save.step // self._block_size
            if src_block_idx >= len(seq.logical_blocks):
                raise RuntimeError('SSM prefix-cache save source block is missing.')
            kv_block_pairs.append((
                int(seq.logical_blocks[src_block_idx]),
                int(checkpoint.frozen_block_id),
            ))
        return CheckpointCopyPlan(
            state_pairs=tuple(state_pairs),
            kv_block_pairs=tuple(kv_block_pairs),
        )

    def finish_forward_dispatch(
        self,
        seqs: list[SchedulerSequence],
        *,
        has_save_plan: bool,
    ) -> None:
        """Publish queued saves and release restore pins before prefetch."""
        if has_save_plan:
            self.publish_saves(seqs, pin_saves=True)
        self.unpin_restores(seqs)

    def reserve_decode_snapshot(self) -> int:
        """Reserve an unnamed slot before generated tokens have a cache
        identity."""
        if not self._prefix_cache_enabled or not self._state_checkpoints_enabled:
            return -1
        if self._state_manager.get_num_free_checkpoint() == 0 and self.evict(1) == 0:
            return -1
        return self._state_manager.allocate_checkpoint_state()

    def publish_decode_snapshot(self, seq: SchedulerSequence, step: int, slot: int) -> bool:
        """Attach a completed snapshot after acceptance establishes its exact
        identity."""
        node = self._find_checkpoint_node(seq, step)
        if node is None or self._node_has_slot(node):
            return False
        if not self._release_replaceable_decode_checkpoint(seq, step):
            return False
        node.state_checkpoint = NodeStateCheckpoint(slot=slot, step=step)
        try:
            self._publish_checkpoint(node, seq)
        except Exception:
            # The caller retains slot ownership if publication fails.
            node.state_checkpoint = None
            raise
        seq.prefix_cache.decode_checkpoint_node = node
        seq.prefix_cache.last_decode_save_step = max(seq.prefix_cache.last_decode_save_step, step)
        return True

    def reserve_save(self, seq: SchedulerSequence, step: int = None, *, extra=False):
        """Reserve a checkpoint at a policy-aligned, model-safe prefill
        boundary."""
        self.discard_save(seq)

        if not self._prefix_cache_enabled or not self._state_checkpoints_enabled:
            return -1

        if step is None:
            step = seq.num_valid_ids
        save_alignment = seq._seq_meta.prefill_save_alignment
        model_checkpoint = seq._seq_meta.prefill_checkpoint_policy is not None
        if not model_checkpoint and save_alignment and step % save_alignment:
            if not seq._seq_meta.prefix_cache_save_prompt_tail or step < self._block_size:
                return -1
            if step != seq.input_end_pos and step != get_last_prefill_save_step(seq):
                return -1
        if not model_checkpoint and seq._seq_meta.prefill_save_last_only and step != get_last_prefill_save_step(seq):
            return -1
        lookahead = seq._seq_meta.prefix_cache_token_lookahead
        if lookahead and (step + lookahead > seq.input_end_pos or seq.logprob_start_pos >= 0):
            return -1
        required_block_alignment = seq._seq_meta.prefix_cache_checkpoint_block_size
        if required_block_alignment and step % required_block_alignment:
            return -1
        if step <= 0:
            return -1
        if step > seq.num_valid_ids:
            return -1
        if not seq.is_prefix_cache_boundary_safe(step):
            return -1

        anchor_step = checkpoint_anchor_step(step, self._block_size)
        node = self._find_checkpoint_node(seq, anchor_step)
        if node is None:
            return -1

        # An identical prompt cannot use its final state for logits. If the preceding
        # reusable checkpoint has the same trie anchor, keep it for identical prompts.
        existing = node.state_checkpoint
        if (seq._seq_meta.prefix_cache_save_prompt_tail and step == seq.input_end_pos and existing is not None
                and existing.published and existing.step == get_last_prefill_save_step(seq)):
            return -1
        if extra:
            # A second snapshot must not evict the shared boundary or borrow runtime capacity.
            mgr = self._state_manager
            runtime_headroom = mgr.num_runtime_states - mgr.get_num_runtime_states()
            if existing is not None or mgr.get_num_free_checkpoint() <= runtime_headroom:
                return -1
        try:
            slot = self._reserve_checkpoint(node, step, seq=seq)
        except MemoryError:
            return -1
        if slot < 0:
            return -1

        node.state_checkpoint.extra_snapshot = extra
        prefer = getattr(seq._seq_meta.prefill_checkpoint_policy, 'prefer_retention', None)
        node.state_checkpoint.prefer_retention = prefer is not None and prefer(
            seq.input_end_pos, step, self._block_size, save_alignment)
        seq.prefix_cache.pending_save.reserve(slot, step, node)
        logger.debug('Reserve SSM prefix-cache checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s',
                     seq.session_id, seq.seq_id, step, slot)
        return slot

    def discard_save(self, seq: SchedulerSequence):
        """Discard an unpublished checkpoint reservation for a sequence."""
        prefix_cache = seq.prefix_cache
        pending_save = prefix_cache.pending_save
        if not pending_save.is_pending:
            pending_save.clear()
            return False
        slot = pending_save.slot
        save_step = pending_save.step
        node = pending_save.node
        pending_save.clear()
        if self._is_unpublished_reservation(node, slot):
            logger.debug('Discard SSM prefix-cache checkpoint reservation: session_id=%s seq_id=%s step=%s '
                         'state_idx=%s', seq.session_id, seq.seq_id, save_step, slot)
            self.release_checkpoint(node)
            return True
        return False

    def publish_save(self, seq: SchedulerSequence, pin_save: bool = False):
        """Publish a pending checkpoint and optionally pin its producer."""
        prefix_cache = seq.prefix_cache
        pending_save = prefix_cache.pending_save
        if not pending_save.is_pending:
            pending_save.clear()
            return False
        slot = pending_save.slot
        save_step = pending_save.step
        node = pending_save.node

        invalid_reason = self._publication_invalid_reason(node, slot, save_step)
        if invalid_reason is not None:
            pending_save.clear()
            logger.debug('Drop invalid SSM prefix-cache checkpoint publication: session_id=%s seq_id=%s step=%s '
                         'state_idx=%s reason=%s', seq.session_id, seq.seq_id, save_step, slot, invalid_reason)
            self._release_invalid_reservation(node, slot)
            return False

        try:
            self._publish_checkpoint(node, seq)
        except Exception:
            pending_save.clear()
            self._release_invalid_reservation(node, slot)
            raise
        pending_save.clear()
        # An aligned final prefill can already be the first decode checkpoint.
        # Count that publication instead of copying the same state again.
        meta = seq._seq_meta
        if (meta.prefix_cache_decode_save_first and save_step == seq.input_end_pos
                and save_step % meta.prefill_save_alignment == 0):
            prefix_cache.decode_checkpoint_node = node
            prefix_cache.last_decode_save_step = max(prefix_cache.last_decode_save_step, save_step)
        if pin_save:
            self._pin_save(seq, node, slot)
        logger.debug('Publish SSM prefix-cache checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s',
                     seq.session_id, seq.seq_id, save_step, slot)
        return True

    def publish_saves(self, seqs: list[SchedulerSequence], pin_saves: bool = False):
        """Publish pending checkpoints for a batch."""
        if not self._prefix_cache_enabled:
            return
        for seq in seqs:
            self.publish_save(seq, pin_save=pin_saves)

    def pin_restore(self, seq: SchedulerSequence):
        """Pin a matched checkpoint until its restore copy is queued."""
        restore = seq.prefix_cache.restore
        if not restore.is_selected or restore.pinned:
            return False
        node = restore.node
        if not self._is_published(node, restore.slot):
            return False
        checkpoint = node.state_checkpoint
        checkpoint.pin_count += 1
        if hasattr(seq._seq_meta.prefill_checkpoint_policy, 'prefer_retention'):
            checkpoint.prefer_retention = True
        checkpoint.last_access_time = time.perf_counter()
        restore.pinned = True
        logger.debug('Pin SSM prefix-cache restore checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s '
                     'pin_count=%s', seq.session_id, seq.seq_id, checkpoint.step, checkpoint.slot,
                     checkpoint.pin_count)
        return True

    def pin_restores(self, seqs: list[SchedulerSequence]):
        """Pin matched checkpoints for a batch."""
        for seq in seqs:
            self.pin_restore(seq)

    def unpin_restore(self, seq: SchedulerSequence):
        """Unpin a checkpoint after its restore copy is queued."""
        restore = seq.prefix_cache.restore
        if not restore.pinned:
            return False
        node = self._unpin_checkpoint(
            restore.node,
            restore.slot,
            'Pinned SSM prefix-cache restore checkpoint lost its node reference.',
        )
        checkpoint = node.state_checkpoint
        logger.debug('Unpin SSM prefix-cache restore checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s '
                     'pin_count=%s', seq.session_id, seq.seq_id, checkpoint.step, checkpoint.slot,
                     checkpoint.pin_count)
        restore.clear()
        return True

    def unpin_restores(self, seqs: list[SchedulerSequence]):
        """Unpin checkpoints after a batch restore copy is queued."""
        if not self._prefix_cache_enabled:
            return
        for seq in seqs:
            self.unpin_restore(seq)

    def unpin_save(self, seq: SchedulerSequence):
        """Unpin a checkpoint after its producer save copy is queued."""
        producer_pin = seq.prefix_cache.producer_save_pin
        if not producer_pin.is_acquired:
            return False
        node = self._unpin_checkpoint(
            producer_pin.node,
            producer_pin.slot,
            'Pinned SSM prefix-cache save checkpoint lost its node reference.',
        )
        checkpoint = node.state_checkpoint
        logger.debug('Unpin SSM prefix-cache save checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s '
                     'pin_count=%s', seq.session_id, seq.seq_id, checkpoint.step, checkpoint.slot,
                     checkpoint.pin_count)
        producer_pin.clear()
        return True

    def unpin_saves(self, seqs: list[SchedulerSequence]):
        """Unpin producer checkpoints after batched save copies are queued."""
        if not self._prefix_cache_enabled:
            return
        for seq in seqs:
            self.unpin_save(seq)

    @staticmethod
    def is_pinned(node: Node):
        """Whether an async save or restore still pins a checkpoint."""
        checkpoint = node.state_checkpoint
        return checkpoint is not None and checkpoint.pin_count > 0

    def release_checkpoint(self, node: Node):
        """Release a node-owned checkpoint while keeping its trie KV node."""
        checkpoint = node.state_checkpoint
        if checkpoint is None:
            return
        if checkpoint.pin_count > 0:
            raise RuntimeError('Cannot release a pinned SSM prefix-cache checkpoint.')
        self._unindex_checkpoint(node)
        self._release_private_blocks(checkpoint)
        if checkpoint.frozen_block_id >= 0:
            self._allocator.free(np.array([checkpoint.frozen_block_id], dtype=np.int64))
        if checkpoint.slot < 0:
            if checkpoint.published:
                self._warn_unexpected_state(
                    f'published SSM checkpoint has no state slot: adapter={node.adapter_name} '
                    f'step={checkpoint.step}')
        else:
            self._state_manager.free_checkpoint_state(checkpoint.slot)
        node.state_checkpoint = None

    def make_runtime_state_available(self) -> bool:
        """Release one checkpoint when runtime-state capacity is exhausted."""
        state_manager = self._state_manager
        if state_manager is None:
            return False
        if state_manager.get_num_free_runtime() > 0:
            return True
        self.evict(1)
        return state_manager.get_num_free_runtime() > 0

    def make_load_state_available(self, seq: SchedulerSequence) -> bool:
        """Admit a Store destination; legacy loads write the runtime slot."""
        return self._state_manager.is_allocated(seq) or self.make_runtime_state_available()

    def evict(self, max_num_checkpoints: int):
        """Evict published checkpoints without removing trie nodes."""
        return self._evict_checkpoints(self._index.unique_nodes(), max_num_checkpoints)

    def evict_frozen_checkpoints(self, max_num_blocks: int):
        """Evict checkpoints until enough owned KV blocks become free."""
        nodes = (node for node in self._index.unique_nodes()
                 if node.state_checkpoint is not None
                 and (node.state_checkpoint.frozen_block_id >= 0 or node.state_checkpoint.private_blocks))
        return self._evict_checkpoints(nodes, max_num_blocks, count_blocks=True)

    def discard_stale_index_entry(self, node: Node, key: StateCheckpointKey, reason: str):
        """Remove a stale index entry without releasing a valid checkpoint."""
        removed = self._index.remove_entry(node, key)
        if removed:
            checkpoint = node.state_checkpoint
            slot = -1 if checkpoint is None else checkpoint.slot
            logger.debug('Drop stale SSM prefix-cache checkpoint index entry: adapter=%s step=%s node_adapter=%s '
                         'node_anchor=%s state_idx=%s reason=%s', key[0], key[1], node.adapter_name, node.prefix_len,
                         slot, reason)
        return removed

    def release_stale_checkpoint(self, node: Node, reason: str):
        """Release a globally stale checkpoint candidate when it is
        unpinned."""
        if self.is_pinned(node):
            checkpoint = node.state_checkpoint
            logger.debug('Skip pinned stale SSM prefix-cache checkpoint candidate: adapter=%s step=%s '
                         'state_idx=%s pin_count=%s reason=%s', node.adapter_name, checkpoint.step, checkpoint.slot,
                         checkpoint.pin_count, reason)
            return False

        checkpoint = node.state_checkpoint
        if checkpoint is None:
            self._unindex_checkpoint(node)
            return False
        slot = checkpoint.slot
        step = checkpoint.step
        was_published = checkpoint.published
        self.release_checkpoint(node)
        logger.debug('Release stale SSM prefix-cache checkpoint candidate: adapter=%s step=%s state_idx=%s '
                     'was_published=%s reason=%s', node.adapter_name, step, slot, was_published,
                     reason)
        return slot >= 0 or was_published

    def _release_private_blocks(self, checkpoint: NodeStateCheckpoint):
        if checkpoint.private_blocks:
            blocks = np.fromiter((block for _, block in checkpoint.private_blocks), dtype=np.int64)
            self._allocator.free(blocks)
            checkpoint.private_blocks = ()

    @staticmethod
    def _find_checkpoint_node(seq: SchedulerSequence, step: int):
        """Find the attached trie anchor at a full-block step."""
        node = seq.prefix_cache.trie_cursor
        while node is not None and node.prefix_len > step:
            node = node.parent
        if node is None or not node.is_attached_or_root() or node.prefix_len != step:
            return None
        return node

    def _release_replaceable_decode_checkpoint(self, seq: SchedulerSequence, new_step: int):
        """Release the previous decode checkpoint when replacement is safe."""
        prefix_cache = seq.prefix_cache
        old_node = prefix_cache.decode_checkpoint_node
        if old_node is None:
            return True
        old_checkpoint = old_node.state_checkpoint
        if old_checkpoint is None or old_checkpoint.slot < 0:
            prefix_cache.decode_checkpoint_node = None
            return True
        if old_checkpoint.step == new_step and old_checkpoint.published:
            return False

        if old_checkpoint.pin_count > 0:
            return False
        logger.debug('Release previous decode SSM prefix-cache checkpoint: session_id=%s seq_id=%s '
                     'old_step=%s old_state_idx=%s new_step=%s', seq.session_id, seq.seq_id, old_checkpoint.step,
                     old_checkpoint.slot, new_step)
        self.release_checkpoint(old_node)
        prefix_cache.decode_checkpoint_node = None
        return True

    def _evict_checkpoints(self, nodes: Iterable[Node], limit: int, *, count_blocks: bool = False):
        if not self._state_checkpoints_enabled or limit <= 0:
            return 0

        eligible = [node for node in nodes if self._is_evictable_checkpoint(node)]
        # Keep recent endpoints and demonstrated branch points through a one-pass
        # prefill scan. Leave room for previously unseen intermediate prefixes.
        protected = set()
        if not count_blocks:
            preferred = [node for node in eligible if node.state_checkpoint.prefer_retention
                         and not node.state_checkpoint.extra_snapshot]
            protected.update(heapq.nlargest((len(eligible) + 1) // 2, preferred,
                                            key=lambda node: node.state_checkpoint.last_access_time))
        candidates = [(not node.state_checkpoint.extra_snapshot, node in protected,
                       node.state_checkpoint.last_access_time, id(node), node) for node in eligible]
        heapq.heapify(candidates)
        evicted = 0
        free_before = self._allocator.get_num_free_blocks() if count_blocks else 0
        while candidates and evicted < limit:
            _, _, _, _, node = heapq.heappop(candidates)
            if not self._is_evictable_checkpoint(node):
                continue
            checkpoint = node.state_checkpoint
            logger.debug('Evict SSM prefix-cache checkpoint: adapter=%s step=%s state_idx=%s block_id=%s',
                         node.adapter_name, checkpoint.step, checkpoint.slot, checkpoint.frozen_block_id)
            has_frozen_tail = checkpoint.frozen_block_id >= 0
            self.release_checkpoint(node)
            if has_frozen_tail:
                self.num_frozen_blocks_evicted += 1
            evicted = self._allocator.get_num_free_blocks() - free_before if count_blocks else evicted + 1
        return evicted

    def _reserve_checkpoint(self, node: Node, step: int, *, seq: SchedulerSequence | None = None):
        """Reserve or replace the checkpoint owned by one trie anchor.

        Replacing a published checkpoint at the same anchor is allowed only while no async copy pins it. If the shared
        state pool is full, one old unpinned checkpoint may be evicted without removing its trie/KV node.
        """
        anchor_step = checkpoint_anchor_step(step, self._block_size)
        if (not self._state_checkpoints_enabled or not node.is_attached_or_root()
                or node.prefix_len != anchor_step):
            return -1

        checkpoint = node.state_checkpoint
        if checkpoint is None:
            return self._create_checkpoint(node, step, seq=seq)
        if not checkpoint.published or self.is_pinned(node) or checkpoint.step == step:
            return -1
        return self._replace_checkpoint(node, checkpoint, step, seq=seq)

    def _create_checkpoint(self, node: Node, step: int, *, seq: SchedulerSequence | None = None):
        """Allocate a new checkpoint, rolling back state on KV failure."""
        if self._state_manager.get_num_free_checkpoint() == 0 and self.evict(1) == 0:
            return -1

        slot = self._state_manager.allocate_checkpoint_state()
        try:
            frozen_block_id = -1
            if checkpoint_anchor_step(step, self._block_size) != step:
                frozen_block_id = int(self._allocator.allocate(1, 'gpu')[0])
        except Exception:
            self._state_manager.free_checkpoint_state(slot)
            raise

        node.state_checkpoint = NodeStateCheckpoint(slot=slot,
                                                    step=step,
                                                    frozen_block_id=frozen_block_id)
        return slot

    def _replace_checkpoint(self, node: Node, checkpoint: NodeStateCheckpoint, step: int,
                            *, seq: SchedulerSequence | None = None):
        """Reuse an unpinned checkpoint while changing its exact step."""
        is_partial = checkpoint_anchor_step(step, self._block_size) != step
        frozen_block_id = checkpoint.frozen_block_id
        if is_partial and frozen_block_id < 0:
            frozen_block_id = int(self._allocator.allocate(1, 'gpu')[0])

        logger.debug('Replace SSM prefix-cache checkpoint: adapter=%s step=%s state_idx=%s', node.adapter_name,
                     checkpoint.step, checkpoint.slot)
        self._unindex_checkpoint(node)
        self._release_private_blocks(checkpoint)
        if not is_partial and checkpoint.frozen_block_id >= 0:
            self._allocator.free(np.array([checkpoint.frozen_block_id], dtype=np.int64))
            frozen_block_id = -1

        checkpoint.step = step
        checkpoint.frozen_block_id = frozen_block_id
        checkpoint.published = False
        checkpoint.exact_match_data = None
        checkpoint.last_access_time = 0.0
        return checkpoint.slot

    def _publish_checkpoint(self, node: Node, seq: SchedulerSequence):
        """Publish a node-owned checkpoint after its state copy is queued."""
        checkpoint = node.state_checkpoint
        if checkpoint is None or checkpoint.slot < 0:
            raise RuntimeError('Cannot publish an unreserved state checkpoint.')
        if checkpoint.pin_count:
            raise RuntimeError('Cannot publish a pinned SSM prefix-cache checkpoint.')
        if not node.is_attached_or_root():
            raise RuntimeError('Cannot publish a detached SSM prefix-cache checkpoint node.')
        if checkpoint.published:
            if checkpoint.exact_match_data is None:
                raise RuntimeError('Cannot republish an SSM checkpoint with missing exact-match metadata.')
            return

        checkpoint.exact_match_data = self._snapshot_match_data(node, seq)
        if seq._seq_meta.prefix_cache_save_prompt_tail or seq._seq_meta.prefill_checkpoint_policy is not None:
            # Match by the canonical trie path, but retain the complete KV pages this
            # state actually consumed. They are immutable past positions for both clocks.
            full_blocks = checkpoint.step // self._block_size
            private = tuple((i, int(seq.logical_blocks[i]))
                            for i, shared in seq.prefix_cache.recompute_overlap.trie_block_map.items()
                            if i < full_blocks and seq.logical_blocks[i] != shared)
            if private:
                self._allocator.add_ref_count(np.fromiter((block for _, block in private), dtype=np.int64), 1)
                checkpoint.private_blocks = private
        checkpoint.published = True
        checkpoint.last_access_time = time.perf_counter()
        try:
            self._index.add(node)
        except Exception:
            # Publication is transactional: the caller still owns an
            # unpublished reservation and may release its slot after rollback.
            self._unindex_checkpoint(node)
            self._release_private_blocks(checkpoint)
            checkpoint.published = False
            checkpoint.exact_match_data = None
            checkpoint.last_access_time = 0.0
            raise

    def _pin_save(self, seq: SchedulerSequence, node: Node, slot: int):
        producer_pin = seq.prefix_cache.producer_save_pin
        if producer_pin.is_acquired:
            raise RuntimeError('SSM prefix-cache save checkpoint already has an in-flight producer pin.')
        if not self._is_published(node, slot):
            return False
        checkpoint = node.state_checkpoint
        checkpoint.pin_count += 1
        checkpoint.last_access_time = time.perf_counter()
        producer_pin.acquire(slot, node)
        logger.debug('Pin SSM prefix-cache save checkpoint: session_id=%s seq_id=%s step=%s state_idx=%s '
                     'pin_count=%s', seq.session_id, seq.seq_id, checkpoint.step, slot, checkpoint.pin_count)
        return True

    @classmethod
    def _unpin_checkpoint(cls, node: Node | None, slot: int, err_msg: str):
        checkpoint = None if node is None else node.state_checkpoint
        if checkpoint is None or checkpoint.slot != slot or checkpoint.pin_count <= 0:
            cls._warn_unexpected_state(f'{err_msg} state_idx={slot}')
            raise RuntimeError(err_msg)
        checkpoint.pin_count -= 1
        return node

    def _release_invalid_reservation(self, node: Node | None, slot: int):
        if not self._is_unpublished_reservation(node, slot):
            return
        self.release_checkpoint(node)

    def _publication_invalid_reason(self, node: Node | None, slot: int, save_step: int):
        if node is None:
            return 'missing node'
        if not node.is_attached_or_root():
            return 'detached node'
        checkpoint = node.state_checkpoint
        if checkpoint is None:
            return 'missing state checkpoint'
        if checkpoint.slot != slot:
            return f'slot changed: expected={slot} actual={checkpoint.slot}'
        if checkpoint.step != save_step:
            return f'step changed: expected={save_step} actual={checkpoint.step}'
        anchor_step = checkpoint_anchor_step(save_step, self._block_size)
        if node.prefix_len != anchor_step:
            return f'anchor changed: expected={anchor_step} actual={node.prefix_len}'
        return None

    @staticmethod
    def _node_has_slot(node: Node):
        checkpoint = node.state_checkpoint
        return checkpoint is not None and checkpoint.slot >= 0

    @staticmethod
    def _is_unpublished_reservation(node: Node | None, slot: int):
        if node is None:
            return False
        checkpoint = node.state_checkpoint
        return checkpoint is not None and checkpoint.slot == slot and not checkpoint.published

    @staticmethod
    def _is_published(node: Node | None, slot: int):
        if node is None:
            return False
        checkpoint = node.state_checkpoint
        return checkpoint is not None and checkpoint.slot == slot and checkpoint.published

    @classmethod
    def _is_evictable_checkpoint(cls, node: Node):
        checkpoint = node.state_checkpoint
        return checkpoint is not None and checkpoint.slot >= 0 and checkpoint.published and not cls.is_pinned(node)

    def _unindex_checkpoint(self, node: Node):
        """Remove a checkpoint from every sparse-index bucket."""
        return self._index.remove(node)

    @staticmethod
    def _warn_unexpected_state(message: str):
        logger.warning('Unexpected prefix-cache trie state: %s', message)
