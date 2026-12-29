# Copyright (c) OpenMMLab. All rights reserved.
"""Own provisional decode snapshots from dispatch through accepted
publication."""

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

import numpy as np
import torch

from lmdeploy.pytorch.kv_connector.base import KVConnectorStepInput
from lmdeploy.pytorch.long_context import get_decode_save_step
from lmdeploy.pytorch.messages import SchedulerSequence
from lmdeploy.pytorch.prefix_cache_state import StorePrefix

from .compact_state import SSMStateManager, StateReference

if TYPE_CHECKING:
    from lmdeploy.pytorch.kv_connector.base import KVConnectorBase
    from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

    from .block_manager.base_block_manager import BaseBlockManager
    from .block_trie import BlockTrie
    from .block_trie.node import Node
    from .kv_save_coordinator import KVSaveCoordinator
    from .state_manager import StateManager


@dataclass
class _Snapshot:
    seq: SchedulerSequence
    input_end_pos: int
    step: int
    source: int
    local_slot: int
    store_slot: int
    blocks: np.ndarray
    copy_index: int
    reference: StateReference | None = None


@dataclass(frozen=True)
class _PrefillCheckpoint:
    """An existing prefill save awaiting acceptance, with no extra GPU copy."""
    seq: SchedulerSequence
    input_end_pos: int
    step: int
    source: int
    node: 'Node'
    generation: object


def _deferred_prefill_checkpoint(seq: SchedulerSequence) -> _PrefillCheckpoint | None:
    """Confirm the final prefill snapshot or a fresh recompute without another
    copy."""
    pending = seq.prefix_cache.pending_save
    if not pending.is_pending or pending.step < seq.input_end_pos:
        return None
    if pending.step == seq.input_end_pos and not seq._seq_meta.prefix_cache_decode_save_first:
        return None
    step = pending.step
    # Eviction leaves the last accepted step intact. Reconfirming that same
    # boundary does not have to wait for the next decode interval.
    if step != seq.prefix_cache.last_decode_save_step and get_decode_save_step(seq, step, step) != step:
        return None
    return _PrefillCheckpoint(seq, seq.input_end_pos, step, int(seq.logical_state),
                              pending.node, pending.node.state_checkpoint.generation)


def _is_accepted(candidate: _Snapshot | _PrefillCheckpoint) -> bool:
    """Check the original input turn and the accepted tokens after forward."""
    seq = candidate.seq
    return (seq.input_end_pos == candidate.input_end_pos and seq.logical_state == candidate.source
            and candidate.step <= seq.num_history_ids
            and candidate.step + seq._seq_meta.prefix_cache_token_lookahead <= seq.num_valid_ids)


class DecodeCheckpointCoordinator:
    """Reserve before dispatch; attach identity only after accepted output.

    Adjacent prefetched forwards may try the same boundary. They own separate slots, and the worker only copies when the
    boundary belongs to that forward's retained, accepted state range. No reservation publishes a hash.
    """

    def __init__(self, *, block_manager: 'BaseBlockManager', block_trie: 'BlockTrie',
                 state_manager: 'StateManager', connector: 'KVConnectorBase | None',
                 save_coordinator: 'KVSaveCoordinator', store_last_only: bool = False):
        self.block_manager = block_manager
        self.block_trie = block_trie
        self.state_manager = state_manager
        self.connector = connector
        self.save_coordinator = save_coordinator
        self.store_last_only = store_last_only
        self._next_id = 0
        self._batches: dict[int, tuple[list[_Snapshot], list[_PrefillCheckpoint]]] = {}

    def _begin_prefill(self, seq: SchedulerSequence, coverage: StorePrefix) -> None:
        """Remember where private pages start, independent of later chunk
        saves."""
        prefix = seq.prefix_cache
        block_size = self.block_trie.block_size
        history = seq.num_history_ids
        restored = (history + block_size - 1) // block_size
        prefix.decode_kv_start_block = restored
        prefix.restored_store_prefix = StorePrefix()
        if restored <= coverage.covered_blocks():
            return
        prefix.restored_store_prefix = self.block_trie.state_checkpoints.restored_store_prefix(seq, history)
        # Only the original producer may also repair unpublished restored pages.
        node = prefix.decode_checkpoint_node
        if node is None:
            return
        checkpoint = node.state_checkpoint
        start = checkpoint.deferred_start_block
        if (start is not None and checkpoint.step == history and checkpoint.decode_producer is not None
                and checkpoint.decode_producer() is seq
                and np.array_equal(checkpoint.exact_match_data.block_ids[start:],
                                   seq.logical_blocks.get_real_blocks()[start:history // block_size])):
            prefix.decode_kv_start_block = start

    def prepare(
        self,
        running: list[SchedulerSequence],
        inputs: 'ModelInputs | None',
        delta: 'ModelInputsDelta | None',
        *,
        access_id: int | None = None,
    ) -> tuple[int, torch.Tensor | None] | None:
        """Reserve candidates using a conservative range for one-step-stale CPU
        progress."""
        if inputs is not None:
            if inputs.is_dummy:
                return None
        elif delta is None:
            return None
        snapshots = []
        prefills = []
        copies = []
        checkpoints = self.block_trie.state_checkpoints
        compact = isinstance(self.state_manager, SSMStateManager)
        for row, seq in enumerate(running):
            if seq.logical_state <= 0:
                continue
            pending = seq.prefix_cache.pending_save
            if inputs is not None and not inputs.is_decoding:
                if self.store_last_only:
                    coverage = self.connector.get_store_prefix(seq)
                    if pending.is_pending and pending.step <= coverage.blocks * self.block_trie.block_size:
                        # A prefill can send FA beyond its saved state. A borrower
                        # shares only the prefix through that state's boundary.
                        shared = pending.step // self.block_trie.block_size
                        pending.node.state_checkpoint.store_prefix = StorePrefix(shared, coverage.writes)
                    if not inputs.is_chunk or inputs.is_first_chunk:
                        self._begin_prefill(seq, coverage)
                    checkpoint = _deferred_prefill_checkpoint(seq)
                    if checkpoint is not None:
                        prefills.append(checkpoint)
                if inputs.is_chunk and not inputs.is_last_chunk:
                    continue
            if inputs is not None and inputs.is_decoding:
                minimum = seq.num_history_ids + 1
                maximum = seq.num_all_ids
            elif inputs is not None:
                # Prefill retains only its final state. Recompute can extend
                # beyond the original prompt without changing input_end_pos.
                minimum = maximum = seq.num_all_ids
            else:
                minimum = seq.num_history_ids + 1
                # The previous forward may still be running. num_all_ids
                # includes its query; this delta contributes one more query.
                maximum = min(seq.num_all_ids + delta.max_q_seqlen,
                              len(seq.logical_blocks) * self.block_trie.block_size)
            step = get_decode_save_step(seq, minimum, maximum)
            if step is None:
                continue
            # Embedding-only inputs do not yet have a Store content identity.
            store = self.connector is not None and not self.store_last_only and not seq.history_embeddings
            if compact:
                owner = self.state_manager
                if (owner.capacity.max_update_tokens == 1 and not seq._seq_meta.prefix_cache_decode_save_first
                        and not seq._seq_meta.enable_mooncake_store):
                    continue  # InputsMaker retains the direct-output AR interval path.
                local = self.block_trie.enabled and not (pending.is_pending and pending.step == step)
                store = (store and owner.get_num_free_store_saves() > 0
                         and not seq.prefix_cache.decode_store_save_pending)
                if not local and not store:
                    continue
                reference = checkpoints.reserve_decode_snapshot(seq, step, access_id=access_id)
                if reference is None:
                    continue
                blocks = seq.logical_blocks.get_real_blocks()[:step // self.block_trie.block_size].copy()
                self.block_manager.pin_logical_blocks(blocks)
                snapshots.append(_Snapshot(seq, seq.input_end_pos, step, int(seq.logical_state),
                                           reference.unit_id if local else -1, reference.unit_id if store else -1,
                                           blocks, len(copies), reference))
                # The worker resolves the exact source unit from its verified output table.
                copies.append((row, step, -1, reference.unit_id))
                continue
            local_slot = (-1 if pending.is_pending and pending.step == step
                          else checkpoints.reserve_decode_snapshot())
            store_slot = self.connector.reserve_decode_snapshot(seq) if store else -1
            if local_slot < 0 and store_slot < 0:
                continue
            blocks = seq.logical_blocks.get_real_blocks()[:step // self.block_trie.block_size].copy()
            source = int(seq.logical_state)
            self.state_manager.retain_state(source)
            self.block_manager.pin_logical_blocks(blocks)
            snapshots.append(_Snapshot(seq, seq.input_end_pos, step, source, local_slot,
                                       store_slot, blocks, len(copies)))
            for slot in (local_slot, store_slot):
                if slot >= 0:
                    copies.append((row, step, source, slot))
        if not copies and not prefills:
            return None
        batch_id = self._next_id
        self._next_id += 1
        self._batches[batch_id] = snapshots, prefills
        plan = torch.tensor(copies, dtype=torch.int64).T.contiguous() if copies else None
        return batch_id, plan

    def finish(self, batch_id: int, copied: torch.Tensor | None, *, finishing_ids: Collection[int] = ()) -> None:
        """Publish confirmed snapshots and transfer Store ownership without
        waiting for I/O."""
        snapshots, prefills = self._batches.pop(batch_id)
        mask = copied.tolist() if copied is not None else ()
        try:
            for candidate in prefills:
                checkpoint = candidate.node.state_checkpoint
                if (checkpoint is not None and checkpoint.generation is candidate.generation
                        and checkpoint.published and _is_accepted(candidate)):
                    prefix = candidate.seq.prefix_cache
                    prefix.decode_checkpoint_node = candidate.node
                    prefix.last_decode_save_step = candidate.step
                    self._defer_snapshot(candidate.seq, candidate.step, candidate.seq.logical_blocks.get_real_blocks())
            for snapshot in snapshots:
                if mask and mask[snapshot.copy_index] and _is_accepted(snapshot):
                    self._publish_snapshot(snapshot, finishing_ids)
        finally:
            for snapshot in snapshots:
                self._release(snapshot)

    def _publish_snapshot(self, snapshot: _Snapshot, finishing_ids: Collection[int]) -> None:
        """Transfer accepted slots to the trie and any immediate Store save."""
        seq, step = snapshot.seq, snapshot.step
        checkpoints = self.block_trie.state_checkpoints
        reference = snapshot.reference
        if snapshot.local_slot >= 0:
            if reference is None:
                self.block_trie.allocate(seq, token_limit=step)
                if checkpoints.publish_decode_snapshot(seq, step, snapshot.local_slot):
                    snapshot.local_slot = -1
            else:
                if checkpoints.publish_decode_snapshot(seq, step, reference, finishing_ids=finishing_ids):
                    reference = seq.prefix_cache.decode_checkpoint_node.state_checkpoint.state_reference
                    if self.store_last_only:
                        self._defer_snapshot(seq, step, snapshot.blocks)
                        seq.prefix_cache.decode_checkpoint_node.state_checkpoint.decode_producer = ref(seq)
                elif self.store_last_only:
                    checkpoints.share_decode_snapshot(seq, step, finishing_ids=finishing_ids)
        if snapshot.store_slot >= 0 and self._queue_save(seq, step, snapshot.store_slot, reference):
            snapshot.store_slot = -1

    def _defer_snapshot(self, seq: SchedulerSequence, step: int, blocks: np.ndarray) -> None:
        """Only pair a state with the actual pages that produced it.

        A matching trie path may contain another request's KV. Check the entire new suffix once, before the producer can
        release its pages.
        """
        prefix = seq.prefix_cache
        checkpoint = prefix.decode_checkpoint_node.state_checkpoint
        block_size = self.block_trie.block_size
        # A later prefill chunk can cover a gap left by a local restore.
        coverage = self.connector.get_store_prefix(seq)
        if coverage.covered_blocks(include_pending=True) < prefix.decode_kv_start_block:
            coverage = prefix.restored_store_prefix
            if coverage.covered_blocks(include_pending=True) < prefix.decode_kv_start_block:
                return
        # A pending prefill can cover recomputed pages that differ from the
        # trie. Keep the contiguous private suffix, including any pages we
        # could safely resend if that prefill fails before save_last().
        start = max(prefix.decode_kv_start_block, coverage.covered_blocks())
        end = step // block_size
        trie = checkpoint.exact_match_data.block_ids
        if start >= end or end > min(len(trie), len(blocks)):
            return
        mismatches = np.flatnonzero(trie[start:end] != blocks[start:end])
        if mismatches.size:
            start += int(mismatches[-1]) + 1
        if start < end and start <= coverage.covered_blocks(include_pending=True):
            checkpoint.deferred_start_block = start
            checkpoint.store_prefix = coverage

    def save_last(self, seq: SchedulerSequence) -> None:
        """Send at most one accepted local checkpoint and its matching
        pages."""
        if not self.store_last_only or self.connector is None or seq.history_embeddings or seq.logprob_start_pos >= 0:
            return
        prefix = seq.prefix_cache
        node = prefix.decode_checkpoint_node  # Invalidated on replacement, even if the slot was reused.
        if node is None or prefix.decode_store_save_pending:
            return
        checkpoint = node.state_checkpoint
        step = checkpoint.step
        if (checkpoint.deferred_start_block is None or not checkpoint.published or step != prefix.last_decode_save_step
                or not seq.input_end_pos <= step <= seq.num_history_ids
                or step + seq._seq_meta.prefix_cache_token_lookahead > seq.num_valid_ids
                or not seq.is_prefix_cache_boundary_safe(step)):
            return
        reference = checkpoint.state_reference
        if reference is None or not reference.active or reference.phase != 'ready' or reference.boundary != step:
            return
        # A duplicate can use the original *pair*, never its private pages
        # with another producer's state. Neither request owns the trie entry.
        blocks = checkpoint.exact_match_data.block_ids
        if self._queue_save(seq, step, checkpoint.slot, reference, blocks):
            checkpoint.deferred_start_block = None
            checkpoint.store_prefix = self.connector.get_store_prefix(seq)

    def save_owner_blocks(self, seq: SchedulerSequence) -> bool:
        """Lease only complete, accepted pages.

        A prefetched verify can write only the suffix.
        """
        end = int(seq.num_history_ids)
        count = end // seq.block_size
        if (self.connector is None or end <= seq.input_end_pos or not count
                or count > len(seq.logical_blocks) or count * seq.block_size > seq.num_valid_ids):
            return False
        return self._queue_save(seq, count * seq.block_size, slot=None, reference=None)

    def _queue_save(self, seq: SchedulerSequence, end: int, slot: int | None,
                    reference: StateReference | None, blocks: np.ndarray | None = None) -> bool:
        slots = (slot,) if reference is None and slot is not None else ()
        if blocks is None:
            blocks = seq.logical_blocks.get_real_blocks()
            offsets = self.block_manager.get_block_table(seq)
        else:
            offsets = self.block_manager.resolve_gpu_block_offsets(blocks)
        metadata = self.connector.queue_decode_save(KVConnectorStepInput(
            running=[seq], connector_token_lens=(end,),
            connector_state_ids=slots, connector_snapshot_ids=slots,
            compact_state_references=(reference,) if reference is not None else (),
            connector_block_ids=(tuple(map(int, offsets)),),
            connector_logical_block_ids=(tuple(map(int, blocks)),),
            is_decode_checkpoint=True))
        if metadata is None:
            return False
        self.save_coordinator.acquire(metadata)
        return True

    def clear(self) -> None:
        """Release abandoned reservations only after worker queues have
        drained."""
        for snapshots, _ in self._batches.values():
            for snapshot in snapshots:
                self._release(snapshot)
        self._batches.clear()

    def _release(self, snapshot: _Snapshot) -> None:
        if snapshot.reference is not None:
            self.state_manager.release_reference(snapshot.reference)
            self.block_manager.release_logical_blocks(snapshot.blocks)
            return
        if snapshot.local_slot >= 0:
            self.state_manager.free_checkpoint_state(snapshot.local_slot)
        if snapshot.store_slot >= 0:
            self.connector.release_decode_snapshot(snapshot.store_slot)
        self.state_manager.free_state(snapshot.source)
        self.block_manager.release_logical_blocks(snapshot.blocks)
