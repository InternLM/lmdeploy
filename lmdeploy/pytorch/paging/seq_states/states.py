# Copyright (c) OpenMMLab. All rights reserved.
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from lmdeploy.pytorch.messages import MessageStatus, SchedulerSequence, SequenceManager
from lmdeploy.pytorch.paging.state_manager import StateManager

if TYPE_CHECKING:
    from lmdeploy.pytorch.kv_connector.base import KVConnectorBase
    from lmdeploy.pytorch.paging.block_manager import BaseBlockManager
    from lmdeploy.pytorch.paging.block_trie.checkpoint_lifecycle import StateCheckpointLifecycle


class SequenceLifecycle:
    """Own sequence registration, transitions, and paging cleanup."""

    def __init__(
        self,
        seq_manager: SequenceManager,
        block_manager: 'BaseBlockManager',
        state_manager: 'StateManager',
        state_checkpoints: 'StateCheckpointLifecycle',
        prefix_cache_enabled: bool,
        is_ssm: bool,
        connector: 'KVConnectorBase | None',
        hot_swa=None,
    ) -> None:
        self._seq_manager = seq_manager
        self._block_manager = block_manager
        self._state_manager = state_manager
        self._state_checkpoints = state_checkpoints
        self._prefix_cache_enabled = prefix_cache_enabled
        self._is_ssm = is_ssm
        self._connector = connector
        self._hot_swa = hot_swa
        self._pd_submitted = 0
        self._pd_completed = 0
        self._pd_deferred: dict[int, deque[np.ndarray]] = {}
        self._pd_deferred_states: dict[int, deque[int]] = {}

    def submit_pd_forward(self, seqs: list[SchedulerSequence]) -> int:
        """Record table users before dispatch can yield to session cleanup."""
        self._pd_submitted += 1
        for seq in seqs:
            seq.pd_forward_id = self._pd_submitted
        return self._pd_submitted

    def can_release_blocks(self, seq: SchedulerSequence) -> bool:
        """Whether dropping this table releases its references immediately."""
        return seq.pd_forward_id <= self._pd_completed

    def defer_pd_block_release(self, seq: SchedulerSequence, blocks: list[int] | None = None) -> bool:
        """Keep removed blocks alive until the last Decode forward
        completes."""
        if self.can_release_blocks(seq):
            return False
        # Transfer the sequence's references without pinning the pages twice.
        # Only teardown needs a copy of the whole table. Deduplication passes
        # the IDs it replaced, which are no longer in the live table.
        removed = seq.logical_blocks.get_real_blocks().copy() if blocks is None else np.asarray(blocks, dtype=np.int64)
        self._pd_deferred.setdefault(seq.pd_forward_id, deque()).append(removed)
        return True

    def has_pending_pd_forwards(self) -> bool:
        """Report outstanding forward acknowledgments or deferred resources."""
        return self._pd_completed < self._pd_submitted or bool(self._pd_deferred or self._pd_deferred_states)

    def complete_pd_forward(self, forward_id: int) -> bool:
        """Retire an acknowledged forward and report released paging references."""
        if forward_id != self._pd_completed + 1 or forward_id > self._pd_submitted:
            raise RuntimeError('Out-of-order PD forward completion.')
        blocks = self._pd_deferred.get(forward_id)
        states = self._pd_deferred_states.get(forward_id)
        # Keep the failing item and any later items available for a retry.
        while blocks:
            self._block_manager.release_logical_blocks(blocks[0])
            blocks.popleft()
        while states:
            self._state_manager.free_state(states[0])
            states.popleft()
        self._pd_deferred.pop(forward_id, None)
        self._pd_deferred_states.pop(forward_id, None)
        self._pd_completed = forward_id
        return blocks is not None or states is not None

    def drain_pd_forwards(self) -> None:
        """Retire outstanding forwards after workers drain for sleep or shutdown."""
        # Migration is paused or stopped during this cleanup. Only normal
        # forward completion wakes the live migration loop.
        while self._pd_completed < self._pd_submitted:
            self.complete_pd_forward(self._pd_completed + 1)

    def new_sequence_id(self) -> int:
        return self._seq_manager.new_sequence_id()

    def add_sequence(self, seq: SchedulerSequence, status: MessageStatus) -> None:
        seq.session.sequences[seq.seq_id] = seq
        seq.set_state(StateBase.build(self, seq, status))
        self._seq_manager.register_sequence(seq)
        if self._connector is not None:
            self._connector.on_new_request(seq)

    def remove_sequence(self, seq: SchedulerSequence) -> None:
        """Release local ownership without a terminal connector event."""
        assert seq.seq_id in seq.session.sequences
        self.release_paging_resources(seq)
        seq.session.sequences.pop(seq.seq_id)
        self._seq_manager.unregister_sequence(seq)
        # State/sequence cycles can outlive a request until cyclic GC runs.
        # Drop large inputs here, after terminal paging ownership is released.
        seq.history_multimodals.multimodals.clear()
        # The sender/queued output owns the final response. Don't keep its
        # R3 view alive through the sequence/state cycle or mutate its data.
        data = getattr(getattr(seq, 'resp', None), 'data', None)
        if isinstance(data, dict) and data.get('routed_experts') is not None:
            seq.resp = None

    def end_sequence(self, seq: SchedulerSequence) -> None:
        """Notify the connector that the request ended, then remove it."""
        if self._connector is not None:
            self._connector.request_finished(seq)
        self.remove_sequence(seq)

    def transition(self, seq: SchedulerSequence, new_state: type['StateBase']) -> None:
        self._seq_manager.update_sequence_status(seq, new_state.status)
        seq.set_state(new_state(seq, self))

    def assert_allocated(self, seq: SchedulerSequence) -> None:
        num_required_blocks = self._block_manager.num_required_blocks(seq)
        assert seq.num_blocks >= num_required_blocks
        if self._is_ssm:
            assert seq.logical_state >= 0

    def release_paging_resources(self, seq: SchedulerSequence) -> None:
        """Release blocks and state without changing sequence status."""
        if self._hot_swa is not None:
            if not seq.prefix_cache.swa_prefill_inflight and seq.num_history_ids >= seq.prefix_cache.swa_write_floor:
                self._hot_swa.finish(seq)
            self._hot_swa.release_restore(seq)
            pc = seq.prefix_cache
            pc.swa_replica_step = pc.swa_committed_step = 0
            pc.swa_inflight_tokens = 0
        if self._hot_swa is not None or getattr(seq.prefix_cache, 'swa_prefill_inflight', 0):
            seq.prefix_cache.reset_swa_prefill()
        # Remote block-only replay can be enabled without a local trie.
        if getattr(seq.prefix_cache, 'swa_write_floor', 0):
            pc = seq.prefix_cache
            pc.swa_kv_floor = pc.swa_write_floor = pc.swa_decoder_start = 0
        if self._prefix_cache_enabled:
            self._state_checkpoints.discard_save(seq)
            self._state_checkpoints.unpin_restore(seq)
            seq.prefix_cache.restore.clear()
            seq.prefix_cache.trie_cursor = None
            seq.prefix_cache.match_start_step = -1
            seq.prefix_cache.recompute_overlap.clear_tracking()
        # Recompute releases local ownership, not the current request's
        # already accepted prompt-cache usage.
        if not seq.prefix_cache.suppress_match_stats:
            seq.cached_tokens = 0
        seq.kv_token_limit = None
        if seq.num_blocks > 0:
            if self.defer_pd_block_release(seq):
                seq.logical_blocks.reset()
            else:
                self._block_manager.free(seq)
        if seq.logical_state >= 0:
            if isinstance(self._state_manager, StateManager) and not self.can_release_blocks(seq):
                # Keep legacy state alive for the same forward that still owns its KV pages.
                self._state_manager.retain_state(seq.logical_state)
                self._pd_deferred_states.setdefault(seq.pd_forward_id, deque()).append(seq.logical_state)
            self._state_manager.free(seq)
        seq.pd_forward_id = 0
        seq.set_step(0)

    def disable_connector(self) -> None:
        self._connector = None


class StateBase:
    status = None
    _registry = dict()

    def __init_subclass__(cls, **kargs) -> None:
        super().__init_subclass__(**kargs)
        if cls.status:
            cls._registry[cls.status] = cls

    @classmethod
    def build(cls, lifecycle: SequenceLifecycle, seq: 'SchedulerSequence', status: MessageStatus) -> 'StateBase':
        """Build sequence state."""
        if status not in cls._registry:
            raise NotImplementedError(f'Unsupported status {status} for building seq state.')
        return cls._registry[status](seq, lifecycle)

    def __init__(self, seq: SchedulerSequence, lifecycle: SequenceLifecycle):
        self.seq = seq
        self.lifecycle = lifecycle

    def to_state(self, new_state):
        """Transition to a new state."""
        self.lifecycle.transition(self.seq, new_state)

    def evict(self):
        """Evict the state."""
        raise NotImplementedError(f'evict not implemented for state {self.status}')

    def activate(self):
        """Activate the state."""
        raise NotImplementedError(f'activate not implemented for state {self.status}')

    def deactivate(self):
        """Deactivate the state."""
        raise NotImplementedError(f'deactivate not implemented for state {self.status}')

    def finish(self):
        """Finish the state."""
        raise NotImplementedError(f'finish not implemented for state {self.status}')

    def stop(self):
        """Stop the state."""
        self.to_state(StoppedState)

    def can_release_blocks(self) -> bool:
        return self.lifecycle.can_release_blocks(self.seq)

    def release_paging_resources(self):
        """Release blocks and state without changing sequence status."""
        self.lifecycle.release_paging_resources(self.seq)

    def begin_remote_load(self):
        raise NotImplementedError(f'begin_remote_load not implemented for state {self.status}')

    def finish_remote_load(self):
        raise NotImplementedError(f'finish_remote_load not implemented for state {self.status}')

    def begin_multimodal_load(self):
        raise NotImplementedError(f'begin_multimodal_load not implemented for state {self.status}')


class WaitingState(StateBase):
    """State for waiting sequences."""
    status = MessageStatus.WAITING

    def activate(self):
        """From WAITING to READY."""
        self.lifecycle.assert_allocated(self.seq)
        self.to_state(ReadyState)

    def evict(self):
        self.to_state(WaitingState)

    def begin_remote_load(self):
        """Protect allocated destinations until every TP rank completes."""
        self.to_state(RemoteLoadingState)

    def begin_multimodal_load(self):
        self.release_paging_resources()
        self.to_state(MultimodalLoadingState)


class MultimodalLoadingState(StateBase):
    """Wait for frontend preprocessing without retaining GPU paging
    resources."""
    status = MessageStatus.WAITING_FOR_MULTIMODALS

    def activate(self):
        self.to_state(WaitingState)


class RemoteLoadingState(StateBase):
    """Sequence with an asynchronous external write into its KV blocks."""

    status = MessageStatus.WAITING_FOR_REMOTE_KVS

    def finish_remote_load(self):
        self.to_state(WaitingState)


class ReadyState(StateBase):
    """State for ready sequences."""
    status = MessageStatus.READY

    def activate(self):
        """From READY to RUNNING."""
        self.to_state(RunningState)

    def evict(self):
        # clean up meta before evict
        self.seq.cleanup()
        self.to_state(WaitingState)


class StoppedState(StateBase):
    """State for stopped sequences."""
    status = MessageStatus.STOPPED

    def activate(self):
        """From STOPPED to WAITING."""
        assert self.seq.num_token_ids > 0
        self.to_state(WaitingState)

    def evict(self):
        self.to_state(StoppedState)


class RunningState(StateBase):
    """State for running sequences."""
    status = MessageStatus.RUNNING

    def deactivate(self):
        self.to_state(ReadyState)

    def finish(self):
        if self.seq.preserve_cache:
            self.to_state(ToBeMigratedState)
        else:
            self.to_state(StoppedState)


class ToBeMigratedState(StateBase):
    """State for to be migrated sequences."""
    status = MessageStatus.TO_BE_MIGRATED

    def finish(self):
        self.to_state(StoppedState)


class MigrationWaitingState(StateBase):
    """State for migration waiting sequences."""
    status = MessageStatus.MIGRATION_WAITING

    def activate(self):
        self.to_state(MigrationReadyState)

    def evict(self):
        self.to_state(MigrationWaitingState)


class MigrationReadyState(StateBase):
    """State for migration ready sequences."""
    status = MessageStatus.MIGRATION_READY

    def activate(self):
        self.to_state(MigrationRunningState)

    def evict(self):
        self.to_state(MigrationWaitingState)


class MigrationDoneState(StateBase):
    """State for migration done sequences."""
    status = MessageStatus.MIGRATION_DONE

    def activate(self):
        self.to_state(ReadyState if self.seq.pd_decode_pending else WaitingState)

    def finish(self):
        self.to_state(WaitingState)


class MigrationRunningState(StateBase):
    """State for migration running sequences."""
    status = MessageStatus.MIGRATION_RUNNING

    def deactivate(self):
        self.to_state(MigrationDoneState)

    def finish(self):
        self.to_state(MigrationDoneState)
