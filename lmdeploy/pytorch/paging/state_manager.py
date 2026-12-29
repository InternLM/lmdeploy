# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np

from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.messages import SchedulerSequence

from .compact_state import SSMStateManager


class StateAllocator:
    """State allocator."""

    def __init__(self, num_states: int, offset: int = 0):
        self.num_states = num_states
        self._free_states = np.arange(offset, offset + num_states, dtype=np.int64)
        self._free_count = num_states

    def allocate(self):
        """allocate."""
        if self.get_num_free() == 0:
            raise RuntimeError('No free states.')
        alloc_id = self._free_states[-self._free_count]
        self._free_count -= 1
        return alloc_id

    def free(self, state_id: int):
        """free."""
        if self._free_count >= self.num_states:
            raise RuntimeError('All states are free.')
        self._free_count += 1
        self._free_states[-self._free_count] = state_id

    def get_num_free(self):
        return self._free_count


class StateManager:
    """Manage runtime and checkpoint ownership over one elastic state pool.

    Runtime sequence states have a configurable capacity cap so a large prefix
    checkpoint budget cannot starve active requests.  Checkpoint states borrow
    from the same allocator and are evicted by ``BlockTrie`` when runtime slots
    need to be recovered.
    """

    def __init__(self,
                 num_states: int,
                 num_reserved: int = 0,
                 num_runtime_states: int = None,
                 *, separate_checkpoints: bool = False):
        if num_states is None:
            num_states = 1
        self.num_states = num_states
        self.num_reserved = num_reserved
        num_available = max(0, num_states - num_reserved)

        if num_runtime_states is None:
            num_runtime_states = num_available
        num_runtime_states = max(0, min(num_runtime_states, num_available))

        self.num_runtime_states = num_runtime_states
        # A compact checkpoint cannot host a live MTP ring. Prefer these
        # rows for saves, then borrow idle runtime rows as in the shared pool.
        runtime = num_runtime_states if separate_checkpoints else num_available
        self.allocator = StateAllocator(runtime, offset=num_reserved)
        self.checkpoint_allocator = (StateAllocator(num_available - runtime, offset=num_reserved + runtime)
                                     if separate_checkpoints else None)
        # A dispatched checkpoint copy can outlive its source sequence.
        self._runtime_state_refs: dict[int, int] = {}
        self._checkpoint_states: set[int] = set()

    def is_allocated(self, seq: SchedulerSequence):
        """Check if a sequence is allocated."""
        return seq.logical_state >= 0

    def allocate_state(self):
        """Allocate one state-cache slot for an active sequence."""
        if self.get_num_free_runtime() <= 0:
            raise RuntimeError('No free states.')
        state_id = int(self.allocator.allocate())
        self._runtime_state_refs[state_id] = 1
        return state_id

    def retain_state(self, state_id: int):
        """Keep a runtime source allocated until its checkpoint copy
        finishes."""
        self._runtime_state_refs[int(state_id)] += 1

    def free_state(self, state_id: int):
        """Release a runtime owner, freeing the slot after its last
        reference."""
        state_id = int(state_id)
        if state_id not in self._runtime_state_refs:
            raise RuntimeError(f'State {state_id} is not a runtime state.')
        self._runtime_state_refs[state_id] -= 1
        if self._runtime_state_refs[state_id] == 0:
            del self._runtime_state_refs[state_id]
            self.allocator.free(state_id)

    def allocate_checkpoint_state(self):
        """Allocate one frozen prefix-cache checkpoint state slot."""
        dedicated = self.checkpoint_allocator
        allocator = dedicated if dedicated is not None and dedicated.get_num_free() else self.allocator
        state_id = int(allocator.allocate())
        self._checkpoint_states.add(state_id)
        return state_id

    def free_checkpoint_state(self, state_id: int):
        """Free one frozen prefix-cache checkpoint state slot."""
        state_id = int(state_id)
        if state_id not in self._checkpoint_states:
            raise RuntimeError(f'State {state_id} is not a checkpoint state.')
        self._checkpoint_states.remove(state_id)
        if self.is_runtime_slot(state_id):
            self.allocator.free(state_id)
        else:
            self.checkpoint_allocator.free(state_id)

    def is_runtime_slot(self, state_id: int) -> bool:
        """Whether evicting this checkpoint can admit a live sequence."""
        return state_id < self.num_reserved + self.allocator.num_states

    def allocate(self, seq: SchedulerSequence):
        """Allocate states for a sequence."""
        if self.is_allocated(seq):
            return None
        seq.logical_state = self.allocate_state()

    def free(self, seq: SchedulerSequence):
        """Free states for a sequence."""
        if not self.is_allocated(seq):
            return None
        self.free_state(seq.logical_state)
        seq.logical_state = -1

    def get_num_free(self):
        """Get num free."""
        dedicated = self.checkpoint_allocator
        return self.allocator.get_num_free() + (dedicated.get_num_free() if dedicated is not None else 0)

    def get_num_free_runtime(self):
        """Get slots still available under the runtime-state cap."""
        return min(self.get_num_free_runtime_slots(), self.allocator.get_num_free())

    def get_num_free_runtime_slots(self):
        """Runtime admission slots, independently of shared pool capacity."""
        return max(0, self.num_runtime_states - len(self._runtime_state_refs))

    def get_num_free_checkpoint(self):
        """Get raw free slots that checkpoint saves may reserve."""
        return self.get_num_free()

    def get_num_runtime_states(self):
        """Get num allocated runtime states."""
        return len(self._runtime_state_refs)

    def get_num_allocated_checkpoint_states(self):
        """Get num allocated checkpoint states."""
        return len(self._checkpoint_states)


def build_state_manager(cache_config: CacheConfig) -> StateManager | SSMStateManager:
    """Select one state owner before allocation; never instantiate both
    pools."""
    if cache_config.compact_state_capacity is not None:
        return SSMStateManager(cache_config.compact_state_capacity)
    # state is different from block, we always reserve one state for system use
    num_reserved = 1
    num_state_caches = cache_config.num_state_caches
    if num_state_caches is None:
        num_state_caches = num_reserved
    else:
        # Store snapshots have a separate allocator over the tail of the same
        # registered pool. Neither runtime nor trie checkpoints may reuse them.
        num_state_caches -= cache_config.num_store_state_caches

    # `num_state_caches` is the number of allocated cache rows, including
    # reserved rows. StateManager subtracts reserved rows internally, so pass
    # the total row count to keep allocatable state ids below num_state_caches.
    # Rows left after reserved rows and explicit checkpoint budget are runtime
    # rows. With ExecutorBase's default sizing this gives max_batches plus one
    # spare runtime row.
    num_runtime_states = num_state_caches - num_reserved - cache_config.prefix_cache_state_budget
    return StateManager(num_state_caches,
                        num_reserved,
                        num_runtime_states=num_runtime_states,
                        separate_checkpoints=bool(cache_config.kda_checkpoint_ring))
