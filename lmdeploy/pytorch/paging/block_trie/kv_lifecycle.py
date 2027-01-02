# Copyright (c) OpenMMLab. All rights reserved.
"""KV-block references and leaf eviction for the prefix-cache trie."""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

import numpy as np

from lmdeploy.utils import get_logger

from .node import Node

if TYPE_CHECKING:
    from ..block_manager.base_block_manager import LogicalAllocator
    from .checkpoint_lifecycle import StateCheckpointLifecycle

logger = get_logger('lmdeploy')


class KVBlockLifecycle:
    """Own trie KV references and the auxiliary leaf-candidate index.

    ``BlockTrie`` decides token identity, collision deduplication, and recompute
    overlap policy. This component applies the resulting reference-count
    transaction and owns eviction. KV eviction depends on the checkpoint
    lifecycle because a pinned state checkpoint prevents its node from being
    detached, while an unpinned checkpoint must be released first.
    """

    def __init__(self, allocator: LogicalAllocator, state_checkpoints: StateCheckpointLifecycle, hot_swa=None):
        self.allocator = allocator
        self.state_checkpoints = state_checkpoints
        self.hot_swa = hot_swa
        self.leaves: set[Node] = set()
        self._evict_heap: list[tuple[float, int, Node]] = []
        self._in_heap: set[Node] = set()

    def clear(self):
        """Clear all leaf tracking and cached eviction heap state."""
        self.leaves.clear()
        self._evict_heap.clear()
        self._in_heap.clear()

    def _push_leaf(self, node: Node):
        if node in self._in_heap:
            return
        access_time = float(self.allocator.get_access_time(node.block_id))
        heapq.heappush(self._evict_heap, (access_time, id(node), node))
        self._in_heap.add(node)

    def begin_path_extension(self, node: Node):
        """Remove a leaf that is about to gain a child."""
        if node.parent is not None and len(node.children) == 0:
            self.leaves.discard(node)

    def commit_path_extension(self,
                              node: Node,
                              ref_blocks: list[int],
                              free_blocks: list[int]):
        """Commit leaf bookkeeping and batched allocator ref changes.

        Each block in ``ref_blocks`` needs one new owner: either the
        trie ref for a fresh node or the sequence ref after collision
        deduplication selected an existing trie block. ``free_blocks`` are
        the fresh sequence blocks replaced by that deduplication.
        """
        if node.parent is not None and len(node.children) == 0:
            self.leaves.add(node)
            self._push_leaf(node)
        if len(ref_blocks) > 0:
            self.allocator.add_ref_count(np.array(ref_blocks), 1)
        if len(free_blocks) > 0:
            self.allocator.free(np.array(free_blocks))

    @classmethod
    def _is_attached_leaf(cls, node: Node):
        return node.is_attached() and len(node.children) == 0

    @classmethod
    def _is_leaf_eviction_candidate(cls, node: Node):
        """Allow stale detached leaves to be pruned from the candidate set."""
        return (node.block_id >= 0 and len(node.children) == 0
                and (node.parent is None or node.is_attached()))

    def _is_pinned(self, node: Node) -> bool:
        return self.state_checkpoints.is_pinned(node) or bool(self.hot_swa and self.hot_swa.index.is_pinned(node))

    def _try_evict_leaf(self,
                        deferred: list[tuple[float, Node]],
                        evicted_blocks: list[int]) -> tuple[bool, Node | None]:
        while self._evict_heap:
            access_time, _, leaf = heapq.heappop(self._evict_heap)
            self._in_heap.discard(leaf)
            if leaf not in self.leaves:
                continue
            if not self._is_leaf_eviction_candidate(leaf):
                self.leaves.discard(leaf)
                continue
            cur_time = float(self.allocator.get_access_time(leaf.block_id))
            if cur_time > access_time:
                heapq.heappush(self._evict_heap, (cur_time, id(leaf), leaf))
                self._in_heap.add(leaf)
                continue
            if self._is_pinned(leaf) or int(self.allocator.get_ref_count(leaf.block_id)) != 1:
                deferred.append((cur_time, leaf))
                continue
            break
        else:
            return False, None

        evicted_blocks.append(leaf.block_id)
        self.state_checkpoints.release_checkpoint(leaf)
        if self.hot_swa is not None:
            self.hot_swa.index.discard(leaf)
        parent = leaf.parent
        if parent is not None:
            leaf.detach_leaf()
        self.leaves.discard(leaf)
        return True, parent

    def _add_parent_leaf_candidate(self, parent: Node):
        if not self._is_attached_leaf(parent):
            return
        self.leaves.add(parent)
        self._push_leaf(parent)

    def can_evict(self, num_blocks: int, projected_refs: dict[int, int]) -> bool:
        """Count reclaimable leaves and ancestors without detaching them."""
        # The order only matters when choosing victims. For feasibility, walk
        # up from each leaf until a sibling, pin or external reference stops us.
        remaining_children = {}
        for leaf in self.leaves:
            if not self._is_leaf_eviction_candidate(leaf):
                continue
            node = leaf
            while not self._is_pinned(node):
                block = node.block_id
                refs = projected_refs.get(block)
                if refs is None:
                    refs = self.allocator.get_ref_count(block)
                if refs != 1:
                    break
                if self.allocator.get_physical_blocks(block) < self.allocator.cpu_mem_offset():
                    num_blocks -= 1
                    if num_blocks <= 0:
                        return True
                node = node.parent
                if node is None or not node.is_attached():
                    break
                remaining_children[node] = remaining_children.get(node, len(node.children)) - 1
                if remaining_children[node]:
                    break
        return False

    def evict(self, max_num_blocks: int):
        """Evict least-recently-used trie-owned KV leaf blocks."""
        if not self.leaves:
            self._evict_heap.clear()
            self._in_heap.clear()
            return 0

        evicted_blocks: list[int] = []
        deferred: list[tuple[float, Node]] = []
        try:
            while self._evict_heap and len(evicted_blocks) < max_num_blocks:
                removed, parent = self._try_evict_leaf(deferred, evicted_blocks)
                if not removed:
                    break
                if parent is None or parent.parent is None:
                    # Ignore the adapter root.
                    continue
                if len(parent.children) == 0:
                    self._add_parent_leaf_candidate(parent)
        finally:
            for cur_time, leaf in deferred:
                if leaf in self.leaves and leaf not in self._in_heap:
                    heapq.heappush(self._evict_heap, (cur_time, id(leaf), leaf))
                    self._in_heap.add(leaf)

        if not evicted_blocks:
            return 0
        self.allocator.free(np.array(evicted_blocks))
        return len(evicted_blocks)
