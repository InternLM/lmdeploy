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

    def __init__(self, allocator: LogicalAllocator, state_checkpoints: StateCheckpointLifecycle):
        self.allocator = allocator
        self.state_checkpoints = state_checkpoints
        self.leaves: set[Node] = set()
        self.num_evicted_blocks = 0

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

    def _has_reclaimable_ancestor(self, leaf: Node) -> bool:
        """Keep shared checkpoints canonical if pruning cannot free a page."""
        node = leaf.parent
        while node is not None and node.block_id >= 0 and not self.state_checkpoints.is_pinned(node):
            if self.allocator.get_ref_count(node.block_id) == 1:
                return True
            node = node.parent
        return False

    def _try_evict_leaf(self,
                        candidate_heap: list[tuple[float, int, Node]],
                        evicted_blocks: list[int],
                        *, allow_referenced: bool = False) -> tuple[bool, Node | None, int]:
        while len(candidate_heap) > 0:
            _, _, leaf = heapq.heappop(candidate_heap)
            if leaf not in self.leaves:
                continue
            if not self._is_leaf_eviction_candidate(leaf):
                self.leaves.discard(leaf)
                continue
            if self.state_checkpoints.is_pinned(leaf):
                continue
            refs = int(self.allocator.get_ref_count(leaf.block_id))
            if refs != 1 and not allow_referenced:
                continue
            if refs != 1 and leaf.state_checkpoint is not None and not self._has_reclaimable_ancestor(leaf):
                continue
            break
        else:
            return False, None, 0

        evicted_blocks.append(leaf.block_id)
        self.state_checkpoints.release_checkpoint(leaf)
        parent = leaf.parent
        if parent is not None:
            leaf.detach_leaf()
        self.leaves.discard(leaf)
        return True, parent, int(refs == 1)

    def _add_parent_leaf_candidate(self, candidate_heap: list[tuple[float, int, Node]], parent: Node,
                                   *, allow_referenced: bool = False):
        if not self._is_attached_leaf(parent) or parent in self.leaves:
            return
        self.leaves.add(parent)
        if allow_referenced or self.allocator.get_ref_count(parent.block_id) == 1:
            access_time = self.allocator.get_access_time(parent.block_id)
            heapq.heappush(candidate_heap, (access_time, id(parent), parent))

    def can_evict(self, num_blocks: int, projected_refs: dict[int, int]) -> bool:
        """Count reclaimable leaves and ancestors without detaching them."""
        # The order only matters when choosing victims. For feasibility, walk
        # up from each leaf until a sibling, pin or external reference stops us.
        remaining_children = {}
        for leaf in self.leaves:
            if not self._is_leaf_eviction_candidate(leaf):
                continue
            node = leaf
            while not self.state_checkpoints.is_pinned(node):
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
        """Free KV blocks, pruning referenced tails only when normal LRU
        stalls."""
        freed = self._evict(max_num_blocks)
        if freed < max_num_blocks:
            # Recompute can own a tail while its unused ancestors are trie-only.
            # Drop cache refs, not request refs, to make those ancestors leaves.
            freed += self._evict(max_num_blocks - freed, allow_referenced=True)
        return freed

    def _evict(self, max_num_blocks: int, *, allow_referenced: bool = False):
        if max_num_blocks <= 0 or len(self.leaves) == 0:
            return 0

        old_leaf_count = len(self.leaves)
        candidates = [leaf for leaf in self.leaves if self._is_leaf_eviction_candidate(leaf)]
        if len(candidates) != old_leaf_count:
            self.leaves.intersection_update(candidates)
            logger.debug('Dropped stale prefix-cache leaf candidates before eviction: old_count=%s new_count=%s',
                         old_leaf_count, len(candidates))
        if len(candidates) == 0:
            return 0

        # A ref count of one means only the trie owns the block.
        candidate_blocks = np.array([leaf.block_id for leaf in candidates])
        ref_counts = self.allocator.get_ref_count(candidate_blocks)
        evictable_indices = (ref_counts >= 1 if allow_referenced else ref_counts == 1).nonzero()[0]
        if len(evictable_indices) == 0:
            return 0

        access_times = self.allocator.get_access_time(candidate_blocks)
        candidate_heap = [(access_times[index], id(candidates[index]), candidates[index])
                          for index in evictable_indices]
        heapq.heapify(candidate_heap)

        evicted_blocks: list[int] = []
        freed = 0
        while len(candidate_heap) > 0 and freed < max_num_blocks:
            removed, parent, num_freed = self._try_evict_leaf(
                candidate_heap, evicted_blocks, allow_referenced=allow_referenced)
            freed += num_freed
            if not removed:
                break
            if parent is None or parent.parent is None:
                # Ignore the adapter root.
                continue
            if len(parent.children) == 0:
                self._add_parent_leaf_candidate(candidate_heap, parent, allow_referenced=allow_referenced)

        if len(evicted_blocks) == 0:
            return 0
        self.allocator.free(np.array(evicted_blocks))
        # A detached cache entry can still have readers. Only freed pages count towards admission.
        self.num_evicted_blocks += len(evicted_blocks)
        return freed
