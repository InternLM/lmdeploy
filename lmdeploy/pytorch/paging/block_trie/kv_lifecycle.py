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

    def _is_pinned(self, node: Node) -> bool:
        return self.state_checkpoints.is_pinned(node) or bool(self.hot_swa and self.hot_swa.index.is_pinned(node))

    def _try_evict_leaf(self,
                        candidate_heap: list[tuple[float, int, Node]],
                        evicted_blocks: list[int]) -> tuple[bool, Node | None]:
        while len(candidate_heap) > 0:
            _, _, leaf = heapq.heappop(candidate_heap)
            if leaf not in self.leaves:
                continue
            if not self._is_leaf_eviction_candidate(leaf):
                self.leaves.discard(leaf)
                continue
            if self._is_pinned(leaf):
                continue
            if int(self.allocator.get_ref_count(leaf.block_id)) != 1:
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

    def _add_parent_leaf_candidate(self, candidate_heap: list[tuple[float, int, Node]], parent: Node):
        if not self._is_attached_leaf(parent) or parent in self.leaves:
            return
        self.leaves.add(parent)
        if self.allocator.get_ref_count(parent.block_id) == 1:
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

    def evict_unreferenced_branch(self, root: Node) -> int:
        """Reclaim an idle branch without state checkpoints before replacing
        its KV."""
        pending = [root]
        nodes = []
        while pending:
            node = pending.pop()
            if node.state_checkpoint is not None or int(self.allocator.get_ref_count(node.block_id)) != 1:
                return 0
            nodes.append(node)
            pending.extend(node.children.values())
        for node in reversed(nodes):
            self.leaves.discard(node)
            node.detach_leaf()
        self.allocator.free(np.array([node.block_id for node in nodes], dtype=np.int64))
        return len(nodes)

    def evict(self, max_num_blocks: int):
        """Evict least-recently-used trie-owned KV leaf blocks."""
        if len(self.leaves) == 0:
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
        evictable_indices = (ref_counts == 1).nonzero()[0]
        if len(evictable_indices) == 0:
            return 0

        access_times = self.allocator.get_access_time(candidate_blocks)
        candidate_heap = [(access_times[index], id(candidates[index]), candidates[index])
                          for index in evictable_indices]
        heapq.heapify(candidate_heap)

        evicted_blocks: list[int] = []
        while len(candidate_heap) > 0 and len(evicted_blocks) < max_num_blocks:
            removed, parent = self._try_evict_leaf(candidate_heap, evicted_blocks)
            if not removed:
                break
            if parent is None or parent.parent is None:
                # Ignore the adapter root.
                continue
            if len(parent.children) == 0:
                self._add_parent_leaf_candidate(candidate_heap, parent)

        if len(evicted_blocks) == 0:
            return 0
        self.allocator.free(np.array(evicted_blocks))
        return len(evicted_blocks)
