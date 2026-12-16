#!/usr/bin/env python3
"""Scheduler hot-path allocator overhead guard (unified block pool goal: perf
>= 97%).

Times the per-step KV page alloc/free traffic of ``LogicalAllocator`` (the scheduler
process runs it on the CPU critical path) against the pre-unified-pool implementation
(``_LegacyLogicalAllocator``: verbatim main @ 3ce1cb11).

Exit status 1 when a shape exceeds its ratio budget. The decode step is the per-step
critical path and must stay within ``--max-ratio`` (default 1.10) of legacy. The two
micro shapes (one request admission with a 64-page prefix hit; one 8-page alloc+free)
pay a fixed numpy-dispatch floor for the exact per-page holder ledger that legacy did
not keep (legacy ~19 dispatches vs pooled ~45 per alloc8+free8); their budgets pin the
measured floor with ~10% headroom so further hot-path regressions still fail here.
Their absolute cost is sub-millisecond per request (see GOAL_TRACKING.md R1).
"""
import argparse
import time

import numpy as np

from lmdeploy.pytorch.paging.block_manager.base_block_manager import LogicalAllocator
from lmdeploy.pytorch.paging.block_pool.contracts import HolderRef

# Per-shape ratio budgets (pooled / legacy); the decode step keeps --max-ratio.
MICRO_SHAPE_MAX_RATIO = {'prefill_prefix64_private16': 10.5, 'alloc_free_8': 6.0}


class _LegacyLogicalMemory:
    def __init__(self, num_blocks):
        self.phy_map = np.zeros(num_blocks, dtype=np.int64)
        self.ref_count = np.zeros((num_blocks, ), dtype=np.int64)
        self.access_time = np.zeros((num_blocks, ), dtype=np.int64)


class _LegacyPhysicalAllocator:
    def __init__(self, num_blocks, offset=0):
        self._num_blocks = num_blocks
        self._free_blocks = np.arange(num_blocks, dtype=np.int64) + offset
        self._free_count = num_blocks

    def allocate(self, num_blocks):
        num_used = self._num_blocks - self._free_count
        blocks = self._free_blocks[num_used:num_used + num_blocks]
        self._free_count -= num_blocks
        return blocks

    def free(self, blocks):
        num_used = self._num_blocks - self._free_count
        self._free_blocks[num_used - len(blocks):num_used] = blocks
        self._free_count += len(blocks)

    def get_num_free_blocks(self):
        return self._free_count


class _LegacyLogicalAllocator:
    """``LogicalAllocator`` exactly as of main @ 3ce1cb11 (GPU side only
    matters here)."""

    def __init__(self, num_cpu_blocks, num_gpu_blocks, num_gpu_reserved=0):
        self._log_mem = _LegacyLogicalMemory(num_cpu_blocks + num_gpu_blocks)
        self._cpu_mem_offset = num_gpu_blocks
        num_gpu_blocks -= num_gpu_reserved
        self._gpu_allocator = _LegacyPhysicalAllocator(num_gpu_blocks, num_gpu_reserved)
        self._cpu_allocator = _LegacyPhysicalAllocator(num_cpu_blocks, self._cpu_mem_offset)
        num_blocks = self._log_mem.phy_map.shape[0]
        self._num_blocks = num_blocks
        self._free_blocks = np.arange(num_blocks)
        self._free_count = num_blocks

    def allocate(self, num_blocks, device='gpu'):
        phy_allocator = self._gpu_allocator if device == 'gpu' else self._cpu_allocator
        if self._free_count >= num_blocks and phy_allocator.get_num_free_blocks() >= num_blocks:
            num_used = self._num_blocks - self._free_count
            blocks = self._free_blocks[num_used:num_used + num_blocks]
            phy_blocks = phy_allocator.allocate(num_blocks)
            self._log_mem.phy_map.put(blocks, phy_blocks)
            self._log_mem.ref_count.put(blocks, 1)
            self.update_access_time(blocks)
            self._free_count -= num_blocks
            return blocks.copy()
        raise MemoryError('No enough free memory blocks.')

    def free(self, blocks):
        self.add_ref_count(blocks, -1)
        self.update_access_time(blocks)
        ref_count = self._log_mem.ref_count[blocks]
        freed_blocks = blocks[ref_count == 0]
        if len(freed_blocks) <= 0:
            return
        num_used = self._num_blocks - self._free_count
        self._free_blocks[num_used - len(freed_blocks):num_used] = freed_blocks
        self._free_count += len(freed_blocks)
        phy_blocks = self._log_mem.phy_map[freed_blocks]
        gpu_blocks = phy_blocks[phy_blocks < self._cpu_mem_offset]
        if len(gpu_blocks) > 0:
            self._gpu_allocator.free(gpu_blocks)

    def add_ref_count(self, blocks, value):
        np.add.at(self._log_mem.ref_count, blocks, value)

    def update_access_time(self, blocks):
        self._log_mem.access_time[blocks] = time.perf_counter()


def _time(fn, repeat):
    fn()
    best = float('inf')
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best * 1e6


def decode_step(allocator, batch):
    blocks = [allocator.allocate(1, 'gpu') for _ in range(batch)]
    for block in blocks:
        allocator.free(block)


def prefill_with_prefix(allocator, prefix_blocks, private_blocks, *, legacy=True):
    """Admit one prefill sharing ``prefix_blocks`` trie pages plus fresh
    private pages.

    ``legacy=True`` exercises the bare (holder-less) API; ``legacy=False`` the
    holder-explicit API the scheduler uses (owner seq, trie, a matching seq).
    """
    if not legacy:
        owner, matcher, trie = HolderRef('seq', 1), HolderRef('seq', 2), HolderRef('trie', 0)
        shared = allocator.allocate(prefix_blocks, 'gpu', holder=owner)
        allocator.add_ref_count(shared, 1, holder=trie)
        allocator.free(shared, holder=owner)
        allocator.add_ref_count(shared, 1, holder=matcher)
        fresh = allocator.allocate(private_blocks, 'gpu', holder=matcher)
        allocator.free(fresh, holder=matcher)
        allocator.free(shared, holder=matcher)
        allocator.free(shared, holder=trie)
        return
    shared = allocator.allocate(prefix_blocks, 'gpu')
    allocator.add_ref_count(shared, 1)  # trie reference
    allocator.free(shared)  # sequence keeps a reference; trie holds the other
    allocator.add_ref_count(shared, 1)  # a second sequence matches the prefix
    fresh = allocator.allocate(private_blocks, 'gpu')
    allocator.free(fresh)
    allocator.add_ref_count(shared, -1)
    allocator.free(shared)  # trie eviction frees the last reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-blocks', type=int, default=8192)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--max-ratio', type=float, default=1.10)
    args = parser.parse_args()
    cases = {
        f'decode_step_b{args.batch}': (lambda a: decode_step(a, args.batch), args.max_ratio),
        'prefill_prefix64_private16': (lambda a: prefill_with_prefix(a, 64, 16), None),
        'alloc_free_8': (lambda a: a.free(a.allocate(8, 'gpu')), None),
    }
    failed = False
    print(f'{"case":<28}{"legacy us":>12}{"pooled us":>12}{"delta us":>10}{"ratio":>8}{"budget":>8}')
    for name, (fn, budget) in cases.items():
        budget = budget if budget is not None else MICRO_SHAPE_MAX_RATIO[name]
        legacy = _LegacyLogicalAllocator(0, args.num_blocks, 1)
        pooled = LogicalAllocator(0, args.num_blocks, 1)
        legacy_us = _time(lambda: fn(legacy), args.repeat)
        pooled_us = _time(lambda: fn(pooled), args.repeat)
        ratio = pooled_us / legacy_us
        failed |= ratio > budget
        print(f'{name:<28}{legacy_us:>12.1f}{pooled_us:>12.1f}{pooled_us - legacy_us:>+10.1f}'
              f'{ratio:>8.2f}{budget:>8.2f}')
    print('PASS' if not failed else 'FAIL (a shape exceeded its ratio budget)')
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
