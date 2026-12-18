# Copyright (c) OpenMMLab. All rights reserved.
import time

import numpy as np

from ...messages import SchedulerSequence
from ..block_pool.contracts import HOLDER_KIND_SEQ, HOLDER_KIND_TRANSFER, HolderRef
from ..block_pool.pool import BlockPool


class LogicalMemory:
    """Logical memory blocks."""

    def __init__(self, num_blocks: int) -> None:
        self._num_blocks = num_blocks

        self.phy_map: np.ndarray = np.zeros(self._num_blocks, dtype=np.int64)
        self.ref_count: np.ndarray = np.zeros((self._num_blocks, ), dtype=np.int64)
        self.access_time: np.ndarray = np.zeros((self._num_blocks, ), dtype=np.int64)

    def get_physical_blocks(self, logical_address: np.ndarray):
        """Get physical address."""
        if isinstance(logical_address, np.ndarray) and len(logical_address) == 0:
            return np.empty((0, ), dtype=np.int64)
        return self.phy_map[logical_address]

    def num_blocks(self):
        """Get num blocks."""
        return self._num_blocks


class PhysicalAllocator:
    """The physical block allocator.

    The allocator won't allocate real memory. It is used to support block manager.
    """

    def __init__(self, num_blocks: int, offset: int = 0):
        self._num_blocks = num_blocks
        self._offset = offset

        self._free_blocks = np.arange(num_blocks, dtype=np.int64) + offset
        self._free_count = num_blocks

    def allocate(self, num_blocks: int):
        """Allocate block from block pool."""
        if self.get_num_free_blocks() >= num_blocks:
            num_used = self._num_blocks - self._free_count
            blocks = self._free_blocks[num_used:num_used + num_blocks]
            self._free_count -= num_blocks
            return blocks
        else:
            raise MemoryError('No enough free memory blocks.')

    def free(self, blocks: np.ndarray):
        """Free block to block pool."""
        freed_blocks = blocks
        num_freed_blocks = len(freed_blocks)
        if num_freed_blocks > 0:
            num_used = self._num_blocks - self._free_count
            self._free_blocks[num_used - num_freed_blocks:num_used] = freed_blocks
            self._free_count += num_freed_blocks
        return freed_blocks

    def get_num_free_blocks(self):
        """Get numbers of free blocks."""
        return self._free_count


class _BlockPoolGPUAdapter:
    """GPU physical allocator view over the unified ``BlockPool``.

    Legacy callers and tests inspect ``allocator.get_phy_allocator('gpu')``.
    This thin adapter forwards the physical allocator interface to the pool
    ledger, whose off-mode free list preserves the exact
    ``PhysicalAllocator`` page-id sequence.
    """

    def __init__(self, block_pool: BlockPool) -> None:
        self._block_pool = block_pool

    def allocate(self, num_blocks: int):
        """Allocate GPU pages from the pool for the anonymous seq holder."""
        return self._block_pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), self._block_pool.kv_family, num_blocks)

    def free(self, blocks: np.ndarray):
        """Release GPU pages held by the anonymous seq holder."""
        blocks = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if len(blocks) == 0:
            return blocks
        return self._block_pool.release(HolderRef(HOLDER_KIND_SEQ, 0), blocks)

    def get_num_free_blocks(self):
        """Get numbers of free blocks."""
        return self._block_pool.num_free(self._block_pool.kv_family)


class LogicalAllocator:
    """The logical block allocator."""

    def __init__(self, num_cpu_blocks: int, num_gpu_blocks: int, num_gpu_reserved: int = 0, *,
                 block_pool: BlockPool | None = None) -> None:
        self._log_mem = LogicalMemory(num_cpu_blocks + num_gpu_blocks)

        self._cpu_mem_offset = num_gpu_blocks
        self._cpu_allocator = PhysicalAllocator(num_cpu_blocks, self._cpu_mem_offset)

        self._block_pool = block_pool if block_pool is not None else BlockPool.for_off_mode(
            num_gpu_blocks, num_gpu_reserved)
        self._gpu_allocator = _BlockPoolGPUAdapter(self._block_pool)

        num_blocks = self._log_mem.num_blocks()
        self._num_blocks = num_blocks
        self._free_blocks = np.arange(num_blocks)
        self._free_count = num_blocks

    @property
    def block_pool(self) -> BlockPool:
        """The unified occupancy ledger backing GPU pages."""
        return self._block_pool

    def get_phy_allocator(self, device: str):
        """Get allocator."""
        if device == 'gpu':
            return self._gpu_allocator
        elif device == 'cpu':
            return self._cpu_allocator
        else:
            raise ValueError(f'Unsupported device: {device}')

    def allocate(self, num_blocks: int, device: str = 'gpu', *, holder: HolderRef | None = None):
        """Allocate logical blocks."""
        if num_blocks == 0:
            return np.empty((0, ), dtype=np.int64)
        if device == 'gpu' and num_blocks == 1:
            # Scalar GPU fast path (scheduler decode step).
            pool = self._block_pool
            if self._free_count < 1 or pool.num_free(pool.kv_family) < 1:
                raise MemoryError('No enough free memory blocks.')
            num_used = self._num_blocks - self._free_count
            block = self._free_blocks[num_used]
            phy_blocks = pool.reserve(holder if holder is not None else HolderRef(HOLDER_KIND_SEQ, 0),
                                      pool.kv_family, 1)
            self._log_mem.phy_map[block] = phy_blocks[0]
            self._log_mem.ref_count[block] = 1
            self._log_mem.access_time[block] = time.perf_counter()
            self._free_count -= 1
            return np.array([int(block)], dtype=np.int64)
        logical_enable = self.get_num_free_blocks() >= num_blocks
        if device == 'gpu':
            pool = self._block_pool
            physical_enable = pool.num_free(pool.kv_family) >= num_blocks
            if not (logical_enable and physical_enable):
                raise MemoryError('No enough free memory blocks.')
            num_used = self._num_blocks - self._free_count
            blocks = self._free_blocks[num_used:num_used + num_blocks]
            phy_blocks = pool.reserve(holder if holder is not None else HolderRef(HOLDER_KIND_SEQ, 0),
                                      pool.kv_family, num_blocks)
        else:
            phy_allocator = self.get_phy_allocator(device)
            physical_enable = phy_allocator.get_num_free_blocks() >= num_blocks
            if not (logical_enable and physical_enable):
                raise MemoryError('No enough free memory blocks.')
            num_used = self._num_blocks - self._free_count
            blocks = self._free_blocks[num_used:num_used + num_blocks]
            phy_blocks = phy_allocator.allocate(num_blocks)
        self._log_mem.phy_map.put(blocks, phy_blocks)
        self._log_mem.ref_count.put(blocks, 1)
        self.update_access_time(blocks)
        self._free_count -= num_blocks
        return blocks.copy()

    def free(self, blocks: np.ndarray, *, holder: HolderRef | None = None):
        """Free logical block."""
        blocks_arr = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if len(blocks_arr) == 0:
            return
        if len(blocks_arr) == 1:
            # Scalar fast path (scheduler hot path).
            block = int(blocks_arr[0])
            phy = int(self._log_mem.phy_map[block])
            if phy < self._cpu_mem_offset:
                pages = np.array([phy], dtype=np.int64)
                if holder is not None:
                    self._block_pool.release(holder, pages)
                else:
                    self._block_pool.release_any_seq(pages)
            self._log_mem.ref_count[block] -= 1
            self._log_mem.access_time[block] = time.perf_counter()
            if int(self._log_mem.ref_count[block]) == 0:
                num_used = self._num_blocks - self._free_count
                self._free_blocks[num_used - 1] = block
                self._free_count += 1
                if phy >= self._cpu_mem_offset:
                    self._cpu_allocator.free(blocks_arr)
            return

        # Drop pool references of GPU-resident pages before mutating ref_count
        # so an invalid holder raises atomically without ledger drift.
        phy_blocks = self.get_physical_blocks(blocks_arr)
        gpu_phys = phy_blocks[phy_blocks < self._cpu_mem_offset]
        # Logical ids are unique iff the mapped GPU pages are unique (the
        # pool's live pages are a bijection), so the dup scan can be shared
        # with the ref_count update below.
        has_dup = len(blocks_arr) > 1 and len(set(blocks_arr.tolist())) != len(blocks_arr)
        if len(gpu_phys) > 0:
            if holder is not None:
                self._block_pool.release(holder, gpu_phys, unique=not has_dup)
            else:
                self._block_pool.release_any_seq(gpu_phys, unique=not has_dup)

        if has_dup:
            np.add.at(self._log_mem.ref_count, blocks_arr, -1)
        else:
            self._log_mem.ref_count[blocks_arr] -= 1
        self.update_access_time(blocks_arr)
        ref_count = self.get_ref_count(blocks_arr)
        if not has_dup:
            freed_blocks = blocks_arr[ref_count == 0]
        else:
            # A duplicated logical id hits zero once; it must return to the
            # logical free list exactly once.
            seen: set[int] = set()
            freed_blocks = np.array([
                int(block_id)
                for block_id, count in zip(blocks_arr, ref_count)
                if count == 0 and not (int(block_id) in seen or seen.add(int(block_id)))
            ], dtype=np.int64)
        num_freed_blocks = len(freed_blocks)
        if num_freed_blocks <= 0:
            return

        # free logical
        num_used = self._num_blocks - self._free_count
        self._free_blocks[num_used - num_freed_blocks:num_used] = freed_blocks
        self._free_count += num_freed_blocks

        # free physical; GPU pages were already returned by the pool above.
        cpu_mask = phy_blocks >= self._cpu_mem_offset
        if cpu_mask.any():
            freed_phy = phy_blocks[ref_count == 0] if not has_dup else self.get_physical_blocks(freed_blocks)
            cpu_blocks = freed_phy[cpu_mask[ref_count == 0] if not has_dup
                                   else freed_phy >= self._cpu_mem_offset]
            if len(cpu_blocks) > 0:
                self._cpu_allocator.free(cpu_blocks)

    def get_num_free_blocks(self):
        """Get numbers of free blocks."""
        return self._free_count

    def get_physical_blocks(self, blocks: np.ndarray):
        """Get physical address."""
        return self._log_mem.get_physical_blocks(blocks)

    def get_ref_count(self, blocks: np.ndarray):
        """Get ref count."""
        return self._log_mem.ref_count[blocks]

    def add_ref_count(self, blocks: np.ndarray, value: int | np.ndarray, *, holder: HolderRef | None = None):
        """Update ref count."""
        self._sync_pool_refs(blocks, value, holder=holder)
        blocks_arr = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if len(blocks_arr) > 1 and len(set(blocks_arr.tolist())) == len(blocks_arr):
            if np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0):
                self._log_mem.ref_count[blocks_arr] += int(value)
                return
            values = np.asarray(value).reshape(-1)
            if len(values) == len(blocks_arr):
                self._log_mem.ref_count[blocks_arr] += values
                return
        np.add.at(self._log_mem.ref_count, blocks_arr, value)
    def _sync_pool_refs(self, blocks: np.ndarray, value: int | np.ndarray, *,
                        holder: HolderRef | None) -> None:
        """Mirror logical ref changes of GPU-resident blocks into the pool."""
        blocks_arr = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if len(blocks_arr) == 0:
            return
        phy_blocks = self.get_physical_blocks(blocks_arr)
        gpu_mask = phy_blocks < self._cpu_mem_offset
        if not np.any(gpu_mask):
            return
        gpu_phys = phy_blocks[gpu_mask]
        pool = self._block_pool
        pool_holder = holder if holder is not None else HolderRef(HOLDER_KIND_SEQ, 0)
        if np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0):
            v = int(value)
            if v == 1:
                pool.retain(pool_holder, gpu_phys)
            elif v == -1:
                if holder is None:
                    pool.release_any_seq(gpu_phys)
                else:
                    pool.release(holder, gpu_phys)
            elif v > 1:
                pool.retain(pool_holder, np.repeat(gpu_phys, v))
            elif v < 0:
                refs = np.repeat(gpu_phys, -v)
                if holder is not None:
                    pool.release(holder, refs)
                else:
                    pool.release_any_seq(refs)
            return
        values = np.asarray(value).reshape(-1)
        for phy, dv in zip(gpu_phys, values[gpu_mask]):
            dv = int(dv)
            if dv > 0:
                pool.retain(pool_holder, np.full(dv, phy, dtype=np.int64))
            elif dv < 0:
                refs = np.full(-dv, phy, dtype=np.int64)
                if holder is not None:
                    pool.release(holder, refs)
                else:
                    pool.release_any_seq(refs)

    def release_gpu_physical(self, phy_blocks: np.ndarray, *, holder: HolderRef | None = None) -> np.ndarray:
        """Release GPU pages through the pool on behalf of one holder."""
        phy_blocks = np.asarray(phy_blocks, dtype=np.int64).reshape(-1)
        if len(phy_blocks) == 0:
            return phy_blocks
        if holder is not None:
            return self._block_pool.release(holder, phy_blocks)
        return self._block_pool.release_any_seq(phy_blocks)

    def reserve_gpu_physical(self, num_blocks: int, *, holder: HolderRef | None = None) -> np.ndarray:
        """Reserve GPU pages through the pool on behalf of one holder."""
        pool = self._block_pool
        return pool.reserve(holder if holder is not None else HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family,
                            num_blocks)

    def get_access_time(self, blocks: np.ndarray):
        """Get access time."""
        return self._log_mem.access_time[blocks]

    def update_access_time(self, blocks: np.ndarray):
        """Update access time."""
        now = time.perf_counter()
        self._log_mem.access_time[blocks] = now

    def cpu_mem_offset(self):
        """Get cpu mem offset in unified physical memory."""
        return self._cpu_mem_offset

    def count_cpu_blocks(self, blocks: np.ndarray):
        """Count cpu blocks."""
        phy_blocks = self.get_physical_blocks(blocks)
        return np.count_nonzero(phy_blocks >= self.cpu_mem_offset())

    def count_gpu_blocks(self, blocks: np.ndarray):
        """Count gpu blocks."""
        phy_blocks = self.get_physical_blocks(blocks)
        return np.count_nonzero(phy_blocks < self.cpu_mem_offset())

    def update_phy_map(self, log_blocks: np.ndarray, phy_blocks: np.ndarray):
        """Update physical map."""
        assert len(phy_blocks) == len(log_blocks)
        self._log_mem.phy_map.put(log_blocks, phy_blocks)

    def on_device(self, blocks: np.ndarray, device: str):
        """Blocks on given device."""
        if len(blocks) == 0:
            return False

        # TODO: check all blocks
        cpu_mem_offset = self.cpu_mem_offset()

        phy_blocks = self.get_physical_blocks(blocks[:1])
        if phy_blocks[0] < cpu_mem_offset:
            phy_device = 'gpu'
        else:
            phy_device = 'cpu'
        return device == phy_device


BlockTable = np.ndarray


class BaseBlockManager:
    """ABC of block manager.

    Args:
        num_gpu_blocks (int): number of gpu blocks.
        num_cpu_blocks (int): number of cpu blocks.
    """

    def __init__(self, num_gpu_blocks: int, num_cpu_blocks: int, num_gpu_reserved: int = 0,
                 block_pool: BlockPool | None = None) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks

        self.allocator = LogicalAllocator(num_cpu_blocks, num_gpu_blocks, num_gpu_reserved, block_pool=block_pool)

        self.block_tables: dict[int, BlockTable] = {}

    @property
    def block_pool(self) -> BlockPool:
        """The unified occupancy ledger backing GPU pages."""
        return self.allocator.block_pool

    @classmethod
    def num_required_blocks(cls, obj: SchedulerSequence, prealloc_size: int = 0):
        """Get num required blocks."""
        raise NotImplementedError('Not implemented.')

    def can_allocate(self, msg: SchedulerSequence, prealloc_size: int = 0):
        """Return if physical block can be allocated for given message."""
        raise NotImplementedError('Not implemented.')

    def allocate_msg(self, msg: SchedulerSequence, prealloc_size: int = 0):
        """Allocate physical blocks for given message according to logical
        blocks."""
        raise NotImplementedError('Not implemented.')

    def free(self, msg: SchedulerSequence):
        """Free all physical blocks allocated for the session."""
        raise NotImplementedError('Not implemented.')

    def truncate(self, msg: SchedulerSequence, target_num_blocks: int) -> np.ndarray:
        """Release the logical-block suffix after ``target_num_blocks``.

        The scheduler calls this to roll back blocks appended tentatively, for example when an external KV load fails or
        is cancelled, or when a tentative prefix-cache match is rejected. Callers restore the related token and prefix-
        cache state separately.
        """
        logical_blocks = msg.logical_blocks
        if target_num_blocks < 0 or target_num_blocks > len(logical_blocks):
            raise ValueError(
                f'target_num_blocks must be in [0, {len(logical_blocks)}], '
                f'got {target_num_blocks}')
        # Detach the suffix from LogicalTokenBlocks' reusable backing array so
        # the returned IDs stay valid after later allocations overwrite it.
        released = np.asarray(
            logical_blocks.get_real_blocks()[target_num_blocks:],
            dtype=np.int64,
        ).copy()
        if len(released) > 0:
            self.allocator.free(released, holder=HolderRef(HOLDER_KIND_SEQ, msg.seq_id))
        logical_blocks.resize(target_num_blocks)
        return released

    def try_swap_out(self, msg: SchedulerSequence):
        """Try swap msg out."""
        raise NotImplementedError('Not implemented.')

    def try_swap_in(self, msg: SchedulerSequence):
        """Try swap msg in."""
        raise NotImplementedError('Not implemented.')

    def get_block_table(self, msg: SchedulerSequence):
        """Get the block table of given msg.

        Args:
            msg (SchedulerSequence): The msg to get block table.
        """
        logical_blocks = msg.logical_blocks
        return self.allocator.get_physical_blocks(logical_blocks.get_real_blocks())

    def resolve_gpu_block_offsets(self, logical_block_ids: np.ndarray):
        """Resolve allocated logical ids to resident GPU block offsets."""
        allocator = self.allocator
        num_logical_blocks = self.num_gpu_blocks + self.num_cpu_blocks
        if np.any(logical_block_ids < 0) or np.any(logical_block_ids >= num_logical_blocks):
            raise ValueError('logical_block_ids contains an out-of-range allocator id.')
        if np.any(allocator.get_ref_count(logical_block_ids) <= 0):
            raise ValueError('logical_block_ids contains an unallocated allocator id.')

        block_offsets = allocator.get_physical_blocks(logical_block_ids)
        if np.any(block_offsets < 0) or np.any(block_offsets >= self.num_gpu_blocks):
            raise ValueError('logical_block_ids contains a block that is not GPU-resident.')
        return block_offsets

    def pin_logical_blocks(self, logical_block_ids: np.ndarray, *, holder: HolderRef | None = None) -> None:
        """Keep GPU pages alive while an asynchronous reader owns them."""
        if len(logical_block_ids) > 0:
            # A sequence may be freed before an external save finishes reading
            # its KV pages. This extra reference prevents reuse or swapping.
            self.allocator.add_ref_count(logical_block_ids, 1,
                                         holder=holder if holder is not None else HolderRef(HOLDER_KIND_TRANSFER, 0))

    def release_logical_blocks(self, logical_block_ids: np.ndarray, *, holder: HolderRef | None = None) -> None:
        """Release one asynchronous ownership reference."""
        if len(logical_block_ids) > 0:
            self.allocator.free(
                logical_block_ids, holder=holder if holder is not None else HolderRef(HOLDER_KIND_TRANSFER, 0))

    def allocate(self, data: SchedulerSequence, prealloc_size: int = 0):
        """Allocate stuff."""
        return self.allocate_msg(data, prealloc_size)

    def get_num_free_gpu_blocks(self) -> int:
        """Get number of free gpu blocks."""
        block_pool = self.allocator.block_pool
        return block_pool.num_free(block_pool.kv_family)

    def get_num_free_cpu_blocks(self) -> int:
        """Get number of free cpu blocks."""
        return self.allocator.get_phy_allocator('cpu').get_num_free_blocks()

    def on_device(self, msg: SchedulerSequence, device: str):
        allocator = self.allocator
        logical_blocks = msg.logical_blocks
        return allocator.on_device(logical_blocks.get_real_blocks(), device)
