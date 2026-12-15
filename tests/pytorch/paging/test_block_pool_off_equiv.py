# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C1a L1 off-equivalence anchors for the unified block pool.

Every test anchors that the pool-backed off-mode ledger stays behaviorally
identical to the legacy ``PhysicalAllocator`` bookkeeping (page-id
sequences, free counts, ``MemoryError`` semantics) and that the I5
numerical bidirectional reconciliation (logical ``ref_count`` <-> pool
holders) holds at every boundary of the migrated paths: dense CPU paging,
trie reuse/eviction/clear, the five pin/lease coordinator sites, frozen
checkpoint tails, plus negative injections that must be caught by
``reconcile_logical_allocator`` / ``check_invariants``.
"""
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, MigrationRequest, PDControlRequest, PDHandoff
from lmdeploy.pytorch.disagg.messages import PDTransferResult
from lmdeploy.pytorch.kv_connector import KVConnectorMetadata, KVSaveBlockLease
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.block_manager.base_block_manager import LogicalAllocator, PhysicalAllocator
from lmdeploy.pytorch.paging.block_pool.contracts import (
    HOLDER_KIND_CHECKPOINT, HOLDER_KIND_SEQ, HOLDER_KIND_STORE_UPLOAD, HOLDER_KIND_TRANSFER, HOLDER_KIND_TRIE,
    HolderRef)
from lmdeploy.pytorch.paging.block_pool.pool import BlockPool, _KIND_INDEX, _TOTAL
from lmdeploy.pytorch.paging.pd_coordinator import prompt_digest
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

BLOCK_SIZE = 16


def _make_scheduler(*, num_gpu_blocks=16, num_cpu_blocks=4, prefix_caching=True, window_size=-1, **cache_kwargs):
    cache_config = CacheConfig(max_batches=4,
                               block_size=BLOCK_SIZE,
                               num_cpu_blocks=num_cpu_blocks,
                               num_gpu_blocks=num_gpu_blocks,
                               enable_prefix_caching=prefix_caching,
                               window_size=window_size,
                               **cache_kwargs)
    scheduler_config = SchedulerConfig(max_batches=4, max_session_len=512, max_request_output_len=64,
                                       eviction_type='recompute')
    return Scheduler(scheduler_config=scheduler_config, cache_config=cache_config,
                     seq_meta=SequenceMeta(BLOCK_SIZE, strategy=ARSequenceStrategy()))


def _assert_pool_clean(scheduler):
    """I5 numerical reconciliation plus pool invariants after one step."""
    block_manager = scheduler.block_manager
    pool = block_manager.block_pool
    pool.check_invariants()
    pool.reconcile_logical_allocator(block_manager.allocator)
    return pool


def _pool(scheduler):
    """The scheduler's off-mode occupancy ledger."""
    return scheduler.block_manager.block_pool


def _page_of(block_manager, logical_id):
    """Resolve one logical id to its GPU physical page."""
    return int(block_manager.allocator.get_physical_blocks(np.array([logical_id], dtype=np.int64))[0])


class TestOffModePageIdParity:
    """Off-mode pool free list must replay PhysicalAllocator page ids."""

    def test_alloc_free_realloc_sequence_parity(self):
        num_gpu_blocks, num_cpu_blocks, reserved = 16, 8, 2
        reference = PhysicalAllocator(num_gpu_blocks - reserved, reserved)
        allocator = LogicalAllocator(num_cpu_blocks, num_gpu_blocks, reserved)
        pool = allocator.block_pool
        assert isinstance(pool, BlockPool)
        assert not pool.geometry.unified
        # reserved pages are never handed out and free counts start equal
        assert pool.num_free(pool.kv_family) == num_gpu_blocks - reserved
        assert allocator.get_phy_allocator('gpu').get_num_free_blocks() == reference.get_num_free_blocks()

        live = []
        for seq_id, count in enumerate((3, 2, 5, 1)):
            blocks = allocator.allocate(count, 'gpu', holder=HolderRef(HOLDER_KIND_SEQ, seq_id))
            phy_blocks = allocator.get_physical_blocks(blocks).copy()
            expected = reference.allocate(count).copy()
            assert np.array_equal(phy_blocks, expected)
            assert int(phy_blocks.min()) >= reserved
            live.append((blocks, expected))
            pool.check_invariants()
            pool.reconcile_logical_allocator(allocator)

        # partial free of interleaved batches, then re-allocation: the
        # LIFO-of-batches writeback order must stay bit-identical
        for index in (1, 3):
            blocks, expected = live[index]
            allocator.free(blocks)
            reference.free(expected)
        pool.check_invariants()
        pool.reconcile_logical_allocator(allocator)
        assert pool.num_free(pool.kv_family) == reference.get_num_free_blocks()

        realloc = []
        for count in (2, 1):
            blocks = allocator.allocate(count, 'gpu')
            phy_blocks = allocator.get_physical_blocks(blocks).copy()
            expected = reference.allocate(count).copy()
            assert np.array_equal(phy_blocks, expected)
            realloc.append((blocks, expected))
        pool.reconcile_logical_allocator(allocator)

        for index in (0, 2):
            blocks, expected = live[index]
            allocator.free(blocks)
            reference.free(expected)
        for blocks, expected in realloc:
            allocator.free(blocks)
            reference.free(expected)
        assert pool.num_free(pool.kv_family) == reference.get_num_free_blocks() == num_gpu_blocks - reserved
        pool.check_invariants()
        pool.reconcile_logical_allocator(allocator)

    def test_duplicate_free_returns_logical_id_once(self):
        allocator = LogicalAllocator(0, 4)
        blocks = allocator.allocate(1, 'gpu')
        allocator.add_ref_count(blocks, 1)
        # one logical id dereferenced twice: it must return to the logical
        # free list exactly once (legacy code returned it twice)
        allocator.free(np.concatenate([blocks, blocks]))
        assert int(allocator.get_ref_count(blocks)[0]) == 0
        assert allocator.get_num_free_blocks() == 4
        reallocated = allocator.allocate(1, 'gpu')
        assert int(reallocated[0]) == int(blocks[0])
        allocator.block_pool.check_invariants()
        allocator.block_pool.reconcile_logical_allocator(allocator)

    def test_gpu_cpu_exhaustion_raise_memory_error(self):
        num_gpu_blocks, num_cpu_blocks, reserved = 4, 2, 1
        allocator = LogicalAllocator(num_cpu_blocks, num_gpu_blocks, reserved)
        pool = allocator.block_pool
        allocator.allocate(num_gpu_blocks - reserved, 'gpu')
        allocator.allocate(num_cpu_blocks, 'cpu')
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            allocator.allocate(1, 'gpu')
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            allocator.allocate(1, 'cpu')
        # a failed allocation must leave both ledgers untouched
        assert pool.num_free(pool.kv_family) == 0
        assert allocator.get_num_free_blocks() == 1
        pool.check_invariants()
        pool.reconcile_logical_allocator(allocator)

    def test_logical_gate_blocks_when_logical_ids_scarce(self):
        allocator = LogicalAllocator(num_cpu_blocks=4, num_gpu_blocks=4)
        allocator.allocate(1, 'cpu')
        allocator.allocate(3, 'gpu')
        # Simulate a logical-id leak (pool still has room). The logical gate
        # is the guard the trie.clear ref accounting relies on, so it must
        # hold independently of the pool's free count on both devices.
        allocator._free_count = 0
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            allocator.allocate(1, 'gpu')
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            allocator.allocate(1, 'cpu')

    def test_adapter_tracks_pool_free_count(self):
        allocator = LogicalAllocator(2, 8)
        adapter = allocator.get_phy_allocator('gpu')
        blocks = allocator.allocate(3, 'gpu')
        assert adapter.get_num_free_blocks() == 5
        assert allocator.block_pool.num_free(allocator.block_pool.kv_family) == 5
        adapter.free(blocks)
        assert adapter.get_num_free_blocks() == 8


class TestDenseOffModePaging:
    """CPU paging over the pool ledger with reconciliation after every step."""

    def test_swap_roundtrip_reconciles_every_step(self):
        scheduler = _make_scheduler(num_gpu_blocks=4, num_cpu_blocks=4)
        block_mgr = scheduler.block_manager
        seq_a = scheduler.add_session(0).add_sequence(torch.arange(2 * BLOCK_SIZE))
        block_mgr.allocate(seq_a)
        _assert_pool_clean(scheduler)
        seq_b = scheduler.add_session(1).add_sequence(torch.arange(2 * BLOCK_SIZE) + 100)
        block_mgr.allocate(seq_b)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 0

        success, swap_map = block_mgr.try_swap_out(seq_a)
        assert success and len(swap_map) == 2
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 2
        assert block_mgr.get_num_free_cpu_blocks() == 2
        for block_id in block_mgr.get_block_table(seq_a):
            assert int(block_id) - block_mgr.num_gpu_blocks in swap_map.values()

        success, _ = block_mgr.try_swap_out(seq_b)
        assert success
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 4
        assert block_mgr.get_num_free_cpu_blocks() == 0

        success, swap_map = block_mgr.try_swap_in(seq_a)
        assert success and len(swap_map) == 2
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 2

        # capacity limit: a fresh sequence consumes the remaining GPU pages,
        # so swapping seq_b back in is rejected without mutating any ledger
        seq_c = scheduler.add_session(2).add_sequence(torch.arange(2 * BLOCK_SIZE) + 900)
        block_mgr.allocate(seq_c)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 0
        success, _ = block_mgr.try_swap_in(seq_b)
        assert not success
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 0
        assert block_mgr.get_num_free_cpu_blocks() == 2

    def test_pinned_or_shared_pages_reject_swap_out(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=4)
        block_mgr = scheduler.block_manager
        seq = scheduler.add_session(0).add_sequence(torch.arange(2 * BLOCK_SIZE))
        block_mgr.allocate(seq)
        logical_blocks = seq.logical_blocks.get_real_blocks().copy()
        _assert_pool_clean(scheduler)

        # a transfer pin (asynchronous reader) must block the swap
        block_mgr.pin_logical_blocks(logical_blocks, holder=HolderRef(HOLDER_KIND_TRANSFER, 5))
        _assert_pool_clean(scheduler)
        success, _ = block_mgr.try_swap_out(seq)
        assert not success
        _assert_pool_clean(scheduler)
        block_mgr.release_logical_blocks(logical_blocks, holder=HolderRef(HOLDER_KIND_TRANSFER, 5))
        _assert_pool_clean(scheduler)

        success, _ = block_mgr.try_swap_out(seq)
        assert success
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 8

        # sharing with the trie also pins the pages against swapping
        scheduler.block_trie.allocate(seq)
        _assert_pool_clean(scheduler)
        success, _ = block_mgr.try_swap_out(seq)
        assert not success
        _assert_pool_clean(scheduler)

    def test_window_drop_reuses_sequence_holder(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2, window_size=32)
        block_mgr = scheduler.block_manager
        seq = scheduler.add_session(0).add_sequence(torch.arange(4 * BLOCK_SIZE))
        block_mgr.allocate(seq)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 4

        # advance the history so the window slides: one block is dropped and
        # its page is reused under the same sequence holder
        seq.set_step(4 * BLOCK_SIZE + 1)
        seq.update_token_ids(torch.arange(1) + 200)
        block_mgr.allocate(seq)
        _assert_pool_clean(scheduler)
        assert len(seq.logical_blocks) == 4
        assert block_mgr.get_num_free_gpu_blocks() == 4

        block_mgr.free(seq)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 8


class TestTrieOffEquivalence:
    """Trie reuse, collision dedup, LRU eviction and clear over the pool."""

    def _seed_trie(self, scheduler, tokens):
        block_mgr = scheduler.block_manager
        seq1 = scheduler.add_session(0).add_sequence(tokens)
        block_mgr.allocate(seq1)
        scheduler.block_trie.allocate(seq1)
        trie_blocks = block_mgr.get_block_table(seq1).copy()
        _assert_pool_clean(scheduler)
        return seq1, trie_blocks

    def test_match_and_collision_dedup_share_trie_pages(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        tokens = torch.arange(2 * BLOCK_SIZE)
        seq1, trie_blocks = self._seed_trie(scheduler, tokens)
        for logical_id in trie_blocks:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
            assert int(pool.page_ref_count(phy)) == 2

        # a matched newcomer reuses trie pages under its own seq holder
        seq2 = scheduler.add_session(1).add_sequence(tokens)
        scheduler.block_trie.match(seq2)
        assert seq2.num_history_ids == BLOCK_SIZE
        _assert_pool_clean(scheduler)
        first_phy = _page_of(block_mgr, trie_blocks[0])
        assert int(pool.page_ref_count(first_phy)) == 3

        # collision dedup without a prior match: private duplicates are
        # released under the seq holder and replaced by trie pages
        seq3 = scheduler.add_session(2).add_sequence(tokens)
        block_mgr.allocate(seq3)
        private_pages = block_mgr.get_block_table(seq3).copy()
        _assert_pool_clean(scheduler)
        scheduler.block_trie.allocate(seq3)
        _assert_pool_clean(scheduler)
        assert np.array_equal(block_mgr.get_block_table(seq3), trie_blocks)
        for phy in private_pages:
            assert int(pool.page_ref_count(int(phy))) == 0
        for logical_id in trie_blocks:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
        # block 0 is shared by seq1 + seq2(match) + seq3(dedup) + trie; block 1
        # kept seq2's fresh writable block, so only three holders there
        assert int(pool.page_ref_count(_page_of(block_mgr, trie_blocks[0]))) == 4
        assert int(pool.page_ref_count(_page_of(block_mgr, trie_blocks[1]))) == 3

    def test_lru_eviction_sequence_and_refusal(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        allocator = block_mgr.allocator
        tokens_a = torch.arange(2 * BLOCK_SIZE)
        tokens_b = torch.arange(2 * BLOCK_SIZE) + 500
        seq_a = scheduler.add_session(0).add_sequence(tokens_a)
        block_mgr.allocate(seq_a)
        scheduler.block_trie.allocate(seq_a)
        _assert_pool_clean(scheduler)
        seq_b = scheduler.add_session(1).add_sequence(tokens_b)
        block_mgr.allocate(seq_b)
        scheduler.block_trie.allocate(seq_b)
        _assert_pool_clean(scheduler)
        blocks_a = block_mgr.get_block_table(seq_a).copy()
        blocks_b = block_mgr.get_block_table(seq_b).copy()

        # leaf topology: each chain's last block is its only leaf. Deterministic
        # LRU ages: a1 (1.0) < b1 (2.0) < a0 (3.0) < b0 (4.0)
        allocator.update_access_time(np.concatenate([blocks_a, blocks_b]))
        for logical_id, age in ((blocks_a[0], 3.0), (blocks_a[1], 1.0), (blocks_b[0], 4.0), (blocks_b[1], 2.0)):
            allocator._log_mem.access_time[logical_id] = age

        # a live sequence ref blocks eviction of its branch: only the freed
        # chain is evictable even though b1 is older than a0
        block_mgr.free(seq_a)
        _assert_pool_clean(scheduler)
        assert scheduler.block_trie.evict(1) == 1
        _assert_pool_clean(scheduler)
        assert int(pool.page_ref_count(_page_of(block_mgr, blocks_a[1]))) == 0
        assert int(pool.page_ref_count(_page_of(block_mgr, blocks_a[0]))) == 1
        for logical_id in blocks_b:
            # seq_b still owns its pages (seq + trie) while it is alive
            assert int(pool.page_ref_count(_page_of(block_mgr, logical_id))) == 2

        block_mgr.free(seq_b)
        _assert_pool_clean(scheduler)
        # ``free`` refreshes access times, so re-pin the deterministic LRU
        # order: b1 (2.0) before the promoted parent a0 (3.0) before b0 (4.0)
        for logical_id, age in ((blocks_a[0], 3.0), (blocks_b[0], 4.0), (blocks_b[1], 2.0)):
            allocator._log_mem.access_time[logical_id] = age
        for expected_next in (blocks_b[1], blocks_a[0], blocks_b[0]):
            assert scheduler.block_trie.evict(1) == 1
            _assert_pool_clean(scheduler)
            assert int(pool.page_ref_count(_page_of(block_mgr, expected_next))) == 0
        assert block_mgr.get_num_free_gpu_blocks() == 8
        assert scheduler.block_trie.evict(1) == 0

    def test_clear_rejects_references_then_releases_trie_pages(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        tokens = torch.arange(2 * BLOCK_SIZE)
        seq1, _ = self._seed_trie(scheduler, tokens)
        seq2 = scheduler.add_session(1).add_sequence(tokens)
        scheduler.block_trie.match(seq2)
        _assert_pool_clean(scheduler)

        # a live transfer pin keeps the shared pages referenced
        pinned = seq2.logical_blocks.get_real_blocks()[:1].copy()
        block_mgr.pin_logical_blocks(pinned, holder=HolderRef(HOLDER_KIND_TRANSFER, 11))
        _assert_pool_clean(scheduler)
        with pytest.raises(RuntimeError, match='Cannot clear referenced prefix-cache blocks.'):
            scheduler.block_trie.clear()
        block_mgr.release_logical_blocks(pinned, holder=HolderRef(HOLDER_KIND_TRANSFER, 11))
        _assert_pool_clean(scheduler)

        # a live sequence ref is enough to refuse the clear
        with pytest.raises(RuntimeError, match='Cannot clear referenced prefix-cache blocks.'):
            scheduler.block_trie.clear()

        block_mgr.free(seq1)
        block_mgr.free(seq2)
        _assert_pool_clean(scheduler)
        scheduler.block_trie.clear()
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 8
        assert not scheduler.block_trie.leaves
        assert not scheduler.block_trie._roots


class TestPinLeaseHolders:
    """All five pin/lease coordinator sites hold exact pool holder kinds."""

    def test_kv_save_lease_holds_store_upload_pages(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2, prefix_caching=False)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(2 * BLOCK_SIZE))
        block_mgr.allocate(seq)
        logical_blocks = tuple(int(x) for x in seq.logical_blocks.get_real_blocks())
        pages = [_page_of(block_mgr, lid) for lid in logical_blocks]

        class _SaveMetadata(KVConnectorMetadata):

            def get_save_block_leases(self):
                return (KVSaveBlockLease(7, logical_blocks), )

        scheduler.kv_save_coordinator.acquire(_SaveMetadata())
        _assert_pool_clean(scheduler)
        for phy in pages:
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_STORE_UPLOAD}
            assert not pool.is_evictable(np.array([phy]))
        # sequence ownership may disappear before the save completes
        block_mgr.free(seq)
        _assert_pool_clean(scheduler)
        for phy in pages:
            assert pool.holder_kinds(phy) == {HOLDER_KIND_STORE_UPLOAD}
        assert block_mgr.get_num_free_gpu_blocks() == 6

        scheduler.kv_save_coordinator.release_completed_leases(frozenset({7}))
        _assert_pool_clean(scheduler)
        for phy in pages:
            assert int(pool.page_ref_count(phy)) == 0
        assert block_mgr.get_num_free_gpu_blocks() == 8

    def test_kv_save_clear_releases_per_operation(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=2, prefix_caching=False)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE))
        block_mgr.allocate(seq)
        logical_blocks = tuple(int(x) for x in seq.logical_blocks.get_real_blocks())
        pages = [_page_of(block_mgr, lid) for lid in logical_blocks]

        class _SaveMetadata(KVConnectorMetadata):

            def get_save_block_leases(self):
                return (KVSaveBlockLease(9, logical_blocks), )

        scheduler.kv_save_coordinator.acquire(_SaveMetadata())
        scheduler.kv_save_coordinator.clear()
        _assert_pool_clean(scheduler)
        for phy in pages:
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ}
        block_mgr.free(seq)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 8

    def test_decode_checkpoint_legacy_pin_uses_checkpoint_holder(self):
        scheduler = _make_scheduler(num_gpu_blocks=32,
                                    num_cpu_blocks=0,
                                    states_shapes=[((1, ), torch.float32)],
                                    num_state_caches=8,
                                    prefill_save_alignment=BLOCK_SIZE,
                                    prefill_save_last_only=True,
                                    prefix_cache_block_aligned=True,
                                    prefix_cache_decode_save_first=True,
                                    prefix_cache_decode_state_interval=4096,
                                    prefix_cache_token_lookahead=0)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(2 * BLOCK_SIZE))
        scheduler.state_manager.allocate(seq)
        block_mgr.allocate(seq)
        _assert_pool_clean(scheduler)
        input_end = seq.input_end_pos

        reserved = scheduler.decode_checkpoints.prepare(
            [seq], SimpleNamespace(is_dummy=False, is_chunk=False, is_decoding=False), None)
        assert reserved is not None
        batch_id, plan = reserved
        _assert_pool_clean(scheduler)
        pinned = seq.logical_blocks.get_real_blocks()[:input_end // BLOCK_SIZE].copy()
        for logical_id in pinned:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_CHECKPOINT}
            assert not pool.is_evictable(np.array([phy]))

        # dropping the batch releases the exact checkpoint pin
        scheduler.decode_checkpoints.finish(batch_id, None)
        _assert_pool_clean(scheduler)
        for logical_id in pinned:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ}

    def test_decode_checkpoint_compact_pin_uses_checkpoint_holder(self):
        cache_config = CacheConfig(max_batches=2,
                                   block_size=BLOCK_SIZE,
                                   num_cpu_blocks=0,
                                   num_gpu_blocks=16,
                                   states_shapes=[((2, ), torch.float32)],
                                   enable_prefix_caching=True,
                                   prefill_save_alignment=BLOCK_SIZE,
                                   prefill_save_last_only=True,
                                   prefix_cache_decode_save_first=True,
                                   prefix_cache_decode_state_interval=4096)
        cache_config.compact_state_capacity = SSMStateCapacity.from_cache_config(cache_config, 1)
        scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=512), cache_config,
                              SequenceMeta(BLOCK_SIZE, strategy=ARSequenceStrategy()))
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        owner = scheduler.state_manager
        seq = scheduler.add_session(0).add_sequence(torch.arange(2 * BLOCK_SIZE))
        owner.allocate(seq)
        bank = owner.bank_for(seq)
        assert owner.promote_to_decode(bank)
        block_mgr.allocate(seq)
        scheduler.block_trie.allocate(seq)
        access = owner.submit_decode((bank, ))
        reserved = scheduler.decode_checkpoints.prepare([seq], None, SimpleNamespace(max_q_seqlen=1),
                                                        access_id=access.access_id)
        assert reserved is not None
        batch_id, plan = reserved
        _assert_pool_clean(scheduler)
        assert plan[1].tolist() == [2 * BLOCK_SIZE]
        pinned = seq.logical_blocks.get_real_blocks()[:2].copy()
        for logical_id in pinned:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE, HOLDER_KIND_CHECKPOINT}

        owner.acknowledge(access.access_id)
        # acceptance needs the step covered by processed history
        seq.update_token_ids(torch.arange(1) + 50, mode=UpdateTokenMode.DECODE)
        scheduler.decode_checkpoints.finish(batch_id, torch.tensor([True]))
        _assert_pool_clean(scheduler)
        for logical_id in pinned:
            phy = _page_of(block_mgr, logical_id)
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
        scheduler.shutdown()

    def test_pd_receive_pin_uses_transfer_holder(self):
        scheduler = _make_scheduler(num_gpu_blocks=8, num_cpu_blocks=0)
        owner = scheduler.pd_coordinator
        pool = _pool(scheduler)
        block_mgr = scheduler.block_manager
        original = scheduler.add_session(1).add_sequence(torch.arange(10))
        block_mgr.allocate(original)
        scheduler.block_trie.allocate(original, token_limit=8)
        scheduler.end_session(1)
        _assert_pool_clean(scheduler)

        migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill', remote_session_id=2)
        seq = scheduler.add_session(2).add_sequence(torch.arange(10), migration_request=migration)
        migration.handoff = PDHandoff(transfer_id='read',
                                      engine_epoch='prefill-epoch',
                                      cache_schema='model',
                                      prompt_digest=prompt_digest(seq, seq.valid_ids),
                                      prompt_token_count=10,
                                      valid_token_count=10,
                                      first_token_id=10,
                                      random_seed=42,
                                      random_offset=11,
                                      block_size=BLOCK_SIZE,
                                      block_ids=[0])
        owner.enqueue_receive(seq)
        owner.receives[seq.seq_id].lease_deadline = monotonic() + 300
        assert scheduler.schedule_migration() == [seq]
        _assert_pool_clean(scheduler)
        receive = owner.receives[seq.seq_id]
        assert receive.pin_holder is not None
        receive_pages = [
            _page_of(block_mgr, lid) for lid in receive.logical_blocks if block_mgr.allocator.get_ref_count(lid) > 0
        ]
        assert receive_pages
        for phy in receive_pages:
            kinds = pool.holder_kinds(phy)
            assert HOLDER_KIND_TRANSFER in kinds
            assert not pool.is_evictable(np.array([phy]))

        # a failed-and-drained receive releases its transfer pin
        assert owner.finish_receive(seq, PDTransferResult(transfer_id='read', status='failed_drained')) == 'error'
        _assert_pool_clean(scheduler)
        for phy in receive_pages:
            assert HOLDER_KIND_TRANSFER not in pool.holder_kinds(phy)

    def test_pd_export_pin_uses_transfer_holder(self):
        scheduler = _make_scheduler(num_gpu_blocks=4, num_cpu_blocks=0, prefix_caching=False)
        owner = scheduler.pd_coordinator
        pool = _pool(scheduler)
        block_mgr = scheduler.block_manager
        seq = scheduler.add_session(1).add_sequence(np.arange(8), preserve_cache=True)
        seq.pd_prompt_tokens = np.arange(8)
        seq.cached_tokens = 0
        block_mgr.allocate(seq)
        seq.sampling_param.random_seed = 42
        seq.update_token_ids(np.array([8]), mode=UpdateTokenMode.PREFILL)
        _assert_pool_clean(scheduler)

        handoff = owner.publish(seq, 'schema', [])
        _assert_pool_clean(scheduler)
        export = owner.exports[handoff.transfer_id]
        assert export.pin_holder is not None
        export_pages = [_page_of(block_mgr, lid) for lid in export.logical_blocks]
        for phy in export_pages:
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRANSFER}
            assert not pool.is_evictable(np.array([phy]))

        assert owner.control(
            PDControlRequest(action='revoke_unclaimed', transfer_id=handoff.transfer_id,
                             engine_epoch=owner.epoch)) is seq
        _assert_pool_clean(scheduler)
        for phy in export_pages:
            assert pool.holder_kinds(phy) == {HOLDER_KIND_SEQ}
        block_mgr.free(seq)
        _assert_pool_clean(scheduler)
        assert block_mgr.get_num_free_gpu_blocks() == 4


class TestFrozenTailHolders:
    """Frozen partial-KV tails enter the pool under checkpoint holders."""

    def _partial_tail_scheduler(self, **cache_kwargs):
        return _make_scheduler(num_gpu_blocks=16,
                               num_cpu_blocks=0,
                               states_shapes=[((1, ), torch.float32)],
                               num_state_caches=8,
                               prefix_cache_state_budget=2,
                               **cache_kwargs)

    def _reserve_partial_tail(self, scheduler):
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE + 1))
        scheduler.state_manager.allocate(seq)
        block_mgr.allocate(seq)
        scheduler.block_trie.allocate(seq)
        _assert_pool_clean(scheduler)
        slot = scheduler.state_checkpoints.reserve_save(seq, step=BLOCK_SIZE + 1)
        assert slot >= 0
        checkpoint = seq.prefix_cache.pending_save.node.state_checkpoint
        assert checkpoint.frozen_block_id >= 0
        tail_phy = _page_of(block_mgr, checkpoint.frozen_block_id)
        assert pool.holder_kinds(tail_phy) == {HOLDER_KIND_CHECKPOINT}
        assert not pool.is_evictable(np.array([tail_phy]))
        _assert_pool_clean(scheduler)
        return seq, checkpoint, tail_phy

    def test_legacy_frozen_tail_discard_releases_holder(self):
        scheduler = self._partial_tail_scheduler()
        scheduler.seq_meta.prefill_save_alignment = 0
        scheduler.seq_meta.prefill_save_last_only = False
        scheduler.seq_meta.prefix_cache_token_lookahead = 0
        seq, checkpoint, tail_phy = self._reserve_partial_tail(scheduler)
        registry = scheduler.state_checkpoints._frozen_holders
        assert int(checkpoint.frozen_block_id) in registry

        assert scheduler.state_checkpoints.discard_save(seq)
        _assert_pool_clean(scheduler)
        assert _pool(scheduler).page_ref_count(tail_phy) == 0
        assert registry == {}

    def test_legacy_frozen_tail_pin_blocks_eviction_until_unpinned(self):
        scheduler = self._partial_tail_scheduler()
        scheduler.seq_meta.prefill_save_alignment = 0
        scheduler.seq_meta.prefill_save_last_only = False
        scheduler.seq_meta.prefix_cache_token_lookahead = 0
        seq, checkpoint, tail_phy = self._reserve_partial_tail(scheduler)
        checkpoints = scheduler.state_checkpoints
        node = seq.prefix_cache.pending_save.node
        assert checkpoints.publish_save(seq)
        _assert_pool_clean(scheduler)
        assert checkpoints.num_frozen_blocks_evicted == 0

        # a restore pin keeps the frozen tail non-evictable
        seq.prefix_cache.restore.select(checkpoint.slot, node)
        assert checkpoints.pin_restore(seq)
        assert checkpoints.evict_frozen_checkpoints(1) == 0
        _assert_pool_clean(scheduler)
        assert checkpoints.unpin_restore(seq)
        assert checkpoints.evict_frozen_checkpoints(1) == 1
        _assert_pool_clean(scheduler)
        assert _pool(scheduler).page_ref_count(tail_phy) == 0
        assert checkpoints.num_frozen_blocks_evicted == 1

    def test_compact_frozen_tail_holder_lifecycle(self):
        cache_config = CacheConfig(max_batches=2,
                                   block_size=BLOCK_SIZE,
                                   num_cpu_blocks=0,
                                   num_gpu_blocks=16,
                                   states_shapes=[((2, ), torch.float32)],
                                   enable_prefix_caching=True)
        cache_config.compact_state_capacity = SSMStateCapacity.from_cache_config(cache_config, 1)
        scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=512), cache_config,
                              SequenceMeta(BLOCK_SIZE, strategy=ARSequenceStrategy()))
        scheduler.seq_meta.prefill_save_alignment = 0
        scheduler.seq_meta.prefix_cache_token_lookahead = 0
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        owner = scheduler.state_manager
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE + 1))
        owner.allocate(seq)
        block_mgr.allocate(seq)
        scheduler.block_trie.allocate(seq)
        _assert_pool_clean(scheduler)
        slot = scheduler.state_checkpoints.reserve_save(seq, step=BLOCK_SIZE + 1)
        assert slot >= 0
        checkpoint = seq.prefix_cache.pending_save.node.state_checkpoint
        assert checkpoint.frozen_block_id >= 0
        tail_phy = _page_of(block_mgr, checkpoint.frozen_block_id)
        assert pool.holder_kinds(tail_phy) == {HOLDER_KIND_CHECKPOINT}
        _assert_pool_clean(scheduler)

        # an unpublished reservation cancels outright, freeing the tail page
        assert scheduler.state_checkpoints.discard_save(seq)
        _assert_pool_clean(scheduler)
        assert pool.page_ref_count(tail_phy) == 0
        assert scheduler.state_checkpoints._frozen_holders == {}
        assert block_mgr.get_num_free_gpu_blocks() == 14
        scheduler.shutdown()


class TestReconciliationGuards:
    """Corrupted ledgers must be caught by the reconciliation checks."""

    def test_inflated_logical_ref_count_is_caught(self):
        scheduler = _make_scheduler(num_gpu_blocks=8)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE))
        scheduler.block_manager.allocate(seq)
        _assert_pool_clean(scheduler)
        lid = int(seq.logical_blocks.get_real_blocks()[0])
        scheduler.block_manager.allocator._log_mem.ref_count[lid] += 5
        with pytest.raises(ValueError, match='ref_count mismatch'):
            _pool(scheduler).reconcile_logical_allocator(scheduler.block_manager.allocator)

    def test_deflated_logical_ref_count_is_caught(self):
        scheduler = _make_scheduler(num_gpu_blocks=8)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE))
        scheduler.block_manager.allocate(seq)
        _assert_pool_clean(scheduler)
        lid = int(seq.logical_blocks.get_real_blocks()[0])
        scheduler.block_manager.allocator._log_mem.ref_count[lid] -= 1
        with pytest.raises(ValueError, match='live-page mismatch'):
            _pool(scheduler).reconcile_logical_allocator(scheduler.block_manager.allocator)

    def test_phantom_pool_holder_is_caught(self):
        scheduler = _make_scheduler(num_gpu_blocks=8)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE))
        block_mgr.allocate(seq)
        phy = _page_of(block_mgr, seq.logical_blocks.get_real_blocks()[0])
        _assert_pool_clean(scheduler)

        # an unmatched extra holder desynchronizes the numerical equality
        pool.retain(HolderRef(HOLDER_KIND_SEQ, 4242), np.array([phy]))
        with pytest.raises(ValueError, match='ref_count mismatch'):
            pool.reconcile_logical_allocator(block_mgr.allocator)
        pool.release(HolderRef(HOLDER_KIND_SEQ, 4242), np.array([phy]))
        _assert_pool_clean(scheduler)

        # stealing the real holder frees the pool page while the logical id
        # stays live: the bijection direction must catch it
        pool.release(HolderRef(HOLDER_KIND_SEQ, 0), np.array([phy]))
        with pytest.raises(ValueError, match='live-page mismatch'):
            pool.reconcile_logical_allocator(block_mgr.allocator)

        # a holder injected directly onto a free page breaks I1 occupancy
        free_phy = next(candidate for candidate in range(pool.geometry.num_gpu_blocks)
                        if pool.page_ref_count(candidate) == 0)
        pool._view[free_phy, _KIND_INDEX[HOLDER_KIND_TRIE]] = 1
        pool._view[free_phy, _TOTAL] = 1
        with pytest.raises(AssertionError, match='occupancy mismatch'):
            pool.check_invariants()

    def test_lost_pool_holder_is_caught(self):
        scheduler = _make_scheduler(num_gpu_blocks=8)
        block_mgr = scheduler.block_manager
        pool = _pool(scheduler)
        seq = scheduler.add_session(0).add_sequence(torch.arange(BLOCK_SIZE))
        block_mgr.allocate(seq)
        lid = int(seq.logical_blocks.get_real_blocks()[0])
        block_mgr.pin_logical_blocks(np.array([lid]), holder=HolderRef(HOLDER_KIND_TRANSFER, 1))
        phy = _page_of(block_mgr, lid)
        _assert_pool_clean(scheduler)
        assert int(pool.page_ref_count(phy)) == 2

        # silently dropping one pool holder must not stay undetected
        pool.release(HolderRef(HOLDER_KIND_TRANSFER, 1), np.array([phy]))
        with pytest.raises(ValueError, match='ref_count mismatch'):
            pool.reconcile_logical_allocator(block_mgr.allocator)
