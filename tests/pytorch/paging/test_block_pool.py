# Copyright (c) OpenMMLab. All rights reserved.
"""Unit tests for the unified BlockPool (DESIGN.md v8 §3.4, PR-C1a)."""
import numpy as np
import pytest

from lmdeploy.pytorch.paging.block_manager.base_block_manager import PhysicalAllocator
from lmdeploy.pytorch.paging.block_pool import BlockPool
from lmdeploy.pytorch.paging.block_pool.contracts import (FAMILY_KV_PAGE, FAMILY_STATE_AUX,
                                                          FAMILY_STATE_UNIT_CONV, HOLDER_KIND_RESERVATION,
                                                          HOLDER_KIND_SEQ, HOLDER_KIND_TRANSFER,
                                                          HOLDER_KIND_TRIE, HolderRef,
                                                          UnitFamily)
from lmdeploy.pytorch.paging.block_pool.geometry import UnifiedPoolGeometry, build_off_mode_geometry

SEQ = HolderRef(HOLDER_KIND_SEQ, 0)
SEQ1 = HolderRef(HOLDER_KIND_SEQ, 1)
TRIE = HolderRef(HOLDER_KIND_TRIE, 1)
CONV_HOLDER = HolderRef('state_unit_conv', 0)
RESERVATION = HolderRef(HOLDER_KIND_RESERVATION, 0)


def make_off_pool(num_gpu_blocks=10, num_gpu_reserved=2, page_bytes=16):
    """Off-mode pool with matching KV family."""
    pool = BlockPool.for_off_mode(num_gpu_blocks, num_gpu_reserved, page_bytes=page_bytes)
    return pool


def make_unified_pool(**kwargs):
    """Scheme-A pool: B=64, 4 pages/block, 5 blocks, 16 KV pages, 1 reserved."""
    families = {
        FAMILY_KV_PAGE: UnitFamily(FAMILY_KV_PAGE, g=16, sigma=16, num_units=0),
        FAMILY_STATE_UNIT_CONV: UnitFamily(FAMILY_STATE_UNIT_CONV, g=32, sigma=32, num_units=0),
        FAMILY_STATE_AUX: UnitFamily(FAMILY_STATE_AUX, g=16, sigma=16, num_units=0),
    }
    geometry = UnifiedPoolGeometry(unified=True,
                                   page_bytes=16,
                                   block_bytes=64,
                                   pages_per_block=4,
                                   num_gpu_blocks=16,
                                   num_unified_blocks=5,
                                   kv_base_offset_bytes=64,
                                   pool_bytes=320,
                                   families=families)
    return BlockPool(geometry, num_gpu_reserved=1, **kwargs)


class TestOffModeGeometry:
    """build_off_mode_geometry zero-block support (PR-C1a)."""

    def test_zero_gpu_blocks_allowed(self):
        geom = build_off_mode_geometry(16, 0)
        assert geom.pool_bytes == 0
        assert geom.num_gpu_blocks == 0
        assert geom.families[FAMILY_KV_PAGE].num_units == 0

    def test_negative_gpu_blocks_rejected(self):
        with pytest.raises(ValueError):
            build_off_mode_geometry(16, -1)

    def test_non_positive_page_bytes_rejected(self):
        with pytest.raises(ValueError):
            build_off_mode_geometry(0, 4)
        with pytest.raises(ValueError):
            build_off_mode_geometry(-16, 4)

    def test_positive_unchanged(self):
        geom = build_off_mode_geometry(16, 8)
        assert geom.pool_bytes == 128
        assert geom.num_unified_blocks == 8


class TestOffModeAllocationParity:
    """Off-mode page id sequences must equal PhysicalAllocator exactly."""

    def test_lifo_of_batches_parity(self):
        pool = make_off_pool(10, 2)
        phys = PhysicalAllocator(8, 2)
        rng = np.random.default_rng(42)
        live_pool, live_phys = [], []
        for _ in range(50):
            count = int(rng.integers(1, 5))
            if pool.num_free(pool.kv_family) >= count:
                a = pool.reserve(SEQ, pool.kv_family, count)
                b = phys.allocate(count).copy()  # copy: allocate returns a view
                np.testing.assert_array_equal(a, b)
                live_pool.append(a)
                live_phys.append(b)
            if len(live_pool) >= 3:
                k = int(rng.integers(1, len(live_pool) + 1))
                pool.release(SEQ, np.concatenate(live_pool[:k]))
                phys.free(np.concatenate(live_phys[:k]))
                del live_pool[:k], live_phys[:k]
            assert pool.num_free(pool.kv_family) == phys.get_num_free_blocks()
        # leftovers may stay live; only pool/phys parity is guaranteed
        assert pool.num_free(pool.kv_family) == phys.get_num_free_blocks()

    def test_reserved_pages_never_allocated(self):
        pool = make_off_pool(10, 2)
        pages = pool.reserve(SEQ, pool.kv_family, 8)
        assert pages.min() >= 2 and pages.max() <= 9

    def test_zero_gpu_blocks(self):
        pool = make_off_pool(0, 0)
        assert pool.num_free(pool.kv_family) == 0
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            pool.reserve(SEQ, pool.kv_family, 1)
        pool.check_invariants()

    def test_memory_error_exact(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            pool.reserve(SEQ, pool.kv_family, 9)
        pool.reserve(SEQ, pool.kv_family, 8)
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            pool.reserve(SEQ, pool.kv_family, 1)

    def test_invalid_reservation_count(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(ValueError):
            pool.reserve(SEQ, pool.kv_family, -1)

    def test_invalid_holder_kind(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(ValueError):
            pool.reserve(HolderRef('bogus', 0), pool.kv_family, 1)

    def test_state_family_rejected_off_mode(self):
        pool = make_off_pool(10, 2)
        conv = UnitFamily(FAMILY_STATE_UNIT_CONV, g=16, sigma=16, num_units=0)
        with pytest.raises(ValueError):
            pool.reserve(SEQ, conv, 1)
        assert pool.num_free(conv) == 0

    def test_invalid_reserved_range(self):
        with pytest.raises(ValueError):
            make_off_pool(10, 11)


class TestOffModeHolders:
    """Counter retain/release semantics with duplicate ids."""

    def test_retain_release_duplicates(self):
        pool = make_off_pool(10, 2)
        pool.reserve(SEQ, pool.kv_family, 4)
        pool.retain(TRIE, np.array([2, 2, 3]))
        assert pool.page_ref_count(2) == 3
        assert pool.page_ref_count(3) == 2
        assert pool.page_ref_count(4) == 1
        assert pool.page_holder_kinds(2) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRIE: 2}
        assert pool.holder_kinds(2) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
        assert set(pool.iter_holder_kinds(2)) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
        freed = pool.release(TRIE, np.array([2, 2]))
        assert freed.tolist() == []
        assert pool.page_ref_count(2) == 1
        freed = pool.release(SEQ, np.array([2]))
        assert freed.tolist() == [2]
        assert pool.page_ref_count(2) == 0
        pool.check_invariants()

    def test_retain_non_live_raises(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(ValueError):
            pool.retain(TRIE, np.array([2]))
        pages = pool.reserve(SEQ, pool.kv_family, 1)
        pool.release(SEQ, pages)
        with pytest.raises(ValueError):
            pool.retain(TRIE, pages)

    def test_release_kind_not_held_raises(self):
        pool = make_off_pool(10, 2)
        pages = pool.reserve(SEQ, pool.kv_family, 2)
        with pytest.raises(ValueError, match='does not hold unit'):
            pool.release(TRIE, pages)
        # references belong to holder kinds: another sequence's release of the
        # same kind is a valid release of one reference.
        assert pool.release(SEQ1, pages).tolist() == pages.tolist()

    def test_double_release_raises(self):
        pool = make_off_pool(10, 2)
        pages = pool.reserve(SEQ, pool.kv_family, 2)
        pool.release(SEQ, pages)
        with pytest.raises(ValueError):
            pool.release(SEQ, pages)

    def test_release_free_page_raises(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(ValueError):
            pool.release(SEQ, np.array([0]))

    def test_release_any_seq_choice(self):
        pool = make_off_pool(10, 2)
        # page 0 is reserved; use allocatable pages
        pool.reserve(SEQ, pool.kv_family, 2)
        pool.retain(TRIE, np.array([2]))
        # the sequence kind is released wherever it is held
        assert pool.release_any_seq(np.array([2])).tolist() == []
        assert pool.page_holder_kinds(2) == {HOLDER_KIND_TRIE: 1}
        # a page without a sequence reference releases another holding kind
        assert pool.release_any_seq(np.array([2])).tolist() == [2]
        # one reference per call
        pages = pool.reserve(SEQ1, pool.kv_family, 1)
        pool.retain(SEQ, pages)
        assert pool.release_any_seq(pages).tolist() == []
        assert pool.page_ref_count(pages[0]) == 1
        assert pool.release_any_seq(pages).tolist() == pages.tolist()
        assert pool.page_ref_count(pages[0]) == 0
        with pytest.raises(ValueError):
            pool.release_any_seq(pages)


class TestOffModeEviction:
    """is_evictable and reserved page handling."""

    def test_is_evictable(self):
        pool = make_off_pool(10, 2)
        pages = pool.reserve(SEQ, pool.kv_family, 3)
        assert pool.is_evictable(np.array([], dtype=np.int64)) is True
        assert pool.is_evictable(pages) is False  # seq holders
        pool.release(SEQ, pages)
        pool.reserve(TRIE, pool.kv_family, 2)
        trie_pages = np.array([2, 3], dtype=np.int64)
        assert pool.is_evictable(trie_pages) is True
        pool.retain(SEQ, trie_pages[:1])
        assert pool.is_evictable(trie_pages) is False  # two holders on page 2
        pool.release(SEQ, trie_pages[:1])
        pool.retain(RESERVATION, trie_pages[:1])
        assert pool.is_evictable(trie_pages) is False  # reservation holder
        pool.release(RESERVATION, trie_pages[:1])
        assert pool.is_evictable(trie_pages) is True
        assert pool.is_evictable(np.array([0, 1], dtype=np.int64)) is False  # reserved

    def test_repurposable_always_false(self):
        pool = make_off_pool(10, 2)
        pool.reserve(SEQ, pool.kv_family, 8)
        for block in range(10):
            assert pool.repurposable(block) is False

    def test_holder_kinds_range_check(self):
        pool = make_off_pool(10, 2)
        with pytest.raises(ValueError):
            pool.holder_kinds(10)
        with pytest.raises(ValueError):
            list(pool.iter_holder_kinds(-1))


class TestOffModeAccessGateAndReconcile:
    """Physical reuse gate and I5 reconciliation off mode."""

    def test_pending_access_gate(self):
        pool = make_off_pool(10, 2, page_bytes=16)
        pool = BlockPool(pool.geometry,
                         num_gpu_reserved=2,
                         access_query=lambda page: page == 2)
        pages = pool.reserve(SEQ, pool.kv_family, 2)  # [2, 3]
        freed = pool.release(SEQ, pages)
        np.testing.assert_array_equal(freed, pages)
        assert pool.num_free(pool.kv_family) == 7  # page 2 pending, page 3 freed
        assert pool.reclaim_finished_accesses() == 0
        pool._access_query = None
        assert pool.reclaim_finished_accesses() == 1
        assert pool.num_free(pool.kv_family) == 8
        pool.check_invariants()

    def test_reconcile_logical_allocator(self):
        pool = make_off_pool(10, 2)
        pages = pool.reserve(SEQ, pool.kv_family, 3)
        pool.retain(TRIE, pages[:1])

        class LogMem:
            ref_count = np.array([2, 1, 1], dtype=np.int64)
            phy_map = np.array([pages[0], pages[1], pages[2]], dtype=np.int64)

        class FakeAllocator:
            _log_mem = LogMem()

        pool.reconcile_logical_allocator(FakeAllocator())

        # ref_count mismatch
        LogMem.ref_count[0] = 3
        with pytest.raises(ValueError):
            pool.reconcile_logical_allocator(FakeAllocator())
        LogMem.ref_count[0] = 2

        # aliased physical pages
        LogMem.phy_map[1] = pages[0]
        with pytest.raises(ValueError):
            pool.reconcile_logical_allocator(FakeAllocator())
        LogMem.phy_map[1] = pages[1]

        # pool live page missing from the logical side
        saved = int(LogMem.ref_count[2])
        LogMem.ref_count[2] = 0
        with pytest.raises(ValueError):
            pool.reconcile_logical_allocator(FakeAllocator())
        LogMem.ref_count[2] = saved
        pool.reconcile_logical_allocator(FakeAllocator())

    def test_check_invariants_detects_corruption(self):
        pool = make_off_pool(10, 2)
        pool.reserve(SEQ, pool.kv_family, 2)
        pool.check_invariants()
        pool._kv_free_count += 1
        with pytest.raises(AssertionError):
            pool.check_invariants()


class TestUnifiedModeSchemeA:
    """Scheme-A layout: zero block, pinned block 1, block flipping."""

    def test_zero_block_and_pinned_block1(self):
        pool = make_unified_pool()
        assert pool._block_type[0] == 'zero'
        assert pool._block_type[1] == FAMILY_KV_PAGE
        assert pool.repurposable(0) is False
        assert pool.repurposable(1) is False
        assert pool.holder_kinds(0) == frozenset()
        assert list(pool.iter_holder_kinds(0)) == []
        # first allocation is page 1 (page 0 is the pinned dummy)
        pages = pool.reserve(SEQ, pool.kv_family, 3)
        assert pages.tolist() == [1, 2, 3]
        pool.check_invariants()

    def test_block1_partial_free_pages_usable(self):
        pool = make_unified_pool()
        pages = pool.reserve(SEQ, pool.kv_family, 4)
        assert pages.tolist() == [1, 2, 3, 4]  # 3 from block 1 + 1 from block 2
        pool.release(SEQ, pages)
        assert pool.num_free(pool.kv_family) == 15
        pool.check_invariants()

    def test_block_flipping_and_num_free(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        aux = pool.geometry.families[FAMILY_STATE_AUX]
        assert pool.num_free(pool.kv_family) == 15
        # flip block 2 to conv (first non-KV holder-free block after block 1;
        # block 1 is not repurposable: it has reserved pages)
        uid = pool.reserve(SEQ, conv, 1)
        assert uid[0] == 4  # block 2, slot 0 (block stride 2 in conv ids)
        assert pool._block_type[2] == FAMILY_STATE_UNIT_CONV
        assert pool.num_free(pool.kv_family) == 11  # block 2 left the KV pool
        assert pool.num_free(conv) == 1 + 2 * 2  # block 2 slot 1 + repurposable 3, 4
        # flip back to KV once block 2 empties
        pool.release(SEQ, uid, family=conv)
        assert pool.num_free(pool.kv_family) == 15
        # aux uses block 2 again (lowest repurposable)
        uid_aux = pool.reserve(SEQ, aux, 1)
        assert pool._block_type[2] == FAMILY_STATE_AUX
        b, k = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, int(uid_aux[0]))
        assert (b, k) == (2, 0)
        assert pool.num_free(aux) == 3 + 2 * 4  # 3 slots in block 2 + repurposable 3, 4
        pool.release(SEQ, uid_aux, family=aux)
        assert pool.num_free(aux) == 3 * 4
        pool.check_invariants()

    def test_num_free_no_double_counting(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        # hold one conv slot so block 2 stays conv-typed but not repurposable
        held = pool.reserve(SEQ, conv, 1)
        assert pool._block_type[2] == FAMILY_STATE_UNIT_CONV
        assert pool.num_free(conv) == 1 + 2 * 2  # block 2 slot 1 + repurposable 3, 4
        # now free it: block 2 is conv-typed, empty, repurposable.
        # num_free(conv) counts block 2 via its own free list (2 slots),
        # NOT via the convertible term -> no double-counting.
        pool.release(SEQ, held, family=conv)
        assert pool.num_free(conv) == 2 + 2 * 2
        assert pool.num_free(conv) == pool.num_free(conv)  # deterministic
        pool.check_invariants()

    def test_state_uid_never_zero(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        uid = pool.reserve(SEQ, conv, 1)
        assert uid[0] > 0
        with pytest.raises(ValueError):
            pool.retain(SEQ, np.array([0]), family=conv)
        pool.check_invariants()


class TestRepurposableGate:
    """Five conditions of the repurposing gate, individually."""

    def _flip_block2_to_aux(self, pool):
        aux = pool.geometry.families[FAMILY_STATE_AUX]
        uid = pool.reserve(SEQ, aux, 1)
        flipped = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, int(uid[0]))[0]
        pool.release(SEQ, uid, family=aux)
        assert pool._block_type[flipped] == FAMILY_STATE_AUX
        assert pool.repurposable(flipped) is True
        return flipped, aux

    def test_condition1_live_slot_blocks(self):
        pool = make_unified_pool()
        flipped, aux = self._flip_block2_to_aux(pool)
        uid = pool.reserve(SEQ, aux, 1)
        assert pool.repurposable(flipped) is False
        pool.release(SEQ, uid, family=aux)
        assert pool.repurposable(flipped) is True

    def test_condition1_reserved_pages_block(self):
        pool = make_unified_pool()
        # block 1 empty of holders but hosts pinned pages
        assert pool.repurposable(1) is False
        assert pool._block_has_reserved_pages(1) is True

    def test_condition2_holders_block(self):
        pool = make_unified_pool()
        # fill block 1 pages 1-3, then page 4 in block 2 held by seq+trie
        pool.reserve(SEQ, pool.kv_family, 3)
        page4 = pool.reserve(SEQ, pool.kv_family, 1)
        assert page4.tolist() == [4]
        pool.retain(TRIE, page4)
        pool.release(SEQ, page4)
        assert pool.repurposable(2) is False  # trie still holds page 4
        pool.release(TRIE, page4)
        assert pool.repurposable(2) is True  # kv-typed, empty, no reserved pages

    def test_condition3_access_query_blocks(self):
        pool = make_unified_pool(access_query=lambda b: b == 2)
        flipped, _ = self._flip_block2_to_aux(pool)
        assert flipped == 3  # block 2 is gated, lowest repurposable is 3
        assert pool.repurposable(2) is False  # condition 3 blocks it
        assert pool.repurposable(3) is True  # block 3 itself is not gated
        pool._access_query = None
        assert pool.repurposable(2) is True

    def test_condition4_writer_query_blocks(self):
        pool = make_unified_pool(writer_query=lambda b: b == 2)
        flipped, _ = self._flip_block2_to_aux(pool)
        assert pool.repurposable(2) is False
        assert pool.repurposable(3) is True
        pool._writer_query = None
        assert pool.repurposable(2) is True

    def test_condition5_reservation_holder_blocks(self):
        pool = make_unified_pool()
        flipped, aux_name = self._flip_block2_to_aux(pool)
        # plant a reservation holder directly on an aux slot of the flipped block
        # (reservation implies a live holder reference, so public API cannot
        # produce an otherwise-empty block carrying one)
        pool._unit_holders[(FAMILY_STATE_AUX, flipped, 0)] = {RESERVATION: 1}
        assert pool.repurposable(flipped) is False
        del pool._unit_holders[(FAMILY_STATE_AUX, flipped, 0)]
        assert pool.repurposable(flipped) is True

    def test_condition5_reserved_phase_query_blocks(self):
        pool = make_unified_pool(reserved_phase_query=lambda b: b == 2)
        flipped, _ = self._flip_block2_to_aux(pool)
        assert pool.repurposable(2) is False
        assert pool.repurposable(3) is True
        pool._reserved_phase_query = None
        assert pool.repurposable(2) is True


class TestUnifiedAccessGateAndInvariants:
    """Physical reuse gate (I1) and invariant checks, unified mode."""

    def test_reclaim_finished_accesses(self):
        pool = make_unified_pool()
        aux = pool.geometry.families[FAMILY_STATE_AUX]
        uid = pool.reserve(SEQ, aux, 1)
        flipped = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, int(uid[0]))[0]
        assert flipped == 2
        # access starts after allocation, before release: physical free pends
        pool._access_query = lambda b: b == 2
        pool.release(SEQ, uid, family=aux)
        assert len(pool._pending_physical_free) == 1
        assert pool.num_free(aux) == 3 + 2 * 4  # block 2's 3 free slots + blocks 3, 4
        assert pool.reclaim_finished_accesses() == 0
        pool._access_query = None
        assert pool.reclaim_finished_accesses() == 1
        assert pool.num_free(aux) == 4 + 2 * 4  # reclaimed slot + blocks 3, 4
        assert pool._pending_physical_free == []
        pool.check_invariants()

    def test_atomic_memory_error(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        snapshot_type = list(pool._block_type)
        snapshot_free = pool.num_free(conv)
        with pytest.raises(MemoryError, match='No enough free memory blocks.'):
            pool.reserve(SEQ, conv, 100)
        assert pool._block_type == snapshot_type
        assert pool.num_free(conv) == snapshot_free
        pool.check_invariants()

    def test_zero_block_checker_failure(self):
        pool = make_unified_pool(zero_block_checker=lambda: False)
        with pytest.raises(AssertionError, match='I4'):
            pool.check_invariants()

    def test_invariants_pass_after_exercise(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        aux = pool.geometry.families[FAMILY_STATE_AUX]
        kv = pool.reserve(SEQ, pool.kv_family, 5)
        c = pool.reserve(SEQ, conv, 2)
        a = pool.reserve(SEQ, aux, 3)
        pool.retain(TRIE, kv[:2])
        pool.release(SEQ, kv[2:], )
        pool.release(SEQ, c, family=conv)
        pool.release(SEQ, a, family=aux)
        pool.release(TRIE, kv[:2])
        pool.release(SEQ, kv[:2])
        pool.check_invariants()

    def test_invalid_unified_reserved(self):
        families = {
            FAMILY_KV_PAGE: UnitFamily(FAMILY_KV_PAGE, g=16, sigma=16, num_units=0),
        }
        geometry = UnifiedPoolGeometry(unified=True,
                                       page_bytes=16,
                                       block_bytes=16,
                                       pages_per_block=1,
                                       num_gpu_blocks=2,
                                       num_unified_blocks=3,
                                       kv_base_offset_bytes=16,
                                       pool_bytes=48,
                                       families=families)
        with pytest.raises(ValueError):
            BlockPool(geometry, num_gpu_reserved=0)
        with pytest.raises(ValueError):
            BlockPool(geometry, num_gpu_reserved=3)

    def test_block_range_checks(self):
        pool = make_unified_pool()
        with pytest.raises(ValueError):
            pool.holder_kinds(5)
        with pytest.raises(ValueError):
            pool.holder_kinds(-1)

    def test_state_slot_release_and_rereserve_preserves_slot_k(self):
        pool = make_unified_pool()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        first = pool.reserve(SEQ, conv, 2)
        pool.release(SEQ, first[:1], family=conv)
        reused = pool.reserve(SEQ, conv, 1)
        assert reused.tolist() == first[:1].tolist()
        pool.release(SEQ, np.concatenate([reused, first[1:]]), family=conv)
        pool.check_invariants()

    def test_is_evictable_rejects_reservation_holder(self):
        pool = BlockPool.for_off_mode(4)
        pages = pool.reserve(RESERVATION, pool.kv_family, 1)
        assert pool.is_evictable(pages) is False
        pool.retain(TRIE, pages)
        assert pool.is_evictable(pages) is False
        pool.release(RESERVATION, pages)
        assert pool.is_evictable(pages) is True


class TestMultiHolderLedger:
    """Pages held by several holder kinds through the KV ledger."""

    def test_multi_kind_page_lifecycle(self):
        pool = make_off_pool(num_gpu_blocks=8, num_gpu_reserved=1)
        pages = pool.reserve(SEQ, pool.kv_family, 2)
        page = int(pages[0])

        # two sequence references plus the trie on the same page
        pool.retain(TRIE, pages)
        pool.retain(SEQ1, np.array([page]))
        assert pool.page_ref_count(page) == 3
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 2, HOLDER_KIND_TRIE: 1}
        assert pool.holder_kinds(page) == {HOLDER_KIND_SEQ, HOLDER_KIND_TRIE}
        assert pool.is_evictable(np.array([page])) is False
        pool.check_invariants()

        # any sequence's release drops one sequence reference
        pool.release(SEQ, np.array([page]))
        assert pool.page_ref_count(page) == 2
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRIE: 1}
        pool.check_invariants()

        # eviction needs exactly one trie reference and nothing else
        pool.retain(TRIE, np.array([page]))
        assert pool.page_ref_count(page) == 3
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRIE: 2}
        pool.check_invariants()
        pool.release(SEQ, np.array([page]))
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_TRIE: 2}
        assert pool.is_evictable(np.array([page])) is False
        pool.check_invariants()
        pool.release(TRIE, np.array([page]))
        assert pool.page_ref_count(page) == 1
        assert pool.is_evictable(np.array([page])) is True
        pool.check_invariants()
        pool.release(TRIE, np.array([page]))
        assert pool.page_ref_count(page) == 0
        assert pool.page_holder_kinds(page) == {}
        assert pool.is_evictable(np.array([page])) is False  # free page
        pool.check_invariants()

    def test_references_belong_to_kinds_not_identities(self):
        pool = make_off_pool(num_gpu_blocks=8, num_gpu_reserved=1)
        pages = pool.reserve(SEQ, pool.kv_family, 1)
        page = int(pages[0])
        pool.retain(HolderRef(HOLDER_KIND_TRANSFER, 7), pages)
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRANSFER: 1}
        # The ledger counts references per holder kind; the coordinator that
        # took a reference owns its release, whichever id it used.
        pool.release(HolderRef(HOLDER_KIND_TRANSFER, 8), pages)
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1}
        pool.release(SEQ1, pages)
        assert pool.page_ref_count(page) == 0
        pool.check_invariants()
        with pytest.raises(ValueError, match='does not hold unit'):
            pool.release(SEQ, pages)

    def test_duplicate_ids_in_retain_and_release(self):
        pool = make_off_pool(num_gpu_blocks=8, num_gpu_reserved=1)
        pages = pool.reserve(SEQ, pool.kv_family, 1)
        page = int(pages[0])
        dup = np.array([page, page, page])

        pool.retain(SEQ, dup)
        assert pool.page_ref_count(page) == 4
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 4}
        pool.check_invariants()

        pool.release(SEQ, dup)
        assert pool.page_ref_count(page) == 1
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1}
        pool.check_invariants()

        # releasing duplicates beyond the held count raises and keeps the
        # ledger untouched
        with pytest.raises(ValueError, match='does not hold unit'):
            pool.release(SEQ, dup)
        assert pool.page_ref_count(page) == 1
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1}
        pool.check_invariants()

        pool.release(SEQ, np.array([page]))
        assert pool.page_ref_count(page) == 0
        pool.check_invariants()

    def test_release_duplicates_in_one_call(self):
        pool = make_off_pool(num_gpu_blocks=8, num_gpu_reserved=1)
        pages = pool.reserve(SEQ, pool.kv_family, 1)
        page = int(pages[0])
        transfer = HolderRef(HOLDER_KIND_TRANSFER, 7)
        pool.retain(SEQ, pages)  # sequence count 2
        pool.retain(transfer, pages)  # transfer count 1
        # one release call dropping both sequence references
        pool.release(SEQ, np.array([page, page]))
        assert pool.page_ref_count(page) == 1
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_TRANSFER: 1}
        pool.check_invariants()
        pool.release(transfer, np.array([page]))
        assert pool.page_ref_count(page) == 0
        assert pool.page_holder_kinds(page) == {}
        pool.check_invariants()


class TestPrefixCacheHolderPattern:
    """The prefix-cache holder pattern on a shared page."""

    def test_prefix_cache_holder_pattern(self):
        pool = make_off_pool(num_gpu_blocks=8, num_gpu_reserved=1)
        owner = HolderRef(HOLDER_KIND_SEQ, 100)
        trie0 = HolderRef(HOLDER_KIND_TRIE, 0)
        matcher = HolderRef(HOLDER_KIND_SEQ, 200)
        pages = pool.reserve(owner, pool.kv_family, 1)
        page = int(pages[0])

        # owner alloc -> trie retain
        pool.retain(trie0, pages)
        assert pool.page_ref_count(page) == 2
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRIE: 1}
        assert pool.is_evictable(np.array([page])) is False
        pool.check_invariants()

        # owner free: trie survives; sequence count drops
        pool.release(owner, pages)
        assert pool.page_ref_count(page) == 1
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_TRIE: 1}
        assert pool.is_evictable(np.array([page])) is True
        pool.check_invariants()

        # matcher retains the cached prefix
        pool.retain(matcher, pages)
        assert pool.page_ref_count(page) == 2
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_SEQ: 1, HOLDER_KIND_TRIE: 1}
        assert pool.is_evictable(np.array([page])) is False
        pool.check_invariants()

        # matcher free: back to the lone trie holder
        pool.release(matcher, pages)
        assert pool.page_ref_count(page) == 1
        assert pool.page_holder_kinds(page) == {HOLDER_KIND_TRIE: 1}
        assert pool.is_evictable(np.array([page])) is True
        pool.check_invariants()

        # trie eviction frees the last reference: only here is the page free
        pool.release(trie0, pages)
        assert pool.page_ref_count(page) == 0
        assert pool.page_holder_kinds(page) == {}
        assert pool.is_evictable(np.array([page])) is False
        pool.check_invariants()
