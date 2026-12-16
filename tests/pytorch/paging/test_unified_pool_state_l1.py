# Copyright (c) OpenMMLab. All rights reserved.
"""L1 state suite for the unified block pool (DESIGN §4 PR-C1b-ii, §5 L1).

CPU-only, fast, deterministic. Covers admit-time physical reservation,
the bidirectional convergence loop, the reject prefilter, small-pool
max-concurrency admission, holder-leak injection for every holder kind,
zero-block semantics, the legacy off-mode fixture, and the
``get_num_free_optional`` retirement across all 7 unified sites.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.consts import (FAMILY_KV_PAGE, FAMILY_STATE_AUX, FAMILY_STATE_UNIT_CONV,
                                     FAMILY_STATE_UNIT_REC)
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, SequenceMeta
from lmdeploy.pytorch.paging.block_manager import build_block_manager
from lmdeploy.pytorch.paging.block_manager.base_block_manager import LogicalAllocator
from lmdeploy.pytorch.paging.block_pool import BlockPool
from lmdeploy.pytorch.paging.block_pool.contracts import (HOLDER_KIND_CHECKPOINT, HOLDER_KIND_RESERVATION,
                                                          HOLDER_KIND_SEQ, HOLDER_KIND_STATE_AUX,
                                                          HOLDER_KIND_TRIE, HolderRef, UnitFamily)
from lmdeploy.pytorch.paging.block_pool.geometry import UnifiedPoolGeometry
from lmdeploy.pytorch.paging.block_trie.compact_checkpoint import SSMStateCheckpointLifecycle
from lmdeploy.pytorch.paging.block_trie.node import Node, NodeStateCheckpoint
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.paging.eviction_helper.recompute_eviction_helper import RecomputeEvictionHelper
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.paging.state_manager import StateManager, build_state_manager
from tests.pytorch.compact_state_reference import StateAccessRow, checkpoint_ready, submit

BLOCK_BYTES = 64
PAGE_BYTES = 16
PAGES_PER_BLOCK = 4
STATE_SIGMAS = {FAMILY_STATE_UNIT_CONV: 32, FAMILY_STATE_UNIT_REC: 64, FAMILY_STATE_AUX: 16}


def make_geometry(num_unified_blocks, *, aux=False, rec=False):
    """Scheme-A geometry with tiny 64B blocks (4 pages) for fast tests."""
    families = {FAMILY_KV_PAGE: UnitFamily(FAMILY_KV_PAGE, g=PAGE_BYTES, sigma=PAGE_BYTES, num_units=0)}
    for name, wanted in ((FAMILY_STATE_UNIT_CONV, True), (FAMILY_STATE_UNIT_REC, rec), (FAMILY_STATE_AUX, aux)):
        if wanted:
            sigma = STATE_SIGMAS[name]
            families[name] = UnitFamily(name, g=sigma, sigma=sigma, num_units=0)
    num_gpu_blocks = (num_unified_blocks - 1) * PAGES_PER_BLOCK
    pool_bytes = num_unified_blocks * BLOCK_BYTES
    families = {
        name: UnitFamily(name, g=family.g, sigma=family.sigma, num_units=pool_bytes // family.g, zero_id=0)
        for name, family in families.items()
    }
    return UnifiedPoolGeometry(unified=True,
                               page_bytes=PAGE_BYTES,
                               block_bytes=BLOCK_BYTES,
                               pages_per_block=PAGES_PER_BLOCK,
                               num_gpu_blocks=num_gpu_blocks,
                               num_unified_blocks=num_unified_blocks,
                               kv_base_offset_bytes=BLOCK_BYTES,
                               pool_bytes=pool_bytes,
                               families=families)


def make_pool(num_unified_blocks, *, aux=False, rec=False, num_gpu_reserved=1):
    return BlockPool(make_geometry(num_unified_blocks, aux=aux, rec=rec), num_gpu_reserved=num_gpu_reserved)


def make_owner(pool, *, requests=2, width=4, checkpoints=2, store=0, aux_family=False,
               families=(FAMILY_STATE_UNIT_CONV, )):
    capacity = SSMStateCapacity(requests + 1, width, checkpoints, store)
    return SSMStateManager(capacity, families, auxiliary_family=aux_family, block_pool=pool)


def reservation_holders(pool, family_name):
    """All reservation holders currently registered under one family."""
    found = {}
    for key, counter in pool._unit_holders.items():
        if not isinstance(key, tuple) or key[0] != family_name:
            continue
        for holder, count in counter.items():
            if holder.kind == HOLDER_KIND_RESERVATION:
                found[holder] = found.get(holder, 0) + count
    return found


def holders_of_kind(pool, kind, family_name):
    found = {}
    for key, counter in pool._unit_holders.items():
        if not isinstance(key, tuple) or key[0] != family_name:
            continue
        for holder, count in counter.items():
            if holder.kind == kind:
                found[holder] = found.get(holder, 0) + count
    return found


def bind_liveness(pool, owner, allocator, trie):
    """Mirror the Scheduler unified wiring for component-level tests."""
    pool.bind_state_queries(access_query=owner.has_in_flight_access,
                            writer_query=owner.has_active_writer,
                            reserved_phase_query=owner.has_reserved_phase)
    pool.register_liveness_check(lambda: pool.reconcile_logical_allocator(allocator))
    pool.register_liveness_check(owner.check_pool_liveness)
    if isinstance(trie.state_checkpoints, SSMStateCheckpointLifecycle):
        pool.register_liveness_check(
            lambda pool=pool: trie.state_checkpoints.check_frozen_tail_liveness(pool))


def make_component_stack(num_unified_blocks, *, requests=2, width=1, checkpoints=2, num_cpu=4,
                         num_gpu_reserved=1, aux=False, rec=False):
    """Pool + owner + allocator + trie with the Scheduler liveness wiring."""
    pool = make_pool(num_unified_blocks, aux=aux, rec=rec, num_gpu_reserved=num_gpu_reserved)
    families = (FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC) if rec else (FAMILY_STATE_UNIT_CONV, )
    owner = make_owner(pool, requests=requests, width=width, checkpoints=checkpoints,
                       aux_family=aux, families=families)
    allocator = LogicalAllocator(num_cpu, pool.geometry.num_gpu_blocks, num_gpu_reserved, block_pool=pool)
    from lmdeploy.pytorch.paging.block_trie import BlockTrie
    trie = BlockTrie(allocator=allocator, block_size=16, enabled=True, checkpoint_state_manager=owner)
    bind_liveness(pool, owner, allocator, trie)
    return pool, owner, allocator, trie


def add_trie_leaf(allocator, kv_lifecycle, block_hash):
    """Register one trie-owned KV leaf over one freshly reserved page."""
    holder = HolderRef(HOLDER_KIND_TRIE, 0)
    logical = allocator.allocate(1, 'gpu', holder=holder)
    node = Node(block_hash=block_hash, block_id=int(logical[0]), token_ids=np.arange(16, dtype=np.int64) + block_hash)
    kv_lifecycle.leaves.add(node)
    return node


def index_published_checkpoint(lifecycle, reference, step=16, block_hash=0):
    """Attach a ready compact checkpoint to a trie node and index it."""
    node = Node(block_hash=block_hash, block_id=-1, token_ids=np.arange(16, dtype=np.int64) + block_hash,
                prefix_len=step)
    node.state_checkpoint = NodeStateCheckpoint(slot=reference.unit_id,
                                                step=step,
                                                state_reference=reference,
                                                published=True,
                                                exact_match_data=SimpleNamespace(tail_hash=block_hash))
    lifecycle._index.add(node)
    return node


def make_eviction_helper(pool, owner, allocator, trie):
    block_manager = build_block_manager(SimpleNamespace(num_cpu_blocks=4,
                                                        num_gpu_blocks=pool.geometry.num_gpu_blocks,
                                                        window_size=-1,
                                                        num_reserved_gpu_blocks=1,
                                                        dcp=1),
                                        block_pool=pool)
    load_coordinator = SimpleNamespace(is_remote_ready=lambda seq: False,
                                       connector=None,
                                       release_tracking=lambda seq: None)
    return RecomputeEvictionHelper(block_manager=block_manager,
                                   block_trie=trie,
                                   state_manager=owner,
                                   load_coordinator=load_coordinator,
                                   is_ssm=True)


def fake_seq(num_tokens=0):
    return SimpleNamespace(num_all_ids=num_tokens,
                           kv_token_limit=None,
                           logical_blocks=[],
                           block_size=16,
                           num_blocks=0,
                           logical_state=-1,
                           prefill_trace=None,
                           prefix_cache=SimpleNamespace(suppress_match_stats=False),
                           state=SimpleNamespace(release_paging_resources=lambda: None))


def make_unified_scheduler(num_unified_blocks, *, requests=2, width=1, checkpoints=0, apc=False,
                           num_reserved=1, max_batches=None):
    geom = make_geometry(num_unified_blocks)
    max_batches = max_batches if max_batches is not None else requests
    config = CacheConfig(max_batches=max_batches,
                         block_size=16,
                         num_cpu_blocks=4,
                         num_gpu_blocks=geom.num_gpu_blocks,
                         num_reserved_gpu_blocks=num_reserved,
                         enable_prefix_caching=apc,
                         num_state_caches=requests + 1 + checkpoints,
                         prefix_cache_state_budget=checkpoints,
                         state_families=(FAMILY_STATE_UNIT_CONV, ),
                         states_shapes=[((2, ), torch.float32)])
    config.compact_state_capacity = SSMStateCapacity(requests + 1, width, checkpoints)
    config.unified_pool_enabled = True
    config.unified_pool_geometry = geom
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    scheduler = Scheduler(SchedulerConfig(max_batches=max_batches,
                                          max_session_len=512,
                                          max_request_output_len=64,
                                          eviction_type='recompute'),
                          config,
                          seq_meta=SequenceMeta(16, strategy=ARSequenceStrategy()))
    return scheduler


# ----------------------------------------------------------------------
# Admit-time physical reservation (promotion commitment)
# ----------------------------------------------------------------------
class TestAdmitTimeReservation:

    def test_bank_width_1_prefill_has_no_reservation(self):
        pool = make_pool(4)
        owner = make_owner(pool, requests=1, width=1, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        assert len(bank.unit_ids) == 1
        assert bank.reserved_unit_ids == ()
        assert reservation_holders(pool, FAMILY_STATE_UNIT_CONV) == {}
        active = holders_of_kind(pool, FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_CONV)
        assert active == {HolderRef(FAMILY_STATE_UNIT_CONV, bank.unit_ids[0]): 1}
        pool.check_invariants()

    def test_bank_width_4_prefill_reserves_three_units(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        assert len(bank.unit_ids) == 1
        assert len(bank.reserved_unit_ids) == 3
        assert set(bank.reserved_unit_ids).isdisjoint(bank.unit_ids)
        reservations = reservation_holders(pool, FAMILY_STATE_UNIT_CONV)
        assert reservations == {HolderRef(HOLDER_KIND_RESERVATION, bank.auxiliary_id): 3}
        # Every reserved logical id is bound in the translation table.
        for uid in bank.reserved_unit_ids:
            physical = owner.translation.physical(uid)[FAMILY_STATE_UNIT_CONV]
            assert physical > 0
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_decode_bank_takes_all_units_active(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank()
        assert len(bank.unit_ids) == 4 and bank.reserved_unit_ids == ()
        assert reservation_holders(pool, FAMILY_STATE_UNIT_CONV) == {}
        pool.check_invariants()

    def test_aux_family_reservation_count_1(self):
        pool = make_pool(5, aux=True)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1, aux_family=True)
        bank = owner.allocate_bank(prefill=True)
        assert bank.aux_physical_id is not None
        aux_holders = holders_of_kind(pool, HOLDER_KIND_STATE_AUX, FAMILY_STATE_AUX)
        assert aux_holders == {HolderRef(HOLDER_KIND_STATE_AUX, bank.auxiliary_id): 1}
        slot = bank.auxiliary_id
        assert int(owner.translation._table[FAMILY_STATE_AUX][slot]) == bank.aux_physical_id
        # The aux slot keeps the whole block live and unrepurposable.
        aux_block = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, bank.aux_physical_id)[0]
        assert pool._block_live(aux_block) >= 1
        assert not pool.repurposable(aux_block)
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)
        assert bank.aux_physical_id is None
        assert holders_of_kind(pool, HOLDER_KIND_STATE_AUX, FAMILY_STATE_AUX) == {}
        assert int(owner.translation._table[FAMILY_STATE_AUX][slot]) == slot
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_promotion_stealing_injection_exhausted_pool_still_promotes(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        free_pages = pool.num_free(pool.kv_family)
        assert free_pages > 0
        pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, free_pages)
        with pytest.raises(MemoryError):
            pool.reserve(HolderRef(HOLDER_KIND_SEQ, 1), pool.kv_family, 1)
        # Zero free pages and zero fungible blocks: a fresh allocation is
        # impossible, but promotion is a pure holder transfer.
        assert not pool.can_reserve_joint({FAMILY_KV_PAGE: 1})
        assert owner.promote_to_decode(bank) is True
        assert bank.phase == 'decode'
        assert len(bank.unit_ids) == 4
        assert bank.reserved_unit_ids == ()
        assert reservation_holders(pool, FAMILY_STATE_UNIT_CONV) == {}
        conv = holders_of_kind(pool, FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_CONV)
        assert sum(conv.values()) == 4
        assert set(conv) == {HolderRef(FAMILY_STATE_UNIT_CONV, uid) for uid in bank.unit_ids}
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_promotion_is_idempotent(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        assert owner.promote_to_decode(bank) is True
        ids = bank.unit_ids
        assert owner.promote_to_decode(bank) is True
        assert bank.unit_ids == ids
        assert owner.promote_to_decode(bank) is True

    def test_cancellation_releases_unused_reservations(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        owner.release_bank(bank)
        assert bank.reserved_unit_ids == ()
        assert reservation_holders(pool, FAMILY_STATE_UNIT_CONV) == {}
        assert not owner._units and not owner._banks
        # Every state block is empty and flip-eligible again.
        assert pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 4})
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_in_flight_access_blocks_repurposable_until_reclaim(self):
        pool = make_pool(4)
        owner = make_owner(pool, requests=1, width=1, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        unit_id = bank.unit_ids[0]
        physical = owner._units[unit_id].physical_ids[FAMILY_STATE_UNIT_CONV]
        block = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_UNIT_CONV, physical)[0]
        row = StateAccessRow(bank, 0, (unit_id, ), None)
        access = submit(owner, (row, ), stream=bank.stream)
        assert owner.has_in_flight_access(block) is True
        assert pool.repurposable(block) is False
        owner.acknowledge(access.access_id)
        owner.release_bank(bank)
        assert owner.has_in_flight_access(block) is False
        assert pool.repurposable(block) is True
        pool.check_invariants()


# ----------------------------------------------------------------------
# can_reserve_joint exactness and repurpose telemetry
# ----------------------------------------------------------------------
class TestJointReservation:

    def test_off_mode_joint_checks(self):
        pool = BlockPool.for_off_mode(8, num_gpu_reserved=2, page_bytes=16)
        assert pool.can_reserve_joint({FAMILY_KV_PAGE: 6}) is True
        assert pool.can_reserve_joint({FAMILY_KV_PAGE: 7}) is False
        assert pool.can_reserve_joint({FAMILY_KV_PAGE: 0, FAMILY_STATE_UNIT_CONV: 1}) is False
        assert pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 0}) is True

    def test_unified_joint_exact_feasibility(self):
        pool = make_pool(6)
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        # One conv slot flips block 2; block 1's pages and all of block 3's
        # pages are held by sequences; block 2 is then filled completely.
        uid1 = int(pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 99), conv, 1)[0])
        block2 = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_UNIT_CONV, uid1)[0]
        assert pool._block_type[block2] == FAMILY_STATE_UNIT_CONV
        pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, 3)
        kv_pages = pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, 4)
        block3 = pool._kv_block(int(kv_pages[0]))
        assert block3 != block2 and block3 != 1
        uid2 = int(pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 98), conv, 1)[0])
        assert pool.geometry.unit_id_to_block_slot(FAMILY_STATE_UNIT_CONV, uid2)[0] == block2
        # Blocks 4 and 5 stay completely empty KV-typed blocks: two fungible.
        assert pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 4}) is True
        assert pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 5}) is False
        # Mixed: one conv block + one KV block of pages fit together.
        assert pool.can_reserve_joint({
            FAMILY_STATE_UNIT_CONV: 2,
            FAMILY_KV_PAGE: 4
        }) is True
        assert pool.can_reserve_joint({
            FAMILY_STATE_UNIT_CONV: 2,
            FAMILY_KV_PAGE: 9
        }) is False
        assert pool.can_reserve_joint({'unknown_family': 1}) is False
        assert pool.has_repurposable_block(exclude_family=FAMILY_KV_PAGE) is False
        assert pool.has_repurposable_block(exclude_family=FAMILY_STATE_UNIT_CONV) is True
        pool.check_invariants()

    def test_repurpose_count_and_consumption(self):
        pool = make_pool(4)
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        assert pool.repurpose_count == 0
        assert pool.consume_newly_repurposed_blocks() == ()
        uids = pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 5), conv, 1)
        flipped = pool.consume_newly_repurposed_blocks()
        assert flipped == (pool.geometry.unit_id_to_block_slot(FAMILY_STATE_UNIT_CONV, int(uids[0]))[0], )
        assert pool.repurpose_count == 1
        assert pool.consume_newly_repurposed_blocks() == ()
        pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, 1)
        # Freeing the conv slot frees the block again; the next conv reserve
        # reuses the existing conv block without a new flip.
        pool.release(HolderRef(FAMILY_STATE_UNIT_CONV, 5), uids, family=conv)
        assert pool.repurpose_count == 1
        pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 6), conv, 2)
        assert pool.consume_newly_repurposed_blocks() == ()
        assert pool.repurpose_count == 1


# ----------------------------------------------------------------------
# Bidirectional convergence loop (DESIGN §3.6, blind-review B-1)
# ----------------------------------------------------------------------
class TestConvergenceLoop:

    def test_kv_scattered_in_trie_blocks_state_flip(self):
        pool, owner, allocator, trie = make_component_stack(4, requests=1, width=1, checkpoints=1)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        pages = pool.geometry.num_gpu_blocks - 1
        for i in range(pages):
            add_trie_leaf(allocator, trie._kv_lifecycle, i)
        assert not pool.has_repurposable_block()
        assert owner.can_reserve_runtime_bank() is False
        assert helper.try_make_capacity_for(fake_seq(), [], 0) is True
        # The convergence loop freed a whole KV-typed block, which the state
        # admission then flips (the flip happens at reserve time).
        assert pool.has_repurposable_block()
        assert owner.can_reserve_runtime_bank() is True
        bank = owner.allocate_bank(prefill=True)
        assert pool.repurpose_count >= 1
        assert pool.consume_newly_repurposed_blocks()
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)

    def test_state_checkpoints_block_kv_flip(self):
        pool, owner, allocator, trie = make_component_stack(4, requests=2, width=1, checkpoints=4)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        lifecycle = trie.state_checkpoints
        bank = owner.allocate_bank(prefill=True)
        references = [checkpoint_ready(owner, bank, 64) for _ in range(3)]
        for i, reference in enumerate(references):
            index_published_checkpoint(lifecycle, reference, block_hash=i)
        # All conv slots live; the only KV-typed block 1 keeps 3 free pages,
        # so KV fits alone but the joint demand needs a fungible block.
        assert not pool.has_repurposable_block()
        indexed = list(lifecycle._index.unique_nodes())
        assert len(indexed) == 3
        seq = fake_seq(num_tokens=16)  # 1 KV page + one full bank
        assert helper.try_make_capacity_for(seq, [], 0) is True
        # One non-frozen checkpoint was evicted; the bank's own slot survived.
        remaining = list(lifecycle._index.unique_nodes())
        assert len(remaining) == 2
        assert owner.can_reserve_runtime_bank() is True
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)

    def test_one_empty_block_does_not_satisfy_a_multi_family_bank(self):
        """Regression (2026-12-16, engine waves trace): with the conv family
        exactly full, one empty block cannot host a {conv: 1, rec: 1} bank;
        the state-direction loop must keep evicting trie leaves instead of
        returning False with pages still evictable (admission stalled at the
        completion rate under multi-wave loads)."""
        pool, owner, allocator, trie = make_component_stack(7, requests=3, width=1, checkpoints=0, rec=True)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        # Block 1 hosts the reserved page 0, one trie-owned dead leaf and two
        # free pages: a persistent KV-typed block whose free pages can cover
        # the KV part of the demand. Block 2 holds three dead leaves over one
        # free page: emptying it is the only way to free a second block.
        add_trie_leaf(allocator, trie._kv_lifecycle, 0)
        live_holder = HolderRef(HOLDER_KIND_SEQ, 800)
        for _ in range(2):
            allocator.allocate(1, 'gpu', holder=live_holder)
        for block_hash in (1, 2, 3):
            add_trie_leaf(allocator, trie._kv_lifecycle, block_hash)
        # Two banks fill the conv family exactly (both units of block 3) and
        # the rec family (blocks 4 and 5), leaving only block 6 empty.
        bank = owner.allocate_bank(prefill=True)
        bank2 = owner.allocate_bank(prefill=True)
        # Both families are exactly full; one empty block (block 6) exists
        # but a bank needs one block per family.
        assert pool.has_repurposable_block() is True
        assert owner.can_reserve_runtime_bank() is False
        assert pool.can_reserve_joint(owner.runtime_bank_demands()) is False
        seq = fake_seq(num_tokens=16)  # 1 KV page + one full bank
        assert helper.try_make_capacity_for(seq, [], 0) is True
        # The loop emptied the KV-typed block instead of returning early.
        assert len(list(trie._kv_lifecycle.leaves)) == 0
        assert owner.can_reserve_runtime_bank() is True
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)
        owner.release_bank(bank2)

    def test_joint_deficit_and_same_segment_recheck(self):
        pool, owner, allocator, trie = make_component_stack(5, requests=2, width=1, checkpoints=2)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        bank = owner.allocate_bank(prefill=True)
        reference = checkpoint_ready(owner, bank, 64)
        index_published_checkpoint(trie.state_checkpoints, reference, block_hash=0)
        # 10 trie leaves scatter over the KV blocks: exactly 1 free page
        # remains, and the single free conv slot is the only state capacity.
        for i in range(10):
            add_trie_leaf(allocator, trie._kv_lifecycle, i)
        free_pages = pool.num_free(pool.kv_family)
        assert free_pages == 1
        seq = fake_seq(num_tokens=32)  # needs 2 KV pages + one full bank
        assert pool.can_reserve_joint({FAMILY_KV_PAGE: 2}) is False
        assert helper.try_make_capacity_for(seq, [], 0) is True
        # Both directions converged inside one write segment.
        assert pool.num_free(pool.kv_family) >= 2
        assert owner.can_reserve_runtime_bank() is True
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)

    def test_convergence_exhaustion_returns_false_without_livelock(self):
        pool, owner, allocator, trie = make_component_stack(4, requests=1, width=1, checkpoints=1)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        bank = owner.allocate_bank(prefill=True)
        # No trie leaves, no indexed checkpoints: KV pages held by bare
        # sequence holders cannot be evicted by the convergence loop.
        remaining = pool.num_free(pool.kv_family)
        allocator.allocate(remaining, 'gpu', holder=HolderRef(HOLDER_KIND_SEQ, 0))
        seq = fake_seq(num_tokens=64)  # needs 4 KV pages: none available
        assert helper.try_make_capacity_for(seq, [], 0) is False
        pool.check_invariants()
        owner.check_pool_liveness()
        owner.release_bank(bank)

    def test_preempting_evictable_sequences_converges(self):
        pool, owner, allocator, trie = make_component_stack(3, requests=2, width=1, checkpoints=1)
        helper = make_eviction_helper(pool, owner, allocator, trie)
        first = fake_seq(num_tokens=16)
        assert helper.try_make_capacity_for(first, [], 0) is True
        owner.allocate(first)
        assert first.logical_state >= 0
        # The published (but unindexed) checkpoint occupies the last conv
        # slot, and no trie leaf exists: convergence alone cannot help.
        checkpoint_ready(owner, owner.bank_for(first), 64)
        assert not pool.has_repurposable_block()
        second = fake_seq(num_tokens=16)
        assert helper.try_make_capacity_for(second, [], 0) is False
        # Preempting the first sequence releases its bank for the second.
        first.state.release_paging_resources = lambda: owner.free(first)
        assert helper.try_make_capacity_for(second, [first], 0) is True
        assert second.logical_state == -1  # admission stayed at capacity check
        pool.check_invariants()
        owner.check_pool_liveness()


# ----------------------------------------------------------------------
# Reject prefilter (DESIGN §3.6 third semantic change)
# ----------------------------------------------------------------------
class TestRejectPrefilter:

    def test_exceeds_unified_pool_capacity_math(self):
        scheduler = make_unified_scheduler(5, requests=1, width=1)
        seq = scheduler.add_session(0).add_sequence([1] * 17)
        # (17 + 512 + 15) // 16 = 34 pages > (5 - 1 - 1) * 4 - 1 = 11.
        assert scheduler._prefill_scheduler.exceeds_unified_pool_capacity(seq) is True
        seq.sampling_param.max_new_tokens = 1
        assert scheduler._prefill_scheduler.exceeds_unified_pool_capacity(seq) is False
        # Off-mode pools never trigger the prefilter.
        allocator = scheduler.block_manager.allocator
        saved_pool = allocator._block_pool
        allocator._block_pool = BlockPool.for_off_mode(16, num_gpu_reserved=1)
        try:
            assert scheduler._prefill_scheduler.exceeds_unified_pool_capacity(seq) is False
        finally:
            allocator._block_pool = saved_pool

    def test_oversized_request_rejected_cleanly_without_head_of_line(self):
        scheduler = make_unified_scheduler(5, requests=2, width=1, max_batches=2)
        oversized = scheduler.add_session(0).add_sequence([1] * 17)  # default max_new=512
        fitting = scheduler.add_session(1).add_sequence([2] * 16,
                                                       sampling_param=SamplingParam(max_new_tokens=32))
        output = scheduler.schedule(is_prefill=True)
        # The doomed request is terminated, the healthy one is admitted.
        assert output.running == [fitting]
        assert oversized.status == MessageStatus.STOPPED
        assert oversized.num_blocks == 0 and oversized.logical_state == -1
        assert fitting.status == MessageStatus.READY
        scheduler.block_pool.check_invariants()

    def test_fitting_request_admitted_with_current_demand(self):
        scheduler = make_unified_scheduler(5, requests=1, width=1)
        seq = scheduler.add_session(0).add_sequence([1] * 16,
                                                    sampling_param=SamplingParam(max_new_tokens=32))
        output = scheduler.schedule(is_prefill=True)
        assert output.running == [seq]
        assert seq.status == MessageStatus.READY
        bank = scheduler.state_manager.bank_for(seq)
        assert len(bank.unit_ids) == 1
        scheduler.block_pool.check_invariants()


# ----------------------------------------------------------------------
# Small-pool max-concurrency admission
# ----------------------------------------------------------------------
class TestSmallPoolConcurrency:

    def test_admission_up_to_capacity_then_clean_failure(self):
        # N_B = 1 (zero) + num_families (kv + conv -> 1 state block) + 1.
        scheduler = make_unified_scheduler(3, requests=3, width=1, max_batches=3)
        pool = scheduler.block_pool
        owner = scheduler.state_manager
        seqs = [
            scheduler.add_session(i).add_sequence([1] * 16,
                                                  sampling_param=SamplingParam(max_new_tokens=16))
            for i in range(3)
        ]
        output = scheduler.schedule(is_prefill=True)
        # Two banks fit (2 conv slots in the single state block); the third
        # is refused cleanly and stays WAITING.
        assert output.running == seqs[:2]
        assert seqs[2].status == MessageStatus.WAITING
        assert seqs[2].num_blocks == 0
        pool.check_invariants()
        owner.check_pool_liveness()
        # Releasing capacity admits the third request without corruption.
        scheduler.end_session(0)
        scheduler.end_session(1)
        output = scheduler.schedule(is_prefill=True)
        assert output.running == [seqs[2]]
        pool.check_invariants()
        owner.check_pool_liveness()
        scheduler.end_session(2)
        assert not owner._banks and not owner._units
        pool.check_invariants()
        owner.check_pool_liveness()


# ----------------------------------------------------------------------
# Holder-leak injection: check_invariants must raise for every kind
# ----------------------------------------------------------------------
class TestLeakInjection:
    """Every holder kind must trip at least one registered I5 hook."""

    def setup_stack(self):
        pool, owner, allocator, trie = make_component_stack(4, requests=1, width=1, checkpoints=1)
        return pool, owner, allocator, trie

    def _expect_invariants_raise(self, pool):
        with pytest.raises((ValueError, AssertionError)):
            pool.check_invariants()

    def test_seq_holder_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        pool.reserve(HolderRef(HOLDER_KIND_SEQ, 7), pool.kv_family, 1)
        self._expect_invariants_raise(pool)

    def test_trie_holder_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        pool.reserve(HolderRef(HOLDER_KIND_TRIE, 7), pool.kv_family, 1)
        self._expect_invariants_raise(pool)

    def test_checkpoint_holder_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        pool.reserve(HolderRef(HOLDER_KIND_CHECKPOINT, 3), pool.kv_family, 1)
        self._expect_invariants_raise(pool)

    def test_frozen_tail_registry_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        page = pool.num_gpu_reserved  # first allocatable page is free
        trie.state_checkpoints._frozen_holders[page] = HolderRef(HOLDER_KIND_CHECKPOINT, 41)
        self._expect_invariants_raise(pool)

    def test_retired_tail_class_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        page = pool.num_gpu_reserved
        trie.state_checkpoints._retired_tails.append(
            NodeStateCheckpoint(slot=0, step=16, frozen_block_id=page))
        self._expect_invariants_raise(pool)

    def test_failed_node_class_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        page = pool.num_gpu_reserved
        node = Node(block_hash=1, block_id=-1, token_ids=np.arange(16, dtype=np.int64), prefix_len=16)
        trie.state_checkpoints._failed_nodes[node] = NodeStateCheckpoint(slot=0,
                                                                         step=16,
                                                                         frozen_block_id=page)
        self._expect_invariants_raise(pool)

    def test_reservation_holder_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        pool.reserve(HolderRef(HOLDER_KIND_RESERVATION, 9), conv, 1)
        self._expect_invariants_raise(pool)

    def test_state_unit_conv_holder_leak(self):
        pool, owner, allocator, trie = self.setup_stack()
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 4242), conv, 1)
        self._expect_invariants_raise(pool)

    def test_state_unit_rec_holder_leak(self):
        pool, owner, allocator, trie = make_component_stack(4, rec=True)
        rec = pool.geometry.families[FAMILY_STATE_UNIT_REC]
        pool.reserve(HolderRef(FAMILY_STATE_UNIT_REC, 17), rec, 1)
        with pytest.raises((ValueError, AssertionError)):
            pool.check_invariants()

    def test_state_aux_holder_leak(self):
        pool, owner, allocator, trie = make_component_stack(4, aux=True)
        aux = pool.geometry.families[FAMILY_STATE_AUX]
        pool.reserve(HolderRef(HOLDER_KIND_STATE_AUX, 6), aux, 1)
        with pytest.raises((ValueError, AssertionError)):
            pool.check_invariants()


# ----------------------------------------------------------------------
# Zero-block semantics (Scheme A ruling)
# ----------------------------------------------------------------------
class TestZeroBlock:

    def test_block_zero_never_leased_or_flipped(self):
        pool = make_pool(3)
        owner = make_owner(pool, requests=1, width=1, checkpoints=1)
        assert pool._block_type[0] == 'zero'
        assert pool.repurpose_count == 0
        bank = owner.allocate_bank(prefill=True)
        pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, pool.num_free(pool.kv_family))
        assert pool._block_type[0] == 'zero'
        assert pool._block_live(0) == 0
        assert not pool.repurposable(0)
        for key in pool._unit_holders:
            if isinstance(key, tuple):
                assert key[1] != 0, 'zero block leased to a state slot'
        for page in pool._live_pages():
            assert pool._kv_block(page) != 0, 'zero block leased to a KV page'
        pool.check_invariants()
        owner.release_bank(bank)

    def test_unit_id_zero_never_allocated_any_family(self):
        pool = make_pool(5, aux=True)
        owner = make_owner(pool,
                           requests=2,
                           width=1,
                           checkpoints=2,
                           aux_family=True,
                           families=(FAMILY_STATE_UNIT_CONV, ))
        # Exhaust every family: 2 banks + aux + 2 checkpoints.
        banks = [owner.allocate_bank(prefill=True) for _ in range(2)]
        references = [checkpoint_ready(owner, banks[0], 32) for _ in range(2)]
        seen_state_uids = set(banks[0].unit_ids) | set(banks[1].unit_ids) | {r.unit_id for r in references}
        seen_aux = {bank.aux_physical_id for bank in banks}
        assert 0 not in seen_state_uids
        assert 0 not in seen_aux
        assert all(aux_id > 0 for aux_id in seen_aux)
        while owner.allocator.get_num_free():
            assert owner.allocator.allocate() > 0
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_reserved_dummy_page_never_leased(self):
        pool = make_pool(3, num_gpu_reserved=1)
        free_pages = pool.num_free(pool.kv_family)
        pages = pool.reserve(HolderRef(HOLDER_KIND_SEQ, 0), pool.kv_family, free_pages)
        assert 0 not in pages.tolist()
        with pytest.raises(MemoryError):
            pool.reserve(HolderRef(HOLDER_KIND_SEQ, 1), pool.kv_family, 1)
        pool.check_invariants()


# ----------------------------------------------------------------------
# V4-shaped legacy fixture (off mode untouched)
# ----------------------------------------------------------------------
class TestLegacyFixture:

    def test_legacy_state_manager_and_off_mode_pool(self):
        config = CacheConfig(max_batches=2, block_size=16, num_cpu_blocks=4, num_gpu_blocks=16)
        assert config.compact_state_capacity is None
        assert getattr(config, 'unified_pool_enabled', False) is False
        state_manager = build_state_manager(config)
        assert isinstance(state_manager, StateManager)
        block_manager = build_block_manager(config)
        pool = block_manager.block_pool
        assert pool.geometry.unified is False
        assert pool.repurposable(2) is False
        assert pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 1}) is False
        assert pool.can_reserve_joint({FAMILY_KV_PAGE: 14}) is True

    def test_legacy_scheduler_unchanged(self):
        from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
        config = CacheConfig(max_batches=1,
                             block_size=16,
                             num_cpu_blocks=4,
                             num_gpu_blocks=16,
                             enable_prefix_caching=True,
                             states_shapes=[])
        scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=128,
                                              max_request_output_len=64,
                                              eviction_type='recompute'),
                              config,
                              seq_meta=SequenceMeta(16, strategy=ARSequenceStrategy()))
        assert scheduler.block_pool.geometry.unified is False
        assert isinstance(scheduler.state_manager, StateManager)
        seq = scheduler.add_session(0).add_sequence([1] * 17)
        output = scheduler.schedule(is_prefill=True)
        assert output.running == [seq]
        scheduler.block_pool.check_invariants()

    def test_off_mode_ssm_owner_keeps_credit_mechanism(self):
        owner = SSMStateManager(SSMStateCapacity(2, 4, 0, 0))
        assert owner._block_pool is None
        bank = owner.allocate_bank(prefill=True)
        assert len(bank.unit_ids) == 1
        free = owner.get_num_free()
        # Off mode still subtracts the decode-expansion credits.
        assert owner.get_num_free_optional() == free - 3
        with pytest.raises(RuntimeError, match='No free states'):
            owner.reserve_checkpoint(bank, 64)
        assert owner.can_reserve_runtime_bank() is False
        owner.release_bank(bank)


# ----------------------------------------------------------------------
# get_num_free_optional retirement across all 7 unified sites
# ----------------------------------------------------------------------
class TestOptionalRetirement:

    def test_unified_no_credit_subtraction_and_site_reserve_checkpoint(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=4, checkpoints=1)
        bank = owner.allocate_bank(prefill=True)
        free = owner.get_num_free()
        assert free == 1
        # Unified mode never subtracts expansion credits.
        assert owner.get_num_free_optional() == free
        # Site compact_state.reserve_checkpoint: succeeds even though the
        # off-mode credit bookkeeping would have reported zero optional.
        reference = owner.reserve_checkpoint(bank, 64)
        assert reference.unit_id not in bank.unit_ids
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_site_reserve_decode_snapshot(self):
        pool = make_pool(5)
        owner = make_owner(pool, requests=1, width=1, checkpoints=2)
        bank = owner.allocate_bank(prefill=True)
        assert owner.promote_to_decode(bank) is True
        access = owner.submit_decode((bank, ))
        reference = owner.reserve_decode_snapshot(access.access_id, bank, 32)
        assert reference.unit_id not in bank.unit_ids
        owner.acknowledge(access.access_id)
        pool.check_invariants()

    def test_site_submit_load_with_auxiliary_runtime(self):
        pool = make_pool(4)
        capacity = SSMStateCapacity(3, 1, 1, 0, runtime_is_auxiliary=True, load_budget=1)
        owner = SSMStateManager(capacity, (FAMILY_STATE_UNIT_CONV, ), block_pool=pool)
        bank = owner.allocate_bank()
        assert len(bank.unit_ids) == 0
        assert owner.get_num_free_optional() == owner.get_num_free()
        access = owner.submit_load(bank, 32)
        assert bank.input_ref is not None
        assert bank.input_ref.unit_id > 0
        owner.complete(access, success=True)
        assert bank.loaded_input == (bank.input_ref.unit_id, 32)
        owner.release_bank(bank)
        pool.check_invariants()
        owner.check_pool_liveness()

    def test_sites_prepare_decode_and_allocate_checkpoint(self):
        scheduler = make_unified_scheduler(5, requests=1, width=1, checkpoints=2, apc=True)
        scheduler.seq_meta.prefill_save_alignment = 0
        owner = scheduler.state_manager
        seq = scheduler.add_session(0).add_sequence([1] * 16,
                                                    sampling_param=SamplingParam(max_new_tokens=32))
        assert scheduler.schedule(is_prefill=True).running == [seq]
        bank = owner.bank_for(seq)
        access = owner.submit_prefill((bank, ))
        owner.acknowledge(access.access_id)
        assert owner.promote_to_decode(bank) is True
        lifecycle = scheduler.block_trie.state_checkpoints
        # Site compact_checkpoint._allocate_checkpoint (via reserve_save).
        state_idx = lifecycle.reserve_save(seq, step=16)
        assert state_idx >= 0
        # Compact publication requires a completed producer; the site under
        # test (the reservation loop) already ran, so drop the reservation.
        lifecycle.discard_save(seq)
        # Site compact_checkpoint.prepare_decode.
        reservations = lifecycle.prepare_decode([seq], [16])
        assert len(reservations) == 1
        # Site compact_checkpoint.reserve_decode_snapshot.
        decode_access = owner.submit_decode((bank, ))
        snapshot = lifecycle.reserve_decode_snapshot(seq, 32, access_id=decode_access.access_id)
        assert snapshot is not None
        scheduler.block_pool.check_invariants()
        owner.check_pool_liveness()

    def test_site_make_load_state_available(self):
        pool = make_pool(4)
        capacity = SSMStateCapacity(3, 1, 1, 0, runtime_is_auxiliary=True, load_budget=1)
        owner = SSMStateManager(capacity, (FAMILY_STATE_UNIT_CONV, ), block_pool=pool)
        allocator = LogicalAllocator(2, pool.geometry.num_gpu_blocks, 1, block_pool=pool)
        from lmdeploy.pytorch.paging.block_trie import BlockTrie
        trie = BlockTrie(allocator=allocator, block_size=16, enabled=False, checkpoint_state_manager=owner)
        # Direct pool holds below are not owner units, so only the gate
        # queries are bound here (no owner-liveness hook).
        pool.bind_state_queries(access_query=owner.has_in_flight_access,
                                writer_query=owner.has_active_writer,
                                reserved_phase_query=owner.has_reserved_phase)
        bank = owner.allocate_bank()
        seq = SimpleNamespace(logical_state=bank.auxiliary_id)
        assert trie.state_checkpoints.make_load_state_available(seq) is True
        owner.release_bank(bank)
        # Occupy every conv slot directly: no runtime bank fits any more and
        # no eviction candidate exists, so the site refuses cleanly.
        conv = pool.geometry.families[FAMILY_STATE_UNIT_CONV]
        pool.reserve(HolderRef(FAMILY_STATE_UNIT_CONV, 77), conv,
                     pool.geometry.slots_per_block(FAMILY_STATE_UNIT_CONV) * 2)
        assert not pool.can_reserve_joint({FAMILY_STATE_UNIT_CONV: 1})
        exhausted = SimpleNamespace(logical_state=-1)
        assert trie.state_checkpoints.make_load_state_available(exhausted) is False
        pool.check_invariants()
