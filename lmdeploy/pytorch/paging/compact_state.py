# Copyright (c) OpenMMLab. All rights reserved.
"""Host ownership of one compact-unit pool; no device or per-token operations.

Private banks belong to requests. Checkpoints remove write permission before publication. References and submitted
accesses independently delay recycling. The caller reports *actual* forward/I/O completion, not dispatch completion.
"""
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from lmdeploy.pytorch.compact_state import DEFAULT_UNIT_FAMILIES
from lmdeploy.pytorch.config import SSMStateCapacity
from lmdeploy.pytorch.consts import FAMILY_STATE_AUX
from lmdeploy.pytorch.paging.block_pool.contracts import (HOLDER_KIND_RESERVATION, HOLDER_KIND_STATE_AUX,
                                                          HolderRef)
from lmdeploy.pytorch.paging.state_translation import StateTranslationTable

if TYPE_CHECKING:
    from lmdeploy.pytorch.messages import SchedulerSequence

Owner = Literal['reservation', 'trie', 'request', 'store']


@dataclass(eq=False)
class _Unit:
    unit_id: int
    bank: 'StateBank | None' = None
    holders: Counter = field(default_factory=Counter)
    accesses: set = field(default_factory=set)
    writers: set = field(default_factory=set)
    boundary: int | None = None
    phase: str | None = None  # failed may precede physical producer completion
    producer: 'StateAccess | None' = None
    producer_bank: 'StateBank | None' = None
    # Unified pool (PR-C1b): per-family physical slot ids and the overriding
    # pool holder while the slot is a bank expansion reservation.
    physical_ids: dict[str, int] = field(default_factory=dict)
    pool_holder: 'HolderRef | None' = None


@dataclass(eq=False)
class StateBank:
    """Request-private unit IDs and independently indexed auxiliary slot.

    ``unit_ids`` is a snapshot, replaced rather than modified during promotion.
    Decode uses the device token boundary to select among these IDs; this owner
    never reads per-token acceptance back to the host. Replay owns only the
    auxiliary slot: empty unit_ids still requires whole-forward access holds.
    """
    auxiliary_id: int
    unit_ids: tuple[int, ...]
    stream: int
    input_ref: 'StateReference | None' = None
    # Logical reservation only. Released producers retain their independent
    # access holds, so a later prefetched chunk may reserve another output.
    pending_checkpoint: 'StateReference | None' = None
    pending_load: 'StateAccess | None' = None
    # One-shot loaded input (unit ID, exact token boundary). After freezing it
    # can be shared, but the worker still needs this first-prefill source bind.
    loaded_input: tuple[int, int] | None = None
    closing: bool = False
    failed: bool = False
    accesses: set = field(default_factory=set)
    # Prefill owns only its current/output units. Decode admission grows this
    # bank before a fixed-width device ring may be submitted.
    phase: Literal['prefill', 'decode'] = 'decode'
    # Unified pool (PR-C1b): promotion-commitment units held as physical
    # reservations in BlockPool until decode promotion, and this bank's
    # auxiliary-family physical slot (None when the pool has no aux family).
    reserved_unit_ids: tuple[int, ...] = ()
    aux_physical_id: int | None = None


@dataclass(eq=False)
class StateReference:
    """One independently releasable holder of a particular physical unit.

    Capture this handle at dispatch/I/O submission. Do not look up a mutable trie node's current slot when completing an
    older operation.
    """
    _unit: _Unit
    owner: Owner
    active: bool = True
    _store_access: 'StateAccess | None' = None

    @property
    def unit_id(self) -> int:
        return self._unit.unit_id

    @property
    def boundary(self) -> int:
        return self._unit.boundary

    @property
    def phase(self) -> str:
        """Physical producer phase; logical release does not imply
        completion."""
        return self._unit.phase

    @property
    def producing(self) -> bool:
        return self.pending_producer is not None

    @property
    def pending_producer(self) -> 'StateAccess | None':
        """Producer ticket requiring ordering, not permission to
        consume/recycle.

        Store first retains a readable reference; its normal worker event wait orders the transfer. This ticket also
        enforces host completion order.
        """
        producer = self._unit.producer
        return producer if producer is not None and not producer.finished else None

    def shares_storage(self, other: 'StateReference') -> bool:
        """Compare physical allocation identity, even after logical release.

        A recycled numeric unit ID must not make an old reference equal to a newer allocation or redirect completion to
        a replaced trie node.
        """
        return self._unit is other._unit


@dataclass(eq=False)
class StateAccess:
    """Submitted access lifetime and required producer dependencies.

    Cross-stream dependencies are explicit: the executor must enqueue their
    ready-event waits before launching this access. A completion callback alone
    cannot create CUDA stream ordering. Failure invalidates values immediately;
    only finished=True proves that this access no longer uses physical storage.
    """
    _units: tuple[_Unit, ...]
    _writes: tuple[_Unit, ...]
    _banks: tuple[StateBank, ...]
    stream: int
    dependencies: tuple['StateAccess', ...]
    finished: bool = False
    failed: bool = False
    _store_reference: StateReference | None = None
    _load_boundary: int | None = None
    bank_ids: tuple[tuple[int, ...], ...] = ()
    read_only_input_ids: tuple[int, ...] = ()
    # Exact logical references captured at submission, independently of later
    # bank rebinding. Positive decode consumption may retire only these.
    input_references: tuple[StateReference | None, ...] = ()
    # Monotonic within this owner lifetime; transport never serializes handles.
    access_id: int = field(default=0, init=False)


class SSMStateManager:
    """Unified-mode StateManager implementation over a single StateAllocator.

    Mutually exclusive with the legacy slot manager, not an additional pool. No per-owner allocator, snapshot pool or
    checkpoint-format conversion.
    """

    def __init__(self, capacity: SSMStateCapacity, families: 'Sequence[str]' = DEFAULT_UNIT_FAMILIES, *,
                 auxiliary_family: bool = False, block_pool=None):
        # Imported here so state_manager can expose the mutually exclusive
        # construction branch without a module-level cycle.
        from .state_manager import StateAllocator

        self.families = tuple(families)
        # PR-C1b: physical admission only when a unified pool is supplied.
        self._block_pool = block_pool if (block_pool is not None and block_pool.geometry.unified) else None
        self._has_pool_aux = (self._block_pool is not None
                              and FAMILY_STATE_AUX in self._block_pool.geometry.families)
        # Row 0 is the zero-state slot; the table stays identity until a
        # family-aware allocator reroutes physical ids (PR-C3).
        table_families = (*self.families, FAMILY_STATE_AUX) if (auxiliary_family
                                                                or self._has_pool_aux) else self.families
        # Aux rows are addressed by request slots, which may exceed the unit
        # id space when the pool backs an auxiliary runtime.
        table_slots = capacity.num_units + 1
        if self._has_pool_aux:
            table_slots = max(table_slots, capacity.request_slots)
        self.translation = StateTranslationTable(table_slots, table_families)
        self.capacity = capacity
        self.allocator = StateAllocator(max(0, capacity.num_units - 1), offset=1)
        self._units: dict[int, _Unit] = {}
        self._banks: dict[int, StateBank] = {}
        self._store_refs = 0
        self._next_access_id = 1
        self._accesses: dict[int, StateAccess] = {}
        # Unified pool reverse index: block id -> live units holding a
        # physical slot inside that block (O(1) repurposing-gate queries).
        self._block_units: dict[int, set[_Unit]] = {}
        # Auxiliary-family banks keyed by the block hosting their aux slot.
        self._aux_block_banks: dict[int, set[StateBank]] = {}

    # ------------------------------------------------------------------
    # Unified pool queries (PR-C1b, DESIGN §3.4 five-condition gate)
    # ------------------------------------------------------------------
    def _unit_pool_blocks(self, unit: _Unit) -> tuple[int, ...]:
        """Blocks hosting this unit's physical slots (one per family)."""
        geom = self._block_pool.geometry
        return tuple(geom.unit_id_to_block_slot(family, unit.physical_ids[family])[0]
                     for family in self.families)

    def has_in_flight_access(self, block_id: int) -> bool:
        """Repurposing gate query 3: any submitted access touches the
        block's state slots (including the aux slot resident there)."""
        for unit in self._block_units.get(block_id, ()):
            if unit.accesses:
                return True
        for bank in self._aux_block_banks.get(block_id, ()):
            if bank.accesses:
                return True
        return False

    def has_active_writer(self, block_id: int) -> bool:
        """Repurposing gate query 4: any active writer on the block."""
        for unit in self._block_units.get(block_id, ()):
            if unit.writers:
                return True
        return False

    def has_reserved_phase(self, block_id: int) -> bool:
        """Repurposing gate query 5: any reserved-phase unit in the block."""
        for unit in self._block_units.get(block_id, ()):
            if unit.phase == 'reserved':
                return True
        return False

    def gated_blocks(self) -> set[int]:
        """Blocks currently blocked from repurposing by in-flight accesses,
        active writers, or reserved-phase checkpoints (O(|active state blocks|))."""
        gated: set[int] = set()
        for block_id, units in self._block_units.items():
            for unit in units:
                if unit.accesses or unit.writers or unit.phase == 'reserved':
                    gated.add(block_id)
                    break
        for block_id, banks in self._aux_block_banks.items():
            if block_id in gated:
                continue
            for bank in banks:
                if bank.accesses:
                    gated.add(block_id)
                    break
        return gated

    # ------------------------------------------------------------------
    # Unified joint capacity (PR-C1b, DESIGN §3.6 admission)
    # ------------------------------------------------------------------
    def runtime_bank_demands(self) -> dict[str, int]:
        """Pool demands of one complete runtime bank, per family."""
        demands: dict[str, int] = {}
        width = self.capacity.bank_width
        if width > 0:
            for family in self.families:
                demands[family] = width
        if self._has_pool_aux:
            demands[FAMILY_STATE_AUX] = 1
        return demands

    def can_reserve_checkpoint_unit(self) -> bool:
        """Whether one more checkpoint unit can be admitted physically."""
        if self._block_pool is not None:
            return (self.allocator.get_num_free() >= 1
                    and self._block_pool.can_reserve_joint({f: 1 for f in self.families}))
        return self.get_num_free_optional() > 0

    def can_reserve_runtime_bank(self) -> bool:
        """Whether one complete runtime bank can be admitted physically."""
        if self._block_pool is not None:
            return (self.get_num_free_runtime_slots() > 0
                    and self.allocator.get_num_free() >= self.capacity.bank_width
                    and self._block_pool.can_reserve_joint(self.runtime_bank_demands()))
        return self.get_num_free_runtime() > 0

    def check_pool_liveness(self) -> None:
        """I5: exact bidirectional state-holder reconciliation with the pool."""
        pool = self._block_pool
        if pool is None:
            return
        geom = pool.geometry
        expected: Counter = Counter()
        for unit in self._units.values():
            for family in self.families:
                holder = unit.pool_holder if unit.pool_holder is not None else HolderRef(family, unit.unit_id)
                expected[(family, holder, unit.physical_ids[family])] += 1
        for bank in self._banks.values():
            if bank.aux_physical_id is not None:
                holder = HolderRef(HOLDER_KIND_STATE_AUX, bank.auxiliary_id)
                expected[(FAMILY_STATE_AUX, holder, bank.aux_physical_id)] += 1
        actual: Counter = Counter()
        for key, counter in pool._unit_holders.items():
            if not isinstance(key, tuple):
                continue
            family, block, slot_k = key
            uid = geom.slot_unit_id(family, block, slot_k)
            for holder, count in counter.items():
                actual[(family, holder, uid)] += count
        if actual != expected:
            raise ValueError('Unified pool state-holder liveness mismatch: '
                             f'expected={dict(expected)} actual={dict(actual)}')

    def is_allocated(self, seq: 'SchedulerSequence') -> bool:
        """The sequence's logical state identifies its auxiliary request
        slot."""
        return seq.logical_state >= 0

    def bank_for(self, seq: 'SchedulerSequence') -> StateBank:
        """Resolve live request ownership, never interpret auxiliary ID as unit
        ID."""
        bank = self._banks.get(seq.logical_state)
        if bank is None:
            raise ValueError('Sequence does not own a compact state bank.')
        self._check_bank(bank, allow_failed=True, allow_loading=True)
        return bank

    def allocate(self, seq: 'SchedulerSequence') -> None:
        """Admit prefill storage with guaranteed later decode expansion."""
        if self.is_allocated(seq):
            self._check_bank(self.bank_for(seq))
            return
        bank = self.allocate_bank(prefill=True)
        seq.logical_state = bank.auxiliary_id

    def free(self, seq: 'SchedulerSequence') -> None:
        """Detach a sequence immediately; submitted holds delay physical
        reuse."""
        if not self.is_allocated(seq):
            return
        self.release_bank(self.bank_for(seq))
        seq.logical_state = -1

    def get_num_free_runtime_slots(self) -> int:
        """Auxiliary admission slots, including slots held by closing banks."""
        return self.capacity.request_capacity - len(self._banks)

    def get_num_free_runtime(self) -> int:
        """Admit only requests whose eventual complete ring still fits."""
        if self._block_pool is not None:
            if not self.can_reserve_runtime_bank():
                return 0
            pool = self._block_pool
            width = self.capacity.bank_width
            free = self.get_num_free_runtime_slots()
            if width > 0:
                free = min(free, self.allocator.get_num_free() // width,
                           *(pool.num_free(pool.geometry.families[f]) // width for f in self.families))
            if self._has_pool_aux:
                free = min(free, pool.num_free(pool.geometry.families[FAMILY_STATE_AUX]))
            return free
        if not self.capacity.bank_width:
            return self.get_num_free_runtime_slots()
        return min(self.get_num_free_runtime_slots(),
                   self.get_num_free_optional() // self.capacity.bank_width)

    def get_num_free_optional(self) -> int:
        """Physical free units excluding admitted prefills' expansion credits.

        These credits are capacity, not allocations or payload holds. Optional checkpoints/Store leases may borrow
        unadmitted capacity, but cannot prevent an already admitted prefill from becoming runnable decode.
        """
        if self._block_pool is not None:
            # Unified mode holds expansion as physical reservations in the
            # pool, so no credit subtraction ever happens.
            return self.get_num_free()
        reserved = sum(self.capacity.bank_width - len(bank.unit_ids)
                       for bank in self._banks.values() if bank.phase == 'prefill' and not bank.closing)
        return max(0, self.get_num_free() - reserved)

    def allocate_bank(self, stream: int = 0, *, prefill: bool = False) -> StateBank:
        """Admit one prefill destination or a complete decode bank atomically.

        Serving starts with one prefill destination and reserves capacity for later promotion. Padding in its ID table
        is not allocated payload; decode submission requires the complete ring.
        """
        width = min(1, self.capacity.bank_width) if prefill else self.capacity.bank_width
        if self._block_pool is not None:
            if not self.can_reserve_runtime_bank():
                raise RuntimeError('No capacity for a complete state bank.')
            return self._allocate_bank_unified(stream, prefill=prefill, width=width)
        if self.get_num_free_runtime() == 0:
            raise RuntimeError('No capacity for a complete state bank.')
        slot = next(i for i in range(1, self.capacity.request_slots) if i not in self._banks)
        units = [self._allocate_unit() for _ in range(width)]
        bank = StateBank(slot, tuple(unit.unit_id for unit in units), stream,
                         phase='prefill' if prefill else 'decode')
        self._banks[slot] = bank
        for unit in units:
            unit.bank = bank
        return bank

    def _allocate_bank_unified(self, stream: int, *, prefill: bool, width: int) -> StateBank:
        """Physically reserve the promotion commitment at admission time.

        Active units take their per-family holder immediately; unused
        prefill-expansion units are held under ``HOLDER_KIND_RESERVATION``
        so KV can never steal them before promotion. Atomic: any failure
        rolls back every pool hold and logical id taken so far.
        """
        slot = next(i for i in range(1, self.capacity.request_slots) if i not in self._banks)
        bank = StateBank(slot, (), stream, phase='prefill' if prefill else 'decode')
        active_units: list[_Unit] = []
        reserved_units: list[_Unit] = []
        try:
            for _ in range(width):
                unit = self._allocate_unit()
                active_units.append(unit)
                unit.bank = bank
            if prefill and self.capacity.bank_width > width:
                holder = HolderRef(HOLDER_KIND_RESERVATION, slot)
                for _ in range(self.capacity.bank_width - width):
                    unit = self._allocate_unit(holder_override=holder)
                    reserved_units.append(unit)
                    unit.bank = bank
            if self._has_pool_aux:
                self._reserve_bank_aux(bank)
        except Exception:
            for unit in reserved_units + active_units:
                unit.bank = None
                self._recycle(unit)
            if bank.aux_physical_id is not None:
                self._release_bank_aux(bank)
            raise
        self._banks[slot] = bank
        bank.unit_ids = tuple(unit.unit_id for unit in active_units)
        bank.reserved_unit_ids = tuple(unit.unit_id for unit in reserved_units)
        return bank

    def _reserve_bank_aux(self, bank: StateBank) -> None:
        """Reserve the auxiliary-family slot of one bank in the pool."""
        pool = self._block_pool
        aux_family = pool.geometry.families[FAMILY_STATE_AUX]
        aux_uids = pool.reserve(HolderRef(HOLDER_KIND_STATE_AUX, bank.auxiliary_id), aux_family, 1)
        aux_uid = int(aux_uids[0])
        bank.aux_physical_id = aux_uid
        self.translation._table[FAMILY_STATE_AUX][bank.auxiliary_id] = aux_uid
        aux_block = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, aux_uid)[0]
        self._aux_block_banks.setdefault(aux_block, set()).add(bank)

    def _release_bank_aux(self, bank: StateBank) -> None:
        """Release a bank's auxiliary-family pool slot and restore its
        translation row."""
        if bank.aux_physical_id is None:
            return
        pool = self._block_pool
        aux_block = pool.geometry.unit_id_to_block_slot(FAMILY_STATE_AUX, bank.aux_physical_id)[0]
        banks = self._aux_block_banks.get(aux_block)
        if banks is not None:
            banks.discard(bank)
            if not banks:
                self._aux_block_banks.pop(aux_block, None)
        pool.release(HolderRef(HOLDER_KIND_STATE_AUX, bank.auxiliary_id),
                     np.array([bank.aux_physical_id], dtype=np.int64),
                     family=pool.geometry.families[FAMILY_STATE_AUX])
        slot = bank.auxiliary_id
        if 0 <= slot < self.translation.num_slots:
            self.translation._table[FAMILY_STATE_AUX][slot] = slot
        bank.aux_physical_id = None


    def promote_to_decode(self, bank: StateBank) -> bool:
        """Atomically acquire missing ring units, retaining every existing ID.

        False leaves the prefill result, auxiliary slot and submitted plans intact. The scheduler must resolve capacity
        before dispatching decode; this method neither evicts checkpoints nor discards a completed prefill. Existing
        accesses keep their original snapshots and completion holds.
        """
        self._check_bank(bank)
        if self._block_pool is not None:
            width = self.capacity.bank_width
            if bank.phase == 'decode' and len(bank.unit_ids) == width:
                return True
            if bank.phase != 'prefill' or len(bank.unit_ids) + len(bank.reserved_unit_ids) != width:
                return False
            return self._promote_reservations(bank)
        if not self._grow_bank(bank, self.capacity.bank_width):
            return False
        bank.phase = 'decode'
        return True

    def _promote_reservations(self, bank: StateBank) -> bool:
        """Convert expansion reservations into active holders without any
        new pool allocation (KV can never steal them mid-promotion)."""
        pool = self._block_pool
        geom = pool.geometry
        reservation = HolderRef(HOLDER_KIND_RESERVATION, bank.auxiliary_id)
        converted: list[tuple[_Unit, list[tuple[str, int]]]] = []
        try:
            for uid in bank.reserved_unit_ids:
                unit = self._units[uid]
                transferred: list[tuple[str, int]] = []
                for family in self.families:
                    phys = unit.physical_ids[family]
                    pool.retain(HolderRef(family, unit.unit_id), np.array([phys], dtype=np.int64),
                                family=geom.families[family])
                    transferred.append((family, phys))
                converted.append((unit, transferred))
        except Exception:
            # Undo the retains taken so far; reservations stay untouched.
            for unit, transferred in reversed(converted):
                for family, phys in transferred:
                    pool.release(HolderRef(family, unit.unit_id), np.array([phys], dtype=np.int64),
                                 family=geom.families[family])
            return False
        for unit, transferred in converted:
            for family, phys in transferred:
                pool.release(reservation, np.array([phys], dtype=np.int64), family=geom.families[family])
            unit.pool_holder = None
        bank.unit_ids = bank.unit_ids + tuple(unit.unit_id for unit, _ in converted)
        bank.reserved_unit_ids = ()
        bank.phase = 'decode'
        return True

    def _grow_bank(self, bank: StateBank, width: int) -> bool:
        missing = width - len(bank.unit_ids)
        if missing <= 0:
            return True
        if self.get_num_free() < missing:
            return False
        # This owner is synchronous: capacity cannot change between the check
        # and allocations. Publish one new tuple only after acquiring all IDs.
        units = [self._allocate_unit() for _ in range(missing)]
        for unit in units:
            unit.bank = bank
        bank.unit_ids = bank.unit_ids + tuple(unit.unit_id for unit in units)
        return True

    def release_bank(self, bank: StateBank) -> None:
        """Stop new plans; retain units and auxiliary slot until accesses
        drain."""
        if bank.closing:
            return
        self._check_bank(bank, allow_failed=True, allow_loading=True)
        bank.closing = True
        if bank.input_ref is not None:
            self.release_reference(bank.input_ref)
            bank.input_ref = None
        if self._block_pool is not None:
            # Reserved expansion units were never submitted to any forward,
            # so they are released even when submitted accesses still hold
            # the active ring units.
            for uid in bank.reserved_unit_ids:
                unit = self._units.get(uid)
                if unit is not None and unit.bank is bank:
                    unit.bank = None
                    self._recycle(unit)
            bank.reserved_unit_ids = ()
        # Device acceptance may select any private candidate. Decode pins the
        # bank as a whole, instead of creating V host holds every token step.
        if not any(access.bank_ids for access in bank.accesses):
            for unit_id in bank.unit_ids:
                unit = self._units[unit_id]
                unit.bank = None
                self._recycle(unit)
        pending = bank.pending_checkpoint
        if pending is not None and pending.active:
            if pending._unit.phase == 'reserved':
                self.cancel_checkpoint(pending)
            else:
                self.release_reference(pending)
        self._retire_bank(bank)

    def reserve_checkpoint(self, bank: StateBank, boundary: int) -> StateReference:
        """Reserve an immutable output outside the request's writable bank."""
        self._check_bank(bank)
        if bank.pending_checkpoint is not None:
            raise ValueError('One pending checkpoint per request is supported.')
        if boundary < 0:
            raise ValueError('Checkpoint boundary must be non-negative.')
        if not self.can_reserve_checkpoint_unit():
            raise RuntimeError('No free states outside reserved decode expansion capacity.')
        unit = self._allocate_unit()
        unit.boundary = boundary
        unit.phase = 'reserved'
        unit.producer_bank = bank
        reference = self._reference(unit, 'reservation')
        bank.pending_checkpoint = reference
        return reference

    def cancel_checkpoint(self, reference: StateReference) -> None:
        """Roll back an unsubmitted reservation; queued writes need
        completion."""
        if not reference.active:
            return
        unit = self._check_reference(reference)
        if reference.owner != 'reservation' or unit.phase != 'reserved':
            raise ValueError('Only an unsubmitted reservation can be rolled back.')
        unit.producer_bank.pending_checkpoint = None
        unit.phase = 'failed'
        unit.boundary = None
        unit.producer_bank = None
        self.release_reference(reference)

    def reserve_decode_snapshot(self, access_id: int, bank: StateBank, boundary: int) -> StateReference:
        """Add a conditional snapshot destination before dispatching a bound
        forward.

        Unlike direct prefill exports, adjacent prefetched forwards may attempt the same boundary. Each owns a private
        destination, held by its existing completion ticket even when acceptance or cancellation discards the snapshot.
        """
        access = self._accesses[access_id]
        self._check_bank(bank)
        if access.finished or access.failed or bank not in access._banks or not access.bank_ids:
            raise ValueError('Decode snapshots require this bank\'s live model forward.')
        if boundary <= 0 or not self.can_reserve_checkpoint_unit():
            raise ValueError('Decode snapshots require a positive boundary and optional capacity.')
        unit = self._allocate_unit()
        unit.boundary = boundary
        unit.phase = 'submitted'
        unit.producer = access
        unit.producer_bank = bank
        unit.accesses.add(access)
        unit.writers.add(access)
        access._units += (unit,)
        access._writes += (unit,)
        return self._reference(unit, 'reservation')


    def retain(self, reference: StateReference, owner: Owner) -> StateReference:
        """Acquire immutable ownership; submitted producers still need
        ordering."""
        unit = self._check_reference(reference)
        if owner not in ('trie', 'request', 'store'):
            raise ValueError('Only trie, request and Store consumers can retain a checkpoint.')
        if unit.phase not in ('submitted', 'ready'):
            raise ValueError('Checkpoint is not ordered-readable.')
        if owner == 'store' and self._store_refs >= self.capacity.store_budget:
            raise RuntimeError('No Store state save credit.')
        return self._reference(unit, owner)

    def bind_input(self, bank: StateBank, reference: StateReference) -> None:
        """Bind a shared input outside the writable bank; no payload copy."""
        self._check_bank(bank)
        if bank.loaded_input is not None:
            raise ValueError('A loaded private input cannot also bind a shared checkpoint.')
        retained = self.retain(reference, 'request')
        previous, bank.input_ref = bank.input_ref, retained
        if previous is not None:
            self.release_reference(previous)

    def bind_produced_inputs(self, access: StateAccess, banks: tuple[StateBank, ...],
                             references: tuple[StateReference | None, ...]) -> None:
        """Atomically retain final/checkpoint outputs for future request reads.

        The producer's old input is already held by its submitted access. Each new final is a reserved one-shot output
        outside the full writable bank, so publication never exposes a destination in a future write table.
        """
        if access.finished or len(banks) != len(references) or len(set(banks)) != len(banks):
            raise ValueError('Produced input binding requires matching live producer rows.')
        retained = []
        try:
            for bank, reference in zip(banks, references):
                self._check_bank(bank)
                if reference is None:
                    continue
                unit = self._check_reference(reference)
                if (bank not in access._banks or unit.producer is not access or unit.producer_bank is not bank
                        or unit not in access._writes or unit.bank is not None):
                    raise ValueError("Final input must be this bank's submitted immutable producer output.")
                retained.append((bank, self.retain(reference, 'request')))
        except Exception:
            for _, reference in retained:
                self.release_reference(reference)
            raise
        for bank, reference in retained:
            previous, bank.input_ref = bank.input_ref, reference
            if previous is not None:
                self.release_reference(previous)

    def clear_input(self, bank: StateBank) -> None:
        """Clear only after existing output metadata proves private progress.

        a=0 retains this logical input. Prior submitted reads have independent access holds, so clearing the logical
        reference cannot recycle early.
        """
        self._check_bank(bank, allow_failed=True, allow_loading=True)
        if bank.input_ref is not None:
            self.release_reference(bank.input_ref)
            bank.input_ref = None

    def release_reference(self, reference: StateReference) -> None:
        """Idempotent physical-unit release, independent of mutable trie
        nodes."""
        if not reference.active:
            return
        unit = self._check_reference(reference)
        if unit.phase == 'reserved' and reference.owner == 'reservation':
            raise ValueError('Cancel an unsubmitted checkpoint instead of dropping its reservation.')
        reference.active = False
        unit.holders[reference.owner] -= 1
        if (reference.owner == 'reservation' and unit.producer_bank is not None
                and unit.producer_bank.pending_checkpoint is reference):
            unit.producer_bank.pending_checkpoint = None
        if reference.owner == 'store':
            if reference._store_access is None or reference._store_access.finished:
                self._store_refs -= 1
        self._recycle(unit)


    def submit_decode(self, banks: tuple[StateBank, ...], stream: int = 0,
                      wait_for: tuple[StateAccess, ...] = (), *,
                      checkpoints: tuple[StateReference | None, ...] = ()) -> StateAccess:
        for bank in banks:
            self._check_bank(bank)
            if bank.phase != 'decode' or len(bank.unit_ids) != self.capacity.bank_width:
                raise ValueError('Decode requires a fully admitted decode bank.')
        return self._submit_banks(banks, stream, wait_for, checkpoints=checkpoints)

    def submit_prefill(self, banks: tuple[StateBank, ...], stream: int = 0,
                       wait_for: tuple[StateAccess, ...] = (), *,
                       checkpoints: tuple[StateReference | None, ...] = ()) -> StateAccess:
        """Pin only allocated units; padding in the device table owns
        nothing."""
        for bank in banks:
            self._check_bank(bank)
            minimum = min(1, self.capacity.bank_width)
            if not minimum <= len(bank.unit_ids) <= self.capacity.bank_width:
                raise ValueError('Prefill requires an admitted state bank.')
        return self._submit_banks(banks, stream, wait_for, checkpoints=checkpoints)

    def _submit_banks(self, banks: tuple[StateBank, ...], stream: int,
                      wait_for: tuple[StateAccess, ...], *,
                      checkpoints: tuple[StateReference | None, ...]) -> StateAccess:
        """Pin immutable bank snapshots, without host per-token ID selection.

        The device indexer follows the capacity's explicit reuse permission.
        Bank allocation/freeze guarantees distinct private IDs and exclusion
        of *all* shared units. ``bank_ids`` is the submitted table version;
        ``read_only_input_ids`` describes read holds, NOT a repeated bind command.
        One-time checkpoint binding and device acceptance belong to input metadata.
        Prefill uses the same whole-bank holds and may produce one reserved
        checkpoint per row, outside its private bank. All validation precedes
        mutation; the checkpoint and final outputs share one completion ticket.
        """
        if any(dependency.failed for dependency in wait_for):
            raise ValueError('A failed compact dependency cannot be submitted.')
        if len(set(banks)) != len(banks):
            raise ValueError('Duplicate request bank in one access.')
        if checkpoints and len(checkpoints) != len(banks):
            raise ValueError('Checkpoint producers must match the submitted bank rows.')
        reads, input_ids = set(), []
        for bank in banks:
            self._check_bank(bank)
            if bank.stream != stream:
                raise ValueError('A private bank has one ordered execution stream.')
            if bank.input_ref is None:
                input_ids.append(-1)
                continue
            unit = self._check_reference(bank.input_ref)
            if unit.phase not in ('submitted', 'ready'):
                raise ValueError('Checkpoint is not ordered-readable.')
            producer = unit.producer
            if (producer is not None and not producer.finished and producer.stream != stream
                    and producer not in wait_for):
                raise ValueError('Cross-stream checkpoint read requires its producer dependency.')
            reads.add(unit)
            input_ids.append(unit.unit_id)
        writes = set()
        for bank, reference in zip(banks, checkpoints):
            if reference is None:
                continue
            unit = self._check_reference(reference)
            if (reference is not bank.pending_checkpoint or unit.producer_bank is not bank
                    or reference.owner != 'reservation' or unit.phase != 'reserved'
                    or unit.bank is not None or unit.writers or unit in reads or unit in writes):
                raise ValueError('Checkpoint output must be this bank\'s exclusive unsubmitted reservation.')
            writes.add(unit)
        access = StateAccess(tuple(reads | writes), tuple(writes), tuple(banks), stream, tuple(wait_for),
                             bank_ids=tuple(bank.unit_ids for bank in banks),
                             read_only_input_ids=tuple(input_ids),
                             input_references=tuple(bank.input_ref for bank in banks) if reads else ())
        for unit in reads | writes:
            unit.accesses.add(access)
        for unit in writes:
            unit.writers.add(access)
            unit.phase = 'submitted'
            unit.producer = access
        for bank in banks:
            bank.accesses.add(access)
        return self._register_access(access)

    def submit_load(self, bank: StateBank, boundary: int) -> StateAccess:
        """Lease one private destination until actual all-rank Store
        completion.

        Native admission already owns its destination. Auxiliary Replay leases a shared exact-boundary unit,
        retaining it as the request input until prefill completes. A pending load excludes all model plans, even
        on the same stream: Store
        writes are asynchronous and cannot use model stream ordering as proof.
        """
        self._check_bank(bank)
        if type(boundary) is not int or boundary <= 0:
            raise ValueError('A compact load requires a positive exact token boundary.')
        if (bank.accesses or bank.input_ref is not None or bank.pending_checkpoint is not None
                or bank.loaded_input is not None):
            raise ValueError('A compact load requires an idle, unbound request bank.')
        if self.capacity.runtime_is_auxiliary:
            if not self.can_reserve_checkpoint_unit():
                raise RuntimeError('No unit available for a shared Store load destination.')
            unit = self._allocate_unit()
            unit.boundary, unit.phase = boundary, 'submitted'
            bank.input_ref = self._reference(unit, 'request')
        else:
            unit = self._units[bank.unit_ids[0]]
        access = StateAccess((unit,), (unit,), (bank,), bank.stream, (), _load_boundary=boundary)
        unit.accesses.add(access)
        unit.writers.add(access)
        bank.accesses.add(access)
        bank.pending_load = access
        if self.capacity.runtime_is_auxiliary:
            unit.producer, unit.producer_bank = access, bank
        return self._register_access(access)

    def submit_export(self, bank: StateBank) -> StateAccess:
        """Hold a completed request's bank, auxiliary slot and immutable input.

        PD reads have their own lifetime and do not consume Store save credits. The scheduler freezes the request until
        the granted reader terminates.
        """
        self._check_bank(bank)
        if bank.accesses or bank.pending_checkpoint is not None:
            raise ValueError('PD export requires completed model producers.')
        return self._submit_banks((bank,), bank.stream, (), checkpoints=())

    def consume_loaded_inputs(self, access: StateAccess) -> None:
        """Commit one-shot loaded IDs after the CPU forward packet is bound.

        InputsMaker validates exact histories and inserts positive source IDs before calling this. Preparation failure
        must retain these overrides; after dispatch, ordinary forward holds protect the private input.
        """
        if self._accesses.get(access.access_id) is not access or not access.bank_ids:
            raise ValueError('Loaded input binding requires a live model bank access.')
        for bank in access._banks:
            bank.loaded_input = None

    def freeze_loaded_input(self, bank: StateBank) -> StateReference | None:
        """Detach a completed native load from future writes, without copying.

        An optional unit replaces the private destination. The loaded unit becomes an immutable checkpoint and remains
        this request's input. Capacity pressure leaves the ordinary private-input path unchanged.
        """
        self._check_bank(bank)
        if self.capacity.runtime_is_auxiliary or bank.loaded_input is None:
            return None
        if bank.accesses or bank.input_ref is not None or bank.pending_checkpoint is not None:
            raise ValueError('Freezing a loaded input requires an idle, unbound request bank.')
        if not self.get_num_free_optional():
            return None
        unit_id, boundary = bank.loaded_input
        unit = self._units[unit_id]
        if unit.bank is not bank or unit.accesses or unit.writers or unit.holders:
            raise ValueError('Loaded input must still be exclusively owned by its request bank.')
        replacement = self._allocate_unit()
        replacement.bank = bank
        bank.unit_ids = tuple(replacement.unit_id if i == unit_id else i for i in bank.unit_ids)
        unit.bank = None
        unit.boundary, unit.phase = boundary, 'ready'
        reference = self._reference(unit, 'reservation')
        bank.loaded_input = None
        self.bind_input(bank, reference)
        bank.loaded_input = (unit_id, boundary)
        return reference

    def submit_save(self, reference: StateReference, stream: int,
                    wait_for: tuple[StateAccess, ...] = ()) -> StateAccess:
        """Protect direct Store reads even if cancellation drops its logical
        ref."""
        if any(dependency.failed for dependency in wait_for):
            raise ValueError('A failed compact dependency cannot be submitted.')
        unit = self._check_reference(reference)
        if (reference.owner != 'store' or unit.phase not in ('submitted', 'ready')
                or reference._store_access is not None):
            raise ValueError('Store reads require a readable Store reference.')
        producer = unit.producer
        if (producer is not None and not producer.finished and producer.stream != stream
                and producer not in wait_for):
            raise ValueError('Cross-stream Store read requires its producer dependency.')
        access = StateAccess((unit,), (), (), stream, tuple(wait_for), _store_reference=reference)
        reference._store_access = access
        unit.accesses.add(access)
        return self._register_access(access)

    def cancel_unsubmitted_save(self, access: StateAccess) -> None:
        """Roll back a CPU save transaction that has never reached a worker.

        This is NOT request cancellation or I/O failure. No read was dispatched, so its producer need not finish; the
        producer's own write holds remain. Submitted saves must instead wait for actual all-worker I/O completion.
        """
        if access.finished:
            return
        if self._accesses.get(access.access_id) is not access or access._store_reference is None:
            raise ValueError("Only this owner's unsubmitted Store read can be cancelled.")
        access.dependencies = ()
        self.complete(access, success=False)
        self.release_reference(access._store_reference)

    def get_num_free_store_saves(self) -> int:
        """Independent Store credits, including logically released in-flight
        reads."""
        return self.capacity.store_budget - self._store_refs

    def invalidate(self, access_id: int) -> tuple[int, ...]:
        """Make failed work and its queued descendants unreadable, without
        freeing.

        Failure notification is not GPU/I/O completion. A later request-bank update depends on the earlier runtime state
        even without an explicit cross-stream edge. Shared-checkpoint readers and their produced outputs transitively
        fail as well; unrelated/earlier submissions stay intact.
        """
        if type(access_id) is not int or not 0 < access_id < self._next_access_id:
            raise ValueError('Unknown compact failure identity.')
        if access_id not in self._accesses:
            return ()
        affected, banks, units = [], set(), set()
        for access in self._accesses.values():
            if access.access_id < access_id:
                continue
            if (access.access_id != access_id and not banks.intersection(access._banks)
                    and not units.intersection(access._units)
                    and not any(dependency.failed for dependency in access.dependencies)):
                continue
            access.failed = True
            affected.append(access.access_id)
            banks.update(access._banks)
            for bank in access._banks:
                bank.failed = True
            for unit in access._writes:
                if unit.producer is access:
                    unit.phase = 'failed'
                    units.add(unit)
        return tuple(affected)

    def needs_input_consumption(self, access_id: int) -> bool:
        """Skip token-mask work when this submission had no shared input.

        Consult the captured access, not the bank's current binding: a later prefetch may already have installed a
        different logical reference.
        """
        access = self._accesses.get(access_id)
        return access is not None and bool(access.input_references)

    def acknowledge(self, access_id: int, *, consumed_inputs: tuple[bool, ...] | None = None) -> None:
        """Release a successful all-rank completion's exact submitted access.

        IDs are never reused within an owner lifetime. Duplicate old reports are harmless even after the physical bank
        IDs have been recycled. Failure/drain paths must prove quiescence before calling complete with success=False; a
        failed RPC is not a completion acknowledgment. Optional consumption comes from the existing AR/ARSpec returned-
        token mask after target-state advance, never from a new unit-ID readback. Missing/zero consumption retains the
        logical input (including a=0).
        """
        if type(access_id) is not int or not 0 < access_id < self._next_access_id:
            raise ValueError('Unknown compact access completion identity.')
        access = self._accesses.get(access_id)
        if access is not None:
            if access._store_reference is not None or access._load_boundary is not None:
                raise ValueError('A forward acknowledgment cannot complete Store I/O.')
            if (access.failed or any(dependency.failed for dependency in access.dependencies)
                    or any(ref is not None and ref.phase == 'failed' for ref in access.input_references)):
                raise RuntimeError('Failed compact work cannot be acknowledged as successful output.')
            if consumed_inputs is not None:
                if (not isinstance(consumed_inputs, tuple) or len(consumed_inputs) != len(access._banks)
                        or (access.input_references and len(access.input_references) != len(access._banks))
                        or any(type(consumed) is not bool for consumed in consumed_inputs)):
                    raise ValueError('Consumption must match the submitted bank rows with host boolean evidence.')
            self.complete(access)
            if consumed_inputs is not None:
                for bank, reference, consumed in zip(access._banks, access.input_references, consumed_inputs):
                    if consumed and reference is not None and not bank.closing and bank.input_ref is reference:
                        self.clear_input(bank)

    def complete(self, access: StateAccess, success: bool = True) -> None:
        """Call at actual GPU/I/O completion; duplicate completion is harmless.

        On producer failure the coordinator must also withdraw trie entries and fail/recompute consumers. Existing
        consumer holds still protect storage; this owner never assumes failure means outstanding GPU work has drained.
        """
        if access.finished:
            return
        if (self._accesses.get(access.access_id) is not access
                or any(self._units.get(unit.unit_id) is not unit or access not in unit.accesses
                       for unit in access._units)
                or any(self._banks.get(bank.auxiliary_id) is not bank or access not in bank.accesses
                       for bank in access._banks)):
            raise ValueError('Access does not belong to this state owner.')
        for dependency in access.dependencies:
            if not dependency.finished:
                raise ValueError('Dependency must complete before its waiting access.')
        access.failed = (access.failed or not success or any(dependency.failed for dependency in access.dependencies)
                         or any(ref is not None and ref.phase == 'failed' for ref in access.input_references))
        access.finished = True
        if access._load_boundary is not None:
            bank = access._banks[0]
            bank.pending_load = None
            if access.failed:
                # A partial object is not a model input. Paging must discard
                # the bank and rematch/recompute after this terminal result.
                bank.failed = True
            elif not bank.closing and not bank.failed:
                bank.loaded_input = (access._writes[0].unit_id, access._load_boundary)
        if access._store_reference is not None and not access._store_reference.active:
            self._store_refs -= 1
        for unit in access._units:
            if unit.producer is access:
                bank = unit.producer_bank
                if bank.pending_checkpoint is not None and bank.pending_checkpoint._unit is unit:
                    bank.pending_checkpoint = None
                unit.phase = 'failed' if access.failed else 'ready'
                unit.producer = None
                unit.producer_bank = None
            unit.accesses.remove(access)
            unit.writers.discard(access)
            self._recycle(unit)
        for bank in access._banks:
            bank.accesses.remove(access)
            self._retire_bank(bank)
        del self._accesses[access.access_id]
        if self._block_pool is not None:
            # Flush pending physical frees whose in-flight accesses this
            # completion just drained (DESIGN §3.4 I1 gate).
            self._block_pool.reclaim_finished_accesses()

    def finish_cancelled_forwards_after_worker_drain(self, *, preserve_store: bool = False) -> None:
        """Retire discarded completions after every worker has stopped using
        caches.

        Caller must first stop scheduling, end all sessions, and successfully await the existing all-worker sleep drain.
        RPC failure/cancellation is NOT this proof. No device synchronization belongs in this host owner. Store leases
        require their own I/O completion and cannot be swept here. With preserve_store=True, retire only model producers
        and leave EVERY Store read/write hold intact for the connector's separate I/O drain.
        """
        if any(not bank.closing for bank in self._banks.values()):
            raise RuntimeError('Compact worker drain requires all request banks to be closed.')
        accesses = tuple(self._accesses.values())
        if preserve_store:
            accesses = tuple(access for access in accesses
                             if access._store_reference is None and access._load_boundary is None)
        elif self._store_refs or any(access._store_reference is not None or access._load_boundary is not None
                                    for access in accesses):
            raise RuntimeError('Compact model drain cannot retire Store I/O ownership.')
        # Validate the whole ordered set before changing any completion state.
        # Dependencies already finished are harmless; unresolved foreign/future
        # work cannot be certified by this owner's worker-drain boundary.
        preceding = set()
        for access in accesses:
            if any(not dependency.finished and dependency not in preceding for dependency in access.dependencies):
                raise RuntimeError('Compact worker drain has an unproven external dependency.')
            preceding.add(access)
        for access in accesses:
            # Outputs may have been discarded or never executed. They are not
            # reusable checkpoints even though their storage is now quiescent.
            self.complete(access, success=False)

    def get_num_free(self) -> int:
        if self._block_pool is not None:
            pool = self._block_pool
            return min([self.allocator.get_num_free()]
                       + [pool.num_free(pool.geometry.families[f]) for f in self.families])
        return self.allocator.get_num_free()

    def _register_access(self, access: StateAccess) -> StateAccess:
        access.access_id = self._next_access_id
        self._next_access_id += 1
        self._accesses[access.access_id] = access
        return access

    def _allocate_unit(self, holder_override: 'HolderRef | None' = None) -> _Unit:
        unit = _Unit(int(self.allocator.allocate()))
        if self._block_pool is not None:
            pool = self._block_pool
            geom = pool.geometry
            physical: dict[str, int] = {}
            try:
                for family in self.families:
                    holder = holder_override if holder_override is not None else HolderRef(family, unit.unit_id)
                    reserved = pool.reserve(holder, geom.families[family], 1)
                    physical[family] = int(reserved[0])
            except Exception:
                # Roll back the per-family holds taken so far and the id.
                for family, phys in physical.items():
                    holder = holder_override if holder_override is not None else HolderRef(family, unit.unit_id)
                    pool.release(holder, np.array([phys], dtype=np.int64), family=geom.families[family])
                self.allocator.free(unit.unit_id)
                raise
            unit.physical_ids = physical
            unit.pool_holder = holder_override
            row_physical = dict(physical)
            aux_table = self.translation._table.get(FAMILY_STATE_AUX)
            if aux_table is not None and unit.unit_id < aux_table.shape[0]:
                # Aux rows are bank-slot addressed; never clobber a bank's
                # aux binding that numerically shares this row.
                row_physical[FAMILY_STATE_AUX] = int(aux_table[unit.unit_id])
            self.translation.bind(unit.unit_id, row_physical)
            for block in self._unit_pool_blocks(unit):
                self._block_units.setdefault(block, set()).add(unit)
        self._units[unit.unit_id] = unit
        return unit

    def _reference(self, unit: _Unit, owner: Owner) -> StateReference:
        unit.holders[owner] += 1
        if owner == 'store':
            self._store_refs += 1
        return StateReference(unit, owner)

    def _check_bank(self, bank: StateBank, *, allow_failed: bool = False, allow_loading: bool = False) -> None:
        if self._banks.get(bank.auxiliary_id) is not bank or bank.closing:
            raise ValueError('Request bank is not live.')
        if bank.pending_load is not None and not allow_loading:
            raise ValueError('Compact request bank is awaiting Store I/O completion.')
        if bank.failed and not allow_failed:
            raise ValueError('Failed compact request bank requires cancellation/recompute before reuse.')

    def _check_reference(self, reference: StateReference) -> _Unit:
        unit = reference._unit
        if not reference.active or self._units.get(unit.unit_id) is not unit:
            raise ValueError('State reference is not live.')
        return unit

    def _recycle(self, unit: _Unit) -> None:
        if unit.bank is None and not unit.accesses and not any(unit.holders.values()):
            if self._block_pool is not None:
                pool = self._block_pool
                geom = pool.geometry
                for family in self.families:
                    holder = unit.pool_holder if unit.pool_holder is not None else HolderRef(family, unit.unit_id)
                    pool.release(holder, np.array([unit.physical_ids[family]], dtype=np.int64),
                                 family=geom.families[family])
                for block in self._unit_pool_blocks(unit):
                    units = self._block_units.get(block)
                    if units is not None:
                        units.discard(unit)
                        if not units:
                            self._block_units.pop(block, None)
                # Restore only the unit-family columns: aux rows are
                # bank-slot addressed and may share the numeric row.
                for family in self.families:
                    self.translation._table[family][unit.unit_id] = unit.unit_id
                del self._units[unit.unit_id]
                self.allocator.free(unit.unit_id)
                return
            del self._units[unit.unit_id]
            self.translation.release(unit.unit_id)
            self.allocator.free(unit.unit_id)

    def translate(self, family: str, ids) -> np.ndarray:
        """Thin forward to the host translation table."""
        return self.translation.translate(family, ids)

    def translate_tensor(self, family: str, tensor: torch.Tensor) -> torch.Tensor:
        """Thin forward to the host translation table."""
        return self.translation.translate_tensor(family, tensor)

    def _retire_bank(self, bank: StateBank) -> None:
        if bank.closing and not bank.accesses:
            for unit_id in bank.unit_ids:
                unit = self._units.get(unit_id)
                if unit is not None and unit.bank is bank:
                    unit.bank = None
                    self._recycle(unit)
            if self._block_pool is not None:
                self._release_bank_aux(bank)
            del self._banks[bank.auxiliary_id]
