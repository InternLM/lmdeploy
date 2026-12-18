# Copyright (c) OpenMMLab. All rights reserved.
"""Unified BlockPool (DESIGN.md v8 §3.4, PR-C1a).

Single occupancy authority over GPU pages and state slots. Supports two
modes:

- **Off mode** (``not geometry.unified``): the pool is a drop-in equivalent
  of ``PhysicalAllocator`` (same array+cursor LIFO-of-batches order, so
  physical page id sequences are identical) plus the per-kind reference
  counts used by pin/lease coordinators and BlockTrie eviction. ``repurposable``
  is always ``False`` and the convertible term in ``num_free`` is always 0.
- **Unified mode** (``geometry.unified``): Scheme A layout with block 0 as
  the zero block, block 1 hosting the reserved KV pages, and per-block
  family typing with the five-condition repurposing gate.

PR-C1a wires only the off mode into live serving paths.
"""
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping

import numpy as np

from lmdeploy.pytorch import envs

from .contracts import (
    FAMILY_KV_PAGE,
    HOLDER_KIND_SEQ,
    HOLDER_KIND_TRIE,
    HOLDER_KINDS,
    BlockPoolProtocol,
    HolderRef,
    UnitFamily,
)
from .geometry import UnifiedPoolGeometry, build_off_mode_geometry

__all__ = ['BlockPool']

_MEMORY_ERROR_MSG = 'No enough free memory blocks.'

# KV holder ledger layout: one int32 reference count per holder kind per page
# plus the page total, in a single ``(num_pages, _STRIDE)`` table -- ``_cnt``
# (``array('i')``) for the scalar path, ``_view`` (a zero-copy numpy view of
# the same words) for vectorized batches. The ledger records how many
# references each holder *kind* holds on a page, never who: holder identity
# stays with the coordinators that take the references.
_KINDS = tuple(sorted(HOLDER_KINDS))
_KIND_INDEX = {kind: i for i, kind in enumerate(_KINDS)}
_NUM_KINDS = len(_KINDS)
_TOTAL = _NUM_KINDS  # column holding the per-page total
_STRIDE = _NUM_KINDS + 1
_SEQ_KIND = _KIND_INDEX[HOLDER_KIND_SEQ]
_TRIE_KIND = _KIND_INDEX[HOLDER_KIND_TRIE]
# Batches up to this many unique pages take the scalar loop (~0.25 us per
# page) instead of the vectorized table update (~8 numpy calls, ~10 us fixed).
_LOOP_MIN = 24
_WORD_MASK = (1 << 64) - 1


def _check_holder_kind(holder: HolderRef) -> None:
    """Validate the holder kind against the frozen whitelist."""
    if holder.kind not in HOLDER_KINDS:
        raise ValueError(f'Unknown holder kind {holder.kind!r}.')


class BlockPool(BlockPoolProtocol):
    """Single occupancy authority over GPU pages and state slots (DESIGN v8
    §3.4)."""

    geometry: UnifiedPoolGeometry
    kv_family: UnitFamily
    num_gpu_reserved: int

    def __init__(
        self,
        geometry: UnifiedPoolGeometry,
        *,
        num_gpu_reserved: int = 0,
        access_query: Callable[[int], bool] | None = None,
        writer_query: Callable[[int], bool] | None = None,
        reserved_phase_query: Callable[[int], bool] | None = None,
        zero_block_checker: Callable[[], bool] | None = None,
        gated_blocks_query: Callable[[], set[int] | frozenset[int]] | None = None,
    ) -> None:
        self.geometry = geometry
        self.kv_family = geometry.families[FAMILY_KV_PAGE]
        self.num_gpu_reserved = num_gpu_reserved
        self._access_query = access_query
        self._writer_query = writer_query
        self._reserved_phase_query = reserved_phase_query
        self._zero_block_checker = zero_block_checker
        self._gated_blocks_query = gated_blocks_query
        self._liveness_checks: list[Callable[[], None]] = []
        # Blocks flipped between families since the last consumption
        # (DESIGN §3.6 convergence loop telemetry).
        self._newly_repurposed_blocks: list[int] = []
        self._repurpose_count: int = 0
        # Occupancy ledgers. KV pages keep one holder dict per page (both
        # modes, written only through ``_delta``); unified-mode state slots
        # keep a per-slot holder Counter keyed by ``(family_name, block_id, slot_k)``.
        self._unit_holders: dict[object, Counter] = {}
        # Pending physical frees blocked by in-flight accesses (I1).
        self._pending_physical_free: list[tuple[str, int, int]] = []
        self._init_kv_ledger()

        if geometry.unified:
            self._init_unified(num_gpu_reserved)
        else:
            self._init_off_mode(num_gpu_reserved)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _init_kv_ledger(self) -> None:
        """KV-page holder ledger (both modes): the ``(num_pages, _STRIDE)``
        int32 table -- one reference count per holder kind plus the page
        total -- as ``_cnt`` (``array('i')``, scalar path) and ``_view``
        (zero-copy numpy view, vectorized batches). ``_delta`` (scalar) and
        ``_apply`` (batch) are the only writers; a page is live iff its
        total is positive."""
        num_pages = self.geometry.num_gpu_blocks
        self._cnt = array('i', bytes(4 * _STRIDE * num_pages))
        self._view = np.frombuffer(self._cnt, dtype=np.int32).reshape(num_pages, _STRIDE)
        # Off-mode fast-path helper.
        self._usable = num_pages - self.num_gpu_reserved
        # Debug switch: re-derive the ledger-dependent caches after every write.
        self._paranoid = envs.unified_pool_ledger_paranoid

    @classmethod
    def for_off_mode(cls,
                     num_gpu_blocks: int,
                     num_gpu_reserved: int = 0,
                     page_bytes: int = 16) -> 'BlockPool':
        """Build an off-mode pool with ``PhysicalAllocator`` parity."""
        geometry = build_off_mode_geometry(page_bytes, num_gpu_blocks)
        return cls(geometry, num_gpu_reserved=num_gpu_reserved)

    def _init_off_mode(self, num_gpu_reserved: int) -> None:
        """Off-mode ledger: exact ``PhysicalAllocator`` free-array layout."""
        if num_gpu_reserved < 0 or num_gpu_reserved > self.geometry.num_gpu_blocks:
            raise ValueError(f'Invalid num_gpu_reserved={num_gpu_reserved} for '
                             f'num_gpu_blocks={self.geometry.num_gpu_blocks}.')
        usable = max(0, self.geometry.num_gpu_blocks - num_gpu_reserved)
        self._kv_free_pages = np.arange(usable, dtype=np.int64) + num_gpu_reserved
        self._kv_free_count = usable

    def _init_unified(self, num_gpu_reserved: int) -> None:
        """Scheme-A ledger: block 0 zero, block 1 pinned reserved pages,
        blocks 2..N_B-1 KV-typed and free."""
        geom = self.geometry
        if num_gpu_reserved < 1 or num_gpu_reserved > geom.num_gpu_blocks:
            raise ValueError(f'Unified mode requires 1 <= num_gpu_reserved <= '
                             f'num_gpu_blocks, got {num_gpu_reserved} and '
                             f'{geom.num_gpu_blocks}.')
        num_blocks = geom.num_unified_blocks
        if geom.num_gpu_blocks != (num_blocks - 1) * geom.pages_per_block:
            raise ValueError('Unified geometry inconsistency: num_gpu_blocks must '
                             'equal (num_unified_blocks - 1) * pages_per_block.')

        self._kv_free_pages = None
        self._kv_free_count = 0
        self._block_type: list[str] = ['zero'] + [FAMILY_KV_PAGE] * (num_blocks - 1)
        # Per-block free-slot bitmaps kept as little-endian uint64 words
        # (slot k -> word k // 64, bit k % 64) plus each block's usable-slot
        # mask, and per-family bitmaps over block ids for the empty and
        # partially-filled blocks: "lowest set bit" replaces sorting block
        # sets per reservation; the uint64 view of the same words serves
        # vectorized batch frees.
        max_cap = max([geom.pages_per_block, *(geom.slots_per_block(name) for name in geom.families)])
        self._wb = -(-max_cap // 64)
        self._free_words = array('Q', bytes(8 * num_blocks * self._wb))
        self._full_words = array('Q', bytes(8 * num_blocks * self._wb))
        self._free_view = np.frombuffer(self._free_words, dtype=np.uint64).reshape(num_blocks, self._wb)
        self._empty_bits: dict[str, int] = {name: 0 for name in geom.families}
        self._partial_bits: dict[str, int] = {name: 0 for name in geom.families}
        self._type_free_units: dict[str, int] = {name: 0 for name in geom.families}
        self._block_pending_counts: dict[int, int] = {}
        for b in range(1, num_blocks):
            base = (b - 1) * geom.pages_per_block
            end = base + geom.pages_per_block
            reserved_in_b = max(0, min(end, num_gpu_reserved) - base)
            full = ((1 << geom.pages_per_block) - 1) ^ ((1 << reserved_in_b) - 1)
            self._set_full_mask(b, full)
            self._set_free_mask(b, full)
            self._type_free_units[FAMILY_KV_PAGE] += geom.pages_per_block - reserved_in_b
            if reserved_in_b == 0:
                self._empty_bits[FAMILY_KV_PAGE] |= 1 << b
            elif full:
                self._partial_bits[FAMILY_KV_PAGE] |= 1 << b
    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def _is_kv(self, family_name: str) -> bool:
        return family_name == FAMILY_KV_PAGE

    def _kv_block(self, page: int) -> int:
        """Unified block hosting KV page ``page``; off mode maps to itself."""
        if not self.geometry.unified:
            return page
        return 1 + page // self.geometry.pages_per_block

    def _is_reserved_page(self, page: int) -> bool:
        if page < 0 or page >= self.num_gpu_reserved:
            return False
        return True

    def _unit_key(self, name: str, unit: int) -> object:
        """Ledger key for a state unit of ``name``."""
        unit = int(unit)
        b, slot_k = self.geometry.unit_id_to_block_slot(name, unit)
        return (name, b, slot_k)

    # ------------------------------------------------------------------
    # KV holder ledger: the single write entry
    # ------------------------------------------------------------------
    def _delta(self, page: int, kind: int, n: int, *, fresh: bool = False) -> None:
        """Scalar shape of the KV ledger's single write entry: add ``n``
        references of holder kind ``kind`` on ``page`` (``n`` may be negative).

        ``fresh=True`` registers the first reference of a page
        that must be free; otherwise a retain needs a live page and a
        release may not drop a kind count below zero. Raises ``ValueError``
        and leaves the page as it was.
        """
        cnt = self._cnt
        b = page * _STRIDE
        c = cnt[b + kind] + n
        if c < 0:
            raise ValueError(f'Holder of kind {_KINDS[kind]} does not hold unit {page} '
                             f'of {FAMILY_KV_PAGE!r}.')
        total = cnt[b + _TOTAL] + n
        if fresh:
            if total != n:
                raise ValueError(f'Page {page} is already live.')
        elif n > 0 and total == n:
            raise ValueError(f'Cannot retain non-live unit {page} of {FAMILY_KV_PAGE!r}: '
                             'no holders.')
        cnt[b + kind] = c
        cnt[b + _TOTAL] = total
        if self._paranoid:
            self._check_page_ledger(page)

    def _check_page_ledger(self, page: int) -> None:
        """Paranoid mode: the page's row and the caches derived from it must
        agree right after a write."""
        b = page * _STRIDE
        cnt = self._cnt
        row = cnt[b:b + _NUM_KINDS]
        if any(c < 0 for c in row) or sum(row) != cnt[b + _TOTAL]:
            raise AssertionError(f'Ledger drift on page {page}: kind counts do not '
                                 'sum to the page total.')
        live = cnt[b + _TOTAL] > 0
        if page < self.num_gpu_reserved and live:
            raise AssertionError('Reserved pages must never carry live holders.')
        if self.geometry.unified and live and self._block_live(self._kv_block(page)) == 0:
            raise AssertionError(f'I1 block {self._kv_block(page)} live count drift: '
                                 f'page {page} is held.')

    def _pick_kind(self, page: int) -> int:
        """Kind the legacy bare free releases on ``page``: the sequence kind
        wherever it is held, else the first kind holding a reference."""
        b = page * _STRIDE
        cnt = self._cnt
        if cnt[b + _SEQ_KIND]:
            return _SEQ_KIND
        for k in range(_NUM_KINDS):
            if cnt[b + k]:
                return k
        raise ValueError(f'Page {page} has no holders.')

    def page_ref_count(self, page: int) -> int:
        """Total holder references on KV page ``page``."""
        return self._cnt[int(page) * _STRIDE + _TOTAL]

    def page_holder_kinds(self, page: int) -> Counter:
        """``{kind: references}`` held on KV page ``page``."""
        b = int(page) * _STRIDE
        cnt = self._cnt
        return Counter({_KINDS[k]: cnt[b + k] for k in range(_NUM_KINDS) if cnt[b + k]})

    def register_liveness_check(self, check: Callable[[], None]) -> None:
        """Register an extra I5 liveness hook run by ``check_invariants``."""
        self._liveness_checks.append(check)

    @property
    def repurpose_count(self) -> int:
        """Cumulative number of block family flips since pool creation."""
        return self._repurpose_count

    def consume_newly_repurposed_blocks(self) -> tuple[int, ...]:
        """Pop and return the block ids flipped since the last consumption."""
        blocks = tuple(self._newly_repurposed_blocks)
        self._newly_repurposed_blocks.clear()
        return blocks

    def bind_state_queries(self, *, access_query=None, writer_query=None,
                           reserved_phase_query=None, zero_block_checker=None,
                           gated_blocks_query=None) -> None:
        """Bind StateManager queries used by the repurposing gate; only
        non-``None`` kwargs are updated."""
        if access_query is not None:
            self._access_query = access_query
        if writer_query is not None:
            self._writer_query = writer_query
        if reserved_phase_query is not None:
            self._reserved_phase_query = reserved_phase_query
        if zero_block_checker is not None:
            self._zero_block_checker = zero_block_checker
        if gated_blocks_query is not None:
            self._gated_blocks_query = gated_blocks_query

    def _sync_block_bucket(self, block: int) -> None:
        """Refresh the empty/partial membership of ``block`` from its free-slot
        bitmap."""
        name = self._block_type[block]
        bits = self._free_mask(block)
        bit = 1 << block
        empty = bits == self._full_mask(block) and not self._block_has_reserved_pages(block)
        partial = not empty and bits != 0
        self._empty_bits[name] = (self._empty_bits[name] & ~bit) | (bit if empty else 0)
        self._partial_bits[name] = (self._partial_bits[name] & ~bit) | (bit if partial else 0)

    def _repurposable_empty_counts(self) -> dict[str, int]:
        """Per-family count of empty blocks that currently pass the 5-condition
        gate.

        O(F + |gated|) when ``gated_blocks_query`` is bound (production); falls back
        to checking only empty blocks when custom per-block lambdas are used in tests.
        """
        counts = {t: bits.bit_count() for t, bits in self._empty_bits.items()}
        if self._gated_blocks_query is not None and not self._block_pending_counts:
            for b in self._gated_blocks_query() or ():
                if 1 <= b < self.geometry.num_unified_blocks and (self._empty_bits[self._block_type[b]] >> b) & 1:
                    counts[self._block_type[b]] -= 1
            return counts
        if (self._access_query is None and self._writer_query is None
                and self._reserved_phase_query is None and not self._block_pending_counts
                and not self._unit_holders):
            return counts
        return {t: sum(1 for b in self._set_bits(bits) if self.repurposable(b))
                for t, bits in self._empty_bits.items()}

    @staticmethod
    def _set_bits(bits: int) -> Iterator[int]:
        """Indices of the set bits of ``bits``, ascending."""
        while bits:
            low = bits & -bits
            yield low.bit_length() - 1
            bits ^= low

    def can_reserve_joint(self, demands: Mapping[str, int]) -> bool:
        """Exact necessary-and-sufficient feasibility check across simultaneous
        family demands (``{family_name: count}``).

        O(F + |gated|) in production via incremental per-family counters.
        """
        if not self.geometry.unified:
            if demands.get(FAMILY_KV_PAGE, 0) > self._kv_free_count:
                return False
            return all(need == 0 for fam, need in demands.items() if fam != FAMILY_KV_PAGE)
        geom = self.geometry
        rep_counts = self._repurposable_empty_counts()
        fungible_blocks = sum(rep_counts.values())
        blocks_needed = 0
        for fam, need in demands.items():
            need = int(need)
            if need <= 0:
                continue
            if fam not in geom.families:
                return False
            unit_cap = geom.pages_per_block if self._is_kv(fam) else geom.slots_per_block(fam)
            non_rep_free = self._type_free_units[fam] - rep_counts[fam] * unit_cap
            rem = max(0, need - non_rep_free)
            if rem == 0:
                continue
            blocks_needed += -(-rem // unit_cap)
            if blocks_needed > fungible_blocks:
                return False
        return blocks_needed <= fungible_blocks

    def has_repurposable_block(self, exclude_family: str | None = None) -> bool:
        """Whether some non-zero block passes the repurposing gate (and is not
        typed ``exclude_family`` when given)."""
        if not self.geometry.unified:
            return False
        rep_counts = self._repurposable_empty_counts()
        return any(cnt > 0 for t, cnt in rep_counts.items() if exclude_family is None or t != exclude_family)

    # ------------------------------------------------------------------
    # num_free / repurposable
    # ------------------------------------------------------------------
    def num_free(self, family: UnitFamily) -> int:
        """Free units of ``family``; no double-counting of empty same-family
        blocks; convertible term is 0 off mode."""
        if not self.geometry.unified:
            return self._kv_free_count if family.name == FAMILY_KV_PAGE else 0
        geom = self.geometry
        name = family.name
        if name not in self._type_free_units:
            return 0
        rep_counts = self._repurposable_empty_counts()
        other_rep = sum(cnt for t, cnt in rep_counts.items() if t != name)
        unit_cap = geom.pages_per_block if self._is_kv(name) else geom.slots_per_block(name)
        return self._type_free_units[name] + other_rep * unit_cap

    def _block_has_reserved_pages(self, block: int) -> bool:
        """Whether ``block`` hosts permanently pinned reserved pages."""
        if not self.geometry.unified or block < 1:
            return False
        return (block - 1) * self.geometry.pages_per_block < self.num_gpu_reserved

    def _block_capacity(self, block: int) -> int:
        """Slots of ``block`` under its current family."""
        geom = self.geometry
        name = self._block_type[block]
        return geom.pages_per_block if name == FAMILY_KV_PAGE else geom.slots_per_block(name)

    def _free_mask(self, block: int) -> int:
        """Free-slot bitmap of ``block`` as one int (bit k = slot k free)."""
        words = self._free_words
        if self._wb == 1:
            return words[block]
        base = block * self._wb
        mask = 0
        for i in range(self._wb):
            mask |= words[base + i] << (64 * i)
        return mask

    def _set_free_mask(self, block: int, mask: int) -> None:
        words = self._free_words
        if self._wb == 1:
            words[block] = mask
            return
        base = block * self._wb
        for i in range(self._wb):
            words[base + i] = (mask >> (64 * i)) & _WORD_MASK

    def _full_mask(self, block: int) -> int:
        """Usable-slot mask of ``block`` (reserved pages of block 1
        excluded)."""
        words = self._full_words
        if self._wb == 1:
            return words[block]
        base = block * self._wb
        mask = 0
        for i in range(self._wb):
            mask |= words[base + i] << (64 * i)
        return mask

    def _set_full_mask(self, block: int, mask: int) -> None:
        words = self._full_words
        if self._wb == 1:
            words[block] = mask
            return
        base = block * self._wb
        for i in range(self._wb):
            words[base + i] = (mask >> (64 * i)) & _WORD_MASK

    def _block_live(self, block: int) -> int:
        """Units taken from ``block`` and not returned yet; the reserved pages
        of block 1 count as live (never free, never reusable)."""
        return 0 if block == 0 else self._block_capacity(block) - self._free_mask(block).bit_count()

    def _block_pending_count(self, block: int) -> int:
        return self._block_pending_counts.get(block, 0) if self.geometry.unified else sum(
            1 for (_, b, _) in self._pending_physical_free if b == block)

    def repurposable(self, block: int) -> bool:
        """Five-condition repurposing gate (DESIGN §3.4).

        Off mode: never.
        """
        if not self.geometry.unified:
            return False
        geom = self.geometry
        # 1. Unified range, live-free, no permanently reserved dummy pages.
        if not (1 <= block < geom.num_unified_blocks):
            return False
        if self._block_live(block) != 0 or self._block_has_reserved_pages(block):
            return False
        # 2. No state slot in the block has holders. KV pages are covered by
        #    the live count above; ``check_invariants`` cross-validates that
        #    count against the holder dicts.
        if self._unit_holders:
            for key in self._block_state_keys(block):
                if key in self._unit_holders:
                    return False
        # 3. No in-flight access on the block.
        if self._access_query is not None and self._access_query(block):
            return False
        # 4. No active writer on the block.
        if self._writer_query is not None and self._writer_query(block):
            return False
        # 5. No pending frees and no reserved phase. A live-free block
        #    cannot carry a reservation holder (holders only live on pages).
        if self._block_pending_counts.get(block, 0):
            return False
        if self._reserved_phase_query is not None and self._reserved_phase_query(block):
            return False
        return True
    # ------------------------------------------------------------------
    # reserve
    # ------------------------------------------------------------------
    def reserve(self, holder: HolderRef, family: UnitFamily, count: int) -> np.ndarray:
        """Allocate ``count`` units of ``family`` for ``holder``."""
        _check_holder_kind(holder)
        kind = _KIND_INDEX[holder.kind]
        if count < 0:
            raise ValueError(f'Invalid reservation count {count}.')
        if self.geometry.unified and family.name not in self.geometry.families:
            raise ValueError(f'Unknown pool family {family.name!r}.')
        if count == 0:
            return np.empty((0, ), dtype=np.int64)

        if not self.geometry.unified:
            if family.name != FAMILY_KV_PAGE:
                raise ValueError(f'Off mode only supports {FAMILY_KV_PAGE!r}, '
                                 f'got {family.name!r}.')
            return self._reserve_off(kind, count)
        if self._is_kv(family.name):
            return self._reserve_unified_kv(kind, count)
        return self._reserve_unified_state(holder, family.name, count)

    def _register_reserve(self, kind: int, pages: np.ndarray) -> None:
        """Record one fresh reference of holder kind ``kind`` on just-freed KV
        pages (every page is validated before the first write)."""
        if pages.size == 0:
            return
        if pages.size == 1:
            self._delta(int(pages[0]), kind, 1, fresh=True)
            return
        if pages.size <= _LOOP_MIN:
            cnt = self._cnt
            for page in pages.tolist():
                if cnt[page * _STRIDE + _TOTAL]:
                    raise ValueError(f'Page {page} is already live.')
            for page in pages.tolist():
                self._delta(page, kind, 1, fresh=True)
            return
        v = self._view
        live = v[pages, _TOTAL] != 0
        if live.any():
            raise ValueError(f'Page {int(pages[int(live.argmax())])} is already live.')
        v[pages, kind] = 1
        v[pages, _TOTAL] = 1

    def _reserve_off(self, kind: int, count: int) -> np.ndarray:
        """Off-mode KV allocation: ``PhysicalAllocator`` slice parity."""
        if self._kv_free_count < count:
            raise MemoryError(_MEMORY_ERROR_MSG)
        num_used = self._usable - self._kv_free_count
        if count == 1:
            page = int(self._kv_free_pages[num_used])
            self._delta(page, kind, 1, fresh=True)
            self._kv_free_count -= 1
            return np.array([page], dtype=np.int64)
        pages = self._kv_free_pages[num_used:num_used + count].copy()
        self._kv_free_count -= count
        self._register_reserve(kind, pages)
        return pages

    def _take_slots(self, name: str, block: int, need: int, out: list, to_unit, to_run) -> int:
        """Move up to ``need`` lowest free slots of ``block`` into ``out`` as
        unit ids: a contiguous run through ``to_run(block, lo, hi)`` (C-level
        ``range``), single slots through ``to_unit(block, slot_k)``. Returns
        the remaining need."""
        bits = self._free_mask(block)
        take = min(bits.bit_count(), need)
        if take:
            lo = (bits & -bits).bit_length() - 1
            run = (1 << take) - 1
            if (bits >> lo) & run == run:
                out.extend(to_run(block, lo, lo + take))
                bits ^= run << lo
            else:
                for _ in range(take):
                    low = bits & -bits
                    bits ^= low
                    out.append(to_unit(block, low.bit_length() - 1))
            self._set_free_mask(block, bits)
            self._type_free_units[name] -= take
            self._sync_block_bucket(block)
        return need - take

    def _reserve_unified_kv(self, kind: int, count: int) -> np.ndarray:
        """Scheme-A KV allocation: pack into partially-filled KV blocks first
        (minimizing fragmentation), then empty KV blocks, then flip lowest-id
        repurposable state blocks."""
        if self.num_free(self.kv_family) < count:
            raise MemoryError(_MEMORY_ERROR_MSG)
        ppb = self.geometry.pages_per_block
        kv_unit = lambda block, slot_k: (block - 1) * ppb + slot_k  # noqa: E731
        kv_run = lambda block, lo, hi: range((block - 1) * ppb + lo, (block - 1) * ppb + hi)  # noqa: E731
        pages: list[int] = []
        need = count
        for blocks in (self._partial_bits[FAMILY_KV_PAGE], self._empty_bits[FAMILY_KV_PAGE]):
            while need and blocks:
                low = blocks & -blocks
                blocks ^= low
                need = self._take_slots(FAMILY_KV_PAGE, low.bit_length() - 1, need, pages, kv_unit, kv_run)
        while need:
            block = self._lowest_repurposable_nonkv(FAMILY_KV_PAGE)
            self._flip_block(block, FAMILY_KV_PAGE)
            need = self._take_slots(FAMILY_KV_PAGE, block, need, pages, kv_unit, kv_run)
        result = np.array(sorted(pages), dtype=np.int64)
        self._register_reserve(kind, result)
        return result

    def _reserve_unified_state(self, holder: HolderRef, name: str, count: int) -> np.ndarray:
        """Scheme-A state allocation: partially-filled blocks of ``name`` first,
        then empty same-family blocks, then flip lowest-id repurposable blocks."""
        family = self.geometry.families[name]
        if self.num_free(family) < count:
            raise MemoryError(_MEMORY_ERROR_MSG)
        geom = self.geometry
        to_unit = lambda block, slot_k: geom.slot_unit_id(name, block, slot_k)  # noqa: E731
        stride = geom.slot_stride_id(name)
        to_run = lambda block, lo, hi: range(  # noqa: E731
            geom.slot_unit_id(name, block, lo), geom.slot_unit_id(name, block, lo) + (hi - lo) * stride, stride)
        uids: list[int] = []
        need = count
        for blocks in (self._partial_bits[name], self._empty_bits[name]):
            while need and blocks:
                low = blocks & -blocks
                blocks ^= low
                need = self._take_slots(name, low.bit_length() - 1, need, uids, to_unit, to_run)
        while need:
            block = self._lowest_repurposable_nonkv(name)
            self._flip_block(block, name)
            need = self._take_slots(name, block, need, uids, to_unit, to_run)
        for uid in uids:
            b, slot_k = geom.unit_id_to_block_slot(name, int(uid))
            self._unit_holders.setdefault((name, b, slot_k), Counter())[holder] += 1
        return np.array(uids, dtype=np.int64)

    def _lowest_repurposable_nonkv(self, name: str) -> int:
        """Lowest block id that is repurposable and not typed ``name``."""
        best: int | None = None
        for t, blocks in self._empty_bits.items():
            if t == name:
                continue
            while blocks:
                low = blocks & -blocks
                blocks ^= low
                b = low.bit_length() - 1
                if best is not None and b >= best:
                    break
                if self.repurposable(b):
                    best = b
                    break
        if best is None:
            raise MemoryError(_MEMORY_ERROR_MSG)
        return best

    def _flip_block(self, block: int, name: str) -> None:
        """Retype the empty ``block`` to family ``name`` with all slots
        free."""
        old_type = self._block_type[block]
        self._type_free_units[old_type] -= self._block_capacity(block)
        bit = 1 << block
        self._empty_bits[old_type] &= ~bit
        self._partial_bits[old_type] &= ~bit
        self._newly_repurposed_blocks.append(block)
        self._repurpose_count += 1
        self._block_type[block] = name
        new_cap = self._block_capacity(block)
        self._set_full_mask(block, (1 << new_cap) - 1)
        self._set_free_mask(block, (1 << new_cap) - 1)
        self._type_free_units[name] += new_cap
        self._empty_bits[name] |= bit
    # ------------------------------------------------------------------
    # retain / release
    # ------------------------------------------------------------------
    def retain(self, holder: HolderRef, blocks: np.ndarray, *, family: UnitFamily | None = None) -> None:
        """Add (holder, unit) references with Counter semantics.

        Raises
        ``ValueError`` on a unit that is not currently live.
        """
        _check_holder_kind(holder)
        name = family.name if family is not None else FAMILY_KV_PAGE
        if not self.geometry.unified or name == FAMILY_KV_PAGE:
            self._retain_kv(_KIND_INDEX[holder.kind], blocks, name)
            return
        for unit, n in Counter(np.asarray(blocks).tolist()).items():
            key = self._unit_key(name, int(unit))
            counter = self._unit_holders.get(key)
            if not counter:
                raise ValueError(f'Cannot retain non-live unit {unit} of {name!r}: '
                                 'no holders.')
            counter[holder] += n

    def _retain_kv(self, kind: int, blocks: np.ndarray, name: str) -> None:
        """KV retain through the ledger's write entry (every page is validated
        before any ledger state changes)."""
        pages = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if pages.size == 0:
            return
        if pages.size == 1:
            self._delta(int(pages[0]), kind, 1)
            return
        uniq, n = self._multiplicities(pages)
        self._apply(uniq, kind, n, name=name)

    @staticmethod
    def _multiplicities(pages: np.ndarray) -> tuple[np.ndarray, int | np.ndarray]:
        """``(unique pages, per-page multiplicity)``: the scalar 1 when
        ``pages`` has no duplicates, else the counts aligned with the sorted
        uniques."""
        lst = pages.tolist()
        if len(set(lst)) == len(lst):
            return pages, 1
        return np.unique(pages, return_counts=True)

    def _apply(self, uniq: np.ndarray, kind: int, n, *, name: str) -> None:
        """Batch shape of the KV ledger's single write entry: add ``n``
        references of holder kind ``kind`` on every page of the duplicate-free
        ``uniq`` (``n`` is a scalar, or the per-page multiplicity aligned with
        ``uniq``).

        Every page is validated before anything changes.
        """
        cnt = self._cnt
        if not isinstance(n, (int, np.integer)):
            ns = [int(x) for x in n]
            for i, page in enumerate(uniq.tolist()):
                b = page * _STRIDE
                if ns[i] > 0 and not cnt[b + _TOTAL]:
                    raise ValueError(f'Cannot retain non-live unit {page} of {name!r}: '
                                     'no holders.')
                if ns[i] < 0 and cnt[b + kind] < -ns[i]:
                    raise ValueError(f'Holder of kind {_KINDS[kind]} does not hold unit {page} '
                                     f'of {name!r}.')
            for i, page in enumerate(uniq.tolist()):
                self._delta(page, kind, ns[i])
            return
        n = int(n)
        if uniq.size <= _LOOP_MIN:
            for page in uniq.tolist():
                b = page * _STRIDE
                if n > 0 and not cnt[b + _TOTAL]:
                    raise ValueError(f'Cannot retain non-live unit {page} of {name!r}: '
                                     'no holders.')
                if n < 0 and cnt[b + kind] < -n:
                    raise ValueError(f'Holder of kind {_KINDS[kind]} does not hold unit {page} '
                                     f'of {name!r}.')
            for page in uniq.tolist():
                self._delta(page, kind, n)
            return
        v = self._view
        col = v[uniq, kind] + n
        if n > 0:
            dead = v[uniq, _TOTAL] == 0
            if dead.any():
                raise ValueError(f'Cannot retain non-live unit {int(uniq[int(dead.argmax())])} '
                                 f'of {name!r}: no holders.')
        else:
            bad = col < 0
            if bad.any():
                raise ValueError(f'Holder of kind {_KINDS[kind]} does not hold unit '
                                 f'{int(uniq[int(bad.argmax())])} of {name!r}.')
        v[uniq, kind] = col
        v[uniq, _TOTAL] += n
        if self._paranoid:
            for page in uniq.tolist():
                self._check_page_ledger(page)

    def release(self, holder: HolderRef, blocks: np.ndarray, *, family: UnitFamily | None = None,
                unique: bool | None = None) -> np.ndarray:
        """Symmetric dereference for ``holder``; returns unit ids whose holder
        count hit zero this call (physically freed unless blocked by in-flight
        accesses).

        Callers that know ``blocks`` has no duplicate
        ids may pass ``unique=True`` to skip the duplicate scan.
        """
        _check_holder_kind(holder)
        name = family.name if family is not None else FAMILY_KV_PAGE
        if not self.geometry.unified or name == FAMILY_KV_PAGE:
            kind = _KIND_INDEX[holder.kind]
            return self._release_kv(kind, np.asarray(blocks, dtype=np.int64).reshape(-1), name,
                                    unique=bool(unique))
        deregistered: list[int] = []
        for unit, n in Counter(np.asarray(blocks).tolist()).items():
            unit = int(unit)
            key = self._unit_key(name, unit)
            counter = self._unit_holders.get(key)
            if not counter or counter.get(holder, 0) < n:
                raise ValueError(f'Holder {holder} does not hold unit {unit} '
                                 f'of {name!r}.')
            counter[holder] -= n
            if counter[holder] <= 0:
                del counter[holder]
            if not counter:
                self._unit_holders.pop(key, None)
                deregistered.append(unit)
        self._physically_free(name, deregistered)
        return np.array(deregistered, dtype=np.int64)

    def _release_kv(self, kind: int, pages: np.ndarray, name: str, *, unique: bool) -> np.ndarray:
        """KV release through the ledger's write entry; returns the pages that
        lost their last reference this call, in first-occurrence order."""
        if pages.size == 0:
            return np.empty((0, ), dtype=np.int64)
        if pages.size == 1:
            page = int(pages[0])
            self._delta(page, kind, -1)
            if not self._cnt[page * _STRIDE + _TOTAL]:
                self._physically_free(name, [page])
                return np.array([page], dtype=np.int64)
            return np.empty((0, ), dtype=np.int64)
        return self._release_pages(pages, kind, unique)

    def _release_pages(self, pages: np.ndarray, kind: int | None, unique: bool) -> np.ndarray:
        """Batch body of ``release`` (holder ``kind``) and ``release_any_seq``
        (``kind is None``: the kind is picked per page): release one reference
        or the per-page multiplicity on every page after validating all of
        them; returns the pages that lost their last reference, in first-
        occurrence order."""
        lst = None if unique else pages.tolist()
        if unique or len(set(lst)) == len(lst):
            uniq, n = pages, -1
        else:
            uniq, counts = np.unique(pages, return_counts=True)
            n = -counts
        if kind is None:
            cnt = self._cnt
            if uniq.size <= _LOOP_MIN:
                uniform = all(cnt[page * _STRIDE + _SEQ_KIND] for page in uniq.tolist())
            else:
                uniform = bool((self._view[uniq, _SEQ_KIND] > 0).all())
            if not uniform:
                picks = [(page, self._pick_kind(page)) for page in uniq.tolist()]
                ns = n if isinstance(n, int) else n.tolist()
                for (page, k), m in zip(picks, ns):
                    if cnt[page * _STRIDE + k] < -m:
                        raise ValueError(f'Holder of kind {_KINDS[k]} does not hold unit {page} '
                                         f'of {FAMILY_KV_PAGE!r}.')
                for (page, k), m in zip(picks, ns):
                    self._delta(page, k, m)
                return self._freed_result(lst, uniq)
            kind = _SEQ_KIND
        self._apply(uniq, kind, n, name=FAMILY_KV_PAGE)
        return self._freed_result(lst, uniq)

    def _freed_result(self, lst: list[int] | None, uniq: np.ndarray) -> np.ndarray:
        """Pages of ``uniq`` whose total dropped to zero, in ``lst`` order when
        ``lst`` is given (duplicate ids collapse to their first occurrence)."""
        dead = self._view[uniq, _TOTAL] == 0
        if lst is None:
            result = uniq[dead]
        else:
            dead_set = set(uniq[dead].tolist())
            result = np.array([p for p in dict.fromkeys(lst) if p in dead_set], dtype=np.int64)
        self._physically_free(FAMILY_KV_PAGE, result)
        return result

    def release_any_seq(self, pages: np.ndarray, *, unique: bool | None = None) -> np.ndarray:
        """Legacy bare ``LogicalAllocator.free`` path: release each page via
        its sequence-kind reference (else any holder kind).

        Callers that know
        ``pages`` has no duplicate ids may pass ``unique=True`` to skip the
        duplicate scan.
        """
        pages = np.asarray(pages, dtype=np.int64).reshape(-1)
        if pages.size == 0:
            return np.empty((0, ), dtype=np.int64)
        if pages.size == 1:
            page = int(pages[0])
            self._delta(page, self._pick_kind(page), -1)
            if not self._cnt[page * _STRIDE + _TOTAL]:
                self._physically_free(FAMILY_KV_PAGE, [page])
                return np.array([page], dtype=np.int64)
            return np.empty((0, ), dtype=np.int64)
        return self._release_pages(pages, None, bool(unique))

    def _physically_free(self, name: str, units: list[int] | np.ndarray) -> None:
        """Physical reuse gate (I1): return zero-holder units to their free
        lists unless an in-flight access still uses the storage."""
        if len(units) == 0:
            return
        if not self.geometry.unified:
            if self._access_query is None:
                k = len(units)
                num_used = self._usable - self._kv_free_count
                self._kv_free_pages[num_used - k:num_used] = units
                self._kv_free_count += k
                return
            freed = []
            for page in units:
                if self._access_query is not None and self._access_query(page):
                    self._pending_physical_free.append((name, page, page))
                else:
                    freed.append(page)
            if freed:
                usable = self.geometry.num_gpu_blocks - self.num_gpu_reserved
                num_used = usable - self._kv_free_count
                k = len(freed)
                self._kv_free_pages[num_used - k:num_used] = freed
                self._kv_free_count += k
            return
        geom = self.geometry
        is_kv = self._is_kv(name)
        if len(units) <= 32:
            self._free_units_small(name, is_kv, units)
            return
        units_arr = np.asarray(units, dtype=np.int64).reshape(-1)
        if is_kv:
            ppb = geom.pages_per_block
            blocks = 1 + units_arr // ppb
            slots = units_arr - (blocks - 1) * ppb
            local = units_arr
        else:
            bstride, sstride = geom.block_stride_id(name), geom.slot_stride_id(name)
            blocks = units_arr // bstride
            slots = (units_arr % bstride) // sstride
            local = slots
        if self._access_query is not None:
            pending = np.zeros(units_arr.size, dtype=bool)
            for b in np.unique(blocks).tolist():
                if self._access_query(b):
                    rows = np.nonzero(blocks == b)[0]
                    pending[rows] = True
                    self._block_pending_counts[b] = self._block_pending_counts.get(b, 0) + rows.size
                    for i in rows.tolist():
                        self._pending_physical_free.append((name, b, int(local[i])))
            if pending.all():
                return
            if pending.any():
                blocks, slots = blocks[~pending], slots[~pending]
        if blocks.size == 0:
            return
        np.bitwise_or.at(self._free_view, (blocks, slots >> 6),
                         np.left_shift(np.uint64(1), (slots & 63).astype(np.uint64)))
        touched, counts = np.unique(blocks, return_counts=True)
        free_units = self._type_free_units
        for b, c in zip(touched.tolist(), counts.tolist()):
            free_units[name] += c
        for b in touched.tolist():
            self._sync_block_bucket(b)

    def _free_units_small(self, name: str, is_kv: bool, units: list[int] | np.ndarray) -> None:
        """Return a handful of zero-holder units to their blocks without
        numpy."""
        geom = self.geometry
        ppb = geom.pages_per_block
        if not is_kv:
            bstride, sstride = geom.block_stride_id(name), geom.slot_stride_id(name)
        words, wb = self._free_words, self._wb
        free_units = self._type_free_units
        pending, pending_counts = self._pending_physical_free, self._block_pending_counts
        access = self._access_query
        touched: set[int] = set()
        for unit in units:
            unit = int(unit)
            if is_kv:
                block = 1 + unit // ppb
                slot = unit - (block - 1) * ppb
                local = unit
            else:
                block, rem = divmod(unit, bstride)
                slot = rem // sstride
                local = slot
            if access is not None and access(block):
                pending.append((name, block, local))
                pending_counts[block] = pending_counts.get(block, 0) + 1
                continue
            words[block * wb + (slot >> 6)] |= 1 << (slot & 63)
            free_units[name] += 1
            touched.add(block)
        for block in touched:
            self._sync_block_bucket(block)

    def reclaim_finished_accesses(self) -> int:
        """Flush pending physical frees whose in-flight accesses finished;
        returns the number of units reclaimed."""
        if not self._pending_physical_free:
            return 0
        still_pending: list[tuple[str, int, int]] = []
        reclaimed = 0
        touched_blocks: set[int] = set()
        for (name, block, local) in self._pending_physical_free:
            if self._access_query is not None and self._access_query(block):
                still_pending.append((name, block, local))
                continue
            if not self.geometry.unified:
                usable = self.geometry.num_gpu_blocks - self.num_gpu_reserved
                num_used = usable - self._kv_free_count
                self._kv_free_pages[num_used - 1:num_used] = block
                self._kv_free_count += 1
                reclaimed += 1
                continue
            if name == FAMILY_KV_PAGE:
                slot = local - (block - 1) * self.geometry.pages_per_block
            else:
                slot = local
            self._free_words[block * self._wb + (slot >> 6)] |= 1 << (slot & 63)
            self._type_free_units[name] += 1
            rem = self._block_pending_counts.get(block, 0) - 1
            if rem > 0:
                self._block_pending_counts[block] = rem
            else:
                self._block_pending_counts.pop(block, None)
            touched_blocks.add(block)
            reclaimed += 1
        self._pending_physical_free = still_pending
        for block in touched_blocks:
            self._sync_block_bucket(block)
        return reclaimed

    # ------------------------------------------------------------------
    # Eviction queries
    # ------------------------------------------------------------------
    def is_evictable(self, blocks: np.ndarray) -> bool:
        """KV-level eviction check: every page non-reserved and held by
        exactly one ``trie`` reference."""
        pages = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if pages.size == 0:
            return True
        cnt = self._cnt
        for page in pages.tolist():
            if page < self.num_gpu_reserved:
                return False
            b = page * _STRIDE
            if cnt[b + _TOTAL] != 1 or cnt[b + _TRIE_KIND] != 1:
                return False
        return True

    # ------------------------------------------------------------------
    # Holder views
    # ------------------------------------------------------------------
    def _block_state_keys(self, block: int) -> Iterator[object]:
        """State-slot ledger keys inside ``block`` (unified mode)."""
        geom = self.geometry
        if not 1 <= block < geom.num_unified_blocks:
            return
        for name in geom.families:
            if name == FAMILY_KV_PAGE:
                continue
            for slot_k in range(geom.slots_per_block(name)):
                yield (name, block, slot_k)

    def _block_kv_page_range(self, block: int) -> range:
        """KV pages inside ``block``; empty off mode (page keys are ints)."""
        if not self.geometry.unified:
            return range(0)
        if not 1 <= block < self.geometry.num_unified_blocks:
            return range(0)
        geom = self.geometry
        return range((block - 1) * geom.pages_per_block, block * geom.pages_per_block)

    def holder_kinds(self, block: int) -> frozenset[str]:
        """Kinds of holders referencing anything inside ``block``."""
        return frozenset(self.iter_holder_kinds(block))

    def iter_holder_kinds(self, block: int) -> Iterator[str]:
        """Iterate the kinds of holders referencing anything inside ``block``
        (a KV page off mode)."""
        geom = self.geometry
        if geom.unified:
            if block < 0 or block >= geom.num_unified_blocks:
                raise ValueError(f'Block {block} out of range '
                                 f'[0, {geom.num_unified_blocks}).')
            pages: Iterable[int] = self._block_kv_page_range(block)
        else:
            if block < 0 or block >= geom.num_gpu_blocks:
                raise ValueError(f'Page {block} out of range '
                                 f'[0, {geom.num_gpu_blocks}).')
            pages = range(block, block + 1)
        cnt = self._cnt
        for page in pages:
            b = page * _STRIDE
            for k in range(_NUM_KINDS):
                if cnt[b + k]:
                    yield _KINDS[k]
        if geom.unified:
            for key in self._block_state_keys(block):
                for holder in self._unit_holders.get(key, ()):
                    yield holder.kind

    # ------------------------------------------------------------------
    # Reconciliation (I5)
    # ------------------------------------------------------------------
    def reconcile_logical_allocator(self, allocator: object) -> None:
        """Bidirectional numerical check against ``LogicalAllocator``:

        1:1 bijection between live GPU logical blocks and live GPU pages,
        plus exact ``ref_count == page_ref_count`` equality per pair.
        """
        num_gpu_blocks = self.geometry.num_gpu_blocks
        log_mem = getattr(allocator, '_log_mem', allocator)
        ref_count = np.asarray(log_mem.ref_count)
        phy_map = np.asarray(log_mem.phy_map)
        live_lids = np.nonzero((ref_count > 0) & (phy_map < num_gpu_blocks))[0]
        logical_pages = sorted(int(phy_map[lid]) for lid in live_lids)
        if len(set(logical_pages)) != len(logical_pages):
            raise ValueError(f'Logical GPU blocks alias physical pages: {logical_pages}.')
        pool_pages = sorted(self._live_pages())
        if logical_pages != pool_pages:
            raise ValueError(f'Logical/pool live-page mismatch: '
                             f'logical={logical_pages} pool={pool_pages}.')
        phys = phy_map[live_lids]
        expected = ref_count[live_lids]
        for i in range(len(phys)):
            page = int(phys[i])
            pool_total = self.page_ref_count(page)
            if pool_total != int(expected[i]):
                raise ValueError(f'ref_count mismatch on page {page}: '
                                 f'logical={int(expected[i])} pool={pool_total}.')

    def _live_pages(self) -> list[int]:
        """Physical KV pages currently held by at least one holder."""
        return np.nonzero(self._view[:, _TOTAL] > 0)[0].tolist()

    # ------------------------------------------------------------------
    # Invariants
    # ------------------------------------------------------------------
    def check_invariants(self) -> None:
        """Run invariant checks I1-I7 (explicit raises, ``-O``-safe)."""
        self._check_ledger_consistency()
        self._check_i1_occupancy()
        self._check_i2_family()
        self._check_i3_page_density()
        self._check_i4_zero_block()
        for check in self._liveness_checks:
            check()
        self._check_i6_block_containment()
        self._check_i7_zero_state()

    def _check_ledger_consistency(self) -> None:
        """KV holder ledger internal consistency (all modes): no negative kind
        count, kind counts sum to the page total, and reserved pages never
        carry holders."""
        v = self._view
        if (v[:, :_NUM_KINDS] < 0).any():
            raise AssertionError('Ledger drift: negative holder count.')
        if not np.array_equal(v[:, :_NUM_KINDS].sum(axis=1), v[:, _TOTAL]):
            raise AssertionError('Ledger drift: kind counts do not sum to '
                                 'page totals.')
        reserved = min(self.num_gpu_reserved, self.geometry.num_gpu_blocks)
        if reserved and v[:reserved, _TOTAL].any():
            raise AssertionError('Reserved pages must never carry live '
                                 'holders.')

    def _check_i1_occupancy(self) -> None:
        """I1: reserved + live(+pending) + free partition, exact counts."""
        if not self.geometry.unified:
            num_blocks = self.geometry.num_gpu_blocks
            live = int((self._view[:, _TOTAL] > 0).sum())
            total = (self.num_gpu_reserved + live + len(self._pending_physical_free) +
                     self._kv_free_count)
            if total != num_blocks:
                raise AssertionError(f'I1 off-mode occupancy mismatch: reserved='
                                     f'{self.num_gpu_reserved} live={live} '
                                     f'pending={len(self._pending_physical_free)} '
                                     f'free={self._kv_free_count} != {num_blocks}.')
            used = num_blocks - self.num_gpu_reserved - self._kv_free_count
            free_pages = self._kv_free_pages[used:used + self._kv_free_count]
            if len(set(free_pages.tolist())) != self._kv_free_count:
                raise AssertionError('I1 off-mode free list has duplicates.')
            return
        geom = self.geometry
        expected_free: dict[str, int] = {name: 0 for name in geom.families}
        expected_empty: dict[str, int] = {name: 0 for name in geom.families}
        expected_partial: dict[str, int] = {name: 0 for name in geom.families}
        for b in range(1, geom.num_unified_blocks):
            name = self._block_type[b]
            capacity = (geom.pages_per_block if name == FAMILY_KV_PAGE else
                        geom.slots_per_block(name))
            base = (b - 1) * geom.pages_per_block
            # Reserved pinned pages of block 1 are part of the live count.
            reserved_in_b = (max(0, min(base + geom.pages_per_block, self.num_gpu_reserved) - base)
                             if name == FAMILY_KV_PAGE else 0)
            full = ((1 << capacity) - 1) ^ ((1 << reserved_in_b) - 1)
            free = self._free_mask(b).bit_count()
            expected_free[name] += free
            live = self._block_live(b)
            if live == 0 and not self._block_has_reserved_pages(b):
                expected_empty[name] |= 1 << b
            elif free > 0:
                expected_partial[name] |= 1 << b
            pending = self._block_pending_count(b)
            pr = self._block_kv_page_range(b)
            held = int((self._view[pr.start:pr.stop, _TOTAL] > 0).sum())
            for key in self._block_state_keys(b):
                if self._unit_holders.get(key):
                    held += 1
            if live != held + pending + reserved_in_b:
                raise AssertionError(f'I1 block {b} ({name}) live count drift: '
                                     f'live={live} != held({held}) + '
                                     f'pending({pending}) + reserved({reserved_in_b}).')
            if self._full_mask(b) != full or self._free_mask(b) & ~full:
                raise AssertionError(f'I1 block {b} ({name}) occupancy mismatch: '
                                     f'live={live} free={free} != {capacity}.')
        if self._type_free_units != expected_free:
            raise AssertionError(f'I1 type_free_units drift: {self._type_free_units} != {expected_free}.')
        if self._empty_bits != expected_empty:
            raise AssertionError('I1 empty_blocks_by_type drift.')
        if self._partial_bits != expected_partial:
            raise AssertionError('I1 partial_blocks_by_type drift.')
        zero_holders = sum(sum(c.values()) for key, c in self._unit_holders.items()
                           if isinstance(key, tuple) and key[1] == 0)
        if zero_holders:
            raise AssertionError(f'I1 zero block holds {zero_holders} references.')
    def _check_i2_family(self) -> None:
        """I2: single valid family per block; live units match block type."""
        if not self.geometry.unified:
            return
        geom = self.geometry
        for b in range(1, geom.num_unified_blocks):
            name = self._block_type[b]
            if name not in geom.families:
                raise AssertionError(f'I2 block {b} has invalid type {name!r}.')
        for key, counter in self._unit_holders.items():
            if not counter:
                raise AssertionError(f'I2 stale empty holder ledger {key!r}.')
            if isinstance(key, int):
                name = FAMILY_KV_PAGE
            else:
                name = key[0]
            b = self._kv_block(key) if isinstance(key, int) else key[1]
            if self._block_type[b] != name:
                raise AssertionError(f'I2 unit {key!r} lives in block {b} typed '
                                     f'{self._block_type[b]!r}, not {name!r}.')

    def _check_i3_page_density(self) -> None:
        """I3: KV page ids in range and map to valid KV blocks."""
        num_pages = self.geometry.num_gpu_blocks
        for page in self._live_pages():
            if not 0 <= page < num_pages:
                raise AssertionError(f'I3 page id {page} out of range [0, {num_pages}).')
            if self.geometry.unified:
                b = self._kv_block(page)
                if not 1 <= b < self.geometry.num_unified_blocks:
                    raise AssertionError(f'I3 page {page} maps to invalid block {b}.')

    def _check_i4_zero_block(self) -> None:
        """I4: zero block intact (unified mode only)."""
        if not self.geometry.unified:
            return
        if self._block_type[0] != 'zero':
            raise AssertionError(f'I4 block 0 typed {self._block_type[0]!r}, '
                                 "expected 'zero'.")
        if self.repurposable(0):
            raise AssertionError('I4 zero block reported repurposable.')
        if self._zero_block_checker is not None and not self._zero_block_checker():
            raise AssertionError('I4 zero_block_checker reported the zero block '
                                 'is not all-zero.')

    def _check_i6_block_containment(self) -> None:
        """I6: every live state unit decodes to a valid (block, slot) and
        byte range."""
        if not self.geometry.unified:
            return
        geom = self.geometry
        for key in self._unit_holders:
            if isinstance(key, int):
                continue
            name, b, slot_k = key
            uid = geom.slot_unit_id(name, b, slot_k)
            decoded = geom.unit_id_to_block_slot(name, uid)
            if decoded != (b, slot_k):
                raise AssertionError(f'I6 unit {key!r} uid {uid} decodes to '
                                     f'{decoded}.')
            addr = geom.slot_byte_addr(name, b, slot_k)
            if not b * geom.block_bytes <= addr < (b + 1) * geom.block_bytes:
                raise AssertionError(f'I6 unit {key!r} byte addr {addr} outside '
                                     f'block {b} range.')

    def _check_i7_zero_state(self) -> None:
        """I7: no state family ever touches uid 0; reserved pages stay out
        of free lists and are never evictable."""
        for key, counter in self._unit_holders.items():
            if isinstance(key, tuple) and counter:
                name, b, slot_k = key
                if b == 0 or self.geometry.slot_unit_id(name, b, slot_k) == 0:
                    raise AssertionError(f'I7 state unit {key!r} aliases uid 0.')
        if not self.geometry.unified:
            used = self.geometry.num_gpu_blocks - self.num_gpu_reserved - self._kv_free_count
            for page in self._kv_free_pages[used:used + self._kv_free_count].tolist():
                if page < self.num_gpu_reserved:
                    raise AssertionError(f'I7 reserved page {page} in free list.')
            return
        reserved = self.num_gpu_reserved
        for b in range(1, self.geometry.num_unified_blocks):
            if self._block_type[b] != FAMILY_KV_PAGE:
                continue
            base = (b - 1) * self.geometry.pages_per_block
            reserved_in_b = max(0, min(base + self.geometry.pages_per_block, reserved) - base)
            if self._free_mask(b) & ((1 << reserved_in_b) - 1):
                raise AssertionError(f'I7 reserved page in free list (block {b}).')
        reserved = list(range(min(self.num_gpu_reserved, self.geometry.num_gpu_blocks)))
        if reserved and self.is_evictable(np.array(reserved, dtype=np.int64)):
            raise AssertionError('I7 reserved pages reported evictable.')
