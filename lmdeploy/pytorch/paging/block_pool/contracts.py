# Copyright (c) OpenMMLab. All rights reserved.
"""Unified block pool contracts (DESIGN.md v8 §3.3 / §3.4).

Type-level stubs only in PR-A: family descriptors, holder kinds, and the
BlockPool protocol that PR-C1a implements. No runtime logic lives here.
"""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

__all__ = [
    'FAMILY_KV_PAGE', 'FAMILY_STATE_UNIT_CONV', 'FAMILY_STATE_UNIT_REC', 'FAMILY_STATE_AUX',
    'SPEC_FAMILY_TO_POOL_FAMILY', 'HOLDER_KIND_SEQ', 'HOLDER_KIND_TRIE', 'HOLDER_KIND_CHECKPOINT',
    'HOLDER_KIND_TRANSFER', 'HOLDER_KIND_PREFETCH', 'HOLDER_KIND_RESERVATION',
    'HOLDER_KIND_STATE_UNIT_CONV', 'HOLDER_KIND_STATE_UNIT_REC', 'HOLDER_KIND_STATE_AUX',
    'HOLDER_KIND_STORE_UPLOAD', 'HOLDER_KIND_STORE_LOAD', 'HOLDER_KINDS', 'UnitFamily', 'HolderRef',
    'BlockPoolProtocol'
]

# Pool family names (UnitFamily.name values).
FAMILY_KV_PAGE = 'kv_page'
FAMILY_STATE_UNIT_CONV = 'state_unit_conv'
FAMILY_STATE_UNIT_REC = 'state_unit_rec'
FAMILY_STATE_AUX = 'state_aux'

# StateCacheSpec.family (spec side) -> pool family name (pool side).
SPEC_FAMILY_TO_POOL_FAMILY = {
    'conv': FAMILY_STATE_UNIT_CONV,
    'rec': FAMILY_STATE_UNIT_REC,
    'aux': FAMILY_STATE_AUX,
}

# Holder kinds (DESIGN §3.4). Adding a kind is a BlockPool module-level PR.
HOLDER_KIND_SEQ = 'seq'
HOLDER_KIND_TRIE = 'trie'
HOLDER_KIND_CHECKPOINT = 'checkpoint'
HOLDER_KIND_TRANSFER = 'transfer'
HOLDER_KIND_PREFETCH = 'prefetch'
HOLDER_KIND_RESERVATION = 'reservation'
HOLDER_KIND_STATE_UNIT_CONV = 'state_unit_conv'
HOLDER_KIND_STATE_UNIT_REC = 'state_unit_rec'
HOLDER_KIND_STATE_AUX = 'state_aux'
HOLDER_KIND_STORE_UPLOAD = 'store_upload'
HOLDER_KIND_STORE_LOAD = 'store_load'

HOLDER_KINDS: frozenset[str] = frozenset({
    HOLDER_KIND_SEQ,
    HOLDER_KIND_TRIE,
    HOLDER_KIND_CHECKPOINT,
    HOLDER_KIND_TRANSFER,
    HOLDER_KIND_PREFETCH,
    HOLDER_KIND_RESERVATION,
    HOLDER_KIND_STATE_UNIT_CONV,
    HOLDER_KIND_STATE_UNIT_REC,
    HOLDER_KIND_STATE_AUX,
    HOLDER_KIND_STORE_UPLOAD,
    HOLDER_KIND_STORE_LOAD,
})


@dataclass(frozen=True)
class UnitFamily:
    """Family descriptor (DESIGN §3.3).

    ``g`` is the gcd view stride(0) in
    bytes, ``sigma`` the whole-family slot size in bytes, ``num_units`` the
    view length floor(P / g). ``zero_id`` is always 0: the zero-state slot
    lives in block 0 and is never handed out by the allocator.
    """

    name: str
    g: int
    sigma: int
    num_units: int
    zero_id: int = 0


class HolderRef(NamedTuple):
    """(holder kind, holder id) reference into the pool occupancy ledger."""

    kind: str
    id: int


class BlockPoolProtocol(Protocol):
    """Single occupancy authority over GPU pages and state slots (DESIGN §3.4).

    Implemented in PR-C1a; signatures frozen here.
    """
    def reserve(self, holder: HolderRef, family: UnitFamily, count: int) -> np.ndarray:
        """Allocate ``count`` units of ``family`` for ``holder``.

        State families use count=1; KV uses page counts (returns contiguous page runs at block granularity).
        """
        ...

    def retain(self, holder: HolderRef, blocks: np.ndarray) -> None:
        """Add a (holder, block) reference (Counter semantics)."""
        ...

    def release(self, holder: HolderRef, blocks: np.ndarray) -> np.ndarray:
        """Symmetric dereference; returns ids logically deregistered this call.

        Physical reuse gate: zero live slots and no in-flight accesses
        (I1).
        """
        ...

    def num_free(self, family: UnitFamily) -> int:
        """Free slots of ``family``: idle slots in f-type blocks (b>=1) plus
        repurposable blocks times U_f.

        Off mode: convertible term is always 0.
        """
        ...

    def is_evictable(self, blocks: np.ndarray) -> bool:
        """KV page-level holders check; reserved entries explicitly
        excluded."""
        ...

    def repurposable(self, block: int) -> bool:
        """Single choke point of the five-condition repurposing gate."""
        ...

    def holder_kinds(self, block: int) -> frozenset[str]:
        """Kinds of holders referencing anything inside ``block``."""
        ...

    def iter_holder_kinds(self, block: int) -> Iterator[str]:
        """Iterate the holder kinds referencing anything inside ``block``."""
        ...

    def check_invariants(self) -> None:
        """Run the seven invariant checks I1-I7."""
        ...
