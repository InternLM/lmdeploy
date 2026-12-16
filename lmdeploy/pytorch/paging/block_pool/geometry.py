# Copyright (c) OpenMMLab. All rights reserved.
"""Unified block pool geometry (DESIGN.md v8 §2.3 / §3.1 / §3.3 / §3.5).

Pure functions and frozen data structures; no allocation, no torch state.
Scheme A (user ruling): unified pool byte range [0, N_B * B) with block 0 as
the permanent read-only zero block; the KV page view base starts at byte
offset +B (block 1), so ``num_gpu_blocks`` keeps its page-count semantics
1:1 with the existing KV view.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, gcd, prod
from typing import TYPE_CHECKING, Literal

import torch

from lmdeploy.pytorch.config import SSMStateCapacity, StateCacheSpec

from .contracts import FAMILY_KV_PAGE, FAMILY_STATE_AUX, SPEC_FAMILY_TO_POOL_FAMILY, UnitFamily

if TYPE_CHECKING:
    from lmdeploy.pytorch.engine.cache_engine.schema import CacheTensorSpec

__all__ = [
    'DEFAULT_MAX_UNIFIED_BLOCK_BYTES', 'TMA_ALIGNMENT_BYTES', 'MAX_INT32_UNITS', 'StateSubSpecPlacement',
    'StateFamilySpec', 'UnifiedPoolGeometry', 'compute_kv_page_bytes', 'derive_state_families',
    'compute_unified_block_bytes', 'build_off_mode_geometry', 'build_unified_pool_geometry',
    'validate_unified_pool_geometry', 'validate_state_capacity_for_pool'
]

DEFAULT_MAX_UNIFIED_BLOCK_BYTES = 64 * 1024 * 1024
TMA_ALIGNMENT_BYTES = 16
MAX_INT32_UNITS = (1 << 31) - 1


@dataclass(frozen=True)
class StateSubSpecPlacement:
    """Placement of one named state spec inside its family slot."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset_bytes: int
    nbytes: int
    layer_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class StateFamilySpec:
    """One derived state family: pool-side name plus slot size and the
    sub-spec placements packed into the slot."""

    pool_family: str
    spec_family: str
    sigma: int
    prefix_checkpoint: bool
    sub_specs: tuple[StateSubSpecPlacement, ...]


@dataclass(frozen=True)
class UnifiedPoolGeometry:
    """Frozen geometry of the unified (or off-mode) byte pool."""

    unified: bool
    page_bytes: int
    block_bytes: int
    pages_per_block: int
    num_gpu_blocks: int
    num_unified_blocks: int
    kv_base_offset_bytes: int
    pool_bytes: int
    families: dict[str, UnitFamily] = field(default_factory=dict)
    state_family_specs: tuple[StateFamilySpec, ...] = ()

    def slots_per_block(self, family_name: str) -> int:
        """U_f = B // sigma_f: whole family slots that fit in one block."""
        return self.block_bytes // self.families[family_name].sigma

    def slot_stride_id(self, family_name: str) -> int:
        """Per-slot id step: sigma_f // g_f."""
        family = self.families[family_name]
        return family.sigma // family.g

    def block_stride_id(self, family_name: str) -> int:
        """Per-block id step: B // g_f."""
        return self.block_bytes // self.families[family_name].g

    def fill_ratio(self, family_name: str) -> float:
        """U_f * sigma_f / B: floor-fit fill ratio (remainder is the only
        waste)."""
        family = self.families[family_name]
        return (self.slots_per_block(family_name) * family.sigma) / self.block_bytes

    def slot_byte_addr(self, family_name: str, block_id: int, slot_k: int) -> int:
        """Byte address of family slot (block_id, slot_k); 0-based k in [0,
        U_f).

        Block 0 hosts only the zero slot (0, 0) at byte 0.
        """
        if block_id == 0 and slot_k == 0:
            return 0
        if block_id < 1 or block_id >= self.num_unified_blocks:
            raise ValueError(f'Block {block_id} out of allocatable range [1, {self.num_unified_blocks}).')
        num_slots = self.slots_per_block(family_name)
        if not 0 <= slot_k < num_slots:
            raise ValueError(f'Slot k={slot_k} out of range [0, {num_slots}) for family {family_name!r}.')
        return block_id * self.block_bytes + slot_k * self.families[family_name].sigma

    def slot_unit_id(self, family_name: str, block_id: int, slot_k: int) -> int:
        """Family view unit id (Lemma 1): b * (B/g) + k * (sigma/g)."""
        if block_id == 0 and slot_k == 0:
            return 0
        if block_id < 1 or block_id >= self.num_unified_blocks:
            raise ValueError(f'Block {block_id} out of allocatable range [1, {self.num_unified_blocks}).')
        num_slots = self.slots_per_block(family_name)
        if not 0 <= slot_k < num_slots:
            raise ValueError(f'Slot k={slot_k} out of range [0, {num_slots}) for family {family_name!r}.')
        return block_id * self.block_stride_id(family_name) + slot_k * self.slot_stride_id(family_name)

    def unit_id_to_block_slot(self, family_name: str, unit_id: int) -> tuple[int, int]:
        """Exact inverse of :meth:`slot_unit_id` (Lemma 2 injectivity) with
        bounds and alignment checks; id 0 maps back to the zero slot."""
        block_stride = self.block_stride_id(family_name)
        if unit_id == 0:
            return (0, 0)
        if unit_id < 0:
            raise ValueError(f'Negative unit id {unit_id}.')
        block_id, remainder = divmod(unit_id, block_stride)
        if block_id < 1 or block_id >= self.num_unified_blocks:
            raise ValueError(f'Unit id {unit_id} maps to block {block_id} outside [1, {self.num_unified_blocks}).')
        num_slots = self.slots_per_block(family_name)
        slot_stride = self.slot_stride_id(family_name)
        slot_k = remainder // slot_stride
        if remainder % slot_stride != 0 or slot_k >= num_slots:
            raise ValueError(f'Unit id {unit_id} is not a valid slot id '
                             f'for family {family_name!r}.')
        return (block_id, slot_k)

    def kv_page_to_block_subpage(self, kv_page_id: int) -> tuple[int, int]:
        """KV page -> (unified block, sub-page).

        Scheme A: physical KV page p
        lives at byte B + p * page_bytes. Off mode: identity (page, 0).
        """
        if kv_page_id < 0 or kv_page_id >= self.num_gpu_blocks:
            raise ValueError(f'kv page id {kv_page_id} out of range [0, {self.num_gpu_blocks}).')
        if not self.unified:
            return (kv_page_id, 0)
        return (1 + kv_page_id // self.pages_per_block, kv_page_id % self.pages_per_block)

    def kv_page_byte_addr(self, kv_page_id: int) -> int:
        """Byte address of KV page ``kv_page_id``."""
        if kv_page_id < 0 or kv_page_id >= self.num_gpu_blocks:
            raise ValueError(f'kv page id {kv_page_id} out of range [0, {self.num_gpu_blocks}).')
        return self.kv_base_offset_bytes + kv_page_id * self.page_bytes

    def block_to_kv_pages(self, block_id: int) -> range:
        """KV pages hosted by ``block_id``; only KV-typed unified blocks
        (block_id >= 1) map to pages.

        Off mode: identity.
        """
        if not self.unified:
            if block_id < 0 or block_id >= self.num_unified_blocks:
                raise ValueError(f'Block {block_id} out of range.')
            return range(block_id, block_id + 1)
        if block_id < 1 or block_id >= self.num_unified_blocks:
            raise ValueError(f'Block {block_id} is not a KV block.')
        return range((block_id - 1) * self.pages_per_block, block_id * self.pages_per_block)

def compute_kv_page_bytes(tensor_specs: Sequence[CacheTensorSpec], num_layers: int) -> int:
    """KV page bytes from a dynamic traversal of ``tensor_specs``.

    Explicitly excludes ``per_row_contiguous=True`` specs (DSA/V4 packed
    index, FP8 compressed cache, routed_experts): they never enter the
    block-sequential KV page region.
    """
    if num_layers <= 0:
        raise ValueError(f'num_layers must be positive, got {num_layers}.')
    per_layer = 0
    for spec in tensor_specs:
        if spec.per_row_contiguous:
            continue
        per_layer += spec.desc.aligned_size
    return per_layer * num_layers


def _state_spec_nbytes(spec: StateCacheSpec) -> int:
    """Raw byte size of one state spec, matching schema.py layer_ids
    convention.

    When ``layer_ids`` is provided, ``spec.shape`` is the per-layer payload shape
    and ``schema.build_state_cache_tensor_specs`` prepends ``len(layer_ids)``.
    """
    num_layers = len(spec.layer_ids) if spec.layer_ids is not None else 1
    return num_layers * prod(spec.shape) * spec.dtype.itemsize

def derive_state_families(
        state_specs: Sequence[StateCacheSpec],
        *,
        conv_kernel_size: int | None = None,
        expected_aux_offsets: Mapping[str, int] | None = None) -> tuple[StateFamilySpec, ...]:
    """Derive state families from named ``state_specs`` (DESIGN §3.1).

    Dynamic traversal only: no hardcoded model names. All ``family == 'aux'``
    specs are packed, in declaration order, into one merged slot whose
    sub-spec offsets are the cumulative raw byte sizes.
    """
    seen_names: set[str] = set()
    for spec in state_specs:
        if spec.name in seen_names:
            raise ValueError(f'Duplicate state cache spec name {spec.name!r}.')
        seen_names.add(spec.name)
        if spec.family not in ('conv', 'rec', 'aux'):
            raise ValueError(f'State cache spec {spec.name!r} declares family {spec.family!r}; '
                             "expected 'conv', 'rec' or 'aux'.")
        if spec.prefix_checkpoint != spec.store_cacheable:
            raise ValueError(f'State cache spec {spec.name!r} must keep '
                             'prefix_checkpoint == store_cacheable.')
        if spec.family in ('conv', 'rec'):
            if not spec.prefix_checkpoint:
                raise ValueError(f'Unit family spec {spec.name!r} ({spec.family}) '
                                 'requires prefix_checkpoint=True.')
        else:
            if spec.prefix_checkpoint:
                raise ValueError(f'Aux family spec {spec.name!r} requires prefix_checkpoint=False.')

    families_by_kind: dict[Literal['conv', 'rec', 'aux'], list[StateCacheSpec]] = {
        'conv': [],
        'rec': [],
        'aux': [],
    }
    for spec in state_specs:
        families_by_kind[spec.family].append(spec)  # type: ignore[union-attr]

    for kind in ('conv', 'rec'):
        specs = families_by_kind[kind]
        if len(specs) > 1:
            raise ValueError(f'Multiple {kind} state specs found '
                             f'({[spec.name for spec in specs]}): same-sigma specs '
                             'must not be merged into one family.')

    if conv_kernel_size is not None:
        for spec in families_by_kind['conv']:
            if spec.shape[-1] != conv_kernel_size - 1:
                raise ValueError(f'Conv state spec {spec.name!r} declares width '
                                 f'{spec.shape[-1]} but indexed convention requires '
                                 f'kernel-1={conv_kernel_size - 1}.')

    result: list[StateFamilySpec] = []
    for kind in ('conv', 'rec'):
        if not families_by_kind[kind]:
            continue
        spec = families_by_kind[kind][0]
        result.append(
            StateFamilySpec(pool_family=SPEC_FAMILY_TO_POOL_FAMILY[kind],
                            spec_family=kind,
                            sigma=_state_spec_nbytes(spec),
                            prefix_checkpoint=spec.prefix_checkpoint,
                            sub_specs=(StateSubSpecPlacement(name=spec.name,
                                                             shape=tuple(spec.shape),
                                                             dtype=spec.dtype,
                                                             offset_bytes=0,
                                                             nbytes=_state_spec_nbytes(spec),
                                                             layer_ids=(tuple(spec.layer_ids)
                                                                        if spec.layer_ids is not None else
                                                                        None)), )))

    aux_specs = families_by_kind['aux']
    if aux_specs:
        sub_specs: list[StateSubSpecPlacement] = []
        offset = 0
        for spec in aux_specs:
            nbytes = _state_spec_nbytes(spec)
            if nbytes % TMA_ALIGNMENT_BYTES != 0:
                raise ValueError(f'Aux spec {spec.name!r} occupies {nbytes} bytes; '
                                 f'not {TMA_ALIGNMENT_BYTES}B aligned.')
            if offset % TMA_ALIGNMENT_BYTES != 0:
                raise ValueError(f'Aux sub-spec offset {offset} is not {TMA_ALIGNMENT_BYTES}B aligned.')
            sub_specs.append(
                StateSubSpecPlacement(name=spec.name,
                                      shape=tuple(spec.shape),
                                      dtype=spec.dtype,
                                      offset_bytes=offset,
                                      nbytes=nbytes,
                                      layer_ids=(tuple(spec.layer_ids)
                                                 if spec.layer_ids is not None else None)))
            offset += nbytes
        for prev, sub in zip(sub_specs, sub_specs[1:]):
            if prev.offset_bytes + prev.nbytes > sub.offset_bytes:
                raise ValueError(f'Aux sub-specs overlap: {prev.name!r} '
                                 f'[{prev.offset_bytes}, {prev.offset_bytes + prev.nbytes}) and '
                                 f'{sub.name!r} at {sub.offset_bytes}.')
        if expected_aux_offsets is not None:
            actual = {sub.name: sub.offset_bytes for sub in sub_specs}
            if actual != dict(expected_aux_offsets):
                raise ValueError(f'Aux offsets mismatch: expected {dict(expected_aux_offsets)}, '
                                 f'got {actual}.')
        result.append(
            StateFamilySpec(pool_family=FAMILY_STATE_AUX,
                            spec_family='aux',
                            sigma=offset,
                            prefix_checkpoint=False,
                            sub_specs=tuple(sub_specs)))
    return tuple(result)


def compute_unified_block_bytes(page_bytes: int,
                                state_families: Sequence[StateFamilySpec],
                                *,
                                max_unified_block_bytes: int | None = None
                                ) -> tuple[int, int]:
    """Single sizing rule (DESIGN §3.1): B = ceil(sigma_max / page) * page.

    Returns ``(B, pages_per_block)``.
    """
    if page_bytes <= 0 or page_bytes % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(f'page_bytes must be a positive multiple of {TMA_ALIGNMENT_BYTES}, '
                         f'got {page_bytes}.')
    cap = max_unified_block_bytes or DEFAULT_MAX_UNIFIED_BLOCK_BYTES
    sigma_max = max([page_bytes, *(f.sigma for f in state_families)])
    pages_per_block = ceil(sigma_max / page_bytes)
    block_bytes = pages_per_block * page_bytes
    if block_bytes > cap:
        raise ValueError(f'Derived unified block size {block_bytes} bytes exceeds cap '
                         f'{cap} bytes; override CacheConfig.max_unified_block_bytes '
                         'for this model.')
    return (block_bytes, pages_per_block)


def build_off_mode_geometry(page_bytes: int, num_gpu_blocks: int) -> UnifiedPoolGeometry:
    """Off-mode pool config (DESIGN §3.1 off clause): B = page bytes, no zero
    block, no state families, no rounding; ``num_gpu_blocks`` semantics are
    byte-for-byte today's."""
    if page_bytes <= 0 or num_gpu_blocks < 0:
        raise ValueError(f'Invalid off-mode pool: page_bytes={page_bytes}, '
                         f'num_gpu_blocks={num_gpu_blocks}.')
    pool_bytes = num_gpu_blocks * page_bytes
    return UnifiedPoolGeometry(
        unified=False,
        page_bytes=page_bytes,
        block_bytes=page_bytes,
        pages_per_block=1,
        num_gpu_blocks=num_gpu_blocks,
        num_unified_blocks=num_gpu_blocks,
        kv_base_offset_bytes=0,
        pool_bytes=pool_bytes,
        families={
            FAMILY_KV_PAGE:
            UnitFamily(name=FAMILY_KV_PAGE, g=page_bytes, sigma=page_bytes,
                       num_units=pool_bytes // page_bytes, zero_id=0),
        },
        state_family_specs=(),
    )


def build_unified_pool_geometry(page_bytes: int,
                                state_families: Sequence[StateFamilySpec],
                                num_gpu_blocks: int,
                                *,
                                max_unified_block_bytes: int | None = None) -> UnifiedPoolGeometry:
    """Build the Scheme-A unified geometry and run every startup assertion."""
    block_bytes, pages_per_block = compute_unified_block_bytes(page_bytes,
                                                              state_families,
                                                              max_unified_block_bytes=max_unified_block_bytes)
    if num_gpu_blocks <= 0:
        raise ValueError(f'num_gpu_blocks must be positive, got {num_gpu_blocks}.')
    if num_gpu_blocks % pages_per_block != 0:
        raise ValueError(f'num_gpu_blocks ({num_gpu_blocks}) must be a multiple of '
                         f'pages_per_block ({pages_per_block}).')
    num_unified_blocks = 1 + num_gpu_blocks // pages_per_block
    pool_bytes = num_unified_blocks * block_bytes

    families: dict[str, UnitFamily] = {
        FAMILY_KV_PAGE:
        UnitFamily(name=FAMILY_KV_PAGE, g=block_bytes // pages_per_block, sigma=page_bytes,
                   num_units=0, zero_id=0),
    }
    for spec in state_families:
        family = UnitFamily(name=spec.pool_family, g=gcd(block_bytes, spec.sigma), sigma=spec.sigma,
                            num_units=0, zero_id=0)
        families[spec.pool_family] = family
    families = {
        name: UnitFamily(name=name, g=family.g, sigma=family.sigma,
                         num_units=pool_bytes // family.g, zero_id=family.zero_id)
        for name, family in families.items()
    }

    geom = UnifiedPoolGeometry(unified=True,
                               page_bytes=page_bytes,
                               block_bytes=block_bytes,
                               pages_per_block=pages_per_block,
                               num_gpu_blocks=num_gpu_blocks,
                               num_unified_blocks=num_unified_blocks,
                               kv_base_offset_bytes=block_bytes,
                               pool_bytes=pool_bytes,
                               families=families,
                               state_family_specs=tuple(state_families))
    validate_unified_pool_geometry(geom)
    return geom


def validate_unified_pool_geometry(geom: UnifiedPoolGeometry) -> None:
    """All startup assertions of DESIGN §3.1/§3.3/§3.5; explicit raises."""
    if not geom.unified:
        raise ValueError('validate_unified_pool_geometry expects a unified geometry.')
    if geom.num_gpu_blocks % geom.pages_per_block != 0:
        raise ValueError(f'num_gpu_blocks ({geom.num_gpu_blocks}) must be a multiple of '
                         f'pages_per_block ({geom.pages_per_block}).')
    min_blocks = 1 + len(geom.state_family_specs) + 1
    if geom.num_unified_blocks < min_blocks:
        raise ValueError(f'num_unified_blocks ({geom.num_unified_blocks}) below minimum '
                         f'{min_blocks} (1 zero block + {len(geom.state_family_specs)} state '
                         'families + 1 KV block).')
    if geom.kv_base_offset_bytes != geom.block_bytes:
        raise ValueError(f'kv_base_offset_bytes ({geom.kv_base_offset_bytes}) must equal the '
                         f'block size ({geom.block_bytes}) under Scheme A.')
    for name, family in geom.families.items():
        num_slots = geom.slots_per_block(name)
        if num_slots < 1:
            raise ValueError(f'Family {name!r}: block fits {num_slots} slots '
                             f'(sigma={family.sigma}, B={geom.block_bytes}).')
        if not num_slots * family.sigma <= geom.block_bytes < (num_slots + 1) * family.sigma:
            raise ValueError(f'Family {name!r} violates block containment: '
                             f'{num_slots}*{family.sigma} <= {geom.block_bytes} < '
                             f'{(num_slots + 1)}*{family.sigma}.')
        if family.g < TMA_ALIGNMENT_BYTES or family.g % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'Family {name!r}: g={family.g} must be a positive multiple of '
                             f'{TMA_ALIGNMENT_BYTES}.')
        if geom.block_bytes % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'Block bytes {geom.block_bytes} not {TMA_ALIGNMENT_BYTES}B aligned.')
        if family.sigma % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(f'Family {name!r}: sigma={family.sigma} not '
                             f'{TMA_ALIGNMENT_BYTES}B aligned.')
        if geom.pool_bytes // family.g > MAX_INT32_UNITS:
            raise ValueError(f'Family {name!r}: pool view length {geom.pool_bytes // family.g} '
                             f'exceeds int32 limit {MAX_INT32_UNITS}.')
        if family.zero_id != 0:
            raise ValueError(f'Family {name!r}: zero_id must be 0, got {family.zero_id}.')
        if geom.slot_unit_id(name, 1, 0) <= 0:
            raise ValueError(f'Family {name!r}: unit id of slot (1, 0) must be positive.')


def validate_state_capacity_for_pool(capacity: SSMStateCapacity, geom: UnifiedPoolGeometry) -> int:
    """Check the pool can back ``capacity``; returns translation table size.

    Table size is ``capacity.num_units`` rows (logical slot upper bound =
    request_slots + budgets); the aux column is sized ``capacity.request_slots``.
    State unit families draw from ``N_B - 2`` allocatable blocks (block 0 is
    the zero block, block 1 the permanently reserved dummy-KV block); they
    must fit at least one full bank.
    """
    allocatable_state_blocks = geom.num_unified_blocks - 2
    if allocatable_state_blocks < 1:
        raise ValueError(f'Unified pool has {geom.num_unified_blocks} blocks; '
                         'need at least 3 (zero block + dummy KV block + one state block).')
    total_blocks_needed = 0
    for spec in geom.state_family_specs:
        num_slots = geom.slots_per_block(spec.pool_family)
        if spec.spec_family == 'aux':
            total_blocks_needed += 1
            continue
        if capacity.bank_width < 1:
            raise ValueError(f'Stateful capacity needs bank_width >= 1, got {capacity.bank_width}.')
        blocks_needed = ceil(capacity.bank_width / num_slots)
        if allocatable_state_blocks < blocks_needed:
            raise ValueError(f'Family {spec.pool_family!r}: one bank of {capacity.bank_width} '
                             f'units needs {blocks_needed} blocks of {num_slots} slots, but only '
                             f'{allocatable_state_blocks} allocatable blocks exist.')
        total_blocks_needed += blocks_needed
    if total_blocks_needed > allocatable_state_blocks:
        raise ValueError(f'One full bank across all state families needs {total_blocks_needed} '
                         f'blocks, but only {allocatable_state_blocks} allocatable blocks exist.')
    return capacity.num_units
