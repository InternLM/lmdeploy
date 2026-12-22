# Copyright (c) OpenMMLab. All rights reserved.
"""Host-side logical slot -> per-family physical id translation.

One table per compact state owner. Rows are the logical slot upper bound
(0..num_slots-1); row 0 is the zero-state slot and stays identity. Identity
by default, so unbound tables reproduce today's packed-row ids exactly.
"""
from collections.abc import Mapping, Sequence

import numpy as np
import torch


class StateTranslationTable:
    """Host table mapping a logical slot id to per-family physical ids.

    ``translate``/``translate_tensor`` preserve negative protocol markers
    verbatim (``-1`` stays ``-1``) and route ``0`` through row 0 of the table
    (``0 -> 0``).
    """

    def __init__(self, num_slots: int, families: Sequence[str]):
        if num_slots < 1:
            raise ValueError('A translation table needs at least the zero-state row.')
        self.num_slots = num_slots
        self._families = tuple(families)
        if not self._families:
            raise ValueError('A translation table needs at least one family.')
        # Identity by default: physical(f, slot) == slot.
        self._table = {family: np.arange(num_slots, dtype=np.int64) for family in self._families}
        # Slots whose rows deviate from identity; empty => pure identity.
        self._non_identity_rows: set[int] = set()

    @property
    def families(self) -> tuple[str, ...]:
        return self._families

    def bind(self, slot: int, physical: Mapping[str, int] | Sequence[int]) -> None:
        """Pin one logical slot to per-family physical ids."""
        if not 0 <= slot < self.num_slots:
            raise ValueError(f'Translation slot {slot} is outside the table range 0..{self.num_slots - 1}.')
        if isinstance(physical, Mapping):
            missing = set(self._families) - set(physical)
            if missing:
                raise ValueError(f'Translation slot {slot} is missing families {sorted(missing)}.')
            values = {family: int(physical[family]) for family in self._families}
        else:
            values_list = [int(value) for value in physical]
            if len(values_list) != len(self._families):
                raise ValueError('Translation values must cover every declared family exactly once.')
            values = dict(zip(self._families, values_list))
        for family, value in values.items():
            if value < 0:
                raise ValueError(f'Translation physical ids must be non-negative; got {value} for {family!r}.')
            if slot == 0 and value != 0:
                raise ValueError('Translation row 0 must stay the zero-state slot.')
        for family, value in values.items():
            self._table[family][slot] = value
        if any(value != slot for value in values.values()):
            self._non_identity_rows.add(slot)
        else:
            self._non_identity_rows.discard(slot)

    def release(self, slot: int) -> None:
        """Restore the identity row; stale lookups never alias a live id."""
        if not 0 <= slot < self.num_slots:
            raise ValueError(f'Translation slot {slot} is outside the table range 0..{self.num_slots - 1}.')
        for family in self._families:
            self._table[family][slot] = slot
        self._non_identity_rows.discard(slot)

    @property
    def identity(self) -> bool:
        """True while every family maps slot -> slot (nothing bound)."""
        return not self._non_identity_rows

    def physical(self, slot: int) -> dict[str, int]:
        """Per-family physical ids of one logical slot."""
        if not 0 <= slot < self.num_slots:
            raise ValueError(f'Translation slot {slot} is outside the table range 0..{self.num_slots - 1}.')
        return {family: int(table[slot]) for family, table in self._table.items()}

    def translate(self, family: str, ids) -> np.ndarray:
        """Gather physical ids for one family; negatives stay verbatim."""
        if family not in self._families:
            raise ValueError(f'Unknown translation family {family!r}; expected one of {self._families}.')
        arr = np.asarray(ids, dtype=np.int64)
        safe = np.where(arr < 0, 0, arr)
        out = np.where(arr < 0, arr, self._table[family][safe]).astype(np.int64, copy=False)
        return out
    def translate_tensor(self, family: str, tensor: torch.Tensor) -> torch.Tensor:
        """CPU int tensor in, translated same-dtype/same-shape tensor out."""
        if tensor.device.type != 'cpu' or tensor.dtype not in (torch.int8, torch.int16, torch.int32,
                                                               torch.int64, torch.uint8, torch.bool):
            raise ValueError('Translation tensors must be CPU integer tensors.')
        if self.identity:
            # Identity mapping: callers treat the result as a fresh tensor and
            # never mutate it in place (verified across translate_tensor
            # call sites), so the input tensor can be handed back directly.
            return tensor
        translated = self.translate(family, tensor.numpy())
        return torch.from_numpy(translated.copy()).to(tensor.dtype).reshape(tensor.shape)

    def check_invariants(self) -> None:
        """Zero row stays identity; physical ids stay injective within each
        family."""
        for family in self._families:
            table = self._table[family]
            if int(table[0]) != 0:
                raise ValueError('Translation row 0 must stay the zero-state slot.')
            seen: dict[int, int] = {}
            for slot in range(self.num_slots):
                physical = int(table[slot])
                if physical in seen:
                    raise ValueError(
                        f'Physical id {physical} in {family!r} is bound twice (slots {seen[physical]} and {slot}).')
                seen[physical] = slot
