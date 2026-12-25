# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP concept pooling and state publication."""
import os

import torch

from ..concept_state import ConceptState, ConceptStateImpl, ConceptStateMetadata

try:
    from ...kernels.ascend.triton_ops.ncp_concept_state import (
        fused_align_source,
        fused_pool_source,
        fused_update_carry,
        fused_update_latest,
    )

    _HAS_FUSED_CS = True
except Exception:  # pragma: no cover - non-ascend builds without triton
    _HAS_FUSED_CS = False

# Kill-switch for golden-gate attribution: ``NCP_CONCEPTSTATE_TRITON=0``
# routes pool/align back to the eager reference chain (default ON).
_FUSED_CS_ENABLED = os.environ.get('NCP_CONCEPTSTATE_TRITON', '1') == '1'


def _is_npu(x: torch.Tensor) -> bool:
    return x is not None and x.device.type == 'npu' and _HAS_FUSED_CS and _FUSED_CS_ENABLED


def _gather_rows(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    width = values.shape[-1]
    if values.shape[0] == 0:
        return values.new_zeros((indices.numel(), width))
    return values.index_select(0, indices.clamp_min(0))


def _pool_source(values, carry, rows, slots, width):
    count = rows.shape[0]
    if count == 0:
        return values.new_empty((0, width))
    # Row encoding: rows >= 0 index fresh source rows, grouped 4 per concept;
    # rows < 0 encode a carry position as -1 - carry_pos (carry holds the 3
    # tail streams of the previous concept chunk). Each concept pools the 4
    # selected streams with a plain mean (* 0.25).
    fresh_mask = rows >= 0
    fresh_indices = rows.clamp_min(0).reshape(-1)
    fresh = _gather_rows(values, fresh_indices).reshape(count, 4, width)
    carry_indices = (-rows - 1).clamp(0, 2).reshape(count, 4, 1).expand(count, 4, width)
    carry_rows = carry.index_select(0, slots)
    old = carry_rows.gather(1, carry_indices)
    selected = torch.where(fresh_mask.unsqueeze(-1), fresh.float(), old.float())
    return (selected.sum(dim=1) * 0.25).to(values.dtype)


def _update_carry(values, carry, carry_rows, carry_slots, width):
    if carry_rows.shape[0] == 0:
        return
    valid_slot = carry_slots != 0
    # Sync-free write shared by eager and graph capture: the former eager
    # path used `.any()` + boolean-mask indexing, i.e. up to three host syncs
    # per tail (~75 per decode step across pool+align). Writing every row via
    # tensor-index put instead; non-write rows and protected slot-0 rows write
    # their gathered originals back (no-op). Metadata guarantees non-zero slots
    # are unique per request, so duplicate/mixed-write slots cannot reorder.
    idx = carry_slots.clamp_min(0)
    for tail in range(carry_rows.shape[1]):
        index = carry_rows[:, tail]
        fresh = _gather_rows(values, index)
        old = carry[idx, tail]
        zero = torch.zeros_like(old)
        update = torch.where((index >= 0).unsqueeze(-1), fresh.to(old.dtype),
                             torch.where((index == -4).unsqueeze(-1), zero, old))
        write = (valid_slot & ((index >= 0) | (index == -4))).unsqueeze(-1)
        carry[idx, tail] = torch.where(write, update.to(carry.dtype), old)


def _align_source(values, latest, choices, width):
    count = choices.shape[0]
    if count == 0:
        return values.new_empty((0, width))
    fresh_mask = choices >= 0
    fresh = _gather_rows(values, choices)
    latest_indices = (-choices - 1).clamp_min(0)
    old = latest.index_select(0, latest_indices)
    out = torch.where(fresh_mask.unsqueeze(-1), fresh, old)
    return out.to(values.dtype)


def _update_latest(values, latest, last_rows, slots):
    if slots.numel() == 0:
        return
    # Sync-free write shared by eager and graph capture, mirroring
    # _update_carry: slot-0 rows write their originals back (no-op), so the
    # result matches the former masked eager path exactly.
    idx = slots.clamp_min(0)
    fresh = _gather_rows(values, last_rows)
    old = latest[idx]
    write = (slots != 0).unsqueeze(-1)
    latest[idx] = torch.where(write, fresh.to(latest.dtype), old)


class DefaultConceptStateImpl(ConceptStateImpl):
    def pool(self, hidden: torch.Tensor, sources: tuple[torch.Tensor, ...], state: ConceptState,
             metadata: ConceptStateMetadata) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        width = hidden.shape[-1]
        rows = metadata.pool_rows
        slots = metadata.pool_slots
        bank = state.encoder_bank_pool
        carries = (state.encoder_pool, *(bank.select(2, i) for i in range(len(sources))))
        inputs = (hidden, *sources)
        if _is_npu(hidden) and rows.shape[0] > 0:
            # Fused Triton path: one kernel per input for pool (fp32 sum*0.25,
            # bit-exact vs the eager chain) and one for the 4-tail carry
            # update, replacing ~7 + ~24 small aclnn kernels per input.
            outputs = tuple(
                fused_pool_source(value, carry, rows, slots)
                for value, carry in zip(inputs, carries))
            for value, carry in zip(inputs, carries):
                fused_update_carry(value, carry, metadata.carry_rows, metadata.carry_slots)
            return outputs[0], outputs[1:]
        # Read old carries before updating them in place.
        outputs = tuple(_pool_source(value, carry, rows, slots, width)
                        for value, carry in zip(inputs, carries))
        for value, carry in zip(inputs, carries):
            _update_carry(value, carry, metadata.carry_rows, metadata.carry_slots, width)
        return outputs[0], outputs[1:]

    def align(self, concepts: torch.Tensor, sources: tuple[torch.Tensor, ...], state: ConceptState,
              metadata: ConceptStateMetadata) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        width = concepts.shape[-1]
        bank = state.latest_predictor_bank
        latest = (state.latest_concept, *(bank.select(1, i) for i in range(len(sources))))
        inputs = (concepts, *sources)
        choices = metadata.aligned_rows
        if _is_npu(concepts) and choices.shape[0] > 0:
            outputs = tuple(fused_align_source(value, old, choices)
                            for value, old in zip(inputs, latest))
            for value, old in zip(inputs, latest):
                fused_update_latest(value, old, metadata.last_rows, metadata.latest_slots)
            return outputs[0], outputs[1:]
        outputs = tuple(_align_source(value, old, choices, width) for value, old in zip(inputs, latest))
        for value, old in zip(inputs, latest):
            _update_latest(value, old, metadata.last_rows, metadata.latest_slots)
        return outputs[0], outputs[1:]
