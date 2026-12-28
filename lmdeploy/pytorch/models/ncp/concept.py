# Copyright (c) OpenMMLab. All rights reserved.
"""Raw-logit prediction heads and codebook composition."""
import os
from dataclasses import dataclass

import torch

from lmdeploy.pytorch import envs as _envs

# Round2 qwen35_ncp_specific_cann_audit candidate (2026-12-22): replace the
# ``einsum('bshn,hnd->bshd')`` in :func:`predict_concept` with an explicit
# permute+bmm. torch.einsum lowers to a permute/copy + bmm chain that aclnn
# dispatches less efficiently; the explicit path is bit-exact (max_abs_diff
# 0.000e+00 at T=1/4/16 with real shapes [T,4096] heads, codebooks [32,128,128])
# and faster on NPU (full path, eager, warmup30+reps800: 84.1->50.8us at T=1,
# 97.0->53.1 at T=4, 85.7->58.2 at T=16). Called once per forward phase on
# every decode/prefill step. Set ``NCP_CONCEPT_BMM=0`` to restore the einsum
# path for golden-gate attribution.
_CONCEPT_BMM_ENABLED = _envs.ncp_concept_bmm


def predict_concept(hidden, heads, codebooks, project_heads):
    """Use raw head logits; MUDD route softmax is unrelated to codebooks."""
    if not len(hidden):
        return hidden
    logits = project_heads(hidden, heads.weight, heads.bias)
    if _CONCEPT_BMM_ENABLED and hidden.device.type == 'npu':
        num_books, book_size, width = codebooks.shape
        projected = logits.reshape(len(hidden), num_books, book_size).permute(1, 0, 2)
        return torch.bmm(projected, codebooks).permute(1, 0, 2).reshape(
            len(hidden), num_books * width)
    logits = logits.reshape(1, len(hidden), codebooks.shape[0], codebooks.shape[1])
    return torch.einsum('bshn,hnd->bshd', logits, codebooks).flatten(-2).squeeze(0)


@dataclass(frozen=True)
class ConceptCheckpoint:
    slot: int
    destination: int
    text_end: int
    count: int
    carry: int
    concept_row: int | None

    def save_pool(self, state, encoded, sources):
        dest = self.destination
        state.encoder_pool[dest].zero_()
        state.encoder_bank_pool[dest].zero_()
        new = min(self.count, self.carry)
        old = self.carry - new
        if old:
            state.encoder_pool[dest, :old].copy_(state.encoder_pool[self.slot, :old])
            state.encoder_bank_pool[dest, :old].copy_(state.encoder_bank_pool[self.slot, :old])
        if new:
            rows = slice(self.text_end - new, self.text_end)
            state.encoder_pool[dest, old:self.carry].copy_(encoded[rows])
            for i, source in enumerate(sources):
                state.encoder_bank_pool[dest, old:self.carry, i].copy_(source[rows])

    def save_latest(self, state, concepts, sources):
        dest = self.destination
        if self.concept_row is None:
            state.latest_concept[dest].copy_(state.latest_concept[self.slot])
            state.latest_predictor_bank[dest].copy_(state.latest_predictor_bank[self.slot])
        else:
            state.latest_concept[dest].copy_(concepts[self.concept_row])
            for i, source in enumerate(sources):
                state.latest_predictor_bank[dest, i].copy_(source[self.concept_row])
