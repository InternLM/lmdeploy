# Copyright (c) OpenMMLab. All rights reserved.
"""Raw-logit prediction heads and codebook composition."""
from dataclasses import dataclass

import torch


def predict_concept(hidden, heads, codebooks, project_heads):
    """Use raw head logits; MUDD route softmax is unrelated to codebooks."""
    if not len(hidden):
        return hidden
    logits = project_heads(hidden, heads.weight, heads.bias)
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
