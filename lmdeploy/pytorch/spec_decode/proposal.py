# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass, fields

import torch


@dataclass
class CandidateProposal:
    """Worker-owned compact q, with token/position identity for stale-row
    checks.

    Never sent back to the CPU scheduler. Every row operation must match the operation on draft IDs. Clones own storage
    rather than aliasing graph scratch.
    """
    candidate_ids: torch.Tensor
    candidate_probs: torch.Tensor
    selected_ids: torch.Tensor
    anchor_ids: torch.Tensor
    positions: torch.Tensor
    valid: torch.Tensor
    sequence_ids: torch.Tensor | None = None

    def clone(self):
        return type(self)(**{f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def select(self, indices):
        return type(self)(**{f.name: (getattr(self, f.name)[indices] if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def merge(self, other):
        if (self.sequence_ids is None) != (other.sequence_ids is None):
            raise RuntimeError('Cannot merge DFlash2 proposal rows with missing sequence identity.')
        return type(self)(**{f.name: (torch.cat([getattr(self, f.name), getattr(other, f.name)])
                                     if getattr(self, f.name) is not None else None) for f in fields(self)})

    def validate(self, draft_ids, input_ids, positions, sequence_ids=None):
        if (self.sequence_ids is None) != (sequence_ids is None):
            raise RuntimeError('DFlash2 proposal is missing its sequence identity.')
        if sequence_ids is not None:
            torch._assert_async((self.sequence_ids == sequence_ids).all(),
                                'DFlash2 stale proposal sequence/generation.')
        torch._assert_async(self.valid.all(), 'DFlash2 invalid proposal row; regenerate before verification.')
        torch._assert_async((self.selected_ids == draft_ids).all(), 'DFlash2 stale proposal token IDs.')
        torch._assert_async((self.anchor_ids == input_ids[:, 0]).all(), 'DFlash2 stale proposal anchor.')
        torch._assert_async((self.positions == positions).all(), 'DFlash2 stale proposal position/generation.')

    def dense(self, vocab_size, out=None):
        shape = (*self.candidate_ids.shape[:2], vocab_size)
        if out is None:
            out = torch.zeros(shape, dtype=torch.float32, device=self.candidate_probs.device)
        else:
            out = out[:shape[0], :shape[1], :shape[2]]
            out.zero_()
        return out.scatter_(-1, self.candidate_ids, self.candidate_probs)
