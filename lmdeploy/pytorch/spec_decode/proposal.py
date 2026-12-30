# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass, fields

import torch


@dataclass
class CandidateProposal:
    """Worker-owned compact q, with token/position identity for stale-row
    checks.

    Only PD exports copy the compact distribution to the scheduler. Row operations must match the draft IDs. Clones own
    storage rather than aliasing graph scratch.
    """
    candidate_ids: torch.Tensor
    candidate_probs: torch.Tensor
    selected_ids: torch.Tensor
    anchor_ids: torch.Tensor
    positions: torch.Tensor
    valid: torch.Tensor
    sequence_ids: torch.Tensor | None = None

    def clone(self):
        """Clone all present tensors so the proposal owns independent
        storage."""
        return type(self)(**{f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def select(self, indices):
        """Index every present field identically; basic indexing may retain
        storage views."""
        return type(self)(**{f.name: (getattr(self, f.name)[indices] if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def merge(self, other):
        """Concatenate proposal rows, requiring matching sequence-identity
        presence."""
        if (self.sequence_ids is None) != (other.sequence_ids is None):
            raise RuntimeError('Cannot merge DFlash2 proposal rows with missing sequence identity.')
        return type(self)(**{f.name: (torch.cat([getattr(self, f.name), getattr(other, f.name)])
                                     if getattr(self, f.name) is not None else None) for f in fields(self)})

    def validate(self, draft_ids, input_ids, positions, sequence_ids=None):
        """Validate all rows and their token, anchor and position identities.

        Sequence identities must also match when supplied. Tensor checks use asynchronous assertions without
        synchronizing device results to the host.
        """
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
        """Scatter compact q into a zero-filled (batch, steps, vocab_size)
        tensor.

        If out is supplied, clear and reuse its live slice, returning a view of that workspace; otherwise allocate a
        float32 tensor.
        """
        shape = (*self.candidate_ids.shape[:2], vocab_size)
        if out is None:
            out = torch.zeros(shape, dtype=torch.float32, device=self.candidate_probs.device)
        else:
            out = out[:shape[0], :shape[1], :shape[2]]
            out.zero_()
        return out.scatter_(-1, self.candidate_ids, self.candidate_probs)
