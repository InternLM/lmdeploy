# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from .base import BuildSpec

PLACEHOLDER_TOKEN_ID = -1


class RejectionSamplingImpl(ABC):
    """Backend implementation of speculative rejection sampling."""

    @abstractmethod
    def forward_greedy(
        self,
        target_token_ids: torch.LongTensor,
        draft_token_ids: torch.LongTensor,
    ) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
        """Verify an all-greedy batch.

        ``target_token_ids`` contains one target token for every draft
        position followed by the bonus token, with shape
        ``[batch_size, num_spec_tokens + 1]``.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        target_logits: torch.Tensor,
        draft_token_ids: torch.LongTensor,
        bonus_token_ids: torch.LongTensor,
        *,
        is_greedy: torch.Tensor | None,
        random_seeds: torch.Tensor,
        random_offsets: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
        target_probs: torch.Tensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
        """Verify processed target logits against draft tokens.

        ``is_greedy`` is a per-request mask for a mixed batch and ``None``
        for an all-random batch. All-greedy batches use ``forward_greedy``.
        ``random_seeds`` and ``random_offsets`` have one entry per request;
        offsets identify the first draft's output position, excluding uncommitted drafts.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class RejectionSamplingBuildSpec(BuildSpec[RejectionSamplingImpl]):
    """Requirements for constructing speculative rejection sampling."""


def reference_rejection_noise(seeds: torch.Tensor, positions: torch.Tensor, spec: int, vocab: int):
    """CPU oracle for BI-MTP Philox4x32-10 v1; not a device sampling loop."""
    import math
    assert seeds.device.type == positions.device.type == 'cpu'

    def words(seed, position, domain, draw):
        mask = 0xffffffff
        c = [position & mask, (position >> 32) & mask, domain, draw]
        key = [seed & mask, 0]
        for _ in range(10):
            a, b = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
            c = [((b >> 32) ^ c[1] ^ key[0]) & mask, b & mask,
                 ((a >> 32) ^ c[3] ^ key[1]) & mask, a & mask]
            key = [(key[0] + 0x9E3779B9) & mask, (key[1] + 0xBB67AE85) & mask]
        return c

    uniform = torch.empty((seeds.numel(), spec), dtype=torch.float64)
    q = torch.empty((seeds.numel(), vocab), dtype=torch.float32)
    for row, (seed, position) in enumerate(zip(seeds.tolist(), positions.tolist())):
        for col in range(spec):
            a, b, _, _ = words(seed, position + col, 1, 0)
            uniform[row, col] = (((a >> 5) * 67108864 + (b >> 6)) + 1) / 9007199254740992
        for group in range((vocab + 3) // 4):
            for lane, word in enumerate(words(seed, position, 2, group)):
                col = group * 4 + lane
                if col < vocab:
                    q[row, col] = -math.log((word + .5) / 4294967296)
    return uniform, q.reciprocal()
