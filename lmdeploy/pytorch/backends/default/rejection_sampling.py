# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.kernels.default.random import rejection_uniform

from ..rejection_sampling import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSamplingImpl,
)


def _format_rejection_outputs(
    selected_token_ids: torch.LongTensor,
    accepted: torch.Tensor,
    bonus_token_ids: torch.LongTensor,
):
    """Keep the accepted prefix, first replacement, and optional bonus."""
    batch_size, num_spec_tokens = selected_token_ids.shape
    prefix_before = torch.ones_like(accepted, dtype=torch.bool)
    if num_spec_tokens > 1:
        prefix_before[:, 1:] = accepted[:, :-1].to(torch.int32).cumprod(dim=1).bool()

    placeholder = selected_token_ids.new_full((), PLACEHOLDER_TOKEN_ID)
    output_token_ids = selected_token_ids.new_full(
        (batch_size, num_spec_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
    )
    output_token_ids[:, :-1] = torch.where(
        prefix_before,
        selected_token_ids,
        placeholder,
    )
    all_accepted = accepted.all(dim=1)
    output_token_ids[:, -1] = torch.where(
        all_accepted,
        bonus_token_ids,
        placeholder,
    )

    num_accepted = prefix_before.sum(dim=1) + all_accepted
    num_rejected_tokens = num_spec_tokens + 1 - num_accepted
    last_indices = num_accepted - 1
    last_token_ids = output_token_ids.gather(1, last_indices[:, None]).flatten()
    return output_token_ids, num_rejected_tokens, last_token_ids


def torch_greedy_rejection_sample(
    target_token_ids: torch.LongTensor,
    draft_token_ids: torch.LongTensor,
):
    """Portable all-greedy longest-prefix verification."""
    target_draft_token_ids = target_token_ids[:, :-1]
    bonus_token_ids = target_token_ids[:, -1]
    accepted = draft_token_ids == target_draft_token_ids
    return _format_rejection_outputs(
        target_draft_token_ids,
        accepted,
        bonus_token_ids,
    )


class DefaultRejectionSamplingImpl(RejectionSamplingImpl):
    """Portable Torch rejection-sampling implementation."""

    def forward_greedy(
        self,
        target_token_ids: torch.LongTensor,
        draft_token_ids: torch.LongTensor,
    ):
        return torch_greedy_rejection_sample(target_token_ids, draft_token_ids)

    supports_target_row_map = True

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
        target_probs_precomputed: torch.Tensor | None = None,
        target_row_map: torch.Tensor | None = None,
        greedy_target_token_ids: torch.LongTensor | None = None,
    ):
        target_token_ids = None
        greedy_accepted = None
        if is_greedy is not None:
            if greedy_target_token_ids is not None:
                target_token_ids = greedy_target_token_ids
            else:
                target_token_ids = target_logits.argmax(dim=-1)
                if target_row_map is not None:
                    target_token_ids = target_token_ids[target_row_map]
            greedy_accepted = draft_token_ids == target_token_ids

        batch_size, num_spec_tokens = draft_token_ids.shape
        vocab_size = target_logits.shape[-1]
        target_probs = target_probs_precomputed
        if target_probs is None:
            target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
        positions = random_offsets[:, None] + torch.arange(num_spec_tokens, device=target_logits.device)
        uniform_probs = rejection_uniform(random_seeds[:, None], positions, torch.zeros_like(positions), 1)

        draft_indices = draft_token_ids.unsqueeze(-1)
        if target_row_map is None:
            target_draft_probs = target_probs.gather(-1, draft_indices).squeeze(-1)
        else:
            target_draft_probs = target_probs[target_row_map, draft_token_ids]
        if draft_probs is None:
            random_accepted = target_draft_probs >= uniform_probs
        else:
            draft_token_probs = draft_probs.gather(-1, draft_indices).squeeze(-1)
            random_accepted = (
                (draft_token_probs > 0)
                & (target_draft_probs / draft_token_probs >= uniform_probs)
            )

        # Only the first rejection can contribute a recovered token.
        rejected_pos = (~random_accepted).int().argmax(dim=-1)
        rows = torch.arange(batch_size, device=target_logits.device)
        target = (target_probs[rows, rejected_pos] if target_row_map is None
                  else target_probs[target_row_map[rows, rejected_pos]])
        if draft_probs is None:
            residual = target.scatter(1, draft_token_ids[rows, rejected_pos, None], 0.0)
        else:
            residual = (target - draft_probs[rows, rejected_pos]).clamp_min_(0)
        recovered_probs = torch.where(residual.amax(dim=1, keepdim=True) > 0, residual, target)
        uniform = rejection_uniform(random_seeds[:, None], (random_offsets + rejected_pos)[:, None],
                                    torch.arange(vocab_size, device=target_logits.device), 2, dtype=torch.float32)
        recovered_scores = recovered_probs * (-torch.log1p(-uniform)).reciprocal()
        recovered_token_ids = recovered_scores.argmax(dim=-1, keepdim=True)
        random_token_ids = torch.where(
            random_accepted,
            draft_token_ids,
            recovered_token_ids,
        )
        if is_greedy is None:
            selected_token_ids = random_token_ids
            accepted = random_accepted
        else:
            greedy_rows = is_greedy[:, None]
            selected_token_ids = torch.where(
                greedy_rows,
                target_token_ids,
                random_token_ids,
            )
            accepted = torch.where(
                greedy_rows,
                greedy_accepted,
                random_accepted,
            )

        return _format_rejection_outputs(
            selected_token_ids,
            accepted,
            bonus_token_ids,
        )
