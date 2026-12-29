# Copyright (c) OpenMMLab. All rights reserved.
"""MACA speculative decoding rejection sampling operator implementation."""

import torch

from ..default.rejection_sampling import DefaultRejectionSamplingImpl


def _allocate_outputs(draft_token_ids: torch.LongTensor):
    batch_size, num_spec_tokens = draft_token_ids.shape
    output_token_ids = draft_token_ids.new_empty((batch_size, num_spec_tokens + 1))
    num_rejected_tokens = draft_token_ids.new_empty(batch_size)
    last_token_ids = draft_token_ids.new_empty(batch_size)
    return output_token_ids, num_rejected_tokens, last_token_ids


class MacaRejectionSamplingImpl(DefaultRejectionSamplingImpl):
    """Triton rejection sampling on MACA with CPU fallback."""

    supports_target_row_map = False

    def forward_greedy(
        self,
        target_token_ids: torch.LongTensor,
        draft_token_ids: torch.LongTensor,
    ):
        if not draft_token_ids.is_cuda:
            return super().forward_greedy(target_token_ids, draft_token_ids)

        from lmdeploy.pytorch.kernels.maca.rejection_sampling import greedy_rejection_sample

        output_token_ids, num_rejected_tokens, last_token_ids = _allocate_outputs(draft_token_ids)
        greedy_rejection_sample(
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids.contiguous(),
            target_token_ids[:, :-1].contiguous(),
            target_token_ids[:, -1].contiguous(),
            is_greedy=None,
        )
        return output_token_ids, num_rejected_tokens, last_token_ids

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
        greedy_target_token_ids: torch.LongTensor | None = None,
    ):
        if not draft_token_ids.is_cuda:
            return super().forward(
                target_logits,
                draft_token_ids,
                bonus_token_ids,
                is_greedy=is_greedy,
                random_seeds=random_seeds,
                random_offsets=random_offsets,
                draft_probs=draft_probs,
                greedy_target_token_ids=greedy_target_token_ids,
            )

        from lmdeploy.pytorch.kernels.maca.rejection_sampling import (
            greedy_rejection_sample,
            random_rejection_sample,
            sample_recovered_tokens,
        )

        assert draft_probs is None or draft_probs.is_contiguous()
        draft_token_ids = draft_token_ids.contiguous()
        if is_greedy is not None:
            is_greedy = is_greedy.contiguous()

        output_token_ids, num_rejected_tokens, last_token_ids = _allocate_outputs(draft_token_ids)
        if is_greedy is not None:
            target_token_ids = (
                greedy_target_token_ids if greedy_target_token_ids is not None
                else target_logits.argmax(dim=-1)
            )
            greedy_rejection_sample(
                output_token_ids,
                num_rejected_tokens,
                last_token_ids,
                draft_token_ids,
                target_token_ids.contiguous(),
                bonus_token_ids.contiguous(),
                is_greedy,
            )

        target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
        random_rejection_sample(
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            draft_probs,
            target_probs,
            bonus_token_ids,
            random_seeds,
            random_offsets,
            is_greedy,
        )
        sample_recovered_tokens(
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            draft_probs,
            target_probs,
            random_seeds,
            random_offsets,
            is_greedy,
        )
        return output_token_ids, num_rejected_tokens, last_token_ids
