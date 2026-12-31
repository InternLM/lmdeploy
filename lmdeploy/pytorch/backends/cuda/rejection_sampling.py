# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.kernels.cuda.rejection_sampling import (
    greedy_rejection_sample,
    random_rejection_sample,
    sample_recovered_tokens,
)

from ..rejection_sampling import RejectionSamplingImpl


def _allocate_outputs(draft_token_ids: torch.LongTensor):
    batch_size, num_spec_tokens = draft_token_ids.shape
    output_token_ids = draft_token_ids.new_empty(
        (batch_size, num_spec_tokens + 1))
    num_rejected_tokens = draft_token_ids.new_empty(batch_size)
    last_token_ids = draft_token_ids.new_empty(batch_size)
    return output_token_ids, num_rejected_tokens, last_token_ids


class CudaRejectionSamplingImpl(RejectionSamplingImpl):
    """Triton rejection-sampling implementation for CUDA."""

    def forward_greedy(
        self,
        target_token_ids: torch.LongTensor,
        draft_token_ids: torch.LongTensor,
    ):
        output_token_ids, num_rejected_tokens, last_token_ids = (
            _allocate_outputs(draft_token_ids))
        greedy_rejection_sample(
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            target_token_ids[:, :-1],
            target_token_ids[:, -1],
            is_greedy=None,
        )
        return output_token_ids, num_rejected_tokens, last_token_ids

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
        if target_row_map is not None:
            assert target_row_map.shape == draft_token_ids.shape and target_row_map.dtype in (torch.int32, torch.int64)
            assert target_row_map.device == target_logits.device and target_logits.ndim == 2
        if target_probs_precomputed is not None:
            assert target_probs_precomputed.is_contiguous() and target_probs_precomputed.dtype == torch.float32
            assert target_probs_precomputed.shape == target_logits.shape
            assert target_probs_precomputed.device == target_logits.device
        assert draft_probs is None or draft_probs.is_contiguous()
        draft_token_ids = draft_token_ids.contiguous()
        if is_greedy is not None:
            is_greedy = is_greedy.contiguous()

        output_token_ids, num_rejected_tokens, last_token_ids = (
            _allocate_outputs(draft_token_ids))
        if is_greedy is not None:
            if greedy_target_token_ids is not None:
                target_token_ids = greedy_target_token_ids.contiguous()
            else:
                target_token_ids = target_logits.argmax(dim=-1)
                if target_row_map is not None:
                    target_token_ids = target_token_ids[target_row_map]
            greedy_rejection_sample(
                output_token_ids,
                num_rejected_tokens,
                last_token_ids,
                draft_token_ids,
                target_token_ids,
                bonus_token_ids,
                is_greedy,
            )

        target_probs = target_probs_precomputed
        if target_probs is None:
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
            target_row_map=target_row_map,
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
            target_row_map=target_row_map,
        )
        return output_token_ids, num_rejected_tokens, last_token_ids
