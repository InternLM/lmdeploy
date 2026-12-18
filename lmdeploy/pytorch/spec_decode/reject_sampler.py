# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace

import torch
from torch import LongTensor, Tensor, nn
from torch.profiler import record_function

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.rejection_sampling import RejectionSamplingBuildSpec
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.nn.multinomial_sampling import multinomial_sampling


class RejectionSampler(nn.Module):
    """Apply speculative rejection through the selected device backend."""

    def __init__(self, backend_type: str | None = None):
        super().__init__()
        backend = get_backend(backend_type)
        self._impl = backend.build_op(RejectionSamplingBuildSpec())

    @staticmethod
    def _sample_bonus(logits, inputs, block_sort=False):
        # Sort probability blocks rather than the entire vocabulary. The
        # existing sampler scans blocks, so putting large masses first keeps
        # its early exit effective without changing the categorical law.
        unrestricted = (inputs.max_top_k <= 0 and inputs.top_k is None
                        and inputs.top_p is None and inputs.min_p is None and not inputs.has_greedy)
        if block_sort and unrestricted:
            batch, vocab = logits.shape
            width = 1024
            probs = logits.softmax(1, dtype=torch.float32)
            padding = (-vocab) % width
            if padding:
                probs = torch.nn.functional.pad(probs, (0, padding))
            probs = probs.view(batch, -1, width)
            order = probs.sum(-1).argsort(dim=-1, descending=True, stable=True)
            probs = probs.gather(1, order[:, :, None].expand(-1, -1, width)).flatten(1)
            indices = (order[:, :, None] * width + torch.arange(width, device=logits.device)).flatten(1)
            return multinomial_sampling(probs, inputs.random_seeds, inputs.random_offsets, indices)
        return FusedLogitsProcessor(inputs).sampling(logits)

    @record_function('rejection_sample')
    def forward(
        self,
        target_logits: Tensor,
        draft_token_ids: LongTensor,
        expanded_sampling_inputs: SamplingInputs,
        draft_probs: Tensor | None = None,
        layout=None,
        sort_bonus_blocks: bool = False,
    ):
        """Route processed draft-plus-bonus logits through verification."""
        if layout is not None and expanded_sampling_inputs.max_top_k == 1:
            target = target_logits.argmax(dim=-1)
            if target.ndim == 1:
                target = target[layout.restore]
            # Force a mismatch at the first unverified column so the target
            # prediction there becomes the bonus, including for V=0.
            steps = torch.arange(draft_token_ids.size(1), device=target.device)
            valid_drafts = draft_token_ids.masked_fill(steps >= layout.verified[:, None], -1)
            return self._impl.forward_greedy(target, valid_drafts)
        assert target_logits.ndim == 3
        assert draft_token_ids.ndim == 2
        batch_size, num_tokens = target_logits.shape[:2]
        assert target_logits.shape[:2] == (
            draft_token_ids.size(0), draft_token_ids.size(1) + 1), (
                'target logits must contain each draft position plus one bonus')
        assert expanded_sampling_inputs.batch_size == batch_size * num_tokens, (
            'rejection sampling requires one sampling policy per target token')
        if draft_probs is not None:
            assert draft_probs.shape == (
                batch_size, num_tokens - 1, target_logits.size(-1)), (
                    'draft probabilities must match the draft-position logits')

        if expanded_sampling_inputs.max_top_k == 1:
            target_token_ids = target_logits.argmax(dim=-1)
            return self._impl.forward_greedy(target_token_ids, draft_token_ids)

        bonus_sampling_inputs = expanded_sampling_inputs.select_sampling_rows(
            slice(num_tokens - 1, None, num_tokens))
        bonus_logits = target_logits[:, -1]
        if layout is not None:
            # Use the RNG position and target distribution at V. A suffix
            # rejected by AV is never a p-q recovery event.
            bonus_logits = target_logits[torch.arange(batch_size, device=target_logits.device), layout.verified]
            offsets = expanded_sampling_inputs.random_offsets[::num_tokens]
            bonus_sampling_inputs.random_offsets = offsets + layout.verified
        bonus_token_ids = self._sample_bonus(bonus_logits, bonus_sampling_inputs, sort_bonus_blocks)
        # Bonus sampling above consumes the original logits and applies its
        # policy once. Verification must use that same filtered target p, not
        # softmax over the unfiltered vocabulary. Filter expanded rows together
        # to preserve their policy alignment; discard the filtered bonus row.
        filtered_logits = FusedLogitsProcessor(expanded_sampling_inputs).filter_logits(
            target_logits.flatten(0, 1)).view_as(target_logits)
        target_draft_logits = filtered_logits[:, :-1]

        is_greedy = None
        if bonus_sampling_inputs.has_greedy:
            assert bonus_sampling_inputs.top_k is not None
            is_greedy = bonus_sampling_inputs.top_k == 1

        if is_greedy is not None:
            assert is_greedy.shape == (batch_size, ), (
                'rejection sampling requires one greedy-policy value per request')
            # topk/sort can order tied maxima differently from argmax. Preserve
            # the original verification logits for greedy rows in mixed batches,
            # just as the all-greedy fast path does; only random rows need filters.
            target_draft_logits = target_logits[:, :-1].where(
                is_greedy[:, None, None], target_draft_logits)

        result = self._impl.forward(
            target_draft_logits.contiguous(),
            draft_token_ids,
            bonus_token_ids,
            is_greedy=is_greedy,
            random_seeds=expanded_sampling_inputs.random_seeds[::num_tokens],
            random_offsets=expanded_sampling_inputs.random_offsets[::num_tokens],
            draft_probs=draft_probs,
        )
        if layout is None:
            return result
        return self._truncate(result, layout.verified, bonus_token_ids)

    @record_function('rejection_sample_packed')
    def forward_packed(self, logits, draft_ids, sampling_inputs, draft_probs=None, *, layout, request_inputs,
                       sort_bonus_blocks: bool = False):
        """Process only live logits until the rejection backend needs a dense
        buffer."""
        batch, num_drafts = draft_ids.shape
        assert request_inputs.batch_size == batch and layout.restore.shape == (batch, num_drafts + 1)
        assert logits.ndim == 2 and logits.size(0) == layout.rows.numel() == sampling_inputs.batch_size
        if draft_probs is not None:
            assert draft_probs.shape == (batch, num_drafts, logits.size(-1))

        # The final real query supplies the independent bonus at offset V.
        offsets = request_inputs.random_offsets
        bonus_inputs = replace(request_inputs, random_offsets=offsets + layout.verified)
        bonus_logits = logits.index_select(0, layout.offsets[1:] - 1)
        bonus = self._sample_bonus(bonus_logits, bonus_inputs, sort_bonus_blocks)
        filtered = FusedLogitsProcessor(sampling_inputs).filter_logits(logits)

        is_greedy = None
        if request_inputs.has_greedy:
            assert request_inputs.top_k is not None
            is_greedy = request_inputs.top_k == 1
            # Keep argmax tie-breaking for greedy rows in a mixed batch.
            filtered = logits.where(sampling_inputs.top_k[:, None] == 1, filtered)

        indices = layout.restore[:, :-1].flatten()
        draft_logits = filtered.index_select(0, indices).view(batch, num_drafts, -1)
        result = self._impl.forward(
            draft_logits,
            draft_ids,
            bonus,
            is_greedy=is_greedy,
            random_seeds=request_inputs.random_seeds,
            random_offsets=offsets,
            draft_probs=draft_probs,
        )
        return self._truncate(result, layout.verified, bonus)

    @staticmethod
    def _truncate(result, verified, bonus):
        """Keep an earlier real rejection, or commit exactly V drafts and a
        fresh bonus."""
        output, rejected, last = result
        accepted = output.size(1) - 1 - rejected
        use_bonus = accepted >= verified
        last = torch.where(use_bonus, bonus, last)
        accepted = torch.minimum(accepted, verified)
        positions = torch.arange(output.size(1), device=output.device)
        output.masked_fill_(positions > accepted[:, None], -1)
        output.scatter_(1, accepted[:, None], last[:, None])
        return output, output.size(1) - 1 - accepted, last
