# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace

import torch
from torch import LongTensor, Tensor, nn
from torch.profiler import record_function

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.rejection_sampling import RejectionSamplingBuildSpec
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs


class RejectionSampler(nn.Module):
    """Apply speculative rejection through the selected device backend."""

    def __init__(self, backend_type: str | None = None):
        super().__init__()
        backend = get_backend(backend_type)
        self._impl = backend.build_op(RejectionSamplingBuildSpec())

    @staticmethod
    def _anchors(drafts, bonus):
        """Emit one direct target draw and mark every draft unverified."""
        batch, width = drafts.shape
        output = drafts.new_full((batch, width + 1), -1)
        output[:, 0] = bonus
        return output, drafts.new_full((batch,), width), bonus.to(drafts.dtype)

    @record_function('rejection_sample')
    def forward(
        self,
        target_logits: Tensor,
        draft_token_ids: LongTensor,
        expanded_sampling_inputs: SamplingInputs,
        draft_probs: Tensor | None = None,
        *,
        layout=None,
        request_inputs: SamplingInputs | None = None,
    ):
        """Route processed draft-plus-bonus logits through verification."""
        if layout is not None:
            return self._forward_packed(target_logits, draft_token_ids, expanded_sampling_inputs, draft_probs,
                                        layout, request_inputs)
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

        from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
        if is_batch_invariant_policy_enabled():
            from lmdeploy.pytorch.engine.logits_process import _multinomial_sampling
            probs, indices = FusedLogitsProcessor(expanded_sampling_inputs).get_probs(target_logits.flatten(0, 1))
            bonus_inputs = expanded_sampling_inputs.select_sampling_rows(slice(num_tokens - 1, None, num_tokens))
            bonus_rows = slice(num_tokens - 1, None, num_tokens)
            bonus_ids = _multinomial_sampling(probs[bonus_rows].contiguous(), bonus_inputs.random_seeds,
                                              bonus_inputs.random_offsets, indices[bonus_rows].contiguous())
            is_greedy = None
            if bonus_inputs.has_greedy and bonus_inputs.top_k is not None:
                is_greedy = bonus_inputs.top_k == 1
                bonus_ids = torch.where(is_greedy, target_logits[:, -1].argmax(-1), bonus_ids)
            if probs.is_cuda:
                from lmdeploy.pytorch.kernels.cuda.rejection_sampling import scatter_draft_probs
                draft_target_probs = scatter_draft_probs(probs, indices, num_tokens)
            else:
                vocab_probs = torch.zeros_like(probs).scatter_(1, indices, probs)
                draft_target_probs = vocab_probs.view_as(target_logits)[:, :-1].contiguous()
            return self._impl.forward(
                target_logits[:, :-1], draft_token_ids, bonus_ids,
                is_greedy=is_greedy, draft_probs=draft_probs,
                target_probs=draft_target_probs,
                random_seeds=expanded_sampling_inputs.random_seeds.view(batch_size, num_tokens)[:, 0].contiguous(),
                random_offsets=expanded_sampling_inputs.random_offsets.view(batch_size, num_tokens)[:, 0].contiguous())

        bonus_sampling_inputs = expanded_sampling_inputs.select_sampling_rows(
            slice(num_tokens - 1, None, num_tokens))
        target_draft_logits, bonus_token_ids = FusedLogitsProcessor(
            expanded_sampling_inputs).filter_spec_logits(target_logits, bonus_sampling_inputs)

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

        return self._impl.forward(
            target_draft_logits.contiguous(),
            draft_token_ids,
            bonus_token_ids,
            is_greedy=is_greedy,
            random_seeds=expanded_sampling_inputs.random_seeds[::num_tokens],
            random_offsets=expanded_sampling_inputs.random_offsets[::num_tokens],
            draft_probs=draft_probs,
        )

    def _forward_packed(self, logits, draft_ids, sampling_inputs, draft_probs, layout, request_inputs):
        """Process only live logits until the rejection backend needs a dense
        buffer."""
        batch, num_drafts = draft_ids.shape
        assert layout.restore.shape == (batch, num_drafts + 1)
        assert logits.ndim == 2 and logits.size(0) == layout.rows.numel()
        if sampling_inputs.max_top_k == 1:
            target = logits.argmax(dim=-1)
            if layout.anchors_only:
                return self._anchors(draft_ids, target)
            # Force a mismatch at the first unverified column so its
            # target prediction becomes the bonus, including for V=0.
            steps = torch.arange(num_drafts, device=target.device)
            valid_drafts = draft_ids.masked_fill(steps >= layout.verified[:, None], -1)
            return self._impl.forward_greedy(target[layout.restore], valid_drafts)

        assert request_inputs is not None and request_inputs.batch_size == batch
        assert logits.size(0) == sampling_inputs.batch_size
        if draft_probs is not None:
            assert draft_probs.shape == (batch, num_drafts, logits.size(-1))

        if layout.anchors_only:
            # All V=0. Draw from each target row at the unmodified request offset.
            return self._anchors(draft_ids, FusedLogitsProcessor(request_inputs).sampling(logits))

        # The final real query supplies the independent bonus at offset V.
        offsets = request_inputs.random_offsets
        bonus_inputs = replace(request_inputs, random_offsets=offsets + layout.verified)
        bonus_logits = logits.index_select(0, layout.offsets[1:] - 1)
        bonus = FusedLogitsProcessor(bonus_inputs).sampling(bonus_logits)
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
