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
        prefiltered: bool = False,
        prefiltered_sorted: tuple[Tensor, Tensor] | None = None,
        greedy_token_ids: Tensor | None = None,
    ):
        """Route processed draft-plus-bonus logits through verification.

        When ``prefiltered`` is True, ``target_logits`` already holds the exact
        FP32-filtered distribution for random rows (with greedy rows preserved
        unmodified), so nucleus/top-k filtering is not repeated. When
        ``prefiltered_sorted`` is provided, bonus sampling reuses that sorted
        descending CDF order without sorting a second time.
        """
        if layout is not None:
            from lmdeploy.pytorch.spec_decode.packed_verification import VerificationLayout as PackedVerificationLayout
            if isinstance(layout, PackedVerificationLayout):
                return self._forward_packed(
                    target_logits,
                    draft_token_ids,
                    expanded_sampling_inputs,
                    draft_probs,
                    layout,
                    request_inputs,
                    prefiltered=prefiltered,
                    prefiltered_sorted=prefiltered_sorted,
                    greedy_token_ids=greedy_token_ids,
                )
            from lmdeploy.pytorch.models.deepseek_v41.dspark_av import packed_rejection_sample
            return packed_rejection_sample(
                self._impl,
                target_logits,
                draft_token_ids,
                expanded_sampling_inputs,
                draft_probs,
                layout,
                request_inputs,
                prefiltered=prefiltered,
                prefiltered_sorted=prefiltered_sorted,
                greedy_token_ids=greedy_token_ids,
            )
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
            target_token_ids = (greedy_token_ids if greedy_token_ids is not None
                                else target_logits.argmax(dim=-1))
            return self._impl.forward_greedy(target_token_ids, draft_token_ids)

        bonus_sampling_inputs = expanded_sampling_inputs.select_sampling_rows(
            slice(num_tokens - 1, None, num_tokens))
        if prefiltered:
            target_draft_logits = target_logits[:, :-1]
            bonus_sorted = None
            if prefiltered_sorted is not None:
                bonus_sorted = (
                    prefiltered_sorted[0][num_tokens - 1::num_tokens],
                    prefiltered_sorted[1][num_tokens - 1::num_tokens],
                )
            bonus_token_ids = FusedLogitsProcessor(bonus_sampling_inputs).sampling(
                target_logits[:, -1], prefiltered=True, prefiltered_sorted=bonus_sorted)
        else:
            target_draft_logits, bonus_token_ids = FusedLogitsProcessor(
                expanded_sampling_inputs).filter_spec_logits(target_logits, bonus_sampling_inputs)

        is_greedy = None
        if bonus_sampling_inputs.has_greedy:
            assert bonus_sampling_inputs.top_k is not None
            is_greedy = bonus_sampling_inputs.top_k == 1

        extra_kwargs = {}
        if is_greedy is not None:
            assert is_greedy.shape == (batch_size, ), (
                'rejection sampling requires one greedy-policy value per request')
            if greedy_token_ids is not None:
                bonus_token_ids = torch.where(is_greedy, greedy_token_ids[:, -1], bonus_token_ids)
                extra_kwargs['greedy_target_token_ids'] = greedy_token_ids[:, :-1]
            if not prefiltered:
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
            **extra_kwargs,
        )

    def _forward_packed(
        self,
        logits,
        draft_ids,
        sampling_inputs,
        draft_probs,
        layout,
        request_inputs,
        *,
        prefiltered: bool = False,
        prefiltered_sorted: tuple[Tensor, Tensor] | None = None,
        greedy_token_ids: Tensor | None = None,
    ):
        """Process only live logits until the rejection backend needs a dense
        buffer."""
        batch, num_drafts = draft_ids.shape
        assert layout.restore.shape == (batch, num_drafts + 1)
        assert logits.ndim == 2 and logits.size(0) == layout.rows.numel()
        if sampling_inputs.max_top_k == 1:
            target = greedy_token_ids if greedy_token_ids is not None else logits.argmax(dim=-1)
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
            sampler = FusedLogitsProcessor(request_inputs)
            bonus = (sampler.sampling(logits, prefiltered=True, prefiltered_sorted=prefiltered_sorted)
                     if prefiltered else sampler.sampling(logits))
            if request_inputs.has_greedy and greedy_token_ids is not None:
                bonus = torch.where(request_inputs.top_k == 1, greedy_token_ids, bonus)
            return self._anchors(draft_ids, bonus)

        # The final real query supplies the independent bonus at offset V.
        offsets = request_inputs.random_offsets
        bonus_inputs = replace(request_inputs, random_offsets=offsets + layout.verified)
        bonus_rows = layout.offsets[1:] - 1
        bonus_logits = logits.index_select(0, bonus_rows)
        bonus_sampler = FusedLogitsProcessor(bonus_inputs)
        if prefiltered:
            bonus_sorted = None
            if prefiltered_sorted is not None:
                bonus_sorted = (
                    prefiltered_sorted[0].index_select(0, bonus_rows),
                    prefiltered_sorted[1].index_select(0, bonus_rows),
                )
            bonus = bonus_sampler.sampling(bonus_logits, prefiltered=True, prefiltered_sorted=bonus_sorted)
        else:
            bonus = bonus_sampler.sampling(bonus_logits)
        filtered = logits if prefiltered else FusedLogitsProcessor(sampling_inputs).filter_logits(logits)

        is_greedy = None
        extra_kwargs = {}
        indices = layout.restore[:, :-1].flatten()
        if request_inputs.has_greedy:
            assert request_inputs.top_k is not None
            is_greedy = request_inputs.top_k == 1
            if greedy_token_ids is not None:
                bonus = torch.where(is_greedy, greedy_token_ids.index_select(0, bonus_rows), bonus)
                extra_kwargs['greedy_target_token_ids'] = greedy_token_ids.index_select(0, indices).view(
                    batch, num_drafts
                )
            if not prefiltered:
                # Keep argmax tie-breaking for greedy rows in a mixed batch.
                filtered = logits.where(sampling_inputs.top_k[:, None] == 1, filtered)

        draft_logits = filtered.index_select(0, indices).view(batch, num_drafts, -1)
        result = self._impl.forward(
            draft_logits,
            draft_ids,
            bonus,
            is_greedy=is_greedy,
            random_seeds=request_inputs.random_seeds,
            random_offsets=offsets,
            draft_probs=draft_probs,
            **extra_kwargs,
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
