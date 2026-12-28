# Copyright (c) OpenMMLab. All rights reserved.
# StepInputs lifecycle in _async_step:
#
# Prefill path:
#   1. reindex(delta)              — shrink batch (finished seqs removed)
#   2. model forward
#   3. merge_prefill(output)       — add prefill result into decode state
#
# Decode path:
#   1. reindex(delta)              — shrink batch
#   2. model forward
#   3. step_decode(output)         — advance to next decode step

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.profiler import record_function

from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta, _compact_history
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria, effective_accepted_lengths
from ..base.step_inputs import StepInputs
from .model_inputs import get_model_inputs_next_decoding, index_select_model_inputs, merge_model_inputs


def _reclaim_history(history, bound, upcoming=0):
    # Check metadata only. Reserve room for the next append, including on
    # identity steps, so even the post-step width stays within the limit.
    if history is not None and bound is not None and history.size(1) + upcoming > max(64, 2 * bound):
        return _compact_history(history, bound)
    return history


def step_sampling_delta(sampling_delta: SamplingInputsDelta,
                         next_token_ids: torch.Tensor,
                         random_offset_step: int | torch.Tensor = 1,
                         stop_pos: torch.Tensor | None = None) -> SamplingInputsDelta:
    """Advance the request's counter by committed outputs, never draft
    width."""
    remaining = sampling_delta.max_ignore_eos
    if remaining is None or remaining > 0:
        sampling_delta.num_ignore_eos = sampling_delta.num_ignore_eos - random_offset_step
        if remaining is not None:
            # Each verification commits at least the bonus token. For device
            # counts keep a conservative upper bound without reading it back.
            step = random_offset_step if isinstance(random_offset_step, int) else 1
            sampling_delta.max_ignore_eos = max(0, remaining - step)
    if sampling_delta.random_offsets is not None:
        sampling_delta.random_offsets += random_offset_step
    if sampling_delta.generated_ids is not None or sampling_delta.all_ids is not None:
        ids = next_token_ids.reshape(next_token_ids.size(0), -1)
        if isinstance(random_offset_step, torch.Tensor):
            accepted = effective_accepted_lengths(random_offset_step, stop_pos)
            columns = torch.arange(ids.size(1), device=ids.device)
            ids = ids.masked_fill(columns >= accepted[:, None], -1)
        if sampling_delta.generated_ids is not None:
            generated = torch.cat((sampling_delta.generated_ids, ids), dim=1)
            # Standalone steady decode may run many steps without a reindex.
            if sampling_delta.ngram_window is not None:
                generated = _reclaim_history(generated, sampling_delta.ngram_window)
            sampling_delta.generated_ids = generated
        if sampling_delta.all_ids is not None:
            sampling_delta.all_ids = torch.cat((sampling_delta.all_ids, ids), dim=1)
    return sampling_delta


def _merge_history(first, second, batch_size):
    if first is None and second is None:
        return None
    ref = first if first is not None else second
    width = max(x.size(1) for x in (first, second) if x is not None)
    merged = ref.new_full((batch_size, width), -1)
    if first is not None:
        merged[:first.size(0), :first.size(1)] = first
    if second is not None:
        merged[batch_size - second.size(0):, :second.size(1)] = second
    return merged


def merge_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    other: SamplingInputsDelta,
) -> SamplingInputsDelta:
    """Merge two sampling deltas by concatenation."""
    num_ignore_eos = torch.cat([sampling_delta.num_ignore_eos, other.num_ignore_eos], 0)
    random_offsets = torch.cat([sampling_delta.random_offsets, other.random_offsets], 0)

    batch_size = num_ignore_eos.size(0)
    windows = [d.ngram_window for d in (sampling_delta, other) if d.generated_ids is not None]
    return SamplingInputsDelta(
        ngram_window=max(windows) if windows and None not in windows else None,
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        all_ids=_merge_history(sampling_delta.all_ids, other.all_ids, batch_size),
        generated_ids=_merge_history(sampling_delta.generated_ids, other.generated_ids, batch_size),
        max_ignore_eos=(max(sampling_delta.max_ignore_eos, other.max_ignore_eos)
                        if sampling_delta.max_ignore_eos is not None and other.max_ignore_eos is not None else None),
    )


def reindex_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    delta: ModelInputsDelta,
) -> SamplingInputsDelta:
    """Gather survivors and amortize history reclamation over decode steps."""
    if sampling_delta is None:
        return None
    if not delta.is_identity or delta.indices is not None:
        indices = delta.indices

        def select(value):
            return None if value is None else value[indices]

        sampling_delta = SamplingInputsDelta(
            num_ignore_eos=select(sampling_delta.num_ignore_eos),
            random_offsets=select(sampling_delta.random_offsets),
            all_ids=select(sampling_delta.all_ids),
            generated_ids=select(sampling_delta.generated_ids),
            ngram_window=sampling_delta.ngram_window,
            max_ignore_eos=sampling_delta.max_ignore_eos,
        )
    if sampling_delta.generated_ids is not None:
        sampling_delta.generated_ids = _reclaim_history(
            sampling_delta.generated_ids, delta.max_generated_len, delta.max_q_seqlen)
    if sampling_delta.all_ids is not None:
        sampling_delta.all_ids = _reclaim_history(sampling_delta.all_ids, delta.max_all_len, delta.max_q_seqlen)
    return sampling_delta


def apply_identity_delta(inputs: ModelInputs, delta: ModelInputsDelta):
    """Advance scalar bounds and swap only changed tensors in the retained
    batch."""
    if delta.block_offsets is not None:
        inputs.block_offsets = delta.block_offsets
        inputs.block_table_version = delta.block_table_version
        inputs.block_table_parent_version = delta.block_table_parent_version
        inputs.block_copy_col_start = delta.block_copy_col_start
    elif delta.block_table_version and inputs.block_table_version != delta.block_table_version:
        raise RuntimeError('Decode delta refers to a missing block table version.')
    if delta.num_ignored_history is not None:
        inputs.num_ignored_history = delta.num_ignored_history
    inputs.max_q_seqlen = delta.max_q_seqlen or inputs.max_q_seqlen
    inputs.max_kv_seqlen = delta.max_kv_seqlen or inputs.max_kv_seqlen
    inputs.sum_kv_seqlen = delta.sum_kv_seqlen or inputs.sum_kv_seqlen


def _reindex_model_inputs(inputs: ModelInputs, delta: ModelInputsDelta) -> ModelInputs:
    """Reindex model inputs by delta.indices."""
    return index_select_model_inputs(
        inputs=inputs,
        indices=delta.indices,
        indice_cpu=delta.indice_cpu,
        block_offsets=delta.block_offsets,
        max_q_seqlen=delta.max_q_seqlen,
        max_kv_seqlen=delta.max_kv_seqlen,
        sum_kv_seqlen=delta.sum_kv_seqlen,
        num_ignored_history=delta.num_ignored_history,
    )


@dataclass
class ARStepInputs(StepInputs):
    """AR paradigm step inputs."""
    _pad_token_id: int = field(repr=False, default=0)
    _cached_sampling_inputs: Any = field(init=False, repr=False, default=None)

    @record_function('StepInputs.merge_prefill')
    def merge_prefill(
        self,
        inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ExtraOutputs,
    ):
        """Add prefill result into accumulated decode state."""
        self._cached_sampling_inputs = None
        # convert prefill inputs → first decode step
        if inputs.is_decoding:
            # A migrated request's first forward is already decode.
            inputs = inputs.step(next_token_ids, inputs.seq_length, ssm_state_cursor=self.ssm_state_cursor)
            inputs.model_metas = model_metas
        else:
            inputs = get_model_inputs_next_decoding(
                inputs, next_token_ids, max_q_seqlen=1, model_metas=model_metas, ssm_state_cursor=self.ssm_state_cursor)

        stopped = getattr(extra_inputs, 'swa_stopped', None)
        if stopped is not None:
            inputs.state_offsets = inputs.state_offsets.masked_fill(stopped.reshape_as(inputs.state_offsets), -1)

        # advance sampling state
        sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)

        if self.model_inputs is None:
            self.model_inputs = inputs
            self.extra_inputs = extra_inputs
            self.stopping_criteria = stopping_criteria
            self.sampling_delta = sampling_delta
        else:
            self.model_inputs = merge_model_inputs(self.model_inputs, inputs)
            self.extra_inputs = self.extra_inputs.merge(extra_inputs)
            self.stopping_criteria = self.stopping_criteria.merge(stopping_criteria)
            self.sampling_delta = merge_sampling_delta(self.sampling_delta, sampling_delta)

    def reindex(self, delta: ModelInputsDelta):
        """Shrink batch — keep only sequences at delta.indices."""
        if delta.is_identity and delta.indices is None:
            apply_identity_delta(self.model_inputs, delta)
            self.sampling_delta = reindex_sampling_delta(self.sampling_delta, delta)
            return
        self._cached_sampling_inputs = None
        self.model_inputs = _reindex_model_inputs(self.model_inputs, delta)
        # AR has no extra_inputs to reindex
        self.model_inputs.block_table_version = delta.block_table_version
        self.stopping_criteria = self.stopping_criteria.update(delta)
        self.sampling_delta = reindex_sampling_delta(self.sampling_delta, delta)

    @record_function('StepInputs.step_decode')
    def step_decode(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ExtraOutputs,
    ):
        """Advance decode state for next step."""
        # advance model state
        model_inputs.is_decoding = True
        model_inputs.model_metas = model_metas
        self.model_inputs = model_inputs.step(next_token_ids, model_inputs.seq_length,
                                              ssm_state_cursor=self.ssm_state_cursor)
        self.extra_inputs = extra_inputs

        # advance sampling state
        self.stopping_criteria = stopping_criteria
        self.sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)
