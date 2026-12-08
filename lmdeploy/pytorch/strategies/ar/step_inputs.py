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

from dataclasses import dataclass
from typing import Any

import torch
from torch.profiler import record_function

from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from ..base.step_inputs import StepInputs
from .model_inputs import get_model_inputs_next_decoding, index_select_model_inputs, merge_model_inputs


def step_sampling_delta(sampling_delta: SamplingInputsDelta,
                         next_token_ids: torch.Tensor,
                         random_offset_step: int | torch.Tensor = 1,
                         emitted: torch.Tensor | None = None) -> SamplingInputsDelta:
    """Advance sampling delta for one decode step."""
    sampling_delta.num_ignore_eos = sampling_delta.num_ignore_eos - random_offset_step
    if sampling_delta.random_offsets is not None:
        sampling_delta.random_offsets += random_offset_step
    if sampling_delta.history_start is not None:
        sampling_delta.emitted = next_token_ids[:, None] if emitted is None else emitted
    return sampling_delta


def merge_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    other: SamplingInputsDelta,
) -> SamplingInputsDelta:
    """Merge two sampling deltas by concatenation."""
    num_ignore_eos = torch.cat([sampling_delta.num_ignore_eos, other.num_ignore_eos], 0)
    random_offsets = torch.cat([sampling_delta.random_offsets, other.random_offsets], 0)

    emitted = history_start = None
    if sampling_delta.emitted is not None or other.emitted is not None:
        # Width is at most one speculative window, never the history of a finished row.
        width = max(d.emitted.size(1) if d.emitted is not None else 0 for d in (sampling_delta, other))
        windows, starts = [], []
        for d in (sampling_delta, other):
            if d.emitted is None:
                windows.append(d.num_ignore_eos.new_full((d.num_ignore_eos.size(0), width), -1))
                starts.append(torch.zeros_like(d.num_ignore_eos))
            else:
                windows.append(torch.nn.functional.pad(d.emitted, (0, width - d.emitted.size(1)), value=-1))
                starts.append(d.history_start)
        emitted, history_start = torch.cat(windows), torch.cat(starts)

    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        emitted=emitted,
        history_start=history_start,
    )


def reindex_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    delta: ModelInputsDelta,
) -> SamplingInputsDelta:
    """Reindex sampling delta by delta.indices."""
    indices = delta.indices
    num_ignore_eos = sampling_delta.num_ignore_eos[indices]
    if sampling_delta.random_offsets is not None:
        random_offsets = sampling_delta.random_offsets[indices]
    else:
        random_offsets = None
    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        emitted=sampling_delta.emitted[indices] if sampling_delta.emitted is not None else None,
        history_start=sampling_delta.history_start[indices] if sampling_delta.history_start is not None else None,
    )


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
        # convert prefill inputs → first decode step
        if inputs.is_decoding:
            # A migrated request's first forward is already decode.
            inputs = inputs.step(next_token_ids, inputs.seq_length, ssm_state_cursor=self.ssm_state_cursor)
            inputs.model_metas = model_metas
        else:
            inputs = get_model_inputs_next_decoding(
                inputs, next_token_ids, max_q_seqlen=1, model_metas=model_metas, ssm_state_cursor=self.ssm_state_cursor)

        # advance sampling state
        stopping_criteria = stopping_criteria.clone()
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
            self.sampling_delta = merge_sampling_delta(
                self.sampling_delta, sampling_delta)

    def reindex(self, delta: ModelInputsDelta):
        """Shrink batch — keep only sequences at delta.indices."""
        self.model_inputs = _reindex_model_inputs(self.model_inputs, delta)
        # AR has no extra_inputs to reindex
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
        self.stopping_criteria = stopping_criteria.clone()
        self.sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)
