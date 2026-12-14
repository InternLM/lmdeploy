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

from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from ..base.step_inputs import StepInputs
from .model_inputs import get_model_inputs_next_decoding, index_select_model_inputs, merge_model_inputs


def step_sampling_delta(sampling_delta: SamplingInputsDelta,
                         next_token_ids: torch.Tensor,
                         random_offset_step: int | torch.Tensor = 1) -> SamplingInputsDelta:
    """Advance the request's counter by committed outputs, never draft
    width."""
    max_ignore_eos = sampling_delta.max_ignore_eos
    if max_ignore_eos is None or max_ignore_eos > 0:
        sampling_delta.num_ignore_eos = sampling_delta.num_ignore_eos - random_offset_step
        if max_ignore_eos is not None:
            if isinstance(random_offset_step, int):
                sampling_delta.max_ignore_eos = max(0, max_ignore_eos - random_offset_step)
            else:
                sampling_delta.max_ignore_eos = None
    if sampling_delta.random_offsets is not None:
        sampling_delta.random_offsets += random_offset_step
    all_ids = sampling_delta.all_ids
    if all_ids is not None:
        sampling_delta.all_ids = torch.cat([all_ids, next_token_ids.reshape(all_ids.size(0), -1)], 1)
    return sampling_delta


def merge_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    other: SamplingInputsDelta,
) -> SamplingInputsDelta:
    """Merge two sampling deltas by concatenation."""
    num_ignore_eos = torch.cat([sampling_delta.num_ignore_eos, other.num_ignore_eos], 0)
    ro0 = sampling_delta.random_offsets
    ro1 = other.random_offsets
    if ro0 is None and ro1 is None:
        random_offsets = None
    else:
        if ro0 is None:
            ro0 = torch.zeros(sampling_delta.num_ignore_eos.size(0),
                              dtype=torch.int64,
                              device=num_ignore_eos.device)
        if ro1 is None:
            ro1 = torch.zeros(other.num_ignore_eos.size(0),
                              dtype=torch.int64,
                              device=num_ignore_eos.device)
        random_offsets = torch.cat([ro0, ro1], 0)

    batch_size = num_ignore_eos.size(0)
    all_ids0 = sampling_delta.all_ids
    all_ids1 = other.all_ids
    if all_ids0 is None and all_ids1 is None:
        all_ids = None
    else:
        max_len0 = 0 if all_ids0 is None else all_ids0.size(1)
        max_len1 = 0 if all_ids1 is None else all_ids1.size(1)
        max_len = max(max_len0, max_len1)
        all_ids = torch.full((batch_size, max_len),
                             -1,
                             dtype=torch.int64,
                             device=num_ignore_eos.device)
        if all_ids0 is not None:
            bs0 = all_ids0.size(0)
            all_ids[:bs0, :max_len0] = all_ids0
        if all_ids1 is not None:
            bs1 = all_ids1.size(0)
            all_ids[-bs1:, :max_len1] = all_ids1

    max_ignore_eos = (max(sampling_delta.max_ignore_eos, other.max_ignore_eos)
                      if sampling_delta.max_ignore_eos is not None and other.max_ignore_eos is not None else None)
    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        all_ids=all_ids,
        max_ignore_eos=max_ignore_eos,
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
    all_ids = sampling_delta.all_ids
    if all_ids is not None:
        all_ids = all_ids[indices]
    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        all_ids=all_ids,
        max_ignore_eos=sampling_delta.max_ignore_eos,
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
    _pad_token_id: int = field(repr=False, default=0)
    _cached_sampling_inputs: Any = field(repr=False, default=None)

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
            self.sampling_delta = merge_sampling_delta(self.sampling_delta, sampling_delta)

    def reindex(self, delta: ModelInputsDelta):
        """Shrink batch — keep only sequences at delta.indices."""
        if delta.is_identity and delta.indices is None:
            mi = self.model_inputs
            if delta.block_offsets is not None:
                mi.block_offsets = delta.block_offsets
            if delta.max_q_seqlen:
                mi.max_q_seqlen = delta.max_q_seqlen
            if delta.max_kv_seqlen:
                mi.max_kv_seqlen = delta.max_kv_seqlen
            if delta.sum_kv_seqlen:
                mi.sum_kv_seqlen = delta.sum_kv_seqlen
            if delta.num_ignored_history is not None:
                mi.num_ignored_history = delta.num_ignored_history
            return
        if self.model_inputs is None or len(delta.indice_cpu) != len(self.model_inputs.seq_length):
            self._cached_sampling_inputs = None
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
