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

from ..ar.model_inputs import get_model_inputs_next_decoding, merge_model_inputs
from ..ar.step_inputs import apply_identity_delta, merge_sampling_delta, reindex_sampling_delta, step_sampling_delta
from ..base.model_agent import ExtraInputs, StoppingCriteria
from ..base.step_inputs import StepInputs
from .model_agent import ARSpecExtraInputs, ARSpecExtraOutputs


def _accepted(inputs, extra, width):
    effective = getattr(extra, 'effective_accepted', None)
    if effective is not None:
        return effective
    # AV rejections include the unverified portion of the logical width.
    return torch.minimum(inputs.seq_length, (width - extra.num_rejected_tokens).clamp_min(0))


def _mask_stopped(inputs, extra):
    # Keep rectangular verify rows for graphs. Negative slots suppress all
    # recurrent writes and make the next (already prefetched) step inert.
    stopped = getattr(extra, 'swa_stopped', None)
    if stopped is not None:
        inputs.state_offsets = inputs.state_offsets.masked_fill(stopped.reshape_as(inputs.state_offsets), -1)


def _reindex_model_inputs_arspec(
    inputs: ModelInputs,
    delta: ModelInputsDelta,
    num_spec_tokens: int,
) -> ModelInputs:
    """Reindex AR Spec model inputs by delta.indices."""
    assert inputs.is_decoding, 'Only support update_delta in decoding.'
    indices = delta.indices
    indice_cpu = delta.indice_cpu
    block_offsets = delta.block_offsets
    max_q_seqlen = delta.max_q_seqlen
    max_kv_seqlen = delta.max_kv_seqlen
    sum_kv_seqlen = delta.sum_kv_seqlen
    num_ignored_history = delta.num_ignored_history

    # required inputs — reshape by num_spec_tokens+1 for spec decoding
    inputs_ids = inputs.input_ids.reshape(1, -1, num_spec_tokens + 1)
    input_ids = inputs_ids[:, indices].reshape(1, -1)
    seq_length = inputs.seq_length[indices]
    history_lengths = inputs.history_lengths[indices]
    if block_offsets is None:
        block_offsets = inputs.block_offsets[indices]
    if num_ignored_history is None:
        num_ignored_history = inputs.num_ignored_history[indices]
    max_q_seqlen = max_q_seqlen or inputs.max_q_seqlen
    max_kv_seqlen = max_kv_seqlen or inputs.max_kv_seqlen
    sum_kv_seqlen = sum_kv_seqlen or inputs.sum_kv_seqlen

    # lora adapter ids
    local_adapter_ids = inputs.local_adapter_ids
    if local_adapter_ids is not None:
        local_adapter_ids = local_adapter_ids[indices]

    # model metas for vl models
    model_metas = inputs.model_metas
    if model_metas is not None and indice_cpu is not None:
        model_metas = [model_metas[i] for i in indice_cpu]

    # for ssm
    state_offsets = inputs.state_offsets
    if state_offsets is not None:
        state_offsets = state_offsets[indices]

    # for mrope
    mrope_pos_ids = inputs.mrope_pos_ids
    if mrope_pos_ids is not None:
        mrope_pos_ids = mrope_pos_ids.reshape(3, -1, num_spec_tokens + 1)
        mrope_pos_ids = mrope_pos_ids[:, indices].reshape(3, -1)

    return ModelInputs(
        input_ids=input_ids,
        seq_length=seq_length,
        history_lengths=history_lengths,
        block_offsets=block_offsets,
        is_decoding=inputs.is_decoding,
        num_ignored_history=num_ignored_history,
        max_q_seqlen=max_q_seqlen,
        max_kv_seqlen=max_kv_seqlen,
        sum_kv_seqlen=sum_kv_seqlen,
        local_adapter_ids=local_adapter_ids,
        model_metas=model_metas,
        state_offsets=state_offsets,
        ssm_state_meta=(inputs.ssm_state_meta.index_select(indices) if inputs.ssm_state_meta is not None else None),
        mrope_pos_ids=mrope_pos_ids,
    )


@dataclass
class ARSpecStepInputs(StepInputs):
    """AR Spec paradigm step inputs."""
    _pad_token_id: int = field(repr=False, default=0)
    _cached_sampling_inputs: Any = field(init=False, repr=False, default=None)
    _num_spec_tokens: int = field(repr=False, default=0)
    _decode_ids: list = field(init=False, repr=False, default_factory=lambda: [None, None])
    _next_buffer: int = field(init=False, repr=False, default=0)

    @record_function('StepInputs.merge_prefill')
    def merge_prefill(
        self,
        inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ARSpecExtraOutputs,
    ):
        """Add prefill result into accumulated decode state."""
        self._cached_sampling_inputs = None

        # convert prefill inputs → first decode step (with draft tokens)
        next_token_ids_expanded = next_token_ids[:, None]
        next_token_ids_expanded = torch.cat(
            [next_token_ids_expanded, extra_outputs.draft_token_ids], dim=-1)
        max_q_seqlen = next_token_ids_expanded.size(-1)
        next_token_ids_flat = next_token_ids_expanded.flatten()[None, :]
        imported_decode = inputs.is_decoding
        num_new_tokens = 1
        if imported_decode:
            num_new_tokens = _accepted(inputs, extra_inputs, max_q_seqlen)
            inputs = inputs.step(next_token_ids_flat, num_new_tokens, next_q_seqlen=max_q_seqlen,
                                 ssm_state_cursor=self.ssm_state_cursor)
            inputs.model_metas = model_metas
        else:
            inputs = get_model_inputs_next_decoding(
                inputs, next_token_ids_flat,
                max_q_seqlen=max_q_seqlen, model_metas=model_metas, ssm_state_cursor=self.ssm_state_cursor)

        _mask_stopped(inputs, extra_inputs)

        # update mrope pos ids
        mrope_pos_ids = inputs.mrope_pos_ids
        if mrope_pos_ids is not None and not imported_decode:
            offsets = torch.arange(
                max_q_seqlen, dtype=mrope_pos_ids.dtype,
                device=mrope_pos_ids.device)[None, None, :]
            mrope_pos_ids = mrope_pos_ids.unflatten(1, (-1, 1)).repeat(
                1, 1, max_q_seqlen) + offsets
            inputs.mrope_pos_ids = mrope_pos_ids.flatten(1, 2)

        extra_inputs = extra_inputs.clone()

        # advance sampling state
        output_ids = extra_inputs.output_token_ids if imported_decode else next_token_ids
        if output_ids is None:
            output_ids = next_token_ids
        sampling_delta = step_sampling_delta(
            sampling_delta, output_ids, random_offset_step=num_new_tokens, stop_pos=extra_inputs.stop_pos)

        if self.model_inputs is None:
            probs = extra_inputs.draft_probs
            base = extra_inputs._draft_probs_base
            if (
                probs is not None
                and base is not None
                and probs.data_ptr() != base.data_ptr()
                and probs.size(0) <= base.size(0)
                and probs.device == base.device
            ):
                n = int(probs.size(0))
                tmp = probs.clone()
                base[:n].copy_(tmp)
                extra_inputs.draft_probs = base[:n]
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
        self.model_inputs = _reindex_model_inputs_arspec(
            self.model_inputs, delta, self._num_spec_tokens)
        # reindex extra inputs (output_draft_token_ids, num_rejected_tokens)
        self.extra_inputs = self.extra_inputs.update(delta)
        self.model_inputs.block_table_version = delta.block_table_version
        self.stopping_criteria = self.stopping_criteria.update(delta)
        self.sampling_delta = reindex_sampling_delta(self.sampling_delta, delta)

    @record_function('StepInputs.step_decode')
    def step_decode(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ARSpecExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ARSpecExtraOutputs,
    ):
        """Advance decode state for next step."""
        # advance model state
        model_inputs.is_decoding = True
        model_inputs.model_metas = model_metas

        # update inputs with rejected token adjustment
        drafts = extra_inputs.output_draft_token_ids.to(next_token_ids.dtype)
        # Only the forward stream touches these buffers. D2H reads the
        # original outputs, never this assembly. Alternate slots so the
        # current verification and next input cannot alias.
        parts = (next_token_ids[:, None], drafts)
        if next_token_ids.is_cuda:
            idx = self._next_buffer
            buf = self._decode_ids[idx]
            shape = (next_token_ids.numel(), drafts.size(1) + 1)
            if (buf is None or buf.shape != shape or buf.dtype != next_token_ids.dtype
                    or buf.device != next_token_ids.device):
                buf = self._decode_ids[idx] = next_token_ids.new_empty(shape)
            torch.cat(parts, dim=1, out=buf)
            self._next_buffer = 1 - idx
        else:
            buf = torch.cat(parts, dim=1)
        input_ids = buf.view(1, -1)
        step_seqlens = _accepted(model_inputs, extra_inputs, buf.size(1))
        self.model_inputs = model_inputs.step(input_ids, step_seqlens, next_q_seqlen=buf.size(1),
                                              ssm_state_cursor=self.ssm_state_cursor)
        _mask_stopped(self.model_inputs, extra_inputs)
        self.extra_inputs = extra_inputs

        # advance sampling state
        self.stopping_criteria = stopping_criteria
        output_ids = extra_inputs.output_token_ids
        if output_ids is None:
            output_ids = next_token_ids
        self.sampling_delta = step_sampling_delta(
            sampling_delta, output_ids, random_offset_step=step_seqlens, stop_pos=extra_inputs.stop_pos)
