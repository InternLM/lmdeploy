# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.distributed as dist
from torch.profiler import record_function

from lmdeploy.pytorch.distributed import DistContext
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence, VerificationLayout
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal

from ..ar.model_agent import ARStoppingCriteria
from ..base.model_agent import ExtraInputs, ExtraOutputs, ModelAgentStrategy

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


SeqList = list[SchedulerSequence]


@dataclass
class ARSpecExtraInputs(ExtraInputs):
    """ARSpec extra inputs."""
    # draft model inputs
    target_logits: torch.Tensor = None
    target_hidden_states: torch.Tensor = None
    target_position_ids: torch.Tensor = None
    target_inputs_embeds: torch.Tensor = None
    # used in draft inputs and draft outputs
    next_token_ids: torch.LongTensor = None
    last_token_indices: torch.LongTensor = None

    # Owner-rank only; worker state, never a scheduler output.
    proposal: CandidateProposal | None = None
    draft_confidences: torch.Tensor | None = None
    draft_probs: torch.Tensor | None = None
    _draft_probs_base: torch.Tensor | None = None
    # The owner retains confidence with each proposal. The layout only
    # describes this round, and must not survive a merge or reindex.
    draft_features: torch.Tensor | None = None
    draft_confidence: DraftConfidence | None = None
    verification_layout: VerificationLayout | Any | None = None

    # draft model outputs
    output_draft_token_ids: torch.Tensor = None
    num_rejected_tokens: torch.Tensor = None
    output_token_ids: torch.Tensor = None
    stop_pos: torch.Tensor | None = None
    target_state_committed: bool = False
    logprobs: Any = None
    context_lengths: torch.Tensor | None = None
    # Per-step decision after stop handling and attention TP broadcast.
    effective_accepted: torch.Tensor | None = None
    swa_stopped: torch.Tensor | None = None
    # Single-use proof for the current proposal only, never scheduler state.
    draft_tokens_tp_synced: bool = False
    # Owner-only matchers resolved before the AV vote, consumed in this round.
    verification_processors: dict | None = None

    def __repr__(self):
        return (f'ARSpecExtraInputs(next_token_ids={self.next_token_ids}, '
                f'output_draft_token_ids={self.output_draft_token_ids}, '
                f'last_token_indices={self.last_token_indices}, '
                f'num_rejected_tokens={self.num_rejected_tokens}, '
                f'output_token_ids={self.output_token_ids})')

    def broadcast(self, src: int, group, async_op=False):
        # Gloo does not guarantee that waiting for the final collective
        # fences earlier work. CUDA broadcasts use one ordered NCCL stream.
        ordered = async_op and self.output_token_ids.is_cuda
        dist.broadcast(self.last_token_indices, src=src, group=group, async_op=ordered)
        dist.broadcast(self.output_token_ids, src=src, group=group, async_op=ordered)
        handle = dist.broadcast(self.num_rejected_tokens, src=src, group=group, async_op=async_op)
        return handle

    def clone(self, **kwargs):
        """Get new ARSpecExtraInputs with updated fields."""
        out_dict = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.proposal is not None and 'proposal' not in kwargs:
            out_dict['proposal'] = self.proposal.clone()
        if self.draft_confidences is not None and 'draft_confidences' not in kwargs:
            out_dict['draft_confidences'] = self.draft_confidences.clone()
        if 'output_draft_token_ids' in kwargs:
            out_dict['draft_tokens_tp_synced'] = False
        out_dict.update(kwargs)
        return ARSpecExtraInputs(**out_dict)

    def merge(self, other: 'ARSpecExtraInputs'):
        """Merge extra inputs."""
        if (self.proposal is None) != (other.proposal is None):
            raise RuntimeError('Cannot merge DFlash2 proposal state with missing q.')
        proposal = self.proposal.merge(other.proposal) if self.proposal is not None else None
        features = None
        confidence = None
        if self.draft_features is not None:
            features = torch.cat([self.draft_features, other.draft_features])
        if self.draft_confidence is not None:
            confidence = self.draft_confidence.merge(other.draft_confidence)
        n_self = int(self.output_draft_token_ids.size(0))
        n_other = int(other.output_draft_token_ids.size(0))
        confidences = None
        if self.draft_confidences is not None and other.draft_confidences is not None:
            confidences = torch.cat([self.draft_confidences, other.draft_confidences], dim=0)
        elif self.draft_confidences is not None:
            pad = self.draft_confidences.new_ones((n_other, self.draft_confidences.size(1)))
            confidences = torch.cat([self.draft_confidences, pad], dim=0)
        elif other.draft_confidences is not None:
            pad = other.draft_confidences.new_ones((n_self, other.draft_confidences.size(1)))
            confidences = torch.cat([pad, other.draft_confidences], dim=0)
        merged_probs = None
        base = self._draft_probs_base if self._draft_probs_base is not None else other._draft_probs_base
        if self.draft_probs is not None or other.draft_probs is not None:
            ref = self.draft_probs if self.draft_probs is not None else other.draft_probs
            if base is not None and (n_self + n_other) <= base.size(0) and base.device == ref.device:
                self_tmp = (self.draft_probs.clone()
                            if (self.draft_probs is not None and self.draft_probs.data_ptr() != base.data_ptr())
                            else None)
                other_tmp = other.draft_probs.clone() if other.draft_probs is not None else None
                if self.draft_probs is None:
                    base[:n_self].zero_()
                elif self_tmp is not None:
                    base[:n_self].copy_(self_tmp)
                if other_tmp is None:
                    base[n_self : n_self + n_other].zero_()
                else:
                    base[n_self : n_self + n_other].copy_(other_tmp)
                merged_probs = base[: n_self + n_other]
            else:
                k_dim, v_dim = ref.size(1), ref.size(2)
                p_self = (self.draft_probs if self.draft_probs is not None
                          else ref.new_zeros((n_self, k_dim, v_dim)))
                p_other = (other.draft_probs if other.draft_probs is not None
                           else ref.new_zeros((n_other, k_dim, v_dim)))
                merged_probs = torch.cat([p_self, p_other], dim=0).contiguous()
        merged_draft_ids = torch.cat([self.output_draft_token_ids, other.output_draft_token_ids], dim=0)
        merged_rejected = torch.cat([self.num_rejected_tokens, other.num_rejected_tokens], dim=0)
        return ARSpecExtraInputs(output_draft_token_ids=merged_draft_ids,
                                 num_rejected_tokens=merged_rejected, proposal=proposal,
                                 draft_confidences=confidences, draft_probs=merged_probs,
                                 _draft_probs_base=base, draft_features=features,
                                 draft_confidence=confidence)

    def update(self, delta: 'ModelInputsDelta'):
        """Retain all tensors when the row order is unchanged."""
        if delta.is_identity and delta.indices is None:
            return self
        return self.select_rows(delta.indices, getattr(delta, 'indice_cpu', None))

    def select_rows(self, indices, cpu_indices=None):
        """Select a subset of batch rows by slice or index tensor."""
        output_draft_token_ids = (self.output_draft_token_ids[indices]
                                  if self.output_draft_token_ids is not None else None)
        num_rejected_tokens = (self.num_rejected_tokens[indices]
                               if self.num_rejected_tokens is not None else None)
        output_token_ids = self.output_token_ids[indices] if self.output_token_ids is not None else None
        next_token_ids = self.next_token_ids[indices] if self.next_token_ids is not None else None
        last_token_indices = self.last_token_indices[indices] if self.last_token_indices is not None else None
        stop_pos = self.stop_pos[indices] if self.stop_pos is not None else None
        context_lengths = self.context_lengths[indices] if self.context_lengths is not None else None
        effective_accepted = self.effective_accepted[indices] if self.effective_accepted is not None else None
        swa_stopped = self.swa_stopped[indices] if self.swa_stopped is not None else None
        new_probs = None
        base = self._draft_probs_base
        if self.draft_probs is not None:
            if isinstance(indices, slice):
                new_probs = self.draft_probs[indices]
            else:
                idx_dev = indices.to(device=self.draft_probs.device, dtype=torch.long)
                n_keep = int(idx_dev.numel())
                if base is not None and n_keep <= base.size(0) and base.device == self.draft_probs.device:
                    if n_keep > 0:
                        selected = self.draft_probs.index_select(0, idx_dev)
                        base[:n_keep].copy_(selected)
                    new_probs = base[:n_keep]
                else:
                    new_probs = self.draft_probs.index_select(0, idx_dev).contiguous()
        return ARSpecExtraInputs(next_token_ids=next_token_ids,
                                 last_token_indices=last_token_indices,
                                 output_draft_token_ids=output_draft_token_ids,
                                 num_rejected_tokens=num_rejected_tokens,
                                 output_token_ids=output_token_ids,
                                 stop_pos=stop_pos,
                                 target_state_committed=self.target_state_committed,
                                 context_lengths=context_lengths,
                                 effective_accepted=effective_accepted,
                                 swa_stopped=swa_stopped,
                                 proposal=self.proposal.select(indices) if self.proposal is not None else None,
                                 draft_confidences=(self.draft_confidences[indices]
                                                    if self.draft_confidences is not None else None),
                                 draft_probs=new_probs,
                                 _draft_probs_base=base,
                                 draft_features=(self.draft_features[indices]
                                                 if self.draft_features is not None else None),
                                 draft_confidence=(self.draft_confidence.select(indices, cpu_indices)
                                                   if self.draft_confidence is not None else None),
                                 )


@dataclass
class ARSpecExtraOutputs(ExtraOutputs):
    """ARSpec extra outputs."""
    # output the draft tokens to seq only for last loop step
    draft_token_ids: torch.Tensor = None

    def __repr__(self):
        return (f'ARSpecExtraOutputs(draft_token_ids={self.draft_token_ids})')


if triton is not None:
    @triton.jit(do_not_specialize=['token_stride', 'word_stride', 'num_words', 'batch'])
    def _arspec_stopping_step_kernel(
        remaining, tokens, rejected, words, token_stride, word_stride, num_words,
        out_remaining, out_stopped, out_pos, batch,
        WIDTH: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        """Match the earliest stop word or length boundary, retaining negative
        overshoot."""
        rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
        live = rows < batch
        before = tl.load(remaining + rows, mask=live, other=0).to(tl.int64)
        count = WIDTH - tl.load(rejected + rows, mask=live, other=0).to(tl.int64)
        after = before - count
        pos = tl.where(after <= 0, tl.maximum(before - 1, 0), WIDTH)
        if words is not None:
            cols = tl.arange(0, BLOCK_T)
            ids = tl.load(tokens + rows[:, None] * token_stride + cols[None, :],
                          mask=live[:, None] & (cols[None, :] < WIDTH), other=-1)
            hits = tl.full((BLOCK_B, BLOCK_T), False, tl.int1)
            for i in range(num_words):
                word = tl.load(words + rows * word_stride + i, mask=live, other=-1)
                hits = hits | ((word[:, None] >= 0) & (ids == word[:, None]))
            pos = tl.minimum(pos, tl.min(tl.where(hits, cols[None, :], WIDTH), axis=1))
        stopped = pos < WIDTH
        tl.store(out_remaining + rows, tl.where(stopped, tl.minimum(after, 0), after), mask=live)
        tl.store(out_stopped + rows, stopped, mask=live)
        tl.store(out_pos + rows, tl.where(stopped, pos, -1), mask=live)


@dataclass
class ARSpecStoppingCriteria(ARStoppingCriteria):
    num_appendable_ids: torch.Tensor

    def clone(self):
        """clone."""
        return ARSpecStoppingCriteria(num_appendable_ids=self.num_appendable_ids.clone())

    def merge(self, other: 'ARSpecStoppingCriteria'):
        """Merge two stopping criteria."""
        new_num_appendable = torch.cat([self.num_appendable_ids, other.num_appendable_ids], dim=0)
        return ARSpecStoppingCriteria(num_appendable_ids=new_num_appendable)

    def update(self, delta: ModelInputsDelta):
        """Retain all tensors when the row order is unchanged."""
        if delta.is_identity and delta.indices is None:
            return self
        indices = delta.indices
        new_num_appendable = self.num_appendable_ids[indices]
        return ARSpecStoppingCriteria(num_appendable_ids=new_num_appendable)

    @record_function('stopping_criteria')
    def step(self,
             next_token_ids: torch.Tensor,
             stop_words: torch.Tensor,
             inputs: ModelInputs | None = None,
             extra_inputs: ARSpecExtraInputs | None = None):
        """Check whether to stop generation."""
        token_ids = extra_inputs.output_token_ids

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(-1)
        # Rejection sampling owns the accepted-prefix length. Reuse it instead
        # of rediscovering the count from placeholder token ids.
        num_rejected_tokens = extra_inputs.num_rejected_tokens
        assert num_rejected_tokens is not None
        batch, width = token_ids.shape
        remaining = self.num_appendable_ids
        if (triton is not None and token_ids.is_cuda and batch and 0 < width <= 256
                and token_ids.stride(1) == 1 and remaining.shape == num_rejected_tokens.shape == (batch,)
                and remaining.is_contiguous() and num_rejected_tokens.is_contiguous()
                and remaining.device == token_ids.device == num_rejected_tokens.device
                and (stop_words is None or (stop_words.device == token_ids.device and stop_words.ndim == 2
                                            and stop_words.size(0) == batch and stop_words.stride(1) == 1))):
            dtype = torch.promote_types(remaining.dtype, num_rejected_tokens.dtype)
            after = torch.empty_like(remaining, dtype=dtype)
            stopped = torch.empty_like(remaining, dtype=torch.bool)
            stop_pos = torch.empty_like(remaining, dtype=torch.long if stop_words is not None else remaining.dtype)
            block_b = 32
            _arspec_stopping_step_kernel[(triton.cdiv(batch, block_b),)](
                remaining, token_ids, num_rejected_tokens, stop_words, token_ids.stride(0),
                stop_words.stride(0) if stop_words is not None else 0,
                stop_words.size(1) if stop_words is not None else 0,
                after, stopped, stop_pos, batch, WIDTH=width, BLOCK_T=triton.next_power_of_2(width), BLOCK_B=block_b)
            return stopped, stop_pos, ARSpecStoppingCriteria(num_appendable_ids=after)

        num_valid_tokens = token_ids.size(1) - num_rejected_tokens
        num_appendable_ids = self.num_appendable_ids - num_valid_tokens
        length_stopped = num_appendable_ids <= 0
        length_stop_pos = torch.clamp_min(self.num_appendable_ids - 1, 0)
        if stop_words is None:
            stop_pos = torch.where(length_stopped, length_stop_pos, -1)
            return length_stopped, stop_pos, ARSpecStoppingCriteria(num_appendable_ids=num_appendable_ids)

        # stop_words is batched and may contain negative padding -1
        valid_stop_words = stop_words >= 0
        # compare per row only for valid stop words
        stop_mask = ((token_ids.unsqueeze(-1) == stop_words.unsqueeze(1))
                     & valid_stop_words.unsqueeze(1)).any(-1)
        stop_word_found, stop_word_pos = stop_mask.max(dim=-1)

        no_stop_pos = token_ids.size(1)
        stop_word_pos = torch.where(stop_word_found, stop_word_pos, no_stop_pos)
        length_stop_pos = torch.where(length_stopped, length_stop_pos, no_stop_pos)
        stop_pos = torch.minimum(stop_word_pos, length_stop_pos)
        stopped = stop_pos < no_stop_pos
        stop_pos = torch.where(stopped, stop_pos, -1)
        stopped_num_appendable_ids = torch.clamp_max(num_appendable_ids, 0)
        num_appendable_ids = torch.where(stopped, stopped_num_appendable_ids, num_appendable_ids)
        return stopped, stop_pos, ARSpecStoppingCriteria(num_appendable_ids=num_appendable_ids)


class ARSpecModelAgentStrategy(ModelAgentStrategy):

    def __init__(self, num_spec_tokens: int):
        self.num_spec_tokens = num_spec_tokens

    def slice_outputs(self, inputs: torch.Tensor, seq_length: torch.LongTensor) -> torch.Tensor:
        """Slice outputs."""
        # batch size == 1
        if len(seq_length) == 1:
            return inputs[-1:]

        if len(seq_length) == inputs.size(0):
            return inputs
        last_idx = seq_length.cumsum(-1) - 1
        return inputs[last_idx]

    def slice_extra_inputs(self, extra_inputs: ARSpecExtraInputs, model_inputs: ModelInputs,
                           model_outputs: dict[str, torch.Tensor], **kwargs) -> ARSpecExtraInputs:
        """Slice outputs."""
        target_logits = model_outputs['logits'][0]
        # AV reads the detached proposal without modifying its tensors.
        # Keep the normal clone behavior on the fixed-width path.
        overrides = dict(proposal=extra_inputs.proposal) if extra_inputs.draft_confidence is not None else {}
        return extra_inputs.clone(
            **overrides,
            target_hidden_states=model_outputs.get('hidden_states'),
            target_position_ids=model_outputs.get('position_ids', None),
            target_inputs_embeds=model_outputs.get('target_inputs_embeds', None),
            target_logits=target_logits,
        )

    def step_sampling_inputs(self, sampling_inputs: SamplingInputs, next_token_ids: torch.Tensor, **kwargs):
        """step."""
        remaining = sampling_inputs.max_ignore_eos
        if remaining is None or remaining > 0:
            sampling_inputs.num_ignore_eos = sampling_inputs.num_ignore_eos - 1
            if remaining is not None:
                sampling_inputs.max_ignore_eos = remaining - 1
                sampling_inputs.has_ignore_eos = remaining > 1

        all_ids = sampling_inputs.all_ids
        if all_ids is not None:
            sampling_inputs.all_ids = torch.cat([all_ids, next_token_ids[:, None]], 1)

        return sampling_inputs

    def make_stopping_criteria(self, seqs: SeqList) -> ARSpecStoppingCriteria:
        """Create stopping criteria."""
        num_appendable = [1 if seq.pd_prompt_tokens is not None else
                          seq.sampling_param.max_new_tokens - seq.num_new_tokens for seq in seqs]
        num_appendable = torch.tensor(num_appendable)
        return ARSpecStoppingCriteria(num_appendable_ids=num_appendable)

    def make_extra_inputs(self, seqs: 'SeqList', model_inputs: 'ModelInputs') -> ExtraInputs:
        """Create extra inputs."""
        if model_inputs.is_decoding:
            tokens = model_inputs.input_ids.reshape(len(seqs), self.num_spec_tokens + 1)
            return ARSpecExtraInputs(output_draft_token_ids=tokens[:, 1:].contiguous(),
                                     num_rejected_tokens=torch.zeros(len(seqs), dtype=torch.long))
        return ARSpecExtraInputs()

    def make_extra_outputs(self, extra_inputs: ARSpecExtraInputs) -> ARSpecExtraOutputs:
        """Create extra outputs."""
        output = ARSpecExtraOutputs(draft_token_ids=extra_inputs.output_draft_token_ids)
        return output

    def post_sampling(self, inputs: 'ModelInputs', logits: torch.Tensor, next_token_ids: torch.LongTensor,
                      extra_inputs: ARSpecExtraInputs):
        """Post sampling."""
        return next_token_ids, extra_inputs

    def make_dummy_next_token(self, inputs: 'ModelInputs', logits: torch.Tensor, extra_inputs: ExtraInputs):
        """Make dummy next token for broadcast."""
        with torch.inference_mode():
            batch_size = inputs.seq_length.size(0)
            next_token_ids = inputs.input_ids.new_zeros(batch_size)
            output_len = self.num_spec_tokens + 1 if inputs.is_decoding else 1
            extra_inputs.next_token_ids = next_token_ids
            extra_inputs.last_token_indices = inputs.seq_length.new_zeros(batch_size)
            extra_inputs.draft_tokens_tp_synced = False
            extra_inputs.output_draft_token_ids = inputs.input_ids.new_zeros((batch_size, self.num_spec_tokens))
            extra_inputs.num_rejected_tokens = inputs.input_ids.new_zeros(batch_size)
            extra_inputs.output_token_ids = inputs.input_ids.new_zeros((batch_size, output_len))
        return next_token_ids, extra_inputs

    @contextmanager
    def broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ARSpecExtraInputs,
                             dist_ctx: DistContext):
        """Pack next_token_ids and verification metadata into one flat int64
        NCCL broadcast."""
        tp_gpu_group = dist_ctx.attn_tp_group.gpu_group
        src_rank = dist.get_global_rank(tp_gpu_group, 0)
        is_src = dist.get_rank(tp_gpu_group) == 0
        stop_pos = extra_inputs.stop_pos
        if stop_pos is None:
            stop_pos = torch.full_like(next_token_ids, -1)
        tensors = (
            next_token_ids,
            extra_inputs.last_token_indices,
            extra_inputs.output_token_ids,
            extra_inputs.num_rejected_tokens,
            stop_pos,
        )
        sizes = [t.numel() for t in tensors]
        if is_src:
            packed = torch.cat([t.reshape(-1).to(torch.int64) for t in tensors], dim=0)
        else:
            packed = torch.empty((sum(sizes),), dtype=torch.int64, device=next_token_ids.device)
        handle = dist.broadcast(packed, src=src_rank, group=tp_gpu_group, async_op=True)
        try:
            yield handle
        finally:
            if handle is not None:
                handle.wait()
            if not is_src:
                s0, s1, s2, s3, _ = sizes
                c0, c1, c2 = s0, s0 + s1, s0 + s1 + s2
                next_token_ids.copy_(packed[:c0].view_as(next_token_ids))
                if (extra_inputs.next_token_ids is not None
                        and extra_inputs.next_token_ids.data_ptr() != next_token_ids.data_ptr()):
                    extra_inputs.next_token_ids.copy_(next_token_ids)
                extra_inputs.last_token_indices.copy_(packed[c0:c1].view_as(extra_inputs.last_token_indices))
                extra_inputs.output_token_ids.copy_(packed[c1:c2].view_as(extra_inputs.output_token_ids))
                extra_inputs.num_rejected_tokens.copy_(packed[c2:c2 + s3].view_as(extra_inputs.num_rejected_tokens))
                extra_inputs.stop_pos = packed[c2 + s3:].view_as(next_token_ids)

    @contextmanager
    def post_broadcast(self, extra_inputs: ARSpecExtraInputs, dist_ctx: DistContext):
        """Broadcast draft token ids unless this proposal already synchronized
        them."""
        if getattr(extra_inputs, 'draft_tokens_tp_synced', False) is True:
            extra_inputs.draft_tokens_tp_synced = False
            yield
            return
        tp_gpu_group = dist_ctx.attn_tp_group.gpu_group
        rank = dist.get_global_rank(tp_gpu_group, 0)
        handle = dist.broadcast(extra_inputs.output_draft_token_ids, src=rank, group=tp_gpu_group, async_op=True)
        try:
            yield
        finally:
            handle.wait()
