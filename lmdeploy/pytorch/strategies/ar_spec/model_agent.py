# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.distributed as dist
from torch.profiler import record_function

from lmdeploy.pytorch.disagg.conn.protocol import PDProposal
from lmdeploy.pytorch.distributed import DistContext
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence, VerificationLayout
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal

from ..ar.model_agent import ARStoppingCriteria
from ..base.model_agent import ExtraInputs, ExtraOutputs, ModelAgentStrategy

SeqList = list[SchedulerSequence]


def _num_appendable(seq: SchedulerSequence) -> int:
    return 1 if seq.pd_prompt_tokens is not None else seq.sampling_param.max_new_tokens - seq.num_new_tokens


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

    # Only a PD import carries these tensors through the CPU/device boundary.
    pd_candidate_ids: torch.Tensor | None = None
    pd_candidate_probs: torch.Tensor | None = None
    pd_remaining: tuple[int, ...] | None = None
    proposal: CandidateProposal | None = None
    # The owner retains confidence with each proposal. The layout only
    # describes this round, and must not survive a merge or reindex.
    draft_features: torch.Tensor | None = None
    draft_confidence: DraftConfidence | None = None
    verification_layout: VerificationLayout | None = None

    # draft model outputs
    output_draft_token_ids: torch.Tensor = None
    num_rejected_tokens: torch.Tensor = None
    output_token_ids: torch.Tensor = None
    logprobs: Any = None
    # Owner-only matchers resolved before the AV vote, consumed in this round.
    verification_processors: dict | None = None

    def __repr__(self):
        return (f'ARSpecExtraInputs(next_token_ids={self.next_token_ids}, '
                f'output_draft_token_ids={self.output_draft_token_ids}, '
                f'last_token_indices={self.last_token_indices}, '
                f'num_rejected_tokens={self.num_rejected_tokens}, '
                f'output_token_ids={self.output_token_ids})')

    def restore_pd(self, inputs, sequence_ids, policy):
        """Bind imported q to local request identities before the first budget
        vote."""
        anchors = inputs.input_ids.reshape(len(sequence_ids), -1)[:, 0]
        self.proposal = CandidateProposal(
            self.pd_candidate_ids, self.pd_candidate_probs, self.output_draft_token_ids,
            anchors, inputs.history_lengths, torch.ones_like(anchors, dtype=torch.bool), sequence_ids)
        self.pd_candidate_ids = self.pd_candidate_probs = None
        if policy is not None:
            predicted = policy.estimator.predict(self.draft_features)
            remaining = torch.tensor(self.pd_remaining, device='cpu')
            self.draft_confidence = DraftConfidence.publish(predicted, remaining, policy.step)
            self.pd_remaining = None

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
        return ARSpecExtraInputs(
            output_draft_token_ids=torch.cat([self.output_draft_token_ids, other.output_draft_token_ids]),
            num_rejected_tokens=torch.cat([self.num_rejected_tokens, other.num_rejected_tokens]),
            proposal=proposal, draft_features=features, draft_confidence=confidence)

    def update(self, delta: 'ModelInputsDelta'):
        """Reindex retained predictions with their request and conditional
        proposal."""
        return self.select_rows(delta.indices, getattr(delta, 'indice_cpu', None))

    def select_rows(self, indices, cpu_indices=None):
        return ARSpecExtraInputs(
            output_draft_token_ids=self.output_draft_token_ids[indices],
            num_rejected_tokens=self.num_rejected_tokens[indices],
            output_token_ids=self.output_token_ids[indices] if self.output_token_ids is not None else None,
            proposal=self.proposal.select(indices) if self.proposal is not None else None,
            draft_features=self.draft_features[indices] if self.draft_features is not None else None,
            draft_confidence=(self.draft_confidence.select(indices, cpu_indices)
                              if self.draft_confidence is not None else None))


@dataclass
class ARSpecExtraOutputs(ExtraOutputs):
    """ARSpec extra outputs."""
    # output the draft tokens to seq only for last loop step
    draft_token_ids: torch.Tensor = None
    pd_candidate_ids: torch.Tensor | None = None
    pd_candidate_probs: torch.Tensor | None = None
    pd_features: torch.Tensor | None = None

    def pd_proposal(self, index):
        if self.pd_candidate_ids is None:
            return None
        return PDProposal(candidate_ids=self.pd_candidate_ids[index].tolist(),
                          candidate_probs=self.pd_candidate_probs[index].tolist(),
                          features=self.pd_features[index].tolist() if self.pd_features is not None else None)

    def __repr__(self):
        return (f'ARSpecExtraOutputs(draft_token_ids={self.draft_token_ids})')


@dataclass
class ARSpecStoppingCriteria(ARStoppingCriteria):
    num_appendable_ids: torch.Tensor

    def clone(self):
        """clone."""
        return ARSpecStoppingCriteria(num_appendable_ids=self.num_appendable_ids)

    def merge(self, other: 'ARSpecStoppingCriteria'):
        """Merge two stopping criteria."""
        new_num_appendable = torch.cat([self.num_appendable_ids, other.num_appendable_ids], dim=0)
        return ARSpecStoppingCriteria(num_appendable_ids=new_num_appendable)

    def update(self, delta: ModelInputsDelta):
        """Update stopping criteria."""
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
        sampling_inputs.num_ignore_eos = sampling_inputs.num_ignore_eos - 1

        all_ids = sampling_inputs.all_ids
        if all_ids is not None:
            sampling_inputs.all_ids = torch.cat([all_ids, next_token_ids[:, None]], 1)

        return sampling_inputs

    def make_stopping_criteria(self, seqs: SeqList) -> ARSpecStoppingCriteria:
        """Create stopping criteria."""
        num_appendable = torch.tensor([_num_appendable(seq) for seq in seqs])
        return ARSpecStoppingCriteria(num_appendable_ids=num_appendable)

    def make_extra_inputs(self, seqs: 'SeqList', model_inputs: 'ModelInputs') -> ExtraInputs:
        """Create extra inputs."""
        if model_inputs.is_decoding:
            tokens = model_inputs.input_ids.reshape(len(seqs), self.num_spec_tokens + 1)
            extra = ARSpecExtraInputs(output_draft_token_ids=tokens[:, 1:].contiguous(),
                                      num_rejected_tokens=torch.zeros(len(seqs), dtype=torch.long))
            rows = [getattr(seq, 'pd_proposal', None) for seq in seqs]
            if any(row is not None for row in rows):
                if any(row is None for row in rows):
                    raise ValueError('Missing PD proposal in DFlash2 batch.')
                adaptive = rows[0].features is not None
                if any((row.features is not None) != adaptive for row in rows):
                    raise ValueError('Mixed PD verification modes in DFlash2 batch.')
                extra.pd_candidate_ids = torch.tensor([row.candidate_ids for row in rows], dtype=torch.long)
                extra.pd_candidate_probs = torch.tensor([row.candidate_probs for row in rows], dtype=torch.float32)
                if adaptive:
                    extra.draft_features = torch.tensor([row.features for row in rows], dtype=torch.float32)
                    # A tuple stays on the host when the batch moves to the model device.
                    extra.pd_remaining = tuple(_num_appendable(seq) for seq in seqs)
            return extra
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
            extra_inputs.output_draft_token_ids = inputs.input_ids.new_zeros((batch_size, self.num_spec_tokens))
            extra_inputs.num_rejected_tokens = inputs.input_ids.new_zeros(batch_size)
            extra_inputs.output_token_ids = inputs.input_ids.new_zeros((batch_size, output_len))
        return next_token_ids, extra_inputs

    @contextmanager
    def broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ARSpecExtraInputs,
                             dist_ctx: DistContext):
        """Broadcast next token ids and extra inputs."""
        tp_gpu_group = dist_ctx.attn_tp_group.gpu_group
        rank = dist.get_global_rank(tp_gpu_group, 0)
        dist.broadcast(next_token_ids, src=rank, group=tp_gpu_group, async_op=next_token_ids.is_cuda)
        handle = extra_inputs.broadcast(src=rank, group=tp_gpu_group, async_op=True)
        yield
        handle.wait()

    @contextmanager
    def post_broadcast(self, extra_inputs: ARSpecExtraInputs, dist_ctx: DistContext):
        """Broadcast draft token ids after draft forward."""
        tp_gpu_group = dist_ctx.attn_tp_group.gpu_group
        rank = dist.get_global_rank(tp_gpu_group, 0)
        handle = dist.broadcast(extra_inputs.output_draft_token_ids, src=rank, group=tp_gpu_group, async_op=True)
        yield
        handle.wait()
