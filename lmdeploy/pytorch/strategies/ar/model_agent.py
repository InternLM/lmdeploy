# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.profiler import record_function

from lmdeploy.pytorch.distributed import DistContext
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.model_agent import ExtraInputs, ExtraOutputs, ModelAgentStrategy, StoppingCriteria

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


SeqList = list[SchedulerSequence]


@dataclass
class ARExtraInputs(ExtraInputs):
    """Ar extra inputs."""


@dataclass
class ARExtraOutputs(ExtraOutputs):
    """Ar extra outputs."""


if triton is not None:
    @triton.jit
    def _ar_stopping_step_kernel(
        appendable_ptr,
        tok_ptr,
        sw_ptr,
        sw_stride,
        num_sw_cols,
        out_appendable_ptr,
        out_stopped_ptr,
        out_stop_pos_ptr,
        batch_size,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = offs < batch_size
        rem = tl.load(appendable_ptr + offs, mask=mask, other=0) - 1
        tok = tl.load(tok_ptr + offs, mask=mask, other=0)
        sw_hit = tl.zeros((BLOCK_B,), dtype=tl.int1)
        for col in range(0, num_sw_cols):
            sw = tl.load(sw_ptr + offs * sw_stride + col, mask=mask, other=-1)
            sw_hit = sw_hit | (tok == sw)
        stopped = (rem <= 0) | sw_hit
        new_rem = tl.where(sw_hit & (rem > 0), 0, rem)
        tl.store(out_appendable_ptr + offs, new_rem, mask=mask)
        tl.store(out_stopped_ptr + offs, stopped, mask=mask)
        tl.store(out_stop_pos_ptr + offs, tl.zeros((BLOCK_B,), dtype=rem.dtype), mask=mask)


@dataclass
class ARStoppingCriteria(StoppingCriteria):
    num_appendable_ids: torch.Tensor

    def clone(self):
        """clone."""
        return ARStoppingCriteria(num_appendable_ids=self.num_appendable_ids.clone())

    def merge(self, other: 'ARStoppingCriteria'):
        """Merge two stopping criteria."""
        new_num_appendable = torch.cat([self.num_appendable_ids, other.num_appendable_ids], dim=0)
        return ARStoppingCriteria(num_appendable_ids=new_num_appendable)

    def select_rows(self, rows):
        return ARStoppingCriteria(num_appendable_ids=self.num_appendable_ids[rows])

    def update(self, delta: ModelInputsDelta):
        """Update stopping criteria."""
        if delta.is_identity and delta.indices is None:
            return self
        indices = delta.indices
        new_num_appendable = self.num_appendable_ids[indices]
        return ARStoppingCriteria(num_appendable_ids=new_num_appendable)

    @record_function('stopping_criteria')
    def step(self,
             token_ids: torch.Tensor,
             stop_words: torch.Tensor,
             inputs: ModelInputs | None = None,
             extra_inputs: ARExtraInputs | None = None):
        """Check whether to stop generation."""
        remaining = self.num_appendable_ids
        batch = remaining.numel()
        if (triton is not None and remaining.is_cuda and batch and token_ids.ndim == 1
                and remaining.shape == token_ids.shape and remaining.is_contiguous()
                and token_ids.is_contiguous() and token_ids.device == remaining.device
                and (stop_words is None or (stop_words.device == token_ids.device and stop_words.ndim == 2
                                            and stop_words.size(0) == batch and stop_words.stride(1) == 1))):
            after = torch.empty_like(remaining)
            stopped = torch.empty_like(remaining, dtype=torch.bool)
            stop_pos = torch.empty_like(remaining)
            block_b = 64
            _ar_stopping_step_kernel[(triton.cdiv(batch, block_b),)](
                remaining, token_ids, token_ids if stop_words is None else stop_words,
                stop_words.stride(0) if stop_words is not None else 0,
                stop_words.size(1) if stop_words is not None else 0,
                after, stopped, stop_pos, batch, BLOCK_B=block_b)
            return stopped, stop_pos, ARStoppingCriteria(num_appendable_ids=after)

        num_appendable_ids = self.num_appendable_ids - 1
        stopped = num_appendable_ids <= 0
        stop_pos = torch.zeros_like(num_appendable_ids)
        if stop_words is not None:
            sw_stopped = (token_ids[:, None] == stop_words).any(1)
            stopped = stopped | sw_stopped
            one_ids = torch.clamp_max(num_appendable_ids, 0)
            num_appendable_ids = torch.where(sw_stopped, one_ids, num_appendable_ids)

        new_stopping = ARStoppingCriteria(num_appendable_ids=num_appendable_ids)
        return stopped, stop_pos, new_stopping


class ARModelAgentStrategy(ModelAgentStrategy):

    def slice_outputs(self, inputs: torch.Tensor, seq_length: torch.LongTensor) -> torch.Tensor:
        """Slice outputs."""
        # batch size == 1
        if len(seq_length) == 1:
            return inputs[-1:]

        if len(seq_length) == inputs.size(0):
            return inputs
        last_idx = seq_length.cumsum(-1) - 1
        return inputs[last_idx]

    def slice_extra_inputs(self, extra_inputs: ARExtraInputs, model_inputs: ModelInputs,
                           model_outputs: dict[str, torch.Tensor], **kwargs) -> ARExtraInputs:
        """Slice outputs."""
        return extra_inputs

    @record_function('step_sampling_inputs')
    def step_sampling_inputs(self, sampling_inputs: SamplingInputs, next_token_ids: torch.Tensor, **kwargs):
        """step."""
        max_ignore_eos = sampling_inputs.max_ignore_eos
        if max_ignore_eos is None or max_ignore_eos > 0:
            sampling_inputs.num_ignore_eos = sampling_inputs.num_ignore_eos - 1
            if max_ignore_eos is not None:
                sampling_inputs.max_ignore_eos = max(0, max_ignore_eos - 1)
                sampling_inputs.has_ignore_eos = sampling_inputs.max_ignore_eos > 0
        if sampling_inputs.random_offsets is not None:
            # random offset is used to generate random numbers for multinomial sampling
            # so we need to increase it by 1 at each step
            sampling_inputs.random_offsets += 1

        all_ids = sampling_inputs.all_ids
        if all_ids is not None:
            sampling_inputs.all_ids = torch.cat([all_ids, next_token_ids[:, None]], 1)

        return sampling_inputs

    def make_stopping_criteria(self, seqs: SeqList) -> ARStoppingCriteria:
        """Create stopping criteria."""
        num_appendable = [1 if seq.pd_prompt_tokens is not None else
                          seq.sampling_param.max_new_tokens - seq.num_new_tokens for seq in seqs]
        num_appendable = torch.tensor(num_appendable)
        return ARStoppingCriteria(num_appendable_ids=num_appendable)

    def make_extra_inputs(self, seqs: 'SeqList', model_inputs: 'ModelInputs') -> ExtraInputs:
        """Create extra inputs."""
        return ARExtraInputs()

    def make_extra_outputs(self, extra_inputs: ARExtraInputs) -> ARExtraOutputs:
        """Create extra outputs."""
        return ARExtraOutputs()

    def post_sampling(self, inputs: 'ModelInputs', logits: torch.Tensor, next_token_ids: torch.LongTensor,
                      extra_inputs: ARExtraInputs):
        """Post sampling."""
        return next_token_ids, extra_inputs

    @contextmanager
    def broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ExtraInputs, dist_ctx: DistContext):
        """Broadcast next token ids and extra inputs."""
        tp_gpu_group = dist_ctx.attn_tp_group.gpu_group
        rank = dist.get_global_rank(tp_gpu_group, 0)
        handle = dist.broadcast(next_token_ids, src=rank, group=tp_gpu_group, async_op=True)
        yield
        handle.wait()
