# Copyright (c) OpenMMLab. All rights reserved.
"""Vocabulary-parallel Markov draws and owner-only proposal probabilities."""
import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.dspark import DSparkOpsBuildSpec


def _unshard(out, gathered):
    """Transpose directly into caller storage without a full contiguous
    temporary."""
    shard = gathered.size(-1)
    full, tail = divmod(out.size(-1), shard)
    if full:
        out[..., :full * shard].unflatten(-1, (full, shard)).copy_(gathered[:full].movedim(0, 2))
    if tail:
        out[..., full * shard:].copy_(gathered[full, ..., :tail])


class ShardedProposal:
    """One sequential draw per position, followed by a single batched
    normalization."""

    def __init__(self, model, head, ids, temperature, greedy, want_probs):
        self.batch, self.steps = ids.shape
        self.head = head
        self.model = model
        self._dspark_ops = getattr(model, '_dspark_ops', None)
        if self._dspark_ops is None:
            self._dspark_ops = get_backend().build_op(DSparkOpsBuildSpec())
        self.shard = head.vocab_size_padded  # ParallelLMHead already divided by TP.
        if isinstance(temperature, torch.Tensor):
            self.temp = temperature.float().expand(self.batch).contiguous()
        else:
            self.temp = torch.full((self.batch,), temperature, dtype=torch.float32, device=ids.device)
        self.greedy = None if greedy is None else greedy.expand(self.batch).contiguous()
        if self.temp.device != ids.device or (greedy is not None and greedy.device != ids.device):
            raise ValueError('Sampling policies must be on the proposal device.')
        self.seed = model._proposal_seed
        self.counter = model._proposal_counter
        model._proposal_counter += self.steps
        self.packed = ids.new_empty(self.batch)
        self.row_max = model._sampling_buffer('_proposal_row_max', self.batch, 1, ids.device).view(self.batch)
        self.z = self.maximum = self.mass = None
        if want_probs:
            self.z = model._sampling_buffer('_proposal_z', self.batch * self.steps, self.shard, ids.device)
            self.maximum = self.z.new_empty(ids.shape)
            self.mass = torch.empty_like(self.maximum)

    def draw(self, base, bias, step, start, valid):
        """Sample a sharded Markov draft token and accumulate global
        statistics."""
        if not valid:
            self.row_max.fill_(-torch.inf)
        else:
            self._dspark_ops.sharded_row_max(base, bias, self.row_max, valid)
        if self.head.all_reduce:
            dist.all_reduce(self.row_max, op=dist.ReduceOp.MAX, group=self.head.tp_group)
        if not valid:
            self.packed.zero_()
            if self.z is not None:
                self.maximum[:, step].fill_(-torch.inf)
                self.mass[:, step].zero_()
        else:
            self._dspark_ops.sharded_gumbel_draw(
                base, bias, self.temp, self.greedy, self.packed, self.z, self.maximum, self.mass,
                self.seed, self.counter + step, step, start, valid, self.shard, self.steps,
                row_max=self.row_max,
            )
        return self.packed

    def probabilities(self, valid, out):
        """Return normalized dense draft probabilities for rejection
        sampling."""
        if self.z is None:
            return None
        head = self.head
        maximum = self.maximum
        if head.all_reduce:
            maximum = maximum.clone()
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=head.tp_group)
            self.mass.mul_(self.maximum.sub_(maximum).exp_())
            dist.all_reduce(self.mass, op=dist.ReduceOp.SUM, group=head.tp_group)
        self._dspark_ops.sharded_normalize(self.z, maximum, self.mass, self.shard, valid, self.batch * self.steps)
        local = self.z.view(self.batch, self.steps, self.shard)
        gathered = None
        if head.all_reduce:
            if head.rank == 0:
                # Only the owner needs a receive buffer. View the active prefix
                # before splitting by rank so smaller batches remain contiguous.
                buf = self.model._sampling_buffer('_proposal_gather', head.tp * self.batch * self.steps,
                                                  self.shard, local.device)
                gathered = buf.view(head.tp, *local.shape)
            dist.gather(local, list(gathered.unbind()) if gathered is not None else None,
                        dst=dist.get_global_rank(head.tp_group, 0), group=head.tp_group)
            if gathered is None:
                return None
        shape = (self.batch, self.steps, head.vocab_size)
        if out is None or any(actual < required for actual, required in zip(out.shape, shape)):
            out = local.new_empty(shape)
        else:
            out = out[:self.batch, :self.steps, :head.vocab_size]
        if gathered is None:
            out.copy_(local[..., :valid])
        else:
            _unshard(out, gathered)
        return out
