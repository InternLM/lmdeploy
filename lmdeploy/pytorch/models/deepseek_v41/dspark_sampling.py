# Copyright (c) OpenMMLab. All rights reserved.
"""Vocabulary-parallel Markov draws and owner-only proposal probabilities."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['counter', 'step', 'seed'])
def _gumbel_kernel(Base, Bias, Temp, Greedy, Packed, Z, Max, Sum, seed, counter, step,
                    base_stride, bias_stride, start, valid, shard, steps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    temp = tl.maximum(tl.load(Temp + row).to(tl.float32), 1.e-5)
    index = row * steps + step
    maximum = -float('inf')
    mass = 0.
    best = tl.full((), 0, tl.int64)
    for off in range(0, valid, BLOCK):
        ids = off + tl.arange(0, BLOCK)
        live = ids < valid
        base = tl.load(Base + row * base_stride + ids, live, 0.).to(tl.float32)
        bias = tl.load(Bias + row * bias_stride + ids, live, 0.).to(tl.float32)
        logits = base + bias
        z = tl.where(live, logits / temp, -float('inf'))
        if Z is not None:
            tl.store(Z + index * shard + ids, z, live)
            # Online softmax statistics exclude noise, padding and masked tiles.
            new_max = tl.maximum(maximum, tl.max(z, 0))
            origin = tl.where(new_max == -float('inf'), 0., new_max)
            mass = mass * tl.exp(maximum - origin) + tl.sum(tl.exp(z - origin), 0)
            maximum = new_max

        # Counter space is disjoint from verification and AR. Global IDs make
        # the same draw independent of tensor-parallel partition boundaries.
        bits, _, _, _ = tl.philox(seed, (start + ids).to(tl.uint32), row.to(tl.uint32),
                                 counter.to(tl.uint32), (counter.to(tl.uint64) >> 32).to(tl.uint32))
        u = tl.minimum((bits.to(tl.float32) + .5) * 2.3283064365386963e-10, 1. - 5.960464477539063e-8)
        score = z - tl.log(-tl.log(u))
        if Greedy is not None:
            score = tl.where(tl.load(Greedy + row), logits, score)
        value, col = tl.max(tl.where(live, score, -float('inf')), 0, return_indices=True)
        # Monotone float ordering, including signed zeros. MAX breaks ties by
        # the lowest global ID, both within the shard and across TP ranks.
        i = tl.where(value == 0., 0., value).to(tl.int32, bitcast=True)
        ordered = tl.where(i < 0, (~i).to(tl.int64), i.to(tl.int64) + 0x80000000)
        packed = (ordered << 24) | (0xFFFFFF - (start + off + col)).to(tl.int64)
        best = tl.maximum(best, packed)
    tl.store(Packed + row, best)
    if Z is not None:
        tl.store(Max + index, maximum)
        tl.store(Sum + index, mass)


@triton.jit
def _normalize_kernel(Z, Max, Sum, shard, valid, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptr = Z + row * shard + cols
    z = tl.load(ptr, cols < valid, -float('inf'))
    # Keeping the normalizer split avoids losing log(sum) for large logits.
    p = tl.exp(z - tl.load(Max + row)) / tl.load(Sum + row)
    tl.store(ptr, tl.where(cols < valid, p, 0.), cols < shard)


def _unshard(out, gathered):
    """Transpose directly into caller storage without a full contiguous temporary."""
    shard = gathered.size(-1)
    full, tail = divmod(out.size(-1), shard)
    if full:
        out[..., :full * shard].unflatten(-1, (full, shard)).copy_(gathered[:full].movedim(0, 2))
    if tail:
        out[..., full * shard:].copy_(gathered[full, ..., :tail])


class ShardedProposal:
    """One sequential draw per position, followed by a single batched normalization."""

    def __init__(self, model, head, ids, temperature, greedy, want_probs):
        self.batch, self.steps = ids.shape
        self.head = head
        self.model = model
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
        self.z = self.maximum = self.mass = None
        if want_probs:
            self.z = model._sampling_buffer('_proposal_z', self.batch * self.steps, self.shard, ids.device)
            self.maximum = self.z.new_empty(ids.shape)
            self.mass = torch.empty_like(self.maximum)

    def draw(self, base, bias, step, start, valid):
        if not valid:
            self.packed.zero_()
            if self.z is not None:
                self.maximum[:, step].fill_(-torch.inf)
                self.mass[:, step].zero_()
        else:
            _gumbel_kernel[(self.batch,)](
                base, bias, self.temp, self.greedy, self.packed, self.z, self.maximum, self.mass,
                self.seed, self.counter + step, step, base.stride(0), bias.stride(0), start, valid,
                self.shard, self.steps, BLOCK=4096, num_warps=8)
        return self.packed

    def probabilities(self, valid, out):
        if self.z is None:
            return None
        head = self.head
        maximum = self.maximum
        if head.all_reduce:
            maximum = maximum.clone()
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=head.tp_group)
            self.mass.mul_(self.maximum.sub_(maximum).exp_())
            dist.all_reduce(self.mass, op=dist.ReduceOp.SUM, group=head.tp_group)
        _normalize_kernel[(self.batch * self.steps, triton.cdiv(self.shard, 1024))](
            self.z, maximum, self.mass, self.shard, valid, BLOCK=1024)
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
