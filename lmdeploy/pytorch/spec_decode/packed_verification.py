# Copyright (c) OpenMMLab. All rights reserved.
"""Per-replica Adaptive Verification for a fixed DFlash2 draft block.

The host chooses the *number* of slots using delayed predictions. Device predictions from the current drafts decide
which prefixes fill those slots. See vllm-project/vllm@d1fcf9bb, v1/worker/gpu/spec_decode.
"""
from dataclasses import dataclass

import numpy as np
import torch


def capture_sizes(batches, width):
    """Token buckets for a packed target.

    The draft keeps its batch buckets.
    """
    return sorted({batch * length for batch in batches for length in range(1, width + 1)})


def padded_tokens(sizes, tokens):
    """Smallest full graph accommodating all of the replica's queries."""
    for size in sizes:
        if size >= tokens:
            return size
    raise ValueError(f'No packed target graph for {tokens} queries.')


def packed_graph_shape(batches, batch, tokens, width):
    """Return the shared request and token capacities of one packed replay.

    Recurrent banks scale with requests, not attention queries. Keep at most one graph per mean query length for each
    existing request bucket.
    """
    capacity = padded_tokens(batches, batch)
    if not batch <= tokens <= batch * width:
        raise ValueError(f'Invalid packed shape for {batch} requests and {tokens} queries.')
    physical = (tokens + capacity - 1) // capacity * capacity
    return capacity, physical


class AcceptanceEstimator:
    """Online, position-dependent logistic fit on the proposal owner's
    device."""

    REFIT_INTERVAL = 100
    L2 = 1e-3
    DAMPING = 50.

    def __init__(self, width, device):
        self.slope = torch.full((), .5, device=device, dtype=torch.float32)
        self.bias = self.slope.new_full((width,), -.2)
        self.stats = self.slope.new_zeros(6, width)
        self.positions = torch.arange(width, device=device)
        self.steps = 0

    def predict(self, features):
        """Save predictions at draft time, before the next parameter update."""
        predicted = torch.sigmoid(features.float() * self.slope + self.bias)
        return predicted.masked_fill(~features.isfinite(), 0.)

    def step(self, features=None, predicted=None, verified=None, accepted=None):
        """Accumulate labels up to and including the first actual rejection.

        No labels on prefill or on stopped, padded, and anchor-only rows.
        """
        if features is not None:
            pos = self.positions
            seen = (pos < verified[:, None]) & (pos <= accepted[:, None]) & features.isfinite()
            x = torch.where(seen, features, 0.)
            weight = torch.where(seen, predicted * (1. - predicted), 0.)
            residual = torch.where(seen, (pos < accepted[:, None]).float() - predicted, 0.)
            rows = (weight*x*x, weight*x, weight, residual*x, residual, seen.float())
            self.stats.add_(torch.stack(rows).sum(1))
        self.steps += 1
        if self.steps == self.REFIT_INTERVAL:
            self._refit()
            self.steps = 0

    def _refit(self):
        # Solve the arrowhead normal equations by eliminating the diagonal
        # intercept block. Damping is per coefficient, including rare suffixes.
        xx, xb, bb, gx, gb, count = self.stats
        bb = bb + self.L2
        n = count.sum()
        step = (gx.sum() - (xb * gb / bb).sum()) / (xx.sum() + self.L2 - (xb.square() / bb).sum())
        step = step * (n / (n + self.DAMPING))
        step = torch.where(step.isfinite() & (step + self.slope >= 0.), step, 0.)
        delta = (gb - xb * step) / bb * (count / (count + self.DAMPING))
        self.slope.add_(step)
        self.bias.add_(torch.where(delta.isfinite(), delta, 0.))
        self.stats.zero_()


@dataclass
class DraftConfidence:
    """Carry exact predictions with q across reorders and prefill merges.

    CPU rows carry the previous prediction, available drafts and generation step. A fresh request has a prior of one. A
    gap (e.g. an intervening prefill) makes even the newest prediction eligible for the host budget.
    """

    current: torch.Tensor
    host: torch.Tensor
    ready: object = None

    @staticmethod
    def stage(prior, remaining, step):
        """Queue the next host budget as soon as rejection determines the
        remaining lengths."""
        batch, width = prior.shape
        # Reserve a target/bonus token. The stopping criteria also set
        # remaining <= 0 on an earlier EOS, including in prefetched rows.
        row = prior.new_empty((batch, width + 2))
        row[:, :width] = prior
        row[:, width] = (remaining - 1).clamp(0, width)
        row[:, width + 1] = step
        if not prior.is_cuda:
            return row, None
        host = torch.empty_like(row, device='cpu', pin_memory=True)
        host.copy_(row, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return host, event

    @classmethod
    def publish(cls, predicted, remaining, step, last=None, staged=None):
        if staged is None:
            prior = torch.ones_like(predicted) if last is None else last.current
            staged = cls.stage(prior, remaining, step)
        return cls(predicted, *staged)

    def read(self):
        if self.ready is not None:
            self.ready.synchronize()
            self.ready = None
        return self.host.numpy()

    def budget_inputs(self, step):
        row = self.read()
        stale = row[:, :-2]
        # Only an intervening prefill (or other gap) makes newer predictions
        # eligible. Ordinary consecutive steps never wait for the draft.
        gap = row[:, -1] < step - 1
        if gap.any():
            stale = stale.copy()
            stale[gap] = self.current.detach().cpu().numpy()[gap]
        return stale, row[:, -2].astype(np.int64)

    def select(self, indices, cpu_indices=None):
        if indices is Ellipsis:
            return self
        if cpu_indices is None:
            cpu_indices = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
        host = self.read()[cpu_indices]
        return DraftConfidence(self.current[indices], torch.from_numpy(host))

    def merge(self, other):
        host = np.concatenate((self.read(), other.read()))
        return DraftConfidence(torch.cat((self.current, other.current)), torch.from_numpy(host))


def cost_table(samples, limit, graph_limit, minimum=1e-6):
    """Map batch sizes (draft) or token counts (verify) to execution costs."""
    points = sorted(samples.items())
    if not points or points[0][0] <= 0 or not np.isfinite([t for _, t in points]).all():
        raise ValueError('Adaptive verification needs finite warmup measurements.')
    sizes, times = np.asarray(points, dtype=np.float64).T
    times = np.maximum.accumulate(times)
    lengths = np.arange(limit + 1)
    result = times[np.searchsorted(sizes, lengths).clip(max=len(points) - 1)]
    eager = sizes > graph_limit
    # A zero graph limit means every measured size runs eagerly.
    if eager.any():
        above = lengths > graph_limit
        result[above] = np.interp(lengths[above], sizes[eager], times[eager])
    if len(points) > 1:
        slope = (times[-1] - times[-2]) / (sizes[-1] - sizes[-2])
        result += (lengths - sizes[-1]).clip(min=0) * slope
    return result.clip(min=minimum)


def choose_budget(stale, available, draft_ms, verify_ms):
    """Maximize expected committed tokens per ms for a single packed launch."""
    batch, width = stale.shape
    survival = np.cumprod(stale, axis=1, dtype=np.float64)
    scores = np.sort(survival[np.arange(width) < available[:, None]])[::-1]
    gain = np.empty(scores.size + 1)
    gain[0] = 0.
    np.cumsum(scores, out=gain[1:])
    costs = draft_ms[batch] + verify_ms[batch:batch + gain.size]
    return int(np.argmax((batch + gain) / costs))


def allocate_prefixes(current, available, budget):
    """Admit the globally best survival scores.

    Equal scores favor row order.
    """
    batch, width = current.shape
    if budget == 0:
        return available.new_zeros(batch)
    if budget == batch * width:
        return available
    valid = torch.arange(width, device=current.device) < available[:, None]
    survival = current.float().cumprod(-1).masked_fill(~valid, -1.)
    # A stable sort also orders ties within a request by position. Since
    # survival cannot increase, the admitted positions form a prefix.
    order = survival.flatten().argsort(descending=True, stable=True)
    admitted = torch.zeros_like(order)
    admitted.scatter_(0, order[:budget], 1)
    return admitted.view(batch, width).sum(-1)


@dataclass
class VerificationLayout:
    """Device indices for one packed target call and its fixed-width
    consumers."""

    verified: torch.Tensor
    offsets: torch.Tensor
    rows: torch.Tensor
    columns: torch.Tensor
    flat_indices: torch.Tensor
    restore: torch.Tensor

    @classmethod
    def build(cls, verified, width, tokens):
        lengths = verified + 1
        ends = lengths.cumsum(0)
        offsets = torch.cat((ends.new_zeros(1), ends))
        indices = torch.arange(tokens, device=verified.device)
        rows = torch.searchsorted(ends, indices, right=True)
        columns = indices - offsets[rows]
        # Repeat the real bonus position for unused logits (never a neighbor).
        cols = torch.arange(width, device=verified.device)
        restore = offsets[:-1, None] + torch.minimum(cols, verified[:, None])
        return cls(verified, offsets, rows, columns, rows * width + columns, restore)

    @property
    def full(self):
        """All requests verify the whole block.

        This is known from host shapes.
        """
        return self.flat_indices.numel() == self.restore.numel()

    def pack_tokens(self, tensor):
        """An uncut batch or a single admitted prefix is already in order."""
        if self.full:
            return tensor
        if self.verified.numel() == 1:
            return tensor[:, :self.flat_indices.numel()]
        return tensor.index_select(1, self.flat_indices)

    def pack(self, inputs):
        """Keep per-request state identities.

        Pack only the query-token axis.
        """
        ids = self.pack_tokens(inputs.input_ids)
        history = inputs.history_lengths[self.rows] + self.columns
        if inputs.target_position_ids is not None:
            positions = self.pack_tokens(inputs.target_position_ids)
        else:
            positions = history[None]
        # Each attention row sees exactly its own causal end position. KV
        # writes to the shared pages address distinct token offsets.
        adapters = inputs.local_adapter_ids
        return inputs.clone(input_ids=ids,
                            seq_length=torch.ones_like(self.rows),
                            history_lengths=history,
                            block_offsets=inputs.block_offsets.index_select(0, self.rows),
                            num_ignored_history=inputs.num_ignored_history[self.rows],
                            local_adapter_ids=adapters[self.rows] if adapters is not None else None,
                            max_q_seqlen=1,
                            target_position_ids=positions,
                            packed_q_lengths=self.verified + 1)


@dataclass
class PackedState:
    """Adapt packed attention rows to the existing indexed KDA and KPool APIs.

    Only the recurrent primitive has a dense time axis. A trailing entry always has destination -1. All projections,
    attention, MoE and target logits stay on the packed token axis.
    """

    q_lengths: torch.Tensor
    kv_lengths: torch.Tensor
    offsets: torch.Tensor
    blocks: torch.Tensor
    expand: torch.Tensor
    compact: torch.Tensor

    @classmethod
    def build(cls, tokens, lengths, attention, bank):
        from dataclasses import replace

        batch, width = bank.output_state_ids.shape
        if lengths.shape != (batch,) or tokens > batch * width or bank.runtime_is_auxiliary:
            raise ValueError('Packed verification requires indexed per-request state banks.')
        ends = lengths.cumsum(0)
        offsets = torch.cat([ends.new_zeros(1), ends])
        starts = offsets[:-1].clamp_max(tokens - 1)
        # The anchor's causal length is history + 1. Ignore padded requests.
        kv = attention.kv_seqlens.index_select(0, starts) + lengths - 1
        kv = torch.where(lengths > 0, kv, 0)
        blocks = attention.block_offsets.index_select(0, starts)
        steps = torch.arange(width, device=lengths.device)
        active = steps < lengths[:, None]
        dest = bank.output_state_ids.masked_fill(~active, -1)
        expand = torch.where(active, starts[:, None] + steps, 0).flatten()
        slots = torch.arange(tokens, device=lengths.device)
        row = torch.searchsorted(ends, slots, right=True).clamp_max(batch - 1)
        compact = torch.where(slots < ends[-1], row * width + slots - starts[row], 0)
        return cls(lengths, kv, offsets, blocks, expand, compact), replace(bank, output_state_ids=dest)

    def kpool_inputs(self, key, score):
        """The raw-ring API reads only the packed prefix via offsets."""
        pad = self.expand.numel() - key.size(0)
        if pad:
            key = torch.nn.functional.pad(key, (0, 0, 0, pad))
            score = torch.nn.functional.pad(score, (0, 0, 0, pad))
        return key, score, self.q_lengths, self.kv_lengths, self.offsets, self.blocks


def median_latency(forward):
    """Measure five warmed replays with device timestamps."""
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    marks[0].record()
    for mark in marks[1:]:
        forward()
        mark.record()
    marks[-1].synchronize()
    return max(float(np.median([a.elapsed_time(b) for a, b in zip(marks, marks[1:])])), 1e-6)


class PackedVerification:
    """One policy per replica.

    Its TP leader owns the predictions and fit.
    """

    def __init__(self, width):
        self.width = width
        self.step = 0
        self.estimator = None
        self.graphs = ()
        self.batches = ()
        self.target = {}
        self.draft = None
        self._static_layouts = {}

    def static_layout(self, seq_length, budget):
        """Reuse immutable indices when all TP ranks can infer every length."""
        batch = seq_length.numel()
        if batch > 1 and budget not in (0, batch * (self.width - 1)):
            return None
        key = (seq_length.device, seq_length.dtype, batch, budget)
        if key not in self._static_layouts:
            verified = seq_length.new_full((batch,), budget // batch)
            self._static_layouts[key] = VerificationLayout.build(verified, self.width, batch + budget)
        return self._static_layouts[key]

    def warmup_target(self, agent, batches):
        """Measure token costs at the request capacity of each replay."""
        from functools import partial

        if agent.patched_model.backend_config.eager_mode:
            shapes = [(t, (t + self.width - 1) // self.width) for t in capture_sizes(batches, self.width)]
        else:
            self.batches = tuple(sorted(batches))
            self.graphs = capture_sizes(self.batches, self.width)
            shapes = [(b * q, b) for b in self.batches for q in range(1, self.width + 1)]
        costs = {}
        for tokens, batch in sorted(shapes, reverse=True):
            inputs = agent.inputs_strategy.make_dummy(batch, is_decoding=True, device=agent.device,
                                                       vocab_size=agent.model_config.vocab_size,
                                                       meta=agent.make_dummy_meta)
            verified = inputs.seq_length.new_full((batch,), self.width - 1)
            if self.graphs:
                verified.fill_(tokens // batch - 1)
            else:
                verified[-1] = (tokens - 1) % self.width
            packed = VerificationLayout.build(verified, self.width, tokens).pack(inputs)
            if agent.dist_config.dp > 1:
                packed.build_dp_meta([tokens] * agent.dist_config.world_size)
                packed.dp_meta.dp_batches = [batch] * agent.dist_config.world_size
                packed.dp_meta.dp_is_decoding = True
                agent.patched_model.get_meta().padding_batch_size = tokens
            for overrides in agent._decode_warmup_variants():
                forward = partial(agent._forward_impl, packed, decode_warmup_kwargs=overrides)

                def run(call=forward, sample=packed):
                    output = call()
                    hidden, _ = agent.spec_agent.update_main_model_outputs(output, sample)
                    agent.get_logits(hidden)

                run()
                table = costs.setdefault((bool(overrides.get('kpool_all_fit')), batch if self.graphs else None), {})
                table[tokens] = median_latency(run)
        if agent.dist_config.dp > 1:
            agent.patched_model.get_meta().padding_batch_size = None
        self.target = {key: cost_table(curve, max(curve), max(curve) if self.graphs else 0)
                       for key, curve in costs.items()}
        if any(all_fit for all_fit, _ in costs):
            from lmdeploy.pytorch.configurations.glm5_next import kpool_all_fit_limit
            self.all_fit_limit = kpool_all_fit_limit(agent.patched_model.get_model().config)
        else:
            self.all_fit_limit = 0

    def finish_warmup(self, agent):
        spec = agent.spec_agent
        samples = {b: cost + spec.projection_costs[b, w] + spec.context_costs[b, w]
                   for (b, w), cost in spec.profile_costs.items() if w == self.width}
        limit = agent.cache_config.max_batches
        self.draft = cost_table(samples, limit, limit if self.graphs else 0, minimum=0.)
        if agent.need_output:
            self.estimator = AcceptanceEstimator(self.width - 1, agent.device)

    def prepare(self, agent, inputs, extra, stopping):
        """Publish owner budgets through the existing CPU DP metadata
        gather."""
        tp = agent.dist_config.attn_tp
        group = agent.dist_ctx.attn_tp_group if tp > 1 else None
        plan = PackedBatch(self, inputs, extra, agent.rank, agent.rank // tp * tp, group)
        if inputs.is_decoding and not inputs.is_dummy and agent.need_output:
            if extra.draft_confidence is None or extra.draft_features is None:
                raise RuntimeError('Missing request-owned DFlash2 predictions.')
            stale, available = extra.draft_confidence.budget_inputs(self.step)
            plan.available = (stopping.num_appendable_ids - 1).clamp(0, self.width - 1)
            plan.limit = int(available.sum())
            all_fit = 0 < inputs.max_kv_seqlen <= self.all_fit_limit
            capacity = padded_tokens(self.batches, len(available)) if self.batches else None
            plan.budget = choose_budget(stale, available, self.draft, self.target[all_fit, capacity])
        return plan


@dataclass
class PackedBatch:
    """Resolve one call across TP/DP without ever voting on a common V."""

    policy: PackedVerification
    original: object
    extra: object
    rank: int
    leader: int
    group: object
    budget: int = 0
    limit: int = 0
    available: torch.Tensor | None = None
    layout: VerificationLayout | None = None
    full_block: bool = False
    staged_budget: tuple | None = None

    def values(self):
        return [self.leader, self.budget, self.limit]

    def resolve(self, inputs, meta, gathered):
        # TP peers take *their* owner's vote. Different replicas still choose
        # different totals. No refill on mixed/eager steps or a single replica.
        leaders = gathered[:, 0].long()
        votes = gathered.index_select(0, leaders)
        decoding = meta.is_decoding.bool()
        budgets = votes[:, 1]
        tokens = torch.where(decoding, meta.batch_size + budgets, meta.num_tokens)
        if meta.global_is_decoding and self.policy.graphs:
            capacity, physical = packed_graph_shape(self.policy.batches, int(meta.batch_size.max()), int(tokens.max()),
                                                    self.policy.width)
            budgets = torch.minimum(votes[:, 2], physical - meta.batch_size)
            tokens = meta.batch_size + budgets
            # The native graph avoids per-layer KDA gathers. Decide from
            # shared CPU metadata so all EP ranks launch the same graph.
            # Never round a partial prefix up to a full verification.
            if physical == capacity * self.policy.width:
                full = meta.batch_size * self.policy.width
                live_full = (tokens == full) | meta.is_dummy.bool()
                self.full_block = bool((live_full & (meta.num_tokens == full)).all())
                if self.full_block:
                    tokens = full
        meta.num_tokens = tokens
        meta.draft_num_tokens = torch.where(decoding, meta.batch_size * self.policy.width, tokens)
        self.budget = int(budgets[self.rank])
        return self.pack(inputs)

    def pack(self, inputs, local=False):
        if not inputs.is_decoding:
            return inputs
        import torch.distributed as dist
        batch = inputs.seq_length.numel()
        if local and self.group is not None:
            scalar = torch.tensor([self.budget], dtype=torch.long)
            dist.broadcast(scalar, src=self.leader, group=self.group.cpu_group)
            self.budget = int(scalar[0])
        if local and self.budget == batch * (self.policy.width - 1):
            self.full_block = not self.policy.graphs
            if self.policy.graphs:
                capacity, physical = packed_graph_shape(self.policy.batches, batch, batch + self.budget,
                                                        self.policy.width)
                self.full_block = physical == capacity * self.policy.width
        self.layout = self.policy.static_layout(inputs.seq_length, self.budget)
        if self.full_block:
            return inputs
        if self.layout is not None:
            return self.layout.pack(inputs)
        if self.rank == self.leader:
            probs = self.extra.draft_confidence.current
            verified = allocate_prefixes(probs, self.available, self.budget)
        else:
            verified = inputs.seq_length.new_empty(batch)
        if self.group is not None:
            dist.broadcast(verified, src=self.leader, group=self.group.gpu_group)
        self.layout = VerificationLayout.build(verified, self.policy.width, batch + self.budget)
        return self.layout.pack(inputs)

    def restore(self, packed):
        if self.full_block:
            # Keep the layout on the plan for feedback and estimator labels.
            self.extra.verification_layout = None
            return packed
        if self.layout is None:
            return packed
        # From this point the engine again owns a full proposal window.
        # The target's auxiliary output and logits remain physically packed.
        self.extra.verification_layout = self.layout
        return self.original.clone(dp_meta=packed.dp_meta)

    def stage_budget(self, stopping):
        """Overlap the one-step delayed D2H transfer with this round's
        draft."""
        self.staged_budget = DraftConfidence.stage(self.extra.draft_confidence.current, stopping.num_appendable_ids,
                                                   self.policy.step)

    def complete(self, extra, output, stopping):
        if self.rank != self.leader or self.original.is_dummy:
            return
        estimator = self.policy.estimator
        previous = None
        if self.layout is not None:
            verified = self.layout.verified
            output.verified_lengths = verified
            output.av_capacities = self.available
            previous = self.extra.draft_confidence
            accepted = self.policy.width - 1 - extra.num_rejected_tokens
            # An EOS/stop word inside an accepted prefix censors its suffix.
            admitted = torch.where(output.stopped, torch.minimum(verified, output.stop_pos + 1), verified)
            estimator.step(self.extra.draft_features, previous.current, admitted, accepted)
        else:
            estimator.step()
        if not (self.original.is_chunk and not self.original.is_last_chunk):
            predicted = estimator.predict(extra.draft_features)
            extra.draft_confidence = DraftConfidence.publish(predicted, stopping.num_appendable_ids,
                                                            self.policy.step, previous, self.staged_budget)
        self.policy.step += 1
