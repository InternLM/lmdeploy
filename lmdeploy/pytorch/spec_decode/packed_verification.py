# Copyright (c) OpenMMLab. All rights reserved.
"""Per-replica Adaptive Verification for a fixed DFlash2 draft block.

The host chooses the *number* of slots using delayed predictions. Device predictions from the current drafts decide
which prefixes fill those slots. See vllm-project/vllm@d1fcf9bb, v1/worker/gpu/spec_decode.
"""
import time
from collections import deque
from dataclasses import dataclass, replace
from statistics import median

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
    MAX_LOG_ODDS = 40.
    MAX_LOGIT_STEP = 2.

    def __init__(self, width, device):
        self.slope = torch.full((), .5, device=device, dtype=torch.float32)
        self.bias = self.slope.new_full((width,), -.2)
        self.stats = self.slope.new_zeros(6, width)
        self.positions = torch.arange(width, device=device)
        self.steps = 0
        self._update_graphs = {}

    def predict(self, features):
        """Save predictions at draft time, before the next parameter update."""
        predicted = torch.sigmoid(features.float() * self.slope + self.bias)
        return predicted.masked_fill(~features.isfinite(), 0.)

    def step(self, features=None, predicted=None, verified=None, accepted=None):
        """Accumulate labels up to and including the first actual rejection.

        No labels on prefill or on stopped, padded, and anchor-only rows.
        """
        if features is not None:
            graph = self._update_graphs.get(features.size(0))
            if graph is None:
                self._accumulate(features, predicted, verified, accepted)
            else:
                buffers, replay = graph
                for dest, source in zip(buffers, (features, predicted, verified, accepted)):
                    dest.copy_(source)
                replay.replay()
        self.steps += 1
        if self.steps == self.REFIT_INTERVAL:
            self._refit()
            self.steps = 0

    def _accumulate(self, features, predicted, verified, accepted):
        pos = self.positions
        seen = (pos < verified[:, None]) & (pos <= accepted[:, None]) & features.isfinite()
        x = torch.where(seen, features, 0.)
        weight = torch.where(seen, predicted * (1. - predicted), 0.)
        residual = torch.where(seen, (pos < accepted[:, None]).float() - predicted, 0.)
        rows = (weight*x*x, weight*x, weight, residual*x, residual, seen.float())
        self.stats.add_(torch.stack(rows).sum(1))

    def capture_updates(self, max_batch):
        """Replay the same statistics operations with fewer CPU launches.

        Capture each live batch size to retain the exact reduction shape. Refit cadence and parameter updates stay
        outside the graphs. No observation is recorded during capture because verified counts are zero.
        """
        if not self.stats.is_cuda:
            return
        stream = torch.cuda.Stream(device=self.stats.device)
        stream.wait_stream(torch.cuda.current_stream())
        for batch in range(1, max_batch + 1):
            features = self.stats.new_zeros(batch, self.positions.numel())
            predicted = torch.zeros_like(features)
            verified = torch.zeros(batch, dtype=torch.long, device=self.stats.device)
            buffers = features, predicted, verified, verified.clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._accumulate(*buffers)
            torch.cuda.current_stream().wait_stream(stream)
            replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(replay):
                self._accumulate(*buffers)
            self._update_graphs[batch] = buffers, replay

    def _refit(self):
        # Solve the arrowhead normal equations by eliminating the diagonal
        # intercept block. Damping is per coefficient, including rare suffixes.
        xx, xb, bb, gx, gb, count = self.stats
        bb = bb + self.L2
        n = count.sum()
        step = (gx.sum() - (xb * gb / bb).sum()) / (xx.sum() + self.L2 - (xb.square() / bb).sum())
        step = step * (n / (n + self.DAMPING))
        # vLLM bounds a refit's change in predicted log odds. Saturated
        # probabilities contribute residuals without curvature; damping and
        # ridge alone can otherwise throw the fit far outside its useful range.
        step = torch.where(step.isfinite(), step, 0.)
        limit = self.MAX_LOGIT_STEP / (2. * self.MAX_LOG_ODDS)
        step = step.clamp(-limit, limit)
        step = torch.where(step + self.slope >= 0., step, 0.)
        delta = (gb - xb * step) / bb * (count / (count + self.DAMPING))
        delta = torch.where(delta.isfinite(), delta, 0.)
        limit = self.MAX_LOGIT_STEP - step.abs() * self.MAX_LOG_ODDS
        self.slope.add_(step)
        self.bias.add_(delta.clamp(-limit, limit))
        self.stats.zero_()


@dataclass
class DraftConfidence:
    """Carry exact predictions with q across reorders and prefill merges.

    CPU rows carry the previous prediction, available drafts and generation step. A fresh request has a prior of one.
    Even after an intervening prefill, total budgets never inspect the current unverified proposal's path.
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
        # Time passing does not make an unverified proposal an observation.
        # A current conditional feature may depend on earlier draft draws;
        # using its suffix to choose the total would select on those draws.
        return row[:, :-2], row[:, -2].astype(np.int64)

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


def _expected_tokens(stale, available):
    """Expected committed tokens for each feasible prefix budget."""
    batch, width = stale.shape
    survival = np.cumprod(stale, axis=1, dtype=np.float64)
    if batch == 1:
        scores = survival[0, :available[0]]
    else:
        scores = np.sort(survival[np.arange(width) < available[:, None]])[::-1]
    gain = np.empty(scores.size + 1)
    gain[0] = 0.
    np.cumsum(scores, out=gain[1:])
    return batch + gain


def _budget_pair(expected, batch, draft_ms, verify_ms, native_ms=None, overhead_ms=0., native_overhead_ms=None):
    """Return the packed optimum and the optimum if native replay is
    possible."""
    common = draft_ms[batch] + overhead_ms
    throughput = expected / (common + verify_ms[batch:batch + expected.size])
    packed = int(throughput.argmax())
    if native_ms is None:
        return packed, packed
    # Every budget in the last graph bucket triggers full refill. Compare
    # the native cost once, with all available drafts and their full gain.
    # A non-power-of-two batch may only reach part of the last bucket.
    last = verify_ms.size - 1
    width = (expected.size - 1) // batch + 1
    partial = last - last // width - batch + 1
    best = int(throughput[:partial].argmax())
    native_common = common if native_overhead_ms is None else draft_ms[batch] + native_overhead_ms
    if expected[-1] / (native_common + native_ms) > throughput[best]:
        best = expected.size - 1
    return packed, best


def choose_budget(stale, available, draft_ms, verify_ms):
    """Maximize expected committed tokens per ms for a single packed launch."""
    return _budget_pair(_expected_tokens(stale, available), len(stale), draft_ms, verify_ms)[0]


def allocate_prefixes(current, available, budget):
    """Admit the globally best survival scores.

    Equal scores favor row order. With a fixed/stale total, this is equivalent to admitting one frontier slot at a time.
    Each frontier's confidence depends only on its preceding proposal prefix, never on the token being admitted.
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
    # Bound only for the current round after target execution. The shared
    # static layout cache must never retain request data.
    context_ids: torch.Tensor | None = None
    context_lengths: torch.Tensor | None = None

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
    expand: torch.Tensor | None
    compact: torch.Tensor | None

    @classmethod
    def build(cls, tokens, lengths, attention, bank):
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
        # A one-request graph already has a contiguous time axis. Its
        # capacity (unlike its live length) is static during graph replay.
        # Retain the complete bank, narrowing only this call's destinations.
        if batch == 1:
            dest = bank.output_state_ids[:, :tokens]
            valid = torch.arange(tokens, device=lengths.device) < lengths[:, None]
            state = replace(bank, output_state_ids=dest.masked_fill(~valid, -1))
            return cls(lengths, kv, offsets, blocks, None, None), state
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
        pad = 0 if self.expand is None else self.expand.numel() - key.size(0)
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


class DecodeTiming:
    """Estimate per-round overhead missing from isolated graph timings.

    Only measure consecutive pure decode rounds at the existing DP gather. A median rejects occasional scheduler stalls.
    Never subtract time from the measured device cost or time a gap across a prefill.
    """

    def __init__(self):
        self.previous = None
        self.samples = {}
        self.mode_samples = {}
        self.previous_native = None
        self.mixed_previous = None
        self.mixed_samples = deque(maxlen=31)

    def observe_mixed(self, mixed, device_ms, now):
        """Charge a decoding replica the shared prefill work it waits for.

        Observe the preceding round at the existing metadata gather. Pure prefill, idle polls and client think time are
        never training samples. This is a separate cost from the pure-decode launch overhead.
        """
        if self.mixed_previous is not None:
            start, cost = self.mixed_previous
            self.mixed_samples.append((now-start)*1000-cost)
        self.mixed_previous = (now, device_ms) if mixed else None

    def mixed_overhead(self):
        if len(self.mixed_samples) < 7:
            return 0.
        return max(0., median(self.mixed_samples))

    def update(self, key, device_ms, now, *, native=False):
        if self.previous is not None:
            last_key, last_cost, start = self.previous
            if last_key == key:
                samples = self.samples.get(key)
                if samples is None:
                    samples = self.samples[key] = deque(maxlen=31)
                residual = (now - start) * 1000 - last_cost
                samples.append(residual)
                # This interval measured the preceding round. The current
                # route has not run yet; requiring it to match discards
                # isolated native replays and biases their cost estimate.
                self.mode_samples.setdefault((key, self.previous_native), deque(maxlen=31)).append(residual)
        self.previous = key, device_ms, now
        self.previous_native = native

    def overhead(self, key, native=None):
        samples = self.mode_samples.get((key, native)) if native is not None else None
        if not samples or len(samples) < 7:
            samples = self.samples.get(key)
        if not samples or len(samples) < 7:
            return 0.
        return max(0., median(samples))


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
        self.native = {}
        self.native_live = {}
        self.all_fit_limit = 0
        self.draft = None
        self._static_layouts = {}
        self.timing = None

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

    @staticmethod
    def profile_inputs(agent, inputs, overrides=None):
        """Profile real cache reads and private state writes before serving.

        Like vLLM's AV profile, use a synthetic history rather than an empty prompt. Cache pages and state units are
        disjoint across requests. This is only called during AV startup, while every cache slot is free.
        """
        from lmdeploy.pytorch import envs
        if not inputs.is_dummy:
            raise ValueError('AV cost profiling requires startup dummy inputs.')
        batch = inputs.seq_length.numel()
        width = inputs.max_q_seqlen
        config = agent.cache_config
        requested = envs.adaptive_verification_profile_context_len
        if requested < 0:
            raise ValueError('AV profile context length must be non-negative.')
        # Keep page zero reserved and retain space for the whole query block.
        pages_per_row = (config.num_gpu_blocks - 1) // batch
        max_position = getattr(agent.model_config.hf_config, 'max_position_embeddings', requested + width)
        limit = min(max_position, pages_per_row * config.block_size) - width
        if (overrides or {}).get('kpool_all_fit'):
            from lmdeploy.pytorch.configurations.glm5_next import kpool_all_fit_limit
            limit = min(limit, kpool_all_fit_limit(agent.patched_model.get_model().config) - width)
        if limit < 0:
            raise ValueError('Insufficient cache for the AV startup profile.')
        history = min(requested, limit)
        pages = (history + width + config.block_size - 1) // config.block_size
        device = inputs.input_ids.device
        blocks = torch.arange(1, 1 + batch * pages, device=device).view(batch, pages)
        state = inputs.ssm_state_meta
        state_offsets = inputs.state_offsets
        if state is not None and not state.runtime_is_auxiliary:
            bank_width = state.state_ids.size(1)
            capacity = config.compact_state_capacity
            if batch > capacity.request_capacity or width > bank_width:
                raise ValueError('Insufficient private state banks for the AV profile.')
            bank = torch.arange(1, 1 + batch * bank_width, device=device).view(batch, bank_width)
            state = replace(state, state_ids=bank, input_state_ids=bank[:, -1].contiguous(),
                            output_state_ids=bank[:, :width].contiguous())
            state_offsets = torch.arange(1, batch + 1, device=device)
        return inputs.clone(history_lengths=torch.full_like(inputs.history_lengths, history),
                            block_offsets=blocks, max_kv_seqlen=history + width,
                            sum_kv_seqlen=batch * (history + width), ssm_state_meta=state,
                            state_offsets=state_offsets)

    @staticmethod
    def _initialize_profile_states(agent):
        """Initialize borrowed startup state units before any valid read."""
        state_engine = agent.state_cache_engine
        for pool in state_engine.allocation.pools:
            pool.tensor.zero_()

    @staticmethod
    def _measure_target(agent, inputs, overrides):
        def run():
            output = agent._forward_impl(inputs, decode_warmup_kwargs=overrides)
            hidden, _ = agent.spec_agent.update_main_model_outputs(output, inputs)
            agent.get_logits(hidden)

        run()
        # Repeated warmed windows keep a transient stall from inflating
        # every larger bucket when the cost table enforces monotonicity.
        return median(median_latency(run) for _ in range(3))

    def warmup_native(self, agent, inputs, overrides):
        """Time the actual full-width graph, including the vocabulary
        projection."""
        key = (bool(overrides.get('kpool_all_fit')), inputs.seq_length.numel())
        self.native[key] = self._measure_target(agent, self.profile_inputs(agent, inputs, overrides), overrides)

    def warmup_target(self, agent, batches):
        """Measure token costs at the request capacity of each replay."""
        self._initialize_profile_states(agent)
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
            for overrides in agent._decode_warmup_variants():
                profile = self.profile_inputs(agent, inputs, overrides)
                packed = VerificationLayout.build(verified, self.width, tokens).pack(profile)
                if agent.dist_config.dp > 1:
                    packed.build_dp_meta([tokens] * agent.dist_config.world_size)
                    packed.dp_meta.dp_batches = [batch] * agent.dist_config.world_size
                    packed.dp_meta.dp_is_decoding = True
                    agent.patched_model.get_meta().padding_batch_size = tokens
                table = costs.setdefault((bool(overrides.get('kpool_all_fit')), batch if self.graphs else None), {})
                table[tokens] = self._measure_target(agent, packed, overrides)
        if agent.dist_config.dp > 1:
            agent.patched_model.get_meta().padding_batch_size = None
        self.target = {key: cost_table(curve, max(curve), max(curve) if self.graphs else 0)
                       for key, curve in costs.items()}
        if any(all_fit for all_fit, _ in costs):
            from lmdeploy.pytorch.configurations.glm5_next import kpool_all_fit_limit
            self.all_fit_limit = kpool_all_fit_limit(agent.patched_model.get_model().config)
        else:
            self.all_fit_limit = 0

    def warmup_native_live(self, agent, limit):
        """Measure existing full graphs with each real request occupancy.

        Padding rows do not read or write private states. Charging an underfilled replay the full bucket's cost can hide
        a cheaper native execution route.
        """
        if not self.graphs:
            return
        for batch in range(1, limit + 1):
            if batch in self.batches:
                for fit in (False, True):
                    if (fit, batch) in self.native:
                        self.native_live[fit, batch] = self.native[fit, batch]
                continue
            inputs = agent.inputs_strategy.make_dummy(batch, is_decoding=True, device=agent.device,
                                                       vocab_size=agent.model_config.vocab_size,
                                                       meta=agent.make_dummy_meta)
            if agent.dist_config.dp > 1:
                inputs.build_dp_meta([batch * self.width] * agent.dist_config.world_size)
                inputs.dp_meta.dp_is_decoding = True
            for overrides in agent._decode_warmup_variants():
                profile = self.profile_inputs(agent, inputs, overrides)
                self.native_live[bool(overrides.get('kpool_all_fit')), batch] = self._measure_target(
                    agent, profile, overrides)

    def finish_warmup(self, agent):
        spec = agent.spec_agent
        samples = {b: cost + spec.projection_costs[b, w] + spec.context_costs[b, w]
                   for (b, w), cost in spec.profile_costs.items() if w == self.width}
        limit = agent.cache_config.max_batches
        self.draft = cost_table(samples, limit, limit if self.graphs else 0, minimum=0.)
        self.warmup_native_live(agent, limit)
        if agent.need_output:
            self.estimator = AcceptanceEstimator(self.width - 1, agent.device)
            if self.graphs:
                self.estimator.capture_updates(limit)
            if self.graphs and agent.dist_config.dp > 1:
                self.timing = DecodeTiming()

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
            batch = len(available)
            capacity = padded_tokens(self.batches, batch) if self.batches else None
            expected = _expected_tokens(stale, available)
            can_fill = capacity is not None and plan.limit == batch * (self.width - 1)

            def budgets(all_fit):
                key = (all_fit, capacity)
                measured_native = self.native_live.get((all_fit, batch), self.native.get(key))
                native = measured_native if can_fill else None
                overhead = self.timing.overhead(key, False) if self.timing is not None else 0.
                native_overhead = self.timing.overhead(key, True) if self.timing is not None else 0.
                pair = _budget_pair(expected, batch, self.draft, self.target[key], native, overhead, native_overhead)
                full_tokens = ((batch * self.width + capacity - 1) // capacity * capacity
                               if capacity is not None else batch * self.width)
                faster = (measured_native is not None
                          and measured_native + native_overhead <= self.target[key][full_tokens] + overhead)
                return pair, faster

            if self.timing is not None:
                # The current gather will determine whether another replica
                # prefills. Publish that alternative with the ordinary vote;
                # do not add a collective or inspect current draft draws.
                plan.mixed_budget = _budget_pair(expected, batch, self.draft, self.target[False, capacity],
                                                  overhead_ms=self.timing.mixed_overhead())[0]
            else:
                plan.mixed_budget = 0

            # The KPool variant and native eligibility depend on every DP
            # replica. Piggyback the alternatives on the existing gather.
            if agent.dist_config.dp > 1:
                (plan.budget, plan.native_budget), faster = budgets(False)
                fit_faster = False
                if self.all_fit_limit:
                    plan.fit_budgets, fit_faster = budgets(True)
                plan.faster_native = (faster, fit_faster)
                if self.timing is None:
                    plan.mixed_budget = plan.budget
            else:
                (_, plan.budget), _ = budgets(0 < inputs.max_kv_seqlen <= self.all_fit_limit)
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
    native_budget: int = 0
    fit_budgets: tuple[int, int] = (0, 0)
    faster_native: tuple[bool, bool] = (False, False)
    mixed_budget: int = 0

    def values(self):
        return [self.leader, self.limit, self.budget, self.native_budget, *self.fit_budgets,
                *map(int, self.faster_native), self.mixed_budget]

    def _select_budgets(self, meta, votes, fit):
        if not meta.global_is_decoding:
            return votes[:, 8]
        column = 4 if fit else 2
        packed = votes[:, column]
        if not self.policy.graphs:
            return packed
        # Only apply measured native alternatives at the shared batch
        # capacity. A capped live row disqualifies the native graph for all.
        largest = int(meta.batch_size.max())
        capacity = padded_tokens(self.policy.batches, largest)
        full = meta.batch_size * self.policy.width
        allowed = (meta.batch_size + votes[:, 1] == full) | meta.is_dummy.bool()
        if not bool((allowed & (meta.num_tokens == full)).all()):
            return packed
        # A local native vote was profiled at its own request bucket. Only
        # reuse it if it is also the bucket agreed across DP ranks.
        previous_capacity = max((b for b in self.policy.batches if b < capacity), default=0)
        same_capacity = meta.batch_size > previous_capacity
        return torch.where(same_capacity, votes[:, column + 1], packed)

    def resolve(self, inputs, meta, gathered):
        # TP peers take *their* owner's vote. Different replicas still choose
        # different totals. No refill on mixed/eager steps or a single replica.
        leaders = gathered[:, 0].long()
        votes = gathered.index_select(0, leaders)
        decoding = meta.is_decoding.bool()
        fit = meta.global_is_decoding and self.policy.all_fit_limit and (
            0 < int(meta.max_kv_seqlen.max()) <= self.policy.all_fit_limit)
        budgets = self._select_budgets(meta, votes, fit)
        tokens = torch.where(decoding, meta.batch_size + budgets, meta.num_tokens)
        if meta.global_is_decoding and self.policy.graphs:
            capacity, physical = packed_graph_shape(self.policy.batches, int(meta.batch_size.max()), int(tokens.max()),
                                                    self.policy.width)
            budgets = torch.minimum(votes[:, 1], physical - meta.batch_size)
            tokens = meta.batch_size + budgets
            # The native graph avoids per-layer KDA gathers. Decide from
            # shared CPU metadata so all EP ranks launch the same graph.
            # Never round a partial prefix up to a full verification.
            # A native batch graph can pad request rows too. When every
            # real row is full, it may be cheaper even if a packed graph has
            # fewer physical tokens. Use the largest replica's measured
            # preference, carried in this same gather, on every EP rank.
            largest = meta.batch_size.max()
            fastest = votes[:, 6 + int(bool(fit))].bool() & (meta.batch_size == largest) & ~meta.is_dummy.bool()
            if physical == capacity * self.policy.width or bool(fastest.any()):
                full = meta.batch_size * self.policy.width
                live_full = (tokens == full) | meta.is_dummy.bool()
                self.full_block = bool((live_full & (meta.num_tokens == full)).all())
                if self.full_block:
                    tokens = full
            if self.policy.timing is not None:
                key = (bool(fit), capacity)
                target = (self.policy.native_live.get((bool(fit), int(largest)), self.policy.native[key])
                          if self.full_block else self.policy.target[key][physical])
                self.policy.timing.update(key, self.policy.draft[capacity] + target, time.perf_counter(),
                                          native=self.full_block)
        elif self.policy.timing is not None:
            self.policy.timing.previous = None
        if not meta.global_is_decoding:
            # Eager mixed rounds can also reuse the ordinary target layout.
            # Only bypass packing when every live decode row was admitted in
            # full; capped requests and partial prefixes keep the packed path.
            active = decoding & ~meta.is_dummy.bool()
            full = meta.batch_size * self.policy.width
            self.full_block = bool(active.any() and ((tokens == full) | ~active).all())
            if self.full_block:
                # Idle decode ranks also return their original full-width
                # dummy input. EP counts must describe those physical rows.
                tokens = torch.where(decoding, full, tokens)
        if self.policy.timing is not None:
            active = decoding & ~meta.is_dummy.bool()
            mixed = bool(active.any() and (~decoding & ~meta.is_dummy.bool()).any())
            cost = 0.
            if mixed:
                largest = int(meta.batch_size[active].max())
                capacity = padded_tokens(self.policy.batches, largest)
                physical = padded_tokens(range(capacity, capacity*self.policy.width+1, capacity),
                                         int(tokens[active].max()))
                target = (self.policy.native_live.get((False, largest), self.policy.native[False, capacity])
                          if self.full_block else self.policy.target[False, capacity][physical])
                cost = self.policy.draft[largest] + target
            self.policy.timing.observe_mixed(mixed, cost, time.perf_counter())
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
            if self.budget == self.limit:
                # All available drafts fit, including request-specific EOS
                # and length caps. Keep broadcasting to the other TP ranks.
                verified = self.available
            else:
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
        self.extra.verification_layout = replace(self.layout, context_ids=packed.input_ids,
                                                  context_lengths=packed.packed_q_lengths)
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
