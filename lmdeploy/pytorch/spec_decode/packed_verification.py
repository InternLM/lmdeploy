# Copyright (c) OpenMMLab. All rights reserved.
"""Per-replica Adaptive Verification for a fixed DFlash2 draft block.

The host chooses the *number* of slots using delayed predictions. Device predictions from the current drafts decide
which prefixes fill those slots. See vllm-project/vllm@d1fcf9bb, v1/worker/gpu/spec_decode.
"""
import asyncio
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from statistics import median

import numpy as np
import torch


@lru_cache
def packed_request_sizes(batches, width, custom):
    """Use smaller recurrent banks only for packed DFlash2 targets."""
    if width != 8 or custom:
        return batches
    # Split the two gaps that otherwise pad 5-6 and 9-12 real rows to
    # 8 and 16 banks. Do not change draft or full-block graph capture.
    mids = [n + n // 2 for n in (4, 8) if n in batches and 2 * n in batches]
    return tuple(sorted(set(batches).union(mids)))


@lru_cache
def packed_token_sizes(capacity, width):
    """Use vLLM's four sizes per doubling for packed DFlash2 graphs."""
    limit = capacity * width
    # Recurrent banks have their own capacity. Profile only sizes that fit
    # all anchors, up to one full block per bank. Keep dense small graphs
    # and the regular grid for other widths and custom capacities.
    if width != 8 or capacity not in (4, 6, 8, 12, 16):
        return tuple(range(capacity, limit + 1, capacity))
    sizes = [4] if capacity == 4 else []
    low = 8
    while low < limit:
        sizes.extend(n for n in range(low, min(2 * low, limit), low // 4) if n >= capacity)
        low *= 2
    return (*sizes, limit)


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

    Recurrent banks scale with requests. Attention queries use the token grid measured for the selected request
    capacity.
    """
    capacity = padded_tokens(batches, batch)
    if not batch <= tokens <= batch * width:
        raise ValueError(f'Invalid packed shape for {batch} requests and {tokens} queries.')
    physical = padded_tokens(packed_token_sizes(capacity, width), tokens)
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
        self._feedback_graphs = {}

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

        Capture each live batch size to retain the exact reduction shape. The CPU still selects the refit cadence;
        complete feedback has separate replay variants with and without refitting. Startup verified counts are zero.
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
        self._capture_feedback(max_batch, stream)

    def feedback(self, features, predicted, verified, rejected, stopped, stop_pos, next_features=None):
        """Observe the completed verification and predict the next proposal.

        Keep the same refit cadence and arithmetic. A returned prediction owns its storage: graph outputs cannot be
        retained by requests that may later leave or rejoin the batch.
        """
        refit = self.steps + 1 == self.REFIT_INTERVAL
        captured = self._feedback_graphs.get((features.size(0), refit)) if next_features is not None else None
        if captured is None:
            admitted = torch.where(stopped, torch.minimum(verified, stop_pos + 1), verified)
            self.step(features, predicted, admitted, self.positions.numel() - rejected)
            return self.predict(next_features) if next_features is not None else None
        buffers, replay, prediction = captured
        for dest, source in zip(buffers, (features, predicted, verified, rejected, stopped, stop_pos, next_features)):
            dest.copy_(source)
        replay.replay()
        self.steps = 0 if refit else self.steps + 1
        return prediction.clone()

    def _feedback(self, features, predicted, verified, rejected, stopped, stop_pos, next_features, *, refit):
        admitted = torch.where(stopped, torch.minimum(verified, stop_pos + 1), verified)
        self._accumulate(features, predicted, admitted, self.positions.numel() - rejected)
        if refit:
            self._refit()
        return self.predict(next_features)

    def _capture_feedback(self, max_batch, stream):
        # Startup only: zero admitted lengths make warmup/capture observations
        # empty. Refitting empty statistics leaves slope and bias unchanged.
        for batch in range(1, max_batch + 1):
            features = self.stats.new_zeros(batch, self.positions.numel())
            lengths = torch.zeros(batch, dtype=torch.long, device=self.stats.device)
            buffers = (features, torch.zeros_like(features), lengths, lengths.clone(),
                       lengths.bool(), lengths.clone(), torch.zeros_like(features))
            for refit in (False, True):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._feedback(*buffers, refit=refit)
                torch.cuda.current_stream().wait_stream(stream)
                replay = torch.cuda.CUDAGraph()
                with torch.cuda.graph(replay):
                    prediction = self._feedback(*buffers, refit=refit)
                self._feedback_graphs[batch, refit] = buffers, replay, prediction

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
    _pending: tuple[tuple[torch.Tensor, object], ...] = ()
    _selection: np.ndarray | None = None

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

    def _join(self):
        if self._pending:
            rows = [self.host.numpy(), *(host.numpy() for host, _ in self._pending)]
            self.host = torch.from_numpy(np.concatenate(rows))
            self._pending = ()
        if self._selection is not None:
            self.host = torch.from_numpy(self.host.numpy()[self._selection])
            self._selection = None
        self.ready = None

    async def wait_ready(self):
        """Let the model loop deliver completed outputs while AV copies
        finish."""
        if self.ready is not None and not self.ready.query():
            await asyncio.to_thread(self.ready.synchronize)
        for _, event in self._pending:
            if event is not None and not event.query():
                await asyncio.to_thread(event.synchronize)
        self._join()

    def read(self):
        # Direct callers can still consume a packet without an async model loop.
        if self.ready is not None or self._pending or self._selection is not None:
            if self.ready is not None:
                self.ready.synchronize()
            for _, event in self._pending:
                if event is not None:
                    event.synchronize()
            self._join()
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
        if cpu_indices is not None and (self.ready is not None or self._pending):
            # Dispatch the GPU gather immediately. The scheduler owns the
            # original index array, so retain an independent CPU selection.
            rows = np.asarray(cpu_indices)
            if rows.ndim == 1 and rows.dtype.kind in 'iu':
                order = rows.copy() if self._selection is None else self._selection[rows]
                return DraftConfidence(self.current[indices], self.host, self.ready, self._pending, order)
        if cpu_indices is None:
            cpu_indices = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
        host = self.read()[cpu_indices]
        return DraftConfidence(self.current[indices], torch.from_numpy(host))

    def merge(self, other):
        # Prefill only appends requests. Keep the pinned sources and their
        # individual fences alive until a reindex or budget actually needs
        # the host rows. Never retain a previous proposal's device tensors.
        # Direct callers may not have resolved a preceding delta yet.
        if self._selection is not None:
            self.read()
        if other._selection is not None:
            other.read()
        pending = self._pending + ((other.host, other.ready),) + other._pending
        return DraftConfidence(torch.cat((self.current, other.current)), self.host, self.ready, pending)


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
    partial = packed_token_sizes(last // width, width)[-2] - batch + 1
    best = int(throughput[:partial].argmax())
    native_common = common if native_overhead_ms is None else draft_ms[batch] + native_overhead_ms
    if expected[-1] / (native_common + native_ms) > throughput[best]:
        best = expected.size - 1
    return packed, best


def choose_budget(stale, available, draft_ms, verify_ms):
    """Maximize expected committed tokens per ms for a single packed launch."""
    return _budget_pair(_expected_tokens(stale, available), len(stale), draft_ms, verify_ms)[0]


def _mixed_budget(expected, batch, draft_ms, verify_ms, overhead_ms, native_ms):
    """Price one local decode in a mixed prefill/decode round.

    Mixed rounds have no shared decode graph or EP refill. Only an actual full block can use the native layout. Use the
    warmup timings as estimates for both layouts and keep the measured shared prefill time.
    """
    common = draft_ms[batch] + overhead_ms
    costs = common + verify_ms[batch:batch + expected.size]
    if native_ms is not None:
        costs[-1] = common + native_ms
    return int((expected / costs).argmax())


def _prefix_ranks(current, available):
    """Order eligible positions independently of the delayed budget."""
    batch, width = current.shape
    valid = torch.arange(width, device=current.device) < available[:, None]
    survival = current.float().cumprod(-1).masked_fill(~valid, -1.)
    order = survival.flatten().argsort(descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(0, order, torch.arange(order.numel(), device=current.device))
    return ranks.view(batch, width)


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
    # A stable sort also orders ties within a request by position. Since
    # survival cannot increase, the admitted positions form a prefix.
    return (_prefix_ranks(current, available) < budget).sum(-1)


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
    def anchors_only(self):
        """A packed batch always has at least one target row per request."""
        return self.flat_indices.numel() == self.verified.numel()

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
        if self.anchors_only:
            # Requests are already in target-row order. Leave their KV
            # tables and private state identities untouched.
            lengths = torch.ones_like(self.rows)
            positions = inputs.target_position_ids
            history = inputs.history_lengths.to(self.columns.dtype)
            positions = history[None] if positions is None else self.pack_tokens(positions)
            return inputs.clone(input_ids=ids, seq_length=lengths, history_lengths=history, max_q_seqlen=1,
                                target_position_ids=positions, packed_q_lengths=lengths.to(self.verified.dtype))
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

    MIN_SAMPLES = 7
    WINDOW = 31
    MAX_ABSENCE = WINDOW * MIN_SAMPLES

    def __init__(self):
        self.previous = None
        self.samples = {}
        self.mode_samples = {}
        self.previous_native = None
        self.previous_tokens = None
        self.packed_samples = {}
        self.packed_overheads = {}
        self.native_replays = {}
        self.route_streak = {}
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

    def _observe_route(self, key, native):
        """Retire a missing layout's stale quote after sustained use of its
        peer.

        Count measured intervals of this capacity, never wall time or interrupted probes. Keep the active layout's
        median. A fresh native probe still requires a competitive device price and is bounded independently.
        """
        previous, count = self.route_streak.get(key, (native, 0))
        count = count + 1 if previous == native else 1
        if count == self.MAX_ABSENCE:
            self.mode_samples.pop((key, not native), None)
            if native:
                self.packed_samples.pop(key, None)
                self.packed_overheads.pop(key, None)
            else:
                self.native_replays.pop(key, None)
            count = 0
        self.route_streak[key] = native, count

    def update(self, key, device_ms, now, *, native=False, tokens=None):
        if self.previous is not None:
            last_key, last_cost, start = self.previous
            if last_key == key:
                samples = self.samples.get(key)
                if samples is None:
                    samples = self.samples[key] = deque(maxlen=self.WINDOW)
                residual = (now - start) * 1000 - last_cost
                samples.append(residual)
                # This interval measured the preceding round. The current
                # route has not run yet; requiring it to match discards
                # isolated native replays and biases their cost estimate.
                self._observe_route(key, self.previous_native)
                self.mode_samples.setdefault((key, self.previous_native), deque(maxlen=self.WINDOW)).append(residual)
                if self.previous_tokens is not None:
                    shapes = self.packed_samples.setdefault(key, {})
                    window = shapes.setdefault(self.previous_tokens, deque(maxlen=self.WINDOW))
                    window.append(residual)
                    if len(window) >= self.MIN_SAMPLES:
                        self.packed_overheads.setdefault(key, {})[self.previous_tokens] = max(0., median(window))
        if native:
            self.native_replays[key] = self.native_replays.get(key, 0) + 1
        self.previous = key, device_ms, now
        self.previous_native = native
        self.previous_tokens = None if native else tokens

    def packed_costs(self, key, curve, width):
        """Correct relative replay costs within one request capacity.

        Two or more measured token sizes are needed to distinguish a shape penalty from common EP wait. Start from the
        device profiles and maintain the monotone step function used by the local AV optimizer.
        """
        extra = self.packed_overheads.get(key, {})
        if len(extra) < 2:
            return curve
        common = min(extra.values())
        adjusted = curve.copy()
        start = 0
        for end in packed_token_sizes(key[1], width):
            if end in extra:
                adjusted[start:end + 1] += extra[end] - common
            start = end + 1
        return np.maximum.accumulate(adjusted)

    def overhead(self, key, native=None):
        samples = self.mode_samples.get((key, native)) if native is not None else None
        if not samples or len(samples) < self.MIN_SAMPLES:
            samples = self.samples.get(key)
        if not samples or len(samples) < self.MIN_SAMPLES:
            return 0.
        return max(0., median(samples))

    def probe_native(self, key, expected, budget, draft_ms, packed_ms, native_ms):
        """Collect missing native timings only when the packed advantage is
        uncertain.

        An isolated device profile excludes host packing, TP broadcast and EP waits. Once packed timings are stable, the
        observed residual bounds the possible saving from avoiding that layout. Never add this bound to the steady-state
        cost curve. Limit replays even when prefill or a shape change invalidates the interval.
        """
        if (self.native_replays.get(key, 0) >= 2 * self.MIN_SAMPLES
                or len(self.mode_samples.get((key, True), ())) >= self.MIN_SAMPLES
                or len(self.mode_samples.get((key, False), ())) < self.MIN_SAMPLES):
            return False
        residual = self.overhead(key, False)
        return expected[-1] * (draft_ms + packed_ms + residual) >= expected[budget] * (draft_ms + native_ms)

    def route_costs(self, key):
        """Price only the incremental work of choosing a different replay."""
        # vLLM uses device forward and draft times. EP waits shared by both
        # routes must not increase every replica's local verification budget.
        # Preserve the measured difference between LMDeploy's two layouts.
        if any(len(self.mode_samples.get((key, native), ())) < self.MIN_SAMPLES for native in (False, True)):
            return 0., 0.
        # Each observed shape already pays its difference from the fastest
        # packed overhead. Do not charge that difference a second time.
        extra = self.packed_overheads.get(key, {})
        packed = min(extra.values()) if len(extra) >= 2 else self.overhead(key, False)
        native = self.overhead(key, True)
        common = min(packed, native)
        return packed - common, native - common


class PackedVerification:
    """One policy per replica.

    Its TP leader owns the predictions and fit.
    """

    def __init__(self, width):
        self.width = width
        self.reset()

    def reset(self):
        """Drop estimator graphs, device layouts and costs before offload."""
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
    def profile_kv(inputs, config, model_config, kv_limit=None):
        """Give each startup query a bounded history on disjoint cache
        pages."""
        from lmdeploy.pytorch import envs
        if not inputs.is_dummy:
            raise ValueError('AV cost profiling requires startup dummy inputs.')
        batch = inputs.seq_length.numel()
        width = inputs.max_q_seqlen
        requested = envs.adaptive_verification_profile_context_len
        if requested < 0:
            raise ValueError('AV profile context length must be non-negative.')
        # Keep page zero reserved and retain space for the whole query block.
        pages_per_row = (config.num_gpu_blocks - 1) // batch
        max_position = getattr(model_config.hf_config, 'max_position_embeddings', None) or requested + width
        limit = min(max_position, pages_per_row * config.block_size) - width
        if kv_limit is not None:
            limit = min(limit, kv_limit - width)
        if limit < 0:
            raise ValueError('Insufficient cache for the AV startup profile.')
        history = min(requested, limit)
        pages = (history + width + config.block_size - 1) // config.block_size
        device = inputs.input_ids.device
        # Match the scheduler's expansion of logical pages to kernel pages.
        ratio = config.block_size // getattr(config, 'kernel_block_size', config.block_size)
        blocks = torch.arange(ratio, (1 + batch * pages) * ratio, device=device).view(batch, -1)
        positions = inputs.target_position_ids
        if positions is not None:
            positions = torch.arange(history, history + width, device=device).repeat(1, batch)
        # Real rows survive DP query preparation and execute expert routes.
        return inputs.clone(is_dummy=False, history_lengths=torch.full_like(inputs.history_lengths, history),
                            block_offsets=blocks, max_kv_seqlen=history + width,
                            sum_kv_seqlen=batch * (history + width), target_position_ids=positions)

    @staticmethod
    def profile_inputs(agent, inputs, overrides=None):
        """Add private recurrent state banks to the target's startup
        profile."""
        kv_limit = None
        if (overrides or {}).get('kpool_all_fit'):
            from lmdeploy.pytorch.configurations.glm5_next import kpool_all_fit_limit
            kv_limit = kpool_all_fit_limit(agent.patched_model.get_model().config)
        config = agent.cache_config
        inputs = PackedVerification.profile_kv(inputs, config, agent.model_config, kv_limit)
        state = inputs.ssm_state_meta
        if state is not None and not state.runtime_is_auxiliary:
            batch = inputs.seq_length.numel()
            width = inputs.max_q_seqlen
            device = inputs.input_ids.device
            bank_width = state.state_ids.size(1)
            capacity = config.compact_state_capacity
            if batch > capacity.request_capacity or width > bank_width:
                raise ValueError('Insufficient private state banks for the AV profile.')
            bank = torch.arange(1, 1 + batch * bank_width, device=device).view(batch, bank_width)
            state = replace(state, state_ids=bank, input_state_ids=bank[:, -1].contiguous(),
                            output_state_ids=bank[:, :width].contiguous())
            inputs.ssm_state_meta = state
            inputs.state_offsets = torch.arange(1, batch + 1, device=device)
        return inputs

    @staticmethod
    def _initialize_profile_states(agent):
        """Initialize borrowed startup state units before any valid read."""
        state_engine = agent.state_cache_engine
        for pool in state_engine.allocation.pools:
            pool.tensor.zero_()

    @staticmethod
    def _measure_target(agent, inputs, overrides):
        def run():
            return agent._forward_impl(inputs, decode_warmup_kwargs=overrides)

        # Warm the projection for every shape, but time only target forward
        # as in vLLM's StepTimingCollector. Sampling follows this interval.
        hidden, _ = agent.spec_agent.update_main_model_outputs(run(), inputs)
        agent.get_logits(hidden)
        del hidden
        # Repeated warmed windows keep a transient stall from inflating
        # every larger bucket when the cost table enforces monotonicity.
        return median(median_latency(run) for _ in range(3))

    def warmup_native(self, agent, inputs, overrides):
        """Time the full-width graph on the same boundary as packed replay."""
        key = (bool(overrides.get('kpool_all_fit')), inputs.seq_length.numel())
        self.native[key] = self._measure_target(agent, self.profile_inputs(agent, inputs, overrides), overrides)

    def warmup_target(self, agent, batches):
        """Measure token costs at the request capacity of each replay."""
        self._initialize_profile_states(agent)
        if agent.patched_model.backend_config.eager_mode:
            shapes = [(t, (t + self.width - 1) // self.width) for t in capture_sizes(batches, self.width)]
        else:
            custom = agent.cache_config.cudagraph_capture_batch_sizes is not None
            self.batches = packed_request_sizes(tuple(sorted(batches)), self.width, custom)
            shapes = [(t, b) for b in self.batches for t in packed_token_sizes(b, self.width)]
            self.graphs = sorted({tokens for tokens, _ in shapes})
        costs = {}
        for tokens, batch in sorted(shapes, reverse=True):
            inputs = agent.inputs_strategy.make_dummy(batch, is_decoding=True, device=agent.device,
                                                       vocab_size=agent.model_config.vocab_size,
                                                       meta=agent.make_dummy_meta)
            verified = inputs.seq_length.new_full((batch,), self.width - 1)
            if self.graphs:
                # Midpoint graphs can contain unequal query lengths.
                q, extra = divmod(tokens, batch)
                verified.fill_(q - 1)
                if extra:
                    verified[:extra].add_(1)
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
            # A packed-only midpoint has no native capture. Profile the
            # existing larger native graph with this actual occupancy.
            if (False, batch) in self.native or (True, batch) in self.native:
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
                overhead, native_overhead = self.timing.route_costs(key) if self.timing is not None else (0., 0.)
                target = self.target[key]
                if self.timing is not None:
                    target = self.timing.packed_costs(key, target, self.width)
                pair = _budget_pair(expected, batch, self.draft, target, native, overhead, native_overhead)
                # cost_table already maps token counts to captured sizes.
                full_tokens = batch * self.width
                faster = (measured_native is not None
                          and measured_native + native_overhead <= target[full_tokens] + overhead)
                # Only change the native-eligible vote. An EP peer with a capped
                # request still requires the unmodified packed optimum.
                if (self.timing is not None and native is not None and faster and pair[1] < plan.limit
                        and self.timing.probe_native(key, expected, pair[1], self.draft[batch],
                                                     target[batch + pair[1]], native)):
                    pair = pair[0], plan.limit
                return pair, faster

            if self.timing is not None:
                # The current gather will determine whether another replica
                # prefills. Publish that alternative with the ordinary vote;
                # do not add a collective or inspect current draft draws.
                native = self.native_live.get((False, batch)) if can_fill else None
                plan.mixed_budget = _mixed_budget(expected, batch, self.draft, self.target[False, capacity],
                                                   self.timing.mixed_overhead(), native)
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
                (_, plan.budget), faster = budgets(0 < inputs.max_kv_seqlen <= self.all_fit_limit)
                # An underfilled batch can admit all drafts in a smaller
                # packed bucket, yet prefer native replay at this occupancy.
                plan.full_block = can_fill and plan.budget == plan.limit and bool(faster)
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
    prefix_ranks: torch.Tensor | None = None

    async def stage_and_collect(self, votes):
        """Join the AV budget exchange and device prefix preparation.

        The CPU vote carries only delayed estimates. Wait for its completion while the owner launches the current prefix
        ranking and its TP copy. Only the model thread may submit device work. Single-request and idle decoding replicas
        skip ranking but still join the same vote without a polling delay on the EP critical path.
        """
        if not self.original.is_decoding:
            return await votes.async_wait()
        if votes.worker.is_completed():
            self.stage_prefixes()
            return await votes.async_wait()
        completion = asyncio.get_running_loop().run_in_executor(None, votes.worker.wait)
        try:
            self.stage_prefixes()
        finally:
            await completion
        return votes.all_vals

    def stage_prefixes(self):
        """Overlap request ranking and the TP copy with the CPU vote gather.

        Current conditional scores can determine the ordering but never the number of slots. The proposal owner sends
        one permutation to its peers so every rank can apply the same final budget after EP refill.
        """
        inputs = self.original
        batch = inputs.seq_length.numel()
        if inputs.is_dummy or not inputs.is_decoding or batch == 1:
            return
        if self.rank == self.leader:
            self.prefix_ranks = _prefix_ranks(self.extra.draft_confidence.current, self.available)
        else:
            self.prefix_ranks = inputs.seq_length.new_empty((batch, self.policy.width - 1), dtype=torch.long)
        if self.group is not None:
            import torch.distributed as dist
            dist.broadcast(self.prefix_ranks, src=self.leader, group=self.group.gpu_group)

    def values(self):
        """Publish only the local winners, independent of the maximum batch
        size."""
        return [self.leader, self.limit, self.budget, self.native_budget, *self.fit_budgets,
                *map(int, self.faster_native), self.mixed_budget]

    def _select_budgets(self, meta, votes, fit):
        """Select host votes without launching CPU tensor operations."""
        if not meta.global_is_decoding:
            return votes[:, 8]
        column = 4 if fit else 2
        packed = votes[:, column]
        if not self.policy.graphs:
            return packed
        batches = meta.batch_size.numpy()
        capacity = padded_tokens(self.policy.batches, int(batches.max()))
        full = batches * self.policy.width
        allowed = (batches + votes[:, 1] == full) | meta.is_dummy.numpy().astype(bool, copy=False)
        if not (allowed & (meta.num_tokens.numpy() == full)).all():
            return packed
        # Only reuse a native quote at the shared request capacity. A capped
        # live request still disqualifies native replay on every EP rank.
        previous = max((b for b in self.policy.batches if b < capacity), default=0)
        return np.where(batches > previous, votes[:, column + 1], packed)

    def resolve(self, inputs, meta, gathered):
        # DP scalar metadata already lives on the host. Use NumPy views for
        # these small vectors instead of dispatching dozens of CPU tensor
        # operations on every TP/EP worker. The votes still use stale totals.
        leaders = gathered[:, 0].numpy()
        votes = gathered.numpy()[leaders]
        decoding = meta.is_decoding.numpy().astype(bool, copy=False)
        idle = meta.is_dummy.numpy().astype(bool, copy=False)
        batches = meta.batch_size.numpy()
        original_tokens = meta.num_tokens.numpy()
        global_decode = bool(decoding.all())
        fit = bool(global_decode and self.policy.all_fit_limit and
                   0 < int(meta.max_kv_seqlen.max()) <= self.policy.all_fit_limit)
        budgets = self._select_budgets(meta, votes, fit)
        full = batches * self.policy.width
        largest = int(batches.max())
        tokens = np.where(decoding, batches + budgets, original_tokens)
        if global_decode and self.policy.graphs:
            # Like vLLM, agree on the graph for the largest local optimum,
            # then refill unused slots on each replica. EP needs the same
            # physical graph but not the same logical verification count.
            capacity, physical = packed_graph_shape(self.policy.batches, largest, int(tokens.max()),
                                                    self.policy.width)
            fastest = (votes[:, 6 + int(fit)] != 0) & (batches == largest) & ~idle
            if physical == capacity * self.policy.width or fastest.any():
                can_fill = (batches + votes[:, 1] == full) & (full <= physical)
                self.full_block = bool(((can_fill | idle) & (original_tokens == full)).all())
            # A smaller replica can vote for native replay in the same
            # request bucket without admitting all drafts on the largest
            # replica. Size a packed replay from packed prices only.
            packed = votes[:, 4 if fit else 2]
            if not self.full_block and (budgets != packed).any():
                _, physical = packed_graph_shape(self.policy.batches, largest, int((batches + packed).max()),
                                                  self.policy.width)
            budgets = np.minimum(votes[:, 1], physical - batches)
            tokens = full if self.full_block else batches + budgets
            if self.policy.timing is not None:
                key = fit, capacity
                target = (self.policy.native_live.get((fit, largest), self.policy.native.get(key))
                          if self.full_block else self.policy.target[key][physical])
                self.policy.timing.update(key, self.policy.draft[capacity] + target, time.perf_counter(),
                                          native=self.full_block, tokens=physical)
        elif self.policy.timing is not None:
            self.policy.timing.previous = None
        active = decoding & ~idle
        if not global_decode:
            # All EP ranks must publish the original physical dummy rows
            # when a mixed round reuses the full native target layout.
            self.full_block = bool(active.any() and ((tokens == full) | ~active).all())
            if self.full_block:
                tokens = np.where(decoding, full, tokens)
        if self.policy.timing is not None:
            mixed = bool(active.any() and (~decoding & ~idle).any())
            cost = 0.
            if mixed:
                largest = int(batches[active].max())
                capacity = padded_tokens(self.policy.batches, largest)
                physical = int(tokens[active].max())
                target = (self.policy.native_live.get((False, largest), self.policy.native.get((False, capacity)))
                          if self.full_block else self.policy.target[False, capacity][physical])
                cost = self.policy.draft[largest] + target
            self.policy.timing.observe_mixed(mixed, cost, time.perf_counter())
        if not global_decode and active[self.rank]:
            # In eager mixed execution each TP group owns its query layout.
            # Preserve the agreed EP counts even if a peer has a shorter
            # prefix. A local full block already has the right token order.
            self.full_block = bool(tokens[self.rank] == full[self.rank] == original_tokens[self.rank])
        meta.num_tokens = torch.from_numpy(tokens)
        meta.draft_num_tokens = torch.from_numpy(np.where(decoding, full, tokens))
        self.budget = int(budgets[self.rank])
        return self.pack(inputs)

    def pack(self, inputs, local=False):
        if not inputs.is_decoding:
            return inputs
        import torch.distributed as dist
        batch = inputs.seq_length.numel()
        if local and self.group is not None:
            decision = torch.tensor([self.budget, self.full_block], dtype=torch.long)
            dist.broadcast(decision, src=self.leader, group=self.group.cpu_group)
            self.budget, native = decision.tolist()
            self.full_block = bool(native)
        if local and not self.full_block and self.budget == batch * (self.policy.width - 1):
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
        if self.prefix_ranks is not None:
            verified = (self.prefix_ranks < self.budget).sum(-1)
        elif self.rank == self.leader:
            if self.budget == self.limit:
                # All available drafts fit, including request-specific EOS
                # and length caps. Keep broadcasting to the other TP ranks.
                verified = self.available
            else:
                probs = self.extra.draft_confidence.current
                verified = allocate_prefixes(probs, self.available, self.budget)
        else:
            verified = inputs.seq_length.new_empty(batch)
        if self.prefix_ranks is None and self.group is not None:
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
        remaining = stopping.num_appendable_ids
        if self.layout is None:
            # New requests have no prior draft. Queue the neutral prior and
            # the real post-bonus limits before first-draft materialization.
            prior = remaining.new_ones((remaining.numel(), self.policy.width - 1), dtype=torch.float32)
        else:
            prior = self.extra.draft_confidence.current
        self.staged_budget = DraftConfidence.stage(prior, remaining, self.policy.step)

    def complete(self, extra, output, stopping):
        if self.rank != self.leader or self.original.is_dummy:
            return
        estimator = self.policy.estimator
        previous = None
        predicted = None
        predict_next = not (self.original.is_chunk and not self.original.is_last_chunk)
        if self.layout is not None:
            verified = self.layout.verified
            output.verified_lengths = verified
            output.av_capacities = self.available
            previous = self.extra.draft_confidence
            # An EOS/stop word inside an accepted prefix censors its suffix.
            predicted = estimator.feedback(self.extra.draft_features, previous.current, verified,
                                           extra.num_rejected_tokens, output.stopped, output.stop_pos,
                                           extra.draft_features if predict_next else None)
        else:
            estimator.step()
        if predict_next:
            if predicted is None:
                predicted = estimator.predict(extra.draft_features)
            extra.draft_confidence = DraftConfidence.publish(predicted, stopping.num_appendable_ids,
                                                            self.policy.step, previous, self.staged_budget)
        self.policy.step += 1
