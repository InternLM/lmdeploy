# Copyright (c) OpenMMLab. All rights reserved.
"""Per-replica Adaptive Verification for a fixed DFlash2 draft block.

The host chooses the *number* of slots using delayed predictions. Device predictions from the current drafts decide
which prefixes fill those slots. See vllm-project/vllm@d1fcf9bb, v1/worker/gpu/spec_decode.
"""
import asyncio
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache, partial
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
            self._accumulate(features, predicted, verified, accepted)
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
        # Decode combines observation and next-proposal prediction.
        # Prefill only advances the cadence and has no rows to accumulate.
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
        """Publish the delayed scores and post-stop caps in a single packet."""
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
    def publish(cls, predicted, remaining, step, last=None):
        # PD knows the initial cap on the host. Keep that first prior on the
        # same device as the cap to avoid waiting for a device-to-host copy.
        prior = torch.ones_like(predicted, device=remaining.device) if last is None else last.current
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


def cost_table(samples, limit, graph_limit, minimum=1e-6, *, exact_sizes=()):
    """Map batch sizes or token counts to execution costs.

    Exact plans apply only at their measured size. They can be faster than smaller eager calls.
    """
    points = sorted((n, t) for n, t in samples.items() if n not in exact_sizes)
    if not points or min(samples) <= 0 or not np.isfinite(list(samples.values())).all():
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
    for size in exact_sizes:
        result[size] = samples[size]
    return result.clip(min=minimum)


def _expected_tokens(stale, available, full_rows=()):
    """Expected committed tokens for each feasible prefix budget."""
    batch, width = stale.shape
    if full_rows:
        # A mandatory prefix contributes its own expected gain. Only
        # optional positions compete for the remaining verification slots.
        required = np.zeros(batch, dtype=bool)
        required[list(full_rows)] = True
        fixed = _expected_tokens(stale[required], available[required])
        optional = _expected_tokens(stale[~required], available[~required])
        return np.pad(optional + fixed[-1], (fixed.size - 1, 0))
    survival = np.cumprod(stale, axis=1, dtype=np.float64)
    if batch == 1:
        scores = survival[0, :available[0]]
    else:
        scores = np.sort(survival[np.arange(width) < available[:, None]])[::-1]
    gain = np.empty(scores.size + 1)
    gain[0] = 0.
    np.cumsum(scores, out=gain[1:])
    return batch + gain


def _budget_pair(expected, batch, draft_ms, verify_ms, native_ms=None, overhead_ms=0., native_overhead_ms=None,
                 *, local_ms=None):
    """Return the packed optimum and the optimum if native replay is
    possible."""
    common = draft_ms[batch] + overhead_ms
    costs = common + verify_ms[batch:batch + expected.size]
    if local_ms is not None:
        costs += local_ms[:expected.size]
    throughput = expected / costs
    packed = int(throughput.argmax())
    if native_ms is None:
        return packed, packed
    best = packed
    # A local packed replay never refills. Even the last bucket can
    # profitably stop short of its final KV write.
    native_common = common if native_overhead_ms is None else draft_ms[batch] + native_overhead_ms
    if local_ms is not None:
        native_common += local_ms[-1]
    if expected[-1] / (native_common + native_ms) > throughput[best]:
        best = expected.size - 1
    return packed, best


def choose_budget(stale, available, draft_ms, verify_ms):
    """Maximize expected committed tokens per ms for a single packed launch."""
    return _budget_pair(_expected_tokens(stale, available), len(stale), draft_ms, verify_ms)[0]


def _unpadded_budgets(expected, batch, draft_ms, verify_ms, native_ms=None, *, local_ms=None):
    """Price local eager or mixed verification for each DP draft batch bound.

    Only the query and projection are padded. Mixed target and native prices already include the local selector and KV
    writes. Pure eager decode adds them here. All ranks select a column from the existing DP gather.
    """
    local = verify_ms[batch:batch + expected.size]
    if local_ms is not None:
        local = local + local_ms[:expected.size]
    local = local.copy()
    if native_ms is not None:
        local[-1] = native_ms
    drafts = draft_ms[batch:]
    lower, upper = 0, expected.size
    if drafts.size * expected.size > 32768 and np.isfinite(local).all() and np.isfinite(drafts).all():
        minimum, maximum = drafts.min(), drafts.max()
        if minimum + local.min() > 0 and np.isfinite(expected).all() and (np.diff(expected) >= 0).all():
            # The smallest maximizing prefix cannot decrease with draft cost.
            # Retain near-ties at both ends so float rounding cannot clip a winner.
            ends = expected[None, :] / (np.array([minimum, maximum])[:, None] + local)
            peaks = ends.max(axis=1)
            tolerance = 128 * np.finfo(ends.dtype).eps * np.maximum(np.abs(peaks), np.finfo(ends.dtype).tiny)
            lower = int(np.flatnonzero(ends[0] >= peaks[0] - tolerance[0])[0])
            upper = int(np.flatnonzero(ends[1] >= peaks[1] - tolerance[1])[-1]) + 1
    if upper - lower == 1:
        return [0] * (batch - 1) + [lower] * drafts.size
    costs = drafts[:, None] + local[lower:upper]
    np.divide(expected[lower:upper], costs, out=costs)
    return [0] * (batch - 1) + (costs.argmax(axis=1) + lower).tolist()


def _prefix_ranks(current, available, full_rows=()):
    """Order eligible positions independently of the delayed budget."""
    batch, width = current.shape
    valid = torch.arange(width, device=current.device) < available[:, None]
    survival = current.float().cumprod(-1)
    if full_rows:
        # Reserve the processor rows before ranking ordinary requests.
        # Apply the remaining-token cap even to reserved rows.
        survival[list(full_rows)] = torch.inf
    survival.masked_fill_(~valid, -1.)
    order = survival.flatten().argsort(descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(0, order, torch.arange(order.numel(), device=current.device))
    return ranks.view(batch, width)


def allocate_prefixes(current, available, budget, full_rows=()):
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
    return (_prefix_ranks(current, available, full_rows) < budget).sum(-1)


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
    full_rows: tuple[int, ...] = ()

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
        self.route_streak = {}

    def _observe_route(self, key, native):
        """Retire a missing layout's stale quote after sustained use of its
        peer.

        Count only measured intervals of this capacity. Keep the active layout's median.
        """
        previous, count = self.route_streak.get(key, (native, 0))
        count = count + 1 if previous == native else 1
        if count == self.MAX_ABSENCE:
            self.mode_samples.pop((key, not native), None)
            if native:
                self.packed_samples.pop(key, None)
                self.packed_overheads.pop(key, None)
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


class _ReplayPrices:
    """One row per request capacity, one column per physical packed graph.

    The global capacity is not known until the DP gather. Score every possible capacity together and refresh just the
    row observed at runtime. Only the largest owner can select native replay.
    """

    def __init__(self, policy, fit):
        self.batches = tuple(policy.batches)
        self.projection = policy.target_projection
        grids = [packed_token_sizes(c, policy.width) for c in self.batches]
        size = max(map(len, grids))
        self.tokens = np.array([g + (g[-1],) * (size - len(g)) for g in grids])
        # Interleave both KPool modes in one owner vote. Use Python integers
        # only when a custom grid exceeds the signed metadata word.
        dtype = np.int64 if size < PackedBatch.ROUTE_BITS // 2 else object
        self.native_bits = np.array([4 << (2 * i) for i in range(size)], dtype=dtype)
        self.native_shapes = {}
        self.packed = np.full(self.tokens.shape, np.inf)
        self.rows = np.arange(len(grids))
        self.native_base = np.zeros(len(grids))
        for capacity in policy.batches:
            if (fit, capacity) in policy.target:
                self.refresh(policy, (fit, capacity))

    def refresh(self, policy, key):
        _, capacity = key
        index = policy.batches.index(capacity)
        target = policy.target[key]
        overhead = native_overhead = 0.
        if policy.timing is not None:
            target = policy.timing.packed_costs(key, target, policy.width)
            overhead, native_overhead = policy.timing.route_costs(key)
        query = policy.draft[capacity]
        self.packed[index] = target[self.tokens[index]] + (query + overhead)
        self.native_base[index] = query + native_overhead

    def budgets(self, expected, batch, index, local, native):
        # Refill each physical graph up to the owner's remaining draft cap.
        limit = expected.size - 1
        if native is None:
            slots = np.clip(self.tokens - batch, 0, limit)
        else:
            # Native is eligible only for an uncapped block. The refill
            # grid then depends on occupancy alone, even when prices change.
            shape = self.native_shapes.get(batch)
            if shape is None:
                shape = (np.clip(self.tokens - batch, 0, limit), self.tokens[index].searchsorted(batch + limit))
                self.native_shapes[batch] = shape
            slots, full = shape
        costs = self.packed if local is None else self.packed + local[slots]
        if self.projection is not None:
            # The target returns only live rows to the TP-local LM head.
            costs = costs + self.projection[batch + slots]
        rates = expected[slots] / costs
        best = rates.argmax(axis=1)
        votes = slots[self.rows, best].tolist()
        route = 0
        if native is not None:
            # Native profiles already include the projection at this occupancy.
            native_ms = self.native_base[index] + native
            if local is not None:
                native_ms += local[limit]
            if native_ms <= costs[index, full]:
                native_rate = expected[limit] / native_ms
                if native_rate >= rates[index, best[index]]:
                    route = PackedBatch.NATIVE_OPTIMAL
                else:
                    # A peer can force an intermediate graph. Compare its
                    # refilled prefix (including local KV writes) to native
                    # now, while the owner still has its expected gains.
                    wins = native_rate >= rates[index, :full + 1]
                    route = int(wins @ self.native_bits[:full + 1])
        return votes, route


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
        self.target_projection = None
        self.native = {}
        self.native_live = {}
        self.local_costs = {}
        self.shared_prices = {}
        self.mixed_target = {}
        self.mixed_native = None
        self.mixed_draft = None
        self.all_fit_limit = 0
        self.draft = None
        self._static_layouts = {}
        self.timing = None
        self.ep_refill = False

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
    def _measure_target(agent, inputs, overrides, *, projection_costs=None):
        """Time the target, optionally caching separate live-row head costs.

        With projection_costs, return only the decoder time. Otherwise include projection in the measured interval.
        """
        def forward():
            output = agent._forward_impl(inputs, decode_warmup_kwargs=overrides)
            hidden, _ = agent.spec_agent.update_main_model_outputs(output, inputs)
            return hidden

        def run():
            # Include projection and TP collectives on every rank, but not sampling.
            agent.get_logits(forward())

        hidden = forward()
        agent.get_logits(hidden)
        if projection_costs is not None:
            # Projection depends on live rows, not request capacity or KPool
            # mode. Include one row for batches below the smallest capture.
            for rows in (1, hidden.size(-2)):
                if rows not in projection_costs:
                    project = partial(agent.get_logits, hidden[..., :rows, :])
                    project()
                    projection_costs[rows] = median(median_latency(project) for _ in range(3))
            run = forward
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
            for overrides in agent._decode_warmup_variants():
                fit = bool(overrides.get('kpool_all_fit'))
                curves, native = self._profile_unpadded_target(agent, batches, overrides, global_decode=True)
                for batch, curve in curves.items():
                    # Full eager blocks bypass packing. Native is a different
                    # path, so do not smooth its price with partial widths.
                    curve[-1] = native[batch]
                    self.target[fit, batch] = curve
        else:
            self._warmup_graph_target(agent, batches)
        if any(all_fit for all_fit, _ in self.target):
            from lmdeploy.pytorch.configurations.glm5_next import kpool_all_fit_limit
            self.all_fit_limit = kpool_all_fit_limit(agent.patched_model.get_model().config)
        else:
            self.all_fit_limit = 0

        if agent.dist_config.dp > 1:
            self._warmup_mixed_target(agent, batches)

    def _warmup_graph_target(self, agent, batches):
        custom = agent.cache_config.cudagraph_capture_batch_sizes is not None
        self.batches = packed_request_sizes(tuple(sorted(batches)), self.width, custom)
        shapes = [(t, b) for b in self.batches for t in packed_token_sizes(b, self.width)]
        self.graphs = sorted({tokens for tokens, _ in shapes})
        costs = {}
        projection_costs = {}
        for tokens, batch in sorted(shapes, reverse=True):
            inputs = agent.inputs_strategy.make_dummy(batch, is_decoding=True, device=agent.device,
                                                       vocab_size=agent.model_config.vocab_size,
                                                       meta=agent.make_dummy_meta)
            # Midpoint graphs can contain unequal query lengths.
            q, extra = divmod(tokens, batch)
            verified = inputs.seq_length.new_full((batch,), q - 1)
            if extra:
                verified[:extra].add_(1)
            for overrides in agent._decode_warmup_variants():
                profile = self.profile_inputs(agent, inputs, overrides)
                packed = VerificationLayout.build(verified, self.width, tokens).pack(profile)
                packed.packed_graph_shape = (batch, tokens)
                if agent.dist_config.dp > 1:
                    packed.build_dp_meta([tokens] * agent.dist_config.world_size)
                    packed.dp_meta.dp_batches = [batch] * agent.dist_config.world_size
                    packed.dp_meta.dp_is_decoding = True
                    agent.patched_model.get_meta().padding_batch_size = tokens
                table = costs.setdefault((bool(overrides.get('kpool_all_fit')), batch), {})
                table[tokens] = self._measure_target(agent, packed, overrides, projection_costs=projection_costs)
        if agent.dist_config.dp > 1:
            agent.patched_model.get_meta().padding_batch_size = None
            # DP shares the decoder graph, but each replica can exhaust its
            # eligible drafts before filling the physical token capacity.
            self.target_projection = cost_table(projection_costs, self.graphs[-1], 0, minimum=0.)
        self.target = {}
        for key, curve in costs.items():
            limit = max(curve)
            target = cost_table(curve, limit, limit)
            if agent.dist_config.dp == 1:
                # DP1 trims graph outputs before get_logits. Only decoder
                # execution follows the capture grid; the head uses live rows.
                target += cost_table(projection_costs, limit, 0, minimum=0.)
            self.target[key] = target

    def _warmup_mixed_target(self, agent, batches):
        self.mixed_target, self.mixed_native = self._profile_unpadded_target(agent, batches, {}, global_decode=False)

    def _profile_unpadded_target(self, agent, batches, overrides, *, global_decode):
        """Measure eager decode or the local decode side of a mixed step.

        Keep equal synthetic work across ranks and price both request occupancy and token count. A global prefill
        dispatch uses a separate, sparser set of samples.
        """
        limit = agent.cache_config.max_batches
        widths = range(1, self.width) if global_decode else sorted({1, self.width // 2, self.width - 1})
        samples = {width: {} for width in [*widths, self.width]}
        partial = {}
        has_adapters = bool(getattr(agent, 'adapters', None))
        replay_batches = set()
        if not global_decode and getattr(agent.cache_config, 'dflash2_piecewise', False):
            replay_batches = agent.patched_model.get_mixed_native_batch_sizes(self.width)
        # Keep EP forwards in the same order on every rank, regardless of local
        # adapters. Anchor the eager curve just below each run of exact plans,
        # even if every configured decode batch happens to hit a plan.
        probes = batches
        if replay_batches:
            anchors = {b - 1 for b in replay_batches}
            probes = sorted(set(batches) | replay_batches | anchors, reverse=True)
        for batch in probes:
            inputs = agent.inputs_strategy.make_dummy(batch, is_decoding=True, device=agent.device,
                                                       vocab_size=agent.model_config.vocab_size,
                                                       meta=agent.make_dummy_meta)
            profile = self.profile_inputs(agent, inputs, overrides)
            # Dummy rows carry zero adapter IDs. Real adapter-free mixed steps
            # omit them, which permits native verification to replay a prefill plan.
            if not global_decode and not has_adapters:
                profile.local_adapter_ids = None

            def measure(tokens):
                query = profile
                if tokens < batch * self.width:
                    width, extra = divmod(tokens, batch)
                    verified = profile.seq_length.new_full((batch,), width - 1)
                    if extra:
                        verified[:extra].add_(1)
                    query = VerificationLayout.build(verified, self.width, tokens).pack(profile)
                if agent.dist_config.dp > 1:
                    query.build_dp_meta([tokens] * agent.dist_config.world_size)
                    query.dp_meta.dp_batches = [batch] * agent.dist_config.world_size
                    query.dp_meta.dp_is_decoding = global_decode
                return self._measure_target(agent, query, overrides)

            for width, curve in samples.items():
                if width == self.width or batch in batches:
                    curve[batch] = measure(batch * width)
            if self.width == 2 and batch > 1:
                # K=1 has no uniform partial width between anchors and native.
                partial[batch] = measure(2 * batch - 1)

        # Adapter-bearing queries are eager even at an exact plan size.
        native = cost_table(samples.pop(self.width), limit, 0, exact_sizes=() if has_adapters else replay_batches)
        curves = {width: cost_table(curve, limit, 0) for width, curve in samples.items()}
        if partial and 1 in samples[1]:
            partial[1] = samples[1][1]  # 2B - 1 is the anchor at B=1.
        partial_curve = cost_table(partial, limit, 0) if partial else None
        target = {}
        for batch in range(1, limit + 1):
            prices = {width * batch: curve[batch] for width, curve in curves.items()}
            if partial_curve is not None and batch > 1:
                prices[2 * batch - 1] = partial_curve[batch]
            target[batch] = cost_table(prices, batch * self.width, 0)
        return target, native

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
        self.shared_prices.clear()
        spec = agent.spec_agent
        limit = agent.cache_config.max_batches

        def query_costs(measured, graph_limit):
            if graph_limit and agent.dist_config.dp == 1:
                # DP1 trims the graph output before projecting the masks.
                query = {b: cost for (b, w), cost in measured.items() if w == self.width}
                head = {b: spec.projection_costs[b, self.width] for b in query}
                return (cost_table(query, limit, graph_limit, minimum=0.)
                        + cost_table(head, limit, 0, minimum=0.))
            samples = {b: cost + spec.projection_costs[b, w] for (b, w), cost in measured.items() if w == self.width}
            return cost_table(samples, limit, graph_limit, minimum=0.)

        def context_costs(width):
            samples = {b: cost for (b, w), cost in spec.context_costs.items() if w == width}
            return cost_table(samples, limit, 0, minimum=0.)

        # The selector replays its own local request bucket even in a
        # mixed round. Only materialization scales with the B + V KV rows.
        graph_limit = limit if self.graphs else 0
        self.draft = query_costs(spec.profile_costs, graph_limit)
        selector = cost_table({b: cost for (b, w), cost in spec.selector_costs.items() if w == self.width},
                              limit, graph_limit, minimum=0.)
        anchors = selector + context_costs(1)
        full = np.maximum(anchors, selector + context_costs(self.width))
        for batch in range(1, limit + 1):
            self.local_costs[batch] = np.linspace(anchors[batch], full[batch], batch * (self.width - 1) + 1)
        if agent.dist_config.dp > 1:
            self.mixed_draft = query_costs(spec.mixed_profile_costs, 0)
            self.mixed_native += full
            for batch, curve in self.mixed_target.items():
                curve[batch:] += self.local_costs[batch]
        self.warmup_native_live(agent, limit)
        if agent.need_output:
            self.estimator = AcceptanceEstimator(self.width - 1, agent.device)
            if self.graphs:
                self.estimator.capture_updates(limit)
            if self.graphs and agent.dist_config.dp > 1:
                self.timing = DecodeTiming()
        dist = agent.dist_config
        self.ep_refill = (dist.dp == 8 and dist.attn_tp == 1 and dist.ep == dist.dp)

    def _graph_budgets(self, fit, expected, batch, capacity, native):
        """Vote once per possible shared request bucket in the same DP
        gather."""
        prices = self.shared_prices.get(fit)
        if prices is None or prices.batches != tuple(self.batches):
            prices = self.shared_prices[fit] = _ReplayPrices(self, fit)
        return prices.budgets(expected, batch, self.batches.index(capacity), self.local_costs.get(batch), native)

    def prepare(self, agent, inputs, extra, stopping, *, full_rows=()):
        """Publish owner budgets through the existing CPU DP metadata
        gather."""
        tp = agent.dist_config.attn_tp
        group = agent.dist_ctx.attn_tp_group if tp > 1 else None
        plan = PackedBatch(self, inputs, extra, agent.rank, agent.rank // tp * tp, group)
        distributed = agent.dist_config.dp > 1
        if distributed:
            # Eager draft queries pad to the largest peer, without graph rounding.
            bounds = len(self.batches) if self.graphs else len(self.draft) - 1
            plan.shared_budgets = [0] * ((bounds - 1) * (1 + bool(self.all_fit_limit)))
        if inputs.is_decoding and not inputs.is_dummy and agent.need_output:
            if extra.draft_confidence is None or extra.draft_features is None:
                raise RuntimeError('Missing request-owned DFlash2 predictions.')
            stale, available = extra.draft_confidence.budget_inputs(self.step)
            plan.available = (stopping.num_appendable_ids - 1).clamp(0, self.width - 1)
            plan.limit = int(available.sum())
            batch = len(available)
            capacity = padded_tokens(self.batches, batch) if self.graphs else batch
            plan.full_rows = full_rows
            expected = _expected_tokens(stale, available, full_rows)
            can_fill = plan.limit == batch * (self.width - 1)

            def budgets(all_fit):
                key = all_fit, capacity
                native = None
                if self.graphs and can_fill:
                    native = self.native_live.get((all_fit, batch), self.native.get(key))
                if distributed:
                    if self.graphs:
                        votes, route = self._graph_budgets(all_fit, expected, batch, capacity, native)
                        index = self.batches.index(capacity)
                    else:
                        votes = _unpadded_budgets(expected, batch, self.draft, self.target[key],
                                                  local_ms=self.local_costs.get(batch))
                        index, route = batch - 1, 0
                    start = int(all_fit) * (bounds - 1)
                    plan.shared_budgets[start:start + bounds - 1] = votes[1:]
                    return votes[index], route

                # Local replay and eager execution never refill.
                target = self.target[key]
                _, best = _budget_pair(expected, batch, self.draft, target, native,
                                       local_ms=self.local_costs.get(batch))
                use_native = native is not None and best == plan.limit and native <= target[batch * self.width]
                return best, PackedBatch.NATIVE_OPTIMAL if use_native else 0

            if distributed:
                plan.budget, plan.native_mask = budgets(False)
                if self.all_fit_limit and inputs.max_kv_seqlen <= self.all_fit_limit:
                    plan.fit_budget, route = budgets(True)
                    plan.native_mask |= route << 1
                # The existing gather decides the global mode. Price the
                # alternative using local decode under global prefill.
                native = self.mixed_native[batch] if can_fill else None
                plan.mixed_budgets = _unpadded_budgets(expected, batch, self.mixed_draft,
                                                       self.mixed_target[batch], native)
            else:
                plan.budget, route = budgets(0 < inputs.max_kv_seqlen <= self.all_fit_limit)
                plan.full_block = route == PackedBatch.NATIVE_OPTIMAL
        return plan


@dataclass
class PackedBatch:
    """Resolve one call across TP/DP without ever voting on a common V."""

    # Two bits per decision, one for each KPool variant.
    NATIVE_OPTIMAL = 1
    # Bit pair zero is the unconditional preference. Subsequent pairs
    # correspond to packed graph columns, with 31 pairs per signed int64.
    ROUTE_BITS = 62
    # The top non-sign bit is free even when route words spill.
    HAS_FULL_ROWS = 1 << ROUTE_BITS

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
    fit_budget: int = 0
    mixed_budgets: list[int] | None = None
    shared_budgets: list[int] | None = None
    native_mask: int = 0
    graph_shape: tuple[int, int] | None = None
    full_rows: tuple[int, ...] = ()
    staged_budget: tuple[torch.Tensor, object] | None = None

    def stage_budget(self, stopping):
        """Copy the previous prediction and exact post-stop caps before
        proposing again."""
        if self.layout is not None and self.rank == self.leader and not self.original.is_dummy:
            self.staged_budget = DraftConfidence.stage(self.extra.draft_confidence.current,
                                                       stopping.num_appendable_ids, self.policy.step)

    def values(self):
        """One owner vote for each possible global execution mode."""
        mixed = self.mixed_budgets
        if mixed is None:
            # Prefill, dummy and non-owner ranks use the same packet size.
            mixed = [0] * (len(self.policy.mixed_draft) - 1)
        fields = [self.leader, self.limit, self.budget, self.fit_budget, self.native_mask]
        if self.shared_budgets is not None and self.policy.graphs and self.policy.width >= self.ROUTE_BITS // 2:
            # Only wide custom grids need extra words. Keep the usual
            # request packet and all existing collective calls unchanged.
            mask = (1 << self.ROUTE_BITS) - 1
            fields[4] &= mask
            mixed = [*mixed, *((self.native_mask >> i) & mask
                               for i in range(self.ROUTE_BITS, 2 * (self.policy.width + 1), self.ROUTE_BITS))]
        if self.full_rows:
            fields[4] |= self.HAS_FULL_ROWS
        return [*fields, *mixed, *(self.shared_budgets or ())]

    def _peak_replica_ms(self, leaders, idle, batches, budgets):
        """Estimate the slowest replica's unshared device time."""
        # Consecutive DP gathers include time spent waiting for peers. Sum
        # costs per owner first: the largest batch may have fewer live rows
        # than a smaller peer. Native timing already includes the target head.
        projection = None if self.full_block else self.policy.target_projection
        peak = 0.
        for rank, leader in enumerate(leaders):
            if rank != leader or idle[rank]:
                continue
            batch, budget = batches[rank], budgets[rank]
            local = self.policy.local_costs.get(batch)
            cost = local[budget] if local is not None else 0.
            if projection is not None:
                cost += projection[batch + budget]
            peak = max(peak, cost)
        return peak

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
        full = batches * self.policy.width
        largest = int(batches.max())
        if global_decode:
            budgets = votes[:, 2 + int(fit)]
            if self.shared_budgets:
                if self.policy.graphs:
                    sizes = self.policy.batches
                    index = sizes.index(padded_tokens(sizes, largest))
                    bounds = len(sizes)
                else:
                    index = largest - 1
                    bounds = len(self.policy.draft) - 1
                if index:
                    # The smallest bucket always uses the local vote. The
                    # remaining votes follow the mixed budgets, by KPool mode.
                    shared = votes[:, -len(self.shared_budgets):]
                    budgets = shared[:, int(fit) * (bounds - 1) + index - 1]
        else:
            budgets = votes[:, 5 + largest - 1]
        # A required prefix can force a larger physical graph. Keep the
        # other owners' votes instead of refilling them to that width.
        constrained = votes[:, 4].max() >= self.HAS_FULL_ROWS
        if not global_decode and self.policy.ep_refill and not constrained:
            # EP already waits for the largest prefill. When even the
            # combined maximum decode work fits inside one such peer,
            # reuse the available prefixes instead of paying for a
            # variable layout on the short side of the same collective.
            # This is a cost heuristic. Keep EOS and length caps intact.
            active_decode = decoding & ~idle
            prefill = original_tokens[~decoding & ~idle]
            if prefill.size and int(prefill.max()) >= int(full[active_decode].sum()):
                budgets = np.where(active_decode, votes[:, 1], budgets)
        tokens = np.where(decoding, batches + budgets, original_tokens)
        if global_decode and self.policy.graphs:
            # Size the packed fallback once, independently of native prices.
            capacity, physical = packed_graph_shape(self.policy.batches, largest, int(tokens.max()), self.policy.width)
            if not constrained:
                budgets = np.minimum(votes[:, 1], physical - batches)
                tokens = batches + budgets
            # Only an uncapped owner of the largest batch can switch all
            # replicas to native. Use the actual shared physical graph.
            eligible = (((batches + votes[:, 1] == full) | idle) & (original_tokens == full)).all()
            if constrained:
                eligible = eligible and ((tokens == full) | idle).all()
            column = packed_token_sizes(capacity, self.policy.width).index(physical)
            bit = 2 * (column + 1) + int(fit)
            match = self.NATIVE_OPTIMAL << int(fit)
            if bit < self.ROUTE_BITS:
                preferred = votes[:, 4] & (match | (1 << bit))
            else:
                word, offset = divmod(bit, self.ROUTE_BITS)
                extra = 4 + len(self.policy.mixed_draft) + word - 1
                preferred = (votes[:, 4] & match) | (votes[:, extra] & (1 << offset))
            self.full_block = bool(eligible and ((preferred != 0) & (batches == largest) & ~idle).any())
            if self.full_block:
                budgets = votes[:, 1]
                tokens = full
            else:
                self.graph_shape = capacity, physical
            if self.policy.timing is not None:
                key = fit, capacity
                if self.full_block:
                    target = self.policy.native_live.get((fit, largest), self.policy.native.get(key))
                else:
                    target = self.policy.target[key][physical]
                device_ms = self.policy.draft[largest] + target
                device_ms += self._peak_replica_ms(leaders, idle, batches, budgets)
                self.policy.timing.update(key, device_ms, time.perf_counter(), native=self.full_block, tokens=physical)
                if fit in self.policy.shared_prices:
                    self.policy.shared_prices[fit].refresh(self.policy, key)
        elif self.policy.timing is not None:
            self.policy.timing.previous = None
        active = decoding & ~idle
        if not global_decode:
            # All EP ranks must publish the original physical dummy rows
            # when a mixed round reuses the full native target layout.
            self.full_block = bool(active.any() and ((tokens == full) | ~active).all())
            if self.full_block:
                tokens = np.where(decoding, full, tokens)
        if (not global_decode or not self.policy.graphs) and active[self.rank]:
            # Without graph replay each TP group owns its query layout.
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
        if local and not self.full_block:
            full = self.budget == batch * (self.policy.width - 1)
            self.full_block = full and not self.policy.graphs
            if self.policy.graphs:
                self.graph_shape = packed_graph_shape(self.policy.batches, batch, batch + self.budget,
                                                      self.policy.width)
        self.layout = self.policy.static_layout(inputs.seq_length, self.budget)
        if self.full_block:
            return inputs
        if self.layout is None:
            if self.rank == self.leader:
                verified = (self.available if self.budget == self.limit else
                            allocate_prefixes(self.extra.draft_confidence.current, self.available, self.budget,
                                              self.full_rows))
            else:
                verified = inputs.seq_length.new_empty(batch)
            if self.group is not None:
                dist.broadcast(verified, src=self.leader, group=self.group.gpu_group)
            self.layout = VerificationLayout.build(verified, self.policy.width, batch + self.budget)
        packed = self.layout.pack(inputs)
        packed.packed_graph_shape = self.graph_shape
        return packed

    def restore(self, packed, output=None):
        if self.full_block:
            # Keep the layout on the plan for feedback and estimator labels.
            self.extra.verification_layout = None
            return packed
        if self.layout is None:
            return packed
        # From this point the engine again owns a full proposal window.
        # The target's auxiliary output and logits remain physically packed.
        if output is not None:
            # The speculative strategy consumes all packed logits. Keep
            # the physical lengths until the common output slice is done.
            output['seq_length'] = packed.seq_length
        self.extra.verification_layout = replace(self.layout, context_ids=packed.input_ids,
                                                  context_lengths=packed.packed_q_lengths, full_rows=self.full_rows)
        return self.original.clone(dp_meta=packed.dp_meta)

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
            if self.staged_budget is None:
                extra.draft_confidence = DraftConfidence.publish(predicted, stopping.num_appendable_ids,
                                                                self.policy.step, previous)
            else:
                extra.draft_confidence = DraftConfidence(predicted, *self.staged_budget)
        self.policy.step += 1
