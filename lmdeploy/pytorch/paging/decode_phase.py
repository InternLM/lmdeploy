# Copyright (c) OpenMMLab. All rights reserved.
"""Schedule single-token AR rows with a four-token concept clock."""
from functools import lru_cache
from itertools import combinations, product

_PERIOD = 4
_PREDICTOR_COST = 0.85
_REINDEX_COST = 0.25
# Charge for draining every held step and reindexing its rows. Two phases
# that meet can then save one Predictor launch per complete cycle. Cap the
# estimate at the first full cycle that repays the longest transition.
_MAX_HOLDS = _PERIOD - 1
_BREAK_EVEN_CYCLES = int(_MAX_HOLDS * (1.0 + _REINDEX_COST) / _PREDICTOR_COST) + 1
_MAX_LOOKAHEAD = _MAX_HOLDS + _PERIOD * _BREAK_EVEN_CYCLES


@lru_cache(maxsize=128)
def _transitions(phases):
    """Enumerate shortest ways to meet a moving, occupied phase."""
    options = []
    for anchor in phases:
        waits = tuple((p - anchor) % _PERIOD for p in phases)
        span = max(waits)
        for holds in product(*(combinations(range(span), n) for n in waits)):
            options.append(tuple(tuple(p for p, hold in zip(phases, holds) if t in hold) for t in range(span)))
    return options


def _cost(counts, steps, holds):
    """Compare equal output counts, including the smaller draining batches."""
    remaining = [steps if count else 0 for count in counts]
    pos = list(range(_PERIOD))
    cost = 0.
    for t in range(steps + len(holds)):
        wait = holds[t] if t < len(holds) else ()
        active = [p for p in range(_PERIOD) if remaining[p] and p not in wait]
        text = sum(counts[p] for p in active)
        concept = sum(counts[p] for p in active if pos[p] == _PERIOD - 1)
        # One text backbone launch per nonempty step, one Predictor per occupied
        # concept step. Row-linear terms cancel when each row emits equal work.
        if text:
            # H200 BF16 B1..32: text-only body 3.1..3.7 ms; starting the
            # Predictor added 3.1..3.6 ms. Discount its gain to include the LM head.
            cost += 1.0 + _PREDICTOR_COST * bool(concept)
        for p in active:
            remaining[p] -= 1
            pos[p] = (pos[p] + 1) % _PERIOD
    return cost


@lru_cache(maxsize=256)
def choose_transition(counts, steps, target_phase=None):
    phases = tuple(p for p, count in enumerate(counts) if count)
    if len(phases) < 2:
        return ()
    baseline = _cost(counts, steps, ())
    best = (baseline, 0, 0)
    selected = ()
    for holds in _transitions(phases):
        if target_phase is not None and any(target_phase in mask for mask in holds):
            continue
        deferred = sum(counts[p] for row in holds for p in row)
        # Reindex and restore on each transition. A tie keeps the full batch.
        estimate = _cost(counts, steps, holds) + _REINDEX_COST * len(holds)
        score = (round(estimate, 6), deferred, len(holds))
        if score < best:
            best, selected = score, holds
    return selected


class DecodePhasePolicy:
    """Track only submitted positions, independently of asynchronous output
    delivery."""

    def __init__(self, align: bool = True):
        self.allow_alignment = align
        self.reset()

    def reset(self):
        self.positions = {}
        self.target_phase = None
        self.cohort = None
        self.plan = []
        self.bypasses = {}

    def after_dispatch(self, rows, inputs):
        dec = len(rows) if inputs is None else getattr(inputs, 'num_decode_requests', 0)
        # A mixed step advances the resident requests too. A pure prefill does not.
        if dec and self.target_phase is not None:
            self.target_phase = (self.target_phase + 1) % _PERIOD
        if inputs is None:
            for s in rows:
                self.positions[s.seq_id] += 1
            return
        self.plan.clear()
        self.cohort = None
        for s in rows[:dec]:
            self.positions[s.seq_id] += 1
        info = inputs.sequence_info
        if info is not None:
            for s, h, n in zip(rows[dec:], info.history_lengths, info.query_lengths, strict=True):
                self.positions[s.seq_id] = h + n

    def forget_finished(self, live):
        self.positions = {k: v for k, v in self.positions.items() if k in live}
        if not self.positions:
            self.target_phase = None
            self.cohort = None
            self.plan.clear()

    def held_rows(self, rows, has_waiters=False):
        if (not self.allow_alignment or has_waiters or len(rows) < 2
                or any(s.return_logits or s.return_ce_loss or s.return_routed_experts for s in rows)):
            self.plan.clear()
            self.cohort = None
            return ()
        ids = frozenset(s.seq_id for s in rows)
        if self.cohort != ids:
            self.cohort = ids
            self.plan.clear()
            if not ids.issubset(self.positions):
                return ()
            groups = [[] for _ in range(_PERIOD)]
            for s in rows:
                groups[self.positions[s.seq_id] % _PERIOD].append(s.seq_id)
            # A capped horizon avoids assuming every request reaches max_new_tokens.
            remaining = min(s.sampling_param.max_new_tokens - s.num_new_tokens - getattr(s, 'output_pending', False)
                            for s in rows)
            steps = min(_MAX_LOOKAHEAD, remaining)
            if steps < _PERIOD:
                return ()
            # Keep aligned rows moving across admissions. Each hold reduces
            # (row_phase - target_phase) % _PERIOD by one, bounding the total wait
            # at three steps even if a new prefill interrupts every transition.
            if self.target_phase is not None:
                while not groups[self.target_phase]:
                    self.target_phase = (self.target_phase + 1) % _PERIOD
            masks = choose_transition(tuple(map(len, groups)), steps, self.target_phase)
            if not masks:
                return ()
            if self.target_phase is None:
                delayed = {p for mask in masks for p in mask}
                self.target_phase = next(p for p, group in enumerate(groups) if group and p not in delayed)
            self.plan = [frozenset(k for p in mask for k in groups[p]) for mask in masks]
        if not self.plan:
            return ()
        return self.plan.pop(0)

    def order_prefill(self, waiting, slots, budget, reorderer, mixed, turn_policy):
        """Preserve the original priority lanes and serve repeatedly bypassed
        requests."""
        if slots <= 0 or len(waiting) < 2:
            return waiting
        scheduler = reorderer.prefill_scheduler
        prefix = []
        costs = {}
        for seq in waiting[:4 * scheduler.scheduler_config.max_batches]:
            if (scheduler.load_coordinator.is_remote_ready(seq)
                    or reorderer._get_reorder_info(seq).is_nonfinal_long_prefill):
                break
            costs[seq.seq_id] = scheduler._prefill_admission_token_count(seq)
            prefix.append(seq)
        if len(prefix) <= 1 or (len(prefix) <= slots and sum(costs.values()) <= budget):
            return waiting

        def preview(order):
            chosen = []
            left = budget
            for seq in order:
                size = costs[seq.seq_id]
                if size > left:
                    if turn_policy.allows_nonfinal_long_prefill:
                        break
                    continue
                chosen.append(seq)
                left -= size
                if len(chosen) == slots:
                    break
            return chosen

        regular = preview(prefix)
        resident = {(h + int(mixed)) % _PERIOD for h in self.positions.values()}
        phases = {s.seq_id: s.num_valid_ids % _PERIOD for s in prefix}

        def score(rows):
            return len(resident.union(phases[s.seq_id] for s in rows))

        best = score(regular)
        if best <= 1 or len(resident) == _PERIOD:
            return waiting
        urgent = {k for k in phases if self.bypasses.get(k, 0) >= 3}
        chosen = None
        must_serve = urgent.intersection(s.seq_id for s in regular)
        for target in range(_PERIOD):
            order = sorted(prefix, key=lambda s: (s.seq_id not in urgent, phases[s.seq_id] != target))
            selected = preview(order)
            if (len(selected) != len(regular) or score(selected) >= best
                    or not must_serve.issubset(s.seq_id for s in selected)):
                continue
            chosen, best = order, score(selected)
        if chosen is None:
            return waiting
        chosen_ids = {s.seq_id for s in preview(chosen)}
        self.bypasses = {s.seq_id: self.bypasses.get(s.seq_id, 0) + 1 for s in prefix if s.seq_id not in chosen_ids}
        return chosen + waiting[len(prefix):]
