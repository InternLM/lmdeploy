# Copyright (c) OpenMMLab. All rights reserved.
"""Confidence-gated Adaptive Verification (AV) for DeepSeek-V4.1 DSpark.

All AV state, survival-probability budget selection, async pinned D2H
stale-confidence buffering, variable-width packed verification layouts, and
packed rejection sampling live in this standalone module so existing
``lmdeploy/pytorch/spec_decode/`` files remain thin capability-gated adapters.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends.rejection_sampling import PLACEHOLDER_TOKEN_ID
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.utils import get_logger

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only fallback environments
    triton = None
    tl = None

logger = get_logger('lmdeploy')


@dataclass(frozen=True)
class VerificationLayout:
    """Per-step packed verification geometry produced by DSpark AV.

    ``verified[b]`` is the number of drafted tokens verified for request ``b``
    (in ``[0, max_spec_tokens]``). Target forward runs ``q_seqlens[b] = 1 +
    verified[b]`` queries packed contiguously across the batch (``T_live =
    sum(q_seqlens)``).
    """

    verified: torch.Tensor
    q_seqlens: torch.Tensor
    offsets: torch.Tensor
    rows: torch.Tensor
    columns: torch.Tensor
    restore: torch.Tensor
    anchors_only: bool
    draft_budget: int
    max_spec_tokens: int
    batch_capacity: int
    token_capacity: int
    full_rows: bool = False


def packed_request_sizes(batches: Iterable[int], width: int) -> tuple[int, ...]:
    """Return sorted CUDA-graph request capacities for packed verification."""
    uniq = sorted({int(b) for b in batches if int(b) > 0})
    if not uniq:
        return (1,)
    if width >= 6:
        mids = [n + n // 2 for n in (4, 8) if n in uniq and 2 * n in uniq]
        uniq = sorted(set(uniq).union(mids))
    return tuple(uniq)


def packed_token_sizes(capacity: int, width: int) -> tuple[int, ...]:
    """Return monotonically increasing token capacities for one request bucket."""
    capacity = max(1, int(capacity))
    width = max(1, int(width))
    limit = capacity * width
    if limit <= capacity:
        return (capacity,)
    if capacity not in (4, 6, 8, 12, 16) or width < 4:
        return tuple(range(capacity, limit + 1, capacity))
    sizes: list[int] = [capacity]
    low = max(8, capacity)
    while low < limit:
        step = max(1, low // 4)
        for n in range(low, min(2 * low, limit), step):
            if n >= capacity and n not in sizes:
                sizes.append(n)
        low *= 2
    if limit not in sizes:
        sizes.append(limit)
    return tuple(sorted(sizes))


def padded_tokens(sizes: Iterable[int], tokens: int) -> int:
    """Return the smallest captured bucket ``>= tokens``."""
    for size in sizes:
        if size >= tokens:
            return int(size)
    return int(tokens)


def packed_graph_shape(
    batch_buckets: Iterable[int],
    batch: int,
    tokens: int,
    max_width: int,
) -> tuple[int, int]:
    """Return ``(batch_capacity, token_capacity)`` for packed AV CUDA graphs."""
    return _graph_shape_for_buckets(packed_request_sizes(batch_buckets, max_width), batch, tokens, max_width)


def _graph_shape_for_buckets(req_sizes, batch, tokens, max_width):
    """Use resolved capture sizes verbatim, without inserting uncaptured intermediate buckets."""
    batch_cap = padded_tokens(req_sizes, batch)
    if not batch <= tokens <= batch * max_width:
        raise ValueError(
            f'Invalid packed verification shape: batch={batch}, tokens={tokens}, max_width={max_width}.'
        )
    tok_cap = padded_tokens(packed_token_sizes(batch_cap, max_width), tokens)
    return batch_cap, tok_cap


def has_guided_response_formats(sampling_inputs: Any) -> bool:
    """Return whether any request in ``sampling_inputs`` has an active guided response format."""
    if sampling_inputs is None:
        return False
    rfs = getattr(sampling_inputs, 'response_formats', None)
    return bool(rfs) and any(rf is not None for rf in rfs)


if triton is not None:

    @triton.jit
    def _count_survival_at_least(
        survival_ptr,
        num_slots,
        threshold,
        BLOCK_SIZE: tl.constexpr,
    ):
        count = 0
        for start in range(0, num_slots, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            bits = tl.load(survival_ptr + offsets, mask=offsets < num_slots, other=-1)
            count += tl.sum((bits >= threshold).to(tl.int32))
        return count

    @triton.jit(do_not_specialize=['num_reqs', 'draft_budget'])
    def _assign_draft_token_budget_kernel(
        confidence_probs_ptr,
        confidence_probs_stride,
        idx_mapping_ptr,
        capacities_ptr,
        survival_ptr,
        num_reqs,
        draft_budget,
        NUM_STEPS: tl.constexpr,
        BLOCK_REQS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # Non-negative FP32 probabilities order identically under int32 bitcast.
        for start in range(0, num_reqs, BLOCK_REQS):
            reqs = start + tl.arange(0, BLOCK_REQS)
            mask = reqs < num_reqs
            req_idx = tl.load(idx_mapping_ptr + reqs, mask=mask, other=0)
            cap = tl.load(capacities_ptr + reqs, mask=mask, other=0)
            survival = tl.full([BLOCK_REQS], 1.0, tl.float32)
            for step in tl.static_range(NUM_STEPS):
                prob = tl.load(
                    confidence_probs_ptr + req_idx * confidence_probs_stride + step,
                    mask=mask,
                    other=0.0,
                )
                prob = tl.where(prob >= 0.0, tl.minimum(prob, 1.0), 0.0)
                survival *= prob
                bits = tl.where(step < cap, survival.to(tl.int32, bitcast=True), -1)
                tl.store(survival_ptr + reqs * NUM_STEPS + step, bits, mask=mask)
        tl.debug_barrier()

        num_slots = num_reqs * NUM_STEPS
        lo = 0
        hi = 0x7F800000
        while lo < hi:
            mid = lo + (hi - lo + 1) // 2
            if _count_survival_at_least(survival_ptr, num_slots, mid, BLOCK_SIZE) >= draft_budget:
                lo = mid
            else:
                hi = mid - 1
        ties_left = draft_budget - _count_survival_at_least(survival_ptr, num_slots, lo + 1, BLOCK_SIZE)

        for start in range(0, num_reqs, BLOCK_REQS):
            reqs = start + tl.arange(0, BLOCK_REQS)
            mask = reqs < num_reqs
            num_above = tl.zeros([BLOCK_REQS], tl.int32)
            num_tied = tl.zeros([BLOCK_REQS], tl.int32)
            for step in tl.static_range(NUM_STEPS):
                bits = tl.load(survival_ptr + reqs * NUM_STEPS + step, mask=mask, other=-1)
                num_above += (bits > lo).to(tl.int32)
                num_tied += (bits == lo).to(tl.int32)
            tied_before = tl.cumsum(num_tied, axis=0) - num_tied
            num_taken = tl.minimum(num_tied, tl.maximum(ties_left - tied_before, 0))
            tl.store(capacities_ptr + reqs, num_above + num_taken, mask=mask)
            ties_left -= tl.sum(num_tied)


    @triton.jit(do_not_specialize=['batch', 'total'])
    def _pack_layout_kernel(Caps, Storage, Dense, Packed, total,
                            batch, WIDTH: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
        # One CTA scans all requests. Only live columns write to the packed outputs.
        Lengths = Storage
        Verified = Lengths + batch
        Offsets = Verified + batch
        Rows = Offsets + batch + 1
        Columns = Rows + total
        Restore = Columns + total + ((batch + 1) % 2)
        base = 0
        cols = tl.arange(0, TILE)
        for start in range(0, batch, BLOCK):
            rows = start + tl.arange(0, BLOCK)
            active = rows < batch
            lengths = tl.load(Caps + rows, active, -1) + 1
            offsets = base + tl.cumsum(lengths, 0) - lengths
            tl.store(Verified + rows, lengths - 1, active)
            tl.store(Lengths + rows, lengths, active)
            tl.store(Offsets + rows, offsets, active)
            dense = rows[:, None] * WIDTH + cols[None, :]
            dest = offsets[:, None] + cols[None, :]
            live = cols[None, :] < lengths[:, None]
            restore = offsets[:, None] + tl.minimum(cols[None, :], lengths[:, None] - 1)
            tl.store(Restore + dense, restore, active[:, None] & (cols[None, :] < WIDTH))
            tl.store(Rows + dest, rows[:, None], live)
            tl.store(Columns + dest, cols[None, :], live)
            if Dense is not None:
                tl.store(Packed + dest, tl.load(Dense + dense, live, 0), live)
            base += tl.sum(lengths, 0)
        tl.store(Offsets + batch, base)


def _pack_layout(caps, width, total, dense=None, packed=None):
    batch = caps.numel()
    # Keep lengths and restore 16-byte aligned like the warmup inputs, even
    # for odd live counts. Otherwise downstream Triton kernels re-specialize.
    sizes = (batch, batch, batch + 1, total, total, (batch + 1) % 2, batch * width)
    storage = caps.new_empty(sum(sizes), dtype=torch.long)
    lengths, verified, offsets, rows, cols, _, restore = storage.split(sizes)
    _pack_layout_kernel[(1,)](caps, storage, dense, packed, total, batch,
                              WIDTH=width, BLOCK=128, TILE=triton.next_power_of_2(width))
    return verified, lengths, offsets, rows, cols, restore.view(batch, width)


def warmup_dspark_av_kernels(device: torch.device | str, num_spec_tokens: int = 5) -> None:
    """Pre-compile DSpark AV Triton kernels so step 1 incurs zero JIT latency."""
    dev = torch.device(device)
    if dev.type != 'cuda' or triton is None or not torch.cuda.is_available():
        return
    num_steps = max(1, int(num_spec_tokens))
    max_width = num_steps + 1
    conf = torch.full((2, num_steps), 0.9, dtype=torch.float32, device=dev)
    idx_map = torch.arange(2, dtype=torch.long, device=dev)
    caps = torch.full((2,), num_steps, dtype=torch.int32, device=dev)
    scratch = torch.empty((2 * num_steps,), dtype=torch.int32, device=dev)
    assign_draft_token_budget(conf, idx_map, caps, num_steps, scratch)
    for dtype in (torch.long, torch.int32):
        dense = torch.zeros((2, max_width), device=dev, dtype=dtype)
        _pack_layout(caps, max_width, 2 + num_steps, dense, dense.new_empty(2 + num_steps))


def warmup_dspark_rejection(device, steps, vocab, probabilistic):
    """Compile the owner's packed and rectangular verification kernels."""
    from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl
    from lmdeploy.pytorch.kernels.cuda.multinomial_sampling import multinomial_sampling

    impl = CudaRejectionSamplingImpl()
    ids = torch.zeros((2, steps), device=device, dtype=torch.long)
    bonus = ids.new_zeros(2)
    greedy = torch.zeros(2, dtype=torch.bool, device=device)
    logits = torch.zeros((2, steps, vocab), device=device, dtype=torch.float32)
    draft = torch.full_like(logits, 1. / vocab) if probabilistic else None
    rows = torch.arange(2 * (steps + 1), device=device).view(2, -1)
    seeds = rows[:, 0]
    packed = logits.flatten(0, 1)
    probs = packed.softmax(-1)
    # restore[:, :-1] has a non-unit batch stride, even for truncated rows.
    row_map = rows[:, :-1]
    row_map[1].sub_(1)
    impl.forward_greedy(rows, ids)
    for stride_seeds, mapping in ((bonus, row_map), (seeds, None)):
        multinomial_sampling(probs[:2], stride_seeds, stride_seeds)
        for mask in (None, greedy):
            impl.forward(packed if mapping is not None else logits, ids, bonus, is_greedy=mask,
                         random_seeds=stride_seeds, random_offsets=stride_seeds, draft_probs=draft,
                         target_probs_precomputed=probs if mapping is not None else None, target_row_map=mapping)


def assign_draft_token_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    survival_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Admit the globally highest-survival ``draft_budget`` prefix slots in place.

    ``capacities`` enters holding each request's eligible draft count and exits
    holding its admitted verified draft count (guaranteed prefix per request
    because survival probability ``prod_{j<=i} p_j`` is monotonically
    non-increasing). Exact tie-breaking favors lower request indices.
    """
    num_reqs = int(idx_mapping.numel())
    if num_reqs == 0:
        return capacities
    if draft_budget <= 0:
        capacities.zero_()
        return capacities

    num_steps = int(confidence_probs.size(1))
    if confidence_probs.is_cuda and triton is not None:
        idx_l = idx_mapping.to(dtype=torch.int64, device=confidence_probs.device).contiguous()
        caps_i32 = capacities.to(dtype=torch.int32, device=confidence_probs.device).contiguous()
        needed = num_reqs * num_steps
        if survival_scratch is None or survival_scratch.numel() < needed or survival_scratch.device != caps_i32.device:
            survival_scratch = torch.empty((needed,), dtype=torch.int32, device=caps_i32.device)
        conf_f32 = confidence_probs.float().contiguous()
        _assign_draft_token_budget_kernel[(1,)](
            conf_f32,
            conf_f32.stride(0),
            idx_l,
            caps_i32,
            survival_scratch,
            num_reqs,
            int(draft_budget),
            NUM_STEPS=num_steps,
            BLOCK_REQS=256,
            BLOCK_SIZE=1024,
            num_warps=8,
        )
        capacities.copy_(caps_i32)
        return capacities

    # Deterministic CPU / fallback reference matching the Triton kernel bit-for-bit.
    rows = confidence_probs.float().index_select(0, idx_mapping.long()).nan_to_num(nan=0.0).clamp(0.0, 1.0)
    surv = torch.cumprod(rows, dim=1)
    steps = torch.arange(num_steps, device=rows.device).unsqueeze(0)
    eligible = steps < capacities.unsqueeze(1)
    surv_bits = torch.where(eligible, surv.view(torch.int32), torch.full_like(surv, -1, dtype=torch.int32))
    flat_bits = surv_bits.reshape(-1)
    # Stable row-major ordering admits earlier rows first on equal survival.
    # Masking ineligible entries also handles budgets exceeding the capacity.
    ranked = flat_bits.argsort(descending=True, stable=True)[:draft_budget]
    chosen = torch.zeros_like(flat_bits)
    chosen.scatter_(0, ranked, 1)
    capacities.copy_((chosen.view_as(eligible) * eligible).sum(dim=1))
    return capacities


def fit_verify_cost_model(
    samples: Iterable[tuple[int, int, float]],
) -> tuple[list[tuple[int, float]], float]:
    """Fit ``forward_ms ~ dense_ms[num_tokens] + kv_ms * num_kv_tokens``.

    Each sample is ``(num_target_tokens, num_kv_tokens, forward_ms)``.
    """
    by_size: defaultdict[int, defaultdict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for num_tokens, num_kv, ms in samples:
        by_size[int(num_tokens)][int(num_kv)].append(float(ms))
    slopes: list[float] = []
    for by_kv in by_size.values():
        if len(by_kv) < 2:
            continue
        lo, hi = min(by_kv), max(by_kv)
        slopes.append((float(np.median(by_kv[hi])) - float(np.median(by_kv[lo]))) / (hi - lo))
    kv_ms = max(float(np.median(slopes)), 0.0) if slopes else 0.0
    dense_curve: list[tuple[int, float]] = []
    for size, by_kv in sorted(by_size.items()):
        dense_vals = [ms - kv_ms * kv for kv, mss in by_kv.items() for ms in mss]
        dense_curve.append((size, float(np.median(dense_vals))))
    return dense_curve, kv_ms


def build_cost_tables_from_curves(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build monotonic step-function cost tables below the capture limit."""

    def _build_table(limit: int, curve: list[tuple[int, float]]) -> np.ndarray:
        xs, ys = np.asarray(curve, dtype=np.float64).T
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1)
        idx = np.searchsorted(xs, values, side='left')
        result = ys[np.minimum(idx, len(xs) - 1)]
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])
        if len(xs) > 1 and xs[-1] > xs[-2]:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    draft_table = np.maximum(_build_table(max_num_reqs, draft_curve), 0.0)
    verify_table = np.maximum(_build_table(max_batch_tokens, verify_curve), 1e-6)
    return draft_table, verify_table


def _default_analytical_cost_tables(
    max_num_reqs: int,
    max_spec_tokens: int,
    attn_tp: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """H200 attn_tp-aware smooth analytical cost tables before online profiling."""
    max_tokens = max(1, max_num_reqs * (max_spec_tokens + 1))
    reqs = np.arange(max_num_reqs + 1, dtype=np.float64)
    toks = np.arange(max_tokens + 1, dtype=np.float64)

    def _interp_with_tail(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        table = np.interp(grid, xs, ys)
        if grid[-1] > xs[-1]:
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            tail = grid > xs[-1]
            table[tail] = ys[-1] + slope * (grid[tail] - xs[-1])
        return table

    # H200 TP8, DeepSeek-V4.1 DSpark + target verify (bd135a35). KV reads are charged separately.
    tp8_draft_xs = np.array([0.0, 1.0, 8.0, 16.0, 32.0, 64.0, 128.0], dtype=np.float64)
    tp8_draft_ys = np.array([0.75, 0.75, 0.85, 0.92, 1.05, 1.35, 2.00], dtype=np.float64)
    tp8_verify_xs = np.array(
        [0.0, 1.0, 4.0, 6.0, 8.0, 16.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 768.0],
        dtype=np.float64,
    )
    tp8_verify_ys = np.array(
        [5.20, 5.20, 5.52, 5.75, 6.00, 6.75, 7.80, 8.70, 9.80, 11.50, 13.10, 16.20, 19.30, 25.80, 44.00],
        dtype=np.float64,
    )

    # Measured H200 TP1 (DP8+EP8 MegaMoE) DeepSeek-V4.1 DSpark + target verify:
    tp1_draft_xs = np.array([0.0, 1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0], dtype=np.float64)
    tp1_draft_ys = np.array([1.05, 1.05, 1.18, 1.35, 1.65, 2.10, 2.60, 3.80], dtype=np.float64)
    tp1_verify_xs = np.array(
        [0.0, 1.0, 4.0, 6.0, 8.0, 16.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0],
        dtype=np.float64,
    )
    tp1_verify_ys = np.array(
        [14.4, 14.4, 15.4, 16.0, 17.2, 21.5, 29.5, 38.5, 52.0, 74.0, 96.0, 140.0, 184.0, 272.0],
        dtype=np.float64,
    )

    attn_tp = max(1, int(attn_tp))
    if attn_tp <= 1:
        draft_table = _interp_with_tail(reqs, tp1_draft_xs, tp1_draft_ys)
        verify_table = _interp_with_tail(toks, tp1_verify_xs, tp1_verify_ys)
    elif attn_tp >= 4:
        draft_table = _interp_with_tail(reqs, tp8_draft_xs, tp8_draft_ys)
        verify_table = _interp_with_tail(toks, tp8_verify_xs, tp8_verify_ys)
    else:
        draft_table = 0.5 * (
            _interp_with_tail(reqs, tp1_draft_xs, tp1_draft_ys)
            + _interp_with_tail(reqs, tp8_draft_xs, tp8_draft_ys)
        )
        verify_table = 0.5 * (
            _interp_with_tail(toks, tp1_verify_xs, tp1_verify_ys)
            + _interp_with_tail(toks, tp8_verify_xs, tp8_verify_ys)
        )
    return np.maximum(draft_table, 0.0), np.maximum(verify_table, 1e-6)


class _StaleConfidenceRing:
    """Async pinned D2H ring so host budget selection never blocks the hot step."""

    def __init__(self, max_slots: int, num_steps: int, device: torch.device, ring_depth: int = 2):
        self.max_slots = max(1, int(max_slots))
        self.num_steps = max(1, int(num_steps))
        self.device = torch.device(device)
        self.ring_depth = max(2, int(ring_depth))
        self.is_cuda = self.device.type == 'cuda' and torch.cuda.is_available()

        # Route all padded (-1) writes to a sink, never the real slot 0.
        self._storage = torch.ones((self.max_slots + 1, self.num_steps), dtype=torch.float32, device=self.device)
        self._gpu_live = self._storage[:self.max_slots]
        self._lagged = torch.ones_like(self._storage)
        # Global publication numbers order transfers. Eligibility is per slot:
        # a prefill on slot B cannot supersede the pending proposal on slot A.
        self.proposal_gen = 0
        self._slot_gen = np.zeros(self.max_slots + 1, dtype=np.int64)
        self._slot_gen_cpu = torch.from_numpy(self._slot_gen)
        self._snapshot_gen = [0] * self.ring_depth
        self._already_lagged = [False] * self.ring_depth
        self._lagged_host = np.ones((self.max_slots, self.num_steps), dtype=np.float32)
        self._gpu_staging = [
            torch.ones((self.max_slots, self.num_steps), dtype=torch.float32, device=self.device)
            for _ in range(self.ring_depth)
        ]
        self._cpu_slots = [
            torch.ones((self.max_slots, self.num_steps), dtype=torch.float32, pin_memory=self.is_cuda)
            for _ in range(self.ring_depth)
        ]
        self._events = [torch.cuda.Event() for _ in range(self.ring_depth)] if self.is_cuda else None
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self._host_views = [buf.numpy() for buf in self._cpu_slots]
        self._pending_resets = [set() for _ in range(self.ring_depth)]
        self._read_idx = 0
        self._pending = deque()
        self._discard = set()
        self._free = deque(range(1, self.ring_depth))

    def reset_slots(self, slot_ids: Iterable[int]) -> None:
        ids = [int(s) for s in slot_ids if 0 <= int(s) < self.max_slots]
        if not ids:
            return
        self._slot_gen[ids] = 0
        self._lagged_host[ids] = 1.0
        self._cpu_slots[self._read_idx][ids] = 1.0
        for idx in self._pending:
            self._pending_resets[idx].update(ids)
        self._gpu_live[ids] = 1.0
        self._lagged[ids] = 1.0

    def reset_all(self) -> None:
        # A reset need not drain the copy stream. Ignore old snapshots
        # until their events permit the corresponding slots to be reused.
        self._slot_gen.fill(0)
        self._lagged_host.fill(1.0)
        self._gpu_live.fill_(1.0)
        self._lagged.fill_(1.0)
        self._cpu_slots[self._read_idx].fill_(1.0)
        self._discard.update(self._pending)
        for pending in self._pending_resets:
            pending.clear()

    def _poll(self):
        # A single copy stream completes snapshots in FIFO order. Neither
        # the active reader nor an unfinished copy may be used for writes.
        while self._pending:
            idx = self._pending[0]
            if idx not in self._discard and self._snapshot_gen[idx] >= self.proposal_gen:
                break
            if self._events is not None and not self._events[idx].query():
                break
            self._pending.popleft()
            resets = self._pending_resets[idx]
            if idx in self._discard:
                self._discard.remove(idx)
                resets.clear()
                self._free.append(idx)
                continue
            if resets:
                self._cpu_slots[idx][list(resets)] = 1.0
                resets.clear()
            self._free.append(self._read_idx)
            self._read_idx = idx
            # A full-table snapshot can include proposals for inactive slots
            # that have not yet been verified. Keep their prior readable rows.
            np.copyto(self._lagged_host, self._host_views[idx],
                      where=self._eligible(idx, slice(None)))

    def _eligible(self, idx, slots):
        if self._already_lagged[idx]:
            return True
        return self._slot_gen[:-1][slots, None] > self._snapshot_gen[idx]

    def record(self, confidences: torch.Tensor, slot_ids: torch.Tensor,
               slots_cpu: np.ndarray | None = None) -> None:
        """Publish a snapshot if space is available. Never wait for the host reader."""
        if confidences.numel() == 0 or slot_ids.numel() == 0:
            return
        self.proposal_gen += 1
        slots = slot_ids.long()
        valid = (slots >= 0) & (slots < self.max_slots)
        safe = torch.where(valid, slots, self.max_slots)
        self._lagged.index_copy_(0, safe, self._storage.index_select(0, safe))
        self._storage.index_copy_(0, safe, confidences.float())
        # The CPU mirror comes from the scheduler before H2D. If unavailable,
        # transfer only the device's already lagged view, never fetch IDs.
        mirrored = slots_cpu is not None or not slot_ids.is_cuda
        if slots_cpu is not None:
            self._slot_gen[slots_cpu[(slots_cpu >= 0) & (slots_cpu < self.max_slots)]] = self.proposal_gen
        elif mirrored:
            self._slot_gen_cpu.index_fill_(0, safe, self.proposal_gen)
        self._poll()
        if not self._free:
            return
        idx = self._free.popleft()
        self._already_lagged[idx] = not mirrored
        self._snapshot_gen[idx] = self.proposal_gen if mirrored else self.proposal_gen - 1
        source = self._gpu_live if mirrored else self.lagged_gpu
        if self.is_cuda:
            staging = self._gpu_staging[idx]
            staging.copy_(source)
            self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._copy_stream):
                self._cpu_slots[idx].copy_(staging, non_blocking=True)
                staging.record_stream(self._copy_stream)
                self._events[idx].record(self._copy_stream)
        else:
            self._cpu_slots[idx].copy_(source)
        self._pending.append(idx)

    def read_stale_np(self, slots: np.ndarray) -> np.ndarray:
        """Return ``[B, num_steps]`` FP32 stale confidences on host without syncing."""
        self._poll()
        safe = np.clip(slots.astype(np.int64, copy=False), 0, self.max_slots - 1)
        # A previously completed snapshot may have become eligible since
        # polling (e.g. a slot was idle while another batch ran).
        out = np.where(self._eligible(self._read_idx, safe), self._host_views[self._read_idx][safe],
                       self._lagged_host[safe])
        invalid = (slots < 0) | (slots >= self.max_slots)
        if np.any(invalid):
            out[invalid] = 1.0
        return out

    @property
    def lagged_gpu(self) -> torch.Tensor:
        return self._lagged[:self.max_slots]

    @property
    def live_gpu(self) -> torch.Tensor:
        return self._gpu_live


class DSparkAdaptiveVerification:
    """Confidence-gated Adaptive Verification manager for V4.1 DSpark."""

    adaptive_verification_uses_draft_logits = False

    def __init__(
        self,
        num_spec_tokens: int,
        max_slots: int = 256,
        device: str | torch.device = 'cuda',
        confidence_threshold: float | None = None,
        batch_buckets: Iterable[int] | None = None,
        ring_depth: int = 2,
        attn_tp: int = 8,
    ):
        self.num_spec_tokens = int(num_spec_tokens)
        self.max_width = self.num_spec_tokens + 1
        self.max_slots = max(1, int(max_slots))
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        configured = tuple(sorted(set(batch_buckets))) if batch_buckets is not None else ()
        self.batch_buckets = configured or (1, 2, 4, 6, 8, 12, 16, 32, 64, 128)
        self.attn_tp = max(1, int(attn_tp))
        self.kv_cost_ms_per_token = 6.5e-6 if self.attn_tp >= 4 else 0.0
        self._custom_curves: tuple[list[tuple[int, float]], list[tuple[int, float]], int] | None = None
        self.cost_tables = _default_analytical_cost_tables(self.max_slots, self.num_spec_tokens, attn_tp=self.attn_tp)
        self.last_stop_threshold: float = 0.0
        self._single_layouts: dict[tuple[torch.device, int], VerificationLayout] = {}
        self._budget_group = self._budget_channel = None
        self._budget_packet = np.empty(2, dtype=np.float64)
        self._budget_tensor = torch.from_numpy(self._budget_packet)
        self._ring_depth = max(2, int(ring_depth))
        self._ring = _StaleConfidenceRing(
            self.max_slots, self.num_spec_tokens, self.device, ring_depth=self._ring_depth
        )
        self._survival_scratch: torch.Tensor | None = None

    def sync_cache_config(self, cache_config: Any) -> None:
        """Expand state-slot tracking after executor resolves ``num_state_caches``."""
        if cache_config is None:
            return
        max_batches = int(getattr(cache_config, 'max_batches', 256) or 256)
        budget = int(getattr(cache_config, 'prefix_cache_state_budget', 0) or 0)
        num_states = getattr(cache_config, 'num_state_caches', None)
        required_slots = int(num_states) if num_states is not None else (max_batches + 2 + budget)
        required_slots = max(required_slots, max_batches + 2 + budget)
        if required_slots <= self.max_slots:
            return
        self.max_slots = required_slots
        self._ring = _StaleConfidenceRing(
            self.max_slots, self.num_spec_tokens, self.device, ring_depth=self._ring_depth
        )
        if self._custom_curves is not None:
            draft_curve, verify_curve, cg_limit = self._custom_curves
            self.cost_tables = build_cost_tables_from_curves(
                draft_curve,
                verify_curve,
                max_num_reqs=self.max_slots,
                max_batch_tokens=self.max_slots * self.max_width,
                cudagraph_limit=cg_limit,
            )
        else:
            self.cost_tables = _default_analytical_cost_tables(
                self.max_slots, self.num_spec_tokens, attn_tp=self.attn_tp
            )

    def set_cost_curves(
        self,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
        kv_cost_ms_per_token: float = 0.0,
        cudagraph_limit: int = 0,
        tp_group: Any = None,
    ) -> None:
        cpu_tp_group = getattr(tp_group, 'cpu_group', tp_group)
        if cpu_tp_group is not None and dist.is_initialized() and dist.get_world_size(group=cpu_tp_group) > 1:
            payload = [draft_curve, verify_curve, float(kv_cost_ms_per_token)]
            src_global = dist.get_global_rank(cpu_tp_group, 0)
            dist.broadcast_object_list(payload, src=src_global, group=cpu_tp_group)
            draft_curve, verify_curve, kv_cost_ms_per_token = payload
        self._custom_curves = (list(draft_curve), list(verify_curve), int(cudagraph_limit))
        self.cost_tables = build_cost_tables_from_curves(
            draft_curve,
            verify_curve,
            max_num_reqs=self.max_slots,
            max_batch_tokens=self.max_slots * self.max_width,
            cudagraph_limit=cudagraph_limit,
        )
        self.kv_cost_ms_per_token = float(kv_cost_ms_per_token)

    def close(self) -> None:
        if self._budget_channel is not None:
            self._budget_channel.close(notify_peers=False)
        self._budget_group = self._budget_channel = None
        self._single_layouts.clear()
        self._survival_scratch = None

    def warmup(self, group) -> None:
        self.prepare_budget_broadcast(group)
        if self.device.type == 'cuda':
            slot = torch.zeros(1, device=self.device, dtype=torch.long)
            for count in range(self.num_spec_tokens):
                self.build_layout(slot, None, count, exact_total_tokens=count + 1)

    def prepare_budget_broadcast(self, group) -> None:
        if group is self._budget_group:
            return
        self.close()
        try:
            from lmdeploy.pytorch.engine.model_agent.shm_dist_gather import ShmBroadcastChannel
        except ImportError:
            ShmBroadcastChannel = None
        self._budget_channel = None if ShmBroadcastChannel is None else ShmBroadcastChannel.create(group)
        self._budget_group = group

    def reset_runtime_state(self) -> None:
        self.close()
        self._ring.reset_all()
        self.last_stop_threshold = 0.0

    def reset_slots(self, slot_ids: Iterable[int]) -> None:
        self._ring.reset_slots(slot_ids)

    def record_confidences(self, confidences: torch.Tensor | None, slot_ids: torch.Tensor | None,
                           slots_cpu: np.ndarray | None = None) -> None:
        if confidences is None or slot_ids is None:
            return
        self._ring.record(confidences, slot_ids, slots_cpu)

    def select_budget(
        self,
        scheduled_drafts: np.ndarray,
        slots: np.ndarray,
        num_kv_tokens: np.ndarray | None = None,
        *,
        total_kv_tokens: float | None = None,
        budget_step: int = 1,
        tp_group: Any = None,
    ) -> tuple[int, float]:
        """Choose throughput-optimal ``draft_budget`` and broadcast from TP rank 0."""
        cpu_group = getattr(tp_group, 'cpu_group', tp_group)
        multi = cpu_group is not None and dist.is_initialized() and dist.get_world_size(group=cpu_group) > 1
        owner = not multi or dist.get_rank(group=cpu_group) == 0
        if owner:
            draft_budget, stop_threshold = self._select_local_budget(
                scheduled_drafts, slots, num_kv_tokens, total_kv_tokens, budget_step)
        if multi:
            # Lagged snapshots need not be identical. Even a zero budget must
            # participate, or another rank may launch a different verifier.
            if owner:
                self._budget_packet[0] = draft_budget
                self._budget_packet[1] = stop_threshold
            self.prepare_budget_broadcast(cpu_group)
            if self._budget_channel is None:
                src = dist.get_global_rank(cpu_group, 0)
                dist.broadcast(self._budget_tensor, src=src, group=cpu_group)
            else:
                self._budget_channel.broadcast(self._budget_tensor)
            draft_budget, stop_threshold = int(self._budget_packet[0]), float(self._budget_packet[1])
        self.last_stop_threshold = stop_threshold
        return draft_budget, stop_threshold

    def _select_local_budget(self, scheduled_drafts, slots, num_kv_tokens, total_kv_tokens, budget_step):
        num_reqs = int(scheduled_drafts.shape[0])
        if not num_reqs:
            return 0, 0.0
        if not scheduled_drafts.any():
            return 0, 1.0
        stale = self._ring.read_stale_np(slots)
        survival = np.cumprod(np.clip(stale.astype(np.float64), 0.0, 1.0), axis=1)
        steps = np.arange(self.num_spec_tokens)[None, :]
        valid = steps < scheduled_drafts[:, None]
        if self.confidence_threshold is not None:
            valid = valid & (survival >= float(self.confidence_threshold))
        scores = np.sort(survival[valid])[::-1]
        max_draft_budget = int(scores.shape[0])

        if max_draft_budget == 0:
            draft_budget = 0
            stop_threshold = 1.0
        else:
            draft_table, verify_table = self.cost_tables
            req_idx = min(num_reqs, len(draft_table) - 1)
            if total_kv_tokens is not None:
                kv_total = float(total_kv_tokens)
            elif num_kv_tokens is not None:
                kv_total = float(num_kv_tokens.sum())
            else:
                kv_total = 0.0
            base_tokens = num_reqs
            expected_accepted = np.concatenate(([float(num_reqs)], float(num_reqs) + np.cumsum(scores)))
            tok_end = min(base_tokens + max_draft_budget + 1, len(verify_table))
            if tok_end < base_tokens + max_draft_budget + 1:
                extra = (base_tokens + max_draft_budget + 1) - tok_end
                verify_slice = np.concatenate([verify_table[base_tokens:tok_end], np.full(extra, verify_table[-1])])
            else:
                verify_slice = verify_table[base_tokens:tok_end]
            costs = draft_table[req_idx] + self.kv_cost_ms_per_token * kv_total + verify_slice
            tokens_per_ms = expected_accepted / np.maximum(costs, 1e-6)
            step = max(1, int(budget_step))
            if step > 1:
                candidates = np.arange(0, max_draft_budget + 1, step, dtype=np.int64)
                draft_budget = int(candidates[int(np.argmax(tokens_per_ms[candidates]))])
                # The flatter TP8 curve can round a single useful prefix up to
                # a full verification batch. Keep anchors if the unconstrained
                # optimum cannot fill even the first batch-aligned increment.
                if (draft_budget == step and self.attn_tp >= 4 and self._custom_curves is None
                        and np.argmax(tokens_per_ms) < step):
                    draft_budget = 0
            else:
                draft_budget = int(np.argmax(tokens_per_ms))
            stop_threshold = float(draft_table[req_idx] / max(self.num_spec_tokens, 1) * tokens_per_ms[draft_budget])

        return draft_budget, stop_threshold

    def _get_survival_scratch(self, num_reqs: int, device: torch.device) -> torch.Tensor:
        needed = max(1, num_reqs * self.num_spec_tokens)
        if (
            self._survival_scratch is None
            or self._survival_scratch.numel() < needed
            or self._survival_scratch.device != device
        ):
            self._survival_scratch = torch.empty((needed,), dtype=torch.int32, device=device)
        return self._survival_scratch

    def build_layout(
        self,
        slot_ids: torch.Tensor,
        scheduled_drafts: torch.Tensor | None,
        draft_budget: int,
        *,
        confidence_probs: torch.Tensor | None = None,
        exact_total_tokens: int | None = None,
        tp_group: Any = None,
        dense_ids: torch.Tensor | None = None,
        packed_ids: torch.Tensor | None = None,
    ) -> VerificationLayout:
        """Allocate per-request verified prefixes and assemble ``VerificationLayout``."""
        device = slot_ids.device
        batch_size = int(slot_ids.numel())
        max_spec = self.num_spec_tokens
        if isinstance(draft_budget, torch.Tensor) or isinstance(exact_total_tokens, torch.Tensor):
            raise TypeError('AV token counts must be host integers.')
        if scheduled_drafts is not None and (
                scheduled_drafts.device != device or scheduled_drafts.shape != (batch_size,)):
            raise ValueError('Draft capacities must match the slot vector and device.')
        if confidence_probs is not None and (confidence_probs.device != device
                                             or confidence_probs.shape != (batch_size, max_spec)):
            raise ValueError('Confidence rows must match the verification batch, width and device.')
        if exact_total_tokens is not None and exact_total_tokens != batch_size + max(0, draft_budget):
            raise ValueError('Packed token count must equal batch size plus admitted drafts.')
        if exact_total_tokens is not None and exact_total_tokens > batch_size * self.max_width:
            raise ValueError('Packed token count exceeds the rectangular verification capacity.')
        if slot_ids.is_cuda and draft_budget > 0 and exact_total_tokens is None:
            raise ValueError('CUDA verification requires exact_total_tokens from the host budget.')
        if dense_ids is not None and (dense_ids.shape != (batch_size, self.max_width)
                                      or packed_ids is None or packed_ids.numel() != exact_total_tokens
                                      or not packed_ids.is_contiguous() or dense_ids.device != device
                                      or packed_ids.device != device or packed_ids.dtype != dense_ids.dtype):
            raise ValueError('Invalid packed token buffers.')
        if batch_size == 1:
            # Host budget already determines every field. Cache immutable CUDA views.
            count = min(max(0, draft_budget), max_spec)
            if scheduled_drafts is not None and device.type == 'cpu' and exact_total_tokens is None:
                count = min(count, int(scheduled_drafts[0]))
            key = (device, count)
            layout = self._single_layouts.get(key)
            if layout is None:
                width = count + 1
                cols = torch.arange(self.max_width, device=device)
                offsets = torch.zeros(2, device=device, dtype=torch.long)
                offsets[1:].fill_(width)
                shape = _graph_shape_for_buckets(self.batch_buckets, 1, width, self.max_width)
                lengths = torch.full((1,), width, device=device, dtype=torch.long)
                layout = VerificationLayout(cols[count:count + 1], lengths, offsets, torch.zeros_like(cols[:width]),
                                            cols[:width], cols.clamp_max(count)[None], not count, count,
                                            max_spec, *shape)
                if device.type == 'cuda':
                    self._single_layouts[key] = layout
            if dense_ids is not None:
                packed_ids.view(-1).copy_(dense_ids[0, :count + 1])
            return layout

        if draft_budget <= 0:
            capacities = torch.zeros(batch_size, device=device, dtype=torch.int32)
        else:
            capacities = (torch.full((batch_size,), max_spec, dtype=torch.int32, device=device)
                          if scheduled_drafts is None else scheduled_drafts.to(dtype=torch.int32, copy=True))
            scratch = self._get_survival_scratch(batch_size, device) if device.type == 'cuda' else None
            if confidence_probs is not None:
                # Directly rank supplied per-batch confidences (shape [B, K]).
                idx_map = torch.arange(batch_size, dtype=torch.int64, device=device)
                assign_draft_token_budget(confidence_probs, idx_map, capacities, draft_budget, scratch)
            else:
                idx_map = slot_ids.long().clamp(0, self.max_slots - 1)
                assign_draft_token_budget(self._ring.lagged_gpu, idx_map, capacities, draft_budget, scratch)
            dev_tp_group = (
                getattr(tp_group, 'gpu_group', tp_group)
                if device.type == 'cuda'
                else getattr(tp_group, 'cpu_group', tp_group)
            )
            if dev_tp_group is not None and dist.is_initialized() and dist.get_world_size(group=dev_tp_group) > 1:
                src_global = dist.get_global_rank(dev_tp_group, 0)
                dist.broadcast(capacities, src=src_global, group=dev_tp_group)

        anchors_only = draft_budget <= 0
        if slot_ids.is_cuda and triton is not None and batch_size:
            total_tokens = batch_size + max(0, draft_budget)
            verified, q_seqlens, offsets, rows, columns, restore = _pack_layout(
                capacities, self.max_width, total_tokens, None if dense_ids is None else dense_ids.contiguous(),
                packed_ids)
        else:
            verified = capacities.long()
            q_seqlens = verified + 1
            offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
            torch.cumsum(q_seqlens, dim=0, out=offsets[1:])
            total_tokens = (batch_size if anchors_only else
                            int(offsets[-1]) if exact_total_tokens is None else exact_total_tokens)
            tokens = torch.arange(total_tokens, device=device)
            rows = torch.searchsorted(offsets[1:], tokens, right=True)
            columns = tokens - offsets.index_select(0, rows)
            cols = torch.arange(self.max_width, device=device)
            restore = offsets[:-1, None] + torch.minimum(cols, verified[:, None])
            if dense_ids is not None:
                packed_ids.view(-1).copy_(dense_ids[rows, columns])

        batch_cap, tok_cap = _graph_shape_for_buckets(
            self.batch_buckets, max(batch_size, 1), max(total_tokens, 1), self.max_width)
        return VerificationLayout(
            verified=verified,
            q_seqlens=q_seqlens,
            offsets=offsets,
            rows=rows,
            columns=columns,
            restore=restore,
            anchors_only=anchors_only,
            draft_budget=int(draft_budget),
            max_spec_tokens=max_spec,
            batch_capacity=batch_cap,
            token_capacity=tok_cap,
        )

    def select_decode_budget(
        self,
        model_inputs: ModelInputs,
        *,
        dist_ctx: Any = None,
        slots_cpu: np.ndarray | None = None,
        guided_active: bool = False,
    ) -> int:
        """Select a batch-aligned decode draft budget before DP metadata gathering."""
        batch_size = int(model_inputs.seq_length.numel())
        full_budget = batch_size * self.num_spec_tokens
        if (
            guided_active
            or not model_inputs.is_decoding
            or model_inputs.is_dummy
            or batch_size == 0
            or int(model_inputs.input_ids.numel()) != batch_size * self.max_width
        ):
            return full_budget
        cpu_tp_group = None
        if dist_ctx is not None:
            attn_tp_group = getattr(dist_ctx, 'attn_tp_group', None)
            if attn_tp_group is not None:
                cpu_tp_group = getattr(attn_tp_group, 'cpu_group', None)
        state_offsets = model_inputs.state_offsets
        if state_offsets is None:
            slots_np = np.arange(batch_size, dtype=np.int64)
        elif slots_cpu is not None and len(slots_cpu) == batch_size:
            slots_np = slots_cpu
        elif state_offsets.is_cuda:
            # No host mirror (e.g. an imported request). Use neutral stale
            # predictions for budget selection, never read live device IDs.
            slots_np = np.full(batch_size, -1, dtype=np.int64)
        else:
            slots_np = state_offsets.detach().numpy()
        scheduled_np = np.full((batch_size,), self.num_spec_tokens, dtype=np.int32)
        draft_budget, _ = self.select_budget(
            scheduled_np,
            slots_np,
            total_kv_tokens=float(model_inputs.sum_kv_seqlen),
            budget_step=batch_size,
            tp_group=cpu_tp_group,
        )
        return int(draft_budget)

    def pack_verify_inputs(
        self,
        model_inputs: ModelInputs,
        extra_inputs: Any,
        *,
        dist_ctx: Any = None,
        slots_cpu: np.ndarray | None = None,
        forced_draft_budget: int | None = None,
        guided_active: bool = False,
    ) -> tuple[ModelInputs, Any]:
        """Trim verify ``ModelInputs`` to confidence-selected per-request prefixes."""
        if guided_active or not model_inputs.is_decoding or model_inputs.is_dummy:
            return model_inputs, extra_inputs
        batch_size = int(model_inputs.seq_length.numel())
        if batch_size == 0:
            return model_inputs, extra_inputs
        max_width = self.max_width
        if int(model_inputs.input_ids.numel()) != batch_size * max_width:
            return model_inputs, extra_inputs

        cpu_tp_group = None
        gpu_tp_group = None
        if dist_ctx is not None:
            attn_tp_group = getattr(dist_ctx, 'attn_tp_group', None)
            if attn_tp_group is not None:
                cpu_tp_group = getattr(attn_tp_group, 'cpu_group', None)
                gpu_tp_group = getattr(attn_tp_group, 'gpu_group', None)

        # Candidate budgets are batch multiples; per-request widths vary.
        draft_budget = (max(0, int(forced_draft_budget)) if forced_draft_budget is not None
                        else self.select_decode_budget(model_inputs, dist_ctx=dist_ctx, slots_cpu=slots_cpu))

        # If all drafts are admitted, keep the fast rectangular verify layout untouched.
        if draft_budget >= batch_size * self.num_spec_tokens:
            return model_inputs, extra_inputs

        slot_ids = model_inputs.state_offsets
        if slot_ids is None:
            slot_ids = torch.arange(batch_size, dtype=torch.long, device=model_inputs.input_ids.device)
        # Current Markov confidences can encode earlier sampled draft IDs.
        # Both budget selection and allocation must precede that proposal.
        dense_ids = model_inputs.input_ids.reshape(batch_size, max_width)
        total = batch_size + draft_budget
        packed_ids = dense_ids[:, :total] if batch_size == 1 else dense_ids.new_empty((1, total))
        layout = self.build_layout(
            slot_ids,
            None,
            draft_budget,
            exact_total_tokens=total,
            tp_group=gpu_tp_group if slot_ids.is_cuda else cpu_tp_group,
            dense_ids=dense_ids if batch_size > 1 else None,
            packed_ids=packed_ids if batch_size > 1 else None,
        )

        # Use max_q_seqlen = 1 for anchors-only (single-token decode fast path) and
        # max_width for variable-width verify so StepContext takes the ragged position
        # path, v41_spec_rollback snapshots full width, and DFlash._query_start_positions
        # uses history_lengths + context_lengths without rectangular reshape.
        new_max_q = 1 if layout.anchors_only else max_width
        packed_inputs = model_inputs.clone(
            input_ids=packed_ids,
            seq_length=layout.q_seqlens.to(model_inputs.seq_length.dtype),
            max_q_seqlen=new_max_q,
            target_position_ids=None,
        )
        new_extra = extra_inputs.clone(verification_layout=layout)
        return packed_inputs, new_extra


def _append_draft_prefix_to_ids(
    base_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> torch.Tensor:
    """Right-align ``[pad..., base_ids[r], draft_token_ids[r, :c]]`` for each verified ``(r, c)``."""
    num_drafts = int(draft_token_ids.size(1))
    rows_l = rows.long()
    if num_drafts == 0 or rows_l.numel() == 0:
        return base_ids.index_select(0, rows_l)
    hist_len = int(base_ids.size(1))
    base_sel = base_ids.index_select(0, rows_l)
    draft_sel = draft_token_ids.to(dtype=base_ids.dtype).index_select(0, rows_l)
    combined = torch.cat((base_sel, draft_sel), dim=1)
    width = hist_len + num_drafts
    j = torch.arange(width, device=base_ids.device, dtype=torch.long).unsqueeze(0)
    shift = (num_drafts - cols.long().clamp(0, num_drafts)).unsqueeze(1)
    src_j = j - shift
    valid = src_j >= 0
    gathered = combined.gather(1, src_j.clamp(0, width - 1))
    return gathered.masked_fill(~valid, -1)


def expand_sampling_inputs_with_draft_prefix(
    expanded: SamplingInputs,
    request_inputs: SamplingInputs,
    draft_token_ids: torch.Tensor | None,
    *,
    layout: VerificationLayout | None = None,
) -> SamplingInputs:
    """Append each verified position's draft prefix to ``generated_ids`` / ``all_ids`` (no-op when both None)."""
    gen_ids = request_inputs.generated_ids
    all_ids = request_inputs.all_ids
    if (gen_ids is None and all_ids is None) or draft_token_ids is None or draft_token_ids.numel() == 0:
        return expanded
    if layout is not None:
        if layout.anchors_only:
            return expanded
        rows = layout.rows
        cols = layout.columns
    else:
        batch_size = int(request_inputs.batch_size)
        num_expand = int(draft_token_ids.size(1)) + 1
        if batch_size == 0 or expanded.batch_size != batch_size * num_expand:
            return expanded
        dev = gen_ids.device if gen_ids is not None else all_ids.device
        rows = torch.arange(batch_size, device=dev, dtype=torch.long).repeat_interleave(num_expand)
        cols = torch.arange(num_expand, device=dev, dtype=torch.long).repeat(batch_size)
    updates: dict[str, Any] = {}
    if gen_ids is not None:
        updates['generated_ids'] = _append_draft_prefix_to_ids(
            gen_ids, draft_token_ids, rows, cols
        )
    if all_ids is not None:
        updates['all_ids'] = _append_draft_prefix_to_ids(
            all_ids, draft_token_ids, rows, cols
        )
    return replace(expanded, **updates)


def expand_sampling_inputs_packed(
    sampling_inputs: SamplingInputs,
    layout: VerificationLayout,
    *,
    draft_token_ids: torch.Tensor | None = None,
) -> SamplingInputs:
    """Expand per-request ``SamplingInputs`` to packed AV rows lazily without hot-path D2H syncs."""
    if layout.anchors_only:
        return sampling_inputs

    out_len = layout.rows.numel()
    guided_active = has_guided_response_formats(sampling_inputs)
    host_rows = None
    if guided_active or any(sampling_inputs.logits_processors or ()):
        if layout.rows.is_cuda:
            raise ValueError('Host logits processors and guided requests require rectangular verification.')
        host_rows = layout.rows.tolist()

    out_dict: dict[str, Any] = {}
    for f in fields(sampling_inputs):
        k = f.name
        v = getattr(sampling_inputs, k)
        if k == 'generated_ids_cpu':
            # This is an H2D source only. Device history is expanded below.
            v = None
        elif k == 'logprob_extra_token_ids':
            pass  # Global candidate set, not a per-request vector.
        elif isinstance(v, torch.Tensor):
            if k == 'generated_ids' and draft_token_ids is not None and draft_token_ids.numel() > 0:
                v = _append_draft_prefix_to_ids(v, draft_token_ids, layout.rows, layout.columns)
            elif k == 'all_ids' and draft_token_ids is not None and draft_token_ids.numel() > 0:
                v = _append_draft_prefix_to_ids(v, draft_token_ids, layout.rows, layout.columns)
            else:
                v = v.index_select(0, layout.rows)
                if k == 'random_offsets':
                    v = v + layout.columns.to(v.dtype)
                elif k == 'num_ignore_eos':
                    v = v - layout.columns.to(v.dtype)
        elif k in ('response_formats', 'logits_processors') and v:
            active = guided_active if k == 'response_formats' else any(v)
            v = type(v)(v[i] for i in host_rows) if active else type(v)([v[0]] * out_len)
        elif k == 'session_ctx' and guided_active and v:
            v = [v[i] for i in host_rows]
        out_dict[k] = v

    out_dict['batch_size'] = out_len
    return SamplingInputs(**out_dict)


def expand_spec_sampling_inputs(
    sampling_inputs: SamplingInputs,
    num_expand: int,
    layout: VerificationLayout | None,
    draft_token_ids: torch.Tensor | None,
    rectangular_expand_fn: Any,
) -> SamplingInputs:
    """Unified packed/rectangular ``SamplingInputs`` expansion with ``B05`` draft-prefix history."""
    if layout is not None:
        return expand_sampling_inputs_packed(sampling_inputs, layout, draft_token_ids=draft_token_ids)
    expanded = rectangular_expand_fn(sampling_inputs, num_expand)
    return expand_sampling_inputs_with_draft_prefix(expanded, sampling_inputs, draft_token_ids)


def packed_rejection_sample(
    impl: Any,
    logits: torch.Tensor,
    draft_ids: torch.LongTensor,
    expanded_sampling_inputs: SamplingInputs,
    draft_probs: torch.Tensor | None,
    layout: VerificationLayout,
    request_inputs: SamplingInputs | None,
) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
    """Run exact greedy or probabilistic rejection sampling over packed AV logits.

    Returns ``(output_token_ids [B, K+1], num_rejected_tokens [B], next_token_ids [B])``
    where ``num_rejected_tokens`` is measured against the full ``K = draft_ids.size(1)``
    width so ``(K + 1) - num_rejected_tokens`` equals the exact accepted token count
    in ``[1, layout.verified + 1]``.
    """
    batch_size, num_drafts = draft_ids.shape
    assert layout.restore.shape == (batch_size, num_drafts + 1)
    assert logits.ndim == 2 and logits.size(0) == layout.rows.numel()

    def _anchors(bonus_tokens: torch.Tensor):
        out = draft_ids.new_full((batch_size, num_drafts + 1), PLACEHOLDER_TOKEN_ID)
        out[:, 0] = bonus_tokens.to(draft_ids.dtype)
        rejected = draft_ids.new_full((batch_size,), num_drafts)
        return out, rejected, bonus_tokens.to(draft_ids.dtype)

    if expanded_sampling_inputs.max_top_k == 1:
        target = logits.argmax(dim=-1)
        if layout.anchors_only:
            return _anchors(target)
        steps = torch.arange(num_drafts, device=target.device)
        valid_drafts = draft_ids.masked_fill(steps.unsqueeze(0) >= layout.verified.unsqueeze(1), PLACEHOLDER_TOKEN_ID)
        return impl.forward_greedy(target[layout.restore], valid_drafts)

    assert request_inputs is not None and request_inputs.batch_size == batch_size
    assert logits.size(0) == expanded_sampling_inputs.batch_size
    if draft_probs is not None:
        assert draft_probs.shape == (batch_size, num_drafts, logits.size(-1))

    if layout.anchors_only:
        bonus = FusedLogitsProcessor(request_inputs).sampling(logits)
        return _anchors(bonus)

    is_greedy = request_inputs.top_k == 1 if request_inputs.has_greedy else None
    kwargs = {}
    if getattr(impl, 'supports_target_row_map', False):
        # Prefix histories, EOS suppression and temperature were applied to the
        # expanded rows before verification. Their last offsets are base + verified.
        bonus, probs = FusedLogitsProcessor(expanded_sampling_inputs).sample_bonus_and_probs(
            logits, layout.offsets[1:] - 1)
        kwargs.update(target_probs_precomputed=probs, target_row_map=layout.restore[:, :-1])
        target = logits  # preserve original argmax ties for mixed greedy rows
    else:
        # Legacy backends only accept rectangular logits.
        # Independent bonus draw at the final verified position (offset + layout.verified).
        bonus_kwargs: dict[str, Any] = {
            'random_offsets': request_inputs.random_offsets + layout.verified.to(request_inputs.random_offsets.dtype),
        }
        if request_inputs.num_ignore_eos is not None:
            bonus_kwargs['num_ignore_eos'] = request_inputs.num_ignore_eos - layout.verified.to(
                request_inputs.num_ignore_eos.dtype
            )
        if request_inputs.generated_ids is not None or request_inputs.all_ids is not None:
            bonus_rows = torch.arange(batch_size, device=layout.verified.device, dtype=torch.long)
            if request_inputs.generated_ids is not None:
                bonus_kwargs['generated_ids'] = _append_draft_prefix_to_ids(
                    request_inputs.generated_ids, draft_ids, bonus_rows, layout.verified
                )
            if request_inputs.all_ids is not None:
                bonus_kwargs['all_ids'] = _append_draft_prefix_to_ids(
                    request_inputs.all_ids, draft_ids, bonus_rows, layout.verified
                )
        bonus_inputs = replace(request_inputs, **bonus_kwargs)
        bonus_logits = logits.index_select(0, layout.offsets[1:] - 1)
        bonus = FusedLogitsProcessor(bonus_inputs).sampling(bonus_logits)

        filtered = FusedLogitsProcessor(expanded_sampling_inputs).filter_logits(logits)
        if is_greedy is not None:
            filtered = logits.where(expanded_sampling_inputs.top_k[:, None] == 1, filtered)
        target = filtered.index_select(0, layout.restore[:, :-1].flatten()).view(batch_size, num_drafts, -1)

    output_ids, num_rejected, last_token_ids = impl.forward(
        target,
        draft_ids.clamp(0, logits.size(-1) - 1),
        bonus,
        is_greedy=is_greedy,
        random_seeds=request_inputs.random_seeds,
        random_offsets=request_inputs.random_offsets,
        draft_probs=draft_probs,
        **kwargs,
    )

    # Exact iff condition: num_accepted_raw > verified[b] <=> all verified drafts
    # 0..verified[b]-1 were accepted (works uniformly for greedy, random & mixed).
    num_accepted_raw = (num_drafts + 1) - num_rejected
    all_verified_accepted = num_accepted_raw > layout.verified
    if batch_size > 0:
        cols = torch.arange(num_drafts + 1, device=output_ids.device).unsqueeze(0)
        at_bonus = all_verified_accepted.unsqueeze(1) & (cols == layout.verified.unsqueeze(1))
        past_bonus = all_verified_accepted.unsqueeze(1) & (cols > layout.verified.unsqueeze(1))
        bonus_col = bonus.to(output_ids.dtype).unsqueeze(1).expand_as(output_ids)
        output_ids = torch.where(at_bonus, bonus_col, output_ids)
        output_ids = torch.where(past_bonus, torch.full_like(output_ids, PLACEHOLDER_TOKEN_ID), output_ids)
        truncated_rejected = (num_drafts - layout.verified).to(num_rejected.dtype)
        num_rejected = torch.where(all_verified_accepted, truncated_rejected, num_rejected)
        last_token_ids = torch.where(all_verified_accepted, bonus.to(last_token_ids.dtype), last_token_ids)

    return output_ids, num_rejected, last_token_ids


def try_pure_greedy_rejection_sample(
    agent: Any,
    model_inputs: ModelInputs,
    extra_inputs: Any,
    sampling_inputs: SamplingInputs,
    layout: VerificationLayout | None,
    guided_processors: dict | None,
) -> Any | None:
    """Fast pure-greedy decode verification bypassing SamplingInputs expansion & FusedLogitsProcessor."""
    if (
        not model_inputs.is_decoding
        or sampling_inputs.max_top_k != 1
        or bool(guided_processors)
        or (sampling_inputs.max_num_logprobs is not None and sampling_inputs.max_num_logprobs > 0)
        or (sampling_inputs.logits_processors and any(sampling_inputs.logits_processors))
        or sampling_inputs.repetition_penalty is not None
        or int(getattr(sampling_inputs, 'max_repetition_ngram_size', 0) or 0) > 0
        or sampling_inputs.bad_words is not None
        or not hasattr(agent.rejection_sampler, '_impl')
    ):
        return None

    batch_size = int(model_inputs.seq_length.size(0))
    num_spec = int(agent.num_spec_tokens)
    num_expand = num_spec + 1

    if extra_inputs.proposal is not None:
        extra_inputs.proposal.validate(
            extra_inputs.output_draft_token_ids,
            model_inputs.input_ids.reshape(batch_size, -1),
            model_inputs.history_lengths,
            sampling_inputs.sequence_ids,
        )
    else:
        from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2

        hf_cfg = getattr(getattr(agent.specdecode_config, 'model_config', None), 'hf_config', None)
        if is_dflash2(hf_cfg):
            raise RuntimeError('DFlash2 verification is missing its matching proposal q.')

    target_logits = extra_inputs.target_logits
    sw = sampling_inputs.stop_words
    sm = sampling_inputs.stop_mask
    nie = sampling_inputs.num_ignore_eos
    if (sw is not None and sm is not None and nie is not None and sampling_inputs.has_ignore_eos
            and (sampling_inputs.max_ignore_eos is None or sampling_inputs.max_ignore_eos > 0)):
        if layout is None:
            logits_3d = target_logits.view(batch_size, num_expand, -1)
            offs = torch.arange(num_expand, device=nie.device, dtype=nie.dtype).unsqueeze(0)
            eff_mask = ((nie.unsqueeze(1) - offs) > 0).unsqueeze(-1) & sm.unsqueeze(1)
            valid_sw = sw.where(sm, 0).unsqueeze(1).expand(batch_size, num_expand, -1)
            mask_vals = torch.where(
                eff_mask,
                target_logits.new_full((), -float('inf')),
                target_logits.new_full((), float('inf')),
            )
            logits_3d.scatter_reduce_(2, valid_sw, mask_vals, reduce='amin', include_self=True)
        else:
            if layout.anchors_only:
                eff_mask = (nie > 0).unsqueeze(-1) & sm
                valid_sw = sw.where(sm, 0)
            else:
                nie_t = nie.index_select(0, layout.rows) - layout.columns.to(nie.dtype)
                sm_t = sm.index_select(0, layout.rows)
                eff_mask = (nie_t > 0).unsqueeze(-1) & sm_t
                valid_sw = sw.index_select(0, layout.rows).where(sm_t, 0)
            mask_vals = torch.where(
                eff_mask,
                target_logits.new_full((), -float('inf')),
                target_logits.new_full((), float('inf')),
            )
            target_logits.scatter_reduce_(1, valid_sw, mask_vals, reduce='amin', include_self=True)

    target_ids = target_logits.argmax(dim=-1)
    draft_ids = extra_inputs.output_draft_token_ids
    impl = agent.rejection_sampler._impl
    if layout is None:
        output_token_ids, num_rejected_tokens, next_token_ids = impl.forward_greedy(
            target_ids.view(batch_size, num_expand),
            draft_ids,
        )
        last_token_indices = (model_inputs.seq_length.cumsum(0) - 1) - num_rejected_tokens
    else:
        num_drafts = int(draft_ids.size(1))
        if layout.anchors_only:
            bonus = target_ids.to(draft_ids.dtype)
            output_token_ids = draft_ids.new_full((batch_size, num_drafts + 1), PLACEHOLDER_TOKEN_ID)
            output_token_ids[:, 0] = bonus
            num_rejected_tokens = draft_ids.new_full((batch_size,), num_drafts)
            next_token_ids = bonus
        else:
            steps = torch.arange(num_drafts, device=target_ids.device)
            valid_drafts = draft_ids.masked_fill(
                steps.unsqueeze(0) >= layout.verified.unsqueeze(1), PLACEHOLDER_TOKEN_ID
            )
            output_token_ids, num_rejected_tokens, next_token_ids = impl.forward_greedy(
                target_ids[layout.restore], valid_drafts
            )
        last_token_indices = layout.offsets[:-1] + (num_spec - num_rejected_tokens).clamp_min(0)

    return extra_inputs.clone(
        next_token_ids=next_token_ids,
        last_token_indices=last_token_indices,
        num_rejected_tokens=num_rejected_tokens,
        output_token_ids=output_token_ids,
        target_logits=None,
        logprobs=None,
        proposal=None,
        draft_probs=None,
        verification_layout=None,
    )


def maybe_build_dspark_av(
    specdecode_config: Any,
    cache_config: Any,
    device: str | torch.device = 'cuda',
    dist_ctx: Any = None,
):
    """Construct ``DSparkAdaptiveVerification`` when enabled for DSpark."""
    if not (specdecode_config is not None and specdecode_config.enable_adaptive_verification
            and specdecode_config.method == 'dspark'):
        return None
    dspark_cfg = specdecode_config.dspark
    max_slots = (getattr(cache_config, 'num_state_caches', None)
                 or getattr(cache_config, 'max_batches', 128) + 8)
    dist_cfg = getattr(dist_ctx, 'dist_config', None) or getattr(specdecode_config, 'dist_config', None)
    if dist_cfg is not None and getattr(dist_cfg, 'attn_tp', None):
        attn_tp = int(dist_cfg.attn_tp)
    else:
        from lmdeploy.pytorch.distributed import get_tp_world_rank

        try:
            attn_tp = int(get_tp_world_rank('attn')[0] or 1)
        except Exception:
            attn_tp = 1
    buckets = getattr(cache_config, 'cudagraph_capture_batch_sizes', None) or None
    if buckets:
        from lmdeploy.pytorch.config import normalize_cudagraph_capture_batch_sizes

        buckets = normalize_cudagraph_capture_batch_sizes(buckets, getattr(cache_config, 'max_batches', max(buckets)))
    return DSparkAdaptiveVerification(
        specdecode_config.num_speculative_tokens,
        batch_buckets=buckets,
        max_slots=max_slots,
        device=device,
        confidence_threshold=None if dspark_cfg is None else dspark_cfg.confidence_threshold,
        attn_tp=attn_tp,
    )
