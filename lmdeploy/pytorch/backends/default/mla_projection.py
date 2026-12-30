# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP MLA projection and compact-KV attention.

Dispatch-reduction notes (this worktree):
- `_rope` uses the fused ``torch_npu.npu_rotary_mul(rotary_mode='half')`` op on
  NPU: r1*input + r2*cat(-x2, x1) is exactly the manual rotate-half + mul + mul
  + addcmul chain, verified op-level BIT-EXACT (fp32 in, bf16 out) across
  n=1..4096 / heads 24-25 / 5 seeds / extreme positions & magnitudes. The
  YaRN32 FP32 inv_freq[32], partial-rotary-64 and mscale semantics are
  unchanged (mscale ``factor`` stays a separate multiply after the fused op).
  Saves the rotate-half cat + two muls + addcmul per rope (one rope per layer,
  already batched over q_pos+k_pos).
- `_norm` / `_pos_deinterleave` use the fused ``torch_npu.npu_rms_norm`` kernel
  for narrow rows (last dim <= 256: the 64/192-wide pos/content norms). The
  fused kernel's fp32 mean reduction is NOT bit-identical to torch's for wider
  rows (512/1536: data-dependent ~3e-8 fp32 differences, measured), so those
  keep the original manual chain to preserve the eager bit-exact contract.
- `_project_compact_inputs` computes the q/k pos rope cos/sin once, and applies
  the two pos ropes in one batched rope over a concatenated head axis
  (identical positions/inv_freq/factor -> identical per-element values).
- `vf*cos + rotated*sin` and `m1*sc + m2` use ``addcmul`` (same mul-then-add
  rounding per element, verified bit-exact).
- the compact-path `scale` rstd uses ``npu_rms_norm(...)[1]`` (gamma-independent
  rstd output) for the 192-wide content key rows.
- cache record/scale writes use flat ``index_copy_`` instead of advanced
  ``index_put_`` (pure data movement, same values to same slots; indices are
  unique per request since positions are distinct).
- `forward_compact` adds a decode fast path (every request has count == 1 and
  there is no padding): per-request math keeps the original op sequence; only
  loop-invariant views are hoisted and the output rows are stacked once
  instead of copied row-by-row into a zeros buffer. Append/prefill (any
  count > 1) keeps the original loop structure with only the bit-exact
  elementwise/indexing rewrites above.
- KV-record writes inside graph capture derive absolute positions from the
  fill-refreshed device `positions` tensor (capture branch only; eager keeps
  the original arange(history, ...) — M2_G8a, see m2_g8a_write_positions_probe).
- the decode read window inside graph capture gathers a static
  `graph_read_window()` positions per request, masked past the
  fill-refreshed device kv_seqlens (capture branch only; eager keeps
  arange(history + 1) — M2_G8b). Longer-than-window requests stay eager via
  the support_cuda_graph host guard.
- the append/prefill attention loop can be replaced by a chunked batched
  token x head path (``_attend_compact_prefill_vectorized``, E2c), gated
  behind ``NCP_MLA_PREFILL_VECT=1`` (default off keeps the per-token loop;
  decode/graph paths untouched; non-bit-exact, fp64-oracle gated).
- decode record reads use a cross-step incremental flat-index cache
  (``_RecordIndexState``, E3a): instead of rebuilding each request's
  ``arange/div/index/mod`` position -> slot mapping every step on every
  layer (~5 dispatch kernels per row per layer per step), the flat slot of
  each position is cached in a fixed (rows, width) device buffer and
  extended in place by one column per step (one batched scatter, shared by
  all layers through ``_IDX_STATE_REGISTRY``). Reads become a single flat
  gather per row. The cache is bit-exact vs the per-step rebuild: the
  stored slot for position p is exactly
  ``blocks[r, p // page_size] * page_size + p % page_size`` — the same
  slots (in the same order) the eager per-row gather touches; all gathered
  values and the downstream math are unchanged. Staleness contract,
  NPUGraph lifecycle and invalidation rules are documented on
  ``_RecordIndexState``.
"""
import contextlib
import os
from contextvars import ContextVar

import torch
from torch.nn import functional as F

from lmdeploy.pytorch import envs as _envs

from ..mla_projection import MLAProjectionImpl
from .graph_utils import graph_read_window, stream_capturing

try:
    import torch_npu
    _HAS_NPU = hasattr(torch_npu, 'npu_rms_norm')
except ImportError:
    torch_npu = None
    _HAS_NPU = False

# Round2 Triton: batched paged compact-MLA attention kernels (decode +
# chunked prefill). ``NCP_MLA_TRITON=0`` opts out; unsupported shapes and
# missing flat cache tables keep the original per-row paths.
try:
    from ...kernels.ascend.triton_ops.mla_attention import batched_mla_attention
    _HAS_TRITON_MLA = True
except ImportError:  # pragma: no cover - non-NPU / no-triton environments
    _HAS_TRITON_MLA = False

try:
    from ...kernels.ascend.triton_ops.mla_attention import (
        batched_mla_attention_dynamic_decode as _dynamic_decode_fn)
    _HAS_DYN_MLA = True
except ImportError:  # pragma: no cover - older triton module without dynamic kernel
    _dynamic_decode_fn = None
    _HAS_DYN_MLA = False

# Phase-A fused decode softmax kernel (mla_fullchain_fusion). Same import
# module as the round2 kernels; a missing symbol keeps the round2 path.
try:
    from ...kernels.ascend.triton_ops.mla_attention import (
        batched_mla_attention_fused_decode as _fused_decode_fn)
    _HAS_FUSED_A = True
except ImportError:  # pragma: no cover
    _HAS_FUSED_A = False

# Phase A-SK split-K two-phase fused decode softmax (mla_fullchain_fusion
# follow-up). Missing symbol keeps the round2 path.
try:
    from ...kernels.ascend.triton_ops.mla_attention import (
        batched_mla_attention_sk_decode as _sk_decode_fn)
    _HAS_SK_A = True
except ImportError:  # pragma: no cover
    _HAS_SK_A = False

# E3b head-inner decode attention (c1_headinner_tiling_retune): record tile
# loaded/converted once per (row, window-block), all heads computed inside.
# Missing symbol keeps the round2 path.
try:
    from ...kernels.ascend.triton_ops.mla_attention import (
        batched_mla_attention_headinner as _headinner_fn)
    _HAS_HEADINNER = True
except ImportError:  # pragma: no cover
    _HAS_HEADINNER = False


# Round2 gate attribution (2026-12-21): the round2 golden real-b1 regression
# 4092 -> 4030 (68 diff rows vs 5) was root-caused (2026-12-22,
# reports/triton_precision_analysis_20261222.md) to this wrapper skipping the
# eager bf16 quantization of q_scaled/absorbed (fp32 elementwise + fp32 matmul
# before the kernel). The dtype contract was restored in
# kernels/ascend/triton_ops/mla_attention.py (bf16 q_scaled/absorbed, one
# .float() before the score dot): NPU synthetic rows=1 is now bit-exact vs
# eager (0/6144), and the worker gate with NCP_MLA_TRITON=1 re-passed
# (real-b1 4093 / random-b1 4095). Default ON for the card0 eager golden gate
# (daemon re-run); NCP_MLA_TRITON=0 is the kill-switch.
def _triton_mla_enabled() -> bool:
    return _envs.ncp_mla_triton


def _dynamic_window_enabled() -> bool:
    return _envs.ncp_mla_dyn_window


def dynamic_window_decode_available(rank: int, pos_dim: int, *, device_type: str = 'npu',
                                    dtype: torch.dtype = torch.bfloat16) -> bool:
    """Single source of truth for the dynamic-window decode graph path.

    Graph eligibility (``NCPGraphMixin._dynamic_window_eligible``) and the
    actual MLA dispatch in ``DefaultMLAProjectionImpl.forward_compact`` must
    agree: if the dynamic kernel cannot run (Triton disabled/missing or the
    geometry/dtype is unsupported), the graph gate must fall back to the
    static read-window limit instead of capturing a static-window graph that
    would silently truncate long contexts.
    """
    return bool(_HAS_DYN_MLA and _dynamic_decode_fn is not None
                and _dynamic_window_enabled() and _triton_mla_enabled()
                and device_type == 'npu' and dtype == torch.bfloat16
                and rank > 0 and rank % 128 == 0 and (rank & (rank - 1)) == 0
                and pos_dim > 0 and pos_dim % 64 == 0)


def mla_split_enabled() -> bool:
    """W2 projection downshift (piecewise phase 2): when ON, the MLA compact
    path under piecewise prefill capture splits into an in-graph pure
    projection/RoPE piece plus an eager page-write + attention-core boundary
    (see ``NCPMLAttention.enable_piecewise_cuda_graph``). Default OFF — the
    monolithic whole-layer eager boundary is unchanged."""
    return _envs.ncp_prefill_mla_split


def _fused_a_enabled() -> bool:
    """Phase-A fused decode softmax kernel (mla_fullchain_fusion): one
    online-softmax Triton kernel replaces scores kernel + torch softmax +
    latent kernel on the non-causal decode path. Default OFF; set
    NCP_MLA_FUSED_A=1 to route decode through
    ``batched_mla_attention_fused_decode``."""
    return _envs.ncp_mla_fused_a


def _sk_a_enabled() -> bool:
    """Phase A-SK split-K two-phase fused decode softmax
    (mla_fullchain_fusion): per-window-block partial (m, l, acc) kernel at
    round2 scores-kernel parallelism + one online-merge kernel. Replaces the
    scores kernel + torch softmax + latent kernel on the non-causal decode
    path. Default OFF; set NCP_MLA_FUSED_SK=1 to route decode through
    ``batched_mla_attention_sk_decode``."""
    return _envs.ncp_mla_fused_sk


def _headinner_enabled() -> int:
    """E3b head-inner decode attention (c1_headinner_tiling_retune): default 3
    = fp32 vector latent partials (flipped ON 2026-12-25 after registered E3
    gate PASS: op bit-identical/wrapper bit-identical, graph v3 b1 -3.1% / b4
    -6.7% / b16 -10.66% decode, worst regression +0.01%; 6-group re-verify
    chain FAIL was a harness parse artifact -- golden_total() read $4 vs-H200
    against vs-XTuner floors -- corrected_verdict.json PASS with all 6 groups
    byte-identical to baseline, see runs/perf/gate_headinner_flip6g_20261225/).
    0 = legacy round2 path; 4 = cube hi/lo PV variant (faster still, borderline
    oracle gate -- requires a fresh golden gate). Decode (non-causal) only,
    like the fused/SK gates."""
    try:
        v = int(_envs.ncp_mla_headinner)
    except ValueError:
        return 0
    return v if v in (3, 4) else 0


_EPS = 1e-6

# aclnnRmsNorm's fp32 mean reduction matches torch bit-exactly for narrow rows
# (last dim <= 256 verified across shapes/seeds); wider rows show data-dependent
# ~3e-8 fp32 reduction differences, so the fused op is gated to narrow rows.
_RMS_FUSED_MAX_DIM = 256


def _wide_rms_fused_enabled() -> bool:
    """Qwen3.5-round probe (2026-12-22): opt-in aclnnRmsNorm for the WIDE rows the
    narrow-row gate keeps on the manual chain — the 512-wide MLA latent norm and the
    1536-wide q_down norm (eager microbench -60%~-65% per call, 5-pass manual chain
    -> 1 fused pass). NOT bit-exact: aclnn's fp32 mean reduction order differs
    (~3.3e-7 rel, measured), flipping ~1-2e-6 of the bf16 outputs at width 1536
    (14/6.29M worst case; 0/2.1M measured at width 512, but data-dependent near-tie
    flips stay possible, so this can never claim bit-exactness). Default OFF keeps
    the eager bit-exact contract; enabling requires the golden gate (total drop <= 2,
    per-case <= 1) exactly like the E2c non-bit-exact precedent.

    2026-12-22 it109 op-level gate (card0, harness/runs/eager/wide_rms_op_level_test_20261222.py):
    flag OFF bit-exact vs manual on all widths; flag ON flips 0-11/6.29M (<=1.7e-6,
    in the documented 1-2e-6 band), max_abs <= 9.8e-4 = 1-2 bf16 ulp at |x|~0.125,
    fp32 contract consistent; no NaN/Inf, narrow-256 control untouched (0 flips).
    Default ON per the qwen35_audit flag-gate precedent (mudd gelu/rstd); daemon
    golden validates, revert flag default on per-case drop >1 or total >2."""
    return _envs.ncp_wide_rms_fused

_ONES_CACHE = {}


def _ones(dim, device):
    key = (device, dim)
    gain = _ONES_CACHE.get(key)
    if gain is None:
        gain = torch.ones(dim, device=device, dtype=torch.float32)
        _ONES_CACHE[key] = gain
    return gain


# ---------------------------------------------------------------------------
# E3a: cross-step incremental record-index cache (decode read window).
# ---------------------------------------------------------------------------

# Slots are int64 flat indices into pages.view(-1, last_dim); headroom keeps
# warm extension allocation-free as histories grow (+1 token per step).
_IDX_HEADROOM = 256


def _idx_cache_disabled() -> bool:
    return _envs.ncp_idx_cache_disable


def _idx_cache_verify() -> bool:
    return _envs.ncp_idx_cache_verify


def _idx_cache_min_window() -> int:
    """Optional lower bound for the cold-built cache width (tokens). Set
    ``NCP_IDX_MIN_WINDOW`` >= the graph read window before capture to make
    the eager-built cache wide enough for the capture branch to adopt."""
    return max(0, _envs.ncp_idx_min_window)


# Graph scope (captured Ascend decode graph key) attached to captured index
# buffers so evicting one graph can release exactly that graph's buffers.
_INDEX_STATE_SCOPE: ContextVar[object] = ContextVar('mla_index_state_scope', default=None)


@contextlib.contextmanager
def index_state_scope(scope):
    token = _INDEX_STATE_SCOPE.set(scope)
    try:
        yield
    finally:
        _INDEX_STATE_SCOPE.reset(token)


class _RecordIndexState:
    """Cross-step flat record-index cache for the compact decode read window.

    ``idx[r, p]`` holds the flat slot of position ``p`` for decode row ``r``:
    ``blocks[r, p // page_size] * page_size + p % page_size`` — exactly the
    slots (in the same position order) the per-step ``pages[page_ids,
    in_page, 0]`` gather touches. Columns fill left-to-right as decode steps
    append one token per row, so a step only writes column ``positions[r]``
    (the new token's absolute position) and reads ``idx[r, :history + 1]``.

    Graph compatibility (M2 NPUGraph/ACLGraph):
    - State lives in fixed device buffers created outside the captured
      region whenever a warmup step ran first (the normal M2 flow). The
      per-step extension is a pure device-side in-place ``scatter_`` of one
      column per row from the fill-refreshed ``positions`` tensor and the
      live ``blocks`` table — no host sync, no ``.item()``, no boolean
      indexing — so the same captured kernels replay every step. At replay
      Python never runs; the captured scatter writes column
      ``positions[r]`` (absolute, fill-refreshed per M2_G8a), which is the
      correct column for any replay step.
    - Buffer lifetime: the buffer is strongly held by ``_IDX_STATE_REGISTRY``
      (module level), never freed while a captured graph may reference it.
      States marked ``captured`` are never evicted. The cached gather indices
      make replay reads valid as long as the page table of the session's
      rows is stable, which a fixed decode bucket guarantees.
    - Columns beyond a row's current ``kv_len`` hold stale-but-in-bounds
      indices (cold build fills all ``width`` columns from the live block
      table, so gathers never index out of range); the graph read path
      masks those lanes via ``kv_seqlens`` exactly as before.

    Invalidation contract: the cache assumes that between two decode steps
    of the same row, (a) the row keeps the same request (per-row total
    growing by exactly 1 is the warm gate) and (b) its page-table row is not
    remapped (block ids only ever grow for a live sequence). Any other
    mutation — row reorder with coincidentally equal totals, mid-decode
    remap with content copy, a prefill/append step (totals jump) — must go
    through the cold path; totals mismatch triggers it automatically except
    for (a)/(b), which serving never does to a live decode row. Set
    ``NCP_IDX_CACHE_VERIFY=1`` to assert warm columns against a from-scratch
    rebuild every step (host sync; tests/diagnosis only).
    """

    __slots__ = ('idx', 'last_totals', 'updated_meta', 'captured', 'scope')

    def __init__(self, idx, last_totals, updated_meta, captured=False, scope=None):
        self.idx = idx
        self.last_totals = last_totals
        self.updated_meta = updated_meta
        self.captured = captured
        self.scope = scope


_IDX_STATE_REGISTRY: dict = {}


def _prefill_vect_enabled() -> bool:
    """E2c: batched MLA prefill attention (append, non-decode_all branch).
    Default on after gateB golden PASS (2026-12-18, near-tie margin verdict);
    ``NCP_MLA_PREFILL_VECT=0`` opts out. Decode paths
    (``_attend_compact_decode*``) and graph capture are never routed here."""
    return _envs.ncp_mla_prefill_vect


def _attendprep_hostcut_level() -> int:
    """prefill_b1_attendprep_hostcut (it175, worker direction): inside
    ``_attend_compact_prefill_vectorized``, hoist the per-tile validity mask
    to one full-window compare and defer the per-tile latent bf16 cast to ONE
    cast after the tile loop with a single fused value matmul (drops most
    per-tile ``.to``/``_to_copy`` calls). Bit-exact by construction for
    finite scores; keep/drop is gated on op-level UT bit-exact parity +
    paired same-session graph-mode bench (NOT op counts). Default OFF.

    Levels (``NCP_ATTENDPREP_HOSTCUT``):
      ``0`` (default)  OFF — original per-tile invert + masked_fill + casts
      ``1``            edits 1+2+3 — additive -inf bias replacing masked_fill.
                       REJECTED by paired bench (card5 2026-12-23: b1 prefill
                       +11.55% paired): at history=0 the per-tile broadcast
                       add moves more device bytes than masked_fill's
                       clone+fill (+0.79ms/call microbench), despite fewer
                       CPU dispatches.
      ``2``            edits 1+3 — hoisted bool mask (kills per-tile invert)
                       + deferred cast/fused value bmm. No bias tensor, no
                       bool index_put."""
    v = str(_envs.ncp_attendprep_hostcut)
    return int(v) if v in ('0', '1', '2') else 0


def _batch_page_write_mode() -> str:
    """Admission mode for the batched decode page/scale write
    (``NCP_MLA_BATCH_PAGEWRITE``; p1a_conditional_decode_only 2026-12-25):

      ``0`` OFF — original per-request loop everywhere.
      (default ``2`` since it743 pw2 flip 2026-12-25: decode-graph-only admission)
      ``1``           legacy small-op behaviour (2026-12-22): batched write on
                      EVERY decode-shaped step (eager and capture).
      ``2``           decode-graph-only: batched write only when the step is
                      being captured into a decode graph (``capturing``);
                      eager steps (mixed prefill/decode phase, width
                      transitions) keep the original loop verbatim.

    The write is shape-gated to decode-shaped batches either way (every
    request appends exactly one token and all rows are live), so prefill
    forwards (``count != 1``) already decline it before any work. Mode ``2``
    additionally confines the new kernels to captured replay — the phase
    where the it735 gate measured the win (b16 decode -4.11%) — leaving
    every eager step bit-identical to the flag-OFF tree.
    """
    return _envs.ncp_mla_batch_pagewrite


def _batch_page_write_admitted(capturing: bool) -> bool:
    """True when the batched write may run for this step under the current
    mode (see :func:`_batch_page_write_mode`)."""
    mode = _envs.ncp_mla_batch_pagewrite
    if mode == '1':
        return True
    if mode == '2':
        return capturing
    return False


def _contig_weight_cache_enabled() -> bool:
    """Small-op round (2026-12-22): materialize the per-step non-contiguous
    ``kv_up`` value slice transpose once per weight tensor (weak-keyed cache)
    instead of handing every decode/prefill matmul a strided
    ``kv_up.view(h, qk+v, r)[:, qk:].transpose(1, 2)`` view that shows up as
    Matmul_Slice/Transpose kernels. Bit-exactness of the strided-B vs
    contiguous-B matmul is verified op-level (torch.equal on real decode
    shapes) before enabling; default OFF keeps the original views."""
    return _envs.ncp_mla_contig_weights


def _vw_t(value_weight):
    """``[heads, v_dim, rank] -> [heads, rank, v_dim]`` for the decode/prefill
    value matmuls: the original strided transpose view, or a contiguous copy
    under ``NCP_MLA_CONTIG_WEIGHTS=1``.

    No module-global cache: per-impl caches live on
    ``DefaultMLAProjectionImpl`` and are refreshed in place by
    ``prepare_weights`` (global id()/view-keyed caches leaked under
    ``inference_mode``)."""
    if _contig_weight_cache_enabled():
        return value_weight.transpose(1, 2).contiguous()
    return value_weight.transpose(1, 2)


# Max [chunk_tokens, window] cells per vectorized prefill chunk. Since the
# E2c-hoist change the KV window is gathered once per request, so this cap no
# longer bounds a gather transient — it only bounds the per-chunk scores
# transient (cells * heads * 4 bytes) and the broadcast matmul tile size.
# Tunable via ``NCP_MLA_PREFILL_VECT_CELLS`` (larger values raise per-chunk
# NPU parallelism for long-history prefill at proportional transient cost).
_PREFILL_VECT_CELLS = _envs.ncp_mla_prefill_vect_cells
_PREFILL_VECT_CHUNK = 64


def _idx_fuse_enabled() -> bool:
    """decode_b16_index_gather_fuse phaseA (2026-12-23; default flipped ON
    after the b-spec confirm chain, see below; ``NCP_MLA_IDX_FUSE=0``
    restores the pre-fuse path): build the decode read-window flat record-index
    table once per step from the live block table and share it across all
    MLA layers of the step.

    Today (E3a cache enabled by default) the capture branch of
    ``_attend_compact_decode_triton`` still always returns None: a capture
    bucket shares ONE metadata object across its warmup and capture
    forwards (probe 2026-12-23: capture e3a calls return the stale warm
    table, width 258-264, via the unguarded metadata-identity branch of
    ``_decode_idx_state``), the width check (>= read window 2048) rejects
    it, and graph-mode decode therefore falls back to
    ``_attend_compact_decode_graph``'s per-row advanced indexing:
    ``blocks[row, page_cols]`` + ``pages[page_ids, in_page, 0]`` = rows x
    layers x (Index + IndexCheck + Cast) pairs per step — the b16 replay
    trace's Index 11.55ms + IndexCheck 2.86ms + a Cast share. With a valid
    per-step table the golden-proven batched Triton path runs under capture
    too (the table values are bit-identical to ``_cold_record_index``: pure
    int64 ``blocks[r, p // ps] * ps + p % ps``).

    No cross-step state: the table is rebuilt from the live
    ``metadata.block_offsets`` every step, so the E3a warm-cache hazards
    (Predictor clock swapping request identity between steps at equal
    totals) cannot apply — nothing from step k-1 is ever read. Capture
    safety: fixed shapes, no host sync, no data-dependent control flow; the
    table is a plain intermediate allocated in the graph pool during
    capture, rebuilt every replay by the first layer's captured kernels and
    read by the other layers of the same step (metadata-identity keyed).

    Default flipped 0->1 on 2026-12-23 (it193e): card0 gate KEEP_BAR_MET
    (golden real-b1+random-b1 PASS_ROW_PARITY, decode b16 paired
    46.04->38.52ms, median -15.15%/-14.27% worst, 3/3 pairs) + b-spec
    confirm chain verdict CONFIRM_CLEAN_TO_FLIP (prefill b1 ranges overlap
    = noise; decode b4 -3.5% paired is an improvement, ranges disjoint).
    Evidence: runs/perf/indexgather_card0_gate_verdict.json,
    runs/perf/indexgather_bspec_verdict.json."""
    return _envs.ncp_mla_idx_fuse


# (device index, page_size, blocks shape, rows, width) -> per-step states.
# Mirrors ``_IDX_STATE_REGISTRY``: captured-phase buffers stay referenced for
# the lifetime of the graphs that captured them; non-captured entries are
# pruned to a few per key.
_STEP_IDX_STATE_REGISTRY: dict = {}

# (device index, window, page_size) -> pos[1, window] (long). Step-independent
# integer constant: positions [0, window) never depend on data.
_STEP_IDX_CONSTS: dict = {}


def reset_index_state_caches() -> None:
    """Drop per-step record-index caches tied to released graphs."""
    _STEP_IDX_STATE_REGISTRY.clear()
    try:
        _IDX_STATE_REGISTRY.clear()
    except NameError:
        pass


def release_index_state_caches_for_scope(scope) -> None:
    """Drop captured index buffers owned by one evicted graph scope."""
    if scope is None:
        return
    for registry in (_STEP_IDX_STATE_REGISTRY, _IDX_STATE_REGISTRY):
        for key, slots in list(registry.items()):
            kept = [state for state in slots
                    if not (getattr(state, 'captured', False)
                            and getattr(state, 'scope', None) == scope)]
            if kept:
                registry[key] = kept
            else:
                registry.pop(key, None)


class _StepIdxState:
    __slots__ = ('idx', 'meta', 'captured', 'scope')

    def __init__(self, idx, meta, captured=False, scope=None):
        self.idx = idx
        self.meta = meta
        self.captured = captured
        self.scope = scope


def _step_window_consts(window, page_size, device):
    key = (device.index if device.index is not None else 0, window, page_size)
    consts = _STEP_IDX_CONSTS.get(key)
    if consts is None:
        consts = torch.arange(window, device=device, dtype=torch.long).unsqueeze(0)
        _STEP_IDX_CONSTS[key] = consts
    return consts


def _step_window_record_index(blocks, page_size, rows, width, metadata, capturing):
    """Per-step [rows, width] flat record-index table for positions
    [0, width), shared by every layer of the step.

    Exactly-once per step: the first layer that sees a fresh ``metadata``
    object builds the table; later layers of the same step (same metadata
    identity) reuse the buffer. Capture phase is handled explicitly (E3a
    lacks this guard: its identity branch returns the stale warmup table at
    capture): a capture bucket shares one metadata object across warmup and
    capture forwards, so the clause ``not (capturing and not
    state.captured)`` makes the first CAPTURED layer rebuild the table
    inside the graph pool while the shared-metadata warmup forwards keep
    reusing the eager-pool buffer; replay re-executes the captured build
    kernels, so every replay step reads its own live table.
    Returns None to keep the original paths whenever a precondition is not
    met."""
    if rows <= 0 or blocks.dim() != 2 or len(blocks) < rows:
        return None
    width = min(width, blocks.shape[1] * page_size)
    if width <= 0:
        return None
    device_index = blocks.device.index if blocks.device.index is not None else 0
    key = (device_index, page_size, tuple(blocks.shape), rows, width)
    slots = _STEP_IDX_STATE_REGISTRY.setdefault(key, [])
    for state in slots:
        if state.meta is metadata and not (capturing and not state.captured):
            return state.idx
    pos = _step_window_consts(width, page_size, blocks.device)
    idx = _batched_flat_record_index(blocks, pos.expand(rows, -1), page_size)
    if len(slots) >= 4:
        for pos_i, old in enumerate(slots):
            if not old.captured:
                slots.pop(pos_i)
                break
    state = _StepIdxState(idx, metadata, capturing,
                          scope=_INDEX_STATE_SCOPE.get() if capturing else None)
    slots.append(state)
    return idx


def _batched_flat_record_index(blocks, positions, page_size):
    """flat = blocks[r, pos // ps] * ps + pos % ps for every row, device-side
    (integer math, exact). Returns a 2-D (rows, k) table."""
    pos = positions if positions.dim() == 2 else positions.unsqueeze(1)
    page_cols = torch.div(pos, page_size, rounding_mode='floor')
    in_page = pos % page_size
    page_ids = blocks.gather(1, page_cols)
    if page_ids.dtype != torch.long:
        page_ids = page_ids.to(torch.long)
    return page_ids * page_size + in_page


def _cold_record_index(blocks, page_size, rows, width, device):
    """Full (rows, width) flat-index table from the live block table; also
    the reference the verify mode compares warm columns against. All width
    columns are filled, so gathered indices are always in-bounds even for
    positions past a row's current kv_len (stale rows are masked out)."""
    pos = torch.arange(width, device=device, dtype=torch.long).expand(rows, width)
    page_cols = torch.div(pos, page_size, rounding_mode='floor')
    in_page = pos % page_size
    row_ids = torch.arange(rows, device=device, dtype=torch.long).unsqueeze(1)
    page_ids = blocks[row_ids, page_cols]
    if page_ids.dtype != torch.long:
        page_ids = page_ids.to(torch.long)
    return page_ids * page_size + in_page


def _idx_state_slots(blocks, page_size, rows):
    device_index = blocks.device.index if blocks.device.index is not None else 0
    key = (device_index, page_size, tuple(blocks.shape), rows)
    return _IDX_STATE_REGISTRY.setdefault(key, [])


def _decode_idx_state(blocks, positions, page_size, history_lengths, metadata, capturing,
                      min_window):
    """Return the decode rows' record-index cache, extended in place for this
    step, or None to fall back to the per-step rebuild.

    Exactly-once per step: the first layer that sees a fresh ``metadata``
    object performs the update; later layers of the same step (same metadata
    identity) reuse the buffer. The batched extension costs ~6 dispatches
    per step instead of ~5 per row per layer per step."""
    rows = len(history_lengths)
    if (_idx_cache_disabled() or rows == 0 or blocks.dim() != 2 or len(blocks) < rows
            or len(positions) != rows or positions.dtype != torch.long):
        return None
    cap = blocks.shape[1] * page_size
    need = max(history_lengths) + 1
    if need > cap:
        return None
    slots = _idx_state_slots(blocks, page_size, rows)
    min_width = min_window if capturing else _idx_cache_min_window()
    for state in slots:
        # During capture the warmup and captured forwards share one metadata
        # object, so only skip within the same phase. The first captured
        # layer records the scatter; later layers reuse it.
        if state.updated_meta is metadata and not (capturing and not state.captured):
            return state.idx
    for state in slots:
        totals = state.last_totals
        if (totals is not None and len(totals) == rows
                and all(totals[r] == history_lengths[r] for r in range(rows))
                and need <= state.idx.shape[1]
                and state.idx.shape[1] >= min_width):
            new_idx = _batched_flat_record_index(blocks, positions, page_size)
            col = positions if positions.dim() == 2 else positions.unsqueeze(1)
            state.idx.scatter_(1, col, new_idx)
            state.last_totals = [history + 1 for history in history_lengths]
            state.updated_meta = metadata
            state.captured = state.captured or capturing
            if capturing and state.scope is None:
                state.scope = _INDEX_STATE_SCOPE.get()
            if _idx_cache_verify() and not capturing:
                width = need
                rebuilt = _cold_record_index(blocks, page_size, rows, width, blocks.device)
                if not torch.equal(state.idx[:, :width], rebuilt):
                    raise AssertionError(
                        'NCP_IDX_CACHE_VERIFY: warm record-index columns diverge from the '
                        'live block table (page-table remap or row reorder mid-decode?)')
            return state.idx
    width = min(max(need + _IDX_HEADROOM, min_width or 0), cap)
    if capturing and width < min_window:
        # Cannot widen a cache inside capture without risking allocation in
        # the graph pool; run the original per-step rebuild for this bucket
        # (pre-size with NCP_IDX_MIN_WINDOW to adopt the cache instead).
        return None
    idx = _cold_record_index(blocks, page_size, rows, width, blocks.device)
    # Retain at most a few non-captured states per layout key; stale warm
    # step entries would otherwise leak device buffers forever.
    if len(slots) >= 4:
        for pos, old in enumerate(slots):
            if not old.captured:
                slots.pop(pos)
                break
    state = _RecordIndexState(idx, [history + 1 for history in history_lengths], metadata, capturing,
                              scope=_INDEX_STATE_SCOPE.get() if capturing else None)
    slots.append(state)
    return idx


def _rms_fused_ok(xf: torch.Tensor, gain: torch.Tensor) -> bool:
    if not (_HAS_NPU and xf.is_npu):
        return False
    if xf.dim() < 1 or xf.shape[-1] != gain.shape[-1]:
        return False
    if xf.shape[-1] > _RMS_FUSED_MAX_DIM and not _wide_rms_fused_enabled():
        return False
    if xf.stride(-1) != 1 or gain.stride(-1) != 1:
        return False
    return gain.dtype == torch.float32 and xf.dtype == torch.float32


def _inv_rms(x: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    return torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + _EPS)


def _norm(x: torch.Tensor, weight: torch.Tensor, zero_centered: bool) -> torch.Tensor:
    xf = x.float()
    gain = (weight.float() + 1.0) if zero_centered else weight.float()
    if _rms_fused_ok(xf, gain):
        return torch_npu.npu_rms_norm(xf, gain, _EPS)[0].to(x.dtype)
    return ((xf * _inv_rms(xf, -1)) * gain).to(x.dtype)


def _pos_deinterleave(raw: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = raw.float()
    gain = weight.float()
    if _rms_fused_ok(xf, gain):
        normed = torch_npu.npu_rms_norm(xf, gain, _EPS)[0]
    else:
        normed = (xf * _inv_rms(xf, -1)) * gain
    interleaved = torch.cat((normed[..., 0::2], normed[..., 1::2]), dim=-1)
    return interleaved.to(raw.dtype)


def _rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor, device) -> tuple:
    """cos/sin over the duplicated angle vector; identical to computing
    cat(angles, angles) first, since every element is the same fp32 product."""
    freq = inv_freq.to(device, torch.float32)
    freq = torch.cat((freq, freq))
    angles = positions.to(device, torch.float32)[:, None] * freq[None, :]
    return torch.cos(angles), torch.sin(angles)


def _rope(values: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, factor: float,
          cos_sin: tuple | None = None) -> torch.Tensor:
    width = values.shape[-1]
    if cos_sin is None:
        cos_sin = _rope_cos_sin(positions, inv_freq, values.device)
    cos, sin = cos_sin
    vf = values.float()
    if (_HAS_NPU and vf.is_npu and vf.dim() == 3 and width % 2 == 0 and width < 896
            and cos.dim() == 2):
        # aclnnRotaryMul (rotary_mode='half') computes
        #   r1 * input + r2 * cat(-x2, x1),  x1, x2 = chunk(input, 2, -1)
        # — exactly the manual chain below (rotate-half cat + mul + mul +
        # addcmul) merged into one dispatch. Op-level BIT-EXACT on fp32
        # inputs vs the addcmul chain (n=1/4/16/64/256/1024/2048/4096,
        # heads 24/25, seeds 1..2024, positions {0, 4095, 100000},
        # large-magnitude bf16 inputs; bf16 outputs torch.equal), so the
        # YaRN32 FP32 inv_freq[32] / partial-rotary-64 / mscale contract is
        # unchanged; the mscale ``factor`` multiply stays outside the fused
        # op (folding it into cos/sin would change the fp32 rounding order).
        # Plain aclnn dispatch: no host sync, NPUGraph/ACLGraph capture safe.
        vf4 = vf.unsqueeze(0)                   # BSND: [1, n, heads, width]
        cos4 = cos.unsqueeze(0).unsqueeze(2)    # [1, n, 1, width]
        sin4 = sin.unsqueeze(0).unsqueeze(2)
        out = torch_npu.npu_rotary_mul(vf4, cos4, sin4, rotary_mode='half').squeeze(0)
    else:
        rotated = torch.cat((-vf[..., width // 2:], vf[..., : width // 2]), dim=-1)
        while cos.dim() < vf.dim():
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        out = torch.addcmul(vf * cos, rotated, sin)
    return (out * factor).to(values.dtype)


class DefaultMLAProjectionImpl(MLAProjectionImpl):
    def __init__(self):
        self._kv_up_t_cache = None

    def prepare_weights(self, weights):
        """Refresh the optional contiguous kv_up value transpose in place."""
        cache = self._kv_up_t_cache
        if cache is None or cache[0] is not weights.kv_up:
            return
        _, heads, qk_dim, v_dim, rank, tensor = cache
        view = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:]
        tensor.copy_(view.transpose(1, 2))

    def _value_weight_t(self, weights):
        heads, qk_dim, _pos_dim, v_dim, rank = self._dims(weights)
        view = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:]
        if not _contig_weight_cache_enabled():
            return view.transpose(1, 2)
        cache = self._kv_up_t_cache
        if (cache is not None and cache[0] is weights.kv_up
                and cache[1:5] == (heads, qk_dim, v_dim, rank)):
            return cache[5]
        out = view.transpose(1, 2).contiguous()
        self._kv_up_t_cache = (weights.kv_up, heads, qk_dim, v_dim, rank, out)
        return out

    @staticmethod
    def _dims(weights):
        pos_dim = weights.q_pos_norm.shape[0]
        qk_dim = weights.q_content_norm.shape[0]
        total = qk_dim + pos_dim
        heads = weights.q_up.shape[0] // total
        rank = weights.kv_norm.shape[0]
        v_dim = weights.kv_up.shape[0] // heads - qk_dim
        return heads, qk_dim, pos_dim, v_dim, rank

    def supports_compact(self, dtype, config) -> bool:
        return dtype == torch.bfloat16 and config is not None

    def prepare_compact_plan(self, metadata, page_size, history, lengths):
        return None

    def _project_q_pos(self, weights, q_pos_raw, positions, inv_freq, factor, cos_sin=None):
        q_pos = _pos_deinterleave(q_pos_raw, weights.q_pos_norm)
        return _rope(q_pos, positions, inv_freq, factor, cos_sin)

    def _project_k_pos(self, weights, k_pos_raw, positions, inv_freq, factor, cos_sin=None):
        k_pos = _pos_deinterleave(k_pos_raw, weights.k_pos_norm)
        return _rope(k_pos, positions, inv_freq, factor, cos_sin)

    def _project_compact_inputs(self, query, key, positions, inv_freq, factor, weights, key_weight=None):
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        n = len(query)
        dtype = query.dtype
        q_gain = weights.q_norm_gain if weights.q_norm_gain is not None else weights.q_norm + 1.0
        kv_gain = weights.kv_norm_gain if weights.kv_norm_gain is not None else weights.kv_norm + 1.0

        q_down = _norm(F.linear(query, weights.q_down), q_gain, zero_centered=False)
        qup = F.linear(q_down, weights.q_up).reshape(n, heads, qk_dim + pos_dim)
        q_content = _norm(qup[:, :, :qk_dim], weights.q_content_norm, zero_centered=False)
        q_pos_raw = qup[:, :, qk_dim:]

        kv_down = F.linear(key, weights.kv_down)
        latent_in = kv_down[:, :rank]
        k_pos_raw = kv_down[:, rank:rank + pos_dim]
        latent = _norm(latent_in, kv_gain, zero_centered=False)

        # q-pos and k-pos ropes share positions/inv_freq/factor: one cos/sin and
        # one batched rope over a concatenated head axis (per-element identical)
        cos_sin = _rope_cos_sin(positions, inv_freq, query.device)
        pos_normed = torch.cat((_pos_deinterleave(q_pos_raw, weights.q_pos_norm),
                                _pos_deinterleave(k_pos_raw, weights.k_pos_norm).unsqueeze(1)), dim=1)
        pos_roped = _rope(pos_normed, positions, inv_freq, factor, cos_sin)
        q_pos_rope = pos_roped[:, :heads]
        k_pos_rope = pos_roped[:, heads]
        query_out = torch.cat((q_content, q_pos_rope), dim=-1).contiguous()

        if key_weight is None:
            key_weight = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
        key_weight = key_weight.view(heads * qk_dim, rank)
        key_raw = F.linear(latent, key_weight).reshape(n, heads, qk_dim)
        scale = self._content_scale(key_raw)
        record = torch.cat((latent, k_pos_rope), dim=-1).contiguous()
        return query_out, record, scale

    @staticmethod
    def _content_scale(key_raw: torch.Tensor) -> torch.Tensor:
        """scale = rsqrt(mean(key_raw^2, -1) + eps).squeeze(-1); the fused rstd
        output of npu_rms_norm is gamma-independent and bit-exact for the
        narrow (<=256) content rows."""
        kf = key_raw.float()
        gain = _ones(kf.shape[-1], kf.device)
        if _rms_fused_ok(kf, gain):
            return torch_npu.npu_rms_norm(kf, gain, _EPS)[1].squeeze(-1)
        return torch.rsqrt(kf.square().mean(-1, keepdim=True) + _EPS).squeeze(-1)

    def _project_expanded(self, query, key, positions, inv_freq, factor, weights):
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        n = len(query)
        dtype = query.dtype
        q_gain = weights.q_norm_gain if weights.q_norm_gain is not None else weights.q_norm + 1.0
        kv_gain = weights.kv_norm_gain if weights.kv_norm_gain is not None else weights.kv_norm + 1.0

        q_down = _norm(F.linear(query, weights.q_down), q_gain, zero_centered=False)
        qup = F.linear(q_down, weights.q_up).reshape(n, heads, qk_dim + pos_dim)
        q_content = _norm(qup[:, :, :qk_dim], weights.q_content_norm, zero_centered=False)
        cos_sin = _rope_cos_sin(positions, inv_freq, query.device)
        q_pos_rope = self._project_q_pos(weights, qup[:, :, qk_dim:], positions, inv_freq, factor, cos_sin)
        query_out = torch.cat((q_content, q_pos_rope), dim=-1).contiguous()

        kv_down = F.linear(key, weights.kv_down)
        latent = _norm(kv_down[:, :rank], kv_gain, zero_centered=False)
        k_pos_rope = self._project_k_pos(weights, kv_down[:, rank:rank + pos_dim], positions, inv_freq, factor,
                                         cos_sin)
        kvup = F.linear(latent, weights.kv_up).reshape(n, heads, qk_dim + v_dim)
        k_content = _norm(kvup[:, :, :qk_dim], weights.k_content_norm, zero_centered=False)
        key_out = torch.cat((k_content, k_pos_rope[:, None, :].expand(n, heads, pos_dim)), dim=-1).contiguous()
        value_out = kvup[:, :, qk_dim:].contiguous()
        return query_out, key_out, value_out

    def forward(self, query, key, positions, inv_freq, factor, weights):
        return self._project_expanded(query, key, positions, inv_freq, factor, weights)

    def project_output(self, hidden, weight, *, decoding: bool = False):
        return F.linear(hidden, weight)

    @staticmethod
    def _write_pages_batched(record_all, scale_new, blocks, positions, page_size, history_lengths,
                             query_lengths, pages_flat, scales_flat, device, capturing):
        """Small-op round: one batched page/scale write for decode-shaped
        batches.

        The per-request write loop costs ~7 dispatches per request per layer
        per step (arange/div/index/mod/mul-add + 2 index_copy_); at b16 decode
        that is >100 tiny kernels per layer per step. When every request
        appends exactly one token and every row is live (the decode shape,
        including graph buckets), the flat slots of ALL rows are the batched
        ``blocks[r, pos // page_size] * page_size + pos % page_size`` table
        (the same per-request math, one gather) and the writes become two
        index_copy_ calls. Pure data movement to the same slots with the same
        values, so torch.equal vs the loop (verified op-level, eager +
        capture).

        Returns True when the batched write was performed; False falls back to
        the original per-request loop (prefill/append batches, padding rows,
        eager negative histories, missing flat tables). No host sync, no
        allocation on the device-tensor path — capture-safe."""
        n = record_all.shape[0]
        rows = len(history_lengths)
        if (pages_flat is None or scales_flat is None or rows == 0 or n != rows
                or len(query_lengths) != rows or any(count != 1 for count in query_lengths)
                or blocks.dim() != 2 or len(blocks) < n):
            return False
        if capturing:
            # Graph replay/capture: the fill-refreshed device `positions` is
            # the only valid source of absolute write positions (M2_G8a); the
            # per-request slices positions[row:row + 1] concatenated are
            # exactly positions[:n].
            if len(positions) < n:
                return False
            positions_abs = positions[:n].to(torch.long)
        else:
            # Eager keeps the original arange(history, history + count)
            # semantics; for count == 1 per request those aranges are exactly
            # the history values. Negative histories keep the original loop
            # (their wrapped block indexing is not reproduced here).
            if min(history_lengths) < 0:
                return False
            positions_abs = torch.tensor(list(history_lengths), device=device, dtype=torch.long)
        flat_idx = _batched_flat_record_index(blocks[:n], positions_abs.unsqueeze(1), page_size).view(-1)
        pages_flat.index_copy_(0, flat_idx, record_all)
        scales_flat.index_copy_(0, flat_idx, scale_new)
        return True

    def forward_compact_projection(self, query, key, positions, inv_freq, factor, weights,
                                   content_key_weight=None):
        """Graph-capturable pure-projection half of ``forward_compact`` (W2
        projection downshift, NCP_PREFILL_MLA_SPLIT).

        Everything here is a fixed chain of npu_rms_norm / npu_rotary_mul /
        F.linear / torch.cat on live rows — no host sync, no allocation
        whose address must survive replay, no dependence on page tables or
        cache state. The three results (query_out [n, heads, qk+pos],
        record [n, rank+pos], scale [n, heads]) are exactly the tensors the
        eager half consumes, so ``forward_compact`` below is this call
        followed by ``forward_compact_page_attend`` — the same op sequence,
        hence bit-identical by construction."""
        return self._project_compact_inputs(query, key, positions, inv_freq, factor, weights,
                                            content_key_weight)

    def forward_compact_page_attend(self, q_all, record_all, scale_new, positions, pages, scales,
                                    metadata, history_lengths, query_lengths, weights,
                                    content_key_weight):
        """Eager half of ``forward_compact`` (W2 projection downshift): the
        page/scale write plus the attention core, exactly the tail of the
        original monolithic ``forward_compact``. ``positions`` must be the
        live per-step positions (metadata.positions); under piecewise replay
        the caller resolves them fresh per step. dtype/device derive from
        ``q_all`` so the split stays correct when q_all crosses the graph ->
        eager bridge as a padded weak NPU view."""
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        dtype = q_all.dtype
        device = q_all.device
        total_dim = qk_dim + pos_dim

        page_size = pages.shape[1]
        blocks = metadata.block_offsets.to(device=device)
        if pages.is_contiguous() and scales.is_contiguous():
            pages_flat = pages.view(-1, pages.shape[-1])
            scales_flat = scales.view(-1, scales.shape[-1])
        else:
            pages_flat = scales_flat = None
        capturing = stream_capturing(q_all)
        decode_like = (len(q_all) > 0 and len(query_lengths) > 0
                       and len(history_lengths) == len(query_lengths)
                       and all(count == 1 for count in query_lengths))
        if capturing and decode_like:
            # A captured graph must cover every capacity row: later replays
            # can have more live rows than the capture warmup (B=3 -> cap=4)
            # or fewer (padded replay). Write each row from the device-side
            # fill-refreshed positions and mask padded rows (kv_seqlens == 0)
            # with their existing values so a replay never touches block 0
            # slot 0.
            if metadata.kv_seqlens is None:
                raise ValueError('Graph compact decode requires device kv_seqlens for masked cache writes.')
            live_mask = metadata.kv_seqlens > 0
            page_cols = torch.div(positions, page_size, rounding_mode='floor')
            page_ids = blocks.gather(1, page_cols.unsqueeze(1)).long()
            in_page = (positions % page_size).unsqueeze(1)
            flat_idx = (page_ids * page_size + in_page).view(-1)
            if pages_flat is not None:
                old_rec = pages_flat.index_select(0, flat_idx)
                new_rec = torch.where(live_mask.unsqueeze(1), record_all, old_rec)
                pages_flat.index_copy_(0, flat_idx, new_rec.to(pages_flat.dtype))
                old_sc = scales_flat.index_select(0, flat_idx)
                new_sc = torch.where(live_mask.unsqueeze(1), scale_new, old_sc)
                scales_flat.index_copy_(0, flat_idx, new_sc.to(scales_flat.dtype))
            else:
                bcols = torch.div(flat_idx, page_size, rounding_mode='floor')
                icols = flat_idx % page_size
                old_rec = pages[bcols, icols, 0]
                new_rec = torch.where(live_mask.unsqueeze(1), record_all, old_rec)
                pages[bcols, icols, 0] = new_rec
                old_sc = scales[bcols, icols]
                new_sc = torch.where(live_mask.unsqueeze(1), scale_new, old_sc)
                scales[bcols, icols] = new_sc
        elif (_batch_page_write_admitted(capturing)
                and self._write_pages_batched(record_all, scale_new, blocks, positions, page_size,
                                              history_lengths, query_lengths, pages_flat, scales_flat,
                                              device, capturing)):
            row_cursor = 0  # all live rows already written in one batched scatter
        else:
            row_cursor = 0
            for request, (history, count) in enumerate(zip(history_lengths, query_lengths)):
                if count <= 0:
                    continue
                if capturing:
                    # Graph replay: history_lengths/query_lengths are baked at
                    # capture time, but the fill kernel refreshes `positions`
                    # every step, so it is the only valid source of the absolute
                    # write positions (M2_G8a).
                    positions_abs = positions[row_cursor:row_cursor + count]
                else:
                    positions_abs = torch.arange(history, history + count, device=device,
                                                 dtype=torch.long)
                page_cols = torch.div(positions_abs, page_size, rounding_mode='floor')
                page_ids = blocks[request, page_cols].long()
                in_page = positions_abs % page_size
                if pages_flat is not None:
                    flat_idx = page_ids * page_size + in_page
                    pages_flat.index_copy_(0, flat_idx, record_all[row_cursor:row_cursor + count])
                    scales_flat.index_copy_(0, flat_idx, scale_new[row_cursor:row_cursor + count])
                else:
                    rows = torch.arange(row_cursor, row_cursor + count, device=device)
                    pages[page_ids, in_page, 0] = record_all.index_select(0, rows)
                    scales[page_ids, in_page] = scale_new.index_select(0, rows)
                row_cursor += count

        decode_all = decode_like and (sum(query_lengths) == len(q_all) or capturing)
        if decode_all:
            if (capturing and dynamic_window_decode_available(
                    rank, pos_dim, device_type=q_all.device.type, dtype=q_all.dtype)):
                # Dynamic-window decode graph: once the graph gate admits
                # arbitrary sequence lengths, capture MUST use the dynamic
                # kernel; silently falling back to the static read-window path
                # would bake a 2048-lane limit into a graph expected to replay
                # longer contexts.
                if (pages_flat is None or scales_flat is None
                        or metadata.kv_seqlens is None
                        or metadata.kv_seqlens.dtype != torch.int32
                        or metadata.kv_seqlens.shape[0] != len(q_all)
                        or blocks.shape[0] != len(q_all)):
                    raise ValueError('Dynamic-window decode graph capture requires contiguous compact '
                                     'pages/scales and capacity-sized kv_seqlens/block_offsets.')
                num_splits = max(1, int(_envs.ncp_mla_dyn_splits))
                block_n = max(1, int(_envs.ncp_mla_dyn_block_n))
                return _dynamic_decode_fn(
                    q_all, weights.k_content_norm, content_key_weight,
                    self._value_weight_t(weights), blocks, pages_flat, scales_flat,
                    metadata.kv_seqlens, total_dim ** -0.5, rank, qk_dim, v_dim,
                    heads, dtype, page_size=page_size, num_splits=num_splits,
                    block_n=block_n)
            if _idx_fuse_enabled():
                # decode_b16_index_gather_fuse phaseA: per-step window table
                # built from the live block table (no cross-step state),
                # shared by all layers of this step; replaces the E3a cache
                # entirely. At capture the E3a warm cache (need + headroom)
                # is always narrower than the read window, so the batched
                # Triton decode never ran under capture and the per-row
                # advanced-indexing fallback was captured instead; this table
                # is exactly window-wide, which lets the batched Triton path
                # run under capture and gives the fallback flat gathers.
                idx_rows = len(metadata.kv_seqlens) if (capturing and metadata.kv_seqlens is not None) else len(history_lengths)
                idx = _step_window_record_index(blocks, page_size, idx_rows,
                                                min(graph_read_window(), blocks.shape[1] * page_size),
                                                metadata, capturing)
            else:
                # E3a: extend the cross-step record-index cache once per step
                # (first layer of this metadata); later layers reuse the buffer.
                min_window = min(graph_read_window(), blocks.shape[1] * page_size) if capturing else 0
                idx = _decode_idx_state(blocks, positions, page_size, history_lengths, metadata,
                                        capturing, min_window)
            if (_HAS_TRITON_MLA and _triton_mla_enabled() and q_all.device.type == 'npu'
                    and pages_flat is not None
                    and scales_flat is not None and rank % 128 == 0 and pos_dim % 64 == 0
                    and max(history_lengths) + 1 <= blocks.shape[1] * page_size):
                out = self._attend_compact_decode_triton(
                    q_all, blocks, pages, scales, history_lengths, weights, content_key_weight,
                    heads, qk_dim, v_dim, rank, dtype, device, total_dim, page_size,
                    capturing=capturing, kv_seqlens=metadata.kv_seqlens, idx=idx,
                    pages_flat=pages_flat, scales_flat=scales_flat)
                if out is not None:
                    return out
            return self._attend_compact_decode(q_all, blocks, pages, scales, history_lengths, query_lengths,
                                               weights, content_key_weight, heads, qk_dim, v_dim, rank, dtype,
                                               device, total_dim, page_size,
                                               capturing=capturing, kv_seqlens=metadata.kv_seqlens,
                                               idx=idx, pages_flat=pages_flat, scales_flat=scales_flat)

        output = q_all.new_zeros((len(q_all), heads, v_dim))
        value_weight = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:]
        key_weight = content_key_weight
        gain = weights.k_content_norm
        scale_factor = total_dim ** -0.5
        row_cursor = 0
        use_vect = (not capturing) and _prefill_vect_enabled()
        for request, (history, count) in enumerate(zip(history_lengths, query_lengths)):
            if count <= 0:
                continue
            if use_vect and history >= 0:
                output[row_cursor:row_cursor + count] = self._attend_compact_prefill_vectorized(
                    q_all[row_cursor:row_cursor + count], request, history, count, blocks, pages, scales,
                    pages_flat, scales_flat, page_size, gain, key_weight, value_weight, rank, qk_dim,
                    dtype, device, scale_factor)
                row_cursor += count
                continue
            for token in range(count):
                row = row_cursor + token
                total = history + token + 1
                if total <= 0:
                    continue
                pos_idx = torch.arange(total, device=device, dtype=torch.long)
                page_cols = torch.div(pos_idx, page_size, rounding_mode='floor')
                page_ids = blocks[request, page_cols].long()
                in_page = pos_idx % page_size
                rec = pages[page_ids, in_page, 0].float()
                sc = scales[page_ids, in_page].float()
                q_row = q_all[row]
                q_content = q_row[:, :qk_dim]
                q_pos = q_row[:, qk_dim:]
                q_scaled = q_content * gain.unsqueeze(0)
                absorbed = torch.matmul(q_scaled.unsqueeze(1), key_weight).squeeze(1)
                qa = torch.cat((absorbed, q_pos), dim=-1).float()
                scores = (qa[:, :rank] @ rec[:, :rank].transpose(0, 1)) * sc.transpose(0, 1)
                scores = scores + qa[:, rank:] @ rec[:, rank:].transpose(0, 1)
                probs = torch.softmax(scores * scale_factor, dim=-1)
                latent = (probs @ rec[:, :rank]).to(dtype)
                out_h = torch.matmul(latent.unsqueeze(1), _vw_t(value_weight)).squeeze(1)
                output[row] = out_h.to(dtype)
            row_cursor += count
        return output

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        """Monolithic compact path, composed of the two W2 halves. Same op
        sequence as the original single body (projection, then page write +
        attention core), so the default path stays bit-identical; the split
        forms exist so the piecewise runtime can capture the projection half
        and keep only the page write + attention core eager."""
        q_all, record_all, scale_new = self.forward_compact_projection(
            query, key, positions, inv_freq, factor, weights, content_key_weight)
        return self.forward_compact_page_attend(q_all, record_all, scale_new, positions, pages,
                                                scales, metadata, history_lengths, query_lengths,
                                                weights, content_key_weight)

    def _attend_compact_prefill_vectorized(self, q_req, request, history, count, blocks, pages, scales,
                                           pages_flat, scales_flat, page_size, gain, key_weight,
                                           value_weight, rank, qk_dim, dtype, device, scale_factor):
        """E2c: batched token x head MLA prefill attention for one append request.

        Replaces the per-token Python loop of the append branch (~15 dispatches
        per token per layer) with chunked batched matmuls. Token ``t`` attends
        to positions ``[0, history + t]``; a chunk of BT tokens is gathered as
        one padded ``[bt, w]`` window (``w = history + chunk_end``), where
        invalid lanes read slot 0 but get -inf scores, so their softmax weight
        is exactly 0 and the gathered (finite bf16) rows contribute exactly 0.
        ``max_total``, the window and the valid mask all derive from host-side
        ``history``/``count`` only — no host sync, no device-dependent shapes.
        The KV window is gathered once per request (``E2c-hoist``) and each
        chunk reads broadcast views of it; the per-chunk ``_PREFILL_VECT_CELLS``
        cap now only bounds the transient scores footprint.

        Non-bit-exact by declaration vs the per-token loop (batched fp32
        reduction order + padded softmax): target bf16 out max_rel <= 1e-2 and
        softmax max_abs <= 1e-3 against an fp64 oracle. Decode paths and graph
        capture are never routed here (caller gates on ``use_vect``)."""
        heads = q_req.shape[1]
        v_dim = value_weight.shape[1]
        max_total = history + count
        pos = torch.arange(max_total, device=device, dtype=torch.long)
        page_cols = torch.div(pos, page_size, rounding_mode='floor')
        page_ids_row = blocks[request, page_cols].long()
        flat_base = page_ids_row * page_size + pos % page_size  # [max_total]
        tok_last = history + torch.arange(count, device=device, dtype=torch.long)

        q_scaled = q_req[:, :, :qk_dim] * gain
        # [heads, count, qk] @ [heads, qk, rank] -> transpose back: per-head
        # content absorption batched over all tokens (NPU matmul does not
        # broadcast [count, heads, qk] against [heads, qk, rank] reliably).
        absorbed = torch.matmul(q_scaled.transpose(0, 1), key_weight).transpose(0, 1)
        qa = torch.cat((absorbed, q_req[:, :, qk_dim:]), dim=-1).float()  # [count, heads, qk_dim + pos_dim]
        qa_lat = qa[..., :rank]
        qa_pos = qa[..., rank:]

        value_weight_t = _vw_t(value_weight)
        # E2c-hoist: gather each request's KV window ONCE per request instead
        # of re-gathering the (growing) [bt, w] window inside every chunk.
        # Previously each chunk duplicated the gather bt times
        # (sum over chunks ~ O(count * (history + count/2) * bt) HBM traffic;
        # with the _PREFILL_VECT_CELLS cap shrinking bt for long histories the
        # re-gather dominated the step). Every slot referenced by flat_base is
        # a valid, finite bf16 record/scale (positions < history were written
        # by earlier steps, positions >= history were written by the
        # index_copy_ block above), so chunk-level invalid lanes can read the
        # already-correct row instead of slot 0: they are still -inf masked
        # before softmax, so their softmax weight is exactly 0 — identical
        # output. The gather is now O(history + count) rows once, and each
        # chunk reads broadcast views of the hoisted buffers.
        if pages_flat is not None:
            rec_full = pages_flat[flat_base]  # [max_total, rank + pos_dim]
            sc_full = scales_flat[flat_base]  # [max_total, heads]
        else:
            bcols = torch.div(flat_base, page_size, rounding_mode='floor')
            icols = flat_base % page_size
            rec_full = pages[bcols, icols, 0]  # [max_total, rank + pos_dim]
            sc_full = scales[bcols, icols]  # [max_total, heads]
        rec_lat_full = rec_full[..., :rank].float()  # [max_total, rank]
        rec_pos_full = rec_full[..., rank:].float()  # [max_total, pos_dim]
        sc_full_t = sc_full.float().transpose(0, 1)  # [heads, max_total]

        hostcut = _attendprep_hostcut_level()
        if hostcut:
            # prefill_b1_attendprep_hostcut (NCP_ATTENDPREP_HOSTCUT, default
            # 0): (1) the [count, max_total] validity mask is built ONCE with
            # a single compare kernel; each tile reads the row/col slice view
            # (values identical to the per-tile ``~valid_c`` — the per-tile
            # invert kernel disappears). (2, level 1 ONLY) masking is applied
            # as an additive -inf bias prebuilt once — bit-exact for finite
            # scores, but REJECTED by paired bench (b1 prefill +11.55%:
            # history=0 broadcast add moves more device bytes than
            # masked_fill clone+fill). (3) the per-tile latent bf16 cast is
            # deferred: tiles accumulate fp32 ``probs @ rec_lat`` into
            # ``value_in``, ONE cast after the loop, and the value matmul
            # runs once over all tokens — per-element fp32->bf16 rounding of
            # latent is unchanged; the fused bmm contracts over ``rank``
            # exactly like the per-tile bmm (bit-exactness is op-level-UT
            # gated on NPU).
            invalid_full = pos[:max_total].unsqueeze(0) > tok_last.unsqueeze(1)  # [count, max_total] bool
            if hostcut == 1:
                bias_full = torch.zeros((count, max_total), dtype=torch.float32, device=device)
                bias_full[invalid_full] = float('-inf')
            value_in = q_req.new_empty((count, heads, rank), dtype=torch.float32)
        else:
            out = q_req.new_empty((count, heads, v_dim))
        t0 = 0
        while t0 < count:
            bt = min(_PREFILL_VECT_CHUNK, count - t0)
            w = history + t0 + bt
            if bt * w > _PREFILL_VECT_CELLS:
                bt = max(1, _PREFILL_VECT_CELLS // w)
            t1 = t0 + bt
            w = history + t1
            # Broadcast views of the hoisted per-request window: [1, w, ...]
            # against [bt, heads, ...] operands (broadcast batched matmul).
            rec_lat = rec_lat_full[:w].unsqueeze(0)  # [1, w, rank]
            rec_pos = rec_pos_full[:w].unsqueeze(0)  # [1, w, pos_dim]
            sc_t = sc_full_t[:, :w].unsqueeze(0)  # [1, heads, w]
            valid_c = pos[:w].unsqueeze(0) <= tok_last[t0:t1].unsqueeze(1)  # [bt, w]
            # Zero masked lanes before the matmuls so uninitialised NaN/Inf
            # cache rows cannot turn 0 * value into NaN through softmax
            # (anti-causal future-slot isolation).
            rec_lat = torch.where(valid_c.unsqueeze(-1), rec_lat, torch.zeros_like(rec_lat))
            rec_pos = torch.where(valid_c.unsqueeze(-1), rec_pos, torch.zeros_like(rec_pos))
            sc_t = torch.where(valid_c.unsqueeze(1), sc_t, torch.zeros_like(sc_t))
            scores = torch.matmul(qa_lat[t0:t1], rec_lat.transpose(1, 2)) * sc_t
            scores = scores + torch.matmul(qa_pos[t0:t1], rec_pos.transpose(1, 2))
            scores = scores * scale_factor
            if hostcut:
                if hostcut == 1:
                    scores = scores + bias_full[t0:t1, :w].unsqueeze(1)
                else:
                    scores = scores.masked_fill(invalid_full[t0:t1, :w].unsqueeze(1), float('-inf'))
            else:
                scores = scores.masked_fill(~valid_c.unsqueeze(1), float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            # Ensure exactly-zero weights on masked lanes even if a stale row
            # carried non-finite values through the score tensor.
            probs = torch.where(valid_c.unsqueeze(1), probs, torch.zeros_like(probs))
            if hostcut:
                value_in[t0:t1] = torch.matmul(probs, rec_lat)
            else:
                latent = torch.matmul(probs, rec_lat).to(dtype)  # [bt, heads, rank]
                out[t0:t1] = torch.matmul(latent.unsqueeze(2), value_weight_t).squeeze(2)
            t0 = t1
        if hostcut:
            latent_all = value_in.to(dtype)  # [count, heads, rank], one cast
            out = torch.matmul(latent_all.unsqueeze(2), value_weight_t).squeeze(2)
        return out

    def _attend_compact_decode_triton(self, q_all, blocks, pages, scales, history_lengths, weights,
                                      content_key_weight, heads, qk_dim, v_dim, rank, dtype,
                                      device, total_dim, page_size, *, capturing=False,
                                      kv_seqlens=None, idx=None, pages_flat=None, scales_flat=None):
        """Round2 Triton: batched paged compact-MLA decode attention.

        Replaces the per-row loop (~10 dispatches per row per layer per step)
        with: one absorbed bmm (all rows x heads), one Triton "scores" kernel
        gathering the paged records through the flat slot table, one torch
        softmax over the whole masked window, one Triton "latent" kernel and
        one value bmm — the same math as ``_attend_compact_decode`` /
        ``_attend_compact_decode_graph`` (per-position FP32 key scale on the
        latent dot, whole-window fp32 softmax, bf16 value bmm) with a
        different fp32 reduction order (non-bit-exact, fp64-oracle gated like
        E2c: op-level triton-vs-eager max_abs <= 1.2e-4 at bf16 out, and
        triton error vs fp64 oracle <= eager error on all tested shapes).

        Graph safety: window is the static ``graph_read_window()`` per bucket
        during capture (lanes past the fill-refreshed ``kv_seqlens`` masked
        exactly like ``_attend_compact_decode_graph``), and every input is a
        fixed device tensor — no host sync, no data-dependent shapes, so the
        same captured kernels replay every step. Returns None to fall back to
        the original paths whenever a precondition is not met (this includes
        capture without a wide-enough record-index cache)."""
        if kv_seqlens is None:
            return None
        # During capture kv_seqlens is the padded graph capacity while
        # history_lengths stays the live-row tuple; use the padded capacity so
        # non-full buckets (B < cap) actually enter the batched Triton MLA path.
        rows = len(kv_seqlens) if capturing else len(history_lengths)
        if not capturing and len(kv_seqlens) != rows:
            return None
        cap = blocks.shape[1] * page_size
        if capturing:
            window = min(graph_read_window(), cap)
            if idx is None or idx.shape[1] < window:
                return None
        else:
            window = min(max(history_lengths) + 1, cap)
            if window <= 0:
                return None
            if idx is None or idx.shape[1] < window:
                idx = _cold_record_index(blocks, page_size, rows, window, device)
        idx = idx[:, :window]
        tokend = (kv_seqlens if kv_seqlens.dtype == torch.int32 else kv_seqlens.to(torch.int32)) - 1
        if _HAS_FUSED_A and _fused_a_enabled():
            # Phase-A fused decode softmax kernel: one online-softmax Triton
            # kernel replaces scores kernel + torch softmax + latent kernel
            # (no [rows, heads, window] fp32 scores materialization, no
            # second record gather). Same pre-op bf16 quantization contract
            # and same PV bmm; non-causal decode only.
            gain = weights.k_content_norm
            value_weight_t = self._value_weight_t(weights)
            out = _fused_decode_fn(
                q_all, gain, content_key_weight, value_weight_t, idx.contiguous(), pages_flat,
                scales_flat, tokend, window, total_dim ** -0.5, rank, qk_dim, v_dim, heads, dtype)
            live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
            return torch.where(live, out, torch.zeros_like(out))
        gain = weights.k_content_norm
        value_weight_t = self._value_weight_t(weights)
        _hi_v = _headinner_enabled() if _HAS_HEADINNER else 0
        if _hi_v:
            # E3b head-inner decode attention: record tile loaded/converted
            # once per (row, window-block), all heads inside; same pre-op bf16
            # quantization contract, same torch whole-window fp32 softmax and
            # same PV bmm as the round2 path. Non-causal decode only.
            out = _headinner_fn(
                q_all, gain, content_key_weight, value_weight_t, idx.contiguous(), pages_flat,
                scales_flat, tokend, window, total_dim ** -0.5, rank, qk_dim, v_dim, heads, dtype,
                variant=_hi_v)
            live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
            return torch.where(live, out, torch.zeros_like(out))
        if _HAS_SK_A and _sk_a_enabled():
            # Phase A-SK split-K two-phase fused decode softmax: per-block
            # partial (m, l, acc) kernel at scores-kernel parallelism + one
            # online-merge kernel (no fp32 scores round-trip, no second
            # record gather, no serial window loop). Same pre-op bf16
            # quantization contract and same PV bmm; non-causal decode only.
            out = _sk_decode_fn(
                q_all, gain, content_key_weight, value_weight_t, idx.contiguous(), pages_flat,
                scales_flat, tokend, window, total_dim ** -0.5, rank, qk_dim, v_dim, heads, dtype)
            live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
            return torch.where(live, out, torch.zeros_like(out))
        out = batched_mla_attention(
            q_all, gain, content_key_weight, value_weight_t, idx.contiguous(), pages_flat,
            scales_flat, tokend, window, total_dim ** -0.5, rank, qk_dim, v_dim, heads, dtype)
        # Padding rows (kv_seqlens == 0) must stay exactly zero like the eager
        # total <= 0 branch (masked softmax alone would return uniform weights).
        live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
        return torch.where(live, out, torch.zeros_like(out))

    def _attend_compact_decode(self, q_all, blocks, pages, scales, history_lengths, query_lengths, weights,
                               content_key_weight, heads, qk_dim, v_dim, rank, dtype, device, total_dim,
                               page_size, *, capturing=False, kv_seqlens=None, idx=None, pages_flat=None,
                               scales_flat=None):
        """Decode fast path: every request attends with count == 1. Per-request
        ops keep the original sequence exactly (bit-exact); only loop-invariant
        views are hoisted and output rows are stacked once instead of being
        copied into a zeros buffer row-by-row.

        With ``idx`` (E3a cross-step record-index cache) the per-row position
        -> slot mapping (arange/div/index/mod, ~5 dispatches per row per
        layer per step) is replaced by a view of the cached flat indices and
        one flat gather; the gathered slots are exactly the ones the
        per-step rebuild touches, in the same order, so values and all
        downstream math are unchanged (torch.equal vs the reference path).
        ``idx is None`` keeps the original per-step rebuild verbatim.

        Inside graph capture the eager per-request window ``arange(history + 1)``
        would bake the capture-time history into the graph (M2_G7 root cause),
        so capture dispatches to the static-window masked read path instead
        (M2_G8b); replay runs the captured graph and never executes Python."""
        if capturing and kv_seqlens is not None:
            return self._attend_compact_decode_graph(q_all, blocks, pages, scales, kv_seqlens, weights,
                                                     content_key_weight, heads, qk_dim, v_dim, rank, dtype,
                                                     device, total_dim, page_size, idx=idx,
                                                     pages_flat=pages_flat, scales_flat=scales_flat)
        gain = weights.k_content_norm
        gain_row = gain.unsqueeze(0)
        value_weight_t = self._value_weight_t(weights)
        key_weight = content_key_weight
        scale_factor = total_dim ** -0.5
        rows = []
        row_cursor = 0
        for request, (history, count) in enumerate(zip(history_lengths, query_lengths)):
            row = row_cursor
            row_cursor += count
            total = history + 1
            if total <= 0:
                rows.append(torch.zeros((heads, v_dim), device=device, dtype=dtype))
                continue
            if idx is not None and idx.shape[1] >= total and pages_flat is not None:
                # E3a: cached flat indices for positions [0, total); same
                # slots, same order as the per-step rebuild below.
                idx_row = idx[request, :total]
                rec = pages_flat[idx_row].float()
                sc = scales_flat[idx_row].float()
            else:
                pos_idx = torch.arange(total, device=device, dtype=torch.long)
                page_cols = torch.div(pos_idx, page_size, rounding_mode='floor')
                page_ids = blocks[request, page_cols].long()
                in_page = pos_idx % page_size
                rec = pages[page_ids, in_page, 0].float()
                sc = scales[page_ids, in_page].float()
            q_row = q_all[row]
            q_content = q_row[:, :qk_dim]
            q_pos = q_row[:, qk_dim:]
            q_scaled = q_content * gain_row
            absorbed = torch.matmul(q_scaled.unsqueeze(1), key_weight).squeeze(1)
            qa = torch.cat((absorbed, q_pos), dim=-1).float()
            m1 = qa[:, :rank] @ rec[:, :rank].transpose(0, 1)
            m2 = qa[:, rank:] @ rec[:, rank:].transpose(0, 1)
            scores = torch.addcmul(m2, m1, sc.transpose(0, 1))
            probs = torch.softmax(scores * scale_factor, dim=-1)
            latent = (probs @ rec[:, :rank]).to(dtype)
            out_h = torch.matmul(latent.unsqueeze(1), value_weight_t).squeeze(1)
            rows.append(out_h.to(dtype))
        return torch.stack(rows, dim=0)

    def _attend_compact_decode_graph(self, q_all, blocks, pages, scales, kv_seqlens, weights,
                                     content_key_weight, heads, qk_dim, v_dim, rank, dtype, device,
                                     total_dim, page_size, *, idx=None, pages_flat=None, scales_flat=None):
        """Capture-branch decode read window (M2_G8b).

        The eager read window is ``arange(history + 1)`` from host history
        lengths, which a graph bakes at capture time (M2_G7). Here the graph
        gathers a fixed ``graph_read_window()`` positions per request and
        masks lanes past the fill-refreshed device ``kv_seqlens[row]``
        (= history + 1 for live rows, 0 for padding), so the same graph
        replays correctly for any history <= window; longer requests are
        kept out of graphs by the host guard in ``support_cuda_graph``.

        With ``idx`` (E3a) the per-row ``page_ids`` gather of the block table
        is replaced by a fixed view of the cross-step record-index cache
        (columns [0, window) filled at cold-build time, extended one column
        per replay step by the captured device-side scatter); the captured
        read is a single flat gather per row. Lanes past a row's kv_len read
        stale-but-in-bounds cache rows exactly as before and stay masked.

        Numerical contract: a single softmax over the whole masked window —
        identical semantics to the eager full-window softmax. Masked lanes
        get score -1e30 so their softmax weight underflows to exactly 0 in
        fp32 (stale gathered cache rows are finite bf16, so 0 * finite is
        exactly 0). Padding rows (kv_seqlens == 0) are zeroed explicitly to
        match the eager ``total <= 0`` branch — a plain masked softmax would
        return uniform weights and average stale cache rows. Residual fp32
        reduction-order drift vs eager is bounded by the graph-mode precision
        policy (free-run token alignment + margin analysis, not bit-exact)."""
        gain_row = weights.k_content_norm.unsqueeze(0)
        value_weight_t = self._value_weight_t(weights)
        key_weight = content_key_weight
        scale_factor = total_dim ** -0.5
        # The gathered columns must stay inside the captured page table;
        # narrower buckets clamp the window (serving guard uses the same cap).
        window = min(graph_read_window(), blocks.shape[1] * page_size)
        pos = torch.arange(window, device=device, dtype=torch.long)
        use_idx = idx is not None and idx.shape[1] >= window and pages_flat is not None
        if not use_idx:
            page_cols = torch.div(pos, page_size, rounding_mode='floor')
            in_page = pos % page_size
        rows = []
        for row in range(len(kv_seqlens)):
            kv_len = kv_seqlens[row]
            live = pos < kv_len
            if use_idx:
                idx_row = idx[row, :window]
                rec = pages_flat[idx_row].float()
                sc = scales_flat[idx_row].float()
            else:
                page_ids = blocks[row, page_cols].long()
                rec = pages[page_ids, in_page, 0].float()
                sc = scales[page_ids, in_page].float()
            # Masked lanes may point at uninitialised cache slots; zero them
            # before the matmuls so 0 * NaN cannot leak through softmax.
            rec = torch.where(live.unsqueeze(-1), rec, torch.zeros_like(rec))
            sc = torch.where(live.unsqueeze(-1), sc, torch.zeros_like(sc))
            q_row = q_all[row]
            q_content = q_row[:, :qk_dim]
            q_pos = q_row[:, qk_dim:]
            q_scaled = q_content * gain_row
            absorbed = torch.matmul(q_scaled.unsqueeze(1), key_weight).squeeze(1)
            qa = torch.cat((absorbed, q_pos), dim=-1).float()
            m1 = qa[:, :rank] @ rec[:, :rank].transpose(0, 1)
            m2 = qa[:, rank:] @ rec[:, rank:].transpose(0, 1)
            scores = torch.addcmul(m2, m1, sc.transpose(0, 1)) * scale_factor
            scores = scores.masked_fill(~live, -1e30)
            probs = torch.softmax(scores, dim=-1)
            latent = (probs @ rec[:, :rank]).to(dtype)
            out_h = torch.matmul(latent.unsqueeze(1), value_weight_t).squeeze(1)
            # Padding rows must stay exactly zero like the eager total <= 0
            # branch (masked softmax alone would return uniform weights).
            out_h = torch.where(kv_len > 0, out_h.to(dtype), torch.zeros_like(out_h, dtype=dtype))
            rows.append(out_h)
        return torch.stack(rows, dim=0)
