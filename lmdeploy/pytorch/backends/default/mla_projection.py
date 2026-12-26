# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP MLA projection and compact-KV attention.

The compact cache stores one BF16 record per token (``kv_lora_rank`` latent
+ ``qk_pos_emb_head_dim`` rotated position part) plus per-head FP32 key
``rstd``. ``forward_compact`` writes new records into the paged cache and
attends over each request's whole window with a single FP32 softmax.

Performance notes (numerics-preserving unless stated):
- ``npu_rms_norm`` fuses the norm chains for narrow rows (last dim <=
  ``_RMS_FUSED_MAX_DIM``); wider rows keep the manual FP32 chain because the
  fused kernel's mean reduction is not bit-identical to torch for them.
- q/k position RoPE is computed once per step for both clocks; record/scale
  cache writes use flat ``index_copy_`` (same values to the same slots as
  advanced indexing; positions are distinct per request).
- the append/prefill attention has a chunked batched token x head path
  (``_attend_compact_prefill_vectorized``, ``NCP_MLA_PREFILL_VECT``);
  non-bit-exact vs the per-token loop, bounded against an fp64 oracle and
  covered by the accuracy acceptance.
- decode record reads use a cross-step flat record-index cache
  (``_RecordIndexState``) replacing the per-step position -> slot rebuild;
  bit-exact vs the rebuild (identical slots in identical order). Inside
  graph capture the read window is the static ``graph_read_window()``
  masked by the fill-refreshed ``kv_seqlens``, and cache-record writes
  derive absolute positions from the fill-refreshed ``positions`` tensor
  (host history lengths are baked at capture time). Longer-than-window
  requests stay on the eager path via the ``support_cuda_graph`` host
  guard.
"""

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

_EPS = 1e-6

# aclnnRmsNorm's fp32 mean reduction matches torch bit-exactly for narrow rows
# (last dim <= 256 verified across shapes/seeds); wider rows show data-dependent
# ~3e-8 fp32 reduction differences, so the fused op is gated to narrow rows.
_RMS_FUSED_MAX_DIM = 256

_ONES_CACHE = {}


def _ones(dim, device):
    key = (device, dim)
    gain = _ONES_CACHE.get(key)
    if gain is None:
        gain = torch.ones(dim, device=device, dtype=torch.float32)
        _ONES_CACHE[key] = gain
    return gain


# ---------------------------------------------------------------------------
# Cross-step incremental record-index cache (decode read window).
# ---------------------------------------------------------------------------

# Slots are int64 flat indices into pages.view(-1, last_dim); headroom keeps
# warm extension allocation-free as histories grow (+1 token per step).
_IDX_HEADROOM = 256


def _idx_cache_disabled() -> bool:
    return _envs.ncp_idx_cache_disable


def _idx_cache_verify() -> bool:
    return _envs.ncp_idx_cache_verify


def _idx_cache_min_window() -> int:
    """Optional lower bound for the cold-built cache width (tokens).

    Set ``NCP_IDX_MIN_WINDOW`` >= the graph read window before capture to make the eager-built cache wide enough for the
    capture branch to adopt.
    """
    return max(0, _envs.ncp_idx_min_window)


class _RecordIndexState:
    """Cross-step flat record-index cache for the compact decode read window.

    ``idx[r, p]`` holds the flat slot of position ``p`` for decode row ``r``:
    ``blocks[r, p // page_size] * page_size + p % page_size`` — exactly the
    slots (in the same position order) the per-step ``pages[page_ids,
    in_page, 0]`` gather touches. Columns fill left-to-right as decode steps
    append one token per row, so a step only writes column ``positions[r]``
    (the new token's absolute position) and reads ``idx[r, :history + 1]``.

    Graph compatibility (NPUGraph/ACLGraph):
    - State lives in fixed device buffers created outside the captured
      region whenever a warmup step ran first (the normal flow). The
      per-step extension is a pure device-side in-place ``scatter_`` of one
      column per row from the fill-refreshed ``positions`` tensor and the
      live ``blocks`` table — no host sync, no ``.item()``, no boolean
      indexing — so the same captured kernels replay every step. At replay
      Python never runs; the captured scatter writes column
      ``positions[r]`` (absolute, fill-refreshed every step), which is the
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

    WARNING: this cache is **disabled by default** (``NCP_IDX_CACHE_DISABLE``
    defaults to True). The active-row assumption is violated by NCP's
    Predictor clock: the requests crossing a four-token pooling boundary can
    change between decode steps while their per-row concept-history totals
    still grow by exactly one (e.g. row 0 is request A at step 1 and request B
    at step 2). Reuse then mixes A's cached slots with B's page table. Keep
    this opt-in path off until request identity and page-table consistency
    can be validated without host sync (and before enabling for graph
    replay, where the captured scatter cannot re-validate rows either).
    """

    __slots__ = ('idx', 'last_totals', 'updated_meta', 'captured')

    def __init__(self, idx, last_totals, updated_meta, captured=False):
        self.idx = idx
        self.last_totals = last_totals
        self.updated_meta = updated_meta
        self.captured = captured


_IDX_STATE_REGISTRY: dict = {}


def _prefill_vect_enabled() -> bool:
    """Batched MLA prefill attention (append, non-decode_all branch).

    Default on after accuracy acceptance with near-tie margin review; ``NCP_MLA_PREFILL_VECT=0`` opts out. Decode paths
    (``_attend_compact_decode*``) and graph capture are never routed here.
    """
    return _envs.ncp_mla_prefill_vect


# Max [chunk_tokens, window] gathered cells per vectorized prefill chunk; caps
# the transient rec/sc gather footprint (cells * rec_dim * dtype_size) so
# long-history prefill stays within HBM budget (window shrinks the chunk).
_PREFILL_VECT_CELLS = 1 << 16
_PREFILL_VECT_CHUNK = 64


def _batched_flat_record_index(blocks, positions, page_size):
    """Flat = blocks[r, pos // ps] * ps + pos % ps for every row, device-side
    (integer math, exact).

    Returns a 2-D (rows, k) table.
    """
    pos = positions if positions.dim() == 2 else positions.unsqueeze(1)
    page_cols = torch.div(pos, page_size, rounding_mode='floor')
    in_page = pos % page_size
    page_ids = blocks.gather(1, page_cols)
    if page_ids.dtype != torch.long:
        page_ids = page_ids.to(torch.long)
    return page_ids * page_size + in_page


def _cold_record_index(blocks, page_size, rows, width, device):
    """Full (rows, width) flat-index table from the live block table; also the
    reference the verify mode compares warm columns against.

    All width columns are filled, so gathered indices are always in-bounds even for positions past a row's current
    kv_len (stale rows are masked out).
    """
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
    per step instead of ~5 per row per layer per step.
    """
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
    state = _RecordIndexState(idx, [history + 1 for history in history_lengths], metadata, capturing)
    slots.append(state)
    return idx


def _rms_fused_ok(xf: torch.Tensor, gain: torch.Tensor) -> bool:
    if not (_HAS_NPU and xf.is_npu):
        return False
    if xf.dim() < 1 or xf.shape[-1] > _RMS_FUSED_MAX_DIM or xf.shape[-1] != gain.shape[-1]:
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
    """Cos/sin over the duplicated angle vector; identical to computing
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
    rotated = torch.cat((-vf[..., width // 2:], vf[..., : width // 2]), dim=-1)
    while cos.dim() < vf.dim():
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out = torch.addcmul(vf * cos, rotated, sin) * factor
    return out.to(values.dtype)


class DefaultMLAProjectionImpl(MLAProjectionImpl):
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
        """Scale = rsqrt(mean(key_raw^2, -1) + eps).squeeze(-1); the fused rstd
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

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        dtype = query.dtype
        device = query.device
        total_dim = qk_dim + pos_dim
        q_all, record_all, scale_new = self._project_compact_inputs(
            query, key, positions, inv_freq, factor, weights, content_key_weight)

        page_size = pages.shape[1]
        blocks = metadata.block_offsets.to(device=device)
        if pages.is_contiguous() and scales.is_contiguous():
            pages_flat = pages.view(-1, pages.shape[-1])
            scales_flat = scales.view(-1, scales.shape[-1])
        else:
            pages_flat = scales_flat = None
        capturing = stream_capturing(query)
        decode_like = (len(query) > 0 and len(query_lengths) > 0
                       and all(count == 1 for count in query_lengths))
        decode_all = decode_like and (sum(query_lengths) == len(query) or capturing)
        row_cursor = 0
        if capturing and decode_like:
            # A captured graph must cover every capacity row: later replays
            # can have more live rows than the capture warmup (B=3 -> cap=4)
            # or fewer (padded replay).  Write each row from the device-side
            # fill-refreshed positions and mask padded rows (kv_seqlens == 0)
            # with their existing values so a replay never touches block 0
            # slot 0.
            if metadata.kv_seqlens is None:
                raise ValueError('Graph compact decode requires device kv_seqlens for masked cache writes.')
            # One vectorised masked write over every capacity row (no 0-dim
            # indexing: scalar advanced indexing host-syncs and cannot be
            # captured). Padding rows (kv_seqlens == 0) rewrite their own
            # previous bytes, so a replay never touches block 0 slot 0.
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
        else:
            for request, (history, count) in enumerate(zip(history_lengths, query_lengths)):
                if count <= 0:
                    continue
                if capturing:
                    # Graph replay: history_lengths/query_lengths are baked at
                    # capture time, but the fill kernel refreshes `positions`
                    # every step, so it is the only valid source of the absolute
                    # write positions.
                    positions_abs = positions[row_cursor:row_cursor + count]
                else:
                    positions_abs = torch.arange(history, history + count, device=device, dtype=torch.long)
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
        if decode_all:
            # Extend the cross-step record-index cache once per step (first
            # layer of this metadata); later layers reuse the buffer.
            min_window = min(graph_read_window(), blocks.shape[1] * page_size) if capturing else 0
            idx = _decode_idx_state(blocks, positions, page_size, history_lengths, metadata,
                                    capturing, min_window)
            return self._attend_compact_decode(q_all, blocks, pages, scales, history_lengths, query_lengths,
                                               weights, content_key_weight, heads, qk_dim, v_dim, rank, dtype,
                                               device, total_dim, page_size,
                                               capturing=capturing, kv_seqlens=metadata.kv_seqlens,
                                               idx=idx, pages_flat=pages_flat, scales_flat=scales_flat)

        output = query.new_zeros((len(query), heads, v_dim))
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
                out_h = torch.matmul(latent.unsqueeze(1), value_weight.transpose(1, 2)).squeeze(1)
                output[row] = out_h.to(dtype)
            row_cursor += count
        return output

    def _attend_compact_prefill_vectorized(self, q_req, request, history, count, blocks, pages, scales,
                                           pages_flat, scales_flat, page_size, gain, key_weight,
                                           value_weight, rank, qk_dim, dtype, device, scale_factor):
        """Batched token x head MLA prefill attention for one append request.

        Replaces the per-token Python loop of the append branch (~15 dispatches
        per token per layer) with chunked batched matmuls. Token ``t`` attends
        to positions ``[0, history + t]``; a chunk of BT tokens is gathered as
        one padded ``[bt, w]`` window (``w = history + chunk_end``), where
        invalid lanes read slot 0 but get -inf scores, so their softmax weight
        is exactly 0 and the gathered (finite bf16) rows contribute exactly 0.
        ``max_total``, the window and the valid mask all derive from host-side
        ``history``/``count`` only — no host sync, no device-dependent shapes.
        The gather is capped at ``_PREFILL_VECT_CELLS`` cells per chunk so
        long-history prefill cannot blow the transient HBM footprint.

        Non-bit-exact by declaration vs the per-token loop (batched fp32
        reduction order + padded softmax): target bf16 out max_rel <= 1e-2 and
        softmax max_abs <= 1e-3 against an fp64 oracle. Decode paths and graph
        capture are never routed here (caller gates on ``use_vect``).
        """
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

        value_weight_t = value_weight.transpose(1, 2)
        out = q_req.new_empty((count, heads, v_dim))
        t0 = 0
        while t0 < count:
            bt = min(_PREFILL_VECT_CHUNK, count - t0)
            w = history + t0 + bt
            if bt * w > _PREFILL_VECT_CELLS:
                bt = max(1, _PREFILL_VECT_CELLS // w)
            t1 = t0 + bt
            w = history + t1
            valid_c = pos[:w].unsqueeze(0) <= tok_last[t0:t1].unsqueeze(1)  # [bt, w]
            flat_idx = flat_base[None, :w] * valid_c  # invalid lanes -> slot 0 (in-bounds)
            if pages_flat is not None:
                rec = pages_flat[flat_idx]  # [bt, w, rank + pos_dim]
                sc = scales_flat[flat_idx]  # [bt, w, heads]
            else:
                bcols = torch.div(flat_idx, page_size, rounding_mode='floor')
                icols = flat_idx % page_size
                rec = pages[bcols, icols, 0]
                sc = scales[bcols, icols]
            rec_f = rec.float()
            # Zero masked lanes before the matmuls so uninitialised NaN/Inf
            # cache rows cannot turn 0 * value into NaN through softmax.
            rec_f = torch.where(valid_c.unsqueeze(-1), rec_f, torch.zeros_like(rec_f))
            rec_lat = rec_f[..., :rank]
            sc_t = sc.float().transpose(1, 2)  # [bt, heads, w]
            sc_t = torch.where(valid_c.unsqueeze(1), sc_t, torch.zeros_like(sc_t))
            scores = torch.matmul(qa_lat[t0:t1], rec_lat.transpose(1, 2)) * sc_t
            scores = scores + torch.matmul(qa_pos[t0:t1], rec_f[..., rank:].transpose(1, 2))
            scores = scores * scale_factor
            scores = scores.masked_fill(~valid_c.unsqueeze(1), float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            latent = torch.matmul(probs, rec_lat).to(dtype)  # [bt, heads, rank]
            out[t0:t1] = torch.matmul(latent.unsqueeze(2), value_weight_t).squeeze(2)
            t0 = t1
        return out

    def _attend_compact_decode(self, q_all, blocks, pages, scales, history_lengths, query_lengths, weights,
                               content_key_weight, heads, qk_dim, v_dim, rank, dtype, device, total_dim,
                               page_size, *, capturing=False, kv_seqlens=None, idx=None, pages_flat=None,
                               scales_flat=None):
        """Decode fast path: every request attends with count == 1.

        Per-request ops keep the original sequence exactly (bit-exact); only loop-invariant
        views are hoisted and output rows are stacked once instead of being
        copied into a zeros buffer row-by-row.

        With ``idx`` (cross-step record-index cache) the per-row position
        -> slot mapping (arange/div/index/mod, ~5 dispatches per row per
        layer per step) is replaced by a view of the cached flat indices and
        one flat gather; the gathered slots are exactly the ones the
        per-step rebuild touches, in the same order, so values and all
        downstream math are unchanged (torch.equal vs the reference path).
        ``idx is None`` keeps the original per-step rebuild verbatim.

        Inside graph capture the eager per-request window ``arange(history + 1)``
        would bake the capture-time history into the graph, so capture
        dispatches to the static-window masked read path instead; replay
        runs the captured graph and never executes Python.
        """
        if capturing and kv_seqlens is not None:
            return self._attend_compact_decode_graph(q_all, blocks, pages, scales, kv_seqlens, weights,
                                                     content_key_weight, heads, qk_dim, v_dim, rank, dtype,
                                                     device, total_dim, page_size, idx=idx,
                                                     pages_flat=pages_flat, scales_flat=scales_flat)
        gain = weights.k_content_norm
        gain_row = gain.unsqueeze(0)
        value_weight_t = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:].transpose(1, 2)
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
                # Cached flat indices for positions [0, total); same slots,
                # same order as the per-step rebuild below.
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
        """Capture-branch decode read window.

        The eager read window is ``arange(history + 1)`` from host history
        lengths, which a graph bakes at capture time. Here the graph
        gathers a fixed ``graph_read_window()`` positions per request and
        masks lanes past the fill-refreshed device ``kv_seqlens[row]``
        (= history + 1 for live rows, 0 for padding), so the same graph
        replays correctly for any history <= window; longer requests are
        kept out of graphs by the host guard in ``support_cuda_graph``.

        With ``idx`` the per-row ``page_ids`` gather of the block table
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
        policy (free-run token alignment + margin analysis, not bit-exact).
        """
        gain_row = weights.k_content_norm.unsqueeze(0)
        value_weight_t = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:].transpose(1, 2)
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
