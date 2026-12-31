# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .utils import get_device_props, is_cuda

PDL_MIN_PREFILL_TOKENS = 4096


@triton.jit(do_not_specialize=['kv_stride_s', 'score_stride_s', 'kvc_stride_n', 'scorec_stride_n'])
def _fill_compress_state_kernel(
    kv_ptr,
    score_ptr,
    ape_ptr,
    kv_state_ptr,
    score_state_ptr,
    state_idx_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    kv_stride_s,
    kv_stride_d: tl.constexpr,
    score_stride_s,
    score_stride_d: tl.constexpr,
    ape_stride_r: tl.constexpr,
    ape_stride_d: tl.constexpr,
    kvc_stride_n,
    kvc_stride_r: tl.constexpr,
    kvc_stride_d: tl.constexpr,
    scorec_stride_n,
    scorec_stride_r: tl.constexpr,
    scorec_stride_d: tl.constexpr,
    D: tl.constexpr,
    ratio: tl.constexpr,
    overlap: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fill kv_state and score_state for the Compressor ring buffer.

    Called AFTER score_kv (score_kv reads state, this writes state).

    Grid: (max_write, B) for prefill, (1, B) for decode.
    Each CTA handles one token position within a batch sequence.
    Only the last max_write tokens per sequence are stored.

    Ring buffer layout (overlap=True, ratio=4):
      State shape [N, 2*ratio, D] where D = coff * head_dim = 2*head_dim.
      Write position for abs_pos p: (p + ratio) % (2*ratio).
      This maps:
        abs_pos [0, ratio)     -> rows [ratio, 2*ratio)  (curr window)
        abs_pos [ratio, 2*ratio) -> rows [0, ratio)      (prev window)
      The read head in score_kv is: (start_pos // ratio % 2) * ratio.

    Ring buffer layout (overlap=False, ratio=128):
      State shape [N, ratio, D] where D = head_dim.
      Write position: abs_pos % ratio. Simple circular buffer.

    Stored values (full D dimensions):
      kv_state[sid, row]    = kv[kv_pos]
      score_state[sid, row] = score[kv_pos] + ape[abs_pos % ratio]
    """
    t_id = tl.program_id(0)
    batch_id = tl.program_id(1)

    state_id = tl.load(state_idx_ptr + batch_id)

    if state_id < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1)
    seqlen = seq_end - seq_start
    kvlen = tl.load(kv_seqlens_ptr + batch_id)

    if overlap:
        max_num_write = ratio * 2
    else:
        max_num_write = ratio
    t_size = min(seqlen, max_num_write)

    if t_id >= t_size:
        return

    kv_pos = seq_start + seqlen - t_size + t_id
    abs_pos = kvlen - t_size + t_id

    offs_d = tl.arange(0, D)
    kv_ptrs = kv_ptr + kv_pos * kv_stride_s + offs_d * kv_stride_d
    score_ptrs = score_ptr + kv_pos * score_stride_s + offs_d * score_stride_d
    ape_ptrs = ape_ptr + (abs_pos % ratio) * ape_stride_r + offs_d * ape_stride_d
    if overlap:
        state_row = (abs_pos + ratio) % max_num_write
    else:
        state_row = abs_pos % max_num_write
    kv_state_ptrs = kv_state_ptr + state_id * kvc_stride_n + state_row * kvc_stride_r + offs_d * kvc_stride_d
    score_state_ptrs = (score_state_ptr + state_id * scorec_stride_n + state_row * scorec_stride_r +
                        offs_d * scorec_stride_d)

    kv = tl.load(kv_ptrs)
    score = tl.load(score_ptrs)
    ape = tl.load(ape_ptrs)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    tl.store(kv_state_ptrs, kv)
    tl.store(score_state_ptrs, score + ape)


@triton.jit(do_not_specialize=['kv_stride_s', 'score_stride_s', 'kvc_stride_n', 'scorec_stride_n', 'ckv_stride_s'])
def _score_kv_kernel(
    kv_ptr,
    score_ptr,
    ape_ptr,
    kv_state_ptr,
    score_state_ptr,
    state_idx_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    ckv_ptr,
    kv_stride_s,
    kv_stride_d: tl.constexpr,
    score_stride_s,
    score_stride_d: tl.constexpr,
    ape_stride_r: tl.constexpr,
    ape_stride_d: tl.constexpr,
    kvc_stride_n,
    kvc_stride_r: tl.constexpr,
    kvc_stride_d: tl.constexpr,
    scorec_stride_n,
    scorec_stride_r: tl.constexpr,
    scorec_stride_d: tl.constexpr,
    ckv_stride_s,
    ckv_stride_d: tl.constexpr,
    head_dim: tl.constexpr,
    ratio: tl.constexpr,
    overlap: tl.constexpr,
    is_decoding: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute compressed kv via softmax-weighted sum, write to compressed_kv.

    Compression points are at abs_pos = n*ratio - 1 (0-indexed).
    For ratio=4, this means kv positions 3, 7, 11, 15, ...

    == DECODE PATH (is_decoding=True, seqlen=1) ==
    Grid: (1, B). One CTA per batch.
    - Emit condition: (start_pos + 1) % ratio == 0.
      Only writes back when emit=True (static graph, no branch).
    - Loads current token's kv/score from kv_ptr/score_ptr.
      overlap:  reads RIGHT half (kv[..., head_dim:])
      no-overlap: reads LEFT half (kv[..., :head_dim])
    - Loads state rows as [ratio, BLOCK_D] blocks.
      overlap:  prev from rows [head..head+ratio) LEFT half,
                curr from rows [head+ratio..head+2*ratio) RIGHT half.
                Manual softmax (Triton tl.cat only supports 1D).
      no-overlap: single [ratio, BLOCK_D] block, tl.softmax.
    - Replaces current token's slot in the loaded block via tl.where.
    - Write-back: compressed_kv[seq_start] (masked by emit).

    == PREFILL PATH (is_decoding=False) ==
    Grid: (num_groups, B). One CTA per compression point per batch.
    - Compression points aligned to abs_pos:
        first_compress = ceil((start_pos+1) / ratio) * ratio - 1
      = ((start_pos + ratio) // ratio) * ratio - 1
    - Each CTA handles compress_abs = first_compress + group_id * ratio.
    - Write-back position: compressed_kv[seq_start + (compress_abs - start_pos)].

    Prefill overlap data windows per compression point at compress_abs:
      prev window: abs_pos in [compress_abs - 2*ratio + 1, compress_abs - ratio]
        - Positions before zero:        zeros / -1e30 (no history)
        - Positions before start_pos:   read from state (ring buffer rows)
        - Positions from start_pos on:  read from kv LEFT half + score + ape
      curr window: abs_pos in [compress_abs - ratio + 1, compress_abs]
        - Positions before start_pos:   read from state (ring buffer rows)
        - Positions from start_pos on:  read from kv RIGHT half + score + ape
      Manual softmax over [2*ratio] (prev+curr as separate blocks).

    A window can straddle the history/current boundary when start_pos is not
    ratio-aligned. Each row must therefore select its source independently;
    treating the whole window as current would form a negative kv_ptr offset.

    Prefill non-overlap data windows:
      abs_pos in [compress_abs - ratio + 1, compress_abs]
        - Read from kv + score + ape, tl.softmax over [ratio].

    == Ring buffer read logic (overlap decode) ==
      head = (start_pos // ratio % 2) * ratio
      cap  = 2 * ratio
      prev rows: (head + tl.arange(0, ratio)) % cap
      curr rows: (head + ratio + tl.arange(0, ratio)) % cap
    This matches fill_compress_state's write positions where
    abs_pos p is stored at row (p + ratio) % cap.
    """
    group_id = tl.program_id(0)
    batch_id = tl.program_id(1)

    kvlen = tl.load(kv_seqlens_ptr + batch_id)
    state_id = tl.load(state_idx_ptr + batch_id)

    if state_id < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1)
    seqlen = seq_end - seq_start
    start_pos = kvlen - seqlen

    if is_decoding:
        emit = (start_pos + 1) % ratio == 0
    else:
        first_compress = ((start_pos + ratio) // ratio) * ratio - 1
        last_pos = start_pos + seqlen - 1
        num_groups = 0
        if first_compress <= last_pos:
            num_groups = ((last_pos - first_compress) // ratio + 1).to(num_groups.dtype)
        if group_id >= num_groups:
            return

    if overlap:
        cap = ratio * 2

    row_ids = tl.arange(0, ratio)

    n_tiles = head_dim // BLOCK_D
    for d_tile in range(n_tiles):
        d_off = d_tile * BLOCK_D
        offs_d = d_off + tl.arange(0, BLOCK_D)

        if is_decoding:
            # ======== DECODE PATH ========
            pos_in_ratio = start_pos % ratio
            if overlap:
                cur_kv = tl.load(
                    kv_ptr + seq_start * kv_stride_s + (head_dim + offs_d) * kv_stride_d).to(
                        tl.float32)
                cur_score = tl.load(
                    score_ptr + seq_start * score_stride_s + (head_dim + offs_d) *
                    score_stride_d).to(tl.float32)
                cur_ape = tl.load(
                    ape_ptr + pos_in_ratio * ape_stride_r + (head_dim + offs_d) *
                    ape_stride_d).to(tl.float32)
            else:
                cur_kv = tl.load(kv_ptr + seq_start * kv_stride_s + offs_d * kv_stride_d).to(tl.float32)
                cur_score = tl.load(score_ptr + seq_start * score_stride_s + offs_d * score_stride_d).to(tl.float32)
                cur_ape = tl.load(
                    ape_ptr + pos_in_ratio * ape_stride_r + offs_d * ape_stride_d).to(
                        tl.float32)
            cur_score = cur_score + cur_ape

            if overlap:
                head = (start_pos // ratio % 2) * ratio
                # prev window from state (LEFT half: :head_dim)
                prev_row_ids = (head + row_ids) % cap
                prev_kv = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n + prev_row_ids[:, None] * kvc_stride_r +
                    offs_d[None, :] * kvc_stride_d).to(tl.float32)
                prev_score = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    prev_row_ids[:, None] * scorec_stride_r +
                    offs_d[None, :] * scorec_stride_d).to(tl.float32)

                # curr window from state (RIGHT half: head_dim:)
                curr_row_ids = (head + ratio + row_ids) % cap
                curr_kv = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n + curr_row_ids[:, None] * kvc_stride_r +
                    (head_dim + offs_d[None, :]) * kvc_stride_d).to(tl.float32)
                curr_score = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    curr_row_ids[:, None] * scorec_stride_r +
                    (head_dim + offs_d[None, :]) * scorec_stride_d).to(tl.float32)

                # replace current token's slot in curr window
                row_mask = row_ids == pos_in_ratio
                curr_kv = tl.where(row_mask[:, None], cur_kv[None, :], curr_kv)
                curr_score = tl.where(row_mask[:, None], cur_score[None, :], curr_score)

                # mask unwritten state rows: rows beyond pos_in_ratio haven't been
                # filled by fill_compress_state yet (score_state defaults to 0, not -inf).
                # For prev window: valid only when start_pos >= ratio AND row_id <= pos_in_ratio
                curr_valid = row_ids <= pos_in_ratio
                prev_valid = (start_pos >= ratio) & curr_valid
                NEG_INF = -1e30
                prev_score = tl.where(prev_valid[:, None], prev_score, NEG_INF)
                curr_score = tl.where(curr_valid[:, None], curr_score, NEG_INF)

                # manual softmax over [2*ratio]
                global_max = tl.maximum(tl.max(prev_score, 0), tl.max(curr_score, 0))
                exp_prev = tl.exp(prev_score - global_max[None, :])
                exp_curr = tl.exp(curr_score - global_max[None, :])
                sum_exp = tl.sum(exp_prev, 0) + tl.sum(exp_curr, 0)
                compressed = (tl.sum(prev_kv * exp_prev, 0) + tl.sum(curr_kv * exp_curr, 0)) / sum_exp
            else:
                # non-overlap: load [ratio, BLOCK_D] from state
                merged_kv = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n + row_ids[:, None] * kvc_stride_r +
                    offs_d[None, :] * kvc_stride_d).to(tl.float32)
                merged_score = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    row_ids[:, None] * scorec_stride_r +
                    offs_d[None, :] * scorec_stride_d).to(tl.float32)
                # replace current token's slot
                row_mask = row_ids == pos_in_ratio
                merged_kv = tl.where(row_mask[:, None], cur_kv[None, :], merged_kv)
                merged_score = tl.where(row_mask[:, None], cur_score[None, :], merged_score)
                # mask unwritten state rows (score_state defaults to 0, not -inf)
                merged_score = tl.where((row_ids <= pos_in_ratio)[:, None], merged_score, -1e30)

                soft_score = tl.softmax(merged_score, 0)
                compressed = tl.sum(merged_kv * soft_score, 0)

            out_ptrs = ckv_ptr + seq_start * ckv_stride_s + offs_d * ckv_stride_d
            tl.store(out_ptrs, compressed, mask=emit)

        else:
            # ======== PREFILL PATH ========
            compress_abs = first_compress + group_id * ratio
            write_pos = seq_start + (compress_abs - start_pos)

            if overlap:
                prev_abs_base = compress_abs - 2 * ratio + 1
                curr_abs_base = compress_abs - ratio + 1

                _prev_abs_pos = prev_abs_base + row_ids
                _prev_valid = _prev_abs_pos >= 0
                _prev_from_state = _prev_valid & (_prev_abs_pos < start_pos)
                _prev_from_input = _prev_abs_pos >= start_pos
                _prev_state_rows = (_prev_abs_pos + ratio) % cap
                _prev_state_mask = _prev_from_state[:, None]
                prev_kv_state = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n +
                    _prev_state_rows[:, None] * kvc_stride_r +
                    offs_d[None, :] * kvc_stride_d,
                    mask=_prev_state_mask, other=0.0).to(tl.float32)
                prev_score_state = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    _prev_state_rows[:, None] * scorec_stride_r +
                    offs_d[None, :] * scorec_stride_d,
                    mask=_prev_state_mask, other=-1e30).to(tl.float32)

                _prev_kv_pos = seq_start + (_prev_abs_pos - start_pos)
                _prev_input_mask = _prev_from_input[:, None]
                prev_kv_input = tl.load(
                    kv_ptr + _prev_kv_pos[:, None] * kv_stride_s +
                    offs_d[None, :] * kv_stride_d,
                    mask=_prev_input_mask, other=0.0).to(tl.float32)
                _prev_score_raw = tl.load(
                    score_ptr + _prev_kv_pos[:, None] * score_stride_s +
                    offs_d[None, :] * score_stride_d,
                    mask=_prev_input_mask, other=0.0).to(tl.float32)
                _prev_ape = tl.load(
                    ape_ptr + (_prev_abs_pos % ratio)[:, None] * ape_stride_r +
                    offs_d[None, :] * ape_stride_d,
                    mask=_prev_input_mask, other=0.0).to(tl.float32)
                prev_score_input = tl.where(_prev_input_mask,
                                            _prev_score_raw + _prev_ape, -1e30)
                prev_kv = tl.where(_prev_state_mask, prev_kv_state,
                                   prev_kv_input)
                prev_score = tl.where(_prev_state_mask, prev_score_state,
                                      prev_score_input)

                if USE_PDL:
                    tl.extra.cuda.gdc_launch_dependents()

                _curr_abs_pos = curr_abs_base + row_ids
                _curr_from_state = _curr_abs_pos < start_pos
                _curr_from_input = _curr_abs_pos >= start_pos
                _curr_state_rows = (_curr_abs_pos + ratio) % cap
                _curr_state_mask = _curr_from_state[:, None]
                curr_kv_state = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n +
                    _curr_state_rows[:, None] * kvc_stride_r +
                    (head_dim + offs_d[None, :]) * kvc_stride_d,
                    mask=_curr_state_mask, other=0.0).to(tl.float32)
                curr_score_state = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    _curr_state_rows[:, None] * scorec_stride_r +
                    (head_dim + offs_d[None, :]) * scorec_stride_d,
                    mask=_curr_state_mask, other=-1e30).to(tl.float32)

                _curr_kv_pos = seq_start + (_curr_abs_pos - start_pos)
                _curr_input_mask = _curr_from_input[:, None]
                curr_kv_input = tl.load(
                    kv_ptr + _curr_kv_pos[:, None] * kv_stride_s +
                    (head_dim + offs_d[None, :]) * kv_stride_d,
                    mask=_curr_input_mask, other=0.0).to(tl.float32)
                _curr_score_raw = tl.load(
                    score_ptr + _curr_kv_pos[:, None] * score_stride_s +
                    (head_dim + offs_d[None, :]) * score_stride_d,
                    mask=_curr_input_mask, other=0.0).to(tl.float32)
                _curr_ape = tl.load(
                    ape_ptr + (_curr_abs_pos % ratio)[:, None] * ape_stride_r +
                    (head_dim + offs_d[None, :]) * ape_stride_d,
                    mask=_curr_input_mask, other=0.0).to(tl.float32)
                curr_score_input = _curr_score_raw + _curr_ape
                curr_kv = tl.where(_curr_state_mask, curr_kv_state,
                                   curr_kv_input)
                curr_score = tl.where(_curr_state_mask, curr_score_state,
                                      curr_score_input)

                global_max = tl.maximum(tl.max(prev_score, 0), tl.max(curr_score, 0))
                exp_prev = tl.exp(prev_score - global_max[None, :])
                exp_curr = tl.exp(curr_score - global_max[None, :])
                sum_exp = tl.sum(exp_prev, 0) + tl.sum(exp_curr, 0)
                compressed = (tl.sum(prev_kv * exp_prev, 0) + tl.sum(curr_kv * exp_curr, 0)) / sum_exp
            else:
                if USE_PDL:
                    tl.extra.cuda.gdc_launch_dependents()

                _abs_pos_base = compress_abs - ratio + 1
                _abs_pos = _abs_pos_base + row_ids
                _from_state = _abs_pos < start_pos
                _from_input = ~_from_state

                # A ratio-128 speculative block can cross a compression
                # boundary while containing only Q rows. Read the historical
                # prefix from the recurrent ring and only the current suffix
                # from this block. The former implementation addressed the
                # complete 128-row window relative to ``kv_ptr`` and formed a
                # negative pointer whenever start_pos > 0.
                _state_rows = _abs_pos % ratio
                _state_mask = _from_state[:, None]
                state_kv = tl.load(
                    kv_state_ptr + state_id * kvc_stride_n +
                    _state_rows[:, None] * kvc_stride_r +
                    offs_d[None, :] * kvc_stride_d,
                    mask=_state_mask, other=0.0).to(tl.float32)
                state_score = tl.load(
                    score_state_ptr + state_id * scorec_stride_n +
                    _state_rows[:, None] * scorec_stride_r +
                    offs_d[None, :] * scorec_stride_d,
                    mask=_state_mask, other=-1e30).to(tl.float32)

                _input_pos = seq_start + (_abs_pos - start_pos)
                _input_mask = _from_input[:, None]
                input_kv = tl.load(
                    kv_ptr + _input_pos[:, None] * kv_stride_s +
                    offs_d[None, :] * kv_stride_d,
                    mask=_input_mask, other=0.0).to(tl.float32)
                input_score = tl.load(
                    score_ptr + _input_pos[:, None] * score_stride_s +
                    offs_d[None, :] * score_stride_d,
                    mask=_input_mask, other=0.0).to(tl.float32)
                input_ape = tl.load(
                    ape_ptr + (_abs_pos % ratio)[:, None] * ape_stride_r +
                    offs_d[None, :] * ape_stride_d,
                    mask=_input_mask, other=0.0).to(tl.float32)

                merged_kv = tl.where(_state_mask, state_kv, input_kv)
                merged_score = tl.where(
                    _state_mask, state_score, input_score + input_ape)

                soft_score = tl.softmax(merged_score, 0)
                compressed = tl.sum(merged_kv * soft_score, 0)

            out_ptrs = ckv_ptr + write_pos * ckv_stride_s + offs_d * ckv_stride_d
            tl.store(out_ptrs, compressed)


@triton.jit(do_not_specialize=['kv_stride_s', 'score_stride_s', 'kvc_stride_n', 'scorec_stride_n', 'ckv_stride_s'])
def _score_kv_tiled_decode_kernel(
    kv_ptr,
    score_ptr,
    ape_ptr,
    kv_state_ptr,
    score_state_ptr,
    state_idx_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    ckv_ptr,
    kv_stride_s,
    kv_stride_d: tl.constexpr,
    score_stride_s,
    score_stride_d: tl.constexpr,
    ape_stride_r: tl.constexpr,
    ape_stride_d: tl.constexpr,
    kvc_stride_n,
    kvc_stride_r: tl.constexpr,
    kvc_stride_d: tl.constexpr,
    scorec_stride_n,
    scorec_stride_r: tl.constexpr,
    scorec_stride_d: tl.constexpr,
    ckv_stride_s,
    ckv_stride_d: tl.constexpr,
    head_dim: tl.constexpr,
    ratio: tl.constexpr,
    overlap: tl.constexpr,
    FILL_STATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tiled score_kv for decode. Grid: (n_tiles, B).

    Each CTA handles one (d_tile, batch) pair, producing
    compressed[d_off:d_off+BLOCK_D].  Softmax is per-column so d-tiles
    are fully independent — no cross-CTA sync needed.

    2.5x faster than the original single-CTA-per-batch kernel because:
    - CTA count = n_tiles * B (e.g. 4*8=32 vs 8), higher occupancy
    - Each CTA uses fewer registers (40 vs 56), better warp scheduling
    - State data stays in L2 across d-tile CTAs, re-read is cheap
    """
    d_tile = tl.program_id(0)
    batch_id = tl.program_id(1)

    kvlen = tl.load(kv_seqlens_ptr + batch_id)
    state_id = tl.load(state_idx_ptr + batch_id)

    if state_id < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id)
    start_pos = kvlen - 1
    pos_in_ratio = start_pos % ratio
    emit = (start_pos + 1) % ratio == 0

    d_off = d_tile * BLOCK_D
    offs_d = d_off + tl.arange(0, BLOCK_D)
    row_ids = tl.arange(0, ratio)
    NEG_INF: tl.constexpr = -1e30

    if overlap:
        cap = ratio * 2
        head = (start_pos // ratio % 2) * ratio
        prev_row_ids = (head + row_ids) % cap
        curr_row_ids = (head + ratio + row_ids) % cap

        cur_score = tl.load(
            score_ptr + seq_start * score_stride_s +
            (head_dim + offs_d) * score_stride_d).to(tl.float32)
        cur_ape = tl.load(
            ape_ptr + pos_in_ratio * ape_stride_r +
            (head_dim + offs_d) * ape_stride_d).to(tl.float32)
        cur_score = cur_score + cur_ape

        prev_score = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            prev_row_ids[:, None] * scorec_stride_r +
            offs_d[None, :] * scorec_stride_d).to(tl.float32)
        curr_score = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            curr_row_ids[:, None] * scorec_stride_r +
            (head_dim + offs_d[None, :]) * scorec_stride_d).to(tl.float32)

        row_mask = row_ids == pos_in_ratio
        curr_score = tl.where(row_mask[:, None], cur_score[None, :], curr_score)

        curr_valid = row_ids <= pos_in_ratio
        prev_valid = (start_pos >= ratio) & curr_valid
        prev_score = tl.where(prev_valid[:, None], prev_score, NEG_INF)
        curr_score = tl.where(curr_valid[:, None], curr_score, NEG_INF)

        global_max = tl.maximum(tl.max(prev_score, 0), tl.max(curr_score, 0))
        exp_prev = tl.exp(prev_score - global_max[None, :])
        exp_curr = tl.exp(curr_score - global_max[None, :])
        sum_exp = tl.sum(exp_prev, 0) + tl.sum(exp_curr, 0)

        prev_kv = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            prev_row_ids[:, None] * kvc_stride_r +
            offs_d[None, :] * kvc_stride_d).to(tl.float32)
        curr_kv = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            curr_row_ids[:, None] * kvc_stride_r +
            (head_dim + offs_d[None, :]) * kvc_stride_d).to(tl.float32)
        cur_kv = tl.load(
            kv_ptr + seq_start * kv_stride_s +
            (head_dim + offs_d) * kv_stride_d).to(tl.float32)
        curr_kv = tl.where(row_mask[:, None], cur_kv[None, :], curr_kv)

        compressed = (tl.sum(prev_kv * exp_prev, 0) + tl.sum(curr_kv * exp_curr, 0)) / sum_exp

    else:
        cur_score = tl.load(
            score_ptr + seq_start * score_stride_s +
            offs_d * score_stride_d).to(tl.float32)
        cur_ape = tl.load(
            ape_ptr + pos_in_ratio * ape_stride_r +
            offs_d * ape_stride_d).to(tl.float32)
        cur_score = cur_score + cur_ape

        merged_score = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            row_ids[:, None] * scorec_stride_r +
            offs_d[None, :] * scorec_stride_d).to(tl.float32)
        row_mask = row_ids == pos_in_ratio
        merged_score = tl.where(row_mask[:, None], cur_score[None, :], merged_score)
        merged_score = tl.where((row_ids <= pos_in_ratio)[:, None], merged_score, NEG_INF)

        soft_score = tl.softmax(merged_score, 0)

        merged_kv = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            row_ids[:, None] * kvc_stride_r +
            offs_d[None, :] * kvc_stride_d).to(tl.float32)
        cur_kv = tl.load(
            kv_ptr + seq_start * kv_stride_s +
            offs_d * kv_stride_d).to(tl.float32)
        merged_kv = tl.where(row_mask[:, None], cur_kv[None, :], merged_kv)

        compressed = tl.sum(merged_kv * soft_score, 0)

    out_ptrs = ckv_ptr + seq_start * ckv_stride_s + offs_d * ckv_stride_d
    tl.store(out_ptrs, compressed, mask=emit)

    if FILL_STATE:
        if overlap:
            state_cap: tl.constexpr = ratio * 2
            state_row = (start_pos + ratio) % state_cap
            left_kv = tl.load(
                kv_ptr + seq_start * kv_stride_s +
                offs_d * kv_stride_d)
            left_score = tl.load(
                score_ptr + seq_start * score_stride_s +
                offs_d * score_stride_d).to(tl.float32)
            left_ape = tl.load(
                ape_ptr + pos_in_ratio * ape_stride_r +
                offs_d * ape_stride_d).to(tl.float32)

            tl.store(
                kv_state_ptr + state_id * kvc_stride_n +
                state_row * kvc_stride_r +
                offs_d * kvc_stride_d,
                left_kv,
            )
            tl.store(
                score_state_ptr + state_id * scorec_stride_n +
                state_row * scorec_stride_r +
                offs_d * scorec_stride_d,
                left_score + left_ape,
            )
            tl.store(
                kv_state_ptr + state_id * kvc_stride_n +
                state_row * kvc_stride_r +
                (head_dim + offs_d) * kvc_stride_d,
                cur_kv,
            )
            tl.store(
                score_state_ptr + state_id * scorec_stride_n +
                state_row * scorec_stride_r +
                (head_dim + offs_d) * scorec_stride_d,
                cur_score,
            )
        else:
            state_row = pos_in_ratio
            tl.store(
                kv_state_ptr + state_id * kvc_stride_n +
                state_row * kvc_stride_r +
                offs_d * kvc_stride_d,
                cur_kv,
            )
            tl.store(
                score_state_ptr + state_id * scorec_stride_n +
                state_row * scorec_stride_r +
                offs_d * scorec_stride_d,
                cur_score,
            )


@triton.jit(do_not_specialize=['kv_stride_s', 'score_stride_s', 'kvc_stride_n', 'scorec_stride_n', 'ckv_stride_s'])
def _score_kv_tiled_prefill_kernel(
    kv_ptr,
    score_ptr,
    ape_ptr,
    kv_state_ptr,
    score_state_ptr,
    state_idx_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    ckv_ptr,
    kv_stride_s,
    kv_stride_d: tl.constexpr,
    score_stride_s,
    score_stride_d: tl.constexpr,
    ape_stride_r: tl.constexpr,
    ape_stride_d: tl.constexpr,
    kvc_stride_n,
    kvc_stride_r: tl.constexpr,
    kvc_stride_d: tl.constexpr,
    scorec_stride_n,
    scorec_stride_r: tl.constexpr,
    scorec_stride_d: tl.constexpr,
    ckv_stride_s,
    ckv_stride_d: tl.constexpr,
    head_dim: tl.constexpr,
    ratio: tl.constexpr,
    overlap: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tiled score_kv for prefill. Grid: (num_groups * n_tiles, B).

    Each CTA handles one (d_tile, compress_point, batch) triple.
    Softmax is per-column so d-tiles are fully independent.

    ~1.7-2.5x faster than the original single-CTA-per-compress-point kernel
    because:
    - CTA count = n_tiles * num_groups * B (e.g. 4*64*1=256 vs 64), higher
      occupancy and better latency hiding
    - Each CTA uses fewer registers (no d-tile loop), better warp scheduling
    - num_warps=2 allows more concurrent CTAs per SM
    """
    flat_id = tl.program_id(0)
    batch_id = tl.program_id(1)
    n_tiles: tl.constexpr = head_dim // BLOCK_D
    group_id = flat_id // n_tiles
    d_tile = flat_id % n_tiles

    kvlen = tl.load(kv_seqlens_ptr + batch_id)
    state_id = tl.load(state_idx_ptr + batch_id)

    if state_id < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1)
    seqlen = seq_end - seq_start
    start_pos = kvlen - seqlen

    first_compress = ((start_pos + ratio) // ratio) * ratio - 1
    last_pos = start_pos + seqlen - 1
    num_groups = 0
    if first_compress <= last_pos:
        num_groups = ((last_pos - first_compress) // ratio + 1).to(num_groups.dtype)
    if group_id >= num_groups:
        return

    d_off = d_tile * BLOCK_D
    offs_d = d_off + tl.arange(0, BLOCK_D)
    row_ids = tl.arange(0, ratio)
    NEG_INF: tl.constexpr = -1e30

    compress_abs = first_compress + group_id * ratio
    write_pos = seq_start + (compress_abs - start_pos)

    if overlap:
        cap = ratio * 2
        prev_abs_base = compress_abs - 2 * ratio + 1
        curr_abs_base = compress_abs - ratio + 1

        _prev_abs_pos = prev_abs_base + row_ids
        _prev_valid = _prev_abs_pos >= 0
        _prev_from_state = _prev_valid & (_prev_abs_pos < start_pos)
        _prev_from_input = _prev_abs_pos >= start_pos
        _prev_state_rows = (_prev_abs_pos + ratio) % cap
        _prev_state_mask = _prev_from_state[:, None]
        prev_score_state = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            _prev_state_rows[:, None] * scorec_stride_r +
            offs_d[None, :] * scorec_stride_d,
            mask=_prev_state_mask, other=NEG_INF).to(tl.float32)
        prev_kv_state = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            _prev_state_rows[:, None] * kvc_stride_r +
            offs_d[None, :] * kvc_stride_d,
            mask=_prev_state_mask, other=0.0).to(tl.float32)

        _prev_kv_pos = seq_start + (_prev_abs_pos - start_pos)
        _prev_input_mask = _prev_from_input[:, None]
        prev_kv_input = tl.load(
            kv_ptr + _prev_kv_pos[:, None] * kv_stride_s +
            offs_d[None, :] * kv_stride_d,
            mask=_prev_input_mask, other=0.0).to(tl.float32)
        _prev_score_raw = tl.load(
            score_ptr + _prev_kv_pos[:, None] * score_stride_s +
            offs_d[None, :] * score_stride_d,
            mask=_prev_input_mask, other=0.0).to(tl.float32)
        _prev_ape = tl.load(
            ape_ptr + (_prev_abs_pos % ratio)[:, None] * ape_stride_r +
            offs_d[None, :] * ape_stride_d,
            mask=_prev_input_mask, other=0.0).to(tl.float32)
        prev_score_input = tl.where(_prev_input_mask,
                                    _prev_score_raw + _prev_ape, NEG_INF)
        prev_kv = tl.where(_prev_state_mask, prev_kv_state, prev_kv_input)
        prev_score = tl.where(_prev_state_mask, prev_score_state,
                              prev_score_input)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

        _curr_abs_pos = curr_abs_base + row_ids
        _curr_from_state = _curr_abs_pos < start_pos
        _curr_from_input = _curr_abs_pos >= start_pos
        _curr_state_rows = (_curr_abs_pos + ratio) % cap
        _curr_state_mask = _curr_from_state[:, None]
        curr_kv_state = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            _curr_state_rows[:, None] * kvc_stride_r +
            (head_dim + offs_d[None, :]) * kvc_stride_d,
            mask=_curr_state_mask, other=0.0).to(tl.float32)
        curr_score_state = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            _curr_state_rows[:, None] * scorec_stride_r +
            (head_dim + offs_d[None, :]) * scorec_stride_d,
            mask=_curr_state_mask, other=NEG_INF).to(tl.float32)

        _curr_kv_pos = seq_start + (_curr_abs_pos - start_pos)
        _curr_input_mask = _curr_from_input[:, None]
        curr_kv_input = tl.load(
            kv_ptr + _curr_kv_pos[:, None] * kv_stride_s +
            (head_dim + offs_d[None, :]) * kv_stride_d,
            mask=_curr_input_mask, other=0.0).to(tl.float32)
        curr_score_raw = tl.load(
            score_ptr + _curr_kv_pos[:, None] * score_stride_s +
            (head_dim + offs_d[None, :]) * score_stride_d,
            mask=_curr_input_mask, other=0.0).to(tl.float32)
        curr_ape = tl.load(
            ape_ptr + (_curr_abs_pos % ratio)[:, None] * ape_stride_r +
            (head_dim + offs_d[None, :]) * ape_stride_d,
            mask=_curr_input_mask, other=0.0).to(tl.float32)
        curr_score_input = curr_score_raw + curr_ape
        curr_kv = tl.where(_curr_state_mask, curr_kv_state, curr_kv_input)
        curr_score = tl.where(_curr_state_mask, curr_score_state,
                              curr_score_input)

        global_max = tl.maximum(tl.max(prev_score, 0), tl.max(curr_score, 0))
        exp_prev = tl.exp(prev_score - global_max[None, :])
        exp_curr = tl.exp(curr_score - global_max[None, :])
        sum_exp = tl.sum(exp_prev, 0) + tl.sum(exp_curr, 0)

        weighted_prev = tl.sum(prev_kv * exp_prev, 0)
        weighted_curr = tl.sum(curr_kv * exp_curr, 0)
        compressed = (weighted_prev + weighted_curr) / sum_exp

    else:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

        _abs_pos_base = compress_abs - ratio + 1
        _abs_pos = _abs_pos_base + row_ids
        _from_state = _abs_pos < start_pos
        _from_input = ~_from_state

        _state_rows = _abs_pos % ratio
        _state_mask = _from_state[:, None]
        state_kv = tl.load(
            kv_state_ptr + state_id * kvc_stride_n +
            _state_rows[:, None] * kvc_stride_r +
            offs_d[None, :] * kvc_stride_d,
            mask=_state_mask, other=0.0).to(tl.float32)
        state_score = tl.load(
            score_state_ptr + state_id * scorec_stride_n +
            _state_rows[:, None] * scorec_stride_r +
            offs_d[None, :] * scorec_stride_d,
            mask=_state_mask, other=NEG_INF).to(tl.float32)

        _input_pos = seq_start + (_abs_pos - start_pos)
        _input_mask = _from_input[:, None]
        input_kv = tl.load(
            kv_ptr + _input_pos[:, None] * kv_stride_s +
            offs_d[None, :] * kv_stride_d,
            mask=_input_mask, other=0.0).to(tl.float32)
        input_score = tl.load(
            score_ptr + _input_pos[:, None] * score_stride_s +
            offs_d[None, :] * score_stride_d,
            mask=_input_mask, other=0.0).to(tl.float32)
        input_ape = tl.load(
            ape_ptr + (_abs_pos % ratio)[:, None] * ape_stride_r +
            offs_d[None, :] * ape_stride_d,
            mask=_input_mask, other=0.0).to(tl.float32)

        merged_kv = tl.where(_state_mask, state_kv, input_kv)
        merged_score = tl.where(
            _state_mask, state_score, input_score + input_ape)

        soft_score = tl.softmax(merged_score, 0)
        compressed = tl.sum(merged_kv * soft_score, 0)

    out_ptrs = ckv_ptr + write_pos * ckv_stride_s + offs_d * ckv_stride_d
    tl.store(out_ptrs, compressed)


def fill_compress_state(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    state_ids: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    use_pdl: bool = False,
    ):
    """Fill kv_state and score_state for the Compressor ring buffer.

    Called AFTER score_kv in the execution order: score_kv reads previous
    state, then this overwrites it. With PDL enabled, input preparation can
    overlap score_kv, but state stores wait for score_kv to finish.

    Ring buffer layout (overlap=True, ratio=4):
      State shape [N, 2*ratio, D] where D = 2*head_dim.
      Write position for abs_pos p: (p + ratio) % (2*ratio).
      This maps:
        abs_pos [0, ratio)       -> rows [ratio, 2*ratio)  (curr window)
        abs_pos [ratio, 2*ratio) -> rows [0, ratio)        (prev window)
      The read head in score_kv is: (start_pos // ratio % 2) * ratio.

    Ring buffer layout (overlap=False, ratio=128):
      State shape [N, ratio, D] where D = head_dim.
      Write position: abs_pos % ratio. Simple circular buffer.

    Stored values (full D dimensions):
      kv_state[sid, row]    = kv[kv_pos]
      score_state[sid, row] = score[kv_pos] + ape[abs_pos % ratio]

    Only the last max_write tokens per sequence are stored; earlier tokens
    are overwritten in the ring buffer.

    Args:
        kv: [S, D] flat kv tensor, D = coff * head_dim, indexed via cu_q_seqlens.
        score: [S, D] flat score tensor.
        ape: [ratio, D] additive positional encoding.
        kv_state: [N, ratio * coff, D] kv state buffer (fp32).
        score_state: [N, ratio * coff, D] score state buffer (fp32, init with -inf).
        state_ids: [B] state index per batch.
        cu_q_seqlens: [B + 1] cumulative query sequence lengths.
        kv_seqlens: [B] total kv sequence lengths (history + new).
        use_pdl: whether this is the PDL consumer of the preceding score_kv.
    """
    assert state_ids.is_contiguous()
    assert cu_q_seqlens.is_contiguous()
    assert kv_seqlens.is_contiguous()

    ratio = ape.size(0)
    D = ape.size(1)
    B = state_ids.size(0)
    coff = kv_state.size(1) // ratio
    overlap = coff > 1

    is_decoding = kv.size(0) == B
    max_write = ratio * 2 if overlap else ratio

    grid = (1 if is_decoding else max_write, B, )
    pdl_launch = {'launch_pdl': True} if use_pdl else {}
    _fill_compress_state_kernel[grid](
        kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens, kv_seqlens,
        *kv.stride(),
        *score.stride(),
        *ape.stride(),
        *kv_state.stride(),
        *score_state.stride(),
        D, ratio, overlap, USE_PDL=use_pdl, **pdl_launch
    )


def score_kv(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    state_ids: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    compressed_kv: torch.Tensor,
    overlap: bool,
    max_seqlen_q: int = None,
    use_pdl: bool = False,
    ):
    """Compute compressed kv via softmax-weighted sum, write to compressed_kv.

    Called BEFORE fill_compress_state: reads prev state, then fill_compress_state
    overwrites state with new values.

    Compression points are at abs_pos = n*ratio - 1 (0-indexed).
    For ratio=4, this means kv positions 3, 7, 11, 15, ...
    The compressed result is written to compressed_kv[compress_pos].

    == Decode path (seqlen=1) ==
    One CTA per batch. Emit only when (start_pos + 1) % ratio == 0.
    Overlap: loads prev/curr windows from state (ring buffer rows),
      merges with current token's RIGHT-half kv/score, manual softmax.
    Non-overlap: loads [ratio, BLOCK_D] from state, tl.softmax.

    == Prefill path ==
    One CTA per compression point per batch.
    Groups aligned to abs_pos boundaries:
      first_compress = ((start_pos + ratio) // ratio) * ratio - 1
    Overlap: prev window may come from state (history) or kv LEFT half;
      curr window from kv RIGHT half. Manual softmax.
    Non-overlap: merges history from the state ring with current block rows,
      then applies tl.softmax.

    Args:
        kv: [S, D] flat kv tensor, D = coff * head_dim. Read-only.
        score: [S, D] flat score tensor (not modified).
        ape: [ratio, D] additive positional encoding.
        kv_state: [N, ratio * coff, D] kv state buffer (fp32).
        score_state: [N, ratio * coff, D] score state buffer (fp32, init with -inf).
        state_ids: [B] state index per batch.
        cu_q_seqlens: [B + 1] cumulative query sequence lengths.
        kv_seqlens: [B] total kv sequence lengths (history + new).
        compressed_kv: [S, head_dim] output tensor for compressed results.
            Written at compression point positions.
        overlap: whether overlap mode (True when ratio=4).
        max_seqlen_q: max query seq len (used for prefill grid size).
        use_pdl: signal the immediately following fill_compress_state launch.
    """
    ratio = ape.size(0)
    D = ape.size(1)
    head_dim = D // (1 + overlap)
    B = state_ids.size(0)

    is_decoding = kv.size(0) == B

    BLOCK_D = 128

    if is_decoding:
        n_tiles = head_dim // BLOCK_D
        if n_tiles > 1:
            # Tiled decode: one CTA per (d_tile, batch) for higher occupancy.
            # Each CTA handles a single BLOCK_D-wide slice, eliminating the
            # d-tile loop and reducing register pressure (40 vs 56 regs).
            # ~2.5x faster than single-CTA-per-batch on H200.
            grid = (n_tiles, B)
            _score_kv_tiled_decode_kernel[grid](
                kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
                kv_seqlens, compressed_kv,
                *kv.stride(),
                *score.stride(),
                *ape.stride(),
                *kv_state.stride(),
                *score_state.stride(),
                *compressed_kv.stride(),
                head_dim=head_dim, ratio=ratio,
                overlap=overlap, FILL_STATE=False, BLOCK_D=BLOCK_D,
                num_warps=4,
            )
        else:
            # head_dim == BLOCK_D (e.g. r128, head_dim=128): tiling has no
            # benefit, use the original kernel.
            grid = (1, B)
            _score_kv_kernel[grid](
                kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
                kv_seqlens, compressed_kv,
                *kv.stride(),
                *score.stride(),
                *ape.stride(),
                *kv_state.stride(),
                *score_state.stride(),
                *compressed_kv.stride(),
                head_dim=head_dim, ratio=ratio,
                overlap=overlap, is_decoding=True, USE_PDL=False,
                BLOCK_D=BLOCK_D,
            )
    else:
        n_tiles = head_dim // BLOCK_D
        num_groups = (max_seqlen_q + ratio - 1) // ratio
        if n_tiles > 1:
            # Tiled prefill: one CTA per (d_tile, compress_point, batch).
            # ~1.7-2.5x faster than single-CTA-per-compress-point on H200
            # because more CTAs occupy more SMs and num_warps=2 allows
            # better latency hiding.
            grid = (num_groups * n_tiles, B)
            _score_kv_tiled_prefill_kernel[grid](
                kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
                kv_seqlens, compressed_kv,
                *kv.stride(),
                *score.stride(),
                *ape.stride(),
                *kv_state.stride(),
                *score_state.stride(),
                *compressed_kv.stride(),
                head_dim=head_dim, ratio=ratio,
                overlap=overlap, USE_PDL=use_pdl, BLOCK_D=BLOCK_D,
                num_warps=2,
            )
        else:
            grid = (num_groups, B)
            _score_kv_kernel[grid](
                kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
                kv_seqlens, compressed_kv,
                *kv.stride(),
                *score.stride(),
                *ape.stride(),
                *kv_state.stride(),
                *score_state.stride(),
                *compressed_kv.stride(),
                head_dim=head_dim, ratio=ratio,
                overlap=overlap, is_decoding=False,
                USE_PDL=use_pdl, BLOCK_D=BLOCK_D,
            )


def score_and_fill_state_prefill(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    state_ids: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    compressed_kv: torch.Tensor,
    overlap: bool,
    max_seqlen_q: int,
    use_pdl: bool | None = None,
):
    """Prefill score and state fill with an optional PDL anti-dependency."""
    assert kv.size(0) != state_ids.size(0)
    if use_pdl is not False:
        pdl_supported = is_cuda()
        if pdl_supported:
            nv_cap = get_device_props(kv.device.index)['compute_capability']
            pdl_supported = nv_cap[0] >= 9
        # H200 A/B shows a consistent ratio-4 crossover at roughly 4K
        # prefill tokens. Ratio-128 and smaller eager launches do not recover
        # the PDL scheduling overhead.
        use_pdl = pdl_supported and (use_pdl is True or
                                     (overlap and kv.size(0) >= PDL_MIN_PREFILL_TOKENS))

    score_kv(
        kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
        kv_seqlens, compressed_kv, overlap, max_seqlen_q, use_pdl=use_pdl)
    fill_compress_state(
        kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
        kv_seqlens, use_pdl=use_pdl)


def score_and_fill_state_decode(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    state_ids: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    compressed_kv: torch.Tensor,
    overlap: bool,
):
    """Decode-only fused score_kv + fill_compress_state.

    The kernel reads the old state to compute ``compressed_kv`` and then
    writes the current token into the compressor state in the same launch.
    """
    assert kv.size(0) == state_ids.size(0)
    assert score.size(0) == state_ids.size(0)
    ratio = ape.size(0)
    D = ape.size(1)
    head_dim = D // (1 + overlap)
    B = state_ids.size(0)
    BLOCK_D = 128
    assert head_dim % BLOCK_D == 0
    n_tiles = head_dim // BLOCK_D
    grid = (n_tiles, B)
    _score_kv_tiled_decode_kernel[grid](
        kv, score, ape, kv_state, score_state, state_ids, cu_q_seqlens,
        kv_seqlens, compressed_kv,
        *kv.stride(),
        *score.stride(),
        *ape.stride(),
        *kv_state.stride(),
        *score_state.stride(),
        *compressed_kv.stride(),
        head_dim=head_dim, ratio=ratio,
        overlap=overlap, FILL_STATE=True, BLOCK_D=BLOCK_D,
        num_warps=4,
    )


@triton.jit
def _fast_log2_ceil(x):
    bits_x = tl.cast(x, tl.uint32, bitcast=True)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    tmp = exp_x - 127 + tl.where(man_bits != 0, 1, 0)
    return tl.cast(tmp, tl.int32)


@triton.jit
def _fast_pow2(x):
    bits_x = (x + 127) << 23
    return tl.cast(bits_x, tl.float32, bitcast=True)


@triton.jit(do_not_specialize=[
    'ckv_stride_s',
    'kvc_stride_b',
    'stride_boff0',
    'fp8nr_stride_b',
    'fp8rbf16_stride_b',
    'fp8sc_stride_b',
    'kvs_stride_b',
])
def _fill_compressed_kv_kernel(
    ckv_ptr,
    kv_cache_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    block_offsets_ptr,
    write_floor_ptr,
    ckv_stride_s,
    ckv_stride_d: tl.constexpr,
    kvc_stride_b,
    kvc_stride_s: tl.constexpr,
    kvc_stride_d: tl.constexpr,
    stride_boff0,
    stride_boff1: tl.constexpr,
    fp8_nope_rope_ptr,
    fp8nr_stride_b,
    fp8nr_stride_s: tl.constexpr,
    fp8nr_stride_d: tl.constexpr,
    fp8_rope_bf16_ptr,
    fp8rbf16_stride_b,
    fp8rbf16_stride_s: tl.constexpr,
    fp8rbf16_stride_d: tl.constexpr,
    fp8_scales_u8_ptr,
    fp8sc_stride_b,
    fp8sc_stride_s: tl.constexpr,
    fp8sc_stride_d: tl.constexpr,
    kv_scale_ptr,
    kvs_stride_b,
    kvs_stride_s: tl.constexpr,
    kvs_stride_d: tl.constexpr,
    head_dim: tl.constexpr,
    compress_ratio: tl.constexpr,
    block_size: tl.constexpr,
    is_decoding: tl.constexpr,
    has_fp8: tl.constexpr,
    has_fp8_simple: tl.constexpr,
    HAS_WRITE_FLOOR: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    group_id = tl.program_id(0)
    batch_id = tl.program_id(1)

    # Padded block-table rows point to reserved block 0. Discarded writes
    # there cannot alias live KV; this paged-cache API needs no state slots.
    seq_start = tl.load(cu_q_seqlens_ptr + batch_id)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1)
    seqlen = seq_end - seq_start
    kvlen = tl.load(kv_seqlens_ptr + batch_id)
    start_pos = kvlen - seqlen

    entries_per_block: tl.constexpr = block_size // compress_ratio

    if is_decoding:
        emit = (start_pos + 1) % compress_ratio == 0
        if not emit:
            return
        p = start_pos // compress_ratio
        write_pos = seq_start
    else:
        first_compress = ((start_pos + compress_ratio) // compress_ratio) * compress_ratio - 1
        last_pos = start_pos + seqlen - 1
        num_groups = 0
        if first_compress <= last_pos:
            num_groups = ((last_pos - first_compress) // compress_ratio + 1).to(tl.int32)
        if group_id >= num_groups:
            return
        compress_abs = first_compress + group_id * compress_ratio
        p = compress_abs // compress_ratio
        write_pos = seq_start + (compress_abs - start_pos)

    token_pos = p * compress_ratio
    # The first token of a pair determines ownership, even though the
    # compressor emits at the second token. Never probe a masked page.
    if HAS_WRITE_FLOOR:
        wf = tl.load(write_floor_ptr + batch_id).to(tl.int64)
        if token_pos < wf:
            return
    block_idx = token_pos // block_size
    block_off = p % entries_per_block
    phys_block = tl.load(block_offsets_ptr + batch_id * stride_boff0 + block_idx * stride_boff1).to(tl.int64)

    if phys_block < 0:
        return

    # ---- Write to FP8 paged block cache (V4 FlashMLA sparse format) ----
    if has_fp8:
        # V4 FlashMLA sparse FP8 layout (matches C++ kernel addressing):
        #   NoPE+RoPE region: [num_blocks, entries_per_block, 576] as e4m3fn
        #     per-token: [NoPE 448 fp8 | RoPE 128 bytes (64 bf16)]
        #     token stride = 576 bytes
        #   Scales region: [num_blocks, entries_per_block, 8] as uint8
        #     per-token: [7 e8m0 scale bytes | 1 padding]
        #     located at byte offset entries_per_block * 576 within each block
        #
        # Three pointers (all views of the same underlying fp8_cache tensor):
        #   fp8_nope_rope_ptr  — e4m3fn, stride_b/stride_s for NoPE write
        #   fp8_rope_bf16_ptr  — bfloat16 view of the RoPE region
        #   fp8_scales_u8_ptr  — uint8 view of the scales region
        # Must match V4_FLASHMLA_* in dsv4/layout.py
        D_NOPE: tl.constexpr = 448
        D_ROPE: tl.constexpr = 64
        TILE_SIZE: tl.constexpr = 64
        NUM_TILES: tl.constexpr = 7
        FP8_MAX: tl.constexpr = 448.0

        fp8_elem_ty = fp8_nope_rope_ptr.dtype.element_ty
        nope_base = fp8_nope_rope_ptr + phys_block * fp8nr_stride_b + block_off * fp8nr_stride_s

        # Quantize 7 NoPE tiles
        offs_tile = tl.arange(0, TILE_SIZE)
        for tile_idx in range(NUM_TILES):
            d_base = tile_idx * TILE_SIZE
            tile_ptrs = ckv_ptr + write_pos * ckv_stride_s + (d_base + offs_tile) * ckv_stride_d
            tile_bf16 = tl.load(tile_ptrs)
            tile_f32 = tile_bf16.to(tl.float32)

            amax = tl.max(tl.abs(tile_f32), axis=0)
            ceil_log2 = tl.math.ceil(tl.math.log2(tl.maximum(amax / FP8_MAX, 1e-4)))
            scale_inv = tl.math.exp2(ceil_log2)
            quantized = (tile_f32 / scale_inv).to(fp8_elem_ty)

            nope_ptrs = nope_base + (d_base + offs_tile) * fp8nr_stride_d
            tl.store(nope_ptrs, quantized)

            # e8m0fnu scale byte: raw byte = ceil_log2 + bias(127)
            scale_byte = (ceil_log2.to(tl.int32) + 127).to(tl.uint8)
            sc_base = fp8_scales_u8_ptr + phys_block * fp8sc_stride_b + block_off * fp8sc_stride_s
            tl.store(sc_base + tile_idx * fp8sc_stride_d, scale_byte)

        # Copy RoPE dims: store 64 BF16 values via the bf16 view pointer.
        # fp8_rope_bf16_ptr is already sliced to the RoPE region
        # (bf16 view starting at D_NOPE/2=224 within each token's NoPE+RoPE),
        # so we write directly at offset 0..63.
        rope_offs_bf16 = tl.arange(0, D_ROPE)
        rope_ptrs = ckv_ptr + write_pos * ckv_stride_s + (D_NOPE + rope_offs_bf16) * ckv_stride_d
        rope_bf16 = tl.load(rope_ptrs)
        rope_base = fp8_rope_bf16_ptr + phys_block * fp8rbf16_stride_b + block_off * fp8rbf16_stride_s
        tl.store(rope_base + rope_offs_bf16 * fp8rbf16_stride_d, rope_bf16)

    # ---- Write to simple FP8 paged block cache (in-kernel BF16→FP8 quant + separate scale) ----
    if has_fp8_simple:
        # Quantize BF16 compressed_kv to FP8 e4m3fn with per-group scale, then scatter write.
        # This matches V3.2's fill_kv_cache_blocked_fp8 approach (in-kernel quantization).
        # kv_cache_ptr: [num_blocks, entries_per_block, head_dim] e4m3fn
        # kv_scale_ptr: [num_blocks, entries_per_block, 1] FP32 (1 scale per token since head_dim=group_size=128)
        FP8_MAX: tl.constexpr = 448.0
        rfp8_max: tl.constexpr = 1.0 / FP8_MAX
        fp8_elem_ty = kv_cache_ptr.dtype.element_ty

        n_tiles = head_dim // GROUP_SIZE
        for tile_idx in range(n_tiles):
            d_base = tile_idx * GROUP_SIZE
            offs_d = d_base + tl.arange(0, GROUP_SIZE)

            tile_bf16 = tl.load(ckv_ptr + write_pos * ckv_stride_s + offs_d * ckv_stride_d).to(tl.float32)
            amax = tl.max(tl.abs(tile_bf16))
            amax = tl.maximum(amax, 1e-4)
            # ue8m0: round scale to power of 2
            scale = _fast_pow2(_fast_log2_ceil(amax * rfp8_max))
            # Guard against scale=0 from subnormal amax*rfp8_max
            scale = tl.where(scale > 0, scale, _fast_pow2(-126))
            rscale = 1.0 / scale
            quantized = (tile_bf16 * rscale)
            quantized = tl.clamp(quantized, -FP8_MAX, FP8_MAX)
            quantized = quantized.to(fp8_elem_ty)

            cache_ptrs = kv_cache_ptr + phys_block * kvc_stride_b + block_off * kvc_stride_s + offs_d * kvc_stride_d
            tl.store(cache_ptrs, quantized)

            # Write scale for this group
            scale_ptrs = kv_scale_ptr + phys_block * kvs_stride_b + block_off * kvs_stride_s + tile_idx * kvs_stride_d
            tl.store(scale_ptrs, scale)


@dataclass
class _CompressedKVWriteTargets:
    kv_cache: torch.Tensor
    kv_scale_cache: torch.Tensor
    fp8_nope_rope: torch.Tensor
    fp8_rope_bf16: torch.Tensor
    fp8_scales_u8: torch.Tensor
    has_fp8: bool
    has_fp8_simple: bool


def _get_flashmla_fp8_views(fp8_cache: torch.Tensor):
    """Build typed views for the V4 FlashMLA sparse FP8 packed layout."""
    num_blocks = fp8_cache.size(0)
    entries_per_block = fp8_cache.size(1)
    d_nope = 448
    d_rope_bf16 = 64  # 64 bf16 values = 128 bytes
    nr_dim = d_nope + 2 * d_rope_bf16  # 576 bytes per token

    fp8_flat = fp8_cache.view(num_blocks, -1)
    fp8_nope_rope = fp8_flat[:, :entries_per_block * nr_dim].view(
        num_blocks, entries_per_block, nr_dim)
    fp8_nope_rope_bf16 = fp8_nope_rope.view(torch.bfloat16)
    fp8_rope_bf16 = fp8_nope_rope_bf16[:, :, d_nope // 2:]
    fp8_scales_u8 = fp8_flat[:, entries_per_block * nr_dim:].view(
        num_blocks, entries_per_block, 8).view(torch.uint8)
    return fp8_nope_rope, fp8_rope_bf16, fp8_scales_u8


def _prepare_compressed_kv_write_targets(
    compressed_kv: torch.Tensor,
    kv_cache: torch.Tensor | None,
    fp8_cache: torch.Tensor | None,
    kv_scale_cache: torch.Tensor | None,
) -> _CompressedKVWriteTargets:
    has_fp8 = fp8_cache is not None
    has_fp8_simple = kv_cache is not None and kv_cache.dtype == torch.float8_e4m3fn
    if kv_cache is not None and not has_fp8_simple:
        raise RuntimeError('V4 compressed KV kernel writes require an FP8 kv_cache. '
                           'Packed uint8 caches must be unpacked by the CUDA backend.')
    if has_fp8_simple and kv_scale_cache is None:
        raise RuntimeError('V4 simple FP8 compressed KV writes require kv_scale_cache.')
    if not has_fp8 and not has_fp8_simple:
        raise RuntimeError('V4 compressed KV writes require fp8_cache or FP8 kv_cache.')

    # Dummy tensor for disabled kernel paths. Keep its constexpr strides
    # independent of the prefill token count, otherwise Triton sees a new
    # specialization for every compressed_kv.shape[0].
    dummy = compressed_kv[:1, :16].unsqueeze(1)

    if not has_fp8_simple:
        kv_cache = dummy
        kv_scale_cache = dummy

    if has_fp8:
        fp8_nope_rope, fp8_rope_bf16, fp8_scales_u8 = _get_flashmla_fp8_views(fp8_cache)
    else:
        fp8_nope_rope = dummy
        fp8_rope_bf16 = dummy.view(torch.bfloat16)
        fp8_scales_u8 = dummy.view(torch.uint8)

    return _CompressedKVWriteTargets(
        kv_cache=kv_cache,
        kv_scale_cache=kv_scale_cache,
        fp8_nope_rope=fp8_nope_rope,
        fp8_rope_bf16=fp8_rope_bf16,
        fp8_scales_u8=fp8_scales_u8,
        has_fp8=has_fp8,
        has_fp8_simple=has_fp8_simple)


def fill_compressed_kv(
    compressed_kv: torch.Tensor,
    kv_cache: torch.Tensor | None,
    cu_q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    block_offsets: torch.Tensor,
    compress_ratio: int,
    block_size: int,
    max_seqlen_q: int,
    fp8_cache: torch.Tensor | None = None,
    kv_scale_cache: torch.Tensor | None = None,
    is_decoding: bool | None = None,
    write_floor: torch.Tensor | None = None,
):
    """Write compressed KV entries from compressed_kv into paged caches.

    After score_kv produces compressed entries at compression points
    (abs_pos = n*ratio - 1), this kernel scatters those entries into the
    block-paged FP8 caches used by decode-phase sparse attention and the
    indexer.

    When fp8_cache is provided, also writes V4 FlashMLA sparse FP8 packed entries
    directly into fp8_cache, eliminating the need for a separate Python-side
    packing step.

    When kv_scale_cache is provided alongside an FP8 kv_cache (e4m3fn dtype),
    the simple FP8 write path is used: the kernel quantizes BF16 compressed_kv
    to FP8 in-kernel and writes both data and per-group scale to the paged caches.

    == Addressing scheme ==
    The kv_cache is a paged block table:
      kv_cache: [num_blocks, entries_per_block, head_dim]
      where entries_per_block = block_size // compress_ratio.

    A compressed entry at logical position `p` (= abs_pos // ratio) maps to:
      token_pos   = p * compress_ratio          (position in original token space)
      block_idx   = token_pos // block_size      (logical block index)
      block_off   = p % entries_per_block        (slot within that block)
      phys_block  = block_offsets[batch_id, block_idx]  (physical block in kv_cache)
      write target: kv_cache[phys_block, block_off]

    == FP8 V4 FlashMLA sparse format ==
    When fp8_cache is not None, the kernel also writes to:
      fp8_cache: [num_blocks, entries_per_block, packed_dim=584]
    Per-token layout: [NoPE 448 FP8 | RoPE 128 BF16-as-bytes | 7 E8M0 scales | 1 pad]

    Args:
        compressed_kv: [S, head_dim] flat tensor with compressed results from score_kv.
            For has_fp8_simple path, this must be BF16 — the kernel quantizes to FP8 internally.
        kv_cache: optional e4m3fn split value cache. When provided, triggers
            the simple FP8 path which quantizes and writes FP8 data + scale.
        cu_q_seqlens: [B + 1] cumulative query sequence lengths.
        kv_seqlens: [B] total kv sequence lengths (history + new).
        block_offsets: [B, max_blocks] logical-to-physical block index mapping.
        compress_ratio: compression ratio (1, 2, 4 or 128).
        block_size: number of original tokens per block (e.g. 128).
        max_seqlen_q: max query seq len (used for prefill grid size).
        fp8_cache: optional [num_blocks, entries_per_block, packed_dim] FP8 cache.
        kv_scale_cache: optional [num_blocks, entries_per_block, 1] FP32 scale cache.
            Required when kv_cache is provided.
        is_decoding: optional explicit decode flag. When ``None`` (default),
            preserves the legacy ``compressed_kv.size(0) == B`` heuristic.
        write_floor: optional [B] minimum writable absolute token position per sequence.
    """
    B = kv_seqlens.size(0)
    head_dim = compressed_kv.size(-1)
    if write_floor is not None:
        if (write_floor.shape != (B,) or write_floor.dtype not in (torch.int32, torch.int64)
                or write_floor.device != compressed_kv.device):
            raise ValueError('write_floor must be an int32/int64 [B] tensor on the compressed_kv device.')
        write_floor = write_floor.contiguous()

    if is_decoding is None:
        is_decoding = compressed_kv.size(0) == B

    GROUP_SIZE = 128

    if is_decoding:
        grid = (1, B)
    else:
        num_groups = (max_seqlen_q + compress_ratio - 1) // compress_ratio
        grid = (num_groups, B)

    targets = _prepare_compressed_kv_write_targets(
        compressed_kv, kv_cache, fp8_cache, kv_scale_cache)

    _fill_compressed_kv_kernel[grid](
        compressed_kv, targets.kv_cache, cu_q_seqlens, kv_seqlens, block_offsets,
        write_floor if write_floor is not None else kv_seqlens,
        *compressed_kv.stride(),
        *targets.kv_cache.stride(),
        *block_offsets.stride(),
        targets.fp8_nope_rope,
        *targets.fp8_nope_rope.stride(),
        targets.fp8_rope_bf16,
        *targets.fp8_rope_bf16.stride(),
        targets.fp8_scales_u8,
        *targets.fp8_scales_u8.stride(),
        targets.kv_scale_cache,
        *targets.kv_scale_cache.stride(),
        head_dim=head_dim,
        compress_ratio=compress_ratio,
        block_size=block_size,
        is_decoding=is_decoding,
        has_fp8=targets.has_fp8,
        has_fp8_simple=targets.has_fp8_simple,
        HAS_WRITE_FLOOR=write_floor is not None,
        GROUP_SIZE=GROUP_SIZE,
        num_warps=4,
    )
