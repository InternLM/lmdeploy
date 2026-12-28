# Triton-Ascend batched paged compact-MLA attention (Round 2, direction
# triton_compact_mla_attention).
#
# Replaces the per-request/per-row dense gather + softmax of
# ``lmdeploy/pytorch/backends/default/mla_projection.py`` with batched Triton
# kernels plus two torch bmms:
#   - decode: a "scores" kernel (rows x heads x window-blocks) gathers the
#     paged compact records (rank512 + pos64 = 576 wide, bf16) through the E3a
#     flat record-index cache / paged block table, applies the per-position
#     FP32 key scale on the latent dot, writes masked fp32 scores; one torch
#     softmax; a "latent" kernel (rows x heads x rank-blocks) folds probs back
#     into the absorbed latent vector; a single batched value bmm.
#   - prefill: the same two kernels with a causal mask (token t attends
#     [0, t_end]) over the E2c chunked window.
# All extents are runtime args; the paged gather works for any page width
# (text page_size and concept page_size/4) because pages/scales are passed as
# flat tables and slots come from the block-table math outside the kernel.
# No host sync anywhere: graph-capture safe (kernels replay unchanged).
import torch
import triton
import triton.language as tl

_NEG = -1e30


@triton.jit
def _mla_scores_kernel(
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, out_ptr,
    stride_qa_r, stride_qa_h, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_o_r, stride_o_h, kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, MASKED: tl.constexpr, CAUSAL: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    if MASKED:
        end = tl.load(tokend_ptr + pid_r) if CAUSAL else tl.load(tokend_ptr + pid_r)
        # Skip paged gathers for lanes masked by tokend: their score is forced
        # to -1e30 below, so the loaded values are dead. Avoids issueing the
        # (often heavily repeated-slot) gather traffic for padded window lanes,
        # which dominates the concept-clock refresh-step MLA kernel time.
        active = in_win & (offs_n <= end)
    else:
        active = in_win
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    offs_lat = tl.arange(0, RANK)
    rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    qa = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    acc_lat = tl.sum(qa[None, :] * rec_lat, axis=1)
    sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h, mask=active, other=0.0)
    offs_pos = tl.arange(0, D - RANK)
    rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    acc_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
    score = (acc_lat * sc + acc_pos) * SCALE
    if MASKED:
        score = tl.where(active, score, -1e30)
    tl.store(out_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_n, score, mask=in_win)


@triton.jit
def _mla_fused_decode_kernel(
    # Phase-A fused decode (direction mla_fullchain_fusion): gather + QK +
    # per-position fp32 scale + masked online softmax + prob-weighted latent
    # accumulation in ONE kernel. Replaces _mla_scores_kernel + torch softmax +
    # _mla_latent_kernel on the decode path: no fp32 scores tensor of shape
    # [rows, heads, window] materialized, no separate full-window softmax pass,
    # and no second record gather in the latent kernel. Same math as the
    # eager/graph decode contract (per-position FP32 key scale on the latent
    # dot, fp32 softmax with the global row max via running rescale, bf16
    # latent out, masked lanes exactly 0 weight) with a different fp32
    # reduction order — online (running-max) softmax vs single-pass.
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, latent_ptr,
    stride_qa_r, stride_qa_h, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_o_r, stride_o_h,
    kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_lat = tl.arange(0, RANK)
    qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    offs_pos = tl.arange(0, D - RANK)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    end = tl.load(tokend_ptr + pid_r)
    m = float('-inf')
    l = 0.0
    acc = tl.zeros((RANK,), dtype=tl.float32)
    # Loop only over lanes < kv_len; lane n <= end (end = kv_len - 1 on the
    # decode path) is live, so within-loop masking only trims the ragged tail
    # of the last block — the first block always has lane 0 unmasked, hence a
    # finite running max (padding rows kv_len == 0 never enter the loop and
    # are zeroed by the caller, matching the eager total <= 0 branch).
    for n0 in tl.range(0, kv_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        in_win = offs_n < kv_len
        active = in_win & (offs_n <= end)
        slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
        rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
        sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h, mask=active, other=0.0)
        offs_pos = tl.arange(0, D - RANK)
        rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
        score = (s_lat * sc + s_pos) * SCALE
        score = tl.where(active, score, -1e30)
        m_new = tl.maximum(m, tl.max(score, axis=0))
        corr = tl.exp(m - m_new)
        p = tl.where(active, tl.exp(score - m_new), 0.0)
        l = l * corr + tl.sum(p, axis=0)
        acc = acc * corr + tl.sum(p[:, None] * rec_lat, axis=0)
        m = m_new
    # l == 0 only on padding rows (kv_len == 0, loop never runs): divide by a
    # safe denominator so no NaN reaches the PV bmm before the caller's
    # live-row where-mask (round2 relies on the same caller-side zeroing).
    acc = acc / tl.where(l > 0.0, l, 1.0)
    tl.store(latent_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_lat,
             acc.to(tl.bfloat16))


@triton.jit
def _mla_sk_partial_kernel(
    # Phase A-SK (direction mla_fullchain_fusion, follow-up to the negative
    # one-kernel result): split-K two-phase fused decode softmax. Phase 1
    # kernel, grid (rows, heads, window/BLOCK_N): each program handles ONE
    # window block -- gather + QK + per-position fp32 scale + mask -- and
    # reduces its block to a partial (m_blk, l_blk, acc_blk[RANK]) written to
    # a small fp32 scratch. Unlike the reverted D-split variant, nothing is
    # recomputed: the [BLOCK_N, RANK] record tile is reused for BOTH the
    # per-lane score reduction (axis=1) and the prob-weighted latent
    # accumulation (axis=0). Masked lanes contribute exactly 0 to l/acc
    # (explicit where), so fully-masked ragged-tail blocks store
    # (m=-1e30, l=0, acc=0) instead of exp(0)=1 garbage.
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, part_ptr,
    stride_qa_r, stride_qa_h, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_part_r, stride_part_h, stride_part_b,
    kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_lat = tl.arange(0, RANK)
    qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    offs_pos = tl.arange(0, D - RANK)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    end = tl.load(tokend_ptr + pid_r)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    live = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=live, other=0)
    rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                      mask=live[:, None], other=0.0).to(tl.float32)
    s_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
    sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h, mask=live, other=0.0)
    offs_pos2 = tl.arange(0, D - RANK)
    rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos2[None, :],
                      mask=live[:, None], other=0.0).to(tl.float32)
    s_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
    score = (s_lat * sc + s_pos) * SCALE
    score = tl.where(live, score, -1e30)
    m = tl.max(score, axis=0)
    p = tl.where(live, tl.exp(score - m), 0.0)
    l = tl.sum(p, axis=0)
    acc = tl.sum(p[:, None] * rec_lat, axis=0)
    base = pid_r * stride_part_r + pid_h * stride_part_h + pid_b * stride_part_b
    tl.store(part_ptr + base + offs_lat, acc)
    tl.store(part_ptr + base + RANK, m)
    tl.store(part_ptr + base + RANK + 1, l)


@triton.jit
def _mla_dyn_sk_partial_kernel(
    # Dynamic-length decode split-K phase 1. Unlike the static-window SK
    # kernel, the per-row sequence length is read from the device
    # ``kv_seqlens`` buffer inside the kernel and slots are computed from the
    # refreshed device block table on the fly. Grid is fixed by (rows, heads,
    # NUM_SPLITS), so an NPUGraph captured once replays for any sequence length
    # that fits the captured page-table width (vllm-ascend full-graph model).
    qa_ptr, blocks_ptr, pages_ptr, scales_ptr, kv_seqlens_ptr, part_ptr,
    stride_qa_r, stride_qa_h, stride_blocks_r,
    stride_pg_s, stride_sc_s, stride_sc_h,
    stride_part_r, stride_part_h, stride_part_b,
    SCALE: tl.constexpr, RANK: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, PAGE_SIZE: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_lat = tl.arange(0, RANK)
    offs_pos = tl.arange(0, D - RANK)
    qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    kv_len = tl.load(kv_seqlens_ptr + pid_r).to(tl.int32)
    total_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
    q = total_blocks // NUM_SPLITS
    r = total_blocks - q * NUM_SPLITS
    b_start = pid_s * q + tl.minimum(pid_s, r)
    b_end = b_start + q + tl.where(pid_s < r, 1, 0)
    m = -1.0e30
    l = 0.0
    acc = tl.zeros((RANK,), dtype=tl.float32)
    for blk in tl.range(b_start, b_end):
        offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        active = offs_n < kv_len
        page_cols = offs_n // PAGE_SIZE
        in_page = offs_n - page_cols * PAGE_SIZE
        block_ids = tl.load(blocks_ptr + pid_r * stride_blocks_r + page_cols,
                            mask=active, other=0)
        slot = block_ids.to(tl.int64) * PAGE_SIZE + in_page.to(tl.int64)
        rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
        sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h,
                     mask=active, other=0.0)
        rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
        score = (s_lat * sc + s_pos) * SCALE
        score = tl.where(active, score, -1.0e30)
        m_b = tl.max(score, axis=0)
        p = tl.where(active, tl.exp(score - m_b), 0.0)
        l_b = tl.sum(p, axis=0)
        acc_b = tl.sum(p[:, None] * rec_lat, axis=0)
        m_new = tl.maximum(m, m_b)
        corr = tl.exp(m - m_new)
        corr_b = tl.exp(m_b - m_new)
        l = l * corr + l_b * corr_b
        acc = acc * corr + acc_b * corr_b
        m = m_new
    base = pid_r * stride_part_r + pid_h * stride_part_h + pid_s * stride_part_b
    tl.store(part_ptr + base + offs_lat, acc)
    tl.store(part_ptr + base + RANK, m)
    tl.store(part_ptr + base + RANK + 1, l)


@triton.jit
def _mla_sk_merge_kernel(
    # Phase A-SK phase 2 kernel, grid (rows, heads): online-merge of the
    # per-block partials (standard flash-attention rescale, one pass, no
    # second record gather). Fully-masked leading partials are absorbed
    # exactly (l=0, acc=0, corr=0); all-masked rows end with l == 0 and hit
    # the same guarded divide as the fused kernel -- the caller's live-row
    # where-mask zeroes padding rows, matching the eager total <= 0 branch.
    part_ptr, latent_ptr,
    stride_part_r, stride_part_h, stride_part_b,
    stride_o_r, stride_o_h,
    nblk,
    RANK: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_lat = tl.arange(0, RANK)
    base_rh = pid_r * stride_part_r + pid_h * stride_part_h
    m = float('-inf')
    l = 0.0
    acc = tl.zeros((RANK,), dtype=tl.float32)
    for b in tl.range(0, nblk):
        base = base_rh + b * stride_part_b
        m_b = tl.load(part_ptr + base + RANK)
        l_b = tl.load(part_ptr + base + RANK + 1)
        acc_b = tl.load(part_ptr + base + offs_lat)
        m_new = tl.maximum(m, m_b)
        corr = tl.exp(m - m_new)
        corr_b = tl.exp(m_b - m_new)
        l = l * corr + l_b * corr_b
        acc = acc * corr + acc_b * corr_b
        m = m_new
    acc = acc / tl.where(l > 0.0, l, 1.0)
    tl.store(latent_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_lat,
             acc.to(tl.bfloat16))


@triton.jit
def _mla_latent_kernel(
    probs_ptr,        # [rows, heads, window] fp32 (softmax out; masked lanes exactly 0)
    idx_ptr,          # [rows, window] int64 flat slots
    pages_ptr,        # [nslots, D] bf16 records
    tokend_ptr,       # [rows] (or [rows//HEADS] if CAUSAL) int32 last attended pos
    out_ptr,          # [rows, heads, RANK] bf16 latent
    stride_p_r, stride_p_h,
    stride_idx_r,
    stride_pg_s,
    stride_o_r, stride_o_h,
    kv_len,
    RANK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    HEADS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    end = tl.load(tokend_ptr + pid_r) if CAUSAL else tl.load(tokend_ptr + pid_r)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for n0 in tl.range(0, kv_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        in_win = offs_n < kv_len
        # Lanes past tokend have exactly-0 softmax prob (and are masked in the
        # scores kernel); skip their record gather — repeated-slot gathers on
        # padded lanes dominate the concept-clock refresh-step kernel time.
        active = in_win & (offs_n <= end)
        slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
        p = tl.load(probs_ptr + pid_r * stride_p_r + pid_h * stride_p_h + offs_n,
                    mask=active, other=0.0)
        rec = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_d[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(p[:, None] * rec, axis=0)
    tl.store(out_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_d,
             acc.to(tl.bfloat16))


@triton.jit
def _mla_scores_headinner_kernel(
    # E3b head-inner reuse (direction c1_headinner_tiling_retune): grid
    # (rows, window/BLOCK_N) -- each program loads/converts the [BLOCK_N, D]
    # record tile ONCE and computes all HEADS dot products inside the program,
    # instead of HEADS programs each re-loading+converting the same record
    # tile (16x24x2048x576 bf16->fp32 converts/layer -> 16x2048x576).
    # Per-(row, head, block) fp32 math and reduction order are identical to
    # _mla_scores_kernel, so live-lane scores are bit-identical; masked lanes
    # are exactly -1e30 like the default kernel.
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, out_ptr,
    stride_qa_r, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_o_r, stride_o_h, kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    end = tl.load(tokend_ptr + pid_r)
    active = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    offs_lat = tl.arange(0, RANK)
    rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    offs_pos = tl.arange(0, D - RANK)
    rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    for h in tl.range(0, HEADS):
        qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + h * D + offs_lat).to(tl.float32)
        acc_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
        sc = tl.load(scales_ptr + slot * stride_sc_s + h * stride_sc_h, mask=active, other=0.0)
        qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + h * D + RANK + offs_pos).to(tl.float32)
        acc_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
        score = tl.where(active, (acc_lat * sc + acc_pos) * SCALE, -1e30)
        tl.store(out_ptr + pid_r * stride_o_r + h * stride_o_h + offs_n, score, mask=in_win)


@triton.jit
def _mla_latent_headinner_partial_kernel(
    # E3b head-inner latent, phase 1: grid (rows, window/BLOCK_N, rank/BLOCK_D)
    # -- record slice loaded/converted once, all HEADS prob-weighted partial
    # sums written to an fp32 scratch [rows, heads, nblk, rank]. Probs are
    # already the global-max fp32 softmax, so block partials combine LINEARLY
    # (masked lanes carry exactly 0 prob) -- the merge is a plain fp32 sum, no
    # online rescale, unlike the SK split-K scratch.
    probs_ptr, idx_ptr, pages_ptr, tokend_ptr, part_ptr,
    stride_p_r, stride_p_h, stride_idx_r, stride_pg_s,
    stride_part_r, stride_part_h, stride_part_b,
    kv_len,
    RANK: tl.constexpr, HEADS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    end = tl.load(tokend_ptr + pid_r)
    active = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    rec = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_d[None, :],
                  mask=active[:, None], other=0.0).to(tl.float32)
    base_r = pid_r * stride_part_r + pid_b * stride_part_b
    for h in tl.range(0, HEADS):
        p = tl.load(probs_ptr + pid_r * stride_p_r + h * stride_p_h + offs_n,
                    mask=active, other=0.0)
        acc = tl.sum(p[:, None] * rec, axis=0)
        tl.store(part_ptr + base_r + h * stride_part_h + offs_d, acc)


@triton.jit
def _mla_latent_headinner_dot_partial_kernel(
    # Variant P4 (measured, borderline oracle gate): same structure as
    # _mla_latent_headinner_partial_kernel but the prob-weighted latent sum for
    # ALL heads is one cube tl.dot per (hi, lo) bf16 split of the fp32 probs
    # (p ~ p_hi + p_lo), cutting the fp32 record convert + vector FMA entirely.
    # Adds ~1 bf16-ULP error class vs the fp32 vector variant -- keep OFF
    # unless the golden gate re-validates it.
    probs_ptr, idx_ptr, pages_ptr, tokend_ptr, part_ptr,
    stride_p_r, stride_p_h, stride_idx_r, stride_pg_s,
    stride_part_r, stride_part_h, stride_part_b,
    kv_len,
    RANK: tl.constexpr, HEADS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    end = tl.load(tokend_ptr + pid_r)
    active = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    rec = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_d[None, :],
                  mask=active[:, None], other=0.0)
    offs_h = tl.arange(0, 32)
    hmask = offs_h < HEADS
    p = tl.load(probs_ptr + pid_r * stride_p_r + offs_h[:, None] * stride_p_h + offs_n[None, :],
                mask=hmask[:, None] & active[None, :], other=0.0)
    p_hi = p.to(tl.bfloat16)
    p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(p_hi, rec, out_dtype=tl.float32) + tl.dot(p_lo, rec, out_dtype=tl.float32)
    base_r = pid_r * stride_part_r + pid_b * stride_part_b
    tl.store(part_ptr + base_r + offs_h[:, None] * stride_part_h + offs_d[None, :],
             acc, mask=hmask[:, None])


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

def _cdiv(a, b):
    return (a + b - 1) // b


def _validate_mla_inputs(q_all, gain, content_key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, rank, qk_dim, v_dim, heads, dtype, *,
                         block_d=None):
    """Reject unsupported device/dtype/geometry before launching MLA kernels."""
    if q_all.device.type != 'npu':
        raise ValueError('batched MLA attention requires NPU tensors.')
    if q_all.dtype != torch.bfloat16 or dtype != torch.bfloat16:
        raise ValueError('batched MLA attention requires bfloat16 q_all and dtype.')
    if q_all.dim() != 3 or q_all.shape[1] != heads:
        raise ValueError('q_all must have shape [rows, heads, qk_dim + pos_dim].')
    if heads <= 0 or rank <= 0 or qk_dim <= 0 or v_dim <= 0 or window <= 0:
        raise ValueError('batched MLA dimensions must be positive.')
    pos_dim = q_all.shape[-1] - qk_dim
    if pos_dim <= 0 or pos_dim % 64 != 0:
        raise ValueError('position width must be a positive multiple of 64.')
    if block_d is not None and (block_d <= 0 or rank % block_d != 0):
        raise ValueError('rank must be divisible by block_d.')
    if gain.dtype not in (torch.bfloat16, torch.float32) or gain.shape != (qk_dim,):
        raise ValueError('gain must be bfloat16 or float32 [qk_dim].')
    if (content_key_weight.dtype != torch.bfloat16
            or content_key_weight.shape != (heads, qk_dim, rank)):
        raise ValueError('content_key_weight must be bfloat16 [heads, qk_dim, rank].')
    if (value_weight_t.dtype != torch.bfloat16
            or value_weight_t.shape != (heads, rank, v_dim)):
        raise ValueError('value_weight_t must be bfloat16 [heads, rank, v_dim].')
    if idx.dtype != torch.int64 or idx.dim() != 2 or idx.shape[0] != q_all.shape[0] or idx.shape[1] < window:
        raise ValueError('idx must be int64 [rows, >= window].')
    if (pages_flat.dtype != torch.bfloat16 or pages_flat.dim() != 2
            or pages_flat.shape[1] < rank + pos_dim):
        raise ValueError('pages_flat must be bfloat16 [nslots, rank + pos_dim].')
    if (scales_flat.dtype != torch.float32 or scales_flat.dim() != 2
            or scales_flat.shape[0] != pages_flat.shape[0] or scales_flat.shape[1] != heads):
        raise ValueError('scales_flat must be float32 [nslots, heads].')
    if tokend.dtype != torch.int32 or tokend.dim() != 1 or tokend.shape[0] != q_all.shape[0]:
        raise ValueError('tokend must be int32 [rows].')
    # Raw pointer kernels assume unit innermost stride (outer padding slices
    # with stride(-1)==1 are supported; transposes/strided slices are not).
    if tokend.stride(0) != 1:
        raise ValueError('tokend requires contiguous row indexing (stride(0) == 1).')
    if idx.stride(-1) != 1:
        raise ValueError('idx requires unit last-dimension stride.')
    if pages_flat.stride(-1) != 1:
        raise ValueError('pages_flat requires unit last-dimension stride.')
    if scales_flat.stride(-1) != 1:
        raise ValueError('scales_flat requires unit last-dimension stride.')
    device = q_all.device
    for tensor in (gain, content_key_weight, value_weight_t, idx, pages_flat, scales_flat, tokend):
        if tensor.device != device:
            raise ValueError('all MLA kernel inputs must be on the same device.')


def _validate_dynamic_mla_inputs(q_all, gain, content_key_weight, value_weight_t, blocks,
                                pages_flat, scales_flat, kv_seqlens, rank, qk_dim, v_dim,
                                heads, dtype, page_size, num_splits, block_n):
    """Validate the dynamic-length decode graph MLA path before kernel launch."""
    if q_all.device.type != 'npu':
        raise ValueError('dynamic MLA attention requires NPU tensors.')
    if q_all.dtype != torch.bfloat16 or dtype != torch.bfloat16:
        raise ValueError('dynamic MLA attention requires bfloat16 q_all and dtype.')
    if q_all.dim() != 3 or q_all.shape[1] != heads:
        raise ValueError('q_all must have shape [rows, heads, qk_dim + pos_dim].')
    if heads <= 0 or rank <= 0 or qk_dim <= 0 or v_dim <= 0:
        raise ValueError('dynamic MLA dimensions must be positive.')
    pos_dim = q_all.shape[-1] - qk_dim
    if pos_dim <= 0 or pos_dim % 64 != 0:
        raise ValueError('position width must be a positive multiple of 64.')
    if rank & (rank - 1) != 0:
        raise ValueError('rank must be a power of two for dynamic MLA kernels.')
    if page_size <= 0 or page_size & (page_size - 1) != 0:
        raise ValueError('page_size must be a power of two.')
    if num_splits <= 0 or block_n <= 0 or block_n & (block_n - 1) != 0:
        raise ValueError('num_splits and power-of-two block_n must be positive.')
    if gain.dtype not in (torch.bfloat16, torch.float32) or gain.shape != (qk_dim,):
        raise ValueError('gain must be bfloat16 or float32 [qk_dim].')
    if content_key_weight.dtype != torch.bfloat16 or content_key_weight.shape != (heads, qk_dim, rank):
        raise ValueError('content_key_weight must be bfloat16 [heads, qk_dim, rank].')
    if value_weight_t.dtype != torch.bfloat16 or value_weight_t.shape != (heads, rank, v_dim):
        raise ValueError('value_weight_t must be bfloat16 [heads, rank, v_dim].')
    rows = q_all.shape[0]
    if (blocks.dim() != 2 or blocks.shape[0] != rows or blocks.shape[1] <= 0
            or blocks.dtype not in (torch.int32, torch.int64) or blocks.stride(-1) != 1):
        raise ValueError('blocks must be contiguous [rows, pages] int32/int64.')
    if (pages_flat.dtype != torch.bfloat16 or pages_flat.dim() != 2
            or pages_flat.shape[1] < rank + pos_dim or pages_flat.stride(-1) != 1):
        raise ValueError('pages_flat must be bfloat16 [nslots, rank + pos_dim] with unit inner stride.')
    if (scales_flat.dtype != torch.float32 or scales_flat.dim() != 2
            or scales_flat.shape[0] != pages_flat.shape[0] or scales_flat.shape[1] != heads
            or scales_flat.stride(-1) != 1):
        raise ValueError('scales_flat must be float32 [nslots, heads] with unit inner stride.')
    if (kv_seqlens.dtype != torch.int32 or kv_seqlens.dim() != 1
            or kv_seqlens.shape[0] != rows or kv_seqlens.stride(0) != 1):
        raise ValueError('kv_seqlens must be contiguous int32 [rows].')
    device = q_all.device
    for tensor in (gain, content_key_weight, value_weight_t, blocks, pages_flat,
                   scales_flat, kv_seqlens):
        if tensor.device != device:
            raise ValueError('all dynamic MLA kernel inputs must be on the same device.')


def batched_mla_attention_dynamic_decode(q_all, gain, content_key_weight, value_weight_t,
                                         blocks, pages_flat, scales_flat, kv_seqlens,
                                         scale_factor, rank, qk_dim, v_dim, heads, dtype,
                                         *, page_size, num_splits=16, block_n=16):
    """Sequence-length-independent decode MLA attention for full-graph replay.

    ``kv_seqlens`` and ``blocks`` are fixed-address device buffers refreshed by
    the decode graph fill kernel every replay; the Triton kernel reads them on
    device, so one captured NPUGraph serves any history length that fits the
    captured page-table width. Returns [rows, heads, v_dim] bf16 with padding
    rows (kv_seqlens == 0) exactly zero.
    """
    _validate_dynamic_mla_inputs(q_all, gain, content_key_weight, value_weight_t, blocks,
                                 pages_flat, scales_flat, kv_seqlens, rank, qk_dim, v_dim,
                                 heads, dtype, page_size, num_splits, block_n)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()
    part = q_all.new_empty((rows, heads, num_splits, rank + 2), dtype=torch.float32)
    _mla_dyn_sk_partial_kernel[(rows, heads, num_splits)](
        qa, blocks, pages_flat, scales_flat, kv_seqlens, part,
        qa.stride(0), qa.stride(1), blocks.stride(0),
        pages_flat.stride(0), scales_flat.stride(0), scales_flat.stride(1),
        part.stride(0), part.stride(1), part.stride(2),
        SCALE=scale_factor, RANK=rank, D=d, BLOCK_N=block_n, PAGE_SIZE=page_size,
        NUM_SPLITS=num_splits, num_warps=4)
    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    _mla_sk_merge_kernel[(rows, heads)](
        part, latent, part.stride(0), part.stride(1), part.stride(2),
        latent.stride(0), latent.stride(1), num_splits, RANK=rank, num_warps=4)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
    return torch.where(live, out, torch.zeros_like(out))


def batched_mla_attention_fused_decode(q_all, gain, content_key_weight, value_weight_t, idx,
                                       pages_flat, scales_flat, tokend, window, scale_factor,
                                       rank, qk_dim, v_dim, heads, dtype, *, block_n=16):
    """Phase-A fused decode attention: same pre-ops (bf16 q_scaled/absorbed
    golden contract) and same PV bmm as ``batched_mla_attention``, but the
    middle (record gather + QK + per-position scale + mask + softmax + latent
    fold) runs as ONE online-softmax kernel instead of scores kernel + torch
    softmax + latent kernel. Returns [rows, heads, v_dim] bf16."""
    _validate_mla_inputs(q_all, gain, content_key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, rank, qk_dim, v_dim, heads, dtype)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()
    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    grid = (rows, heads)
    _mla_fused_decode_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, latent,
        qa.stride(0), qa.stride(1), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        latent.stride(0), latent.stride(1), window,
        SCALE=scale_factor, RANK=rank, D=d, BLOCK_N=block_n, num_warps=4)
    return torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)


def batched_mla_attention_sk_decode(q_all, gain, content_key_weight, value_weight_t, idx,
                                    pages_flat, scales_flat, tokend, window, scale_factor,
                                    rank, qk_dim, v_dim, heads, dtype, *, block_n=32):
    """Phase A-SK split-K two-phase fused decode attention: same pre-ops
    (bf16 q_scaled/absorbed golden contract) and same PV bmm as
    ``batched_mla_attention``, but the middle (record gather + QK + scale +
    mask + softmax + latent fold) runs as TWO kernels -- phase 1 computes
    per-window-block partial (m, l, acc) at round2's scores-kernel parallelism
    (grid rows x heads x window/BLOCK_N) and phase 2 merges the partials
    online (grid rows x heads). Removes the [rows, heads, window] fp32 scores
    round-trip and the latent kernel's second record gather; no serial
    window loop (the negative one-kernel variant's bottleneck). Returns
    [rows, heads, v_dim] bf16."""
    _validate_mla_inputs(q_all, gain, content_key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, rank, qk_dim, v_dim, heads, dtype)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()
    nblk = _cdiv(window, block_n)
    part = q_all.new_empty((rows, heads, nblk, rank + 2), dtype=torch.float32)
    grid = (rows, heads, nblk)
    _mla_sk_partial_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, part,
        qa.stride(0), qa.stride(1), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        part.stride(0), part.stride(1), part.stride(2), window,
        SCALE=scale_factor, RANK=rank, D=d, BLOCK_N=block_n, num_warps=4)
    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    _mla_sk_merge_kernel[(rows, heads)](
        part, latent,
        part.stride(0), part.stride(1), part.stride(2),
        latent.stride(0), latent.stride(1), nblk,
        RANK=rank, num_warps=4)
    return torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)


def batched_mla_attention(q_all, gain, content_key_weight, value_weight_t, idx,
                          pages_flat, scales_flat, tokend, window, scale_factor,
                          rank, qk_dim, v_dim, heads, dtype, *, causal=False,
                          block_n_scores=32, block_n_latent=64, block_d=128):
    """Batched compact-MLA attention over rows (decode rows or prefill tokens).

    q_all      [rows, heads, qk_dim + pos_dim] bf16
    gain       [qk_dim] fp32 k-content norm gain
    content_key_weight [heads, qk_dim, rank] bf16
    value_weight_t     [heads, rank, v_dim] bf16 (kv_up value part transposed)
    idx        [rows, window] int64 flat record slots (invalid lanes -> slot 0)
    pages_flat [nslots, rank + pos_dim] bf16 records (latent|pos layout)
    scales_flat[nslots, heads] fp32 per-position key scales
    tokend     [rows] int32 last attended position (decode: kv_seqlens-1;
               prefill causal: history + token index); lanes past it masked
    Returns [rows, heads, v_dim] bf16.

    Numerics: q_scaled/absorbed keep the eager bf16 quantization (golden
    contract); inside the kernels fp32 score accumulation per (row, head,
    block), one whole-window torch softmax and fp32 prob-weighted latent
    accumulation — same semantics as the eager path (whole-window fp32
    softmax), different fp32 reduction order only (non-bit-exact, fp64-oracle
    gated like E2c)."""
    _validate_mla_inputs(q_all, gain, content_key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, rank, qk_dim, v_dim, heads, dtype,
                         block_d=block_d)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    dev = q_all.device
    # Golden contract (M0 eager ``_attend_compact_decode``/``_graph``): keep the
    # eager bf16 quantization of q_scaled and the absorbed latent. Rounding
    # q_scaled/absorbed to bf16 twice is part of the reference numerics —
    # computing them in fp32 here (skipping the quantization) shifted every
    # qa element by up to ~4.5e-3, left ~half of the bf16 attention output
    # elements off by 1 ULP vs eager, and cascaded into the golden real-b1
    # 4092->4030 top-1 regression. So: bf16 * bf16 -> bf16, bf16 bmm -> bf16,
    # and only then one .float() for the score dot.
    q_scaled = q_all[:, :, :qk_dim] * gain
    # [heads, rows, qk] @ [heads, qk, rank] -> [heads, rows, rank]
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()

    scores = q_all.new_empty((rows, heads, window), dtype=torch.float32)
    grid = (rows, heads, _cdiv(window, block_n_scores))
    _mla_scores_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, scores,
        qa.stride(0), qa.stride(1), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        scores.stride(0), scores.stride(1), window,
        SCALE=scale_factor, RANK=rank, HEADS=heads, D=d,
        BLOCK_N=block_n_scores, MASKED=True, CAUSAL=causal, num_warps=4)
    probs = torch.softmax(scores, dim=-1)

    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    grid2 = (rows, heads, rank // block_d)
    _mla_latent_kernel[grid2](
        probs, idx, pages_flat, tokend, latent,
        probs.stride(0), probs.stride(1), idx.stride(0), pages_flat.stride(0),
        latent.stride(0), latent.stride(1), window,
        RANK=rank, BLOCK_D=block_d, BLOCK_N=block_n_latent,
        CAUSAL=causal, HEADS=heads, num_warps=4)
    # [heads, rows, rank] @ [heads, rank, v_dim] -> [heads, rows, v_dim]
    # (bf16 x bf16 like the eager per-row matmul; NPU bmm accumulates fp32)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    return out


def batched_mla_attention_headinner(q_all, gain, content_key_weight, value_weight_t, idx,
                                    pages_flat, scales_flat, tokend, window, scale_factor,
                                    rank, qk_dim, v_dim, heads, dtype, *, variant=3,
                                    block_n_scores=32, block_n_latent=64, block_d=128):
    """E3b head-inner decode attention (direction c1_headinner_tiling_retune):
    same pre-ops (bf16 q_scaled/absorbed golden contract), same torch
    whole-window fp32 softmax and same PV bmm as ``batched_mla_attention``,
    but the record tile is loaded/converted once per (row, window-block) and
    all 24 heads are computed inside that program (scores), and the prob-
    weighted latent partials share one record slice across heads with a
    linear fp32 block sum (latent).

    variant=3: fp32 vector latent partials (bit-identical error class to the
    default latent kernel on tested shapes -- measured max|diff| 0.0 vs
    default bf16 latent, fp64-oracle gate PASS).
    variant=4: cube hi/lo bf16 PV dot (measured ~2x faster than variant=3,
    but ~1 bf16 ULP vs default / borderline oracle gate -- keep OFF by
    default, requires a fresh golden gate before use).

    Decode (non-causal) only, like the fused/SK variants. Returns
    [rows, heads, v_dim] bf16."""
    _validate_mla_inputs(q_all, gain, content_key_weight, value_weight_t, idx, pages_flat,
                         scales_flat, tokend, window, rank, qk_dim, v_dim, heads, dtype,
                         block_d=block_d)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()

    scores = q_all.new_empty((rows, heads, window), dtype=torch.float32)
    grid = (rows, _cdiv(window, block_n_scores))
    _mla_scores_headinner_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, scores,
        qa.stride(0), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        scores.stride(0), scores.stride(1), window,
        SCALE=scale_factor, RANK=rank, HEADS=heads, D=d,
        BLOCK_N=block_n_scores, num_warps=4)
    probs = torch.softmax(scores, dim=-1)

    nblk = _cdiv(window, block_n_latent)
    part = q_all.new_empty((rows, heads, nblk, rank), dtype=torch.float32)
    grid2 = (rows, nblk, rank // block_d)
    partial_kernel = (_mla_latent_headinner_partial_kernel if variant == 3
                      else _mla_latent_headinner_dot_partial_kernel)
    partial_kernel[grid2](
        probs, idx, pages_flat, tokend, part,
        probs.stride(0), probs.stride(1), idx.stride(0), pages_flat.stride(0),
        part.stride(0), part.stride(1), part.stride(2), window,
        RANK=rank, HEADS=heads, BLOCK_N=block_n_latent, BLOCK_D=block_d, num_warps=4)
    # Probs are the global-max fp32 softmax: masked lanes carry exactly 0, so
    # window-block partials combine linearly (plain fp32 sum, no rescale).
    latent = part.sum(dim=2).to(dtype)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    return out
