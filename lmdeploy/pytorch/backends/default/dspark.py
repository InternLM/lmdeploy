# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-PyTorch reference implementation of DeepSeek-V4.1 DSpark operators."""
from __future__ import annotations

import torch

from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_D_ROPE,
    V4_FLASHMLA_NUM_TILES,
    V4_FLASHMLA_TILE_SIZE,
    V4_PACKED_TOKEN_DIM,
)

from ..dspark import DSparkOpsImpl

_VOCAB_ID_BITS = 24
_VOCAB_ID_MASK = (1 << _VOCAB_ID_BITS) - 1


def _pack_window_tokens_fp8_ref(
    kv_tokens: torch.Tensor,
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    positions: torch.Tensor,
    *,
    dst2_cache: torch.Tensor | None = None,
    slot2: torch.Tensor | None = None,
    positions2: torch.Tensor | None = None,
) -> None:
    """Exact pure-PyTorch reference matching ``v4_pack_window.py`` split
    584-byte layout."""
    num_tokens = kv_tokens.size(0)
    if num_tokens == 0:
        return

    def _pack_one(cache_t: torch.Tensor, slot_t: torch.Tensor, pos_t: torch.Tensor) -> None:
        num_slots, ring_cap, _ = cache_t.shape
        nope_rope_stride = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE  # 576
        flat = cache_t.view(torch.uint8).view(num_slots, ring_cap * V4_PACKED_TOKEN_DIM)
        nope_rope = flat[:, : ring_cap * nope_rope_stride].view(num_slots, ring_cap, nope_rope_stride)
        nope_view = nope_rope[:, :, :V4_FLASHMLA_D_NOPE].view(torch.float8_e4m3fn)
        rope_view = nope_rope[:, :, V4_FLASHMLA_D_NOPE:].view(torch.bfloat16)
        scale_view = flat[:, ring_cap * nope_rope_stride :].view(num_slots, ring_cap, 8)

        valid = (slot_t >= 0) & (pos_t >= 0)
        if not bool(valid.any().item()):
            return
        v_slot = slot_t[valid].long()
        v_pos = pos_t[valid].long()
        v_kv = kv_tokens[valid]

        rope_view[v_slot, v_pos] = v_kv[:, V4_FLASHMLA_D_NOPE:].to(torch.bfloat16)
        nope = v_kv[:, :V4_FLASHMLA_D_NOPE].float().view(-1, V4_FLASHMLA_NUM_TILES, V4_FLASHMLA_TILE_SIZE)
        amax = nope.abs().amax(dim=-1)
        scale_inv = (amax / 448.0).clamp_min(1e-4)
        ceil_log2 = torch.ceil(torch.log2(scale_inv))
        scale_inv = torch.exp2(ceil_log2)
        scale_bytes = (ceil_log2.to(torch.int32) + 127).clamp(0, 255).to(torch.uint8)
        quantized = (nope / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(-1, V4_FLASHMLA_D_NOPE)
        nope_view[v_slot, v_pos] = quantized
        scale_view[v_slot, v_pos, :V4_FLASHMLA_NUM_TILES] = scale_bytes
        scale_view[v_slot, v_pos, V4_FLASHMLA_NUM_TILES] = 0

    _pack_one(window_state_fp8, slot, positions)
    if dst2_cache is not None and slot2 is not None and positions2 is not None:
        _pack_one(dst2_cache, slot2, positions2)


def _unpack_window_tokens_fp8_ref(window_state_fp8: torch.Tensor) -> torch.Tensor:
    """Dequantize split 584-byte FP8 window cache ``[S, R, 584]`` to ``[S, R,
    512]`` FP32."""
    num_slots, ring_cap, _ = window_state_fp8.shape
    nope_rope_stride = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE
    flat = window_state_fp8.view(torch.uint8).view(num_slots, ring_cap * V4_PACKED_TOKEN_DIM)
    nope_rope = flat[:, : ring_cap * nope_rope_stride].view(num_slots, ring_cap, nope_rope_stride)
    nope_fp8 = nope_rope[:, :, :V4_FLASHMLA_D_NOPE].view(torch.float8_e4m3fn).float()
    rope_bf16 = nope_rope[:, :, V4_FLASHMLA_D_NOPE:].view(torch.bfloat16).float()
    scale_u8 = flat[:, ring_cap * nope_rope_stride :].view(num_slots, ring_cap, 8)[:, :, :V4_FLASHMLA_NUM_TILES]
    scales = torch.exp2(scale_u8.to(torch.float32) - 127.0)
    nope = (nope_fp8.view(num_slots, ring_cap, V4_FLASHMLA_NUM_TILES, V4_FLASHMLA_TILE_SIZE) * scales.unsqueeze(-1))
    nope = nope.reshape(num_slots, ring_cap, V4_FLASHMLA_D_NOPE)
    return torch.cat([nope, rope_bf16], dim=-1)


def _pack_scores_argmax_i64(scores: torch.Tensor, vocab_start: int) -> torch.Tensor:
    """Pack per-row max FP32 score and left-most global token ID into non-
    negative int64."""
    s = scores.to(torch.float32)
    s = torch.where(s == 0.0, torch.zeros_like(s), s)
    is_nan = torch.isnan(s)
    i = s.view(torch.int32)
    ord_i64 = torch.where(i < 0, (~i).to(torch.int64), i.to(torch.int64) + 0x80000000)
    ord_i64 = torch.where(is_nan, torch.zeros_like(ord_i64), ord_i64)
    offs = torch.arange(s.size(-1), dtype=torch.int64, device=s.device)
    inv_id = _VOCAB_ID_MASK - (int(vocab_start) + offs)
    packed = (ord_i64 << _VOCAB_ID_BITS) | inv_id.unsqueeze(0)
    return packed.max(dim=-1).values


class DefaultDSparkOpsImpl(DSparkOpsImpl):
    """Pure-PyTorch fallback implementation of DSpark operators."""

    supports_triton_kernels = False
    decode_graph_staging = None

    pack_window_tokens_fp8 = staticmethod(_pack_window_tokens_fp8_ref)
    unpack_window_tokens_fp8_ref = staticmethod(_unpack_window_tokens_fp8_ref)

    def draft_sparse_attention_ref(
        self,
        q_flat: torch.Tensor,
        window_state_fp8: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        attn_sink: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Reference FP32 sparse attention with ``attn_sink`` matching
        ``meta/inference/model.py``."""
        total_q, num_heads, head_dim = q_flat.shape
        kv_flat = _unpack_window_tokens_fp8_ref(window_state_fp8).reshape(-1, head_dim)
        idx_2d = indices[:, 0, :].long()
        k_width = idx_2d.size(1)
        col_offs = torch.arange(k_width, device=q_flat.device).unsqueeze(0)
        valid = (idx_2d >= 0) & (col_offs < topk_len.unsqueeze(1).long())
        safe_idx = idx_2d.clamp(0, max(kv_flat.size(0) - 1, 0))
        kv = kv_flat.index_select(0, safe_idx.reshape(-1)).view(total_q, k_width, head_dim)

        scores = torch.einsum('thd,tkd->thk', q_flat.float(), kv) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(1), float('-inf'))
        sink = attn_sink.float().view(1, num_heads, 1).expand(total_q, num_heads, 1)
        all_scores = torch.cat([scores, sink], dim=-1)
        probs = torch.softmax(all_scores, dim=-1)[..., :-1]
        out = torch.einsum('thk,tkd->thd', probs, kv).to(q_flat.dtype)
        any_valid = valid.any(dim=-1, keepdim=True).unsqueeze(-1)
        return torch.where(any_valid, out, torch.zeros_like(out))

    def build_draft_sparse_indices(
        self,
        history_lengths: torch.Tensor,
        slot: torch.Tensor,
        query_len: int,
        window_size: int,
        ring_capacity: int,
        *,
        flashmla_pad_len: int = 1,
        block: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build reference PyTorch sparse ring indices for DSpark draft
        queries."""
        bsz = int(history_lengths.numel())
        total_q = bsz * query_len
        padded_topk = ((window_size + query_len + block - 1) // block) * block
        device = history_lengths.device
        if total_q == 0:
            return (
                torch.full((0, 1, padded_topk), -1, dtype=torch.int32, device=device),
                torch.empty((0,), dtype=torch.int32, device=device),
            )
        offs = torch.arange(padded_topk, dtype=torch.int64, device=device).unsqueeze(0)
        hist = history_lengths.to(dtype=torch.int64).clamp_min(0)
        sid = slot.to(dtype=torch.int64)
        win_len = hist.clamp_max(window_size)
        first_abs = hist - win_len
        total_k = win_len + query_len
        in_a = offs < win_len.unsqueeze(1)
        in_b = (offs >= win_len.unsqueeze(1)) & (offs < total_k.unsqueeze(1))
        ring_a = (first_abs.unsqueeze(1) + offs) % window_size
        ring_b = window_size + (offs - win_len.unsqueeze(1))
        row = torch.where(in_a, ring_a, ring_b)
        phys = sid.unsqueeze(1) * ring_capacity + row
        valid = (sid >= 0).unsqueeze(1) & (in_a | in_b)
        per_batch_idx = torch.where(valid, phys, torch.full_like(phys, -1)).to(torch.int32)
        per_batch_len = torch.where(sid < 0, torch.full_like(total_k, flashmla_pad_len), total_k).to(torch.int32)
        indices = per_batch_idx.repeat_interleave(query_len, dim=0).unsqueeze(1).contiguous()
        topk_len = per_batch_len.repeat_interleave(query_len, dim=0).contiguous()
        return indices, topk_len

    def prepare_ctx_meta(
        self,
        history_lengths: torch.Tensor,
        q_seqlens: torch.Tensor,
        accepted_lengths: torch.Tensor,
        state_ids: torch.Tensor,
        target_pos: torch.Tensor | None,
        total_tokens: int,
        cap_tokens: int,
        eff_max_q: int,
        window_size: int,
        out_pos: torch.Tensor,
        out_slot: torch.Tensor,
        out_ring: torch.Tensor,
    ) -> None:
        """Build reference PyTorch metadata for DSpark context
        materialization."""
        del eff_max_q
        bsz = int(q_seqlens.numel())
        device = q_seqlens.device
        q_l = q_seqlens.long()
        acc_l = accepted_lengths.long().clamp_min(0)
        hist_l = history_lengths.long()
        slot_l = state_ids.long()
        cu_q = torch.zeros((bsz + 1,), dtype=torch.long, device=device)
        if bsz > 0:
            torch.cumsum(q_l, dim=0, out=cu_q[1:])
        tok_seq = torch.repeat_interleave(
            torch.arange(bsz, dtype=torch.long, device=device), q_l, output_size=total_tokens
        )
        local_pos = torch.arange(total_tokens, dtype=torch.long, device=device) - cu_q.index_select(0, tok_seq)
        pos_1d = (
            target_pos.reshape(-1).long()
            if target_pos is not None
            else hist_l.index_select(0, tok_seq) + local_pos
        )
        tok_slot_raw = slot_l.index_select(0, tok_seq)
        tok_acc = acc_l.index_select(0, tok_seq)
        valid_tok = (tok_slot_raw >= 0) & (local_pos < tok_acc)
        neg = torch.full_like(pos_1d, -1)
        out_pos[:total_tokens].copy_(pos_1d)
        out_slot[:total_tokens].copy_(torch.where(valid_tok, tok_slot_raw, neg))
        out_ring[:total_tokens].copy_(torch.where(valid_tok, torch.remainder(pos_1d, window_size), neg))
        if cap_tokens > total_tokens:
            out_pos[total_tokens:cap_tokens].zero_()
            out_slot[total_tokens:cap_tokens].fill_(-1)
            out_ring[total_tokens:cap_tokens].fill_(-1)

    def fused_add_argmax_vocab_i64(
        self,
        local_base: torch.Tensor,
        local_bias: torch.Tensor,
        vocab_start: int,
        valid_local_v: int,
    ) -> torch.Tensor:
        """Compute reference sharded Markov logit addition and vocab argmax."""
        batch_size = int(local_base.size(0))
        device = local_base.device
        if batch_size == 0 or valid_local_v <= 0:
            return torch.zeros((batch_size,), dtype=torch.int64, device=device)
        return _pack_scores_argmax_i64(local_base[:, :valid_local_v] + local_bias[:, :valid_local_v], vocab_start)

    def sharded_row_max(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Compute reference per-row FP32 max of sharded Markov logits."""
        batch = out.numel()
        if batch == 0:
            return out
        if valid <= 0:
            out.fill_(-torch.inf)
            return out
        logits = base[:, :valid].float() + bias[:, :valid].float()
        logits = torch.where(torch.isnan(logits), torch.full_like(logits, -torch.inf), logits)
        out.copy_(logits.max(dim=-1).values)
        return out

    def sharded_gumbel_draw(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        temp: torch.Tensor,
        greedy: torch.Tensor | None,
        packed: torch.Tensor,
        z: torch.Tensor | None,
        maximum: torch.Tensor | None,
        mass: torch.Tensor | None,
        seed: int,
        counter: int,
        step: int,
        start: int,
        valid: int,
        shard: int,
        steps: int,
        row_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run reference PyTorch Gumbel-max sampling on sharded Markov
        logits."""
        batch = packed.numel()
        if batch == 0 or valid <= 0:
            packed.zero_()
            if z is not None:
                maximum[:, step].fill_(-torch.inf)
                mass[:, step].zero_()
            return packed
        logits = base[:, :valid].float() + bias[:, :valid].float()
        logits = torch.where(torch.isnan(logits), torch.full_like(logits, -torch.inf), logits)
        shift = logits.max(dim=-1).values if row_max is None else row_max.float()
        shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
        logits = logits - shift.unsqueeze(-1)
        t_val = temp.float().clamp_min(1e-5).unsqueeze(-1)
        scaled = logits / t_val
        if z is not None:
            z_view = z.view(batch, steps, shard)
            z_view[:, step, :valid].copy_(scaled)
            row_max = scaled.max(dim=-1).values
            origin = torch.where(torch.isneginf(row_max), torch.zeros_like(row_max), row_max)
            row_mass = torch.exp(scaled - origin.unsqueeze(-1)).sum(dim=-1)
            maximum[:, step].copy_(row_max)
            mass[:, step].copy_(row_mass)
        gen = torch.Generator(device='cpu')
        gen.manual_seed((int(seed) ^ (int(counter) * 0x9E3779B97F4A7C15) ^ int(start)) & 0xFFFFFFFFFFFFFFFF)
        u = torch.empty((batch, valid), dtype=torch.float32).uniform_(1e-7, 1.0 - 5.960464477539063e-8, generator=gen)
        u = u.to(device=scaled.device)
        score = scaled - torch.log(-torch.log(u))
        if greedy is not None:
            score = torch.where(greedy.unsqueeze(-1), logits, score)
        packed.copy_(_pack_scores_argmax_i64(score, start))
        return packed

    def sharded_normalize(
        self,
        z: torch.Tensor,
        maximum: torch.Tensor,
        mass: torch.Tensor,
        shard: int,
        valid: int,
        total_rows: int,
    ) -> None:
        """Normalize sharded draft probabilities using reference PyTorch
        ops."""
        z_2d = z.view(total_rows, shard)
        max_col = maximum.reshape(total_rows, 1)
        mass_col = mass.reshape(total_rows, 1)
        if valid > 0:
            z_2d[:, :valid].copy_(torch.exp(z_2d[:, :valid] - max_col) / mass_col)
        if valid < shard:
            z_2d[:, valid:].zero_()

    def assign_draft_token_budget(
        self,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        capacities: torch.Tensor,
        draft_budget: int,
        survival_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assign per-request AV draft capacities using reference PyTorch
        ops."""
        del survival_scratch
        num_reqs = int(idx_mapping.numel())
        if num_reqs == 0:
            return capacities
        if draft_budget <= 0:
            capacities.zero_()
            return capacities
        num_steps = int(confidence_probs.size(1))
        rows = confidence_probs.float().index_select(0, idx_mapping.long()).nan_to_num(nan=0.0).clamp(0.0, 1.0)
        surv = torch.cumprod(rows, dim=1)
        steps = torch.arange(num_steps, device=rows.device).unsqueeze(0)
        eligible = steps < capacities.unsqueeze(1)
        surv_bits = torch.where(eligible, surv.view(torch.int32), torch.full_like(surv, -1, dtype=torch.int32))
        flat_bits = surv_bits.reshape(-1)
        # Stable row-major ordering admits earlier rows first on equal survival.
        ranked = flat_bits.argsort(descending=True, stable=True)[:draft_budget]
        chosen = torch.zeros_like(flat_bits)
        chosen.scatter_(0, ranked, 1)
        capacities.copy_((chosen.view_as(eligible) * eligible).sum(dim=1))
        return capacities

    def pack_layout(
        self,
        caps: torch.Tensor,
        width: int,
        total: int,
        dense: torch.Tensor | None = None,
        packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build reference PyTorch AV packed verification tensors and token
        IDs."""
        batch = int(caps.numel())
        device = caps.device
        verified = caps.long()
        q_seqlens = verified + 1
        offsets = torch.zeros(batch + 1, dtype=torch.long, device=device)
        if batch > 0:
            torch.cumsum(q_seqlens, dim=0, out=offsets[1:])
        tokens = torch.arange(total, device=device)
        rows = torch.searchsorted(offsets[1:], tokens, right=True)
        columns = tokens - offsets.index_select(0, rows)
        cols = torch.arange(width, device=device)
        restore = offsets[:-1, None] + torch.minimum(cols, verified[:, None])
        if dense is not None and packed is not None:
            packed.view(-1).copy_(dense[rows, columns])
        return verified, q_seqlens, offsets, rows, columns, restore
