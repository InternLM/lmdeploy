# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch reference implementation for Qwen4 QSA attention."""

import math
from collections.abc import Mapping

import torch

from ..qsa import (
    DefaultQSAAttentionMetaBuilder,
    QSAAttentionBuildSpec,
    QSAAttentionImpl,
    Qwen4AttentionMetadata,
    unpack_qsa_block_caches,
)

# Signed E2M1 codebook: codes 0..7 are positive, codes 8..15 carry sign bit 1.
_NVFP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _quantize_nvfp4(values: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., head_dim]`` into ``[..., head_dim // 2 + head_dim // 16]``
    uint8 NVFP4."""
    head_dim = values.size(-1)
    fp32 = values.to(torch.float32)
    groups = fp32.reshape(*fp32.shape[:-1], head_dim // 16, 16)
    magnitude = groups.abs()
    safe_mag = torch.where(magnitude == magnitude, magnitude, torch.full_like(magnitude, float('inf')))
    amax = safe_mag.amax(dim=-1)
    scale = (amax * (1.0 / 6.0)).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
    scale_raw = scale.view(torch.uint8)
    scale_bytes = torch.where(amax < float('inf'), scale_raw, torch.full_like(scale_raw, 0x7F))

    # Round-to-nearest-even E2M1 quantization against scaled FP32 midpoints.
    s = scale.to(torch.float32).unsqueeze(-1)
    code = (
        (magnitude > 0.25 * s).to(torch.int32)
        + (magnitude >= 0.75 * s).to(torch.int32)
        + (magnitude > 1.25 * s).to(torch.int32)
        + (magnitude >= 1.75 * s).to(torch.int32)
        + (magnitude > 2.5 * s).to(torch.int32)
        + (magnitude >= 3.5 * s).to(torch.int32)
        + (magnitude > 5.0 * s).to(torch.int32)
    )
    sign = (groups.view(torch.int32) >> 31) & 1
    nibbles = (code | (sign << 3)).reshape(*fp32.shape[:-1], head_dim // 2, 2)
    data_bytes = (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.uint8)
    return torch.cat((data_bytes, scale_bytes), dim=-1)


def _store_nvfp4(cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Quantize and store ``[tokens, kv_heads, head_dim]`` into a paged NVFP4
    cache."""
    if rows.size(0) == 0:
        return
    num_pages, page_size = cache.size(0), cache.size(1)
    total_slots = num_pages * page_size
    valid = (slots >= 0) & (slots < total_slots)
    if not valid.any():
        return
    valid_slots = slots[valid].to(torch.long)
    packed = _quantize_nvfp4(rows[valid])
    cache[valid_slots // page_size, valid_slots % page_size] = packed


def _dequantize_nvfp4(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Dequantize packed ``[..., head_dim // 2 + head_dim // 16]`` uint8 NVFP4
    to FP32."""
    data_dim = head_dim // 2
    data_bytes, scale_bytes = packed.split((data_dim, head_dim // 16), dim=-1)
    lo = (data_bytes & 0x0F).to(torch.long)
    hi = ((data_bytes >> 4) & 0x0F).to(torch.long)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], head_dim // 16, 16)
    lut = _NVFP4_E2M1_LUT.to(device=packed.device)
    vals = lut[nibbles]
    scales = scale_bytes.contiguous().view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    return (vals * scales).reshape(*packed.shape[:-1], head_dim)


def _update_index_cache_ref(
    pending: torch.Tensor,
    compressed: torch.Tensor,
    raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    slots: torch.Tensor,
    token_to_request: torch.Tensor,
    query_starts: torch.Tensor,
    page_size: int,
    ratio: int,
) -> None:
    """Update per-page pending open groups and completed E4M3 compressed index
    keys."""
    if raw.size(0) == 0:
        return
    num_pages = compressed.size(0)
    total_slots = num_pages * page_size
    idx_head_dim = raw.size(1)
    rope_half = cos.size(1) // 2
    pending_width = (ratio - 1) * idx_head_dim + 2 * rope_half
    if pending.shape != (num_pages, 1, pending_width):
        raise ValueError('Qwen4 index cache requires one pending group per page.')

    raw_pend = raw.to(pending.dtype)
    cos_pend = cos.to(pending.dtype)
    sin_pend = sin.to(pending.dtype)

    # Phase 1: close every completed group while existing pending entries remain intact.
    valid = (slots >= 0) & (slots < total_slots)
    close_mask = valid & ((slots % ratio) == (ratio - 1))
    if close_mask.any():
        close_rows = torch.nonzero(close_mask, as_tuple=False).squeeze(-1)
        close_slots = slots[close_rows].to(torch.long)
        close_pages = close_slots // page_size
        close_groups = (close_slots % page_size) // ratio
        req = token_to_request[close_rows].to(torch.long)
        q_start = query_starts[req].to(torch.long)
        group_start = close_rows - (ratio - 1)
        members = torch.arange(ratio, device=raw.device, dtype=torch.long)
        input_rows = group_start[:, None] + members[None, :]
        from_raw = input_rows >= q_start[:, None]

        safe_rows = input_rows.clamp(min=0, max=raw.size(0) - 1)
        raw_keys = raw_pend[safe_rows]
        if ratio > 1:
            pend_raw = pending[close_pages, 0, :(ratio - 1) * idx_head_dim].view(
                close_rows.numel(), ratio - 1, idx_head_dim)
            pend_keys = torch.cat((pend_raw, raw_keys[:, -1:]), dim=1)
        else:
            pend_keys = raw_keys
        keys = torch.where(from_raw.unsqueeze(-1), raw_keys, pend_keys).to(torch.float32)

        pooled = (keys.sum(dim=1) / ratio).to(torch.bfloat16).to(torch.float32)
        inv_rms = torch.rsqrt((pooled * pooled).mean(dim=-1, keepdim=True) + eps)
        normalized = (pooled * inv_rms * norm_weight.to(torch.float32)).to(torch.bfloat16)

        use_raw_rope = group_start >= q_start
        rope_off = (ratio - 1) * idx_head_dim
        rope_pend = pending[close_pages, 0, rope_off:]
        pend_cos = rope_pend[:, :rope_half]
        pend_sin = rope_pend[:, rope_half:2 * rope_half]
        safe_gs = group_start.clamp(min=0, max=cos.size(0) - 1)
        c_half = torch.where(use_raw_rope.unsqueeze(-1), cos_pend[safe_gs, :rope_half], pend_cos).to(torch.float32)
        s_half = torch.where(use_raw_rope.unsqueeze(-1), sin_pend[safe_gs, :rope_half], pend_sin).to(torch.float32)

        norm_f32 = normalized.to(torch.float32)
        x1 = norm_f32[:, :rope_half]
        x2 = norm_f32[:, rope_half:2 * rope_half]
        rot_lo = x1 * c_half - x2 * s_half
        rot_hi = x2 * c_half + x1 * s_half
        rotated = torch.cat((rot_lo, rot_hi, norm_f32[:, 2 * rope_half:]), dim=-1)
        compressed[close_pages, close_groups] = rotated.to(torch.bfloat16).to(compressed.dtype)

    # Phase 2: write the trailing open group for each request into its page pending scratch.
    num_requests = query_starts.numel() - 1
    rope_off = (ratio - 1) * idx_head_dim
    query_starts_list = query_starts.tolist()
    slots_list = slots.tolist()
    for req_idx in range(num_requests):
        first = query_starts_list[req_idx]
        last = query_starts_list[req_idx + 1] - 1
        if last < first:
            continue
        last_slot = slots_list[last]
        if last_slot < 0 or last_slot >= total_slots:
            continue
        last_member = last_slot % ratio
        if last_member == ratio - 1:
            continue
        page = last_slot // page_size
        group_start = last - last_member
        base_slot = last_slot - last_member
        for member in range(last_member + 1):
            row = group_start + member
            if row >= first and slots_list[row] == base_slot + member:
                pending[page, 0, member * idx_head_dim:(member + 1) * idx_head_dim] = raw_pend[row]
        if group_start >= first and slots_list[group_start] == base_slot:
            pending[page, 0, rope_off:rope_off + rope_half] = cos_pend[group_start, :rope_half]
            pending[page, 0, rope_off + rope_half:rope_off + 2 * rope_half] = sin_pend[group_start, :rope_half]


class DefaultQSAAttentionImpl(QSAAttentionImpl):
    """Pure-PyTorch reference QSA attention working on both CPU and CUDA
    tensors."""

    def __init__(self, spec: QSAAttentionBuildSpec):
        super().__init__(spec)

    def project_index_query(self, idx_q_raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                            indexer_q_norm, rotary) -> torch.Tensor:
        """Normalize, partially rotate, and quantize index queries to FP8."""
        idx_q = indexer_q_norm(
            idx_q_raw.unflatten(-1, (self.indexer_n_heads, self.indexer_head_dim)).contiguous())
        rotary.forward_single(idx_q[..., :self.rotary_dim], cos, sin)
        return idx_q.to(torch.float8_e4m3fn)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
        metadata: Qwen4AttentionMetadata | None,
        block_caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | Mapping[str, torch.Tensor],
        *,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        indexer_qk_proj,
        indexer_q_norm,
        indexer_k_norm,
        rotary,
        is_dummy: bool = False,
    ) -> torch.Tensor:
        """Run exact pure-PyTorch QSA with NVFP4 K/V quant-dequant and FP8
        indexer."""
        shape = hidden_states.shape
        flat_hidden = hidden_states.reshape(-1, shape[-1])
        num_tokens = flat_hidden.size(0)
        if metadata is None and is_dummy:
            zeros = torch.zeros(
                (num_tokens, self.num_heads * self.head_dim),
                dtype=flat_hidden.dtype,
                device=flat_hidden.device,
            )
            return o_proj(zeros).reshape(shape)
        if metadata is None:
            raise RuntimeError('Qwen4 QSA step metadata was not registered.')
        if num_tokens == 0:
            empty = torch.empty(
                (0, self.num_heads * self.head_dim),
                dtype=flat_hidden.dtype,
                device=flat_hidden.device,
            )
            return o_proj(empty).reshape(shape)

        cos, sin = (x.reshape(-1, self.rotary_dim).contiguous() for x in rotary_pos_emb)
        key_cache, value_cache, index_cache, pending = unpack_qsa_block_caches(block_caches)
        page_size = key_cache.size(1)
        num_pages = key_cache.size(0)
        ratio = self.indexer_compress_ratio
        block_topk = self.block_topk
        groups_per_page = page_size // ratio

        q, gate = q_proj(flat_hidden).unflatten(-1, (self.num_heads, 2, self.head_dim)).unbind(dim=2)
        k = k_proj(flat_hidden).unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v_proj(flat_hidden).unflatten(-1, (self.num_kv_heads, self.head_dim))
        q = q_norm(q.contiguous())
        k = k_norm(k.contiguous())
        rotary(q[..., :self.rotary_dim], k[..., :self.rotary_dim], cos, sin)

        _store_nvfp4(key_cache, metadata.slots, k)
        _store_nvfp4(value_cache, metadata.slots, v)

        idx_q_raw, raw_idx_k = indexer_qk_proj(flat_hidden).split(
            (self.indexer_n_heads * self.indexer_head_dim, self.indexer_head_dim), dim=-1)
        _update_index_cache_ref(
            pending,
            index_cache,
            raw_idx_k,
            cos,
            sin,
            indexer_k_norm.weight,
            indexer_k_norm.eps,
            metadata.slots,
            metadata.token_to_request,
            metadata.query_starts,
            page_size,
            ratio,
        )

        need_topk = metadata.max_kv_len // ratio > block_topk
        index_query = (
            self.project_index_query(idx_q_raw, cos, sin, indexer_q_norm, rotary)
            if need_topk else None
        )

        device = q.device
        scale = 1.0 / math.sqrt(self.head_dim)
        group_size = self.num_heads // self.num_kv_heads
        gate_contig = gate.contiguous()
        attn_out = torch.zeros_like(q)

        positions_list = metadata.positions.tolist()
        requests_list = metadata.token_to_request.tolist()
        visible_list = None if metadata.visible_groups is None else metadata.visible_groups.tolist()
        table_width = metadata.block_table.size(1)
        ratio_offsets = torch.arange(ratio, device=device, dtype=torch.long)

        for tok in range(num_tokens):
            pos = positions_list[tok]
            if pos < 0:
                continue
            length = pos + 1
            req = requests_list[tok]
            if req < 0 or req >= metadata.block_table.size(0):
                continue
            vis = length // ratio if visible_list is None else visible_list[tok]

            if index_query is not None and vis > block_topk:
                group_ids = torch.arange(vis, device=device, dtype=torch.long)
                g_pages = metadata.block_table[req, group_ids // groups_per_page].to(torch.long)
                g_offs = group_ids % groups_per_page
                k_idx = index_cache[g_pages, g_offs].to(torch.float32)
                q_idx = index_query[tok].to(torch.float32)
                dots = torch.matmul(k_idx, q_idx.transpose(0, 1))
                scores = torch.nan_to_num(dots, nan=0.0).clamp_min(0.0).sum(dim=-1)
                chosen = torch.argsort(scores, descending=True, stable=True)[:block_topk].sort().values
                group_tokens = (chosen[:, None] * ratio + ratio_offsets[None, :]).reshape(-1)
                tail_start = vis * ratio
                if tail_start < length:
                    tail_tokens = torch.arange(tail_start, length, device=device, dtype=torch.long)
                    selected = torch.cat((group_tokens, tail_tokens), dim=0)
                else:
                    selected = group_tokens
            else:
                selected = torch.arange(length, device=device, dtype=torch.long)

            if selected.numel() == 0:
                continue
            logical_pages = selected // page_size
            valid_col = logical_pages < table_width
            if not valid_col.all():
                selected = selected[valid_col]
                logical_pages = logical_pages[valid_col]
            if selected.numel() == 0:
                continue
            phys_pages = metadata.block_table[req, logical_pages].to(torch.long)
            valid_page = (phys_pages >= 0) & (phys_pages < num_pages)
            if not valid_page.all():
                selected = selected[valid_page]
                phys_pages = phys_pages[valid_page]
            if selected.numel() == 0:
                continue
            offsets = selected % page_size

            k_f32 = _dequantize_nvfp4(key_cache[phys_pages, offsets], self.head_dim)
            v_f32 = _dequantize_nvfp4(value_cache[phys_pages, offsets], self.head_dim)

            q_t = q[tok].to(torch.float32).view(self.num_kv_heads, group_size, self.head_dim)
            k_t = k_f32.transpose(0, 1)
            v_t = v_f32.transpose(0, 1)
            logits = torch.matmul(q_t, k_t.transpose(-1, -2)) * scale
            probs = torch.softmax(logits, dim=-1)
            ctx = torch.matmul(probs, v_t).reshape(self.num_heads, self.head_dim)
            attn_bf16 = ctx.to(q.dtype)
            attn_out[tok] = (attn_bf16.to(torch.float32) * torch.sigmoid(gate_contig[tok].to(torch.float32))).to(
                q.dtype)

        return o_proj(attn_out.flatten(1)).reshape(shape)


__all__ = [
    'DefaultQSAAttentionImpl',
    'DefaultQSAAttentionMetaBuilder',
    'Qwen4AttentionMetadata',
]
