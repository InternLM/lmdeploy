# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..v41_engram import V41EngramOpsImpl


def _dequant_fp8_e8m0_cpu(w_u8: torch.Tensor, s_u8: torch.Tensor, block_size: int,
                          out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize block-scaled FP8 E8M0 Engram weights on CPU."""
    vals = w_u8.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, block_size))
    scales = s_u8.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return (vals * scales).flatten(-2).to(out_dtype)


class DefaultV41EngramOpsImpl(V41EngramOpsImpl):
    """Default PyTorch reference implementation of V4.1 Engram operators."""
    dequant = staticmethod(_dequant_fp8_e8m0_cpu)

    def gather(self, ids, weight, scale, start, end, block_size, out_dtype):
        """Gather and dequantize local-shard Engram embeddings in PyTorch."""
        valid = (ids >= start) & (ids < end)
        local = (ids - start).masked_fill(~valid, 0).long()
        w = weight.view(torch.uint8).index_select(0, local)
        s = scale.view(torch.uint8).index_select(0, local)
        return self.dequant(w, s, block_size, out_dtype).masked_fill(~valid.unsqueeze(-1), 0)

    def seed_history(self, history_state_cache, state_ids, prefix_ids, prefix_len, prefix_image_mask, token_map):
        """Seed per-slot Engram token history buffers from prefix tokens."""
        width = prefix_ids.size(1)
        device = prefix_ids.device
        mapped = token_map[prefix_ids.long().clamp(0, token_map.numel() - 1)]
        valid = torch.arange(width, device=device) >= width - prefix_len[:, None]
        if prefix_image_mask is not None:
            valid &= ~prefix_image_mask
        seeded = torch.where(valid, mapped, -1).to(history_state_cache.dtype)
        active = (state_ids >= 0) & (state_ids < history_state_cache.size(0)) & (prefix_len >= 0)
        history_state_cache[state_ids[active].long()] = seeded[active]

    def hash_ids(self, ids_1d, seq_length, history_lengths, state_ids, history_state_cache, image_mask,
                 token_map, multipliers, primes, offsets, pad_id, deterministic=False):
        """Compute multi-head N-gram Engram lookup indices in PyTorch."""
        total_tokens = ids_1d.numel()
        dev = ids_1d.device
        hist_width = history_state_cache.size(1)
        safe_ids = ids_1d.to(torch.long).clamp(0, token_map.numel() - 1)
        compressed = token_map.index_select(0, safe_ids)  # [T] int64
        if image_mask is not None:
            dead_mask = image_mask.reshape(total_tokens).bool()
            compressed = torch.where(dead_mask, -1, compressed)

        seq_len_l = seq_length.reshape(-1).to(device=dev, dtype=torch.long)
        hist_len_l = history_lengths.reshape(-1).to(device=dev, dtype=torch.long)
        state_ids_l = state_ids.reshape(-1).to(device=dev, dtype=torch.long)
        batch_size = seq_len_l.numel()

        cu_seqlens = torch.cumsum(seq_len_l, dim=0)
        seq_starts = cu_seqlens - seq_len_l
        seq_idx = torch.repeat_interleave(
            torch.arange(batch_size, device=dev, dtype=torch.long),
            seq_len_l,
            output_size=total_tokens,
        )
        tok_arange = torch.arange(total_tokens, device=dev, dtype=torch.long)
        local_pos = tok_arange - seq_starts.index_select(0, seq_idx)
        abs_pos = hist_len_l.index_select(0, seq_idx) + local_pos
        slot_tok = state_ids_l.index_select(0, seq_idx)
        safe_slot_tok = slot_tok.clamp_min(0)
        hist_w = hist_width

        tokens_list: list[torch.Tensor] = []
        blocked = torch.zeros(total_tokens, dtype=torch.bool, device=dev)
        for shift in range(hist_width + 1):
            if shift == 0:
                source = compressed
            else:
                in_chunk = local_pos >= shift
                chunk_idx = (tok_arange - shift).clamp_min(0)
                from_chunk = compressed.index_select(0, chunk_idx)
                hist_col = (hist_w - (shift - local_pos)).clamp(0, hist_w - 1)
                from_hist = history_state_cache[safe_slot_tok, hist_col].to(torch.int64)
                from_hist = torch.where(slot_tok >= 0, from_hist, -1)
                source = torch.where(in_chunk, from_chunk, from_hist)
            blocked = blocked | (abs_pos < shift) | (source == -1)
            tokens_list.append(torch.where(blocked, pad_id, source))

        tokens = torch.stack(tokens_list, dim=-1)  # [T, max_ngram_size] int64
        products = tokens.unsqueeze(1) * multipliers.unsqueeze(0)  # [T, n_layers, max_ngram_size]
        rolling = products[..., 0]
        hashes: list[torch.Tensor] = []
        for i in range(1, hist_width + 1):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1].unsqueeze(0))
        out_hashes = torch.cat(hashes, dim=-1) + offsets.unsqueeze(0)

        # Update history_state_cache[state_ids] with trailing hist_width compressed IDs.
        if hist_w > 0 and batch_size > 0:
            self.update_history_cache(history_state_cache, compressed, seq_len_l, hist_len_l, cu_seqlens, state_ids_l)

        return out_hashes

    def update_history_cache(
        self,
        history_state_cache: torch.Tensor,
        compressed: torch.Tensor,
        seq_len_l: torch.Tensor,
        hist_len_l: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_ids_l: torch.Tensor,
    ) -> None:
        """Update per-slot Engram history buffers with newly processed token
        IDs."""
        hist_w = history_state_cache.size(1)
        total_tokens = compressed.numel()
        safe_slots = state_ids_l.clamp_min(0)
        old_hist = history_state_cache.index_select(0, safe_slots).to(torch.int64)  # [B, hist_w]
        new_cols: list[torch.Tensor] = []
        for k in range(hist_w):
            offset_from_end = hist_w - k
            from_chunk_mask = seq_len_l >= offset_from_end
            c_idx = (cu_seqlens - offset_from_end).clamp(0, total_tokens - 1)
            c_val = compressed.index_select(0, c_idx)
            from_old_mask = (hist_len_l + seq_len_l) >= offset_from_end
            old_col_idx = min(hist_w - 1, k) + seq_len_l.clamp_max(hist_w - 1 - k)
            old_val = old_hist.gather(1, old_col_idx.unsqueeze(1)).squeeze(1)
            old_val = torch.where(state_ids_l >= 0, old_val, -1)
            col = torch.where(from_chunk_mask, c_val, torch.where(from_old_mask, old_val, -1))
            new_cols.append(col)
        new_hist = torch.stack(new_cols, dim=-1).to(history_state_cache.dtype).contiguous()

        self._store_history(history_state_cache, new_hist, state_ids_l, seq_len_l)

    def _store_history(self, history_state_cache, new_hist, state_ids_l, seq_len_l):
        """Commit updated history rows into valid state cache slots."""
        valid = (state_ids_l >= 0) & (seq_len_l > 0)
        history_state_cache[state_ids_l[valid]] = new_hist[valid]

    def post_wkv(self, x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value, chunk_size, deterministic=False):
        """Apply reference RMSNorm, clamped gating, and residual addition after
        WKV."""
        hc_mult, hidden_size = x.shape[-2:]
        x_3d = x.reshape(-1, hc_mult, hidden_size)
        total_tokens = x_3d.size(0)
        key_all, value_all = kv.split([hc_mult * hidden_size, hidden_size], dim=-1)
        weight = q_weight.float() * k_weight.float()
        eps = norm_eps
        inv_sqrt_d = hidden_size**-0.5
        img_mask_1d = image_mask.reshape(total_tokens).bool() if image_mask is not None else None

        if total_tokens <= chunk_size:
            key = key_all.float().unflatten(-1, (hc_mult, hidden_size))
            h = x_3d.float()
            rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
            dot = (h * weight * key).sum(-1) * rstd * inv_sqrt_d
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
            if img_mask_1d is not None:
                gate = gate.masked_fill(img_mask_1d.unsqueeze(-1), 0.0)
            out = (h + gate.unsqueeze(-1) * value_all.float().unsqueeze(-2)).to(x.dtype)
            return out.view(x.shape)

        out = torch.empty_like(x_3d)
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            h_c = x_3d[start:end].float()
            key_c = key_all[start:end].float().unflatten(-1, (hc_mult, hidden_size))
            rstd = torch.rsqrt(h_c.square().mean(-1) + eps) * torch.rsqrt(key_c.square().mean(-1) + eps)
            tmp = h_c * weight
            tmp.mul_(key_c)
            dot = tmp.sum(-1) * rstd * inv_sqrt_d
            del tmp, key_c
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
            if img_mask_1d is not None:
                gate = gate.masked_fill(img_mask_1d[start:end].unsqueeze(-1), 0.0)
            out[start:end] = (h_c + gate.unsqueeze(-1) * value_all[start:end].float().unsqueeze(-2)).to(x.dtype)
        return out.view(x.shape)
