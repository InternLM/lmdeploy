# Copyright (c) OpenMMLab. All rights reserved.
"""Reference paged MLA for small batches, with split payload/scale pages."""
import torch

from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_NUM_TILES,
    V4_FLASHMLA_TILE_SIZE,
    V4_PACKED_TOKEN_DIM,
    V41_HOT_SWA_LAYERS,
    V41_PAYLOAD_BYTES,
    V41_REPLICA_ROWS,
    V41_SCALE_BYTES,
)

from ..attention import V41AttentionBuildSpec, V41AttentionImpl


def _split_page(cache, page):
    """Split a packed V4.1 FP8 KV page into payload bytes and scale bytes."""
    data = cache[page].view(torch.uint8).flatten()
    rows = cache.size(1)
    split = rows * V41_PAYLOAD_BYTES
    return data[:split].view(rows, V41_PAYLOAD_BYTES), data[split:].view(rows, V41_SCALE_BYTES)


def write_cache_row(cache, page, row, x):
    """Write one KV token row into a packed FP8 or dense V4.1 cache page."""
    if cache.size(-1) != V4_PACKED_TOKEN_DIM:
        cache[page, row].copy_(x)
        return
    values, scales = _split_page(cache, page)
    tiles = x[:V4_FLASHMLA_D_NOPE].float().view(V4_FLASHMLA_NUM_TILES, V4_FLASHMLA_TILE_SIZE)
    exponent = (tiles.abs().amax(-1) / 448).clamp_min(1e-4).log2().ceil()
    scales[row, :V4_FLASHMLA_NUM_TILES] = (exponent + 127).byte()
    quantized = (tiles / exponent.exp2()[:, None]).to(torch.float8_e4m3fn)
    values[row, :V4_FLASHMLA_D_NOPE] = quantized.view(torch.uint8).flatten()
    values[row, V4_FLASHMLA_D_NOPE:] = x[V4_FLASHMLA_D_NOPE:].bfloat16().view(torch.uint8)


def _read_cache_row(cache, page, row):
    """Read and dequantize one KV token row from a V4.1 cache page."""
    if cache.size(-1) != V4_PACKED_TOKEN_DIM:
        return cache[page, row].flatten().float()
    values, scales = _split_page(cache, page)
    tiles = values[row, :V4_FLASHMLA_D_NOPE].view(torch.float8_e4m3fn).float().view(-1, V4_FLASHMLA_TILE_SIZE)
    scale = (scales[row, :V4_FLASHMLA_NUM_TILES].float() - 127).exp2()
    rope = values[row, V4_FLASHMLA_D_NOPE:].view(torch.bfloat16).float()
    return torch.cat(((tiles * scale[:, None]).flatten(), rope))


class DefaultV41AttentionImpl(V41AttentionImpl):
    """Reference PyTorch implementation of V4.1 Sparse MLA and SWA
    attention."""
    def __init__(self, spec: V41AttentionBuildSpec, *, deterministic: bool = False):
        self.scale = spec.scale
        self.window_size = spec.window_size
        self.compress_ratio = spec.compress_ratio
        self.deterministic = bool(spec.deterministic or deterministic)

    def pack_window_tokens_fp8(self, kv_tokens, window_state_fp8_cache, slot, positions, *,
                               dst2_cache=None, slot2=None, positions2=None):
        """Pack sliding-window KV tokens into one or two ring-buffer cache
        slots."""
        for cache, slots, rows in ((window_state_fp8_cache, slot, positions), (dst2_cache, slot2, positions2)):
            if cache is None:
                continue
            for x, page, row in zip(kv_tokens, slots.flatten().tolist(), rows.flatten().tolist()):
                if 0 <= page < len(cache) and 0 <= row < cache.size(1):
                    write_cache_row(cache, page, row, x)

    def copy_ring_to_replica_fp8(self, window_state_fp8, replica_buf, src_slot, dst_slot, attach_pos, *,
                                 num_layers=V41_HOT_SWA_LAYERS, window_size=V41_REPLICA_ROWS, end_pos=None):
        """Copy the aligned 128-token SWA ring window into a replica slot."""
        for b, (src, dst, end) in enumerate(zip(src_slot.tolist(), dst_slot.tolist(), attach_pos.tolist())):
            if not 0 <= src < window_state_fp8.size(1) or not 0 <= dst < len(replica_buf) or end < window_size:
                continue
            for layer in range(num_layers):
                src_views = _split_page(window_state_fp8[layer], src)
                dst_views = _split_page(replica_buf[:, layer], dst)
                for pos in range(end - window_size, end if end_pos is None else min(end, int(end_pos[b]))):
                    for source, target in zip(src_views, dst_views):
                        target[pos % len(target)].copy_(source[pos % len(source)])

    def forward(self, q, kv, attn_sink, meta, window_state_fp8, compressed_kv_cache, slot, index_out=None, *,
                write_window=True, extra_kv_cache=None, extra_kv_indices=None, extra_kv_lens=None):
        """Execute reference V4.1 sliding-window and sparse compressed
        attention."""
        query = q.reshape(-1, *q.shape[-2:])
        kv = kv.reshape(-1, q.size(-1))
        result = torch.zeros_like(query)
        ring = window_state_fp8.size(1)
        cu_q_seqlens = meta.cu_q_seqlens
        if cu_q_seqlens is None:
            if meta.q_seqlens is not None:
                cu_q_seqlens = torch.nn.functional.pad(meta.q_seqlens.cumsum(0, dtype=torch.int64), (1, 0))
            else:
                cu_q_seqlens = torch.arange(len(slot) + 1, dtype=torch.int64, device=slot.device)
        for b, page in enumerate(slot.tolist()):
            if page < 0:
                continue
            start, end = cu_q_seqlens[b:b + 2].tolist()
            base = int(meta.kv_seqlens[b]) - (end - start)
            floor = int(meta.kv_floor[b]) if meta.kv_floor is not None else 0
            for i in range(start, end):
                stop = end if meta.bidirectional else i + 1
                first = max(floor, base + stop - start - self.window_size)
                rows = [_read_cache_row(window_state_fp8, page, j % ring) for j in range(first, base)]
                rows.extend(kv[max(start, start + first - base):stop].float().unbind())
                if (self.compress_ratio and compressed_kv_cache is not None
                        and meta.block_offsets is not None and meta.block_offsets.size(1) > 0):
                    width = meta.block_size // self.compress_ratio
                    max_comp = meta.block_offsets.size(1) * width
                    if index_out is not None:
                        count = int(index_out.topk_length[i])
                        comp_ids = [idx for idx in index_out.indices_in_kvcache[i].flatten()[:count].tolist()
                                    if idx >= 0]
                    else:
                        visible_raw = int(meta.kv_seqlens[b]) if meta.bidirectional else (base + stop - start)
                        num_comp = min(
                            max(visible_raw, 0) // self.compress_ratio,
                            int(meta.kv_seqlens[b]) // self.compress_ratio,
                            max_comp,
                        )
                        comp_ids = range(num_comp)
                    for idx in comp_ids:
                        block_idx = idx // width
                        if 0 <= block_idx < meta.block_offsets.size(1):
                            block = int(meta.block_offsets[b, block_idx])
                            if block >= 0:
                                rows.append(_read_cache_row(compressed_kv_cache, block, idx % width))
                if extra_kv_cache is not None:
                    extra = extra_kv_cache.reshape(-1, kv.size(-1))
                    ids = extra_kv_indices[i].flatten()[:int(extra_kv_lens[i])]
                    rows.extend(extra[ids.long()].float().unbind())
                if rows:
                    keys = torch.stack(rows)
                    logits = query[i].float() @ keys.T * self.scale
                    probs = torch.cat((logits, attn_sink.float().view(-1, 1)), -1).softmax(-1)
                    result[i] = probs[:, :-1] @ keys
            if write_window:
                for i in range(start, end):
                    write_cache_row(window_state_fp8, page, (base + i - start) % ring, kv[i])
        return result.unsqueeze(0)

    __call__ = forward
