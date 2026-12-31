# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..compressor import V41CompressorImpl, _get_v4_packed_index_cache_views
from .v41_attention import write_cache_row


class DefaultV41CompressorImpl(V41CompressorImpl):
    """Reference parity state, pair pooling and paged cache addressing."""

    get_packed_index_cache_views = staticmethod(_get_v4_packed_index_cache_views)

    def compress_r2(self, kv, score, state, state_ids, meta, out_dtype=torch.bfloat16, *, rollback_capture=None):
        """Run reference ratio-2 KV compression and update carry state on
        CPU/PyTorch."""
        if rollback_capture is not None:
            for dst, src in zip(rollback_capture, (kv, score)):
                dst[:len(src)].copy_(src)
        out = torch.zeros_like(kv, dtype=out_dtype)
        for b, slot in enumerate(state_ids.tolist()):
            if slot < 0:
                continue
            start, end = meta.cu_q_seqlens[b:b + 2].tolist()
            for i in range(start, end):
                parity = (int(meta.kv_seqlens[b]) - end + i) % 2
                state[slot, 0, parity] = kv[i]
                state[slot, 1, parity] = score[i]
                if parity:
                    out[i] = (state[slot, 0] * state[slot, 1].softmax(0)).sum(0)
        return out

    def save_c2_internal_state(self, kv, score, state, dst_slots, save_offsets, cu_q_seqlens, start_pos):
        """Save intermediate ratio-2 compressor carry state at chunk save
        offsets."""
        for b, dst in enumerate(dst_slots.tolist()):
            if dst < 0:
                continue
            stop = int(save_offsets[b])
            for j in range(max(stop - 2, 0), stop):
                parity = (int(start_pos[b]) + j) % 2
                i = int(cu_q_seqlens[b]) + j
                state[dst, 0, parity] = kv[i]
                state[dst, 1, parity] = score[i]

    def fill_compressed_kv(self, compressed_kv, kv_cache, cu_q_seqlens, kv_seqlens, block_offsets,
                           compress_ratio, block_size, max_seqlen_q, fp8_cache=None, kv_scale_cache=None,
                           is_decoding=None, write_floor=None):
        """Write compressed KV rows into paged long-term cache blocks."""
        for b, length in enumerate(kv_seqlens.tolist()):
            start, end = cu_q_seqlens[b:b + 2].tolist()
            for i in range(start, end):
                pos = length - end + i
                if (pos + 1) % compress_ratio:
                    continue
                first = pos + 1 - compress_ratio
                if write_floor is not None and first < int(write_floor[b]):
                    continue
                page = int(block_offsets[b, first // block_size])
                row = (first % block_size) // compress_ratio
                if page < 0:
                    continue
                x = compressed_kv[i].float()
                if fp8_cache is not None:
                    write_cache_row(fp8_cache, page, row, x)
                if kv_cache is not None:
                    if kv_scale_cache is not None:
                        num_groups = kv_scale_cache.size(-1) if kv_scale_cache.ndim >= 3 else 1
                        if num_groups > 1 and x.numel() % num_groups == 0:
                            grouped = x.view(num_groups, -1)
                            scale = (grouped.abs().amax(dim=-1).clamp_min(1e-4) / 448).log2().ceil().exp2()
                            kv_scale_cache[page, row] = scale
                            x = (grouped / scale[:, None]).clamp(-448, 448).reshape_as(x)
                        else:
                            scale = (x.abs().amax().clamp_min(1e-4) / 448).log2().ceil().exp2()
                            kv_scale_cache[page, row] = scale
                            x = (x / scale).clamp(-448, 448)
                    kv_cache[page, row].copy_(x)
