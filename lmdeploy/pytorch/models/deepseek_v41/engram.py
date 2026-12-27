# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 Engram n-gram hashing, external table store, and gated fusion."""

from __future__ import annotations

import hashlib
import os
import os.path as osp
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as torch_dist
from torch import nn

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.distributed import get_dist_manager, get_tp_world_rank
from lmdeploy.pytorch.nn.linear import build_linear
from lmdeploy.utils import get_logger

from .engram_loader import (
    PeerTableHandle,
    ShmTableHandle,
    _check_cuda_free_memory,
    _parse_env_bool,
    _read_env_setting,
    allocate_and_connect_peer_shard,
    check_intra_node_nvlink_p2p,
    evict_persistent_cpu_shm_handle,
    get_local_host_cpu_group,
    load_engram_weights,
    park_persistent_cpu_shm_handle,
    release_persistent_cpu_shm_handle,
    unwrap_dist_group,
)
from .engram_loader import clear_persistent_engram_shm_cache as clear_persistent_engram_shm_cache

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None
    tl = None

logger = get_logger('lmdeploy')

_ENGRAM_BLOCK_SIZE = 32
_ENGRAM_UVA_MAX_TOKENS = 1024
_DMA_WORKERS = 8
_DMA_POOL = ThreadPoolExecutor(max_workers=_DMA_WORKERS, thread_name_prefix='engram-gather')
_ENGRAM_GATE_CHUNK_SIZE = 2048
_MILLER_RABIN_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_EXPECTED_TOKEN_MAP_SHA256 = 'c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481'


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all 64-bit integers)."""
    if n < 2:
        return False
    for p in _MILLER_RABIN_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MILLER_RABIN_BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """Return the smallest prime strictly greater than ``start`` not in ``seen_primes``."""
    candidate = start + 1
    if candidate > 2 and (candidate & 1) == 0:
        candidate += 1
    while candidate in seen_primes or not is_prime(candidate):
        candidate += 1 if candidate == 2 else 2
    return candidate


def _get_cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        text_cfg = cfg.get('text_config')
        if isinstance(text_cfg, dict) and key in text_cfg:
            return text_cfg[key]
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    text_cfg = getattr(cfg, 'text_config', None)
    if text_cfg is not None:
        return _get_cfg_value(text_cfg, key, default)
    return default


@dataclass(frozen=True)
class EngramLayout:
    """Disjoint prime-sized bucket layout for DeepSeek-V4.1 Engram hash tables."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][ngram_order_idx][head]
    n_heads: int
    head_dim: int

    @property
    def n_hash_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    @classmethod
    def from_config(cls, text_config: Any) -> EngramLayout | None:
        """Build layout from a ``text_config`` object or dict (or top-level V4.1 config)."""
        raw_layers = _get_cfg_value(text_config, 'engram_layer_ids', ())
        layer_ids = tuple(int(x) for x in (raw_layers or ()))
        if not layer_ids:
            return None
        max_ngram_size = int(_get_cfg_value(text_config, 'engram_max_ngram_size'))
        n_heads = int(_get_cfg_value(text_config, 'engram_n_heads'))
        vocab_size = int(_get_cfg_value(text_config, 'engram_vocab_size'))
        head_dim = int(_get_cfg_value(text_config, 'engram_head_dim'))
        raw_num_emb = _get_cfg_value(text_config, 'engram_num_embeddings')

        primes: list[tuple[tuple[int, ...], ...]] = []
        seen: set[int] = set()
        for _ in layer_ids:
            per_ngram: list[tuple[int, ...]] = []
            for _ in range(max_ngram_size - 1):
                sizes: list[int] = []
                current = vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))

        prime_sums = tuple(sum(p for per_ng in lp for p in per_ng) for lp in primes)
        if raw_num_emb is not None:
            num_embeddings = tuple(int(x) for x in raw_num_emb)
            if len(num_embeddings) != len(layer_ids):
                raise ValueError(
                    f'engram_num_embeddings length ({len(num_embeddings)}) != engram_layer_ids ({len(layer_ids)})')
            for lid, expected, actual in zip(layer_ids, num_embeddings, prime_sums):
                if expected != actual:
                    raise ValueError(
                        f'Engram layer {lid} prime sum mismatch: config={expected}, computed={actual}')
        else:
            num_embeddings = prime_sums

        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=num_embeddings,
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=head_dim,
        )


def _load_rust_tokenizer(model_path_or_tok: Any):
    from tokenizers import Tokenizer

    if isinstance(model_path_or_tok, Tokenizer):
        return model_path_or_tok
    backend = getattr(model_path_or_tok, 'backend_tokenizer', None)
    if backend is not None:
        return backend
    path = os.fspath(model_path_or_tok)
    tok_file = path if osp.isfile(path) else osp.join(path, 'tokenizer.json')
    if not osp.isfile(tok_file):
        raise FileNotFoundError(f'Engram requires tokenizer.json at {tok_file}')
    return Tokenizer.from_file(tok_file)


def build_compressed_token_map(tokenizer_or_path: Any) -> tuple[list[int], int]:
    """Collapse normalized-equivalent tokens into a deterministic compressed ID space.

    Uses the raw Rust ``tokenizers`` backend directly (no ``clean_up_tokenization_spaces``).
    """
    from tokenizers import Regex, normalizers

    sentinel = '\ue000'
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r'[ \t\r\n]+'), ' '),
        normalizers.Replace(Regex(r'^ $'), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, ' '),
    ])

    backend = _load_rust_tokenizer(tokenizer_or_path)
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if '\ufffd' in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """Compute odd ``int64`` hash multipliers per ``(layer, lookback)`` without overflow."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(max_ngram_size, ), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    return torch.stack(rows)


if triton is not None:

    @triton.jit
    def _fused_engram_post_wkv_kernel(
        X, KV, QW, KW, Mask, Out, eps, clamp, inv_sqrt_d,
        HC: tl.constexpr, D: tl.constexpr, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tok = row // HC
        stream = row % HC
        offs = tl.arange(0, BLOCK)
        valid = offs < D
        h = tl.load(X + row * D + offs, valid, 0.).to(tl.float32)
        k = tl.load(KV + (tok * (HC + 1) + stream) * D + offs, valid, 0.).to(tl.float32)
        qw = tl.load(QW + stream * D + offs, valid, 0.).to(tl.float32)
        kw = tl.load(KW + stream * D + offs, valid, 0.).to(tl.float32)
        inv = tl.rsqrt(tl.sum(h * h, 0) / D + eps) * tl.rsqrt(tl.sum(k * k, 0) / D + eps)
        dot = tl.sum(h * (qw * kw) * k, 0) * inv * inv_sqrt_d
        root = tl.sqrt(tl.maximum(tl.abs(dot), clamp))
        gate = tl.sigmoid(tl.where(dot.to(tl.int32, bitcast=True) < 0, -root, root))
        if HAS_MASK:
            gate = tl.where(tl.load(Mask + tok) != 0, 0., gate)
        v = tl.load(KV + (tok * (HC + 1) + HC) * D + offs, valid, 0.).to(tl.float32)
        tl.store(Out + row * D + offs, h + gate * v, valid)

    @triton.jit
    def _engram_hash_kernel(
        Ids, Lens, HistLens, Slots, Cache, Image, Map, Mult, Primes, Offsets, Out, Next,
        stride_cs, stride_ch, vocab, pad,
        WIDTH: tl.constexpr, LAYERS: tl.constexpr, HEADS: tl.constexpr, HAS_MASK: tl.constexpr,
        BLOCK_B: tl.constexpr, BLOCK: tl.constexpr,
    ):
        b = tl.program_id(1)
        seq = tl.arange(0, BLOCK_B)
        start = tl.sum(tl.load(Lens + seq, seq < b, 0).to(tl.int64), 0)
        length = tl.load(Lens + b).to(tl.int64)
        hist = tl.load(HistLens + b).to(tl.int64)
        slot = tl.load(Slots + b).to(tl.int64)
        cache = Cache + tl.maximum(slot, 0) * stride_cs
        # All tiles read the old cache. Only the first tile stages the next
        # history, committed after a kernel boundary to avoid cross-CTA races.
        if tl.program_id(0) == 0:
            for j in tl.static_range(WIDTH):
                pos = length + j - WIDTH
                idx = tl.load(Ids + start + pos, pos >= 0, 0).to(tl.int64)
                val = tl.load(Map + tl.minimum(tl.maximum(idx, 0), vocab - 1))
                if HAS_MASK:
                    val = tl.where(tl.load(Image + start + pos, pos >= 0, 0) != 0, -1, val)
                old = tl.load(cache + (pos + WIDTH) * stride_ch,
                              (pos < 0) & (hist + pos >= 0) & (slot >= 0), -1)
                tl.store(Next + b * WIDTH + j, tl.where(pos >= 0, val, old))
        for base in range(tl.program_id(0) * BLOCK, length, tl.num_programs(0) * BLOCK):
            pos = base + tl.arange(0, BLOCK)
            valid = pos < length
            blocked = pos < 0
            tokens = ()
            for j in tl.static_range(WIDTH + 1):
                here = valid & (pos >= j)
                idx = tl.load(Ids + start + pos - j, here, 0).to(tl.int64)
                val = tl.load(Map + tl.minimum(tl.maximum(idx, 0), vocab - 1))
                if HAS_MASK:
                    val = tl.where(tl.load(Image + start + pos - j, here, 0) != 0, -1, val)
                if j > 0:
                    old = tl.load(cache + (pos + WIDTH - j) * stride_ch,
                                  valid & (pos < j) & (slot >= 0), -1)
                    val = tl.where(here, val, old)
                blocked = blocked | (hist + pos < j) | (val == -1)
                tokens += (tl.where(blocked, pad, val),)
            for layer in tl.static_range(LAYERS):
                m = Mult + layer * (WIDTH + 1)
                rolling = tokens[0] * tl.load(m)
                for j in tl.static_range(1, WIDTH + 1):
                    rolling = rolling ^ (tokens[j] * tl.load(m + j))
                    for head in tl.static_range(HEADS):
                        col = (layer * WIDTH + j - 1) * HEADS + head
                        value = rolling % tl.load(Primes + col) + tl.load(Offsets + col)
                        tl.store(Out + (start + pos) * (LAYERS * WIDTH * HEADS) + col, value, valid)

    @triton.jit
    def _seed_engram_history_kernel(
        cache, slots, ids, lengths, image_mask, token_map,
        stride_cs, stride_ch, stride_slot, stride_ib, stride_ih, stride_len, stride_mb, stride_mh,
        num_slots, vocab_size,
        HIST_WIDTH: tl.constexpr, BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, DEAD: tl.constexpr,
    ):
        b = tl.program_id(0)
        slot = tl.load(slots + b * stride_slot).to(tl.int64)
        length = tl.load(lengths + b * stride_len)
        if (slot < 0) | (slot >= num_slots) | (length < 0):
            return
        col = tl.arange(0, BLOCK)
        valid = (col < HIST_WIDTH) & (col >= HIST_WIDTH - length)
        if HAS_IMAGE:
            image = tl.load(image_mask + b * stride_mb + col * stride_mh, mask=valid, other=False)
            valid = valid & (image == 0)
        raw = tl.load(ids + b * stride_ib + col * stride_ih, mask=valid, other=0)
        mapped = tl.load(token_map + tl.minimum(tl.maximum(raw, 0), vocab_size - 1), mask=valid, other=DEAD)
        tl.store(cache + slot * stride_cs + col * stride_ch, mapped, mask=col < HIST_WIDTH)

    @triton.jit(do_not_specialize=['stride_cs', 'stride_ch', 'stride_nb', 'stride_nh'])
    def _update_engram_history_kernel(
        cache_ptr,
        new_hist_ptr,
        state_ids_ptr,
        seq_len_ptr,
        stride_cs,
        stride_ch,
        stride_nb,
        stride_nh,
        HIST_WIDTH: tl.constexpr,
    ):
        b = tl.program_id(0)
        slot = tl.load(state_ids_ptr + b).to(tl.int64)
        slen = tl.load(seq_len_ptr + b).to(tl.int64)
        if slot >= 0 and slen > 0:
            for k in tl.static_range(HIST_WIDTH):
                val = tl.load(new_hist_ptr + b * stride_nb + k * stride_nh)
                tl.store(cache_ptr + slot * stride_cs + k * stride_ch, val)

    @triton.jit
    def _e8m0_u8_to_fp32(s_u8):
        s_i32 = tl.where(
            s_u8 == 0,
            0x00400000,
            tl.where(s_u8 == 255, 0x7FC00000, s_u8.to(tl.int32) << 23),
        )
        return s_i32.to(tl.float32, bitcast=True)

    @triton.jit(do_not_specialize=['stride_wm', 'stride_sm', 'stride_om'])
    def _engram_dequant_fp8_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        stride_wm,
        stride_sm,
        stride_om,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + row * stride_wm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s_u8 = tl.load(s_ptr + row * stride_sm + (offs_d // GROUP_SIZE), mask=mask_d, other=127)
        scale = _e8m0_u8_to_fp32(s_u8)
        out = (w * scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_om + offs_d, out, mask=mask_d)

    @triton.jit(do_not_specialize=['vocab_start', 'valid_end', 'stride_wm', 'stride_sm', 'stride_om'])
    def _engram_gather_dequant_fp8_kernel(
        idx_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        vocab_start,
        valid_end,
        stride_wm: tl.int64,
        stride_sm: tl.int64,
        stride_om: tl.int64,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        g_idx = tl.load(idx_ptr + row).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        in_bounds = (g_idx >= vocab_start) & (g_idx < valid_end)
        local_idx = tl.where(in_bounds, g_idx - vocab_start, 0)
        load_mask = mask_d & in_bounds
        w = tl.load(w_ptr + local_idx * stride_wm + offs_d.to(tl.int64), mask=load_mask, other=0.0).to(tl.float32)
        s_u8 = tl.load(
            s_ptr + local_idx * stride_sm + (offs_d // GROUP_SIZE).to(tl.int64),
            mask=load_mask,
            other=127,
        )
        scale = _e8m0_u8_to_fp32(s_u8)
        val = tl.where(in_bounds, w * scale, 0.0).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_om + offs_d.to(tl.int64), val, mask=mask_d)

    @triton.jit(do_not_specialize=['n'])
    def _compact_engram_ids_kernel(sorted_ids, order, ranks, unique, inverse, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < n
        rank = tl.load(ranks + i, live, 0)
        prev = tl.load(ranks + i - 1, live & (i > 0), 0)
        ids = tl.load(sorted_ids + i, live, 0)
        dst = tl.load(order + i, live, 0)
        tl.store(unique + rank - 1, ids, live & (rank != prev))
        tl.store(inverse + dst, rank - 1, live)

    @triton.jit(do_not_specialize=['num_embeddings'])
    def _engram_persistent_gather_dequant_fp8_kernel(
        ids, count, weight, scales, out, num_embeddings: tl.int64,
        D: tl.constexpr, GROUP_SIZE: tl.constexpr, ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        n = tl.load(count)
        d = tl.arange(0, BLOCK_D)
        for start in range(tl.program_id(0) * ROWS, n, tl.num_programs(0) * ROWS):
            rows = start + tl.arange(0, ROWS)
            idx = tl.load(ids + rows, rows < n, -1).to(tl.int64)
            valid = (idx >= 0) & (idx < num_embeddings)
            idx = tl.where(valid, idx, 0)
            mask = valid[:, None] & (d[None, :] < D)
            w = tl.load(weight + idx[:, None] * D + d[None, :], mask, 0.).to(tl.float32)
            s = tl.load(scales + idx[:, None] * (D // GROUP_SIZE) + d[None, :] // GROUP_SIZE, mask, 127)
            tl.store(out + rows[:, None] * D + d[None, :], w * _e8m0_u8_to_fp32(s),
                     (rows[:, None] < n) & (d[None, :] < D))

    @triton.jit(do_not_specialize=['num_embeddings', 'stride_wm', 'stride_sm', 'stride_om'])
    def _engram_gather_dequant_peer_fp8_kernel(
        idx_ptr,
        w_ptrs_ptr,
        s_ptrs_ptr,
        starts_ptr,
        out_ptr,
        num_embeddings: tl.int64,
        stride_wm: tl.int64,
        stride_sm: tl.int64,
        stride_om: tl.int64,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOG2_WORLD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        g_idx = tl.load(idx_ptr + row).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        in_bounds = (g_idx >= 0) & (g_idx < num_embeddings)
        safe_idx = tl.where(in_bounds, g_idx, 0)

        owner = tl.full([], 0, dtype=tl.int32)
        for step in tl.static_range(LOG2_WORLD):
            probe = owner + (1 << (LOG2_WORLD - 1 - step))
            probe_start = tl.load(starts_ptr + probe).to(tl.int64)
            owner = tl.where(probe_start <= safe_idx, probe, owner)

        owner_start = tl.load(starts_ptr + owner).to(tl.int64)
        local_idx = tl.where(in_bounds, safe_idx - owner_start, 0)
        w_base = tl.load(w_ptrs_ptr + owner).to(tl.pointer_type(tl.float8e4nv))
        s_base = tl.load(s_ptrs_ptr + owner).to(tl.pointer_type(tl.uint8))

        load_mask = mask_d & in_bounds
        w = tl.load(w_base + local_idx * stride_wm + offs_d.to(tl.int64), mask=load_mask, other=0.0).to(tl.float32)
        s_u8 = tl.load(
            s_base + local_idx * stride_sm + (offs_d // GROUP_SIZE).to(tl.int64),
            mask=load_mask,
            other=127,
        )
        scale = _e8m0_u8_to_fp32(s_u8)
        val = tl.where(in_bounds, w * scale, 0.0)
        val = tl.where(val == 0.0, 0.0, val).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_om + offs_d.to(tl.int64), val, mask=mask_d)


class EngramHasher(nn.Module):
    """Computes rolling XOR n-gram hash addresses using a ``[S, 3]`` ``int32`` state cache."""

    DEAD = -1

    def __init__(
        self,
        layout: EngramLayout,
        model_path: Any,
        compressed_vocab_size: int = 99092,
        pad_token_id: int = 2,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.layout = layout
        self.hist_width = layout.max_ngram_size - 1
        token_map, vocab_size = build_compressed_token_map(model_path)
        if vocab_size != compressed_vocab_size:
            raise ValueError(
                f'Engram compressed vocab size mismatch: got {vocab_size}, expected {compressed_vocab_size}')
        if not (0 <= pad_token_id < len(token_map)):
            raise ValueError(f'pad_token_id {pad_token_id} out of range for tokenizer vocab {len(token_map)}')

        map_sha = hashlib.sha256(np.asarray(token_map, dtype=np.int32).tobytes()).hexdigest()
        self.token_map_sha256 = map_sha
        if compressed_vocab_size == 99092 and map_sha != _EXPECTED_TOKEN_MAP_SHA256:
            logger.warning('Engram token_map SHA-256 %s differs from expected %s.', map_sha, _EXPECTED_TOKEN_MAP_SHA256)

        self.pad_id = int(token_map[pad_token_id])
        self.vocab_size = len(token_map)
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat]
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)

        buf_device = torch.device(device) if device is not None else None
        self.register_buffer('primes', torch.tensor(layout.primes, dtype=torch.int64, device=buf_device),
                             persistent=False)
        self.register_buffer('offsets', torch.tensor(np.asarray(offsets), dtype=torch.int64, device=buf_device),
                             persistent=False)
        self.register_buffer('multipliers', multipliers.to(device=buf_device), persistent=False)
        self.register_buffer('token_map', torch.tensor(token_map, dtype=torch.int64, device=buf_device),
                             persistent=False)

    @torch.inference_mode()
    def seed_history_from_prefix(
        self,
        history_state_cache: torch.Tensor,
        state_ids: torch.Tensor,
        prefix_ids: torch.Tensor,
        prefix_len: torch.Tensor,
        prefix_image_mask: torch.Tensor | None = None,
    ) -> None:
        """Replace stale history using left-padded raw IDs immediately preceding this chunk."""
        width = self.hist_width
        batch = state_ids.numel()
        if not width or not batch:
            return
        if (history_state_cache.ndim != 2 or history_state_cache.size(1) != width
                or state_ids.shape != (batch,) or prefix_ids.shape != (batch, width)
                or prefix_len is None or prefix_len.shape != (batch,)):
            raise ValueError('Expected history [slots, H], prefix_ids [B, H] and state_ids/prefix_len [B].')
        if prefix_image_mask is not None and (prefix_image_mask.shape != prefix_ids.shape
                                              or prefix_image_mask.dtype != torch.bool):
            raise ValueError('prefix_image_mask must be a boolean tensor matching prefix_ids.')
        mask = prefix_ids if prefix_image_mask is None else prefix_image_mask
        device = history_state_cache.device
        if any(t.device != device for t in (state_ids, prefix_ids, prefix_len, mask, self.token_map)):
            raise ValueError('Engram prefix, token map and history must be on the same device.')
        if any(t.dtype not in (torch.int32, torch.int64) for t in (state_ids, prefix_ids, prefix_len)):
            raise TypeError('Engram state IDs, prefix IDs and lengths must be int32 or int64.')
        if device.type == 'cuda':
            _seed_engram_history_kernel[(batch,)](
                history_state_cache, state_ids, prefix_ids, prefix_len, mask, self.token_map,
                *history_state_cache.stride(), state_ids.stride(0), *prefix_ids.stride(), prefix_len.stride(0),
                *mask.stride(), history_state_cache.size(0), self.vocab_size,
                HIST_WIDTH=width, BLOCK=triton.next_power_of_2(width), HAS_IMAGE=prefix_image_mask is not None,
                DEAD=self.DEAD, num_warps=1,
            )
            return

        mapped = self.token_map[prefix_ids.long().clamp(0, self.vocab_size - 1)]
        valid = torch.arange(width, device=device) >= width - prefix_len[:, None]
        if prefix_image_mask is not None:
            valid &= ~prefix_image_mask
        seeded = torch.where(valid, mapped, self.DEAD).to(history_state_cache.dtype)
        active = (state_ids >= 0) & (state_ids < history_state_cache.size(0)) & (prefix_len >= 0)
        history_state_cache[state_ids[active].long()] = seeded[active]

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        seq_length: torch.Tensor,
        history_lengths: torch.Tensor,
        state_ids: torch.Tensor,
        history_state_cache: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        deterministic: bool | None = None,
    ) -> torch.Tensor:
        """Compute ``[T, n_layers, n_hash_cols]`` ``int64`` hash IDs and update history cache.

        ``image_mask`` is ``True`` for image tokens (treated as ``DEAD = -1`` so n-grams
        never cross an image span). Negative entries in ``state_ids`` are treated as pad slots.
        """
        ids_1d = input_ids.reshape(-1)
        total_tokens = ids_1d.numel()
        dev = ids_1d.device
        n_layers = len(self.layout.layer_ids)
        n_cols = self.layout.n_hash_cols
        if total_tokens == 0:
            return torch.empty((0, n_layers, n_cols), dtype=torch.int64, device=dev)

        token_map = self.token_map if self.token_map.device == dev else self.token_map.to(dev)
        primes = self.primes if self.primes.device == dev else self.primes.to(dev)
        offsets = self.offsets if self.offsets.device == dev else self.offsets.to(dev)
        multipliers = self.multipliers if self.multipliers.device == dev else self.multipliers.to(dev)

        batch = seq_length.numel()
        if deterministic is None:
            deterministic = getattr(self, 'enable_deterministic', False)
        if (ids_1d.is_cuda and triton is not None and 0 < batch <= 1024 and 0 < self.hist_width <= 4
                and not deterministic):
            lens, hist, slots = (t.to(dev).reshape(-1).contiguous() for t in
                                 (seq_length, history_lengths, state_ids))
            out = torch.empty((total_tokens, n_layers, n_cols), dtype=torch.int64, device=dev)
            new_hist = history_state_cache.new_empty((batch, self.hist_width))
            mask = image_mask.reshape(-1).contiguous() if image_mask is not None else ids_1d
            block = 64
            grid = (triton.cdiv(total_tokens, block * batch), batch)
            _engram_hash_kernel[grid](
                ids_1d.contiguous(), lens, hist, slots, history_state_cache, mask, token_map, multipliers,
                primes, offsets, out, new_hist, *history_state_cache.stride(), self.vocab_size, self.pad_id,
                WIDTH=self.hist_width, LAYERS=n_layers, HEADS=self.layout.n_heads, HAS_MASK=image_mask is not None,
                BLOCK_B=triton.next_power_of_2(batch), BLOCK=block, num_warps=2,
            )
            _update_engram_history_kernel[(batch,)](
                history_state_cache, new_hist, slots, lens, *history_state_cache.stride(), *new_hist.stride(),
                HIST_WIDTH=self.hist_width,
            )
            return out

        safe_ids = ids_1d.to(torch.long).clamp(0, self.vocab_size - 1)
        compressed = token_map.index_select(0, safe_ids)  # [T] int64
        if image_mask is not None:
            dead_mask = image_mask.reshape(total_tokens).bool()
            compressed = torch.where(dead_mask, self.DEAD, compressed)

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
        hist_w = self.hist_width

        tokens_list: list[torch.Tensor] = []
        blocked = torch.zeros(total_tokens, dtype=torch.bool, device=dev)
        for shift in range(self.layout.max_ngram_size):
            if shift == 0:
                source = compressed
            else:
                in_chunk = local_pos >= shift
                chunk_idx = (tok_arange - shift).clamp_min(0)
                from_chunk = compressed.index_select(0, chunk_idx)
                hist_col = (hist_w - (shift - local_pos)).clamp(0, hist_w - 1)
                from_hist = history_state_cache[safe_slot_tok, hist_col].to(torch.int64)
                from_hist = torch.where(slot_tok >= 0, from_hist, self.DEAD)
                source = torch.where(in_chunk, from_chunk, from_hist)
            blocked = blocked | (abs_pos < shift) | (source == self.DEAD)
            tokens_list.append(torch.where(blocked, self.pad_id, source))

        tokens = torch.stack(tokens_list, dim=-1)  # [T, max_ngram_size] int64
        products = tokens.unsqueeze(1) * multipliers.unsqueeze(0)  # [T, n_layers, max_ngram_size]
        rolling = products[..., 0]
        hashes: list[torch.Tensor] = []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1].unsqueeze(0))
        out_hashes = torch.cat(hashes, dim=-1) + offsets.unsqueeze(0)

        # Update history_state_cache[state_ids] with trailing hist_width compressed IDs.
        if hist_w > 0 and batch_size > 0:
            self._update_history_cache(history_state_cache, compressed, seq_len_l, hist_len_l, cu_seqlens, state_ids_l)

        return out_hashes

    def _update_history_cache(
        self,
        history_state_cache: torch.Tensor,
        compressed: torch.Tensor,
        seq_len_l: torch.Tensor,
        hist_len_l: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_ids_l: torch.Tensor,
    ) -> None:
        hist_w = self.hist_width
        batch_size = seq_len_l.numel()
        dev = compressed.device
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
            old_val = torch.where(state_ids_l >= 0, old_val, self.DEAD)
            col = torch.where(from_chunk_mask, c_val, torch.where(from_old_mask, old_val, self.DEAD))
            new_cols.append(col)
        new_hist = torch.stack(new_cols, dim=-1).to(history_state_cache.dtype).contiguous()

        if dev.type == 'cuda' and triton is not None:
            _update_engram_history_kernel[(batch_size, )](
                history_state_cache,
                new_hist,
                state_ids_l,
                seq_len_l,
                history_state_cache.stride(0),
                history_state_cache.stride(1),
                new_hist.stride(0),
                new_hist.stride(1),
                HIST_WIDTH=hist_w,
            )
        else:
            valid = (state_ids_l >= 0) & (seq_len_l > 0)
            if valid.any():
                history_state_cache[state_ids_l[valid]] = new_hist[valid]


def _resolve_placement(
    placement: str,
    world_size: int,
    device: torch.device | str | None = None,
) -> str:
    resolved = placement.strip().lower()
    if resolved == 'auto':
        env_val = _read_env_setting(
            'engram_placement',
            'LMDEPLOY_ENGRAM_PLACEMENT',
            'auto',
            lambda s: s.strip().lower(),
        )
        resolved = str(env_val).strip().lower()
    if resolved == 'auto':
        if world_size >= 8:
            return 'gpu'
        peer_ok, local_ws = check_intra_node_nvlink_p2p(device=device)
        if peer_ok and local_ws >= 8:
            return 'gpu'
        return 'cpu'
    if resolved not in ('cpu', 'gpu'):
        raise ValueError(f'Invalid Engram placement {placement!r}; expected auto, cpu, or gpu')
    return resolved


resolve_engram_placement = _resolve_placement


def _engram_frozen_enabled() -> bool:
    return bool(_read_env_setting('v41_engram_frozen', 'LMDEPLOY_V41_ENGRAM_FROZEN', True, _parse_env_bool))


def _dequant_fp8_e8m0_cpu(w_u8: torch.Tensor, s_u8: torch.Tensor, block_size: int,
                          out_dtype: torch.dtype) -> torch.Tensor:
    vals = w_u8.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, block_size))
    scales = s_u8.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return (vals * scales).flatten(-2).to(out_dtype)


def _dedup_uva_ids(flat_ids):
    """Fixed-capacity unique + inverse. Keep the dynamic row count on the GPU."""
    keys, order = flat_ids.sort()
    starts = torch.empty_like(keys, dtype=torch.bool)
    starts[:1].fill_(True)
    torch.ne(keys[1:], keys[:-1], out=starts[1:])
    ranks = starts.cumsum(0, dtype=torch.int32)
    unique = torch.empty_like(keys)
    inverse = torch.empty_like(order)
    n = keys.numel()
    _compact_engram_ids_kernel[(triton.cdiv(n, 256),)](keys, order, ranks, unique, inverse, n, BLOCK=256)
    return unique, inverse, ranks[-1:]


def _gather_pinned_rows(weight, scale, idx, out_w, out_s):
    """Partition independent contiguous destinations across the reusable host worker pool."""
    @torch.inference_mode()
    def gather(start, end):
        torch.index_select(weight, 0, idx[start:end], out=out_w[start:end])
        torch.index_select(scale, 0, idx[start:end], out=out_s[start:end])

    n = idx.numel()
    if n < 4096:
        gather(0, n)
        return
    step = (n + _DMA_WORKERS - 1) // _DMA_WORKERS
    jobs = [_DMA_POOL.submit(gather, i, min(n, i + step)) for i in range(0, n, step)]
    # Finish every write before scratch can be reused, including on an index error.
    wait(jobs)
    for job in jobs:
        job.result()


class EngramTableStore:
    """Non-``nn.Module`` holder for raw ``uint8`` Engram weight/scale tensors.

    Because this is NOT an ``nn.Module`` (and tensors are not ``nn.Parameter``s),
    ``model.to(device)`` will never accidentally move CPU-resident ``/dev/shm``
    Engram tables onto CUDA.
    """

    def __init__(
        self,
        num_embeddings: int,
        head_dim: int,
        block_size: int = _ENGRAM_BLOCK_SIZE,
        placement: str = 'cpu',
        device: torch.device | str | None = None,
    ):
        self.num_embeddings = num_embeddings
        self.head_dim = head_dim
        self.block_size = block_size
        self.placement = placement
        self.device = torch.device(device) if device is not None else torch.device('cpu')

        self.weight: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None
        self._weight_populated: bool = False
        self._scale_populated: bool = False
        self.uva_weight: torch.Tensor | None = None
        self.uva_weight_fp8: torch.Tensor | None = None
        self.uva_scale: torch.Tensor | None = None
        self.vocab_start_idx: int = 0
        self.vocab_end_idx: int = 0
        self._shm_handle: ShmTableHandle | None = None
        self._peer_handle: PeerTableHandle | None = None
        self._persistent_cache_key: tuple[str, str, int, int] | None = None
        self._mutated_online: bool = False
        self._shm_pg: Any = None
        self._shm_rank: int = 0
        self._shm_world_size: int = 1
        self._dma_lock = threading.Lock()
        self._dma_done: torch.cuda.Event | None = None
        self._pin_idx: torch.Tensor | None = None
        self._pin_w: torch.Tensor | None = None
        self._pin_s: torch.Tensor | None = None
        self._dev_w: torch.Tensor | None = None
        self._dev_s: torch.Tensor | None = None
        self._offloaded_weight: torch.Tensor | None = None
        self._offloaded_scale: torch.Tensor | None = None
        self._offloaded_peer_meta: tuple[Any, Any, int, int, int] | None = None
        self._last_load_kwargs: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return (self.weight is not None and self.scale is not None and self._weight_populated
                and self._scale_populated)

    @property
    def has_uva(self) -> bool:
        return self.placement == 'cpu' and self.uva_weight_fp8 is not None and self.uva_scale is not None

    @property
    def has_peer(self) -> bool:
        return self.placement == 'gpu' and self._peer_handle is not None and self._peer_handle.is_ready

    def set_tables(
        self,
        weight_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        vocab_start_idx: int,
        vocab_end_idx: int,
        shm_handle: ShmTableHandle | PeerTableHandle | None = None,
        *,
        weight_populated: bool = True,
        scale_populated: bool = True,
    ) -> None:
        is_peer = isinstance(shm_handle, PeerTableHandle)
        new_peer: PeerTableHandle | None = shm_handle if is_peer else None
        new_shm: ShmTableHandle | None = None if is_peer else shm_handle
        if self._shm_handle is not new_shm or self._peer_handle is not new_peer:
            self.close()
        else:
            self.weight = None
            self.scale = None
            self._weight_populated = False
            self._scale_populated = False
            self.uva_weight = None
            self.uva_weight_fp8 = None
            self.uva_scale = None
            self.clear_scratch()
        self.weight = weight_u8
        self.scale = scale_u8
        self._weight_populated = bool(weight_populated)
        self._scale_populated = bool(scale_populated)
        self.vocab_start_idx = vocab_start_idx
        self.vocab_end_idx = vocab_end_idx
        self._shm_handle = new_shm
        self._peer_handle = new_peer
        self._persistent_cache_key = new_shm._cache_key if new_shm is not None else None
        self._mutated_online = False
        self._shm_pg = new_shm._shm_pg if new_shm is not None else None
        self._shm_rank = new_shm._shm_rank if new_shm is not None else 0
        self._shm_world_size = new_shm._shm_world_size if new_shm is not None else 1
        if new_shm is not None and new_shm.has_uva:
            assert new_shm.uva_weight is not None and new_shm.uva_scale is not None
            self.uva_weight = new_shm.uva_weight
            self.uva_weight_fp8 = new_shm.uva_weight.view(torch.float8_e4m3fn)
            self.uva_scale = new_shm.uva_scale

    def _ensure_pin_scratch(self, total_rows: int, device: torch.device) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scale_cols = self.head_dim // self.block_size
        if (self._pin_idx is None or self._pin_idx.numel() < total_rows or self._dev_w is None
                or self._dev_w.device != device):
            try:
                self._pin_idx = torch.empty(total_rows, dtype=torch.long, pin_memory=True)
                self._pin_w = torch.empty((total_rows, self.head_dim), dtype=torch.uint8, pin_memory=True)
                self._pin_s = torch.empty((total_rows, scale_cols), dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pin_idx = torch.empty(total_rows, dtype=torch.long)
                self._pin_w = torch.empty((total_rows, self.head_dim), dtype=torch.uint8)
                self._pin_s = torch.empty((total_rows, scale_cols), dtype=torch.uint8)
            self._dev_w = torch.empty((total_rows, self.head_dim), dtype=torch.uint8, device=device)
            self._dev_s = torch.empty((total_rows, scale_cols), dtype=torch.uint8, device=device)
        assert (self._pin_idx is not None and self._pin_w is not None and self._pin_s is not None
                and self._dev_w is not None and self._dev_s is not None)
        return (
            self._pin_idx[:total_rows],
            self._pin_w[:total_rows],
            self._pin_s[:total_rows],
            self._dev_w[:total_rows],
            self._dev_s[:total_rows],
        )

    def clear_scratch(self) -> None:
        with self._dma_lock:
            self._clear_scratch_locked()

    def _clear_scratch_locked(self) -> None:
        if self._dma_done is not None:
            self._dma_done.synchronize()
            self._dma_done = None
        self._pin_idx = None
        self._pin_w = None
        self._pin_s = None
        self._dev_w = None
        self._dev_s = None

    def load_from_source(self, **kwargs) -> None:
        self._last_load_kwargs = dict(kwargs)
        weight_u8, scale_u8, v_start, v_end, handle = load_engram_weights(
            num_embeddings=self.num_embeddings,
            head_dim=self.head_dim,
            block_size=self.block_size,
            placement=self.placement,
            **kwargs,
        )
        self.set_tables(weight_u8, scale_u8, v_start, v_end, handle)

    def prefill_mode(self, force_uva: bool) -> str:
        mode = os.environ.get('LMDEPLOY_ENGRAM_PREFILL_MODE', 'auto').strip().lower()
        if mode not in ('auto', 'uva_dedup', 'dma_dedup', 'uva_raw'):
            raise ValueError(f'Invalid LMDEPLOY_ENGRAM_PREFILL_MODE={mode}')
        if not self.has_uva:
            return 'dma_dedup'
        if mode == 'auto':
            # Standalone synchronous lookup retains its 1025-token pinned crossover.
            return 'uva_dedup' if force_uva else 'dma_dedup'
        return mode

    def _lookup_uva_dedup(self, flat_ids, dtype):
        unique, inv, count = _dedup_uva_ids(flat_ids)
        ctas = max(1, int(os.environ.get('LMDEPLOY_ENGRAM_UVA_PERSISTENT_CTAS', '32')))
        out = torch.empty((flat_ids.numel(), self.head_dim), dtype=dtype, device=flat_ids.device)
        block_d = triton.next_power_of_2(self.head_dim)
        rows = max(1, 2048 // block_d)
        _engram_persistent_gather_dequant_fp8_kernel[(min(ctas, triton.cdiv(flat_ids.numel(), rows)),)](
            unique, count, self.uva_weight_fp8, self.uva_scale, out, self.num_embeddings,
            D=self.head_dim, GROUP_SIZE=self.block_size, ROWS=rows, BLOCK_D=block_d, num_warps=4)
        return out.index_select(0, inv)

    def _lookup_dma_dedup(self, flat_ids, dtype):
        # Events order device copies. The lock also serializes host buffer writes.
        with self._dma_lock:
            return self._lookup_dma_locked(flat_ids, dtype)

    def _lookup_dma_locked(self, flat_ids, dtype):
        # The model dispatches this blocking D2H on its prefetch worker, ahead of L0.
        unique, inv = torch.unique(flat_ids, sorted=True, return_inverse=True)
        n = unique.numel()
        dev = flat_ids.device
        if self._dma_done is not None:
            torch.cuda.current_stream(dev).wait_event(self._dma_done)
        buffers = self._ensure_pin_scratch(flat_ids.numel(), dev)
        idx, pin_w, pin_s, w, s = (buf[:n] for buf in buffers)
        idx.copy_(unique, non_blocking=False)
        _gather_pinned_rows(self.weight, self.scale, idx, pin_w, pin_s)
        if self._dma_done is None:
            self._dma_done = torch.cuda.Event()
        try:
            w.copy_(pin_w, non_blocking=True)
            s.copy_(pin_s, non_blocking=True)
            out = torch.empty((n, self.head_dim), dtype=dtype, device=dev)
            _engram_dequant_fp8_kernel[(n,)](
                w.view(torch.float8_e4m3fn), s, out, w.stride(0), s.stride(0), out.stride(0),
                D=self.head_dim, GROUP_SIZE=self.block_size, BLOCK_D=triton.next_power_of_2(self.head_dim))
        finally:
            self._dma_done.record()
        return out.index_select(0, inv)

    def lookup_local(
        self,
        hash_ids: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        force_uva: bool = False,
    ) -> torch.Tensor:
        """Gather and dequantize ``hash_ids`` ``[T, C]`` -> ``[T, C, head_dim]`` without ``all_reduce``."""
        if not self.is_loaded:
            raise RuntimeError('EngramTableStore has not been loaded yet.')
        assert self.weight is not None and self.scale is not None
        out_shape = (*hash_ids.shape, self.head_dim)
        total_rows = hash_ids.numel()
        dev = hash_ids.device
        if total_rows == 0:
            return torch.empty(out_shape, dtype=out_dtype, device=dev)

        flat_ids = hash_ids.reshape(-1)
        num_tokens = int(hash_ids.shape[0]) if hash_ids.ndim >= 2 else 1
        if self.placement == 'cpu':
            is_capturing = dev.type == 'cuda' and torch.cuda.is_current_stream_capturing()
            if is_capturing and not self.has_uva:
                raise RuntimeError('CPU Engram requires UVA (LMDEPLOY_ENGRAM_CPU_UVA=1) during CUDA graph capture.')
            if dev.type == 'cuda' and triton is not None and not is_capturing:
                if num_tokens > _ENGRAM_UVA_MAX_TOKENS:
                    mode = self.prefill_mode(force_uva)
                    if mode == 'uva_dedup':
                        return self._lookup_uva_dedup(flat_ids, out_dtype).view(out_shape)
                    if mode == 'dma_dedup':
                        return self._lookup_dma_dedup(flat_ids, out_dtype).view(out_shape)
                elif force_uva and self.has_uva and num_tokens >= 256 and self.prefill_mode(True) == 'uva_dedup':
                    return self._lookup_uva_dedup(flat_ids, out_dtype).view(out_shape)
            if self.has_uva and dev.type == 'cuda' and triton is not None:
                assert self.uva_weight_fp8 is not None and self.uva_scale is not None
                out = torch.empty((total_rows, self.head_dim), dtype=out_dtype, device=dev)
                block_d = triton.next_power_of_2(self.head_dim)
                _engram_gather_dequant_fp8_kernel[(total_rows, )](
                    flat_ids,
                    self.uva_weight_fp8,
                    self.uva_scale,
                    out,
                    0,
                    self.num_embeddings,
                    int(self.uva_weight_fp8.stride(0)),
                    int(self.uva_scale.stride(0)),
                    int(out.stride(0)),
                    D=self.head_dim,
                    GROUP_SIZE=self.block_size,
                    BLOCK_D=block_d,
                )
                return out.view(out_shape)

            idx_cpu = flat_ids.detach().to('cpu', dtype=torch.long)
            w_cpu = self.weight.index_select(0, idx_cpu)
            s_cpu = self.scale.index_select(0, idx_cpu)
            if dev.type == 'cuda' and triton is not None:
                w_dev = w_cpu.to(dev, non_blocking=True)
                s_dev = s_cpu.to(dev, non_blocking=True)
                out = torch.empty((total_rows, self.head_dim), dtype=out_dtype, device=dev)
                block_d = triton.next_power_of_2(self.head_dim)
                _engram_dequant_fp8_kernel[(total_rows, )](
                    w_dev.view(torch.float8_e4m3fn),
                    s_dev,
                    out,
                    w_dev.stride(0),
                    s_dev.stride(0),
                    out.stride(0),
                    D=self.head_dim,
                    GROUP_SIZE=self.block_size,
                    BLOCK_D=block_d,
                )
            else:
                out = _dequant_fp8_e8m0_cpu(w_cpu, s_cpu, self.block_size, out_dtype).to(dev)
            return out.view(out_shape)

        # GPU row-sharded placement (direct NVLink peer HBM gather or local shard + all_reduce).
        valid_end = min(self.vocab_end_idx, self.num_embeddings)
        if self.has_peer and self.weight.device.type == 'cuda' and triton is not None:
            peer = self._peer_handle
            assert (peer is not None and peer.w_ptrs is not None and peer.s_ptrs is not None
                    and peer.starts is not None)
            idx_dev = flat_ids if flat_ids.device == self.weight.device else flat_ids.to(self.weight.device)
            out = torch.empty((total_rows, self.head_dim), dtype=out_dtype, device=self.weight.device)
            block_d = triton.next_power_of_2(self.head_dim)
            log2_world = max(0, (peer.peer_world_size - 1).bit_length())
            _engram_gather_dequant_peer_fp8_kernel[(total_rows, )](
                idx_dev,
                peer.w_ptrs,
                peer.s_ptrs,
                peer.starts,
                out,
                self.num_embeddings,
                int(self.head_dim),
                int(self.head_dim // self.block_size),
                int(out.stride(0)),
                D=self.head_dim,
                GROUP_SIZE=self.block_size,
                BLOCK_D=block_d,
                LOG2_WORLD=log2_world,
            )
        elif self.weight.device.type == 'cuda' and triton is not None:
            idx_dev = flat_ids if flat_ids.device == self.weight.device else flat_ids.to(self.weight.device)
            out = torch.empty((total_rows, self.head_dim), dtype=out_dtype, device=self.weight.device)
            block_d = triton.next_power_of_2(self.head_dim)
            _engram_gather_dequant_fp8_kernel[(total_rows, )](
                idx_dev,
                self.weight.view(torch.float8_e4m3fn),
                self.scale,
                out,
                self.vocab_start_idx,
                valid_end,
                int(self.weight.stride(0)),
                int(self.scale.stride(0)),
                int(out.stride(0)),
                D=self.head_dim,
                GROUP_SIZE=self.block_size,
                BLOCK_D=block_d,
            )
        else:
            idx_l = flat_ids.to(self.weight.device, dtype=torch.long)
            out_of_bounds = (idx_l < self.vocab_start_idx) | (idx_l >= valid_end)
            local_idx = (idx_l - self.vocab_start_idx).masked_fill(out_of_bounds, 0)
            w_rows = self.weight.index_select(0, local_idx)
            s_rows = self.scale.index_select(0, local_idx)
            out = _dequant_fp8_e8m0_cpu(w_rows, s_rows, self.block_size, out_dtype)
            out = out.masked_fill(out_of_bounds.unsqueeze(-1), 0)

        if out.device != dev:
            out = out.to(dev)
        return out.view(out_shape)

    def lookup(
        self,
        hash_ids: torch.Tensor,
        tp_group=None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gather & dequantize ``hash_ids`` ``[T, C]`` -> ``[T, C, head_dim]`` (``all_reduce`` if non-peer GPU)."""
        out = self.lookup_local(hash_ids, out_dtype=out_dtype)
        if self.placement == 'gpu' and not self.has_peer and out.numel() > 0:
            pg, world_size, _ = unwrap_dist_group(tp_group, prefer_cpu=False)
            if world_size > 1 and pg is not None:
                dist.all_reduce(out, group=pg)
        return out

    def on_sleep(self, level: int = 1) -> None:
        self.clear_scratch()
        if self.placement == 'cpu':
            if level >= 2:
                # Clear all exported mmap views BEFORE detaching handle (no BufferError).
                self.weight = None
                self.scale = None
                self._weight_populated = False
                self._scale_populated = False
                self.uva_weight = None
                self.uva_weight_fp8 = None
                self.uva_scale = None
                handle = self._shm_handle
                self._shm_handle = None
                mutated = self._mutated_online
                self._mutated_online = False
                self._shm_pg = None
                self._shm_rank = 0
                self._shm_world_size = 1
                if handle is not None:
                    if not mutated and handle._cache_key is not None and handle.is_alive:
                        # Keep handle's CUDA UVA registration ALIVE while parked for 0.0s RL wakeup!
                        self._persistent_cache_key = handle._cache_key
                        park_persistent_cpu_shm_handle(handle)
                    else:
                        if handle._cache_key is not None and self._persistent_cache_key == handle._cache_key:
                            self._persistent_cache_key = None
                        release_persistent_cpu_shm_handle(handle._cache_key, handle)
            return
        # GPU placement.
        if level == 1:
            if self.is_loaded and self._offloaded_weight is None:
                assert self.weight is not None and self.scale is not None
                # Pageable CPU offload avoids pinned allocator exhaustion on large tables.
                self._offloaded_weight = self.weight.to('cpu', copy=True)
                self._offloaded_scale = self.scale.to('cpu', copy=True)
                peer = self._peer_handle
                if peer is not None:
                    self._offloaded_peer_meta = (
                        peer.peer_gpu_pg,
                        peer.peer_cpu_pg,
                        peer.peer_rank,
                        peer.peer_world_size,
                        peer.part_rows,
                    )
                else:
                    self._offloaded_peer_meta = None
                self.weight = None
                self.scale = None
                self._weight_populated = False
                self._scale_populated = False
                self._peer_handle = None
                if peer is not None:
                    peer.close(barrier=True)
        else:
            self._offloaded_weight = None
            self._offloaded_scale = None
            self._offloaded_peer_meta = None
            self.close(barrier=True)

    def on_wakeup(self) -> None:
        if self.placement == 'gpu' and self._offloaded_weight is not None:
            assert self._offloaded_scale is not None
            if self._offloaded_peer_meta is not None:
                peer_gpu_pg, peer_cpu_pg, peer_rank, peer_ws, part_rows = self._offloaded_peer_meta
                scale_cols = self.head_dim // self.block_size
                w_buf, s_buf, peer_handle = allocate_and_connect_peer_shard(
                    part_rows,
                    self.head_dim,
                    scale_cols,
                    self.device,
                    peer_gpu_pg,
                    peer_cpu_pg,
                    peer_rank,
                    peer_ws,
                )
                try:
                    w_buf.copy_(self._offloaded_weight, non_blocking=False)
                    s_buf.copy_(self._offloaded_scale, non_blocking=False)
                    torch.cuda.synchronize(self.device)
                    peer_handle.barrier()
                except BaseException:
                    w_buf = None  # type: ignore[assignment]
                    s_buf = None  # type: ignore[assignment]
                    peer_handle.close(barrier=False)
                    raise
                self.set_tables(w_buf, s_buf, self.vocab_start_idx, self.vocab_end_idx, peer_handle)
                self._offloaded_peer_meta = None
            else:
                self.weight = self._offloaded_weight.to(self.device)
                self.scale = self._offloaded_scale.to(self.device)
                self._weight_populated = True
                self._scale_populated = True
            self._offloaded_weight = None
            self._offloaded_scale = None
            return
        if not self.is_loaded and not self._mutated_online and self._last_load_kwargs is not None:
            self.load_from_source(**self._last_load_kwargs)

    def close(self, *, barrier: bool = False) -> None:
        self.weight = None
        self.scale = None
        self._weight_populated = False
        self._scale_populated = False
        self.uva_weight = None
        self.uva_weight_fp8 = None
        self.uva_scale = None
        self._mutated_online = False
        self._shm_pg = None
        self._shm_rank = 0
        self._shm_world_size = 1
        self.clear_scratch()
        peer = self._peer_handle
        self._peer_handle = None
        if peer is not None:
            peer.close(barrier=barrier)
        handle = self._shm_handle
        self._shm_handle = None
        if handle is not None:
            cache_key = handle._cache_key
            if cache_key is not None and self._persistent_cache_key == cache_key:
                self._persistent_cache_key = None
            release_persistent_cpu_shm_handle(cache_key, handle)

    def on_release(self) -> None:
        """Hard-close all GPU/offloaded/persistent ``/dev/shm`` Engram resources."""
        self.weight = None
        self.scale = None
        self._weight_populated = False
        self._scale_populated = False
        self.uva_weight = None
        self.uva_weight_fp8 = None
        self.uva_scale = None
        self._offloaded_weight = None
        self._offloaded_scale = None
        self._offloaded_peer_meta = None
        self._mutated_online = False
        self._shm_pg = None
        self._shm_rank = 0
        self._shm_world_size = 1
        self.clear_scratch()
        peer = self._peer_handle
        self._peer_handle = None
        if peer is not None:
            peer.close(barrier=False)
        handle = self._shm_handle
        self._shm_handle = None
        cache_key = self._persistent_cache_key
        self._persistent_cache_key = None
        if handle is not None:
            release_persistent_cpu_shm_handle(handle._cache_key or cache_key, handle)
        elif cache_key is not None:
            release_persistent_cpu_shm_handle(cache_key, None)


class V41Engram(nn.Module):
    """DeepSeek-V4.1 Engram n-gram lookup and gated residual injection module."""

    def __init__(
        self,
        layer_id: int,
        layer_hash_index: int,
        layout: EngramLayout,
        hidden_size: int,
        hc_mult: int = 4,
        norm_eps: float = 1e-20,
        quant_config: Any = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        placement: str = 'auto',
    ):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.layout = layout
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps
        self.clamp_value = 1e-6
        self._tp_group = None
        self._peer_gpu_group = None
        self._peer_cpu_group = None

        tp_world_size, _ = get_tp_world_rank('attn')
        self.placement = _resolve_placement(placement, tp_world_size, device=device)
        in_features = layout.n_hash_cols * layout.head_dim
        out_features = hidden_size * (hc_mult + 1)
        self.wkv = build_linear(
            in_features=in_features,
            out_features=out_features,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
            quant_config=quant_config,
            prefix=f'layers.{layer_id}.engram.wkv',
        )
        param_dtype = dtype if dtype is not None else torch.bfloat16
        self.q_weight = nn.Parameter(torch.ones(hc_mult, hidden_size, dtype=param_dtype, device=device),
                                     requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(hc_mult, hidden_size, dtype=param_dtype, device=device),
                                     requires_grad=False)
        self.store = EngramTableStore(
            num_embeddings=layout.num_embeddings[layer_hash_index],
            head_dim=layout.head_dim,
            block_size=_ENGRAM_BLOCK_SIZE,
            placement=self.placement,
            device=device,
        )

    @staticmethod
    def embed_tensor_names(layer_id: int) -> tuple[str, str]:
        """Return checkpoint ``(weight_name, scale_name)`` for ``layer_id``."""
        return (
            f'layers.{layer_id}.engram.embed.weight',
            f'layers.{layer_id}.engram.embed.scale',
        )

    def load_embed_from_source(
        self,
        model_path: str,
        runai_uri: str | None = None,
        tensor_name_prefix: str | None = None,
        tp_group=None,
        *,
        peer_group=None,
        peer_cpu_group=None,
        device: torch.device | str | None = None,
        runai_config: dict | None = None,
        chunk_bytes: int | None = None,
        max_workers: int | None = None,
        shm_dir: str = '/dev/shm',
        s3_client=None,
    ) -> None:
        """Load the external FP8+E8M0 embedding table via parallel byte-range reads."""
        if tensor_name_prefix is None:
            weight_name, scale_name = self.embed_tensor_names(self.layer_id)
        else:
            prefix = tensor_name_prefix.rstrip('.')
            weight_name, scale_name = f'{prefix}.weight', f'{prefix}.scale'
        self._tp_group = tp_group
        self._peer_gpu_group = peer_group
        self._peer_cpu_group = peer_cpu_group
        target_device = torch.device(device) if device is not None else self.q_weight.device
        if self.store.placement == 'gpu':
            self.store.device = target_device
        self.store.load_from_source(
            model_path=model_path,
            weight_name=weight_name,
            scale_name=scale_name,
            layer_id=self.layer_id,
            device=target_device,
            runai_uri=runai_uri,
            tp_group=tp_group,
            peer_group=peer_group,
            peer_cpu_group=peer_cpu_group,
            runai_config=runai_config,
            chunk_bytes=chunk_bytes,
            max_workers=max_workers,
            shm_dir=shm_dir,
            s3_client=s3_client,
        )

    def on_sleep(self, level: int = 1) -> None:
        self.store.on_sleep(level)

    def on_wakeup(self) -> None:
        self.store.on_wakeup()

    def on_release(self) -> None:
        """Hard-release all GPU/offloaded/cached ``/dev/shm`` Engram resources."""
        self.store.on_release()

    def _validate_online_embed_inputs(self, name: str, tensor: torch.Tensor) -> tuple[bool, torch.Tensor]:
        """Validate online Engram update preconditions and return ``(is_weight, raw_uint8_view)``."""
        if _engram_frozen_enabled():
            raise RuntimeError(
                'DeepSeek-V4.1 Engram embedding tables are frozen during online weight updates; '
                'set LMDEPLOY_V41_ENGRAM_FROZEN=0 to allow online Engram updates.'
            )
        if self.store._offloaded_weight is not None or self.store._offloaded_scale is not None:
            raise RuntimeError(
                'Cannot update offloaded GPU Engram table during sleep(1); call wakeup(["weights"]) first.'
            )
        if name.endswith('.weight') or name == 'weight':
            is_weight = True
            allowed_dtypes: tuple[torch.dtype, ...] = (torch.float8_e4m3fn, torch.uint8)
            expected_shape = (self.store.num_embeddings, self.store.head_dim)
        elif name.endswith('.scale') or name == 'scale':
            is_weight = False
            allowed_dtypes = ((torch.float8_e8m0fnu, torch.uint8)
                              if hasattr(torch, 'float8_e8m0fnu') else (torch.uint8, ))
            expected_shape = (self.store.num_embeddings, self.store.head_dim // self.store.block_size)
        else:
            raise ValueError(f'Unsupported Engram embedding tensor name: {name!r}')

        if tensor.dtype not in allowed_dtypes:
            kind = 'weight' if is_weight else 'scale'
            raise ValueError(
                f'Unsupported dtype {tensor.dtype} for online Engram {kind} {name!r}; '
                f'expected one of {allowed_dtypes}.'
            )
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f'Shape mismatch for online Engram tensor {name!r}: '
                f'got {tuple(tensor.shape)}, expected {expected_shape}.'
            )

        # Always view as raw uint8 before any slicing/copy so float8_e8m0fnu bytes are never cast numerically.
        raw = tensor.detach()
        try:
            src_u8 = raw.view(torch.uint8)
        except RuntimeError:
            src_u8 = raw.contiguous().view(torch.uint8)
        return is_weight, src_u8

    def _check_update_identity(self, pg, world, tx_id, name, is_weight, local_err, message):
        ident = (tx_id, int(self.layer_id), str(name), is_weight)
        status = [None] * world
        torch_dist.all_gather_object(status, (local_err is None, local_err, ident), group=pg)
        errors = [err for ok, err, _ in status if not ok]
        if len({identity for _, _, identity in status}) != 1:
            errors.append(f'tensor identity mismatch: {[item[2] for item in status]}')
        if errors:
            raise RuntimeError(f'{message}: {"; ".join(errors)}')

    def load_online_embed_tensor(self, name: str, tensor: torch.Tensor, *, tx_id: int | None = None,
                                 prior_error: str | None = None) -> None:
        """Apply (or reject when frozen) an online Engram embedding update in-place via raw ``uint8``."""
        shm_pg = self.store._shm_pg
        shm_ws = self.store._shm_world_size
        shm_rank = self.store._shm_rank
        shared_cpu_shm = (self.store.placement == 'cpu' and self.store._shm_handle is not None and shm_pg is not None
                          and shm_ws > 1)

        if shared_cpu_shm:
            # Exchange pre-write validation across shm_pg BEFORE rank 0 writes so a failing rank
            # never leaves peers hung on a barrier.
            is_weight = None
            src_u8: torch.Tensor | None = None
            local_err = prior_error
            try:
                is_weight, src_u8 = self._validate_online_embed_inputs(name, tensor)
                if self.store.has_uva and torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception as exc:
                local_err = prior_error or f'rank {shm_rank}: {type(exc).__name__}: {exc}'

            self._check_update_identity(shm_pg, shm_ws, tx_id, name, is_weight, local_err,
                                        'Online Engram update aborted before shared shm write')
            assert src_u8 is not None
            dst_u8 = self.store.weight if is_weight else self.store.scale
            assert dst_u8 is not None

            self.store._mutated_online = True
            evict_persistent_cpu_shm_handle(self.store._persistent_cache_key, self.store._shm_handle)
            self.store._persistent_cache_key = None

            write_err: str | None = None
            if shm_rank == 0:
                try:
                    src_cpu = src_u8 if src_u8.device.type == 'cpu' else src_u8.to('cpu')
                    with torch.inference_mode(dst_u8.is_inference()), torch.no_grad():
                        dst_u8.copy_(src_cpu)
                except Exception as exc:
                    write_err = f'rank 0 write failed: {type(exc).__name__}: {exc}'

            post_status: list[tuple[bool, str | None]] = [(False, None)] * shm_ws
            torch_dist.all_gather_object(post_status, (write_err is None, write_err), group=shm_pg)
            if not all(ok for ok, _ in post_status):
                if is_weight:
                    self.store._weight_populated = False
                else:
                    self.store._scale_populated = False
                errs = [msg for ok, msg in post_status if not ok and msg]
                raise RuntimeError(f'Online Engram shared shm write failed: {"; ".join(errs)}')

            if is_weight:
                self.store._weight_populated = True
            else:
                self.store._scale_populated = True
            return

        # NVLink peer-sharded GPU path (active PeerTableHandle or unloaded store with peer_group):
        # run two-phase cross-peer validation & write consensus so peer HBM shards stay coherent
        # and asymmetric rank errors never hang on a peer barrier.
        peer_gpu_pg = None
        peer_cpu_pg = None
        peer_ws = 1
        peer_rank = 0
        if self.store.placement == 'gpu':
            if self.store.has_peer:
                peer_hdl = self.store._peer_handle
                assert peer_hdl is not None
                peer_gpu_pg = peer_hdl.peer_gpu_pg
                peer_cpu_pg = peer_hdl.peer_cpu_pg
                peer_ws = peer_hdl.peer_world_size
                peer_rank = peer_hdl.peer_rank
            elif self._peer_gpu_group is not None:
                peer_gpu_pg, peer_ws, peer_rank = unwrap_dist_group(self._peer_gpu_group, prefer_cpu=False)
                if peer_gpu_pg is not None and peer_ws > 1:
                    cand_cpu = (self._peer_cpu_group
                                if self._peer_cpu_group is not None else get_local_host_cpu_group())
                    peer_cpu_pg, cpu_ws, _ = unwrap_dist_group(cand_cpu, prefer_cpu=True)
                    if peer_cpu_pg is None or cpu_ws != peer_ws:
                        peer_cpu_pg = peer_gpu_pg

        peer_sync_pg = peer_cpu_pg if peer_cpu_pg is not None else peer_gpu_pg
        if self.store.placement == 'gpu' and peer_gpu_pg is not None and peer_sync_pg is not None and peer_ws > 1:
            is_weight = None
            src_u8 = None
            local_err = prior_error
            target_dev = self.store.device if self.store.device.type != 'meta' else self.q_weight.device
            if target_dev.type == 'meta':
                target_dev = (torch.device('cuda', torch.cuda.current_device())
                              if torch.cuda.is_available() else torch.device('cpu'))
            need_alloc = self.store.weight is None or self.store.scale is None
            part = (self.store.num_embeddings + peer_ws - 1) // peer_ws
            scale_cols = self.store.head_dim // self.store.block_size
            try:
                is_weight, src_u8 = self._validate_online_embed_inputs(name, tensor)
                if need_alloc:
                    weight_bytes = part * self.store.head_dim
                    scale_bytes = part * scale_cols
                    scale_offset = ((weight_bytes + 255) // 256) * 256
                    required_bytes = max(256, ((scale_offset + scale_bytes + 255) // 256) * 256)
                    _check_cuda_free_memory(target_dev, required_bytes, self.layer_id, peer_ws, peer_rank)
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize(target_dev if target_dev.type == 'cuda' else None)
            except Exception as exc:
                local_err = prior_error or f'rank {peer_rank}: {type(exc).__name__}: {exc}'

            self._check_update_identity(peer_sync_pg, peer_ws, tx_id, name, is_weight, local_err,
                                        'Online Engram peer update aborted before write')
            assert src_u8 is not None
            if need_alloc:
                v_start = peer_rank * part
                v_end = v_start + part
                self.store.device = target_dev
                w_buf, s_buf, new_peer_hdl = allocate_and_connect_peer_shard(
                    part,
                    self.store.head_dim,
                    scale_cols,
                    target_dev,
                    peer_gpu_pg,
                    peer_sync_pg,
                    peer_rank,
                    peer_ws,
                )
                w_buf.zero_()
                s_buf.zero_()
                torch.cuda.synchronize(target_dev)
                new_peer_hdl.barrier()
                self.store.set_tables(
                    w_buf,
                    s_buf,
                    v_start,
                    v_end,
                    new_peer_hdl,
                    weight_populated=False,
                    scale_populated=False,
                )

            active_peer = self.store._peer_handle
            assert active_peer is not None
            active_peer.barrier()

            dst_u8 = self.store.weight if is_weight else self.store.scale
            assert dst_u8 is not None
            self.store._mutated_online = True

            write_err: str | None = None
            try:
                v_start = self.store.vocab_start_idx
                valid_end = min(self.store.vocab_end_idx, self.store.num_embeddings)
                valid_rows = max(0, valid_end - v_start)
                with torch.inference_mode(dst_u8.is_inference()), torch.no_grad():
                    if valid_rows > 0:
                        src_slice = src_u8[v_start:valid_end]
                        if src_slice.device != dst_u8.device:
                            src_slice = src_slice.to(dst_u8.device, non_blocking=False)
                        dst_u8[:valid_rows].copy_(src_slice)
                    if valid_rows < dst_u8.shape[0]:
                        dst_u8[valid_rows:].zero_()
                if dst_u8.device.type == 'cuda':
                    torch.cuda.synchronize(dst_u8.device)
            except Exception as exc:
                write_err = f'rank {peer_rank} write failed: {type(exc).__name__}: {exc}'

            post_status: list[tuple[bool, str | None]] = [(False, None)] * peer_ws
            torch_dist.all_gather_object(post_status, (write_err is None, write_err), group=peer_sync_pg)
            if not all(ok for ok, _ in post_status):
                if is_weight:
                    self.store._weight_populated = False
                else:
                    self.store._scale_populated = False
                errs = [msg for ok, msg in post_status if not ok and msg]
                raise RuntimeError(f'Online Engram peer write failed: {"; ".join(errs)}')

            active_peer.barrier()
            if is_weight:
                self.store._weight_populated = True
            else:
                self.store._scale_populated = True
            return

        if prior_error is not None:
            raise RuntimeError(f'Online Engram update aborted before write: {prior_error}')
        is_weight, src_u8 = self._validate_online_embed_inputs(name, tensor)

        # Allocate an owned non-cached table if empty_init=True or sleep(2)+RELOAD_ON_WAKEUP=0
        # left the store buffers unallocated. Keep both halves marked unpopulated until written
        # so sending only embed.weight without embed.scale leaves store.is_loaded == False.
        if self.store.weight is None or self.store.scale is None:
            scale_cols = self.store.head_dim // self.store.block_size
            if self.store.placement == 'gpu':
                if self._tp_group is not None:
                    _, world_size, rank = unwrap_dist_group(self._tp_group, prefer_cpu=False)
                else:
                    world_size, rank = get_tp_world_rank('attn')
                    if world_size > 1:
                        try:
                            self._tp_group = get_dist_manager().current_context().tp_group
                        except Exception:
                            pass
                part = (self.store.num_embeddings + world_size - 1) // world_size
                v_start = rank * part
                v_end = v_start + part
                valid_end = min(v_end, self.store.num_embeddings)
                valid_rows = max(0, valid_end - v_start)
                target_dev = self.store.device if self.store.device.type != 'meta' else self.q_weight.device
                if target_dev.type == 'meta':
                    target_dev = (torch.device('cuda', torch.cuda.current_device())
                                  if torch.cuda.is_available() else torch.device('cpu'))
                _check_cuda_free_memory(
                    target_dev,
                    valid_rows * (self.store.head_dim + scale_cols),
                    self.layer_id,
                    world_size,
                    rank,
                )
                self.store.device = target_dev
                w_buf = torch.zeros((part, self.store.head_dim), dtype=torch.uint8, device=target_dev)
                s_buf = torch.zeros((part, scale_cols), dtype=torch.uint8, device=target_dev)
                self.store.set_tables(
                    w_buf,
                    s_buf,
                    v_start,
                    v_end,
                    shm_handle=None,
                    weight_populated=False,
                    scale_populated=False,
                )
            else:
                w_buf = torch.zeros((self.store.num_embeddings, self.store.head_dim), dtype=torch.uint8, device='cpu')
                s_buf = torch.zeros((self.store.num_embeddings, scale_cols), dtype=torch.uint8, device='cpu')
                self.store.set_tables(
                    w_buf,
                    s_buf,
                    0,
                    self.store.num_embeddings,
                    shm_handle=None,
                    weight_populated=False,
                    scale_populated=False,
                )

        dst_u8 = self.store.weight if is_weight else self.store.scale
        assert dst_u8 is not None

        # Mark mutated and immediately evict from the frozen persistent /dev/shm cache so
        # mutated weights are never served to future sleep(2) rebuilds.
        self.store._mutated_online = True
        if self.store._shm_handle is not None or self.store._persistent_cache_key is not None:
            evict_persistent_cpu_shm_handle(self.store._persistent_cache_key, self.store._shm_handle)
            self.store._persistent_cache_key = None

        if self.store.placement == 'cpu':
            if self.store.has_uva and torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            src_cpu = src_u8 if src_u8.device.type == 'cpu' else src_u8.to('cpu')
            with torch.inference_mode(dst_u8.is_inference()), torch.no_grad():
                dst_u8.copy_(src_cpu)
        else:
            v_start = self.store.vocab_start_idx
            valid_end = min(self.store.vocab_end_idx, self.store.num_embeddings)
            valid_rows = max(0, valid_end - v_start)
            with torch.inference_mode(dst_u8.is_inference()), torch.no_grad():
                if valid_rows > 0:
                    src_slice = src_u8[v_start:valid_end]
                    if src_slice.device != dst_u8.device:
                        src_slice = src_slice.to(dst_u8.device, non_blocking=False)
                    dst_u8[:valid_rows].copy_(src_slice)
                if valid_rows < dst_u8.shape[0]:
                    dst_u8[valid_rows:].zero_()

        if is_weight:
            self.store._weight_populated = True
        else:
            self.store._scale_populated = True

    def prefetch_local(
        self,
        hash_ids: torch.Tensor,
        stream: torch.cuda.Stream,
        out_dtype: torch.dtype | None = None,
        *,
        include_wkv: bool = False,
    ) -> torch.Tensor | None:
        """Launch local gather+dequant and optionally the projection on ``stream`` without NCCL ``all_reduce``.

        CUDA-graph safe when the caller forks/joins ``stream`` via CUDA events around this
        call. Non-UVA DMA runs on the model's worker only for long eager prefills.
        A ``None`` result asks ``forward`` to compute inline.
        """
        if not self.store.is_loaded or hash_ids.device.type != 'cuda':
            return None
        if self.placement == 'cpu' and not self.store.has_uva:
            if hash_ids.size(0) <= _ENGRAM_UVA_MAX_TOKENS or torch.cuda.is_current_stream_capturing():
                return None
        if include_wkv and self.placement != 'cpu' and not self.store.has_peer:
            raise ValueError('GPU sharded Engram needs an all-reduce before projection')
        caller_stream = torch.cuda.current_stream(hash_ids.device)
        hash_2d = hash_ids.reshape(-1, self.layout.n_hash_cols)
        target_dtype = out_dtype if out_dtype is not None else self.q_weight.dtype
        with torch.cuda.stream(stream):
            emb = self.store.lookup_local(hash_2d, out_dtype=target_dtype, force_uva=self.store.has_uva)
            if include_wkv:
                emb = self.wkv(emb.flatten(-2))
        if not torch.cuda.is_current_stream_capturing():
            hash_2d.record_stream(stream)
            emb.record_stream(caller_stream)
        return emb

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        prefetched: torch.Tensor | None = None,
        prefetched_kv: torch.Tensor | None = None,
        deterministic: bool | None = None,
    ) -> torch.Tensor:
        """Inject gated Engram lookup into residual stream ``x`` (``[1, T, hc_mult, D]``)."""
        orig_shape = x.shape
        x_3d = x.reshape(-1, self.hc_mult, self.hidden_size)
        total_tokens = x_3d.shape[0]
        if deterministic is None:
            deterministic = getattr(self, 'enable_deterministic', False)
        if prefetched_kv is not None:
            if prefetched_kv.shape != (total_tokens, (self.hc_mult + 1) * self.hidden_size):
                raise ValueError('Invalid prefetched Engram projection shape')
            kv = prefetched_kv
        elif prefetched is not None:
            emb = prefetched
            if self.placement == 'gpu' and not self.store.has_peer and emb.numel() > 0:
                pg, world_size, _ = unwrap_dist_group(self._tp_group, prefer_cpu=False)
                if world_size > 1 and pg is not None:
                    dist.all_reduce(emb, group=pg)
            if emb.dtype != x.dtype:
                emb = emb.to(x.dtype)
            kv = self.wkv(emb.reshape(total_tokens, self.layout.n_hash_cols * self.layout.head_dim))
        else:
            hash_2d = hash_ids.reshape(total_tokens, self.layout.n_hash_cols)
            emb_flat = self.store.lookup(hash_2d, tp_group=self._tp_group, out_dtype=x.dtype).flatten(-2)
            kv = self.wkv(emb_flat)
        if (triton is not None and x.is_cuda and total_tokens > 0 and self.hidden_size <= 8192
                and x.dtype == torch.bfloat16 and not deterministic):
            out = torch.empty(orig_shape, device=x.device, dtype=x.dtype)
            mask = image_mask.reshape(-1).contiguous() if image_mask is not None else x
            _fused_engram_post_wkv_kernel[(total_tokens * self.hc_mult,)](
                x_3d.contiguous(), kv.contiguous(), self.q_weight.contiguous(), self.k_weight.contiguous(), mask, out,
                self.norm_eps, self.clamp_value, self.hidden_size**-0.5,
                HC=self.hc_mult, D=self.hidden_size, HAS_MASK=image_mask is not None,
                BLOCK=triton.next_power_of_2(self.hidden_size), num_warps=8,
            )
            return out
        key_all, value_all = kv.split([self.hc_mult * self.hidden_size, self.hidden_size], dim=-1)
        weight = self.q_weight.float() * self.k_weight.float()
        eps = self.norm_eps
        inv_sqrt_d = self.hidden_size**-0.5
        img_mask_1d = image_mask.reshape(total_tokens).bool() if image_mask is not None else None

        chunk_size = _ENGRAM_GATE_CHUNK_SIZE
        if total_tokens <= chunk_size:
            key = key_all.float().unflatten(-1, (self.hc_mult, self.hidden_size))
            h = x_3d.float()
            rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
            dot = (h * weight * key).sum(-1) * rstd * inv_sqrt_d
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
            if img_mask_1d is not None:
                gate = gate.masked_fill(img_mask_1d.unsqueeze(-1), 0.0)
            out = (h + gate.unsqueeze(-1) * value_all.float().unsqueeze(-2)).to(x.dtype)
            return out.view(orig_shape)

        out = torch.empty_like(x_3d)
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            h_c = x_3d[start:end].float()
            key_c = key_all[start:end].float().unflatten(-1, (self.hc_mult, self.hidden_size))
            rstd = torch.rsqrt(h_c.square().mean(-1) + eps) * torch.rsqrt(key_c.square().mean(-1) + eps)
            tmp = h_c * weight
            tmp.mul_(key_c)
            dot = tmp.sum(-1) * rstd * inv_sqrt_d
            del tmp, key_c
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
            if img_mask_1d is not None:
                gate = gate.masked_fill(img_mask_1d[start:end].unsqueeze(-1), 0.0)
            out[start:end] = (h_c + gate.unsqueeze(-1) * value_all[start:end].float().unsqueeze(-2)).to(x.dtype)
        return out.view(orig_shape)
