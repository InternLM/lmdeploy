# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM's V2 temperature and Gumbel sampler (vLLM-NCP 5dee7c98).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl


@triton.jit
def _temperature_kernel(scores, stride, temps, vocab: tl.constexpr,
                        BLOCK: tl.constexpr):
    """Apply row-wise temperature scaling to logits."""
    row = tl.program_id(0)
    temp = tl.load(temps + row)
    if temp != 0. and temp != 1.:
        ids = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ptr = scores + row * stride + ids
        v = tl.load(ptr, mask=ids < vocab, other=0.).to(tl.float32)
        tl.store(ptr, v / temp, mask=ids < vocab)


def apply_temperature(scores: torch.Tensor, temperature: torch.Tensor):
    """Scale scores in place using per-sequence temperatures."""
    rows, vocab = scores.shape
    _temperature_kernel[(rows, triton.cdiv(vocab,
                                           8192))](scores, scores.stride(0),
                                                   temperature, vocab, 8192)
    return scores


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _murmur3_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def _murmur3_hash32(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    # Keep the request-wide prefix scalar until the token offset is mixed in.
    h = (seed ^ seed).to(tl.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    return _murmur3_fmix32(h ^ 16)


@triton.jit
def _murmur3_uniform32(seed, pos, offset):
    random32 = _murmur3_hash32(seed, pos, offset)
    # Split the uint32 before converting to fp32 so backends without a native
    # uint32-to-float conversion can still use all 32 source bits. Both 16-bit
    # halves convert exactly; their sum is the correctly rounded fp32 value of
    # (random32 + 0.5) * 2**-32. In particular, the u -> 0 winning tail keeps
    # the full 32-bit source resolution instead of being truncated to 24 bits.
    hi16 = (random32 >> 16).to(tl.int32)
    lo16 = (random32 & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _log1p_neg_stable(value):
    # Preserve precision for the positive Gumbel tail without relying on a
    # backend-specific libdevice log1p. The degree-8 series has absolute error
    # below 6e-7 on [0, 0.25]; subtraction is well-conditioned elsewhere for
    # the part of the distribution that can win the argmax.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial

    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def _gumbel_kernel(scores, stride, seeds, offsets, values, indices,
                   vocab: tl.constexpr, BLOCK: tl.constexpr):
    """Compute seeded Gumbel-max candidates for a logits block."""
    row = tl.program_id(0)
    block = tl.program_id(1)
    ids = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(scores + row * stride + ids,
                mask=ids < vocab,
                other=-float('inf'))
    # Every score in a masked tile stays -inf after adding noise.
    # Retain the same leftmost index even when the entire row is masked.
    if tl.max((x != -float('inf')).to(tl.int32), axis=0) == 0:
        slot = row * tl.num_programs(1) + block
        tl.store(values + slot, -float('inf'))
        tl.store(indices + slot, block * BLOCK)
        return
    # LMDeploy tracks the sequence length. V2 keys its noise by zero-based logit position.
    pos = tl.load(offsets + row) - 1
    seed = tl.load(seeds + row)
    u = _murmur3_uniform32(seed, pos, ids)
    noise = -tl.log(-_log1p_neg_stable(u))
    score, idx = tl.max(tl.where(ids < vocab, x + noise, -float('inf')),
                        axis=0,
                        return_indices=True)
    slot = row * tl.num_programs(1) + block
    tl.store(values + slot, score)
    tl.store(indices + slot, block * BLOCK + idx)


def sample_gumbel(scores: torch.Tensor, seeds: torch.Tensor,
                  offsets: torch.Tensor):
    """Sample token indices using seeded Gumbel-max scores."""
    rows, vocab = scores.shape
    blocks = triton.cdiv(vocab, 1024)
    values = scores.new_empty((rows, blocks))
    indices = torch.empty((rows, blocks),
                          dtype=torch.int64,
                          device=scores.device)
    _gumbel_kernel[(rows, blocks)](scores,
                                   scores.stride(0), seeds.contiguous(),
                                   offsets.contiguous(), values, indices,
                                   vocab, 1024)
    return indices.gather(1, values.argmax(-1, keepdim=True)).flatten()


@triton.jit
def _mask_sorted_tail_kernel(scores, probabilities, top_p, p_stride, vocab: tl.constexpr,
                             tiles: tl.constexpr, block: tl.constexpr):
    """Skip fully masked prefixes in the multi-row top-p scan."""
    row = tl.program_id(0)
    tl.static_assert(block == 1024)
    values = scores + row * vocab
    probs = probabilities + row * vocab
    cutoff = 1. - tl.load(top_p + row * p_stride)

    # Sorting makes the last value a sufficient test for an empty tile.
    # Start at a tile boundary so that partial tiles retain their zeros.
    tile = tl.arange(0, tiles)
    last = tl.minimum((tile + 1) * block, vocab) - 1
    nonempty = tl.load(values + last) != -float('inf')
    first = tl.min(tl.where(nonempty, tile, tiles))
    offsets = tl.arange(0, block)
    carry = 0.
    for index in range(first, tl.cdiv(vocab, block)):
        ids = index * block + offsets
        buf = tl.load(probs + ids, ids < vocab, 0.)
        # Match ATen's FP32 innermost-dimension scan for wide, multi-row
        # matrices. The order of additions matters at a top-p boundary.
        buf = tl.where(offsets == 0, buf + carry, buf)
        for level in tl.static_range(10):
            span = 1 << level
            left = (offsets & (-2 * span)) + span - 1
            subtotal = tl.gather(buf, left, axis=0)
            buf = tl.where((offsets & span) != 0, buf + subtotal, buf)
        tl.store(values + ids, -float('inf'), (ids < vocab - 1) & (buf <= cutoff))
        carry = tl.sum(tl.where(offsets == block - 1, buf, 0.))


def filter_top_k_top_p(scores: torch.Tensor, k: torch.Tensor | None,
                       p: torch.Tensor | None):
    """Filter logits using per-row top-k and top-p constraints."""
    if k is None and p is None:
        return scores
    if scores.size(0) >= 8:
        from .topk_topp import apply_top_k_top_p_triton
        return apply_top_k_top_p_triton(scores, k, p)

    # V2 uses ascending PyTorch sort for batches smaller than eight.
    from lmdeploy.pytorch.backends.ncp_sampling import filter_top_k_top_p_sort, sort_and_mask_top_k

    # Single-row cumsum uses a different CUDA scan. Keep it, and keep
    # top-p-only sampling on the full scan where no prefix is masked.
    # For these wide rows the multi-row scan uses 512 threads (two
    # values each). Limit tile probes to one vector of at most 1024.
    rows, vocab = scores.shape
    if (rows > 1 and k is not None and p is not None and scores.is_cuda and 8192 <= vocab <= 2**20
            and scores.dtype == p.dtype == torch.float32):
        ordered, ids = sort_and_mask_top_k(scores, k)
        ordered = ordered.contiguous()
        block = 1024
        tiles = triton.next_power_of_2(triton.cdiv(vocab, block))
        _mask_sorted_tail_kernel[(rows,)](ordered, ordered.softmax(-1), p, p.stride(0), vocab, tiles, block)
        return scores.scatter_(1, ids, ordered)
    return filter_top_k_top_p_sort(scores, k, p)
