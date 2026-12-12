# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM's V2 temperature and Gumbel sampler (vLLM-NCP df58d359).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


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
    u = tl.maximum(tl.rand(tl.randint(seed, pos), ids), 4.6566127342e-10)
    noise = -tl.log(-libdevice.log1p(-u))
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
