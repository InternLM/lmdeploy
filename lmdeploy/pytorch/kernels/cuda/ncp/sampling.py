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


def filter_top_k_top_p(scores: torch.Tensor, k: torch.Tensor | None,
                       p: torch.Tensor | None):
    """Filter logits using per-row top-k and top-p constraints."""
    if k is None and p is None:
        return scores
    if scores.size(0) >= 8:
        from .topk_topp import apply_top_k_top_p_triton
        return apply_top_k_top_p_triton(scores, k, p)

    # V2 uses ascending PyTorch sort for batches smaller than eight.
    ordered, ids = scores.sort(dim=-1)
    if k is not None:
        threshold = ordered.gather(1, (scores.size(1) - k.long()).unsqueeze(1))
        ordered.masked_fill_(ordered < threshold, -float('inf'))
    if p is not None:
        low_tail = ordered.softmax(-1).cumsum(-1) <= (1. - p[:, None])
        low_tail[:, -1] = False
        ordered.masked_fill_(low_tail, -float('inf'))
    return scores.scatter_(1, ids, ordered)
