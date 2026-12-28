# Copyright (c) OpenMMLab. All rights reserved.
"""Triton multinomial sampling kernel for MACA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _multinomial_sampling_kernel(
    Scores,
    Seeds,
    Offsets,
    Indices,
    Outputs,
    stride_sb,
    stride_st,
    stride_ib,
    stride_it,
    stride_seed,
    stride_offset,
    num_tokens,
    BLOCK_N: tl.constexpr,
):
    batch_id = tl.program_id(0)
    n_off = tl.arange(0, BLOCK_N)

    seed = tl.load(Seeds + batch_id * stride_seed)
    offset = tl.load(Offsets + batch_id * stride_offset).to(tl.int32)
    samp = tl.rand(seed, offset)

    acc = 0.0
    score_ptr = Scores + batch_id.to(tl.int64) * stride_sb + n_off * stride_st
    indice_ptr = Indices + batch_id.to(tl.int64) * stride_ib
    output = tl.load(indice_ptr)

    found_mask = False
    for b_idx in tl.range(0, num_tokens, BLOCK_N):
        if not found_mask:
            s_off = b_idx + n_off
            s_mask = s_off < num_tokens
            scores = tl.load(score_ptr, mask=s_mask, other=0.0).to(tl.float32)
            c_scores = tl.cumsum(scores, 0)
            cum_scores = acc + c_scores
            acc += tl.max(c_scores, 0)

            pre_cum_scores = cum_scores - scores
            valid_mask = (samp > pre_cum_scores) & (samp <= cum_scores)
            found_mask = tl.sum(valid_mask, 0) > 0

            if found_mask:
                valid_pos = tl.argmax(valid_mask.to(tl.int32), 0)
                output = tl.load(indice_ptr + valid_pos * stride_it)
        score_ptr += stride_st * BLOCK_N
        indice_ptr += stride_it * BLOCK_N

    tl.store(Outputs + batch_id, output)


def multinomial_sampling(
    scores: torch.Tensor,
    seeds: torch.LongTensor,
    offsets: torch.LongTensor,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multinomial sampling assuming descending-sorted probabilities."""
    assert scores.dim() == 2
    batch_size, num_tokens = scores.size()
    device = scores.device

    if num_tokens == 1:
        return torch.zeros_like(scores, dtype=torch.long)

    if indices is None:
        indices = torch.arange(num_tokens, device=device).expand_as(scores)

    assert indices.dim() == 2
    assert indices.size() == scores.size()

    outputs = indices[:, 0].clone()
    if batch_size == 0:
        return outputs

    block_n = 128
    with torch.cuda.device(device):
        _multinomial_sampling_kernel[(batch_size, )](
            scores,
            seeds,
            offsets,
            indices,
            outputs,
            stride_sb=scores.stride(0),
            stride_st=scores.stride(1),
            stride_ib=indices.stride(0),
            stride_it=indices.stride(1),
            stride_seed=seeds.stride(0),
            stride_offset=offsets.stride(0),
            num_tokens=num_tokens,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )

    return outputs
