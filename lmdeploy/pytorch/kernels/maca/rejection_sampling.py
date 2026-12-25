# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-Triton rejection sampling kernels for MACA speculative decoding."""

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.rejection_sampling import PLACEHOLDER_TOKEN_ID

_PLACEHOLDER_TOKEN_ID = tl.constexpr(PLACEHOLDER_TOKEN_ID)


@triton.jit
def _rejection_uniform(seed, position, lane, stream: tl.constexpr, dtype: tl.constexpr):
    bits, _, _, _ = tl.philox(
        seed,
        lane.to(tl.uint32),
        position.to(tl.uint32),
        (position.to(tl.uint64) >> 32).to(tl.uint32),
        tl.full((), stream, tl.uint32),
    )
    uniform = (bits.to(dtype) + 0.5) * 2.3283064365386963e-10
    if dtype == tl.float32:
        uniform = tl.minimum(uniform, 1.0 - 5.960464477539063e-8)
    return uniform


@triton.jit(do_not_specialize=['num_spec_tokens'])
def _rejection_greedy_sample_kernel(
    output_token_ids_ptr,
    num_rejected_tokens_ptr,
    last_token_ids_ptr,
    draft_token_ids_ptr,
    target_token_ids_ptr,
    bonus_token_ids_ptr,
    is_greedy_ptr,
    output_stride_b,
    output_stride_s,
    rejected_stride_b,
    last_stride_b,
    draft_stride_b,
    draft_stride_s,
    target_stride_b,
    target_stride_s,
    bonus_stride_b,
    greedy_stride_b,
    num_spec_tokens,
):
    req_idx = tl.program_id(0)
    if is_greedy_ptr is not None:
        is_greedy = tl.load(is_greedy_ptr + req_idx * greedy_stride_b).to(tl.int1)
        if not is_greedy:
            return

    rejected = False
    num_accepted = 0
    last_token_id = tl.full((), 0, tl.int64)
    for pos in range(num_spec_tokens):
        output_ptr = output_token_ids_ptr + req_idx * output_stride_b + pos * output_stride_s
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + req_idx * draft_stride_b + pos * draft_stride_s)
            target_token_id = tl.load(target_token_ids_ptr + req_idx * target_stride_b + pos * target_stride_s)
            tl.store(output_ptr, target_token_id)
            last_token_id = target_token_id
            num_accepted += 1
            if draft_token_id != target_token_id:
                rejected = True
        else:
            tl.store(output_ptr, _PLACEHOLDER_TOKEN_ID)

    bonus_output_ptr = output_token_ids_ptr + req_idx * output_stride_b + num_spec_tokens * output_stride_s
    if not rejected:
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx * bonus_stride_b)
        tl.store(bonus_output_ptr, bonus_token_id)
        last_token_id = bonus_token_id
        num_accepted += 1
    else:
        tl.store(bonus_output_ptr, _PLACEHOLDER_TOKEN_ID)

    tl.store(num_rejected_tokens_ptr + req_idx * rejected_stride_b, num_spec_tokens + 1 - num_accepted)
    tl.store(last_token_ids_ptr + req_idx * last_stride_b, last_token_id)


@triton.jit(do_not_specialize=['num_spec_tokens'])
def _rejection_random_sample_kernel(
    output_token_ids_ptr,
    num_rejected_tokens_ptr,
    last_token_ids_ptr,
    draft_token_ids_ptr,
    draft_probs_ptr,
    target_probs_ptr,
    bonus_token_ids_ptr,
    random_seeds_ptr,
    random_offsets_ptr,
    seed_stride,
    offset_stride,
    is_greedy_ptr,
    num_spec_tokens,
    vocab_size,
    NO_DRAFT_PROBS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    if is_greedy_ptr is not None:
        is_greedy = tl.load(is_greedy_ptr + req_idx).to(tl.int1)
        if is_greedy:
            return

    out_stride = num_spec_tokens + 1
    draft_stride = num_spec_tokens
    seed = tl.load(random_seeds_ptr + req_idx * seed_stride)
    offset = tl.load(random_offsets_ptr + req_idx * offset_stride)

    rejected = False
    num_accepted = 0
    last_token_id = tl.full((), _PLACEHOLDER_TOKEN_ID, tl.int64)
    for pos in range(num_spec_tokens):
        out_ptr = output_token_ids_ptr + req_idx * out_stride + pos
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + req_idx * draft_stride + pos)
            if NO_DRAFT_PROBS:
                draft_prob = 1.0
            else:
                draft_prob = tl.load(
                    draft_probs_ptr + (req_idx * draft_stride + pos).to(tl.int64) * vocab_size + draft_token_id
                )
            target_prob = tl.load(
                target_probs_ptr + (req_idx * draft_stride + pos).to(tl.int64) * vocab_size + draft_token_id
            )
            uniform_prob = _rejection_uniform(seed, offset + pos, tl.full((), 0, tl.int32), 1, tl.float32)
            if draft_prob > 0 and target_prob / draft_prob >= uniform_prob:
                tl.store(out_ptr, draft_token_id)
                last_token_id = draft_token_id
                num_accepted += 1
            else:
                tl.store(out_ptr, _PLACEHOLDER_TOKEN_ID)
                rejected = True
        else:
            tl.store(out_ptr, _PLACEHOLDER_TOKEN_ID)

    bonus_out_ptr = output_token_ids_ptr + req_idx * out_stride + num_spec_tokens
    if not rejected:
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx)
        tl.store(bonus_out_ptr, bonus_token_id)
        last_token_id = bonus_token_id
        num_accepted += 1
    else:
        tl.store(bonus_out_ptr, _PLACEHOLDER_TOKEN_ID)

    tl.store(num_rejected_tokens_ptr + req_idx, num_spec_tokens + 1 - num_accepted)
    tl.store(last_token_ids_ptr + req_idx, last_token_id)


@triton.jit(do_not_specialize=['num_spec_tokens'])
def _sample_recovered_tokens_kernel(
    output_token_ids_ptr,
    num_rejected_tokens_ptr,
    last_token_ids_ptr,
    draft_token_ids_ptr,
    draft_probs_ptr,
    target_probs_ptr,
    random_seeds_ptr,
    random_offsets_ptr,
    seed_stride,
    offset_stride,
    is_greedy_ptr,
    num_spec_tokens,
    vocab_size,
    NO_DRAFT_PROBS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    if is_greedy_ptr is not None:
        is_greedy = tl.load(is_greedy_ptr + req_idx).to(tl.int1)
        if is_greedy:
            return

    num_rejected = tl.load(num_rejected_tokens_ptr + req_idx)
    if num_rejected == 0:
        return
    pos = num_spec_tokens + 1 - num_rejected
    if pos >= num_spec_tokens:
        return

    seed = tl.load(random_seeds_ptr + req_idx * seed_stride)
    offset = tl.load(random_offsets_ptr + req_idx * offset_stride)
    draft_token_id = tl.load(draft_token_ids_ptr + req_idx * num_spec_tokens + pos)

    row_offset = (req_idx * num_spec_tokens + pos).to(tl.int64) * vocab_size
    best_score = -1.0
    best_idx = tl.full((), 0, tl.int64)

    for start in tl.range(0, vocab_size, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < vocab_size
        target_p = tl.load(target_probs_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
        if NO_DRAFT_PROBS:
            prob = tl.where(offs == draft_token_id, 0.0, target_p)
        else:
            draft_p = tl.load(draft_probs_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
            prob = tl.maximum(target_p - draft_p, 0.0)
        u = _rejection_uniform(seed, offset + pos, offs, 2, tl.float32)
        # Accurate -log1p(-u) without FP32 1.0 - u == 1.0 divide-by-zero for tiny u.
        q_exp = tl.where(u < 1e-4, u + 0.5 * u * u, -tl.log(tl.maximum(1.0 - u, 1e-12)))
        score = tl.where(mask & (prob > 0.0), prob / q_exp, -1.0)
        blk_max = tl.max(score, axis=0)
        if blk_max > best_score:
            best_score = blk_max
            best_idx = start + tl.argmax(score, axis=0).to(tl.int64)

    out_stride = num_spec_tokens + 1
    tl.store(output_token_ids_ptr + req_idx * out_stride + pos, best_idx)
    tl.store(last_token_ids_ptr + req_idx, best_idx)
    tl.store(num_rejected_tokens_ptr + req_idx, num_rejected - 1)


def greedy_rejection_sample(
    output_token_ids: torch.Tensor,
    num_rejected_tokens: torch.Tensor,
    last_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    target_token_ids: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    is_greedy: torch.Tensor | None = None,
) -> None:
    batch_size, num_spec_tokens = draft_token_ids.shape
    if batch_size == 0:
        return
    with torch.cuda.device(draft_token_ids.device):
        _rejection_greedy_sample_kernel[(batch_size, )](
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            target_token_ids,
            bonus_token_ids,
            is_greedy,
            output_token_ids.stride(0),
            output_token_ids.stride(1),
            num_rejected_tokens.stride(0),
            last_token_ids.stride(0),
            draft_token_ids.stride(0),
            draft_token_ids.stride(1),
            target_token_ids.stride(0),
            target_token_ids.stride(1),
            bonus_token_ids.stride(0),
            is_greedy.stride(0) if is_greedy is not None else 0,
            num_spec_tokens,
            num_warps=1,
            num_stages=1,
        )


def random_rejection_sample(
    output_token_ids: torch.Tensor,
    num_rejected_tokens: torch.Tensor,
    last_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    random_seeds: torch.Tensor,
    random_offsets: torch.Tensor,
    is_greedy: torch.Tensor | None = None,
) -> None:
    batch_size, num_spec_tokens = draft_token_ids.shape
    if batch_size == 0:
        return
    vocab_size = target_probs.size(-1)
    with torch.cuda.device(draft_token_ids.device):
        _rejection_random_sample_kernel[(batch_size, )](
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            draft_probs,
            target_probs.contiguous(),
            bonus_token_ids.contiguous(),
            random_seeds,
            random_offsets,
            random_seeds.stride(0),
            random_offsets.stride(0),
            is_greedy,
            num_spec_tokens,
            vocab_size,
            NO_DRAFT_PROBS=draft_probs is None,
            num_warps=1,
            num_stages=1,
        )


def sample_recovered_tokens(
    output_token_ids: torch.Tensor,
    num_rejected_tokens: torch.Tensor,
    last_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    random_seeds: torch.Tensor,
    random_offsets: torch.Tensor,
    is_greedy: torch.Tensor | None = None,
) -> None:
    batch_size, num_spec_tokens = draft_token_ids.shape
    if batch_size == 0:
        return
    vocab_size = target_probs.size(-1)
    with torch.cuda.device(draft_token_ids.device):
        _sample_recovered_tokens_kernel[(batch_size, )](
            output_token_ids,
            num_rejected_tokens,
            last_token_ids,
            draft_token_ids,
            draft_probs,
            target_probs.contiguous(),
            random_seeds,
            random_offsets,
            random_seeds.stride(0),
            random_offsets.stride(0),
            is_greedy,
            num_spec_tokens,
            vocab_size,
            NO_DRAFT_PROBS=draft_probs is None,
            BLOCK_SIZE=1024,
            num_warps=4,
            num_stages=1,
        )
