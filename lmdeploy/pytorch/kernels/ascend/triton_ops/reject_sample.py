# SPDX-License-Identifier: Apache-2.0
#
# Rejection sampling for speculative decoding on Ascend NPU.
#
# Triton kernels adapted from:
#   vllm-ascend: vllm_ascend/ops/triton/reject_sample.py
#   (Apache-2.0, Copyright (c) 2025 Huawei Technologies Co., Ltd.)
#
# PyTorch fallbacks adapted from:
#   vllm-ascend: vllm_ascend/sample/rejection_sampler.py
#   (Apache-2.0, Copyright (c) 2025 Huawei Technologies Co., Ltd.)
#
# Interface wrapper designed for lmdeploy's rejection_sample signature.
# mypy: ignore-errors

import os

import torch

from lmdeploy.pytorch.kernels.default.random import rejection_uniform

PLACEHOLDER_TOKEN_ID = -1

# ---------------------------------------------------------------------------
# Backend selection.
#
# Which implementation runs (Triton kernels vs. PyTorch) is chosen by an
# environment variable, NOT by whether Triton happens to be importable:
#
#   DLINFER_ASCEND_REJECT_SAMPLE_USE_TRITON = "1"  (default) -> Triton kernels
#                                           = "0"            -> PyTorch
#
# The PyTorch fallback delegates to LMDeploy's portable rejection sampler.
# ---------------------------------------------------------------------------
_USE_TRITON_ENV = 'DLINFER_ASCEND_REJECT_SAMPLE_USE_TRITON'


def _reject_sample_use_triton() -> bool:
    """Return True iff the Triton backend is selected via env var."""
    return os.environ.get(_USE_TRITON_ENV, '1') == '1'


# ---------------------------------------------------------------------------
# Try to load Triton and the Ascend CANN get_element extension.
# The `get_element` op is required to extract scalars from Triton vectors
# inside per-request loops on Ascend hardware.
# ---------------------------------------------------------------------------
_TRITON_AVAILABLE = False
_get_element = None

try:
    import triton
    import triton.language as tl

    try:
        import triton.language.extra.cann.extension as _cann_ext

        _get_element = getattr(_cann_ext, 'get_element', None)
    except ImportError:
        _get_element = getattr(tl, 'get_element', None)

    _TRITON_AVAILABLE = _get_element is not None
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Grid / block-size helper
# ---------------------------------------------------------------------------


def _cal_grid_block_size(batch_size: int):
    """Return (grid, block_size) tuned to the NPU's vector-core count."""
    try:
        from .triton_utils import get_vectorcore_num, init_device_properties_triton

        init_device_properties_triton()
        vectorcore_num = get_vectorcore_num()
    except Exception:
        vectorcore_num = max(1, batch_size)

    if batch_size <= vectorcore_num:
        return batch_size, 1
    grid = vectorcore_num
    block_size = triton.next_power_of_2(triton.cdiv(batch_size, grid))
    return grid, block_size


# ---------------------------------------------------------------------------
# Triton kernels  (compiled only when _TRITON_AVAILABLE is True)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:
    get_element = _get_element

    @triton.jit(do_not_specialize=['max_spec_len'])
    def _bonus_store_kernel(
        bonus_token_ids_ptr,
        position,
        output_token_ids_ptr,
        max_spec_len,
        num_accepted,
    ):
        bonus = tl.load(bonus_token_ids_ptr + position)
        tl.store(output_token_ids_ptr + position * (max_spec_len + 1) + num_accepted, bonus)

    @triton.jit(do_not_specialize=['vec_len', 'max_spec_len'])
    def _rejection_greedy_kernel(
        output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
        cu_num_draft_tokens_ptr,  # [batch_size]
        draft_token_ids_ptr,  # [num_tokens]
        target_argmax_ptr,  # [num_tokens]
        bonus_token_ids_ptr,  # [batch_size]
        is_greedy_ptr,  # [batch_size] bool, or None (means all greedy)
        vec_len,
        max_spec_len,
        BLOCK_SIZE: tl.constexpr,
    ):
        block_idx = tl.program_id(0)
        offset = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < vec_len

        if is_greedy_ptr is None:
            is_greedy_mask = mask
        else:
            is_greedy = tl.load(is_greedy_ptr + offset, mask=mask, other=0)
            is_greedy_mask = mask & (is_greedy != 0)

        # The first request starts at zero and has no preceding prefix sum.
        start_idx = tl.load(
            cu_num_draft_tokens_ptr + offset - 1,
            mask=is_greedy_mask & (offset > 0),
            other=0,
        )
        end_idx = tl.load(cu_num_draft_tokens_ptr + offset, mask=is_greedy_mask, other=0)
        num_draft_tokens = end_idx - start_idx

        for pos in tl.range(0, BLOCK_SIZE):
            n = get_element(num_draft_tokens, (pos,))
            s = get_element(start_idx, (pos,))
            is_g = get_element(is_greedy_mask, (pos,))
            req_idx = block_idx * BLOCK_SIZE + pos
            if is_g:
                rejected = False
                for i in range(n):
                    if not rejected:
                        draft_id = tl.load(draft_token_ids_ptr + s + i)
                        target_id = tl.load(target_argmax_ptr + s + i)
                        tl.store(
                            output_token_ids_ptr + req_idx * (max_spec_len + 1) + i,
                            target_id,
                        )
                        if draft_id != target_id:
                            rejected = True
                if not rejected:
                    _bonus_store_kernel(
                        bonus_token_ids_ptr,
                        req_idx,
                        output_token_ids_ptr,
                        max_spec_len,
                        n,
                    )

    @triton.jit(do_not_specialize=['max_spec_len'])
    def _accept_draft_tokens_kernel(
        output_token_ids_ptr,
        rejected_positions_ptr,
        cu_num_draft_tokens_ptr,
        draft_token_ids_ptr,
        draft_probs_ptr,
        target_probs_ptr,
        bonus_token_ids_ptr,
        uniform_probs_ptr,
        is_greedy_ptr,
        max_spec_len,
        vocab_size,
        vec_len,
        NO_DRAFT_PROBS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block_idx = tl.program_id(0)
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        is_greedy = tl.load(is_greedy_ptr + offsets, offsets < vec_len, other=1)
        random_rows = is_greedy == 0

        starts = tl.load(cu_num_draft_tokens_ptr + offsets - 1,
                         random_rows & (offsets > 0), other=0)
        ends = tl.load(cu_num_draft_tokens_ptr + offsets, random_rows, other=0)
        draft_counts = ends - starts

        for req_i in range(BLOCK_SIZE):
            if get_element(random_rows, (req_i,)):
                req_idx = block_idx * BLOCK_SIZE + req_i
                start = get_element(starts, (req_i,))
                count = get_element(draft_counts, (req_i,))
                output = output_token_ids_ptr + req_idx * (max_spec_len + 1)
                rejected_pos = tl.full((), -1, tl.int32)
                for pos in range(count):
                    if rejected_pos < 0:
                        draft_id = tl.load(draft_token_ids_ptr + start + pos)
                        prob_offset = tl.cast(start + pos, tl.int64) * vocab_size + draft_id
                        if NO_DRAFT_PROBS:
                            draft_prob = 1.0
                        else:
                            draft_prob = tl.load(draft_probs_ptr + prob_offset)
                        target_prob = tl.load(target_probs_ptr + prob_offset)
                        uniform = tl.load(uniform_probs_ptr + req_idx * max_spec_len + pos)
                        if draft_prob > 0 and target_prob / draft_prob >= uniform:
                            tl.store(output + pos, draft_id)
                        else:
                            rejected_pos = tl.cast(pos, tl.int32)
                if rejected_pos < 0:
                    tl.store(output + count, tl.load(bonus_token_ids_ptr + req_idx))
                tl.store(rejected_positions_ptr + req_idx, rejected_pos)

    @triton.jit(do_not_specialize=['max_spec_len'])
    def _sample_recovered_tokens_kernel(
        output_token_ids_ptr,
        rejected_positions_ptr,
        cu_num_draft_tokens_ptr,
        draft_token_ids_ptr,
        draft_probs_ptr,
        target_probs_ptr,
        inv_exponential_ptr,
        max_spec_len,
        vocab_size,
        NO_DRAFT_PROBS: tl.constexpr,
        SUB_BLOCK: tl.constexpr,
    ):
        req_idx = tl.program_id(0)
        pos = tl.load(rejected_positions_ptr + req_idx)
        if pos < 0:
            return

        start = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
        token_idx = start + pos
        if NO_DRAFT_PROBS:
            draft_id = tl.load(draft_token_ids_ptr + token_idx)

        prob_base = tl.cast(token_idx, tl.int64) * vocab_size
        inv_exponential_row = inv_exponential_ptr + req_idx.to(tl.int64) * vocab_size
        global_id = -1
        global_score = -1.0
        for tile in range(tl.cdiv(vocab_size, SUB_BLOCK)):
            vocab_start = tile * SUB_BLOCK
            vocab_ids = vocab_start + tl.arange(0, SUB_BLOCK)
            valid = vocab_ids < vocab_size
            offset = prob_base + vocab_ids
            target_prob = tl.load(target_probs_ptr + offset, valid, other=0.0)
            if NO_DRAFT_PROBS:
                prob = tl.where(vocab_ids == draft_id, 0.0, target_prob)
            else:
                draft_prob = tl.load(draft_probs_ptr + offset, valid, other=0.0)
                prob = tl.maximum(target_prob - draft_prob, 0.0)
            inv_exponential = tl.load(inv_exponential_row + vocab_ids, valid, other=0.0)
            score = tl.where(valid, prob * inv_exponential, float('-inf'))
            local_id = tl.argmax(score, axis=-1)
            local_score = get_element(score, (local_id,))
            if local_score > global_score:
                global_score = local_score
                global_id = vocab_start + local_id

        tl.store(output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos, global_id)


def _rejection_sample_torch(target_logits, draft_token_ids, bonus_token_ids, sampling_inputs, draft_probs=None):
    from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl

    sampler = DefaultRejectionSamplingImpl()
    if sampling_inputs.max_top_k == 1 or draft_token_ids.size(1) == 0:
        target_ids = torch.cat((target_logits.argmax(dim=-1), bonus_token_ids[:, None]), dim=-1)
        return sampler.forward_greedy(target_ids, draft_token_ids)

    is_greedy = None
    if sampling_inputs.top_k is not None:
        is_greedy = sampling_inputs.top_k == 1
        if torch.is_tensor(is_greedy):
            is_greedy = is_greedy.to(device=target_logits.device, dtype=torch.bool)
        else:
            is_greedy = torch.full((target_logits.size(0),), is_greedy, dtype=torch.bool, device=target_logits.device)

    return sampler.forward(target_logits, draft_token_ids, bonus_token_ids,
                           is_greedy=is_greedy, random_seeds=sampling_inputs.random_seeds,
                           random_offsets=sampling_inputs.random_offsets, draft_probs=draft_probs)


# ---------------------------------------------------------------------------
# Internal driver  (mirrors vllm-ascend rejection_sample logic)
# ---------------------------------------------------------------------------


def _rejection_sample_impl(
    draft_token_ids,  # [num_tokens]
    num_draft_tokens,  # list[int], all equal in lmdeploy
    max_spec_len,  # int
    cu_num_draft_tokens,  # [batch_size]
    draft_probs,  # [num_tokens, vocab_size] or None
    target_probs,  # [num_tokens, vocab_size]  (float32)
    bonus_token_ids,  # [batch_size, 1]
    is_greedy,  # [batch_size] bool or None
    all_greedy,  # bool
    all_random,  # bool
    random_seeds,
    random_offsets,
):
    batch_size = len(num_draft_tokens)
    vocab_size = target_probs.shape[-1]
    device = target_probs.device

    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    grid, block_size = _cal_grid_block_size(batch_size)

    # ------------------------------------------------------------------
    # Greedy rejection pass
    # ------------------------------------------------------------------
    if not all_random:
        target_argmax = target_probs.argmax(dim=-1)
        _rejection_greedy_kernel[(grid,)](
            output_token_ids,
            cu_num_draft_tokens,
            draft_token_ids,
            target_argmax,
            bonus_token_ids.squeeze(1),
            is_greedy,  # None means all-greedy
            batch_size,
            max_spec_len,
            BLOCK_SIZE=block_size,
        )

        if all_greedy:
            return output_token_ids

    # Verify the prefix before sampling a replacement at its first rejection.
    positions = random_offsets[:, None] + torch.arange(max_spec_len, device=device)
    uniform_probs = rejection_uniform(
        random_seeds[:, None], positions, torch.zeros_like(positions), 1).flatten().float()
    rejected_positions = torch.full((batch_size,), -1, dtype=torch.int32, device=device)
    _accept_draft_tokens_kernel[(grid,)](
        output_token_ids,
        rejected_positions,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        bonus_token_ids.squeeze(1),
        uniform_probs,
        is_greedy,
        max_spec_len,
        vocab_size,
        batch_size,
        NO_DRAFT_PROBS=draft_probs is None,
        BLOCK_SIZE=block_size,
    )

    # Stream 1 and the decision to reject remain unchanged. The fused
    # implementation handles only stream 2 for the no-draft-probs policy.
    if (draft_probs is None and all_random and os.getenv('LMDEPLOY_ASCEND_FUSED_RECOVERY', '0') == '1'
            and os.getenv('LMDEPLOY_ASCEND_PHILOX', '0') == '1'):
        from lmdeploy.pytorch.kernels.ascend.ascendc.fused_recovery import try_recover

        if try_recover(target_probs, draft_token_ids, rejected_positions, random_seeds, random_offsets,
                       output_token_ids):
            return output_token_ids

    recovery_positions = random_offsets + rejected_positions.clamp_min(0)
    uniform = rejection_uniform(random_seeds[:, None], recovery_positions[:, None],
                                torch.arange(vocab_size, device=device), 2, dtype=torch.float32)
    # Compute the reciprocal in Torch so the kernel can multiply in FP32.
    inv_exponential = (-torch.log1p(-uniform)).reciprocal()
    _sample_recovered_tokens_kernel[(batch_size,)](
        output_token_ids,
        rejected_positions,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        inv_exponential,
        max_spec_len,
        vocab_size,
        NO_DRAFT_PROBS=draft_probs is None,
        SUB_BLOCK=4096,
        multibuffer=False,
    )

    return output_token_ids


# ---------------------------------------------------------------------------
# Public entry point — lmdeploy rejection_sample interface
# ---------------------------------------------------------------------------


def _extract_outputs(output_token_ids, num_spec_tokens):
    """Compute num_rejected_tokens and last_token_ids from output_token_ids.

    output_token_ids: [batch_size, num_spec_tokens + 1]  (int32, PLACEHOLDER=-1)
    Returns: (output_token_ids, num_rejected_tokens, last_token_ids)
    """
    batch_size = output_token_ids.size(0)
    valid_mask = output_token_ids != PLACEHOLDER_TOKEN_ID
    num_accepted = valid_mask.sum(dim=1)
    num_rejected = num_spec_tokens + 1 - num_accepted
    last_ids = output_token_ids[
        torch.arange(batch_size, device=output_token_ids.device),
        num_accepted - 1,
    ]
    return output_token_ids, num_rejected, last_ids


def rejection_sample(
    target_logits,  # [batch_size, num_spec_tokens, vocab_size]
    draft_token_ids,  # [batch_size, num_spec_tokens]
    bonus_token_ids,  # [batch_size]
    sampling_inputs,  # lmdeploy SamplingInputs
    draft_probs=None,  # [batch_size, num_spec_tokens, vocab_size] or None
):
    """Rejection sampler for lmdeploy speculative decoding on Ascend NPU.

    Replaces the NVIDIA-Triton-based rejection_sample with kernels and
    vectorised PyTorch ops that run correctly on Ascend.

    Returns: (output_token_ids, num_rejected_tokens, last_token_ids)
    """
    # ---- Backend selection via env var (NOT Triton availability) ----------
    if not _reject_sample_use_triton():
        return _rejection_sample_torch(
            target_logits,
            draft_token_ids,
            bonus_token_ids,
            sampling_inputs,
            draft_probs=draft_probs,
        )
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            f'{_USE_TRITON_ENV} selects the Triton rejection-sampling backend, '
            'but Triton (or the Ascend CANN get_element extension) is unavailable. '
            f'Set {_USE_TRITON_ENV}=0 to use the PyTorch backend.'
        )

    batch_size, num_spec_tokens, vocab_size = target_logits.shape
    device = target_logits.device

    # ---- Flatten [batch, spec, vocab] → [num_tokens, vocab] ---------------
    num_tokens = batch_size * num_spec_tokens
    target_logits_flat = target_logits.reshape(num_tokens, vocab_size)
    draft_token_ids_flat = draft_token_ids.reshape(num_tokens).to(torch.int32)
    draft_probs_flat = draft_probs.reshape(num_tokens, vocab_size) if draft_probs is not None else None

    # Build cumulative draft-token offsets (uniform: each request has num_spec_tokens).
    cu_num_draft_tokens = torch.arange(1, batch_size + 1, device=device, dtype=torch.int32) * num_spec_tokens
    num_draft_tokens_list = [num_spec_tokens] * batch_size

    # ---- Determine greedy/random policy ------------------------------------
    all_greedy = sampling_inputs.max_top_k == 1
    if all_greedy:
        is_greedy = None  # signal: all requests are greedy
        all_random = False
    elif sampling_inputs.top_k is not None:
        is_greedy = (sampling_inputs.top_k == 1).to(torch.bool).to(device)
        all_random = not is_greedy.any().item()
    else:
        is_greedy = torch.zeros(batch_size, dtype=torch.bool, device=device)
        all_random = True

    # ---- Convert logits → probs for the non-greedy path -------------------
    target_probs = target_logits_flat.softmax(dim=-1, dtype=torch.float32)

    # ---- Run rejection sampling -------------------------------------------
    output_token_ids = _rejection_sample_impl(
        draft_token_ids=draft_token_ids_flat,
        num_draft_tokens=num_draft_tokens_list,
        max_spec_len=num_spec_tokens,
        cu_num_draft_tokens=cu_num_draft_tokens,
        draft_probs=draft_probs_flat,
        target_probs=target_probs,
        bonus_token_ids=bonus_token_ids.unsqueeze(1),
        is_greedy=is_greedy,
        all_greedy=all_greedy,
        all_random=all_random,
        random_seeds=sampling_inputs.random_seeds,
        random_offsets=sampling_inputs.random_offsets,
    )

    return _extract_outputs(output_token_ids.long(), num_spec_tokens)
