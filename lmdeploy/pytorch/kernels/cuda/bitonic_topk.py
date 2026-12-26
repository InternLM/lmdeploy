# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl
from triton.language import core
from triton.language.standard import _log2

constexpr_function = getattr(triton.runtime.jit, 'constexpr_function', None)
if constexpr_function is None:
    get_int_dtype = core.get_int_dtype
else:
    # Required by Triton >= 3.6 for constexpr helpers called from JIT kernels.
    get_int_dtype = constexpr_function(core.get_int_dtype)


@triton.jit
def _indicator(n_dims: core.constexpr, j: core.constexpr):
    ar = core.arange(0, 2)
    ar = core.reshape(ar, [1] * (n_dims - j - 1) + [2] + [1] * j)
    return ar


@triton.jit
def _flip_along_middle(x, n_dims, i):
    idtype = get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)
    ix = x.to(idtype, bitcast=True)
    iy = ix ^ tl.xor_sum(ix, n_dims - 1 - i, True)
    y = iy.to(x.dtype, bitcast=True)
    return y


@triton.jit
def _flip_negative(bits):
    # Reversing the magnitude bits orders negative floats as signed integers.
    # Applying the same transformation again recovers the original value.
    magnitude: tl.constexpr = (1 << (bits.dtype.primitive_bitwidth - 1)) - 1
    return tl.where(bits < 0, bits ^ magnitude, bits).to(bits.dtype)


@triton.jit
def _score_key(x, valid, descending: tl.constexpr):
    # Handle NaNs once per load, outside the compare-and-swap network.
    if x.dtype.is_floating():
        width: tl.constexpr = x.dtype.primitive_bitwidth
        dtype = get_int_dtype(bitwidth=width, signed=True)
        bits = x.to(dtype, bitcast=True)
        # Reserve the highest key for padding. NaNs rank above +inf.
        nan_key: tl.constexpr = (1 << (width - 1)) - 2
        key = _flip_negative(tl.where(x != x, nan_key, bits).to(dtype))
    elif x.dtype == tl.uint64:
        key = x.to(tl.int64, bitcast=True) ^ (-1 << 63)
    else:
        key = x.to(tl.int64)
    highest: tl.constexpr = (1 << (key.dtype.primitive_bitwidth - 1)) - 1
    padding: tl.constexpr = -highest - 1 if descending else highest
    return tl.where(valid, key, padding).to(key.dtype)


@triton.jit
def _score_value(key, dtype: tl.constexpr):
    if dtype.is_floating():
        return _flip_negative(key).to(dtype, bitcast=True)
    elif dtype == tl.uint64:
        return (key ^ (-1 << 63)).to(dtype, bitcast=True)
    else:
        return key.to(dtype)


@triton.jit
def _compare_and_swap(x, ids, flip, i: core.constexpr):
    # compare-and-swap on the ith *innermost* dimension
    n_dims: core.constexpr = _log2(x.numel)

    # determines whether we are in the right (rather than left) position along the axis:
    is_right = _indicator(n_dims, i)

    # flip along middle dimension (the bitwise XORs will be optimised away):
    y = _flip_along_middle(x, n_dims, i)
    ids_y = _flip_along_middle(ids, n_dims, i)

    take_max = (flip ^ is_right) != 0
    ret_x = core.where(take_max, tl.maximum(x, y), tl.minimum(x, y))
    # Keep this lane's index when the two keys compare equal.
    mask = ret_x != x
    if x.dtype == tl.int64:
        # An int64 score can equal a padding key. Break these ties by index.
        mask |= (x == y) & core.where(take_max, ids < ids_y, ids > ids_y)
    ret_ids = core.where(mask, ids_y, ids)
    return ret_x, ret_ids


@triton.jit
def _bitonic_merge_hypercube(x, ids, stage: core.constexpr, order: core.constexpr):
    """order_type 0 == ascending order_type 1 == descending order_type 2 ==
    alternating."""
    # flip denotes whether to re-arrange sub-sequences of elements in ascending or
    # descending order.
    # if flip = 00000000... then all elements will be re-arranged ascendingly at this stage
    # if flip = 00110011... then all the elements will be re-arranged alternatingly (with
    # a stride of 2) at this stage
    if order == 2:
        flip = _indicator(_log2(x.numel), stage)
    else:
        flip = order
    # perform `stage` rounds of `compare-and-swap`
    for i in core.static_range(stage):
        x, ids = _compare_and_swap(x, ids, flip, stage - 1 - i)
    return x, ids


@triton.jit
def _bitonic_merge(x, ids, stage: tl.constexpr, order: tl.constexpr, n_dims: tl.constexpr):
    """order_type 0 == ascending order_type 1 == descending order_type 2 ==
    alternating."""
    h = core.reshape(x, [2] * _log2(x.numel))
    h_ids = core.reshape(ids, [2] * _log2(x.numel))
    h, h_ids = _bitonic_merge_hypercube(h, h_ids, stage, order)
    x = core.reshape(h, x.shape)
    ids = core.reshape(h_ids, ids.shape)
    return x, ids


@triton.jit
def argsort(x, ids, dim: tl.constexpr = None, descending: tl.constexpr = core.CONSTEXPR_0):
    # handle default dimension or check that it is the most minor dim
    _dim: tl.constexpr = len(x.shape) - 1 if dim is None else dim
    tl.static_assert(_dim == len(x.shape) - 1, 'only minor dimension is currently supported')
    # iteratively run bitonic merge-sort steps
    n_dims: tl.constexpr = _log2(x.shape[_dim])

    for i in tl.static_range(1, n_dims + 1):
        x, ids = _bitonic_merge(x, ids, i, 2 if i < n_dims else descending, n_dims)
    return x, ids


@triton.jit
def _partial_argsort(x, ids, eff_n_dims: tl.constexpr, descending: tl.constexpr):
    """Bitonic sort limited to eff_n_dims stages.

    After eff_n_dims stages, the first 2^eff_n_dims elements are sorted in the specified order.  Remaining elements form
    alternating-sorted groups of size 2^eff_n_dims (their content is irrelevant when they are all padding). Only safe
    when the consumer (kernel1) does not merge across blocks, i.e. when seqlen <= K.
    """
    n_dims: tl.constexpr = _log2(x.shape[-1])
    for i in tl.static_range(1, eff_n_dims + 1):
        x, ids = _bitonic_merge(x, ids, i, 2 if i < eff_n_dims else descending, n_dims)
    return x, ids


@triton.jit
def _bitonic_topk_kernel0(score_ptr,
                          seqlen_ptr,
                          out_ptr,
                          ids_ptr,
                          stride_m,
                          num_tokens,
                          num_blocks_per_row,
                          K: tl.constexpr,
                          fill: tl.constexpr,
                          descending: tl.constexpr = core.CONSTEXPR_0,
                          sorted: tl.constexpr = True):
    """Kernel0 with persistent threads.

    Grid: (num_ctas,). Each CTA iterates over (batch_id, block_id) tasks
    with stride = num_programs(0), so work is evenly distributed without
    atomics. Invalid tasks (where block_id * K >= seqlen) are skipped with
    minimal cost (one seqlen load + integer compare).
    """
    prog_id = tl.program_id(0).to(tl.int64)
    prog_stride = tl.num_programs(0).to(tl.int64)
    offs_k = tl.arange(0, K)
    total_work = num_tokens * num_blocks_per_row

    for task_id in tl.range(prog_id, total_work, prog_stride):
        batch_id = task_id // num_blocks_per_row
        block_id = task_id % num_blocks_per_row

        seqlen = tl.load(seqlen_ptr + batch_id)
        if block_id * K < seqlen:
            origin_ids = block_id * K + offs_k
            origin_ids = origin_ids.to(tl.int32)
            mask = origin_ids < seqlen
            score_ptrs = score_ptr + batch_id * stride_m + origin_ids
            scores = _score_key(tl.load(score_ptrs, mask=mask, other=0), mask, descending)
            ids = tl.where(mask, origin_ids, fill)

            if sorted:
                if seqlen <= 1:
                    pass
                elif K >= 2 and seqlen <= 2:
                    scores, ids = _partial_argsort(scores, ids, 1, descending)
                elif K >= 4 and seqlen <= 4:
                    scores, ids = _partial_argsort(scores, ids, 2, descending)
                elif K >= 8 and seqlen <= 8:
                    scores, ids = _partial_argsort(scores, ids, 3, descending)
                elif K >= 16 and seqlen <= 16:
                    scores, ids = _partial_argsort(scores, ids, 4, descending)
                elif K >= 32 and seqlen <= 32:
                    scores, ids = _partial_argsort(scores, ids, 5, descending)
                elif K >= 64 and seqlen <= 64:
                    scores, ids = _partial_argsort(scores, ids, 6, descending)
                elif K >= 128 and seqlen <= 128:
                    scores, ids = _partial_argsort(scores, ids, 7, descending)
                elif K >= 256 and seqlen <= 256:
                    scores, ids = _partial_argsort(scores, ids, 8, descending)
                elif K >= 512 and seqlen <= 512:
                    scores, ids = _partial_argsort(scores, ids, 9, descending)
                else:
                    scores, ids = argsort(scores, ids, 0, descending)
            elif seqlen > K:
                scores, ids = argsort(scores, ids, 0, descending)

            tl.store(out_ptr + batch_id * stride_m + origin_ids, _score_value(scores, score_ptr.dtype.element_ty),
                     mask=mask)
            tl.store(ids_ptr + batch_id * stride_m + origin_ids, ids, mask=mask)


@triton.jit
def _concat(a, b):
    """Concatenate two vectors."""
    c = tl.join(a, b)  # [k, 2]
    c = c.trans()  # [2, k]
    c = tl.ravel(c)
    return c


@triton.jit
def _split(a, k):
    """split."""
    a = a.reshape(2, k)
    a = a.trans()
    return tl.split(a)


@triton.jit
def _bitonic_topk_kernel1(score_ptr,
                          ids_ptr,
                          seqlen_ptr,
                          out_ptr,
                          stride_m,
                          K: tl.constexpr,
                          fill: tl.constexpr,
                          threshold: tl.constexpr,
                          padding_id: tl.constexpr,
                          descending: tl.constexpr = core.CONSTEXPR_0):
    """kernel1."""
    batch_id = tl.program_id(0).to(tl.int64)

    seqlen = tl.load(seqlen_ptr + batch_id)
    offs_k = tl.arange(0, K)
    score_ptrs = score_ptr + batch_id * stride_m + offs_k
    ids_ptrs = ids_ptr + batch_id * stride_m + offs_k

    # initialize
    pos = offs_k
    mask = pos < seqlen
    scores = _score_key(tl.load(score_ptrs, mask=mask, other=0), mask, descending)
    ids = tl.load(ids_ptrs, mask=mask, other=padding_id)

    pos = 2 * K - 1 - offs_k
    score_ptrs = score_ptr + batch_id * stride_m + pos
    ids_ptrs = ids_ptr + batch_id * stride_m + pos

    stage: tl.constexpr = _log2(2 * K)
    for k in tl.range(K, seqlen, K, num_stages=3):
        mask = pos < seqlen
        new_scores = _score_key(tl.load(score_ptrs, mask=mask, other=0), mask, descending)
        new_ids = tl.load(ids_ptrs, mask=mask, other=padding_id)

        merged_scores = _concat(scores, new_scores)
        merged_ids = _concat(ids, new_ids)

        merged_scores, merged_ids = _bitonic_merge(merged_scores, merged_ids, stage, descending, stage)

        scores, _ = _split(merged_scores, K)
        ids, _ = _split(merged_ids, K)
        score_ptrs += K
        ids_ptrs += K
        pos += K

    out_ptrs = out_ptr + batch_id * K + offs_k
    scores = _score_value(scores, score_ptr.dtype.element_ty)
    ids = tl.where((ids == padding_id) | (scores <= threshold), fill, ids)
    tl.store(out_ptrs, ids)


def bitonic_topk(scores: torch.Tensor,
                 q_seqlens: torch.Tensor,
                 kv_seqlens: torch.Tensor,
                 k: int,
                 fill: int = -1,
                 descending: bool = True,
                 sorted: bool = True,
                 threshold: float = -1e6):
    """Bitnoic topk."""
    # FP8 has too few spare keys for both NaNs and padding.
    if scores.element_size() == 1 and scores.is_floating_point():
        scores = scores.half()
    num_tokens = scores.size(0)
    max_kv_len = scores.size(-1)
    assert max_kv_len < (1 << 31)

    if num_tokens != kv_seqlens.size(0):
        repeat_kv_seqlens = torch.repeat_interleave(kv_seqlens, q_seqlens, output_size=num_tokens)
    else:
        repeat_kv_seqlens = kv_seqlens
    # Keep padding outside the valid index range even if fill is a valid ID.
    padding_id = -1 if descending else (1 << 31) - 1
    tmp_scores = torch.empty_like(scores)
    tmp_ids = torch.empty_like(scores, dtype=torch.int32)
    num_warps = triton.cdiv(k, 4096)
    # Persistent kernel0: fixed grid of CTAs iterate over tasks with stride.
    # Avoids launching num_tokens * ceil(N/K) CTAs that mostly early-return.
    from lmdeploy.pytorch.kernels.cuda.utils import get_device_props
    props = get_device_props(scores.device.index)
    num_ctas = props['multi_processor_count'] * 8
    num_blocks_per_row = triton.cdiv(max_kv_len, k)
    _bitonic_topk_kernel0[(num_ctas, )](scores,
                                        repeat_kv_seqlens,
                                        tmp_scores,
                                        tmp_ids,
                                        stride_m=scores.stride(0),
                                        num_tokens=num_tokens,
                                        num_blocks_per_row=num_blocks_per_row,
                                        K=k,
                                        fill=padding_id,
                                        descending=1 if descending else 0,
                                        sorted=sorted,
                                        num_warps=num_warps)

    out = kv_seqlens.new_empty((num_tokens, k), dtype=torch.int32)
    num_warps_k1 = 16 if k >= 512 else triton.cdiv(k, 256) * 2
    _bitonic_topk_kernel1[(num_tokens, )](tmp_scores,
                                          tmp_ids,
                                          repeat_kv_seqlens,
                                          out,
                                          stride_m=tmp_scores.stride(0),
                                          K=k,
                                          fill=fill,
                                          descending=1 if descending else 0,
                                          threshold=threshold,
                                          padding_id=padding_id,
                                          num_warps=num_warps_k1)
    return out
