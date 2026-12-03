# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA kernels used by decode context parallel attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def dcp_local_position(position, SIZE: tl.constexpr, INTERLEAVE: tl.constexpr):
    stripe = position // INTERLEAVE
    return stripe % SIZE, stripe // SIZE * INTERLEAVE + position % INTERLEAVE


@triton.jit
def dcp_global_position(local, rank, SIZE: tl.constexpr, INTERLEAVE: tl.constexpr):
    return (local // INTERLEAVE * SIZE + rank) * INTERLEAVE + local % INTERLEAVE


@triton.jit
def _filter_and_compact_dcp_indices_kernel(
    Indices,
    Output,
    Counts,
    stride_ir,
    stride_ic,
    WIDTH: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    indices = tl.load(Indices + row * stride_ir + columns * stride_ic,
                      mask=columns < WIDTH, other=-1)
    owner, local = dcp_local_position(indices, DCP_SIZE, INTERLEAVE)
    valid = (indices >= 0) & (owner == DCP_RANK)
    indices = local
    positions = tl.cumsum(valid.to(tl.int32))
    count = tl.sum(valid.to(tl.int32))
    # Scatter both groups to disjoint destinations, avoiding a separate fill
    # of the -1 tail and preserving the original order of valid indices.
    destinations = tl.where(valid, positions - 1, count + columns - positions)
    tl.store(Output + row * WIDTH + destinations, tl.where(valid, indices, -1),
             mask=columns < WIDTH)
    tl.store(Counts + row, count)


def filter_and_compact_dcp_indices(indices: torch.Tensor, *,
                                   dcp_world_rank: tuple[int, int] = (1, 0),
                                   interleave: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact valid indices in order, optionally mapping DCP-owned positions.

    Return fixed-width INT32 indices with -1 padding and per-row valid counts.
    """
    assert indices.dim() >= 2 and indices.dtype == torch.int32
    rows = indices.flatten(end_dim=-2)
    output = torch.empty(indices.shape, dtype=indices.dtype, device=indices.device)
    counts = torch.empty(indices.shape[:-1], dtype=torch.int32, device=indices.device)
    dcp_size, dcp_rank = dcp_world_rank
    _filter_and_compact_dcp_indices_kernel[(rows.size(0), )](
        rows, output, counts, *rows.stride(), WIDTH=rows.size(1),
        DCP_SIZE=dcp_size, DCP_RANK=dcp_rank, INTERLEAVE=interleave,
        BLOCK=triton.next_power_of_2(rows.size(1)), num_warps=4)
    return output, counts


@triton.jit
def _map_and_compact_dcp_prefill_indices_kernel(
    Indices, RequestIds, PartitionStarts, PartitionCuLens, Output, Counts,
    stride_ir, stride_ic, stride_req, stride_start, stride_cu,
    WIDTH: tl.constexpr, PER_REQUEST_START: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(RequestIds + row * stride_req)
    if PER_REQUEST_START:
        start = tl.load(PartitionStarts + request * stride_start)
    else:
        start = PartitionStarts
    base = tl.load(PartitionCuLens + request * stride_cu)
    length = tl.load(PartitionCuLens + (request + 1) * stride_cu) - base
    columns = tl.arange(0, BLOCK)
    indices = tl.load(Indices + row * stride_ir + columns * stride_ic,
                      mask=columns < WIDTH, other=-1)
    # This partition contains gathered global KV, not a rank-local cache.
    valid = (columns < WIDTH) & (indices >= 0) & (indices >= start) & (indices < start + length)
    # Convert request-relative indices to packed partition offsets.
    mapped = indices - start + base
    positions = tl.cumsum(valid.to(tl.int32))
    count = tl.sum(valid.to(tl.int32))
    # Stable compaction and -1 padding in one pass, as in the decode helper.
    destinations = tl.where(valid, positions - 1, count + columns - positions)
    tl.store(Output + row * WIDTH + destinations, tl.where(valid, mapped, -1), mask=columns < WIDTH)
    tl.store(Counts + row, count)


def map_and_compact_dcp_prefill_indices(indices: torch.Tensor, *, request_ids: torch.Tensor,
                                        partition_starts: torch.Tensor | int,
                                        partition_cu_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map global request-local top-k indices into one gathered prefill
    partition.

    ``request_ids`` is shared step metadata with one request index per query row. ``partition_starts`` is a
    per-request tensor for current tokens or a scalar cached-chunk start. Return stable compacted INT32 indices
    shaped [tokens, 1, topk], padded with -1, and valid counts shaped [tokens]. No DCP ownership filtering is applied.
    """
    assert indices.dim() == 2 and indices.dtype == torch.int32
    assert request_ids.shape == indices.shape[:1]
    num_tokens, width = indices.shape
    output = torch.empty((num_tokens, 1, width), dtype=torch.int32, device=indices.device)
    counts = torch.empty(num_tokens, dtype=torch.int32, device=indices.device)
    per_request_start = isinstance(partition_starts, torch.Tensor)
    _map_and_compact_dcp_prefill_indices_kernel[(num_tokens, )](
        indices, request_ids, partition_starts, partition_cu_lens, output, counts,
        *indices.stride(), request_ids.stride(0),
        partition_starts.stride(0) if per_request_start else 0, partition_cu_lens.stride(0),
        WIDTH=width, PER_REQUEST_START=per_request_start,
        BLOCK=triton.next_power_of_2(width), num_warps=4)
    return output, counts


@triton.jit
def _sanitize_dcp_lse_kernel(
    Lse,
    ValidCounts,
    Out,
    numel,
    stride_lr,
    stride_lh,
    NUM_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # ``offsets`` indexes the dense output, while ``Lse`` may be a view whose
    # physical row width is larger than ``NUM_HEADS``. Recover the logical
    # [row, head] coordinates and address the input with its actual strides.
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    rows = offsets // NUM_HEADS
    heads = offsets % NUM_HEADS
    lse = tl.load(Lse + rows * stride_lr + heads * stride_lh,
                  mask=mask).to(tl.float32)
    valid = tl.load(ValidCounts + rows, mask=mask, other=0) > 0
    invalid_lse = (lse != lse) | (lse == float('inf'))
    lse = tl.where(valid & ~invalid_lse, lse, -float('inf'))
    tl.store(Out + offsets, lse, mask=mask)


@triton.jit
def _correct_dcp_attention_output_kernel(
    LocalOutput,
    GatheredLse,
    CorrectedOutput,
    stride_ob,
    stride_oh,
    stride_od,
    stride_ln,
    stride_lb,
    stride_lh,
    stride_ch,
    stride_cb,
    stride_cd,
    DCP_RANK: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    rank_offsets = tl.arange(0, BLOCK_N)
    rank_mask = rank_offsets < DCP_SIZE
    lse_offsets = (rank_offsets * stride_ln + row * stride_lb +
                   head * stride_lh)
    lse = tl.load(GatheredLse + lse_offsets,
                  mask=rank_mask,
                  other=-float('inf')).to(tl.float32)

    max_lse = tl.max(lse, axis=0)
    safe_max_lse = tl.where(max_lse == -float('inf'), 0.0, max_lse)
    exp_lse = tl.exp(lse - safe_max_lse)
    denominator = tl.sum(exp_lse, axis=0)
    numerator = tl.sum(tl.where(rank_offsets == DCP_RANK, exp_lse, 0.0),
                       axis=0)
    correction = tl.where(denominator > 0.0, numerator / denominator, 0.0)

    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM
    input_offsets = (row * stride_ob + head * stride_oh +
                     dim_offsets * stride_od)
    output_offsets = (head * stride_ch + row * stride_cb +
                      dim_offsets * stride_cd)
    output = tl.load(LocalOutput + input_offsets, mask=dim_mask,
                     other=0.0).to(tl.float32)
    output = tl.where(correction == 0.0, 0.0, output * correction)
    tl.store(CorrectedOutput + output_offsets, output, mask=dim_mask)


@triton.jit
def _merge_attention_states_kernel(
    PrefixOutput,
    PrefixLse,
    SuffixOutput,
    SuffixLse,
    Output,
    OutputLse,
    stride_pob,
    stride_poh,
    stride_pod,
    stride_plb,
    stride_plh,
    stride_sob,
    stride_soh,
    stride_sod,
    stride_slb,
    stride_slh,
    stride_ob,
    stride_oh,
    stride_od,
    stride_olb,
    stride_olh,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    prefix_lse = tl.load(PrefixLse + row * stride_plb +
                         head * stride_plh).to(tl.float32)
    suffix_lse = tl.load(SuffixLse + row * stride_slb +
                         head * stride_slh).to(tl.float32)
    prefix_lse = tl.where((prefix_lse == prefix_lse)
                          & (prefix_lse != float('inf')), prefix_lse,
                          -float('inf'))
    suffix_lse = tl.where((suffix_lse == suffix_lse)
                          & (suffix_lse != float('inf')), suffix_lse,
                          -float('inf'))
    max_lse = tl.maximum(prefix_lse, suffix_lse)
    valid = max_lse != -float('inf')
    safe_max = tl.where(valid, max_lse, 0.0)
    prefix_exp = tl.exp(prefix_lse - safe_max)
    suffix_exp = tl.exp(suffix_lse - safe_max)
    denominator = prefix_exp + suffix_exp
    prefix_scale = tl.where(valid, prefix_exp / denominator, 0.0)
    suffix_scale = tl.where(valid, suffix_exp / denominator, 0.0)

    dims = tl.arange(0, BLOCK_D)
    mask = dims < HEAD_DIM
    prefix_offset = (row * stride_pob + head * stride_poh +
                     dims * stride_pod)
    suffix_offset = (row * stride_sob + head * stride_soh +
                     dims * stride_sod)
    output_offset = row * stride_ob + head * stride_oh + dims * stride_od
    prefix = tl.load(PrefixOutput + prefix_offset, mask=mask, other=0.0)
    suffix = tl.load(SuffixOutput + suffix_offset, mask=mask, other=0.0)
    merged = (tl.where(prefix_scale == 0.0, 0.0, prefix * prefix_scale) +
              tl.where(suffix_scale == 0.0, 0.0, suffix * suffix_scale))
    tl.store(Output + output_offset, merged, mask=mask)
    tl.store(OutputLse + row * stride_olb + head * stride_olh,
             tl.where(valid, tl.log(denominator) + safe_max,
                      -float('inf')))


@triton.jit
def _reorder_dcp_prefill_kv_kernel(
    Gathered,
    Output,
    ChunkKvSeqLens,
    KvStartLoc,
    LocalLens,
    local_capacity,
    num_sequences,
    row_width,
    stride_gs,
    stride_gd,
    stride_os,
    stride_od,
    stride_lr,
    stride_ls,
    DCP_SIZE: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    source_row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = source_row < local_capacity * DCP_SIZE
    # Each rank contributes the same capacity, including trailing padding.
    rank = source_row // local_capacity
    local_position = source_row % local_capacity

    request = 0
    request_start = tl.full((BLOCK_M, ), 0, tl.int32)
    request_id = tl.full((BLOCK_M, ), 0, tl.int32)
    position_in_request = tl.full((BLOCK_M, ), 0, tl.int32)
    found = tl.full((BLOCK_M, ), False, tl.int1)
    while request < num_sequences:
        request_len = tl.load(LocalLens + rank * stride_lr +
                              request * stride_ls, mask=row_mask, other=0).to(tl.int32)
        owns_position = ((local_position >= request_start)
                         & (local_position < request_start + request_len))
        request_id = tl.where(owns_position, request, request_id)
        position_in_request = tl.where(owns_position,
                                       local_position - request_start,
                                       position_in_request)
        found |= owns_position
        request_start += request_len
        request += 1

    global_position = dcp_global_position(position_in_request, rank, DCP_SIZE, INTERLEAVE)
    chunk_kv_seqlen = tl.load(ChunkKvSeqLens + request_id, mask=found, other=0)
    output_start = tl.load(KvStartLoc + request_id, mask=found, other=0)
    valid_row = row_mask & found & (global_position < chunk_kv_seqlen)

    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < row_width
    value = tl.load(Gathered + source_row[:, None] * stride_gs +
                    dim_offsets[None, :] * stride_gd,
                    mask=valid_row[:, None] & dim_mask[None, :],
                    other=0.0)
    output_row = output_start + global_position
    tl.store(Output + output_row[:, None] * stride_os + dim_offsets[None, :] * stride_od,
             value,
             mask=valid_row[:, None] & dim_mask[None, :])


def sanitize_dcp_lse(local_lse: torch.Tensor,
                     valid_counts: torch.Tensor) -> torch.Tensor:
    """Return contiguous FP32 LSE with invalid entries masked to -inf.

    Mask rows with no valid KV entries, plus NaN and +inf entries.
    """
    assert local_lse.dim() == 2
    assert valid_counts.shape == local_lse.shape[:1]
    output = torch.empty(local_lse.shape,
                         dtype=torch.float32,
                         device=local_lse.device)
    numel = local_lse.numel()
    block = 256
    # FlashMLA may pad the gathered query heads for kernel alignment and slice
    # its LSE result back to the original head count. The sliced tensor then
    # has the expected [tokens, heads] shape but retains the padded row stride.
    # Pass both input strides so this sanitization kernel can also compact the
    # LSE for all-gather without an extra ``contiguous()`` copy.
    _sanitize_dcp_lse_kernel[(triton.cdiv(numel, block), )](
        local_lse,
        valid_counts,
        output,
        numel,
        local_lse.stride(0),
        local_lse.stride(1),
        NUM_HEADS=local_lse.size(1),
        BLOCK=block,
    )
    return output


def correct_dcp_attention_output(local_output: torch.Tensor,
                                 gathered_lse: torch.Tensor,
                                 *, dcp_rank: int) -> torch.Tensor:
    """Apply global softmax correction and transpose for reduce-scatter.

    Args:
        local_output: Shard-local normalized output in ``[tokens, heads, dim]``.
        gathered_lse: Sanitized LSE values in ``[dcp, tokens, heads]``.
        dcp_rank: Rank of ``local_output`` within the DCP group.

    Returns:
        Corrected contributions in ``[heads, tokens, dim]``, retaining the input dtype. Correction arithmetic is FP32.
    """
    assert local_output.dim() == 3 and gathered_lse.dim() == 3
    dcp_size, num_tokens, num_heads = gathered_lse.shape
    assert local_output.shape[:2] == (num_tokens, num_heads)
    assert 0 <= dcp_rank < dcp_size

    corrected = torch.empty((num_heads, num_tokens, local_output.size(2)),
                            dtype=local_output.dtype,
                            device=local_output.device)
    block_n = triton.next_power_of_2(dcp_size)
    block_d = triton.next_power_of_2(local_output.size(2))
    _correct_dcp_attention_output_kernel[(num_tokens, num_heads)](
        local_output,
        gathered_lse,
        corrected,
        *local_output.stride(),
        *gathered_lse.stride(),
        *corrected.stride(),
        DCP_RANK=dcp_rank,
        DCP_SIZE=dcp_size,
        HEAD_DIM=local_output.size(2),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return corrected


def merge_attention_states(
        prefix_output: torch.Tensor, prefix_lse: torch.Tensor,
        suffix_output: torch.Tensor,
        suffix_lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge in FP32, retaining the prefix output dtype and FP32 LSE."""
    assert prefix_output.shape == suffix_output.shape
    assert prefix_lse.shape == suffix_lse.shape == prefix_output.shape[:2]
    output = torch.empty_like(prefix_output)
    output_lse = torch.empty_like(prefix_lse, dtype=torch.float32)
    block_d = triton.next_power_of_2(prefix_output.size(2))
    _merge_attention_states_kernel[prefix_output.shape[:2]](
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        output,
        output_lse,
        *prefix_output.stride(),
        *prefix_lse.stride(),
        *suffix_output.stride(),
        *suffix_lse.stride(),
        *output.stride(),
        *output_lse.stride(),
        HEAD_DIM=prefix_output.size(2),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return output, output_lse


def reorder_dcp_prefill_kv(gathered: torch.Tensor, output: torch.Tensor, *,
                           chunk_kv_seqlens: torch.Tensor,
                           kv_start_loc: torch.Tensor,
                           local_lens: torch.Tensor, interleave: int = 1) -> None:
    """Reorder an already-gathered KV chunk from rank-major to sequence order.

    Each rank contributes the same row capacity, including padding. chunk_kv_seqlens contains per-request lengths within
    this chunk, not full prefix lengths. kv_start_loc gives request offsets in output; local_lens contains chunk-local
    lengths for every rank, shaped [dcp_size, requests]. Only valid KV rows are copied; padding in output is left
    untouched.
    """
    assert gathered.is_contiguous() and output.is_contiguous()
    assert gathered.dim() == output.dim()
    dcp_size, num_sequences = local_lens.shape
    assert chunk_kv_seqlens.numel() == num_sequences
    assert kv_start_loc.numel() == num_sequences
    assert gathered.size(0) % dcp_size == 0
    local_capacity = gathered.size(0) // dcp_size
    gathered_rows = gathered.view(gathered.size(0), -1)
    output_rows = output.view(output.size(0), -1)

    row_width = gathered_rows.size(1)
    block_d = triton.next_power_of_2(row_width)
    # Process four rows per CTA to amortize scheduling and request-scan control overhead.
    block_m = 4
    _reorder_dcp_prefill_kv_kernel[(triton.cdiv(gathered_rows.size(0), block_m), )](
        gathered_rows,
        output_rows,
        chunk_kv_seqlens,
        kv_start_loc,
        local_lens,
        local_capacity,
        num_sequences,
        row_width,
        *gathered_rows.stride(),
        *output_rows.stride(),
        *local_lens.stride(),
        DCP_SIZE=dcp_size,
        INTERLEAVE=interleave,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        num_warps=8,
    )
