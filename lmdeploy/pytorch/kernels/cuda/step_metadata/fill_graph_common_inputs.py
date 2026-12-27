# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl


# Dummy captures copy a full block table. Live steps can reuse it or
# append columns, and their token counts/strides vary within a graph key.
@triton.jit(do_not_specialize=['BLOCK_COPY_MODE', 'copy_col_start', 'copy_cols', 'block_row_stride',
                               'num_tokens', 'batch_size', 'num_blocks', 'q_batch_size'])
def _fill_graph_common_inputs_kernel(
    input_ids,
    position_ids,
    block_offsets,
    q_start_loc,
    q_seqlens,
    kv_seqlens,
    graph_input_ids,
    graph_position_ids,
    graph_block_offsets,
    qkv_lens,
    cu_seqlens,
    dcp_local_kv_seqlens,
    input_ids_stride,
    position_ids_stride,
    block_row_stride,
    block_col_stride,
    q_start_stride,
    q_seqlens_stride,
    kv_seqlens_stride,
    graph_input_ids_stride,
    graph_position_ids_stride,
    graph_block_row_stride,
    graph_block_col_stride,
    qkv_row_stride,
    qkv_col_stride,
    cu_row_stride,
    cu_col_stride,
    num_tokens,
    batch_size,
    num_blocks,
    q_batch_size,
    state_ids,
    static_state_ids,
    state_stride,
    copy_col_start,
    copy_cols,
    BLOCK_COPY_MODE,
    PAD_VOCAB: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    MAX_BATCHES: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    PAD_QUERY_LEN: tl.constexpr,
    BLOCK_COPY: tl.constexpr,
    BLOCK_BATCHES: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
):
    tl.static_assert(MAX_TOKENS > 0, 'MAX_TOKENS must be positive')
    tl.static_assert(MAX_BATCHES > 0, 'MAX_BATCHES must be positive')
    tl.static_assert(PAD_QUERY_LEN > 0, 'PAD_QUERY_LEN must be positive')
    tl.static_assert(BLOCK_COPY > 0, 'BLOCK_COPY must be positive')
    tl.static_assert(BLOCK_BATCHES >= MAX_BATCHES,
                     'BLOCK_BATCHES must cover MAX_BATCHES')
    tl.static_assert((BLOCK_BATCHES & (BLOCK_BATCHES - 1)) == 0,
                     'BLOCK_BATCHES must be a power of two')

    program_id = tl.program_id(0)

    if program_id == 0:
        # device_assert is compiled out unless TRITON_DEBUG is enabled.
        tl.device_assert((num_tokens >= 0) & (num_tokens <= MAX_TOKENS),
                         'num_tokens exceeds graph capacity')
        tl.device_assert((batch_size >= 0) &
                         (batch_size <= MAX_BATCHES),
                         'batch_size exceeds graph capacity')
        if BLOCK_COPY_MODE != 0:
            tl.device_assert((num_blocks >= 0) & (num_blocks <= MAX_BLOCKS),
                             'num_blocks exceeds graph capacity')
        tl.device_assert(q_batch_size == batch_size,
                         'sequence and block-table batches differ')

        q_offsets = tl.arange(0, BLOCK_BATCHES)
        valid = q_offsets < MAX_BATCHES
        real = q_offsets < q_batch_size

        q_start = tl.load(q_start_loc + q_offsets * q_start_stride,
                          mask=real,
                          other=0).to(tl.int32)
        q_len = tl.load(q_seqlens + q_offsets * q_seqlens_stride,
                        mask=real,
                        other=PAD_QUERY_LEN).to(tl.int32)
        kv_len = tl.load(kv_seqlens + q_offsets * kv_seqlens_stride,
                         mask=real,
                         other=PAD_QUERY_LEN).to(tl.int32)

        tl.store(qkv_lens + q_offsets * qkv_col_stride,
                 q_start,
                 mask=valid)
        tl.store(qkv_lens + qkv_row_stride + q_offsets * qkv_col_stride,
                 q_len,
                 mask=valid)
        tl.store(qkv_lens + 2 * qkv_row_stride + q_offsets * qkv_col_stride,
                 kv_len,
                 mask=valid)
        if static_state_ids is not None:
            slots = tl.load(state_ids + q_offsets * state_stride, mask=real, other=-1)
            tl.store(static_state_ids + q_offsets, slots, mask=valid)
        if DCP_SIZE > 1:
            local_kv_len = tl.maximum((kv_len + DCP_SIZE - 1 - DCP_RANK) // DCP_SIZE, 0)
            tl.store(dcp_local_kv_seqlens + q_offsets,
                     local_kv_len,
                     mask=valid)

        cu_q = tl.cumsum(q_len, 0)
        cu_k = tl.cumsum(kv_len, 0)
        last_real_q = real & (q_offsets == q_batch_size - 1)
        tl.device_assert(cu_q == num_tokens,
                         'q_seqlens do not sum to num_tokens',
                         mask=last_real_q)
        first = q_offsets == 0
        tl.store(cu_seqlens + q_offsets * cu_col_stride, 0, mask=first)
        tl.store(cu_seqlens + cu_row_stride + q_offsets * cu_col_stride,
                 0,
                 mask=first)
        tl.store(cu_seqlens + (q_offsets + 1) * cu_col_stride,
                 cu_q,
                 mask=valid)
        tl.store(cu_seqlens + cu_row_stride +
                 (q_offsets + 1) * cu_col_stride,
                 cu_k,
                 mask=valid)
    else:
        copy_offsets = ((program_id - 1) * BLOCK_COPY +
                        tl.arange(0, BLOCK_COPY))

        live = (copy_offsets < num_tokens) & (copy_offsets < MAX_TOKENS)
        tokens = tl.load(input_ids + copy_offsets * input_ids_stride, mask=live, other=0)
        positions = tl.load(position_ids + copy_offsets * position_ids_stride, mask=live, other=0)
        if PAD_VOCAB > 0:
            # Spread dummy tokens over the vocabulary without an RNG launch.
            padding = (copy_offsets.to(tl.int64) * 7919) % PAD_VOCAB
            tokens = tl.where(live, tokens, padding)
            token_mask = copy_offsets < MAX_TOKENS
        else:
            token_mask = live
        tl.store(graph_input_ids + copy_offsets * graph_input_ids_stride, tokens, mask=token_mask)
        tl.store(graph_position_ids + copy_offsets * graph_position_ids_stride, positions, mask=token_mask)

        if MAX_BLOCKS > 0:
            if BLOCK_COPY_MODE == 0:
                return
            if BLOCK_COPY_MODE == 2:
                rows = copy_offsets // MAX_BLOCKS
                cols = copy_offsets % MAX_BLOCKS
                write = rows < MAX_BATCHES
            else:
                rows = copy_offsets // copy_cols
                cols = copy_col_start + copy_offsets % copy_cols
                write = rows < batch_size
            blocks = tl.load(block_offsets + rows * block_row_stride + cols * block_col_stride,
                             mask=(rows < batch_size) & (cols < num_blocks), other=0)
            tl.store(graph_block_offsets + rows * graph_block_row_stride + cols * graph_block_col_stride,
                     blocks, mask=write)


def fill_graph_common_inputs(input_ids: torch.Tensor,
                             position_ids: torch.Tensor,
                             block_offsets: torch.Tensor,
                             q_start_loc: torch.Tensor,
                             q_seqlens: torch.Tensor,
                             kv_seqlens: torch.Tensor,
                             graph_input_ids: torch.Tensor,
                             graph_position_ids: torch.Tensor,
                             graph_block_offsets: torch.Tensor,
                             qkv_lens: torch.Tensor,
                             cu_seqlens: torch.Tensor,
                             pad_query_len: int,
                             *,
                             dcp_local_kv_seqlens: torch.Tensor | None = None,
                             dcp_size: int = 1,
                             dcp_rank: int = 0,
                             state_ids: torch.Tensor | None = None,
                             static_state_ids: torch.Tensor | None = None,
                             block_copy_mode: int = 2,
                             copy_col_start: int = 0,
                             prev_num_blocks: int = 0,
                             pad_vocab: int = 0) -> None:
    """Fill common token, block-table, and sequence graph buffers.

    The caller randomizes padded graph token IDs first. This operation only overwrites real token/position prefixes,
    while padding the block table and sequence lengths for safe graph replay. With DCP, also fill the contiguous rank-
    local KV-length buffer, including padded requests. The common lengths and cumulative offsets remain global.
    """
    num_tokens = input_ids.size(-1)
    batch_size, num_blocks = block_offsets.size()
    max_tokens = graph_input_ids.size(-1)
    max_batches, max_blocks = graph_block_offsets.size()
    copy_cols = max(num_blocks, prev_num_blocks) - copy_col_start
    if block_copy_mode == 1 and copy_cols == 0:
        block_copy_mode = 0

    if not graph_input_ids.is_cuda:
        graph_input_ids[:, :num_tokens] = input_ids
        graph_position_ids[:, :num_tokens] = position_ids
        if pad_vocab:
            graph_input_ids[:, num_tokens:] = torch.arange(num_tokens, max_tokens) * 7919 % pad_vocab
            graph_position_ids[:, num_tokens:].zero_()
        if static_state_ids is not None:
            static_state_ids[:batch_size] = state_ids
            static_state_ids[batch_size:].fill_(-1)
        if block_copy_mode == 2:
            graph_block_offsets.zero_()
            graph_block_offsets[:batch_size, :num_blocks] = block_offsets
        elif block_copy_mode == 1:
            graph_block_offsets[:batch_size, copy_col_start:num_blocks] = block_offsets[:, copy_col_start:]
            graph_block_offsets[:batch_size, num_blocks:prev_num_blocks].zero_()
        qkv_lens.zero_()
        qkv_lens[1:].fill_(pad_query_len)
        qkv_lens[:, :q_seqlens.numel()] = torch.stack(
            (q_start_loc, q_seqlens, kv_seqlens))
        cu_seqlens[:, 0].zero_()
        cu_seqlens[:, 1:] = qkv_lens[1:].cumsum(1)
        if dcp_size > 1:
            dcp_local_kv_seqlens.copy_(((qkv_lens[2] + dcp_size - 1 - dcp_rank) // dcp_size).clamp_min(0))
        return

    block_elements = (0, batch_size * copy_cols, max_batches * max_blocks)[block_copy_mode]
    block_copy = 256
    num_copy_programs = max(
        triton.cdiv(max_tokens, block_copy),
        triton.cdiv(block_elements, block_copy),
    )
    block_batches = triton.next_power_of_2(max_batches)
    _fill_graph_common_inputs_kernel[(num_copy_programs + 1, )](
        input_ids,
        position_ids,
        block_offsets,
        q_start_loc,
        q_seqlens,
        kv_seqlens,
        graph_input_ids,
        graph_position_ids,
        graph_block_offsets,
        qkv_lens,
        cu_seqlens,
        dcp_local_kv_seqlens,
        input_ids.stride(-1),
        position_ids.stride(-1),
        block_offsets.stride(0),
        block_offsets.stride(1),
        q_start_loc.stride(0),
        q_seqlens.stride(0),
        kv_seqlens.stride(0),
        graph_input_ids.stride(-1),
        graph_position_ids.stride(-1),
        graph_block_offsets.stride(0),
        graph_block_offsets.stride(1),
        qkv_lens.stride(0),
        qkv_lens.stride(1),
        cu_seqlens.stride(0),
        cu_seqlens.stride(1),
        num_tokens,
        batch_size,
        num_blocks,
        q_seqlens.numel(),
        state_ids,
        static_state_ids,
        state_ids.stride(0) if state_ids is not None else 0,
        copy_col_start,
        copy_cols,
        BLOCK_COPY_MODE=block_copy_mode,
        PAD_VOCAB=pad_vocab,
        MAX_TOKENS=max_tokens,
        MAX_BATCHES=max_batches,
        MAX_BLOCKS=max_blocks,
        PAD_QUERY_LEN=pad_query_len,
        BLOCK_COPY=block_copy,
        BLOCK_BATCHES=block_batches,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        num_warps=4,
    )


def fill_v41_dspark_decode_graph_inputs(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    block_offsets: torch.Tensor,
    q_start_loc: torch.Tensor,
    q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    graph_input_ids: torch.Tensor,
    graph_position_ids: torch.Tensor,
    graph_block_offsets: torch.Tensor,
    qkv_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pad_query_len: int,
    *,
    state_ids: torch.Tensor | None = None,
    static_state_ids: torch.Tensor | None = None,
    block_copy_mode: int = 2,
    copy_col_start: int = 0,
    prev_num_blocks: int = 0,
    dcp_local_kv_seqlens: torch.Tensor | None = None,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    vocab_size: int = 1,
) -> None:
    """Stage packed decode rows in one specialization of the common kernel.

    Real rows use their own starts and lengths. Only graph padding uses
    pad_query_len (the bucket's average width for adaptive verification).
    Mode 0 also covers the flat-ring draft, which has no paged KV blocks.
    """
    batch, width = block_offsets.shape
    capacity, cols = graph_block_offsets.shape
    if (batch > capacity or q_seqlens.shape != (batch,) or q_start_loc.shape != (batch,)
            or kv_seqlens.shape != (batch,) or qkv_lens.shape != (3, capacity)
            or cu_seqlens.shape != (2, capacity + 1)):
        raise ValueError('Invalid decode graph batch or length buffers.')
    if (input_ids.shape != position_ids.shape or input_ids.ndim != 2 or input_ids.size(0) != 1
            or graph_input_ids.shape != graph_position_ids.shape or graph_input_ids.size(0) != 1
            or input_ids.numel() > graph_input_ids.numel() or pad_query_len <= 0 or vocab_size <= 0):
        raise ValueError('Invalid decode graph token buffers or padding.')
    if (state_ids is None) != (static_state_ids is None) or (
            state_ids is not None and (state_ids.shape != (batch,) or static_state_ids.shape != (capacity,)
                                       or not static_state_ids.is_contiguous())):
        raise ValueError('Invalid decode graph state buffers.')
    if block_copy_mode not in (0, 1, 2) or (block_copy_mode and (width > cols or cols == 0)):
        raise ValueError('Invalid graph block copy mode or capacity.')
    if block_copy_mode == 1 and not (0 <= copy_col_start <= width and 0 <= prev_num_blocks <= cols):
        raise ValueError('Invalid graph block copy range.')
    if not 0 <= dcp_rank < dcp_size or (dcp_size > 1 and (
            dcp_local_kv_seqlens is None or dcp_local_kv_seqlens.shape != (capacity,)
            or not dcp_local_kv_seqlens.is_contiguous())):
        raise ValueError('Invalid DCP rank or local length buffer.')
    fill_graph_common_inputs(
        input_ids, position_ids, block_offsets, q_start_loc, q_seqlens, kv_seqlens,
        graph_input_ids, graph_position_ids, graph_block_offsets, qkv_lens, cu_seqlens, pad_query_len,
        dcp_local_kv_seqlens=dcp_local_kv_seqlens, dcp_size=dcp_size, dcp_rank=dcp_rank,
        state_ids=state_ids, static_state_ids=static_state_ids, block_copy_mode=block_copy_mode,
        copy_col_start=copy_col_start, prev_num_blocks=prev_num_blocks, pad_vocab=vocab_size)
