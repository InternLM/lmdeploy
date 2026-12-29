# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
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
    tl.static_assert(MAX_BLOCKS > 0, 'MAX_BLOCKS must be positive')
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

        token_mask = ((copy_offsets < num_tokens) &
                      (copy_offsets < MAX_TOKENS))
        token_ids = tl.load(input_ids + copy_offsets * input_ids_stride,
                            mask=token_mask)
        positions = tl.load(position_ids +
                            copy_offsets * position_ids_stride,
                            mask=token_mask)
        tl.store(graph_input_ids +
                 copy_offsets * graph_input_ids_stride,
                 token_ids,
                 mask=token_mask)
        tl.store(graph_position_ids +
                 copy_offsets * graph_position_ids_stride,
                 positions,
                 mask=token_mask)

        block_mask = copy_offsets < MAX_BATCHES * MAX_BLOCKS
        block_rows = copy_offsets // MAX_BLOCKS
        block_cols = copy_offsets % MAX_BLOCKS
        real_blocks = (block_rows < batch_size) & (block_cols < num_blocks)
        blocks = tl.load(block_offsets + block_rows * block_row_stride +
                         block_cols * block_col_stride,
                         mask=real_blocks,
                         other=0).to(tl.int32)
        tl.store(graph_block_offsets +
                 block_rows * graph_block_row_stride +
                 block_cols * graph_block_col_stride,
                 blocks,
                 mask=block_mask)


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
                             dcp_rank: int = 0) -> None:
    """Fill common token, block-table, and sequence graph buffers.

    The caller randomizes padded graph token IDs first. This operation only overwrites real token/position prefixes,
    while padding the block table and sequence lengths for safe graph replay. With DCP, also fill the contiguous rank-
    local KV-length buffer, including padded requests. The common lengths and cumulative offsets remain global.
    """
    num_tokens = input_ids.size(-1)
    batch_size, num_blocks = block_offsets.size()

    if not graph_input_ids.is_cuda:
        graph_input_ids[:, :num_tokens] = input_ids
        graph_position_ids[:, :num_tokens] = position_ids
        graph_block_offsets.zero_()
        graph_block_offsets[:batch_size, :num_blocks] = block_offsets
        qkv_lens.zero_()
        qkv_lens[1:].fill_(pad_query_len)
        qkv_lens[:, :q_seqlens.numel()] = torch.stack(
            (q_start_loc, q_seqlens, kv_seqlens))
        cu_seqlens[:, 0].zero_()
        cu_seqlens[:, 1:] = qkv_lens[1:].cumsum(1)
        if dcp_size > 1:
            dcp_local_kv_seqlens.copy_(((qkv_lens[2] + dcp_size - 1 - dcp_rank) // dcp_size).clamp_min(0))
        return

    max_tokens = graph_input_ids.size(-1)
    max_batches, max_blocks = graph_block_offsets.size()
    block_copy = 256
    num_copy_programs = max(
        triton.cdiv(max_tokens, block_copy),
        triton.cdiv(max_batches * max_blocks, block_copy),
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


@triton.jit
def _fill_qwen4_decode_graph_inputs_kernel(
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
    ssm_bank,
    ssm_inputs,
    ssm_outputs,
    static_ssm_bank,
    static_ssm_inputs,
    static_ssm_outputs,
    qsa_positions,
    qsa_slots,
    qsa_visible_groups,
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
    ssm_batch,
    MAX_TOKENS: tl.constexpr,
    MAX_BATCHES: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    PAD_QUERY_LEN: tl.constexpr,
    BLOCK_COPY: tl.constexpr,
    BLOCK_BATCHES: tl.constexpr,
    SSM_V: tl.constexpr,
    SSM_W: tl.constexpr,
    SSM_COLS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_VIS_GROUPS: tl.constexpr,
):
    program_id = tl.program_id(0)
    if program_id == 0:
        q_offsets = tl.arange(0, BLOCK_BATCHES)
        valid = q_offsets < MAX_BATCHES
        real = q_offsets < q_batch_size
        pad = (q_offsets >= q_batch_size) & valid

        q_start = tl.load(q_start_loc + q_offsets * q_start_stride, mask=real, other=0).to(tl.int32)
        q_len = tl.load(q_seqlens + q_offsets * q_seqlens_stride, mask=real, other=PAD_QUERY_LEN).to(tl.int32)
        kv_len = tl.load(kv_seqlens + q_offsets * kv_seqlens_stride, mask=real, other=PAD_QUERY_LEN).to(tl.int32)

        cu_q = tl.cumsum(q_len, 0)
        cu_k = tl.cumsum(kv_len, 0)
        cu_k_total = tl.sum(tl.where(real, kv_len, 0), axis=0)

        out_q_start = tl.where(pad, q_batch_size, q_start)
        out_q_len = tl.where(pad, 0, q_len)
        out_kv_len = tl.where(pad, 0, kv_len)
        tl.store(qkv_lens + q_offsets * qkv_col_stride, out_q_start, mask=valid)
        tl.store(qkv_lens + qkv_row_stride + q_offsets * qkv_col_stride, out_q_len, mask=valid)
        tl.store(qkv_lens + 2 * qkv_row_stride + q_offsets * qkv_col_stride, out_kv_len, mask=valid)

        first = q_offsets == 0
        tl.store(cu_seqlens + q_offsets * cu_col_stride, 0, mask=first)
        tl.store(cu_seqlens + cu_row_stride + q_offsets * cu_col_stride, 0, mask=first)
        tl.store(cu_seqlens + (q_offsets + 1) * cu_col_stride, tl.where(pad, q_batch_size, cu_q), mask=valid)
        tl.store(cu_seqlens + cu_row_stride + (q_offsets + 1) * cu_col_stride,
                 tl.where(pad, cu_k_total, cu_k), mask=valid)

        if q_batch_size < MAX_BATCHES:
            pad_tok = tl.load(input_ids, mask=q_batch_size > 0, other=0)
            tl.store(graph_input_ids + q_offsets * graph_input_ids_stride, pad_tok, mask=pad)

        # Compact SSM state IDs
        cols = tl.arange(0, SSM_COLS)
        rows2d = q_offsets[:, None]
        cols2d = cols[None, :]
        ssm_real = rows2d < ssm_batch
        ssm_valid = rows2d < MAX_BATCHES
        bank_ids = tl.load(ssm_bank + rows2d * SSM_V + cols2d, ssm_real & (cols2d < SSM_V), other=-1)
        output_ids = tl.load(ssm_outputs + rows2d * SSM_W + cols2d, ssm_real & (cols2d < SSM_W), other=-1)
        in_ids = tl.load(ssm_inputs + q_offsets, q_offsets < ssm_batch, other=-1)
        tl.store(static_ssm_bank + rows2d * SSM_V + cols2d, bank_ids, ssm_valid & (cols2d < SSM_V))
        tl.store(static_ssm_outputs + rows2d * SSM_W + cols2d, output_ids, ssm_valid & (cols2d < SSM_W))
        tl.store(static_ssm_inputs + q_offsets, in_ids, valid)

        # QSA decode coordinates
        pos = tl.where(real, kv_len - 1, -1)
        logical_page = tl.where(pos >= 0, pos // PAGE_SIZE, 0)
        page_valid = real & (pos >= 0) & (logical_page < num_blocks)
        page = tl.load(block_offsets + q_offsets * block_row_stride + logical_page * block_col_stride,
                       mask=page_valid, other=-1)
        slot = tl.where(real & (page >= 0), page * PAGE_SIZE + pos % PAGE_SIZE, -1)
        tl.store(qsa_positions + q_offsets, pos, mask=valid)
        tl.store(qsa_slots + q_offsets, slot, mask=valid)
        if HAS_VIS_GROUPS:
            tl.store(qsa_visible_groups + q_offsets, tl.where(real, (pos + 1) // RATIO, 0), mask=valid)
    else:
        copy_offsets = ((program_id - 1) * BLOCK_COPY + tl.arange(0, BLOCK_COPY))
        token_mask = (copy_offsets < num_tokens) & (copy_offsets < MAX_TOKENS)
        token_ids = tl.load(input_ids + copy_offsets * input_ids_stride, mask=token_mask)
        positions = tl.load(position_ids + copy_offsets * position_ids_stride, mask=token_mask)
        tl.store(graph_input_ids + copy_offsets * graph_input_ids_stride, token_ids, mask=token_mask)
        tl.store(graph_position_ids + copy_offsets * graph_position_ids_stride, positions, mask=token_mask)

        block_mask = copy_offsets < MAX_BATCHES * MAX_BLOCKS
        block_rows = copy_offsets // MAX_BLOCKS
        block_cols = copy_offsets % MAX_BLOCKS
        real_blocks = (block_rows < batch_size) & (block_cols < num_blocks)
        blocks = tl.load(block_offsets + block_rows * block_row_stride + block_cols * block_col_stride,
                         mask=real_blocks, other=0).to(tl.int32)
        tl.store(graph_block_offsets + block_rows * graph_block_row_stride + block_cols * graph_block_col_stride,
                 blocks, mask=block_mask)


def fill_qwen4_decode_graph_inputs(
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
    ssm_source,
    ssm_dest,
    qsa_positions: torch.Tensor,
    qsa_slots: torch.Tensor,
    qsa_visible_groups: torch.Tensor | None,
    page_size: int,
    ratio: int,
    pad_query_len: int,
) -> None:
    """Fuse common graph input copy, compact state ID staging, padding, and QSA
    decode coordinates into one launch."""
    num_tokens = input_ids.size(-1)
    batch_size, num_blocks = block_offsets.size()
    max_tokens = graph_input_ids.size(-1)
    max_batches, max_blocks = graph_block_offsets.size()
    block_copy = 256
    num_copy_programs = max(
        triton.cdiv(max_tokens, block_copy),
        triton.cdiv(max_batches * max_blocks, block_copy),
    )
    block_batches = triton.next_power_of_2(max_batches)
    ssm_v = ssm_source.state_ids.shape[1]
    ssm_w = ssm_source.output_state_ids.shape[1]
    ssm_cols = triton.next_power_of_2(max(ssm_v, ssm_w))
    has_vis = qsa_visible_groups is not None
    _fill_qwen4_decode_graph_inputs_kernel[(num_copy_programs + 1, )](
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
        ssm_source.state_ids,
        ssm_source.input_state_ids,
        ssm_source.output_state_ids,
        ssm_dest.state_ids,
        ssm_dest.input_state_ids,
        ssm_dest.output_state_ids,
        qsa_positions,
        qsa_slots,
        qsa_visible_groups if has_vis else qsa_positions,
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
        ssm_source.state_ids.shape[0],
        MAX_TOKENS=max_tokens,
        MAX_BATCHES=max_batches,
        MAX_BLOCKS=max_blocks,
        PAD_QUERY_LEN=pad_query_len,
        BLOCK_COPY=block_copy,
        BLOCK_BATCHES=block_batches,
        SSM_V=ssm_v,
        SSM_W=ssm_w,
        SSM_COLS=ssm_cols,
        PAGE_SIZE=page_size,
        RATIO=ratio,
        HAS_VIS_GROUPS=has_vis,
        num_warps=4,
    )
