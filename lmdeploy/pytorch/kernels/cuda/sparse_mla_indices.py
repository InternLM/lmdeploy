# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _map_sparse_prefix(Ids, Table, Mapped, Length, width: tl.constexpr, padded: tl.constexpr,
                       query_len: tl.constexpr, page_size: tl.constexpr, page_stride: tl.constexpr,
                       token_stride: tl.constexpr, index_stride: tl.constexpr, pages,
                       ids_s0, ids_s1, table_s0, table_s1, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    token = tl.load(Ids + row * ids_s0 + col * ids_s1, col < width, other=-1)
    page = token // page_size
    valid = (token >= 0) & (page < pages)
    block = tl.load(Table + row // query_len * table_s0 + page * table_s1, valid, other=-1)
    valid &= block >= 0
    offset = (block.to(tl.int64) * page_stride + token % page_size * token_stride) // index_stride
    tl.store(Mapped + row * padded + col, tl.where(valid, offset, -1), col < padded)
    # Interior holes are legal: only the suffix after the last valid entry is removable.
    tl.store(Length + row, tl.max(tl.where(valid, col + 1, 0), axis=0))


def map_sparse_prefix(indices: torch.Tensor, table: torch.Tensor, page_size: int, page_stride: int,
                      token_stride: int, index_stride: int, alignment: int):
    """Map paged BF16 KV addresses, pad and produce live prefix lengths in one
    launch."""
    rows, width = indices.shape
    padded = triton.cdiv(width, alignment) * alignment
    mapped = indices.new_empty((rows, 1, padded), dtype=torch.int32)
    lengths = indices.new_empty((rows,), dtype=torch.int32)
    _map_sparse_prefix[(rows,)](indices, table, mapped, lengths, width, padded, rows // table.size(0),
                                page_size, page_stride, token_stride, index_stride, table.size(1),
                                *indices.stride(), *table.stride(), triton.next_power_of_2(padded))
    return mapped, lengths
