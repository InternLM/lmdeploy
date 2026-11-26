# Copyright (c) OpenMMLab. All rights reserved.
"""Bind one NCP decode clock to the captured state slots and physical KV
pages."""
import triton
import triton.language as tl


@triton.jit
def _fill_clock(Records, SourcePages, Pages, Positions, Lengths, Slots, RoutingRows, RowIndex,
                live, source_cols, stride_row, stride_col, WIDTH: tl.constexpr,
                CONCEPT: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    active = row < live
    request = tl.load(Records + row * 4, mask=active, other=0)
    cols = tile * TILE + tl.arange(0, TILE)
    pages = tl.load(SourcePages + request * stride_row + cols * stride_col,
                    mask=active & (cols < source_cols) & (cols < WIDTH), other=0)
    tl.store(Pages + row * WIDTH + cols, pages, mask=cols < WIDTH)
    if tile == 0:
        history = tl.load(Records + row * 4 + 1, mask=active, other=0)
        slot = tl.load(Records + row * 4 + 2, mask=active, other=0)
        index = tl.load(Records + row * 4 + 3, mask=active, other=0)
        tl.store(Positions + row, history)
        tl.store(Lengths + row, tl.where(active, history + 1, 0))
        tl.store(Slots + row, slot)
        lanes = tl.arange(0, 4)
        if CONCEPT:
            # Three retained text states and the text row completing this group.
            pool = tl.where(lanes == 3, index, -lanes - 1)
            tl.store(RoutingRows + row * 4 + lanes, tl.where(active, pool, 0))
            tl.store(RowIndex + row, tl.where(active, row, 0))
        else:
            # Save the new tail, or clear it when the fourth token completes a group.
            phase = history % 4
            carry = tl.where(lanes < phase, -lanes - 1, row)
            valid = active & (phase < 3) & (lanes <= phase)
            tl.store(RoutingRows + row * 3 + lanes, tl.where(valid, carry, -4), mask=lanes < 3)
            tl.store(RowIndex + row, tl.where(active, index, -1))


def fill_ncp_decode_clock(records, source_pages, clock, slots, routing_rows, row_index, *, concept):
    """Refresh all graph rows, including neutral values for padding and unused
    page columns."""
    pages = clock.attention.block_offsets
    rows, width = pages.shape
    tile = min(width, 128)
    _fill_clock[(rows, triton.cdiv(width, tile))](
        records, source_pages, pages, clock.positions, clock.attention.kv_seqlens, slots, routing_rows, row_index,
        records.size(0), source_pages.size(1), *source_pages.stride(), width, concept, tile)
