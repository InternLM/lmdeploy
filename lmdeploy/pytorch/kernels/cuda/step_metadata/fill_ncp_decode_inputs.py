# Copyright (c) OpenMMLab. All rights reserved.
"""Bind one NCP decode clock to the captured state slots and physical KV
pages."""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised on triton-free installs
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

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


def _fill_ncp_decode_clock_torch(records, source_pages, clock, slots, routing_rows, row_index, *, concept):
    """Device-independent fallback for ``_fill_clock``.

    Uses only fixed-shape device operations so it remains graph-capturable when Triton is not installed.
    """
    pages = clock.attention.block_offsets
    rows, width = pages.shape
    device = pages.device
    live = records.shape[0]
    row_ids = torch.arange(rows, device=device, dtype=torch.long)
    active = row_ids < live
    rec = records.to(device=device, dtype=torch.long)
    if live > 0:
        safe_rows = row_ids.clamp_max(live - 1)
        rec_rows = rec.index_select(0, safe_rows)
    else:
        rec_rows = torch.zeros((rows, 4), dtype=torch.long, device=device)
    zeros_rec = torch.zeros_like(rec_rows)
    rec_rows = torch.where(active.unsqueeze(1), rec_rows, zeros_rec)
    request = rec_rows[:, 0]
    history = rec_rows[:, 1]
    slot = rec_rows[:, 2]
    index = rec_rows[:, 3]

    dest_pages = torch.zeros_like(pages)
    source_cols = source_pages.shape[1]
    take = min(width, source_cols)
    if live > 0 and take > 0:
        cols = torch.arange(take, device=device, dtype=torch.long)
        src = source_pages.index_select(0, request)[:, :take].to(dtype=pages.dtype)
        mask = active.unsqueeze(1) & (cols.unsqueeze(0) < source_cols)
        dest_pages[:, :take] = torch.where(mask, src, torch.zeros_like(src))
    pages.copy_(dest_pages)
    clock.positions.copy_(history.to(clock.positions.dtype))
    lengths = torch.where(active, history + 1, torch.zeros_like(history))
    clock.attention.kv_seqlens.copy_(lengths.to(clock.attention.kv_seqlens.dtype))
    slots.copy_(slot.to(slots.dtype))

    if concept:
        lanes = torch.arange(4, device=device, dtype=torch.long)
        pool = torch.where(lanes.unsqueeze(0) == 3, index.unsqueeze(1), (-lanes - 1).unsqueeze(0))
        routing_rows.copy_(torch.where(active.unsqueeze(1), pool,
                                       torch.zeros_like(pool)).to(routing_rows.dtype))
        row_index.copy_(torch.where(active, row_ids, torch.zeros_like(row_ids)).to(row_index.dtype))
    else:
        lanes = torch.arange(3, device=device, dtype=torch.long)
        phase = history % 4
        carry = torch.where(lanes.unsqueeze(0) < phase.unsqueeze(1),
                            (-lanes - 1).unsqueeze(0), row_ids.unsqueeze(1))
        valid = (active.unsqueeze(1) & (phase.unsqueeze(1) < 3)
                 & (lanes.unsqueeze(0) <= phase.unsqueeze(1)))
        routing_rows.copy_(torch.where(valid, carry, torch.full_like(carry, -4)).to(routing_rows.dtype))
        row_index.copy_(torch.where(active, index, torch.full_like(index, -1)).to(row_index.dtype))


def fill_ncp_decode_clock(records, source_pages, clock, slots, routing_rows, row_index, *, concept):
    """Refresh all graph rows, including neutral values for padding and unused
    page columns."""
    pages = clock.attention.block_offsets
    rows = pages.shape[0]
    if records.size(0) > rows:
        raise ValueError('Decode records exceed the captured page-table rows.')
    if _HAS_TRITON:
        _, width = pages.shape
        tile = min(width, 128)
        _fill_clock[(rows, triton.cdiv(width, tile))](
            records, source_pages, pages, clock.positions, clock.attention.kv_seqlens, slots, routing_rows,
            row_index, records.size(0), source_pages.size(1), *source_pages.stride(), width, concept, tile)
        return
    _fill_ncp_decode_clock_torch(records, source_pages, clock, slots, routing_rows, row_index, concept=concept)
