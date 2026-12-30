# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton kernels for NCP ConceptState pool/align/carry/latest updates.

Replaces the per-call chains of small aclnn kernels in
``backends/default/concept_state.py``:

- ``_pool_source`` (index_select + gather + where + sum*0.25, ~7 kernels)
  -> one ``pool_source_kernel`` (fp32 accumulate, sequential i=0..3 order,
  *0.25, bf16 store: bit-exact vs the eager chain).
- ``_update_carry`` (per tail: gather fresh + gather old + 2x where + index
  put, ~6 kernels x 4 tails) -> one ``update_carry_kernel`` (in-place, slot-0
  protected, sync-free).
- ``_align_source`` (index_select + gather + where) -> ``align_source_kernel``.
- ``_update_latest`` (gather + where + index put) -> ``update_latest_kernel``.

The carry/latest operands are non-contiguous ``select()`` views of the state
banks (e.g. ``encoder_bank_pool[slots, carry, S, D].select(2, i)``), so the
kernels take explicit slot/tail strides instead of forcing a copy.

All kernels are pure elementwise/gather scatter over device tensors with no
host-side data-dependent control flow, so they are ACLGraph/NPUGraph capture
safe (grid depends only on tensor shapes).
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['count', 'width', 'v_stride', 'c_slot_stride', 'c_tail_stride'])
def pool_source_kernel(
    values_ptr,
    carry_ptr,
    rows_ptr,
    slots_ptr,
    out_ptr,
    count,
    width,
    v_stride,
    c_slot_stride,
    c_tail_stride,
    CARRY_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """out[j, d] = 0.25 * sum_i (rows[j,i] >= 0 ? values[rows[j,i], d]
                                        : carry[slots[j], min(-rows[j,i]-1, 2), d])
    fp32 accumulation in i order 0..3 (matches eager sum(dim=1) on 4 elems)."""
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_r64 = pid_r.to(tl.int64)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    acc = tl.zeros((BLOCK_D, ), dtype=tl.float32)
    for i in tl.static_range(CARRY_T):
        idx = tl.load(rows_ptr + pid_r * CARRY_T + i)
        if idx >= 0:
            ii = tl.maximum(idx, 0)
            v = tl.load(values_ptr + ii.to(tl.int64) * v_stride + d, mask=dmask, other=0.0)
        else:
            ci = -idx - 1
            ci = tl.minimum(ci, 2)  # eager hardcodes clamp(0, 2)
            ci = tl.minimum(ci, CARRY_T - 1)
            ci = tl.maximum(ci, 0)
            slot = tl.load(slots_ptr + pid_r).to(tl.int64)
            v = tl.load(carry_ptr + slot * c_slot_stride + ci.to(tl.int64) * c_tail_stride + d,
                        mask=dmask,
                        other=0.0)
        acc += v.to(tl.float32)
    out = (acc * 0.25).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid_r64 * width + d, out, mask=dmask)


@triton.jit(do_not_specialize=['count', 'width', 'v_stride', 'c_slot_stride', 'c_tail_stride'])
def update_carry_kernel(
    values_ptr,
    carry_ptr,
    carry_rows_ptr,
    carry_slots_ptr,
    count,
    width,
    v_stride,
    c_slot_stride,
    c_tail_stride,
    CARRY_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """In-place carry update fused over all CARRY_T tails; slot 0 protected.

    carry[slots[j], t, d] = values[rows[j,t], d] if rows[j,t] >= 0
                            0                    if rows[j,t] == -4
                            unchanged            otherwise (and if slots[j]==0)
    Non-write rows keep their old values, matching the eager
    where(write, update, old) write-back exactly (read and write are the same
    location)."""
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    pid_r64 = pid_r.to(tl.int64)
    slot = tl.load(carry_slots_ptr + pid_r).to(tl.int64)
    if slot != 0:
        for t in tl.static_range(CARRY_T):
            row = tl.load(carry_rows_ptr + pid_r * CARRY_T + t)
            if row >= 0:
                v = tl.load(values_ptr + row.to(tl.int64) * v_stride + d, mask=dmask, other=0.0)
                tl.store(carry_ptr + slot * c_slot_stride + t * c_tail_stride + d,
                         v,
                         mask=dmask)
            elif row == -4:
                zero = tl.zeros((BLOCK_D, ), dtype=carry_ptr.dtype.element_ty)
                tl.store(carry_ptr + slot * c_slot_stride + t * c_tail_stride + d,
                         zero,
                         mask=dmask)


@triton.jit(do_not_specialize=['count', 'width', 'v_stride', 'l_stride'])
def align_source_kernel(
    values_ptr,
    latest_ptr,
    choices_ptr,
    out_ptr,
    count,
    width,
    v_stride,
    l_stride,
    LATEST_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """out[j, d] = choices[j] >= 0 ? values[choices[j], d]
                                   : latest[-choices[j] - 1, d]"""
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    pid_r64 = pid_r.to(tl.int64)
    c = tl.load(choices_ptr + pid_r)
    if c >= 0:
        cc = tl.maximum(c, 0)
        v = tl.load(values_ptr + cc.to(tl.int64) * v_stride + d, mask=dmask, other=0.0)
    else:
        li = -c - 1
        li = tl.minimum(li, LATEST_S - 1)
        li = tl.maximum(li, 0)
        v = tl.load(latest_ptr + li.to(tl.int64) * l_stride + d, mask=dmask, other=0.0)
    tl.store(out_ptr + pid_r64 * width + d, v, mask=dmask)


@triton.jit(do_not_specialize=['count', 'width', 'v_stride', 'l_stride'])
def update_latest_kernel(
    values_ptr,
    latest_ptr,
    last_rows_ptr,
    slots_ptr,
    count,
    width,
    v_stride,
    l_stride,
    BLOCK_D: tl.constexpr,
):
    """latest[slots[j], d] = values[max(last_rows[j], 0), d] if slots[j] != 0
    (slot-0 rows are protected; matches eager where(write, fresh, old))."""
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    pid_r64 = pid_r.to(tl.int64)
    slot = tl.load(slots_ptr + pid_r).to(tl.int64)
    if slot != 0:
        row = tl.load(last_rows_ptr + pid_r)
        row = tl.maximum(row, 0)
        v = tl.load(values_ptr + row.to(tl.int64) * v_stride + d, mask=dmask, other=0.0)
        tl.store(latest_ptr + slot * l_stride + d, v, mask=dmask)


def _grid(width: int, count: int, block_d: int):
    return (triton.cdiv(width, block_d), count)


def _check_index_dtype(t: torch.Tensor):
    """Triton pointer loads need int32/int64; metadata indices may be other
    int dtypes (e.g. int16 bit-packed)."""
    return t if t.dtype in (torch.int32, torch.int64) else t.long()


def _stride_row(t: torch.Tensor) -> int:
    """Row stride of a [rows, D]-view (D must be the last dim, unit stride)."""
    return t.stride(0) if t.dim() == 2 else 0


def fused_pool_source(values: torch.Tensor, carry: torch.Tensor, rows: torch.Tensor,
                      slots: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    count = rows.shape[0]
    width = values.shape[-1]
    # `rows` is pool_rows [C, 4] (one fresh row per encoder source, stride
    # rows.shape[1]); `carry` is the [N, 3, D] pool tail bank — its shape[1]
    # is the number of carry tails, NOT the number of pooled rows. Indexing
    # rows with carry.shape[1] corrupts every group past row 0 (real-model
    # golden root cause found 2026-12-21: worker UT used a 4-tail carry so
    # the mismatch was invisible there).
    carry_t = rows.shape[1] if rows.dim() == 2 else carry.shape[1]
    if out is None:
        out = values.new_empty((count, width))
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    rows = _check_index_dtype(rows)
    slots = _check_index_dtype(slots)
    pool_source_kernel[_grid(width, count, block_d)](
        values,
        carry,
        rows,
        slots,
        out,
        count,
        width,
        values.stride(0),
        carry.stride(0),
        carry.stride(1),
        CARRY_T=carry_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def fused_update_carry(values: torch.Tensor, carry: torch.Tensor, carry_rows: torch.Tensor,
                       carry_slots: torch.Tensor) -> None:
    count = carry_rows.shape[0]
    if count == 0:
        return
    width = values.shape[-1]
    carry_t = carry.shape[1]
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    carry_rows = _check_index_dtype(carry_rows)
    carry_slots = _check_index_dtype(carry_slots)
    update_carry_kernel[_grid(width, count, block_d)](
        values,
        carry,
        carry_rows,
        carry_slots,
        count,
        width,
        values.stride(0),
        carry.stride(0),
        carry.stride(1),
        CARRY_T=carry_t,
        BLOCK_D=block_d,
        num_warps=4,
    )


def fused_align_source(values: torch.Tensor, latest: torch.Tensor, choices: torch.Tensor,
                       out: torch.Tensor | None = None) -> torch.Tensor:
    count = choices.shape[0]
    width = values.shape[-1]
    if out is None:
        out = values.new_empty((count, width))
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    choices = _check_index_dtype(choices)
    align_source_kernel[_grid(width, count, block_d)](
        values,
        latest,
        choices,
        out,
        count,
        width,
        values.stride(0),
        latest.stride(0),
        LATEST_S=latest.shape[0],
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def fused_update_latest(values: torch.Tensor, latest: torch.Tensor, last_rows: torch.Tensor,
                        slots: torch.Tensor) -> None:
    count = slots.shape[0]
    if count == 0:
        return
    width = values.shape[-1]
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    last_rows = _check_index_dtype(last_rows)
    slots = _check_index_dtype(slots)
    update_latest_kernel[_grid(width, count, block_d)](
        values,
        latest,
        last_rows,
        slots,
        count,
        width,
        values.stride(0),
        latest.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
