# Copyright (c) OpenMMLab. All rights reserved.
"""SM90 BF16 sparse decode over a paged latent cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_sparse_slots(Indices, Table, Slots, Counts,
                       width: tl.constexpr, query_width: tl.constexpr,
                       ids_s0, ids_s1, table_s0, table_s1, table_width,
                       block_size: tl.constexpr, block_rows: tl.constexpr,
                       tile_width: tl.constexpr):
    """Compact valid physical KV slots and count them per query row."""
    row = tl.program_id(0)
    column = tl.arange(0, tile_width)
    token = tl.load(Indices + row * ids_s0 + column * ids_s1, column < width, other=-1)
    table_column = token // block_size
    valid = (token >= 0) & (table_column < table_width)
    block = tl.load(Table + row // query_width * table_s0 + table_column * table_s1, valid, other=-1)
    valid &= block >= 0
    slot = block * block_rows + token % block_size
    packed_column = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(Slots + row * width + packed_column, slot, valid)
    tl.store(Counts + row, tl.sum(valid.to(tl.int32)))


@triton.jit
def _clip_work_to_sparse_counts(Workspace, PlannedEnd, Counts, work_capacity: tl.constexpr,
                                work_count_offset: tl.constexpr, row_offset: tl.constexpr,
                                start_offset: tl.constexpr, end_offset: tl.constexpr,
                                tile: tl.constexpr):
    """Clamp each work item to the live KV count for its query row."""
    work = tl.program_id(0) * tile + tl.arange(0, tile)
    active = (work < work_capacity) & (work < tl.load(Workspace + work_count_offset))
    row = tl.load(Workspace + row_offset + work, active, other=0)
    valid_count = tl.load(Counts + row, active, other=0)
    start = tl.load(Workspace + start_offset + work, active, other=0)
    end = tl.load(PlannedEnd + work, active, other=0)
    tl.store(Workspace + end_offset + work, tl.maximum(start, tl.minimum(end, valid_count)), active)


def _fa3_workspace_bytes(num_sms: int) -> int:
    """Bound the FlashInfer 0.7.4 FA3 MLA floating workspace per plan."""
    # MLAPlan in attention/scheduler.cuh reserves two partial tiles per
    # cluster. Each CTA owns 64 rows of BF16 output and one FP32 LSE per
    # row. Cluster size times cluster count is at most the SM count.
    rows = 2 * num_sms * 64
    size = rows * (512 * 2 + 4)
    mib = 1024 * 1024
    return (size + mib - 1) // mib * mib


class FlashInferSparsePlan:
    """One immutable CSR upper bound per captured query shape."""

    def __init__(self, device, rows, heads, width, rope_dim, scale):
        try:
            import flashinfer
            from flashinfer.mla import BatchMLAPagedAttentionWrapper
        except ImportError as exc:
            raise ImportError("Install 'lmdeploy[flashinfer-mla]' to use SM90 sparse MLA.") from exc
        if flashinfer.__version__.split('+')[0] != '0.7.4':
            raise RuntimeError('SM90 sparse MLA requires the FlashInfer 0.7.4 FA3 plan ABI.')

        self.slots = torch.zeros(rows * width, dtype=torch.int32, device=device)
        self.counts = torch.empty(rows, dtype=torch.int32, device=device)
        indices = torch.arange(rows + 1, dtype=torch.int32)
        lengths = torch.full((rows,), width, dtype=torch.int32)
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.wrapper = BatchMLAPagedAttentionWrapper(
            torch.empty(_fa3_workspace_bytes(num_sms), dtype=torch.uint8, device=device),
            qo_indptr=torch.empty(rows + 1, dtype=torch.int32, device=device),
            kv_indptr=torch.empty(rows + 1, dtype=torch.int32, device=device),
            kv_indices=self.slots,
            kv_len_arr=torch.empty(rows, dtype=torch.int32, device=device),
            use_cuda_graph=True,
            backend='fa3',
        )
        self.wrapper.plan(indices, indices * width, self.slots, lengths, heads, 512, rope_dim, 1,
                          False, scale, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

        # FlashInfer 0.7.4 planabi2 stores per-work KV ends on the device.
        # Bound the original plan to real sparse counts on every replay.
        # Field layout follows the upstream FlashInfer MLAPlanInfo used by
        # vLLM's flashinfer_mla_sparse_sm90 backend.
        info = tuple(map(int, self.wrapper._plan_info))
        if len(info) != 18 or any(info[i] % 4 for i in (2, 3, 13, 14, 15)):
            raise RuntimeError('Unexpected FlashInfer SM90 MLA plan ABI.')
        self.workspace = self.wrapper._planned_backend._int_workspace_buffer.view(torch.int32)
        query_indptr, kv_indptr = info[2] // 4, info[3] // 4
        self.work_capacity = kv_indptr - query_indptr
        work_count = info[15] // 4 + info[1]
        self.clamp_offsets = (work_count, query_indptr, info[13] // 4, info[14] // 4)
        kv_end = self.clamp_offsets[-1]
        offsets = (*self.clamp_offsets[1:], kv_indptr)
        if (self.work_capacity <= 0 or not 0 <= work_count < self.workspace.numel()
                or any(offset < 0 or offset + self.work_capacity > self.workspace.numel() for offset in offsets)):
            raise RuntimeError('The sparse MLA work plan is out of bounds.')
        self.planned_end = self.workspace[kv_end:kv_end + self.work_capacity].clone()

    def forward(self, query, kv, logical_indices, block_table, query_width, block_rows):
        """Refresh the sparse slots and work bounds, then run FA3 attention."""
        rows, width = logical_indices.shape
        _pack_sparse_slots[(rows,)](
            logical_indices, block_table, self.slots, self.counts,
            width, query_width, *logical_indices.stride(), *block_table.stride(), block_table.size(1),
            kv.size(1), block_rows, triton.next_power_of_2(width),
            num_warps=8,
        )
        _clip_work_to_sparse_counts[(triton.cdiv(self.work_capacity, 1024),)](
            self.workspace, self.planned_end, self.counts, self.work_capacity,
            *self.clamp_offsets, 1024,
        )
        last_token = (kv.size(0) - 1) * block_rows + kv.size(1)
        flat = kv.as_strided((last_token, 1, kv.size(-1)), (kv.stride(1), kv.stride(2), 1))
        return self.wrapper.run(query[..., :512], query[..., 512:], flat[..., :512], flat[..., 512:])
