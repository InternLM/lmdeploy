# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA graph buffer padding, compact decode staging, and HBM headroom
helpers."""

from copy import copy

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.cuda.attention.qsa import Qwen4AttentionMetaBuilder
from lmdeploy.pytorch.distributed import get_dcp_world_rank
from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import fill_qwen4_decode_graph_inputs


@triton.jit
def _pad_decode_graph_buffers_kernel(
    input_ids_ptr,
    qkv_lens_ptr,
    cu_seqlens_ptr,
    qkv_row_stride,
    cu_row_stride,
    real_batch,
    max_batches,
    BLOCK: tl.constexpr,
):
    rows = tl.arange(0, BLOCK)
    pad = (rows >= real_batch) & (rows < max_batches)
    pad_token = tl.load(input_ids_ptr, mask=real_batch > 0, other=0)
    tl.store(input_ids_ptr + rows, pad_token, mask=pad)
    # Keep q_start_loc monotonic and zero out padded q/kv sequence lengths.
    tl.store(qkv_lens_ptr + rows, real_batch, mask=pad)
    tl.store(qkv_lens_ptr + qkv_row_stride + rows, 0, mask=pad)
    tl.store(qkv_lens_ptr + 2 * qkv_row_stride + rows, 0, mask=pad)
    tl.store(cu_seqlens_ptr + rows + 1, real_batch, mask=pad)
    cu_k_total = tl.load(cu_seqlens_ptr + cu_row_stride + real_batch)
    tl.store(cu_seqlens_ptr + cu_row_stride + rows + 1, cu_k_total, mask=pad)


def pad_cuda_decode_graph_buffers(input_buffers: dict[str, torch.Tensor], real_batch: int, max_batches: int) -> None:
    """Zero padded decode row lengths and clamp cumulative offsets in one
    launch."""
    input_ids = input_buffers['input_ids']
    qkv_lens = input_buffers['qkv_lens']
    cu_seqlens = input_buffers['cu_seqlens']
    if not input_ids.is_cuda:
        pad_tok = input_ids[0, 0] if real_batch > 0 else 0
        input_ids[0, real_batch:] = pad_tok
        qkv_lens[0, real_batch:] = real_batch
        qkv_lens[1:, real_batch:] = 0
        cu_seqlens[0, real_batch + 1:] = real_batch
        cu_seqlens[1, real_batch + 1:] = cu_seqlens[1, real_batch]
        return
    _pad_decode_graph_buffers_kernel[(1,)](
        input_ids,
        qkv_lens,
        cu_seqlens,
        qkv_lens.stride(0),
        cu_seqlens.stride(0),
        real_batch,
        max_batches,
        BLOCK=triton.next_power_of_2(max_batches),
        num_warps=1,
    )


def has_cuda_cudagraph_headroom(device: torch.device, extra_bytes: int = 0) -> tuple[bool, int]:
    """Return ``(ok, free_bytes)`` checking 10% total HBM reserve plus
    ``extra_bytes``."""
    free, total = torch.cuda.mem_get_info(device)
    return free >= total // 10 + extra_bytes, free


def stage_cuda_compact_decode_cudagraph(
    graph_meta,
    context,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    block_offsets: torch.Tensor,
    attn_metadata,
    inputs_embeds: torch.Tensor | None,
    past_key_values,
    mrope_position_ids: torch.Tensor | None,
) -> dict | None:
    """Stage compact decode inputs and QSA coordinates in one fused CUDA launch
    when eligible."""
    compact = context.ssm_state_meta
    step_plan = graph_meta.step_meta_plan
    step_buffers = graph_meta.step_meta_buffers
    if not (
        input_ids.is_cuda
        and inputs_embeds is None
        and not graph_meta.use_mrope
        and not graph_meta.needs_replayssm_force_flush
        and not graph_meta.use_flash_mla
        and not graph_meta.use_fa3_decoding
        and not context.is_dummy
        and graph_meta.decode_query_len == 1
        and compact is not None
        and not compact.runtime_is_auxiliary
        and graph_meta.ssm_state_id_buffers is not None
        and step_plan is not None
        and step_buffers is not None
        and len(step_plan.attention_builders) == 1
        and all(
            getattr(u, 'output_key', None) == 'gated_delta' and getattr(u, 'indexed_state', False)
            for u in step_plan.step_updaters
        )
        and isinstance(step_plan.attention_builders[0], Qwen4AttentionMetaBuilder)
        and block_offsets.size(0) == context.q_seqlens.numel()
        and get_dcp_world_rank()[0] == 1
    ):
        return None

    ssm_dest = graph_meta.ssm_state_id_buffers
    ssm_batch, bank_width = compact.state_ids.shape
    padded_batch = ssm_dest.state_ids.shape[0]
    width = compact.output_state_ids.shape[1]
    if (ssm_batch > padded_batch or ssm_dest.state_ids.shape[1] != bank_width
            or ssm_dest.output_state_ids.shape[1] != width):
        raise ValueError('Compact graph staging requires matching bank/update widths and batch capacity.')
    if (compact.input_state_ids.device != ssm_dest.input_state_ids.device
            or compact.input_state_ids.device.type != 'cuda'):
        raise ValueError('Compact graph staging requires CUDA tables on the same device.')

    input_buffers = graph_meta.input_buffers
    qsa_buf = step_buffers.attention_buffers[0]
    builder = step_plan.attention_builders[0]
    fill_qwen4_decode_graph_inputs(
        input_ids,
        position_ids,
        block_offsets,
        attn_metadata.q_start_loc,
        attn_metadata.q_seqlens,
        attn_metadata.kv_seqlens,
        input_buffers['input_ids'],
        input_buffers['position_ids'],
        input_buffers['block_offsets'],
        input_buffers['qkv_lens'],
        input_buffers['cu_seqlens'],
        compact,
        ssm_dest,
        qsa_buf.positions,
        qsa_buf.slots,
        qsa_buf.visible_groups,
        graph_meta.block_size,
        builder.ratio,
        graph_meta.decode_query_len,
    )
    metadata = copy(attn_metadata)
    metadata.block_offsets = input_buffers['block_offsets']
    metadata.q_start_loc = input_buffers['q_start_loc']
    metadata.q_seqlens = input_buffers['q_seqlens']
    metadata.kv_seqlens = input_buffers['kv_seqlens']
    metadata.cu_seqlens_q = input_buffers['cu_seqlens_q']
    metadata.cu_seqlens_k = input_buffers['cu_seqlens_k']
    metadata.dcp_local_kv_seqlens = input_buffers['kv_seqlens']
    step_plan._attach_attention_metadata(metadata, (qsa_buf, ))
    return dict(
        past_key_values=past_key_values,
        attn_metadata=metadata,
        mrope_position_ids=mrope_position_ids,
        input_ids=input_buffers['input_ids'],
        position_ids=input_buffers['position_ids'],
    )
