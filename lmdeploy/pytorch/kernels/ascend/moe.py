# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch
import torch.distributed as dist

from lmdeploy.pytorch.kernels.ascend.types import MoECommType, hccl_window_bytes

# aclnnGroupedMatmulV5 requires the groupList tensor to have at most 1024
# entries. Models with more experts than this (e.g. meta-MoE with 2560
# experts) must split the grouped matmul into several sub-calls. The limit can
# be overridden via the DLINFER_MAX_GROUP_LIST_SIZE environment variable.
MAX_GROUP_LIST_SIZE = int(os.environ.get('DLINFER_MAX_GROUP_LIST_SIZE', '1024'))

# Prefill (non-capturing) MoE path for >1024 experts:
#   True  -> catch-all (identical scheme to graph capture)
#   False -> per-chunk row slicing (weight views, each row computed once)
_MOE_PREFILL_USE_CATCHALL = os.environ.get('DLINFER_MOE_PREFILL_CATCHALL', '0') == '1'


class ChunkedMoeWeightLayout:
    """Physical chunk layout for graph-mode chunked MoE weights."""

    def __init__(
        self,
        num_experts: int,
        chunk_size: int,
        packed: bool = False,
    ):
        self.num_experts = num_experts
        self.chunk_size = chunk_size
        self.packed = packed


def build_chunked_moe_storage_layout(num_experts: int):
    """Return packed storage size/layout for direct weight loading."""
    if num_experts <= MAX_GROUP_LIST_SIZE:
        return num_experts, None

    chunk_size = MAX_GROUP_LIST_SIZE - 2
    num_chunks = (num_experts + chunk_size - 1) // chunk_size
    storage_num_experts = num_experts + 2 * num_chunks
    return storage_num_experts, ChunkedMoeWeightLayout(
        num_experts=num_experts,
        chunk_size=chunk_size,
        packed=True,
    )


def chunked_moe_storage_expert_id(expert_id: int, chunked_moe_layout: ChunkedMoeWeightLayout):
    """Map logical expert id to its packed catch-all storage id."""
    return expert_id + 2 * (expert_id // chunked_moe_layout.chunk_size) + 1


def zero_chunked_moe_weight_padding(
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    chunked_moe_layout: ChunkedMoeWeightLayout,
):
    """Zero the leading/trailing catch-all experts in packed MoE weights."""
    start_expert = 0
    chunk_idx = 0
    while start_expert < chunked_moe_layout.num_experts:
        end_expert = min(
            start_expert + chunked_moe_layout.chunk_size,
            chunked_moe_layout.num_experts,
        )
        offset = start_expert + 2 * chunk_idx
        end_offset = offset + (end_expert - start_expert) + 1
        gate_up_weights[offset].zero_()
        gate_up_weights[end_offset].zero_()
        down_weights[offset].zero_()
        down_weights[end_offset].zero_()
        start_expert = end_expert
        chunk_idx += 1


# Bound DFC workspace even for all-to-one routing. The ordinary EP
# exchange handles larger inputs without changing the sequence layout.
_DFC_RECEIVE_BUDGET = 65536


def dfc_output_size(rows, topk, hidden_size, ep_size):
    """Bound both receive workspace and the HCCL window without a host sync."""
    # Every sender could route every token to one rank. A singleton may
    # need a duplicate, so account for both rows before selecting DFC.
    slots = max(rows, 2) * topk
    worst = slots * ep_size
    # Tiling reserves 10 MiB plus an INT8 dispatch and a BF16 combine.
    if worst > _DFC_RECEIVE_BUDGET or slots * hidden_size * 3 + (10 << 20) > hccl_window_bytes():
        return 0
    return max(512, worst) if rows else 0


def prepare_dfc_inputs(x, ids, weights, mask):
    """Duplicate a singleton on its own rank, including on graph replay."""
    if x.size(0) == 1:
        return tuple(t.expand(2, *t.shape[1:]).contiguous() for t in (x, ids, weights, mask))
    rows = torch.arange(x.size(0), device=x.device)
    duplicate = (rows == 1) & mask[0] & ~mask[1]
    source = rows.masked_fill(duplicate, 0)
    return x.index_select(0, source), ids.index_select(0, source), weights.index_select(0, source), mask | duplicate


def fused_moe_mc2_w8a8(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_weights: torch.Tensor,
    down_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_size: int,
    ep_rank: int,
    moe_group_name: str,
    x_active_mask: torch.Tensor,
    max_output_size: int = 512,
    swiglu_limit: float = 0.0,
):
    """Run the prebuilt Ascend W8A8 dispatch/MLP/combine operator."""
    expert_token_nums = hidden_states.new_zeros(gate_up_weights.size(0), dtype=torch.int32)
    # The operator accepts a list so that dynamic-EPLB can provide one tensor
    # per weight shard. GLM-5.2 uses one local shard per rank.
    empty_bias = torch.empty((0,), dtype=torch.float32)
    out = torch.empty_like(hidden_states)
    # Both schemas write out in place. Newer versions return nothing.
    torch.ops._C_ascend.dispatch_ffn_combine(
        x=hidden_states,
        weight1=[gate_up_weights],
        weight2=[down_weights],
        expert_idx=topk_ids.to(torch.int32),
        scale1=[gate_up_scales],
        scale2=[down_scales],
        bias1=[empty_bias],
        bias2=[empty_bias],
        probs=topk_weights.to(torch.float32),
        group=moe_group_name,
        max_output_size=int(max_output_size),
        swiglu_limit=float(swiglu_limit),
        world_size=int(ep_size),
        x_active_mask=x_active_mask,
        out=out,
        expert_token_nums=expert_token_nums,
    )
    return out


def _gmm_w8a8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return the (E, in, out) view of an expert weight for grouped matmul.

    ND weights are stored OI (E, out, in) and need a transpose; NZ weights (acl format 29, the dispatch_ffn_combine
    contract) are already IO. GLM-5.3's gate_up is square (2*2048 == hidden == 4096), so the layout must be read from
    the tensor format, not from the shape.
    """
    from .fused_moe import weights_in_fused_layout

    if weights_in_fused_layout(weight):
        return weight
    return weight.transpose(1, 2)


def _grouped_mlp(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    act_func=None,
):
    # up sample
    up_proj = torch.ops.npu.npu_grouped_matmul(
        [hidden_states],
        [gate_up_weights.transpose(1, 2)],
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=group_list_type,
    )[0]

    # activation
    gate_cache = torch.ops.npu.npu_swiglu(up_proj, -1) if act_func is None else act_func(up_proj)

    # down sample
    down_proj = torch.ops.npu.npu_grouped_matmul(
        [gate_cache],
        [down_weights.transpose(1, 2)],
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=group_list_type,
    )[0]
    return down_proj


def _grouped_mlp_w8a8(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_weights: torch.Tensor,
    down_scales: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    act_func=None,
    input_scale=None,
    model_dtype=None,
):
    """Public-op W8A8 MoE fallback: quant GMM1, SwiGLU, quant GMM2.

    This intentionally uses only public NPU operators.  The intermediate GMM1
    output is dequantized to the model dtype, then requantized per token after
    SwiGLU, matching vllm-ascend's non-fused fallback.
    """
    if input_scale is None:
        quantized, input_scale = torch.ops.npu.npu_dynamic_quant(hidden_states, dst_type=torch.int8)
        model_dtype = hidden_states.dtype
    else:
        quantized = hidden_states
    gate_up = torch.ops.npu.npu_grouped_matmul(
        [quantized],
        [_gmm_w8a8_weight(gate_up_weights)],
        scale=[gate_up_scales.squeeze(-1)],
        per_token_scale=[input_scale],
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=group_list_type,
        output_dtype=model_dtype,
    )[0]

    activated = torch.ops.npu.npu_swiglu(gate_up, -1) if act_func is None else act_func(gate_up)
    activated_quant, activated_scale = torch.ops.npu.npu_dynamic_quant(activated, dst_type=torch.int8)
    return torch.ops.npu.npu_grouped_matmul(
        [activated_quant],
        [_gmm_w8a8_weight(down_weights)],
        scale=[down_scales.squeeze(-1)],
        per_token_scale=[activated_scale],
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=group_list_type,
        output_dtype=model_dtype,
    )[0]


def apply_mlp_w8a8(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_weights: torch.Tensor,
    down_scales: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    act_func=None,
    input_scale=None,
    model_dtype=None,
):
    """Apply GLM-5.2 W8A8 experts through the non-fused public-op path."""
    if gate_up_weights.size(0) > MAX_GROUP_LIST_SIZE:
        raise RuntimeError(f"W8A8 fallback supports at most 1024 local experts; got {gate_up_weights.size(0)}")
    return _grouped_mlp_w8a8(
        hidden_states,
        gate_up_weights,
        gate_up_scales,
        down_weights,
        down_scales,
        group_list,
        group_list_type,
        act_func=act_func,
        input_scale=input_scale,
        model_dtype=model_dtype,
    )


def _apply_mlp_chunked_eager(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    token_counts: torch.Tensor,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    act_func=None,
):
    """Eager / prefill path for >1024 experts.

    The expanded hidden_states rows are ordered by expert, so each chunk of
    experts owns a contiguous block of rows whose boundaries come from the
    cumulative token counts. This slices both weights and rows per chunk, which
    is the cheapest option but needs host-side row offsets (``.tolist()``) and
    is therefore only valid outside NPU graph capture.

    With packed layouts, the same single weight tensor is used and the two
    catch-all padding rows around each chunk are skipped.
    """
    num_experts = chunked_moe_layout.num_experts if chunked_moe_layout is not None else gate_up_weights.size(0)
    row_ends = torch.cumsum(token_counts, dim=0).tolist()

    outputs = []
    start_expert = 0
    start_row = 0
    chunk_idx = 0
    while start_expert < num_experts:
        if chunked_moe_layout is not None and chunked_moe_layout.packed:
            end_expert = min(start_expert + chunked_moe_layout.chunk_size, num_experts)
            storage_offset = start_expert + 2 * chunk_idx + 1
            real_len = end_expert - start_expert
            gate_up = gate_up_weights[storage_offset : storage_offset + real_len]
            down = down_weights[storage_offset : storage_offset + real_len]
        else:
            end_expert = min(start_expert + MAX_GROUP_LIST_SIZE, num_experts)
            gate_up = gate_up_weights[start_expert:end_expert]
            down = down_weights[start_expert:end_expert]
        end_row = row_ends[end_expert - 1]
        outputs.append(
            _grouped_mlp(
                hidden_states[start_row:end_row],
                gate_up,
                down,
                token_counts[start_expert:end_expert],
                1,
                act_func=act_func,
            )
        )
        start_expert = end_expert
        start_row = end_row
        chunk_idx += 1
    return torch.cat(outputs, dim=0)


def _apply_mlp_chunked_capturable(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    token_counts: torch.Tensor,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    act_func=None,
):
    """NPU-graph-capturable path for >1024 experts.

    Host-side row slicing (``.tolist()``/``.cpu()``/``.item()``) triggers a
    synchronizing device->host copy, which is illegal during graph capture.
    Instead each chunk of experts is run over the *full* row set, with the
    chunk's real experts flanked by two zero-weight "catch-all" groups covering
    the rows of all other experts. Because ``swiglu(0) == 0`` and ``0 @ w == 0``
    those out-of-chunk rows produce exactly zero, so a given row is non-zero in
    exactly one chunk and the chunk outputs can simply be summed. Only static
    expert boundaries and device-side reductions are used, so no host sync
    happens and every tensor keeps a fixed shape across replays.

    Packed layouts use static weight slices. Direct calls without a packed
    layout still assemble grouped weights with ``torch.cat`` per chunk.
    """
    num_experts = gate_up_weights.size(0)
    if chunked_moe_layout is not None:
        num_experts = chunked_moe_layout.num_experts
    chunk_size = MAX_GROUP_LIST_SIZE - 2

    use_chunked_layout = (
        chunked_moe_layout is not None
        and chunked_moe_layout.num_experts == num_experts
        and chunked_moe_layout.chunk_size == chunk_size
        and chunked_moe_layout.packed
    )
    if not use_chunked_layout:
        zeros_up = gate_up_weights.new_zeros((1,) + tuple(gate_up_weights.shape[1:]))
        zeros_down = down_weights.new_zeros((1,) + tuple(down_weights.shape[1:]))

    output = None
    start_expert = 0
    chunk_idx = 0
    while start_expert < num_experts:
        end_expert = min(start_expert + chunk_size, num_experts)
        leading = token_counts[:start_expert].sum().reshape(1)
        trailing = token_counts[end_expert:].sum().reshape(1)
        group_list = torch.cat([leading, token_counts[start_expert:end_expert], trailing])
        if use_chunked_layout and chunked_moe_layout.packed:
            offset = start_expert + 2 * chunk_idx
            chunk_len = end_expert - start_expert + 2
            gate_up = gate_up_weights[offset : offset + chunk_len]
            down = down_weights[offset : offset + chunk_len]
        else:
            gate_up = torch.cat([zeros_up, gate_up_weights[start_expert:end_expert], zeros_up], dim=0)
            down = torch.cat([zeros_down, down_weights[start_expert:end_expert], zeros_down], dim=0)
        chunk_out = _grouped_mlp(hidden_states, gate_up, down, group_list, 1, act_func=act_func)
        output = chunk_out if output is None else output + chunk_out
        start_expert = end_expert
        chunk_idx += 1
    return output


def apply_mlp(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    act_func=None,
):
    num_experts = chunked_moe_layout.num_experts if chunked_moe_layout is not None else gate_up_weights.size(0)
    if num_experts <= MAX_GROUP_LIST_SIZE:
        return _grouped_mlp(hidden_states, gate_up_weights, down_weights, group_list, group_list_type, act_func)

    # More experts than aclnnGroupedMatmulV5 supports: split into chunks of at
    # most MAX_GROUP_LIST_SIZE groups. Work in per-expert token counts
    # (group_list_type=1) regardless of the incoming layout.
    if group_list_type == 0:
        # group_list is a cumulative sum -> recover per-expert counts
        token_counts = group_list.clone()
        token_counts[1:] = group_list[1:] - group_list[:-1]
    else:
        token_counts = group_list

    # Graph capture cannot tolerate the host sync of the eager row-slicing path,
    # so capture always uses the catch-all path. Prefill keeps the cheaper eager
    # row-slicing path and can read real expert slices from packed weights.
    from lmdeploy.pytorch.backends.ascend.graph_runner import (
        AscendGraphRunner,
    )

    if AscendGraphRunner.capturing or _MOE_PREFILL_USE_CATCHALL:
        return _apply_mlp_chunked_capturable(
            hidden_states,
            gate_up_weights,
            down_weights,
            token_counts,
            chunked_moe_layout,
            act_func=act_func,
        )
    return _apply_mlp_chunked_eager(
        hidden_states, gate_up_weights, down_weights, token_counts, chunked_moe_layout, act_func=act_func
    )


def moe_prepare(
    hidden_states: torch.Tensor,
    x_active_mask: torch.Tensor,
    pad_size: int,
    tp_size: int,
    ep_size: int,
    tp_rank: int,
    moe_comm_type: MoECommType,
    topk_ids: torch.Tensor = None,
    topk_weights: torch.Tensor = None,
):
    if ep_size <= 1:
        return hidden_states, None, None, None, topk_ids, topk_weights
    mc2_like = moe_comm_type.uses_active_mask
    num_tokens = hidden_states.size(0)
    # When tp_size > 1, topk_ids may need TP-splitting. Models using
    # moe_gating_topk_softmax already split there; detect by comparing
    # with the original (pre-pad) token count.
    need_topk_pad = topk_ids is not None and topk_ids.shape[0] == num_tokens
    need_topk_split = need_topk_pad and tp_size > 1
    # pad hidden_states (and topk tensors if needed)
    if pad_size > 0:
        if mc2_like:
            x_active_mask = torch.nn.functional.pad(x_active_mask, (0, pad_size), value=False)
        hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
        if need_topk_pad:
            topk_ids = torch.nn.functional.pad(topk_ids, (0, 0, 0, pad_size))
            topk_weights = torch.nn.functional.pad(topk_weights, (0, 0, 0, pad_size))
    # split hidden_states, x_active_mask, and topk tensors if tp_size > 1
    paded_num_tokens = hidden_states.size(0)
    if tp_size > 1:
        split_hidden_states = torch.tensor_split(hidden_states, tp_size, dim=0)
        hidden_states = split_hidden_states[tp_rank]
        if mc2_like:
            split_x_active_mask = torch.tensor_split(x_active_mask, tp_size, dim=0)
            x_active_mask = split_x_active_mask[tp_rank]
        if need_topk_split:
            topk_ids = torch.tensor_split(topk_ids, tp_size, dim=0)[tp_rank]
            topk_weights = torch.tensor_split(topk_weights, tp_size, dim=0)[tp_rank]
    return (
        hidden_states,
        num_tokens,
        paded_num_tokens,
        x_active_mask,
        topk_ids,
        topk_weights,
    )


def moe_finalize(
    moe_output: torch.Tensor,
    num_tokens: int,
    paded_num_tokens: int,
    ep_size: int,
    tp_size: int,
    tp_group: dist.ProcessGroup,
):
    if ep_size > 1:
        if tp_size > 1:
            output_shape = list(moe_output.shape)
            output_shape[0] = paded_num_tokens
            gathered_output = torch.empty(output_shape, dtype=moe_output.dtype, device=moe_output.device)
            split_hidden_states = torch.tensor_split(gathered_output, tp_size, dim=0)
            dist.all_gather(list(split_hidden_states), moe_output, tp_group)
            moe_output = gathered_output
        if moe_output.size(0) > num_tokens:
            moe_output = moe_output[:num_tokens, :].contiguous()
    return moe_output


def fused_moe_naive(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    renormalize: bool,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    gate_up_scales: torch.Tensor = None,
    down_scales: torch.Tensor = None,
    act_func=None,
):
    num_experts = chunked_moe_layout.num_experts if chunked_moe_layout is not None else gate_up_weights.size(0)
    active_num = hidden_states.size(0) * topk
    # do renormalize
    if renormalize:
        topk_weights.div_(topk_weights.sum(dim=-1, keepdim=True))
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    # distribute dispatch
    expanded_hidden_states, expanded_row_idx, expert_tokens, pertoken_scale = torch.ops.npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        active_num=active_num,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=-1,
    )

    # MLP
    group_list_type = 1
    expert_tokens = expert_tokens.to(torch.int64)
    if gate_up_scales is None:
        mlp_output = apply_mlp(
            expanded_hidden_states,
            gate_up_weights,
            down_weights,
            expert_tokens,
            group_list_type,
            chunked_moe_layout,
            act_func=act_func,
        )
    else:
        mlp_output = apply_mlp_w8a8(
            expanded_hidden_states,
            gate_up_weights,
            gate_up_scales,
            down_weights,
            down_scales,
            expert_tokens,
            group_list_type,
            act_func=act_func,
        )

    # distribute combine
    moe_output = torch.ops.npu.npu_moe_token_unpermute(
        permuted_tokens=mlp_output,
        sorted_indices=expanded_row_idx,
        probs=topk_weights,
    )
    return moe_output


def fused_moe_mc2(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool,
    ep_size: int,
    ep_rank: int,
    moe_group_name: str,
    x_active_mask: torch.Tensor,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    gate_up_scales: torch.Tensor = None,
    down_scales: torch.Tensor = None,
    act_func=None,
):
    # do renormalize
    if renormalize:
        topk_weights.div_(topk_weights.sum(dim=-1, keepdim=True))
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    # distribute dispatch
    num_local_experts = chunked_moe_layout.num_experts if chunked_moe_layout is not None else gate_up_weights.size(0)
    quant_mode = 0
    moe_expert_num = num_local_experts * ep_size
    kwargs_mc2 = {
        'x': hidden_states,
        'expert_ids': topk_ids,
        'expert_shard_type': 0,
        'shared_expert_rank_num': 0,
        'moe_expert_num': moe_expert_num,
        'global_bs': 0,
        'expert_token_nums_type': 0,
    }
    stage1_kwargs = {
        'scales': None,
        'quant_mode': quant_mode,
        'group_ep': moe_group_name,
        'ep_world_size': ep_size,
        'ep_rank_id': ep_rank,
    }
    stage1_kwargs.update(
        {
            'group_tp': moe_group_name,
            'tp_world_size': 1,
            'tp_rank_id': 0,
        }
    )
    stage1_kwargs.update(
        {
            'x_active_mask': x_active_mask,
        }
    )
    kwargs_mc2.update(stage1_kwargs)
    distributed_moe_init_outputs = torch.ops.npu.npu_moe_distribute_dispatch_v2(**kwargs_mc2)
    (
        expanded_hidden_states,
        dynamic_scale,
        assist_info_for_combine,
        expert_tokens,
        ep_recv_counts,
        tp_recv_counts,
        expand_scales,
    ) = distributed_moe_init_outputs[0:7]

    # MLP
    group_list_type = 0
    if gate_up_scales is None:
        mlp_output = apply_mlp(
            expanded_hidden_states,
            gate_up_weights,
            down_weights,
            expert_tokens,
            group_list_type,
            chunked_moe_layout,
            act_func=act_func,
        )
    else:
        mlp_output = apply_mlp_w8a8(
            expanded_hidden_states,
            gate_up_weights,
            gate_up_scales,
            down_weights,
            down_scales,
            expert_tokens,
            group_list_type,
            act_func=act_func,
        )

    # distribute combine
    kwargs_mc2 = {
        'expand_x': mlp_output,
        'expert_ids': topk_ids,
        'expert_scales': topk_weights.to(torch.float32),
        'expert_shard_type': 0,
        'shared_expert_rank_num': 0,
        'moe_expert_num': moe_expert_num,
        'global_bs': 0,
    }
    stage3_kwargs = {
        'ep_send_counts': ep_recv_counts,
        'group_ep': moe_group_name,
        'ep_world_size': ep_size,
        'ep_rank_id': ep_rank,
        'expand_scales': expand_scales,
        'assist_info_for_combine': assist_info_for_combine,
    }
    stage3_kwargs.update(
        {
            'tp_send_counts': tp_recv_counts,
            'group_tp': moe_group_name,
            'tp_world_size': 1,
            'tp_rank_id': 0,
        }
    )
    stage3_kwargs.update(
        {
            'x_active_mask': x_active_mask,
        }
    )
    kwargs_mc2.update(stage3_kwargs)
    moe_output = torch.ops.npu.npu_moe_distribute_combine_v2(**kwargs_mc2)
    # Combine may leave inactive output rows unwritten. Keep NaNs out of
    # subsequent SP residuals and graph buckets, including empty senders.
    if x_active_mask is not None:
        moe_output.masked_fill_(~x_active_mask[:, None], 0)
    return moe_output


def _pack_quantized_rows(tokens, scales):
    # Carry each row's FP32 scale through the exact same exchange and permutation.
    scale_bytes = scales.float().contiguous().view(torch.int8).view(tokens.size(0), 4)
    return torch.cat((tokens, scale_bytes), dim=1)


def _unpack_quantized_rows(packed):
    tokens = packed[:, :-4].contiguous()
    scales = packed[:, -4:].contiguous().view(torch.float32).flatten()
    return tokens, scales


def fused_moe_all2all(
    hidden_states: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool,
    ep_size: int,
    ep_rank: int,
    ep_group: dist.ProcessGroup,
    expert_ids_per_ep_rank: torch.Tensor,
    chunked_moe_layout: ChunkedMoeWeightLayout = None,
    gate_up_scales: torch.Tensor = None,
    down_scales: torch.Tensor = None,
    act_func=None,
    valid_rows: int | None = None,
    prequant: bool = False,
):
    num_local_experts = chunked_moe_layout.num_experts if chunked_moe_layout is not None else gate_up_weights.size(0)
    num_experts = num_local_experts * ep_size

    setting = os.getenv('LMDEPLOY_ASCEND_A2A_PREQUANT')
    prequant = gate_up_scales is not None and (prequant if setting is None else setting == '1')

    def dispatch(hidden_states, topk_ids):
        # dispatch pre-process
        num_local_tokens_per_expert = torch.histc(topk_ids, bins=num_experts, min=0, max=num_experts)
        num_out_tokens = topk_ids.numel()
        hidden_shape_before_permute = hidden_states.shape

        num_global_tokens_per_expert = torch.empty(
            (ep_size, num_experts),
            dtype=num_local_tokens_per_expert.dtype,
            device=hidden_states.device,
        )
        torch.distributed.all_gather_into_tensor(
            num_global_tokens_per_expert.view(-1), num_local_tokens_per_expert, ep_group
        )

        local_splits_tensor = num_local_tokens_per_expert.view(ep_size, num_local_experts).sum(dim=1)
        num_global_tokens_per_local_expert = num_global_tokens_per_expert[
            :, num_local_experts * ep_rank : num_local_experts * (ep_rank + 1)
        ]
        global_splits_tensor = num_global_tokens_per_local_expert.sum(dim=-1)

        # Quantize each input once, before top-k expands it into several
        # routes. The INT8 payload and its FP32 scale share both permutations.
        payload = hidden_states
        if prequant:
            if num_out_tokens:
                tokens, scale = torch.ops.npu.npu_dynamic_quant(hidden_states, dst_type=torch.int8)
                payload = _pack_quantized_rows(tokens, scale)
            else:
                payload = hidden_states.new_empty((0, hidden_states.size(1) + 4), dtype=torch.int8)
        reversed_local_input_permutation_mapping = None
        if num_out_tokens:
            payload, reversed_local_input_permutation_mapping = torch.ops.npu.npu_moe_token_permute(
                tokens=payload, indices=topk_ids, num_out_tokens=num_out_tokens)

        combined_splits = torch.cat([local_splits_tensor, global_splits_tensor]).tolist()
        input_splits = combined_splits[:ep_size]
        output_splits = combined_splits[ep_size:]
        num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=0)
        # dispatch
        global_input_tokens = payload.new_empty(
            size=[sum(output_splits)] + list(payload.size()[1:]),
            dtype=payload.dtype,
            device=torch.npu.current_device(),
        )
        permute1_ep_all_to_all_handle = torch.distributed.all_to_all_single(
            global_input_tokens,
            payload,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=ep_group,
            async_op=True,
        )
        permute1_ep_all_to_all_handle.wait()
        del payload

        # Empty ranks still participate in both collectives. A single local
        # expert already receives its rows in the required order.
        reversed_global_input_permutation_mapping = None
        if global_input_tokens.size(0) and num_local_experts > 1:
            expert_indices = torch.repeat_interleave(
                expert_ids_per_ep_rank, num_global_tokens_per_local_expert.ravel(),
                output_size=global_input_tokens.size(0)
            )
            global_input_tokens, reversed_global_input_permutation_mapping = torch.ops.npu.npu_moe_token_permute(
                global_input_tokens, expert_indices
            )
        dynamic_scale = None
        if prequant:
            global_input_tokens, dynamic_scale = _unpack_quantized_rows(global_input_tokens)

        context_metadata = {
            'hidden_shape_before_permute': hidden_shape_before_permute,
            'input_splits': input_splits,
            'output_splits': output_splits,
            'reversed_local_input_permutation_mapping': reversed_local_input_permutation_mapping,
            'reversed_global_input_permutation_mapping': reversed_global_input_permutation_mapping,
        }

        return {
            'hidden_states': global_input_tokens,
            'dynamic_scale': dynamic_scale,
            'group_list': num_tokens_per_local_expert,
            'group_list_type': 1,
            'context_metadata': context_metadata,
        }

    def combine(
        hidden_states,
        gate_up_weights,
        topk_weights,
        hidden_shape_before_permute,
        input_splits,
        output_splits,
        reversed_local_input_permutation_mapping,
        reversed_global_input_permutation_mapping,
    ):
        if reversed_global_input_permutation_mapping is not None:
            hidden_states = torch.ops.npu.npu_moe_token_unpermute(
                hidden_states, reversed_global_input_permutation_mapping
            )
        global_output_tokens = hidden_states.new_empty(
            size=[sum(input_splits)] + list(hidden_states.size()[1:]),
            dtype=hidden_states.dtype,
            device=torch.npu.current_device(),
        )
        unpermute1_ep_all_to_all_handle = torch.distributed.all_to_all_single(
            global_output_tokens,
            hidden_states,
            output_split_sizes=input_splits,
            input_split_sizes=output_splits,
            group=ep_group,
            async_op=True,
        )
        unpermute1_ep_all_to_all_handle.wait()
        del hidden_states

        if reversed_local_input_permutation_mapping is None:
            return global_output_tokens.view(hidden_shape_before_permute)
        output = torch.ops.npu.npu_moe_token_unpermute(
            permuted_tokens=global_output_tokens,
            sorted_indices=reversed_local_input_permutation_mapping.to(torch.int32),
            probs=topk_weights,
            restore_shape=hidden_shape_before_permute,
        )
        output = output.view(hidden_shape_before_permute)
        return output

    def fused_moe_all2all_forward(
        hidden_states: torch.Tensor,
        gate_up_weights: torch.Tensor,
        down_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        # do renormalize
        if renormalize:
            topk_weights.div_(topk_weights.sum(dim=-1, keepdim=True))
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()

        # distribute dispatch
        dispatched_outputs = dispatch(hidden_states, topk_ids)

        # MLP
        group_list = dispatched_outputs['group_list'].to(torch.int64)
        if dispatched_outputs['hidden_states'].size(0) == 0:
            # All ranks must combine in the model dtype even after INT8 dispatch.
            mlp_output = hidden_states.new_empty((0, hidden_states.size(1)))
        elif gate_up_scales is None:
            mlp_output = apply_mlp(
                dispatched_outputs['hidden_states'],
                gate_up_weights,
                down_weights,
                group_list,
                dispatched_outputs['group_list_type'],
                chunked_moe_layout,
                act_func=act_func,
            )
        else:
            mlp_output = apply_mlp_w8a8(
                dispatched_outputs['hidden_states'],
                gate_up_weights,
                gate_up_scales,
                down_weights,
                down_scales,
                group_list,
                dispatched_outputs['group_list_type'],
                input_scale=dispatched_outputs['dynamic_scale'],
                model_dtype=hidden_states.dtype,
                act_func=act_func,
            )

        # distribute combine
        context_metadata = dispatched_outputs['context_metadata']
        combined_output = combine(
            mlp_output,
            gate_up_weights,
            topk_weights,
            context_metadata['hidden_shape_before_permute'],
            context_metadata['input_splits'],
            context_metadata['output_splits'],
            context_metadata['reversed_local_input_permutation_mapping'],
            context_metadata['reversed_global_input_permutation_mapping'],
        )
        return combined_output

    # A2A supports variable and empty sends. Drop local alignment and
    # DP padding before routing, then restore the TP layout for the caller.
    rows = hidden_states.size(0)
    if valid_rows is None or valid_rows == rows:
        return fused_moe_all2all_forward(hidden_states, gate_up_weights, down_weights, topk_ids, topk_weights)
    out = fused_moe_all2all_forward(hidden_states[:valid_rows], gate_up_weights, down_weights,
                                   topk_ids[:valid_rows], topk_weights[:valid_rows])
    return torch.nn.functional.pad(out, (0, 0, 0, rows - valid_rows))
