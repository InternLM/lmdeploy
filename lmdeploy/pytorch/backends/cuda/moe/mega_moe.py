# Copyright (c) OpenMMLab. All rights reserved.
"""DeepGEMM SM90 MegaMoE for block-FP8 and packed-FP4 experts."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import torch
import triton
import triton.language as tl

from lmdeploy.messages import validate_sm90_mega_moe_topology
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
from lmdeploy.pytorch.kernels.cuda.moe.ep_fp8 import project_gate_up
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

from .ep_utils import gather_outputs_by_attn_tp, split_inputs_by_attn_tp

if TYPE_CHECKING:
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8

logger = get_logger('lmdeploy')
ExpertWeights = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


# The pinned SM90 provider aligns capacity to 1920 tokens and reserves at
# most 2**15 shared-L2 signal blocks of 8 tokens each (layout/mega_moe.cuh).
_MAX_WORKSPACE_TOKENS = ((1 << 15) * 8 // 1920) * 1920


@triton.jit(do_not_specialize=['rows'])
def _stage_mega_moe(hidden, ids, weights, x, x_sf, route_ids, route_weights, valid_tokens, shared_x, shared_sf,
                    rows, H: tl.constexpr, K: tl.constexpr, HIDDEN_ROW: tl.constexpr,
                    SF_ROW: tl.constexpr, SF_COL: tl.constexpr, IDS_ROW: tl.constexpr, WEIGHTS_ROW: tl.constexpr,
                    HAS_VALID_COUNT: tl.constexpr, DUMMY: tl.constexpr, ROUTED_SCALE: tl.constexpr,
                    SHARED_BLOCK_M: tl.constexpr, SHARED_SF_COL: tl.constexpr):
    row = tl.program_id(0)
    has_row = row < rows
    # The graph's live device scalar supersedes the captured dummy flag.
    valid = has_row & (not DUMMY)
    if HAS_VALID_COUNT:
        valid = has_row & (row < tl.load(valid_tokens))
    columns = tl.arange(0, H)
    values = tl.load(hidden + row * HIDDEN_ROW + columns, mask=valid, other=0).to(tl.float32)
    grouped = tl.reshape(values, (H // 128, 128))
    scales = tl.maximum(tl.max(tl.abs(grouped), 1) / 448.0, 1.e-4 / 448.)
    scaled = grouped / scales[:, None]
    quantized = tl.reshape(tl.clamp(scaled, -448.0, 448.0), (H,))
    tl.store(x + row * H + columns, quantized, mask=has_row)
    tl.store(x_sf + row * SF_ROW + tl.arange(0, H // 128) * SF_COL, scales, mask=has_row)
    # DeepGEMM lays each shared-expert block of token scales out in a
    # 128-row TMA tile, with the M lanes permuted within the tile.
    m = row % SHARED_BLOCK_M
    sf_row = row // SHARED_BLOCK_M * 128 + (m % 32) * 4 + m // 32
    tl.store(shared_x + row * H + columns, quantized, mask=has_row | (rows == 0))
    tl.store(shared_sf + sf_row + tl.arange(0, H // 128) * SHARED_SF_COL, scales, mask=has_row | (rows == 0))

    slots = tl.arange(0, K)
    expert_ids = tl.load(ids + row * IDS_ROW + slots, mask=valid, other=-1)
    topk_weights = tl.load(weights + row * WEIGHTS_ROW + slots, mask=expert_ids >= 0, other=0)
    tl.store(route_ids + row * K + slots, expert_ids)
    tl.store(route_weights + row * K + slots, topk_weights * ROUTED_SCALE)


class Sm90MegaMoE:
    """DeepGEMM runner shared by the target model's routed layers."""

    def __init__(self, capacity, group, config, *, adaptive_block_m=False):
        import deep_gemm_mega as provider

        self.capacity = capacity
        self.group = group
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.output_scale = config.routed_scaling_factor
        self.swiglu_limit = config.swiglu_limit
        self.prefill_runner: Sm90MegaMoE | None = None
        self.adaptive_block_m = adaptive_block_m
        self._gemm_gate_up = provider.sm90_fp8_grouped_gate_up
        self._interleaved_act = partial(silu_and_mul, swiglu_limit=self.swiglu_limit, precise_mul=True,
                                        gate_up_interleave=8)
        self._launch = provider.fp8_fp4_mega_moe
        self._transform_sf = provider.transform_fp8_block_sf_for_sm90_mega_moe
        self._transform_weights = provider.transform_weights_for_mega_moe
        self._get_block_m = provider.get_block_m_for_mega_moe
        self._shared_block_ms: dict[int, int] = {}
        self._allocate_workspace = partial(
            provider.get_symm_buffer_for_mega_moe, group, self.num_experts, capacity, self.top_k, self.hidden_size,
            self.intermediate_size, num_shared_experts=config.n_shared_experts, mma_type='fp8xfp8')
        self.workspace = self._allocate_workspace()
        self.shared_block_m = self._shared_block_m(capacity)

    def release_workspaces(self):
        """Unmap both workspaces after all EP peers drain their CUDA work."""
        # The agent has already drained local work and reset its graphs.
        torch.distributed.barrier(group=self.group)
        for runner in (self, self.prefill_runner):
            if runner is not None and runner.workspace is not None:
                runner.workspace.destroy()
                # The provider's destroy() leaves tensor views on the workspace.
                runner.workspace = None

    def restore_workspaces(self):
        """Recreate missing symmetric buffers in decode-then-prefill order."""
        for runner in (self, self.prefill_runner):
            if runner is not None and runner.workspace is None:
                runner.workspace = runner._allocate_workspace()

    def configure_experts(self, experts: FusedMoEBlockedF8):
        """DeepEP normal and MegaMoE consume the same interleaved FC1
        weights."""
        experts.gate_up.gate_up_interleave = 8
        experts.impl.prefill_gate_up_projection = self._prefill_interleaved

    def _prefill_interleaved(self, input_fp8, weight_fp8, m_indices):
        """Run the DeepEP fallback projection on interleaved gate/up
        weights."""
        return project_gate_up(input_fp8, weight_fp8, m_indices, self._interleaved_act, gemm=self._gemm_gate_up)

    def prepare_weights(self, experts: FusedMoEBlockedF8, previous: ExpertWeights | None) -> ExpertWeights:
        """Pack local expert scales, reusing their buffers on weight reload."""
        from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8

        if not isinstance(experts, FusedMoEBlockedF8) or experts.gate_up.weight.dtype != torch.float8_e4m3fn:
            raise ValueError('SM90 MegaMoE requires E4M3 block-FP8 expert weights.')
        rank = self.group.rank()
        local = self.num_experts // self.group.size()
        if experts.expert_list != list(range(rank * local, (rank + 1) * local)):
            raise ValueError('SM90 MegaMoE requires consecutive experts on each EP rank.')

        gate_up = experts.gate_up.weight
        gate_up_sf = experts.gate_up.weight_scale_inv
        down = experts.down.weight
        down_sf = experts.down.weight_scale_inv
        if not gate_up.is_contiguous() or not gate_up_sf.is_contiguous():
            raise ValueError('SM90 MegaMoE packing requires contiguous checkpoint FC1 weights and scales.')
        packed_sf = self._transform_sf(gate_up, gate_up_sf, is_l1=True)
        down_sf = self._transform_sf(down, down_sf, is_l1=False)
        if previous is not None:
            previous[0][1].copy_(packed_sf)
            if previous[1][1].data_ptr() != down_sf.data_ptr():
                previous[1][1].copy_(down_sf)
            return (gate_up, previous[0][1]), (down, previous[1][1])
        return (gate_up, packed_sf), (down, down_sf)

    def for_step(self, context):
        """Select from the global unpadded counts, before any local phase
        dispatch."""
        if context.global_is_decoding():
            return self
        counts = context.dp_meta.dp_token_counts if context.dp_meta is not None else None
        if not counts:
            return None
        max_rows = max(counts)
        # The allocated workspace was charged before memory calibration. Honor
        # the final synchronized budget even for a larger indivisible MM span.
        if max_rows > context.cache_config.max_prefill_token_num:
            return None
        if max_rows <= self.capacity:
            return self
        if self.prefill_runner is not None and max_rows <= self.prefill_runner.capacity:
            return self.prefill_runner
        return None

    def stage_inputs(self, hidden, topk_weights, topk_ids, shared_block_m):
        """Quantize input rows and mask padding before expert dispatch."""
        manager = get_step_ctx_manager()
        ctx = manager.current_context() if manager is not None else None
        ws = self.workspace
        rows = hidden.shape[0]
        valid_count = None if ctx is None else ctx.moe_valid_token_count
        is_dummy = False if ctx is None else ctx.is_dummy
        _stage_mega_moe[(max(1, rows),)](
            hidden, topk_ids, topk_weights, ws.x.view(torch.float8_e4m3fn), ws.x_sf, ws.topk_idx, ws.topk_weights,
            valid_count, ws.shared_l1_acts, ws.shared_l1_acts_sf, rows, self.hidden_size, self.top_k,
            hidden.stride(0), *ws.x_sf.stride(), topk_ids.stride(0), topk_weights.stride(0),
            valid_count is not None, is_dummy, self.output_scale,
            shared_block_m, ws.shared_l1_acts_sf.stride(1), num_warps=8)

    def _shared_block_m(self, token_hint):
        """Cache the provider tile height for each group-wide token hint."""
        block_m = self._shared_block_ms.get(token_hint)
        if block_m is None:
            block_m = self._get_block_m(self.group.size(), self.num_experts, self.workspace.num_max_tokens_per_rank,
                                        token_hint, self.top_k, 'fp8xfp8')
            self._shared_block_ms[token_hint] = block_m
        return block_m

    def _token_hint(self):
        """Use the mean EP row count for adaptive prefill tiling."""
        if self.adaptive_block_m:
            ctx = get_step_ctx_manager().current_context()
            if ctx.dp_meta is not None and ctx.dp_meta.dp_token_counts:
                counts = ctx.dp_meta.dp_token_counts
                attn_tp = get_dist_manager().current_context().dist_config.attn_tp
                # DP metadata describes the rows before the attention-TP split.
                # Tiny inputs remain replicated, matching split_inputs_by_attn_tp.
                total = sum(n * attn_tp if n < attn_tp else n for n in counts)
                return triton.cdiv(total, len(counts) * attn_tp)
        return self.capacity

    def prepare_shared_weights(self, shared_expert, previous=None):
        """Pack shared-expert weights and update existing buffers in place."""
        gate_up, down = shared_expert.gate_up_proj, shared_expert.down_proj
        packed = self._transform_weights((gate_up.weight, gate_up.weight_scale_inv),
                                         (down.weight, down.weight_scale_inv), arch_major=9)
        if previous is None:
            return packed
        for new_pair, old_pair in zip(packed, previous):
            for new, old in zip(new_pair, old_pair):
                if old.data_ptr() != new.data_ptr():
                    old.copy_(new)
        return previous

    def __call__(self, hidden, topk_weights, topk_ids, weights, shared_weights, *,
                 piecewise_out: torch.Tensor | None = None):
        if shared_weights is None:
            raise ValueError('DeepGEMM shared-expert fusion requires packed shared weights.')
        # Attention TP peers own the same input rows. Match the ordinary EP
        # path: mask in the original token coordinates, partition rows, and
        # restore the complete output on each peer without summing it again.
        hidden, topk_weights, topk_ids, split_size = split_inputs_by_attn_tp(
            hidden, topk_weights, topk_ids, mask_padding=True)
        rows = hidden.shape[0]
        if rows > self.capacity:
            raise ValueError(f'MegaMoE got {rows} rows with capacity {self.capacity}.')
        # Only unsplit, exact-size replay can use the bridge as the kernel output.
        # The graph runner excludes aliased and dynamically rebound inputs.
        if (piecewise_out is not None and split_size is None and rows > 0
                and piecewise_out.shape == (rows, self.hidden_size) and piecewise_out.is_contiguous()
                and piecewise_out.dtype == hidden.dtype and piecewise_out.device == hidden.device):
            result = piecewise_out
        else:
            result = hidden.new_empty((max(1, rows), self.hidden_size))
        token_hint = self._token_hint()
        shared_block_m = self._shared_block_m(token_hint) if self.adaptive_block_m else self.shared_block_m
        self.stage_inputs(hidden, topk_weights, topk_ids, shared_block_m)
        # Choose the same BLOCK_M on every rank, including when a rank has no live rows.
        shared_l1, shared_l2 = shared_weights
        self._launch(result, *weights, self.workspace, activation_clamp=self.swiglu_limit,
                     shared_l1_weights=shared_l1, shared_l2_weights=shared_l2, num_tokens_for_block_m=token_hint)
        output = result if rows else result[:0]
        return gather_outputs_by_attn_tp(output, split_size)


def build_sm90_mega_moe(config, dtype: torch.dtype, device: torch.device, build_ctx: BuildModelContext,
                        *, layout: Literal['block_fp8', 'packed_fp4'] = 'block_fp8'):
    """Select the runner by expert storage and shared-expert contract."""
    dist_ctx = get_dist_manager().current_context()
    dist_config = dist_ctx.dist_config
    if layout == 'block_fp8':
        device_type = torch.device(device).type if device is not None else None
        validate_sm90_mega_moe_topology(dist_config.dp, dist_config.ep, dist_config.tp, device_type,
                                        moe_tp_size=dist_config.moe_tp)
    if dtype != torch.bfloat16 or device is None or torch.device(device).type != 'cuda' or (
            torch.cuda.get_device_capability(device) != (9, 0)):
        raise ValueError('SM90 MegaMoE requires BF16 activations on a CUDA SM90 GPU.')
    if layout == 'packed_fp4':
        from .mega_moe_fp4 import Sm90FP4MegaMoE

        if getattr(config, 'expert_dtype', None) != 'fp4':
            raise ValueError('Packed FP4 MegaMoE requires FP4 experts with a separate shared expert.')
        return Sm90FP4MegaMoE(build_ctx, dist_ctx.ep_gpu_group, dist_config)
    if layout != 'block_fp8':
        raise ValueError(f'Unsupported MegaMoE expert layout: {layout}.')
    quant = build_ctx.quant_config
    if quant.quant_method != 'fp8' or tuple(quant.weight_block_size or ()) != (128, 128) or quant.scale_fmt is not None:
        raise ValueError('SM90 MegaMoE requires 128x128 block-FP8 weights with FP32 scales.')
    expert_shape = (config.hidden_size, config.moe_intermediate_size,
                    config.n_routed_experts, config.num_experts_per_tok)
    if expert_shape != (4096, 2048, 288, 8):
        raise ValueError(f'Unsupported block-FP8 expert shape for SM90 MegaMoE: {expert_shape}.')
    if config.n_shared_experts != 1:
        raise ValueError('Block-FP8 SM90 MegaMoE requires one fused shared expert.')
    group = dist_ctx.ep_gpu_group
    decode_capacity = build_ctx.deep_ep_max_tokens_per_rank
    if decode_capacity > _MAX_WORKSPACE_TOKENS:
        raise ValueError(f'SM90 MegaMoE decode capacity {decode_capacity} exceeds {_MAX_WORKSPACE_TOKENS}.')
    decode = Sm90MegaMoE(decode_capacity, group, config)
    prefill_capacity = min(build_ctx.max_prefill_token_num, _MAX_WORKSPACE_TOKENS)
    if prefill_capacity > decode.capacity:
        decode.prefill_runner = Sm90MegaMoE(prefill_capacity, group, config, adaptive_block_m=True)
    logger.info('SM90 MegaMoE decode capacity=%d, prefill capacity=%d, configured prefill limit=%d tokens/rank.',
                decode.capacity, max(decode.capacity, prefill_capacity), build_ctx.max_prefill_token_num)
    return decode
