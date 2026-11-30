# Copyright (c) OpenMMLab. All rights reserved.
"""SM90 block-FP8 MegaMoE for the GLM-5.3 expert layout."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
from lmdeploy.pytorch.kernels.cuda.moe.ep_fp8 import project_gate_up
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

if TYPE_CHECKING:
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8

logger = get_logger('lmdeploy')
ExpertWeights = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@triton.jit(do_not_specialize=['rows'])
def _stage_mega_moe(hidden, ids, weights, x, x_sf, route_ids, route_weights, valid_tokens, shared_x, shared_sf,
                    rows, H: tl.constexpr, K: tl.constexpr, HIDDEN_ROW: tl.constexpr,
                    SF_ROW: tl.constexpr, SF_COL: tl.constexpr, IDS_ROW: tl.constexpr, WEIGHTS_ROW: tl.constexpr,
                    HAS_VALID_COUNT: tl.constexpr, DUMMY: tl.constexpr, ROUTED_SCALE: tl.constexpr,
                    SHARED_BLOCK_M: tl.constexpr, SHARED_SF_COL: tl.constexpr,
                    TAIL_ROWS: tl.constexpr = 0, CAPACITY: tl.constexpr = 0):
    row = tl.program_id(0)
    has_row = row < rows
    if TAIL_ROWS > 0:
        if not has_row:
            # The pull backend scans every routing slot, even on idle ranks.
            # Clear a contiguous tile of invalid routes without staging activations.
            start = rows + (row - rows) * TAIL_ROWS
            slots = start * K + tl.arange(0, TAIL_ROWS * K)
            tl.store(route_ids + slots, -1, mask=slots < CAPACITY * K)
            tl.store(route_weights + slots, 0, mask=slots < CAPACITY * K)
            return
    valid = has_row & (not DUMMY)
    if HAS_VALID_COUNT:
        valid = has_row & (row < tl.load(valid_tokens))
    columns = tl.arange(0, H)
    values = tl.load(hidden + row * HIDDEN_ROW + columns, mask=valid, other=0).to(tl.float32)
    grouped = tl.reshape(values, (H // 128, 128))
    scales = tl.maximum(tl.max(tl.abs(grouped), 1) / 448.0, 1.e-30 if TAIL_ROWS else 1.e-4 / 448.)
    if TAIL_ROWS:
        scaled = tl.div_rn(grouped, scales[:, None])
    else:
        scaled = grouped / scales[:, None]
    quantized = tl.reshape(tl.clamp(scaled, -448.0, 448.0), (H,))
    tl.store(x + row * H + columns, quantized, mask=has_row)
    tl.store(x_sf + row * SF_ROW + tl.arange(0, H // 128) * SF_COL, scales, mask=has_row)
    if SHARED_BLOCK_M > 0:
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
    """Common interleaved weights and group-wide workspace selection."""

    def __init__(self, capacity, group, config):
        import deep_gemm_mega as provider

        self.capacity = capacity
        self.group = group
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.output_scale = config.routed_scaling_factor
        self.swiglu_limit = config.swiglu_limit
        self.prefill_runners: tuple[Sm90MegaMoE, ...] = ()
        self._gemm_gate_up = provider.sm90_fp8_grouped_gate_up
        self._interleaved_act = partial(silu_and_mul, swiglu_limit=self.swiglu_limit, precise_mul=True,
                                        gate_up_interleave=8)
    def configure_experts(self, experts: FusedMoEBlockedF8):
        """DeepEP normal and MegaMoE consume the same interleaved FC1 weights."""
        experts.gate_up.gate_up_interleave = 8
        experts.impl.prefill_gate_up_projection = self._prefill_interleaved

    def _prefill_interleaved(self, input_fp8, weight_fp8, m_indices):
        return project_gate_up(input_fp8, weight_fp8, m_indices, self._interleaved_act, gemm=self._gemm_gate_up)

    def prepare_weights(self, experts: FusedMoEBlockedF8, previous: ExpertWeights | None) -> ExpertWeights:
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
        packed_sf, down_sf = self.prepare_scales(gate_up, gate_up_sf, down, down_sf)
        if previous is not None:
            previous[0][1].copy_(packed_sf)
            if previous[1][1].data_ptr() != down_sf.data_ptr():
                previous[1][1].copy_(down_sf)
            return (gate_up, previous[0][1]), (down, previous[1][1])
        return (gate_up, packed_sf), (down, down_sf)

    def for_step(self, context):
        """Select from the global unpadded counts, before any local phase dispatch."""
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
        return next((runner for runner in self.prefill_runners if max_rows <= runner.capacity), None)


class DeepGemmMegaMoE(Sm90MegaMoE):
    fuses_shared_expert = True

    def __init__(self, capacity, group, config, *, adaptive_block_m=False):
        import deep_gemm_mega as provider

        super().__init__(capacity, group, config)
        self.adaptive_block_m = adaptive_block_m
        self._launch = provider.fp8_fp4_mega_moe
        self._transform_sf = provider.transform_fp8_block_sf_for_sm90_mega_moe
        self._transform_weights = provider.transform_weights_for_mega_moe
        self._get_block_m = provider.get_block_m_for_mega_moe
        self._shared_block_ms: dict[int, int] = {}
        self.workspace = provider.get_symm_buffer_for_mega_moe(
            group, self.num_experts, capacity, self.top_k, self.hidden_size, self.intermediate_size,
            num_shared_experts=config.n_shared_experts, mma_type='fp8xfp8')
        self.shared_block_m = self._shared_block_m(capacity)

    def prepare_scales(self, gate_up, gate_up_sf, down, down_sf):
        return self._transform_sf(gate_up, gate_up_sf, is_l1=True), self._transform_sf(down, down_sf, is_l1=False)

    def stage_inputs(self, hidden, topk_weights, topk_ids, shared_block_m):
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
        block_m = self._shared_block_ms.get(token_hint)
        if block_m is None:
            block_m = self._get_block_m(self.group.size(), self.num_experts, self.workspace.num_max_tokens_per_rank,
                                        token_hint, self.top_k, 'fp8xfp8')
            self._shared_block_ms[token_hint] = block_m
        return block_m

    def _token_hint(self):
        if self.adaptive_block_m:
            ctx = get_step_ctx_manager().current_context()
            if ctx.dp_meta is not None and ctx.dp_meta.dp_token_counts:
                counts = ctx.dp_meta.dp_token_counts
                return triton.cdiv(sum(counts), len(counts))
        return self.capacity

    def prepare_shared_weights(self, shared_expert, previous=None):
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

    def __call__(self, hidden, topk_weights, topk_ids, weights, shared_weights):
        if shared_weights is None:
            raise ValueError('DeepGEMM shared-expert fusion requires packed shared weights.')
        rows = hidden.shape[0]
        if rows > self.capacity:
            raise ValueError(f'MegaMoE got {rows} rows with capacity {self.capacity}.')
        result = hidden.new_empty((max(1, rows), self.hidden_size))
        token_hint = self._token_hint()
        shared_block_m = self._shared_block_m(token_hint) if self.adaptive_block_m else self.shared_block_m
        self.stage_inputs(hidden, topk_weights, topk_ids, shared_block_m)
        # Choose the same BLOCK_M on every rank, including when a rank has no live rows.
        shared_l1, shared_l2 = shared_weights
        self._launch(result, *weights, self.workspace, activation_clamp=self.swiglu_limit,
                     shared_l1_weights=shared_l1, shared_l2_weights=shared_l2, num_tokens_for_block_m=token_hint)
        return result if rows else result[:0]


def build_sm90_mega_moe(config, dtype: torch.dtype, device: torch.device, build_ctx: BuildModelContext) -> Sm90MegaMoE:
    dist_ctx = get_dist_manager().current_context()
    dist_config = dist_ctx.dist_config
    if (dist_config.dp, dist_config.ep, dist_config.tp) != (8, 8, 1):
        raise ValueError('SM90 MegaMoE requires DP8 + EP8 + TP1.')
    if dtype != torch.bfloat16 or device is None or torch.device(device).type != 'cuda' or (
            torch.cuda.get_device_capability(device) != (9, 0)):
        raise ValueError('SM90 MegaMoE requires BF16 activations on a CUDA SM90 GPU.')
    quant = build_ctx.quant_config
    if quant.quant_method != 'fp8' or tuple(quant.weight_block_size or ()) != (128, 128) or quant.scale_fmt is not None:
        raise ValueError('SM90 MegaMoE requires 128x128 block-FP8 weights with FP32 scales.')
    expert_shape = (config.hidden_size, config.moe_intermediate_size,
                    config.n_routed_experts, config.num_experts_per_tok)
    if expert_shape != (4096, 2048, 288, 8):
        raise ValueError(f'Unsupported GLM-5.3-Flash expert shape for SM90 MegaMoE: {expert_shape}.')
    if config.n_shared_experts != 1:
        raise ValueError('GLM-5.3 SM90 MegaMoE requires one fused shared expert.')
    group = dist_ctx.ep_gpu_group
    limit = build_ctx.max_prefill_token_num
    capacity = build_ctx.deep_ep_max_tokens_per_rank
    if build_ctx.moe_backend == 'flashinfer_mega_moe':
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer

        from .flashinfer_mega_moe import FlashInferMegaMoE

        # The first NVSHMEM bootstrap fixes process-wide IBGDA queue counts.
        # The native draft/fallback dispatcher requires one queue per local expert.
        # Acquire its existing singleton before FlashInfer initializes NVSHMEM.
        DeepEPBuffer.get_buffer_common(group, capacity, config.hidden_size, config.n_routed_experts,
                                       hidden_bytes=config.hidden_size * dtype.itemsize)
        decode = FlashInferMegaMoE(capacity, group, config)
        buckets = [size for size in (64, 256, 1024) if capacity < size < limit]
        if limit > capacity:
            buckets.append(limit)
        decode.prefill_runners = tuple(FlashInferMegaMoE(size, group, config) for size in buckets)
    else:
        decode = DeepGemmMegaMoE(capacity, group, config)
        if limit > capacity:
            decode.prefill_runners = (DeepGemmMegaMoE(limit, group, config, adaptive_block_m=True),)
    logger.info('%s decode capacity=%d, prefill workspaces=%s, configured limit=%d tokens/rank.',
                build_ctx.moe_backend, capacity, tuple(r.capacity for r in decode.prefill_runners), limit)
    return decode
