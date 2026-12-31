# Copyright (c) OpenMMLab. All rights reserved.


import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.deepep_state import get_deepep_state
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec, FusedMoEV4FP4Impl
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4 import fused_moe_v4_fp4
from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4_grouped_gemm import (
    fused_moe_v4_fp4_ep_low_latency,
    fused_moe_v4_fp4_ep_normal,
)
from lmdeploy.pytorch.models.patch import get_build_model_context


def _slice_local_topk(topk_ids: torch.LongTensor,
                      topk_weights: torch.Tensor,
                      expert_offset: int,
                      num_experts: int,
                      invalid_expert: int = -1) -> tuple[torch.LongTensor, torch.Tensor, torch.Tensor]:
    """Map global routed experts into the current TP rank's local expert id
    space.

    `invalid_expert` is backend-specific. Triton FP4 uses 0 with a zero route
    weight; the legacy DeepGEMM path uses -1 to match TileKernels routing.
    """
    local_topk_ids = topk_ids.to(torch.int64) - expert_offset
    local_mask = (local_topk_ids >= 0) & (local_topk_ids < num_experts)
    local_topk_ids = torch.where(local_mask, local_topk_ids, local_topk_ids.new_full((), invalid_expert))
    local_topk_weights = torch.where(local_mask, topk_weights, topk_weights.new_zeros(()))
    return local_topk_ids, local_topk_weights, local_mask


class TritonFusedMoEV4FP4TPImpl(FusedMoEV4FP4Impl):
    """TP-only Triton FP8xFP4 fused MoE for DeepSeek-V4.

    This path keeps checkpoint-native packed FP4 expert weights resident in memory. The Triton GEMM unpacks FP4 weights
    in-kernel, casts the E2M1 values to FP8, then uses the same two-stage fused-MoE flow as the generic fused MoE path.
    """

    act_group_size: int = 128

    def __init__(self,
                 top_k: int,
                 num_experts: int,
                 hidden_dim: int,
                 ffn_dim: int,
                 expert_offset: int,
                 swiglu_limit: float = 0.0,
                 scale_fmt: str | None = 'ue8m0',
                 act_group_size: int = 128):
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.expert_offset = expert_offset
        self.swiglu_limit = swiglu_limit
        self.scale_fmt = scale_fmt
        self.set_act_group_size(act_group_size)

    def set_act_group_size(self, act_group_size: int):
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        self.act_group_size = act_group_size

    def update_weights(self,
                       gate_up_weight: torch.Tensor,
                       gate_up_scale: torch.Tensor,
                       down_weight: torch.Tensor,
                       down_scale: torch.Tensor):
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward(self,
                hidden_states: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weight: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weight: torch.Tensor,
                down_scale: torch.Tensor):
        num_tokens = hidden_states.size(0)
        if num_tokens == 0:
            return hidden_states.new_empty((0, self.hidden_dim))

        input_quant, input_scale = quant_fp8(hidden_states,
                                             self.act_group_size,
                                             dtype=torch.float8_e4m3fn,
                                             scale_fmt=self.scale_fmt)
        out = fused_moe_v4_fp4(input_quant,
                               input_scale,
                               gate_up_weight,
                               gate_up_scale,
                               down_weight,
                               down_scale,
                               topk_weights=topk_weights,
                               topk_ids=topk_ids,
                               topk=self.top_k,
                               out_dtype=hidden_states.dtype,
                               renormalize=False,
                               swiglu_limit=(self.swiglu_limit if self.swiglu_limit > 0 else None))
        return out


class DeepGemmFusedMoEV4TPImpl(FusedMoEV4FP4Impl):
    """TP-only fused MoE implementation for DeepSeek-V4 routed experts.

    This path keeps the official V4 routing semantics: experts are sharded by
    expert id across TP ranks, each rank computes its local expert
    contributions, then the token outputs are all-reduced across the TP group.

    Note:
        This implementation is intentionally kept for future SM100 support.
        DeepGEMM's grouped FP8xFP4 kernels accept packed FP4 expert weights
        only on arch_major == 10, so Hopper/SM90 should not select this path.
    """

    def __init__(self,
                 top_k: int,
                 num_experts: int,
                 hidden_dim: int,
                 ffn_dim: int,
                 expert_offset: int,
                 swiglu_limit: float = 0.0):
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.expert_offset = expert_offset
        self.swiglu_limit = swiglu_limit

    @staticmethod
    def _import_impl():
        try:
            import deep_gemm
            from deep_gemm.utils import per_token_cast_to_fp8
        except ImportError as e:
            raise ImportError('DeepSeek-V4 fused MoE requires deep_gemm.') from e

        try:
            from tile_kernels.moe import expand_to_fused_with_sf, get_fused_mapping, reduce_fused
            from tile_kernels.torch import swiglu_forward
        except ImportError as e:
            raise ImportError('DeepSeek-V4 fused MoE requires tile_kernels.') from e

        return deep_gemm, per_token_cast_to_fp8, get_fused_mapping, expand_to_fused_with_sf, reduce_fused, swiglu_forward   # noqa: E501

    def update_weights(self,
                       gate_up_weight: torch.Tensor,
                       gate_up_scale: torch.Tensor,
                       down_weight: torch.Tensor,
                       down_scale: torch.Tensor):
        # `m_grouped_fp8_fp4_gemm_nt_contiguous` uses the plain grouped scale
        # layout. Unlike `mega_moe`, it does not require the pre-transformed
        # layout from `transform_sf_into_required_layout`.
        gate_up_scale = gate_up_scale.float()
        down_scale = down_scale.float()
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward(self,
                hidden_states: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weight: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weight: torch.Tensor,
                down_scale: torch.Tensor):
        deep_gemm, per_token_cast_to_fp8, get_fused_mapping, expand_to_fused_with_sf, reduce_fused, swiglu_forward = \
            self._import_impl()

        num_tokens = hidden_states.size(0)
        if num_tokens == 0:
            return hidden_states.new_empty((0, self.hidden_dim))

        local_topk_ids, _, _ = _slice_local_topk(topk_ids,
                                                 topk_weights,
                                                 self.expert_offset,
                                                 self.num_experts,
                                                 invalid_expert=-1)

        alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)
        num_expanded_tokens = ((num_tokens * self.top_k + alignment - 1) // alignment) * alignment
        (pos_to_expert, _, pos_to_token_topk, token_topk_to_pos, _, expert_end, _, _) = get_fused_mapping(
            local_topk_ids.contiguous(),
            self.num_experts,
            num_expanded_tokens,
            alignment,
            force_no_sync=True,
        )

        major = torch.cuda.get_device_capability(hidden_states.device)[0]
        use_ue8m0 = major >= 10
        hidden_fp8 = per_token_cast_to_fp8(hidden_states,
                                           use_ue8m0=use_ue8m0,
                                           gran_k=32,
                                           use_packed_ue8m0=use_ue8m0)
        fused_hidden = expand_to_fused_with_sf(hidden_fp8,
                                               32,
                                               token_topk_to_pos,
                                               pos_to_expert,
                                               use_tma_aligned_col_major_sf=use_ue8m0)

        gate_up_out = hidden_states.new_empty((num_expanded_tokens, 2 * self.ffn_dim))
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            fused_hidden,
            (gate_up_weight, gate_up_scale),
            gate_up_out,
            expert_end,
            recipe=(1, 1, 32),
            disable_ue8m0_cast=not use_ue8m0,
        )

        act_out = swiglu_forward(gate_up_out,
                                 pos_to_token_topk=pos_to_token_topk,
                                 topk_weights=topk_weights,
                                 swiglu_clamp_value=(self.swiglu_limit if self.swiglu_limit > 0 else None))
        act_out = act_out.to(torch.bfloat16)
        act_fp8 = per_token_cast_to_fp8(act_out,
                                        use_ue8m0=use_ue8m0,
                                        gran_k=32,
                                        use_packed_ue8m0=use_ue8m0)

        down_out = hidden_states.new_empty((num_expanded_tokens, self.hidden_dim))
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            act_fp8,
            (down_weight, down_scale),
            down_out,
            expert_end,
            recipe=(1, 1, 32),
            disable_ue8m0_cast=not use_ue8m0,
        )

        out = reduce_fused(down_out, None, token_topk_to_pos)
        return out


class V4FP4FusedMoENormal:
    """Prefill EP MoE: dispatch -> ep_scatter -> FP4 GEMM -> ep_gather -> combine."""

    def __init__(self, ep_size, ep_group, num_experts, num_local_experts,
                 hidden_dim, ffn_dim, top_k, swiglu_limit, scale_fmt, out_dtype,
                 num_max_dispatch_tokens_per_rank=128, act_group_size=128,
                 humming_state=None):
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPTokenDispatcherNormal
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.top_k = top_k
        self.swiglu_limit = swiglu_limit
        self.scale_fmt = scale_fmt
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.out_dtype = out_dtype
        self.act_group_size = act_group_size
        self.humming_state = humming_state
        self.token_dispatcher = DeepEPTokenDispatcherNormal(
            group=ep_group,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_dim,
            params_dtype=out_dtype,
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
            expert_alignment=128,
        )

    def forward(self, hidden_states, topk_weights, topk_ids,
                gate_up_weight, gate_up_scale, down_weight, down_scale,
                expert_list=None):
        from lmdeploy.pytorch.kernels.cuda.moe.ep import ep_gather, ep_scatter

        topk_weights = topk_weights.to(torch.float32)
        recv_x, recv_topk_idx, recv_topk_weights, recv_tokens_per_expert = \
            self.token_dispatcher.dispatch(hidden_states, topk_ids, topk_weights, expert_list)

        if recv_tokens_per_expert is None:
            gather_out = recv_x.new_zeros((recv_x.size(0), self.hidden_dim), dtype=self.out_dtype)
            return self.token_dispatcher.combine(gather_out)

        if isinstance(recv_tokens_per_expert, torch.Tensor):
            counts_list = [int(c) for c in recv_tokens_per_expert.tolist()]
        else:
            counts_list = [int(c) for c in recv_tokens_per_expert]

        all_tokens = sum(counts_list)
        if all_tokens <= 0 or recv_x.size(0) == 0:
            gather_out = recv_x.new_zeros((recv_x.size(0), self.hidden_dim), dtype=self.out_dtype)
            return self.token_dispatcher.combine(gather_out)

        aligned_counts = [((c + 127) // 128) * 128 for c in counts_list]
        padded_tokens = sum(aligned_counts)
        device = recv_x.device
        num_recv_tokens_per_expert_gpu = torch.tensor(
            aligned_counts,
            dtype=torch.int32,
            pin_memory=device.type == 'cuda',
            device='cpu',
        ).to(device, non_blocking=device.type == 'cuda')

        expert_start_loc = torch.empty_like(num_recv_tokens_per_expert_gpu)
        expanded_x = recv_x.new_zeros((padded_tokens, recv_x.size(1)))
        m_indices = torch.empty((padded_tokens,), dtype=torch.int32, device=device)
        output_index = torch.empty_like(recv_topk_idx)
        ep_scatter(
            recv_x,
            recv_topk_idx,
            num_recv_tokens_per_expert_gpu,
            expert_start_loc,
            expanded_x,
            m_indices,
            output_index,
        )

        if self.humming_state is not None:
            down_output = self.humming_state.forward_contiguous(
                expanded_x,
                num_recv_tokens_per_expert_gpu,
                gate_up_weight,
                gate_up_scale,
                down_weight,
                down_scale,
                swiglu_limit=self.swiglu_limit,
                group_size=self.act_group_size,
                out_dtype=self.out_dtype,
            )
        else:
            expert_offset = expert_list[0] if expert_list else 0
            down_output = fused_moe_v4_fp4_ep_normal(
                expanded_x,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_gpu,
                gate_up_weight,
                gate_up_scale,
                down_weight,
                down_scale,
                num_local_experts=self.num_local_experts,
                expert_offset=expert_offset,
                swiglu_limit=self.swiglu_limit,
                group_size=self.act_group_size,
                out_dtype=self.out_dtype,
                m_indices=m_indices,
            )

        gather_out = recv_x.new_empty((recv_x.size(0), self.hidden_dim), dtype=self.out_dtype)
        if self.hidden_dim % 1024 == 0:
            ep_gather(down_output, recv_topk_idx, recv_topk_weights, output_index, gather_out)
        else:
            gather_out.zero_()
            tok_ids, slot_ids = (recv_topk_idx >= 0).nonzero(as_tuple=True)
            if tok_ids.numel() > 0:
                src_rows = output_index[tok_ids, slot_ids].to(torch.long)
                w = recv_topk_weights[tok_ids, slot_ids].to(torch.float32).unsqueeze(-1)
                acc = torch.zeros((recv_x.size(0), self.hidden_dim), dtype=torch.float32, device=device)
                acc.index_add_(0, tok_ids, down_output[src_rows].float() * w)
                gather_out.copy_(acc.to(self.out_dtype))

        return self.token_dispatcher.combine(gather_out)


class V4FP4FusedMoELowLatency:
    """Decode EP MoE: low_latency_dispatch -> masked FP4 GEMM -> low_latency_combine."""

    def __init__(self, ep_size, ep_group, num_experts, num_local_experts,
                 hidden_dim, ffn_dim, top_k, swiglu_limit, scale_fmt, out_dtype,
                 num_max_dispatch_tokens_per_rank=128, act_group_size=128,
                 humming_state=None):
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPTokenDispatcherLowLatency
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.top_k = top_k
        self.swiglu_limit = swiglu_limit
        self.scale_fmt = scale_fmt
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.out_dtype = out_dtype
        self.act_group_size = act_group_size
        self.humming_state = humming_state
        self.token_dispatcher = DeepEPTokenDispatcherLowLatency(
            group=ep_group,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_dim,
            params_dtype=out_dtype,
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
        )

    def forward(self, hidden_states, topk_weights, topk_ids,
                gate_up_weight, gate_up_scale, down_weight, down_scale,
                expert_list=None):
        topk_weights = topk_weights.to(torch.float32)
        recv_hidden_states, topk_idx, topk_weights, masked_m, expected_m = \
            self.token_dispatcher.dispatch(hidden_states, topk_ids, topk_weights, self.num_experts)

        if self.humming_state is not None:
            out = self.humming_state.forward_masked(
                recv_hidden_states, masked_m, expected_m,
                gate_up_weight, gate_up_scale, down_weight, down_scale,
                swiglu_limit=self.swiglu_limit,
                group_size=self.act_group_size,
                out_dtype=self.out_dtype,
            )
        else:
            out = fused_moe_v4_fp4_ep_low_latency(
                recv_hidden_states, masked_m, expected_m,
                gate_up_weight, gate_up_scale, down_weight, down_scale,
                swiglu_limit=self.swiglu_limit,
                group_size=self.act_group_size,
                out_dtype=self.out_dtype,
            )

        out = self.token_dispatcher.combine(out, topk_idx, topk_weights)
        return out


class TritonFusedMoEV4FP4EPImpl(FusedMoEV4FP4Impl):
    """V4 FP4 MoE with Expert Parallelism.

    Follows the same pattern as FusedDeepEpMoEBlockedF8Impl: dispatch/combine
    via DeepEP, GEMM via V4 FP4 Triton kernels.
    """

    _moe_normal: V4FP4FusedMoENormal | None = None
    _moe_low_latency: V4FP4FusedMoELowLatency | None = None
    _humming = None
    act_group_size: int = 128

    def __init__(self, ep_size, ep_group, top_k, num_experts, num_local_experts,
                 hidden_dim, ffn_dim, swiglu_limit=0.0, scale_fmt='ue8m0',
                 num_max_dispatch_tokens_per_rank=128, act_group_size=128,
                 humming_state=None, device: torch.device | str | None = None):
        self.ep_size = ep_size
        self.ep_group = ep_group
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.swiglu_limit = swiglu_limit
        self.scale_fmt = scale_fmt
        self.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        self._moe_normal = None
        self._moe_low_latency = None
        self._humming = humming_state
        self.device = torch.device(device) if device is not None else None
        self.set_act_group_size(act_group_size)

        try:
            from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer, use_deepep
        except ImportError as exc:
            raise ImportError('DeepEP is required for V4 FP4 EP MoE implementation. Please install '
                              'https://github.com/deepseek-ai/DeepEP.') from exc
        if not use_deepep:
            raise ImportError('DeepEP is required for V4 FP4 EP MoE implementation. Please install '
                              'https://github.com/deepseek-ai/DeepEP.')
        get_deepep_state().enable()
        if hasattr(DeepEPBuffer, 'set_explicitly_destroy'):
            DeepEPBuffer.set_explicitly_destroy()

        # Pre-allocate buffer only when targeting CUDA (safe for CPU/meta init on GPU hosts).
        if torch.cuda.is_available() and (self.device is None or self.device.type == 'cuda'):
            self.fusedmoe_build(True)

    @property
    def _gate_up_repacked(self) -> bool:
        return self._humming._gate_up_repacked if self._humming is not None else False

    @property
    def _down_repacked(self) -> bool:
        return self._humming._down_repacked if self._humming is not None else False

    @property
    def _repacked(self) -> bool:
        return self._humming._repacked if self._humming is not None else False

    @property
    def requires_weight_repack(self) -> bool:
        return self._humming is not None

    @property
    def _needs_repack(self) -> bool:
        return self._humming._needs_repack if self._humming is not None else False

    def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True):
        if self._humming is not None:
            self._humming.mark_unrepacked(gate_up=gate_up, down=down)

    def ensure_buffers(self, device: torch.device):
        if self._humming is not None:
            self._humming.ensure_buffers(device)

    def offload_residuals(self, device: torch.device):
        if self._humming is not None:
            self._humming.offload_residuals(device)

    def release_weights(self, *, drop_residuals: bool = False):
        if self._humming is not None:
            self._humming.release_weights(drop_residuals=drop_residuals)

    def update_weights(self, gate_up_weight, gate_up_scale, down_weight, down_scale):
        if self._humming is not None:
            return self._humming.update_weights(gate_up_weight, gate_up_scale, down_weight, down_scale)
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def ep_expert_list(self, world_size, rank):
        if get_dist_manager().current_context().dist_config.enable_eplb:
            raise NotImplementedError('DeepSeek-V4 FP4 EP does not support enable_eplb yet.')
        expert_per_rank = (self.num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, self.num_experts)
        return list(range(first_expert, last_expert))

    def set_act_group_size(self, act_group_size: int):
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        self.act_group_size = act_group_size
        if self._humming is not None:
            self._humming.set_act_group_size(act_group_size)
        if self._moe_normal is not None:
            self._moe_normal.act_group_size = act_group_size
        if self._moe_low_latency is not None:
            self._moe_low_latency.act_group_size = act_group_size

    @staticmethod
    def _is_dispatcher_alive(moe, *, low_latency_mode: bool) -> bool:
        if moe is None:
            return False
        dispatcher = getattr(moe, 'token_dispatcher', None)
        if dispatcher is None:
            return True
        get_buf = getattr(dispatcher, 'get_buffer', None)
        buf = get_buf() if callable(get_buf) else getattr(
            dispatcher,
            'buffer_low_latency' if low_latency_mode else 'buffer_normal',
            None,
        )
        if buf is None:
            return False
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
        live_buf = DeepEPBuffer._buffer_common
        if live_buf is None:
            live_buf = DeepEPBuffer._buffer_low_latency if low_latency_mode else DeepEPBuffer._buffer_normal
        return live_buf is not None and buf is live_buf

    def fusedmoe_build(self, low_latency_mode=False):
        extra = {'humming_state': self._humming} if self._humming is not None else {}
        if low_latency_mode:
            if not self._is_dispatcher_alive(self._moe_low_latency, low_latency_mode=True):
                self._moe_low_latency = V4FP4FusedMoELowLatency(
                    ep_size=self.ep_size, ep_group=self.ep_group,
                    num_experts=self.num_experts, num_local_experts=self.num_local_experts,
                    hidden_dim=self.hidden_dim, ffn_dim=self.ffn_dim,
                    top_k=self.top_k, swiglu_limit=self.swiglu_limit,
                    scale_fmt=self.scale_fmt,
                    out_dtype=torch.bfloat16,
                    num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
                    act_group_size=self.act_group_size,
                    **extra)
            return self._moe_low_latency
        if not self._is_dispatcher_alive(self._moe_normal, low_latency_mode=False):
            self._moe_normal = V4FP4FusedMoENormal(
                ep_size=self.ep_size, ep_group=self.ep_group,
                num_experts=self.num_experts, num_local_experts=self.num_local_experts,
                hidden_dim=self.hidden_dim, ffn_dim=self.ffn_dim,
                top_k=self.top_k, swiglu_limit=self.swiglu_limit,
                scale_fmt=self.scale_fmt,
                out_dtype=torch.bfloat16,
                num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
                act_group_size=self.act_group_size,
                **extra)
        return self._moe_normal

    def forward(self, hidden_states, topk_weights, topk_ids,
                gate_up_weight, gate_up_scale, down_weight, down_scale,
                expert_list=None):
        from lmdeploy.pytorch.backends.cuda.moe.ep_utils import gather_outputs_by_attn_tp, split_inputs_by_attn_tp
        from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

        step_ctx = get_step_ctx_manager().current_context()
        low_latency_mode = step_ctx.global_is_decoding()
        if not low_latency_mode and (getattr(step_ctx, 'moe_valid_token_count', None) is not None
                                     or getattr(step_ctx, 'is_dummy', False)):
            # NORMAL also sees padded block drafts and empty replay tails.
            from lmdeploy.pytorch.backends.cuda.moe.ep_utils import mask_invalid_tokens
            mask_invalid_tokens(topk_ids)
        hidden_states, topk_weights, topk_ids, split_size = \
            split_inputs_by_attn_tp(hidden_states, topk_weights, topk_ids, mask_padding=low_latency_mode)
        moe = self.fusedmoe_build(low_latency_mode)
        out_states = moe.forward(hidden_states, topk_weights, topk_ids,
                                  gate_up_weight, gate_up_scale,
                                  down_weight, down_scale,
                                  expert_list=expert_list)

        out_states = gather_outputs_by_attn_tp(out_states, split_size)
        return out_states


def _build_fused_moe_v4_fp4(
    spec: FusedMoEV4FP4BuildSpec,
    *,
    enable_deterministic: bool | None = None,
) -> FusedMoEV4FP4Impl:
    """Build the CUDA V4 FP4 MoE selected by the current backend policy."""
    from lmdeploy.pytorch.nn.moe.v4_fp4 import get_v4_fp4_build_device

    target_device = get_v4_fp4_build_device()
    cuda_device = target_device if (target_device is not None and target_device.type == 'cuda') else None

    if spec.enable_v41_mxfp4:
        from .v41_mxfp4 import FlashInferV41MXFP4MoEImpl, HummingV41EPGemmState, resolve_v41_moe_backend

        if enable_deterministic is None:
            enable_deterministic = bool(getattr(get_build_model_context(), 'enable_deterministic', False))

        dist_ctx = get_dist_manager().current_context()
        dist_config = getattr(dist_ctx, 'dist_config', None)
        dp_size = int(getattr(dist_config, 'dp', 1) or 1)
        attn_tp = int(getattr(dist_config, 'attn_tp', None) or 0)
        moe_tp = int(getattr(dist_config, 'moe_tp', 1) or 1)

        selected = resolve_v41_moe_backend(
            envs.v41_moe_backend,
            ep_size=spec.ep_size,
            dp_size=dp_size,
            attn_tp=attn_tp,
            moe_tp=moe_tp,
            hidden_dim=spec.hidden_dim,
            ffn_dim=spec.ffn_dim,
            enable_deterministic=bool(enable_deterministic),
            device=cuda_device,
        )

        if selected in ('flashinfer_humming', 'flashinfer_w4a16'):
            num_local_experts = spec.num_experts // spec.ep_size if spec.ep_size > 1 else spec.num_experts
            ep_rank = (spec.expert_offset // num_local_experts) if spec.ep_size > 1 else 0
            return FlashInferV41MXFP4MoEImpl(
                mode=selected,
                top_k=spec.top_k,
                num_experts=spec.num_experts,
                num_local_experts=num_local_experts,
                hidden_dim=spec.hidden_dim,
                ffn_dim=spec.ffn_dim,
                expert_offset=spec.expert_offset,
                ep_size=spec.ep_size,
                ep_rank=ep_rank,
                swiglu_limit=spec.swiglu_limit,
                scale_fmt=spec.scale_fmt,
            )
    else:
        selected = 'triton'

    if spec.ep_size > 1:
        num_local_experts = spec.num_experts // spec.ep_size
        humming_state = (
            HummingV41EPGemmState(num_local_experts, spec.hidden_dim, spec.ffn_dim)
            if selected == 'humming'
            else None
        )
        return TritonFusedMoEV4FP4EPImpl(
            ep_size=spec.ep_size,
            ep_group=spec.ep_group,
            top_k=spec.top_k,
            num_experts=spec.num_experts,
            num_local_experts=num_local_experts,
            hidden_dim=spec.hidden_dim,
            ffn_dim=spec.ffn_dim,
            swiglu_limit=spec.swiglu_limit,
            scale_fmt=spec.scale_fmt,
            num_max_dispatch_tokens_per_rank=spec.num_max_dispatch_tokens_per_rank,
            humming_state=humming_state,
            device=target_device,
        )
    return TritonFusedMoEV4FP4TPImpl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        hidden_dim=spec.hidden_dim,
        ffn_dim=spec.ffn_dim,
        expert_offset=spec.expert_offset,
        swiglu_limit=spec.swiglu_limit,
        scale_fmt=spec.scale_fmt,
    )
