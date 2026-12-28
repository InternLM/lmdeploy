# Copyright (c) OpenMMLab. All rights reserved.
import os
from collections.abc import Callable
from dataclasses import replace

import torch

from lmdeploy.pytorch.kernels.ascend.fused_moe import (
    AscendMoECommType,  # noqa: F401
    AscendMoeMetadata,  # noqa: F401
    fused_moe,
    fused_moe_w8a8,
    pack_w8a8_scales,
    weights_in_fused_layout,
)
from lmdeploy.pytorch.kernels.ascend.moe_gating_topk_softmax import moe_gating_topk_softmax
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from ..moe import (
    FusedMoEBuildSpec,
    FusedMoEImpl,
    FusedMoEW8A8BuildSpec,
    FusedMoEW8A8Impl,
    SoftmaxTopKImpl,
)


class AscendSoftmaxTopKImpl(SoftmaxTopKImpl):
    """Ascend softmax topk implementation."""

    def __init__(self, top_k: int, dim: int = -1, n_groups: int = -1):
        self.top_k = top_k
        self.dim = dim
        self.n_groups = n_groups

    def forward(self, x: torch.Tensor):
        step_context = get_step_ctx_manager().current_context()
        moe_metadata = getattr(step_context, 'moe_metadata', None)
        if moe_metadata is not None:
            moe_metadata.router_n_groups = self.n_groups
        routing_weights, selected_experts = moe_gating_topk_softmax(x, self.top_k, moe_metadata)
        return routing_weights, selected_experts


class AscendFusedMoEImpl(FusedMoEImpl):
    """Ascend fused moe implementation."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = False,
        ep_size: int = 1,
        ep_group: torch.distributed.ProcessGroup = None,
        output_scale: float = 1.0,
    ):
        self.output_scale = output_scale
        self.top_k = top_k
        self.num_experts = num_experts
        self.renormalize = renormalize
        self.ep_size = ep_size
        self.ep_group = ep_group
        self.expert_ids_per_ep_rank = None
        self.chunked_moe_layout = None
        if self.ep_size > 1:
            if num_experts < ep_size or num_experts % ep_size:
                raise ValueError(f'Ascend MoE requires {num_experts} experts to divide evenly over EP={ep_size}.')
            self.expert_ids_per_ep_rank = torch.tensor(
                [i % (self.num_experts // self.ep_size) for i in range(num_experts)],
                dtype=torch.int32,
                device=torch.npu.current_device(),
            )

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        num_experts = self.num_experts
        expert_per_rank = (num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, num_experts)
        return list(range(first_expert, last_expert))

    def build_expert_storage(self, num_experts: int):
        """Build backend-specific physical expert storage."""
        from lmdeploy.pytorch.kernels.ascend.moe import build_chunked_moe_storage_layout, chunked_moe_storage_expert_id

        storage_num_experts, self.chunked_moe_layout = build_chunked_moe_storage_layout(num_experts)
        if self.chunked_moe_layout is not None:

            def expert_id_mapper(expert_id: int):
                return chunked_moe_storage_expert_id(expert_id, self.chunked_moe_layout)

            return storage_num_experts, expert_id_mapper
        return num_experts, None

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor):
        """Update backend-specific chunked weight layout."""
        if self.chunked_moe_layout is not None and self.chunked_moe_layout.packed:
            from lmdeploy.pytorch.kernels.ascend.moe import zero_chunked_moe_weight_padding

            zero_chunked_moe_weight_padding(gate_up_weights, down_weights, self.chunked_moe_layout)

        return gate_up_weights, down_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        down_weights: torch.Tensor,
        gate_up_bias: torch.Tensor = None,
        down_bias: torch.Tensor = None,
        expert_list: list[int] = None,
        act_func: Callable = None,
    ):
        """forward."""
        assert gate_up_bias is None
        assert down_bias is None

        step_context = get_step_ctx_manager().current_context()
        moe_metadata = getattr(step_context, 'moe_metadata', None)
        if moe_metadata is not None:
            moe_metadata.expert_ids_per_ep_rank = self.expert_ids_per_ep_rank
        output = fused_moe(
            hidden_states,
            gate_up_weights,
            down_weights,
            topk_weights,
            topk_ids,
            self.top_k,
            self.renormalize,
            moe_metadata,
            self.chunked_moe_layout,
            act_func=act_func,
        )
        # Scale only the routed contribution, before the shared expert is added.
        return output * self.output_scale if self.output_scale != 1.0 else output


def _build_fused_moe(spec: FusedMoEBuildSpec) -> FusedMoEImpl:
    """Build a LMDeploy fused MoE implementation."""
    if spec.fp32_acc:
        raise NotImplementedError('Ascend fused MoE does not support fp32_acc.')
    return AscendFusedMoEImpl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        renormalize=spec.renormalize,
        ep_size=spec.ep_size,
        ep_group=spec.ep_group,
        output_scale=spec.output_scale,
    )


class AscendFusedMoEW8A8Impl(AscendFusedMoEImpl, FusedMoEW8A8Impl):
    """Ascend non-fused dynamic W8A8 MoE implementation."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = False,
        ep_size: int = 1,
        ep_group: torch.distributed.ProcessGroup = None,
        out_dtype: torch.dtype = torch.bfloat16,
        quant_dtype: torch.dtype = torch.int8,
        act_func=None,
        output_scale: float = 1.0,
    ):
        super().__init__(top_k, num_experts, renormalize, ep_size, ep_group, output_scale)
        if quant_dtype != torch.int8:
            raise ValueError(f"Ascend W8A8 MoE requires torch.int8, got {quant_dtype}")
        self.out_dtype = out_dtype
        self.quant_dtype = quant_dtype
        self.act_func = act_func
        self._fused_scales = None
        self._fallback_scales = None
        self._limit = getattr(act_func, 'keywords', {}).get('swiglu_limit')

    def _can_pack(self, weight):
        # Custom activations must keep their original implementation.
        if (os.getenv('LMDEPLOY_ASCEND_FUSED_MOE') != '1' or weight.device.type != 'npu'
                or self.ep_size <= 1 or self.out_dtype != torch.bfloat16
                or self.renormalize or (self.act_func is not None and self._limit is None)):
            return False
        import torch_npu

        # torch_npu 2.10 exposes allow_internal_format as a write-only option.
        return (hasattr(torch.ops._C_ascend, 'dispatch_ffn_combine')
                and torch_npu._C._npu_getOption('ALLOW_INTERNAL_FORMAT') == b'enable')

    @staticmethod
    def _to_nz(weight):
        if weights_in_fused_layout(weight):
            return weight
        import torch_npu

        return torch_npu.npu_format_cast(weight.detach().transpose(1, 2).contiguous(), 29)

    @staticmethod
    def unpack_weight(weight):
        """Restore [expert, out, in] before a partial checkpoint reload."""
        if not weights_in_fused_layout(weight):
            return weight
        import torch_npu

        # Convert NZ to ND before transposing. Even a square gate-up needs
        # the transpose, and copying directly into an NZ slice is unsafe.
        return torch_npu.npu_format_cast(weight.detach(), 2).transpose(1, 2).contiguous()

    def update_weights(
        self,
        gate_up_weights: torch.Tensor,
        down_weights: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        """Keep the ND layout unless the entire fused operator contract is
        available."""
        self._fused_scales = None
        self._fallback_scales = None
        scale_dtype = torch.bfloat16 if self.out_dtype == torch.bfloat16 else torch.float32
        if self._can_pack(gate_up_weights):
            gate_up_weights, down_weights = self._to_nz(gate_up_weights), self._to_nz(down_weights)
            # Preserve FP32 checkpoint scales across partial updates. Only the
            # grouped-matmul fallback consumes the rounded copies.
            self._fused_scales = pack_w8a8_scales(gate_up_scale, down_scale)
            self._fallback_scales = (gate_up_scale.to(scale_dtype), down_scale.to(scale_dtype))
            return gate_up_weights, down_weights, gate_up_scale, down_scale
        return gate_up_weights, down_weights, gate_up_scale.to(scale_dtype), down_scale.to(scale_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] = None,
        *,
        sp_valid_tokens: int | None = None,
        sp_active_mask: torch.Tensor | None = None,
    ):
        """Forward through LMDeploy's public-op W8A8 fallback."""
        step_context = get_step_ctx_manager().current_context()
        moe_metadata = getattr(step_context, 'moe_metadata', None)
        if moe_metadata is None:
            raise RuntimeError('Ascend W8A8 MoE requires moe_metadata in the current step context.')
        if sp_valid_tokens is not None:
            # The EP kernel still exchanges tokens with every expert rank.
            # Only the redundant TP split and output gather are disabled.
            active_mask = sp_active_mask
            if moe_metadata.moe_comm_type.uses_active_mask and active_mask is None:
                if self._fused_scales is not None and sp_valid_tokens == 1 and hidden_states.size(0) > 1:
                    # Match moe_prepare's singleton workaround. The duplicate
                    # occupies a padding row which the model drops.
                    hidden_states = hidden_states.clone()
                    topk_ids = topk_ids.clone()
                    topk_weights = topk_weights.clone()
                    hidden_states[1] = hidden_states[0]
                    topk_ids[1] = topk_ids[0]
                    topk_weights[1] = topk_weights[0]
                    sp_valid_tokens = 2
                active_mask = torch.arange(hidden_states.size(0), device=hidden_states.device) < sp_valid_tokens
            moe_metadata = replace(moe_metadata, tp_size=1, tp_rank=0, pad_size=0, x_active_mask=active_mask)
        moe_metadata.expert_ids_per_ep_rank = self.expert_ids_per_ep_rank
        if self._fallback_scales is not None:
            gate_up_scale, down_scale = self._fallback_scales
        output = fused_moe_w8a8(
            hidden_states,
            gate_up_weights,
            gate_up_scale,
            down_weights,
            down_scale,
            topk_weights,
            topk_ids,
            self.top_k,
            self.renormalize,
            moe_metadata,
            act_func=self.act_func,
            fused_scales=self._fused_scales,
            swiglu_limit=self._limit or 0.0,
        )
        return output * self.output_scale if self.output_scale != 1.0 else output


def _build_fused_moe_w8a8(spec: FusedMoEW8A8BuildSpec) -> FusedMoEW8A8Impl:
    """Build a LMDeploy W8A8 fused MoE implementation."""
    return AscendFusedMoEW8A8Impl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        renormalize=spec.renormalize,
        ep_size=spec.ep_size,
        ep_group=spec.ep_group,
        out_dtype=spec.output_dtype,
        quant_dtype=spec.quant_dtype,
        act_func=spec.act_func,
        output_scale=spec.output_scale,
    )
