# Copyright (c) OpenMMLab. All rights reserved.
import functools

import torch
import torch.nn.functional as F

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.kernels.cuda.moe.route_noaux_tc import fused_noaux_tc_routing
from lmdeploy.pytorch.kernels.cuda.moe.route_single_group import (
    fused_single_group_topk_router,
)

from ..default.moe_router import DefaultRouterNoauxTCImpl
from ..moe_router import RouterGemmImpl


@functools.cache
def _is_hopper_or_blackwell(device: int) -> bool:
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) == (9, 0) or major == 10


class CudaRouterGemmImpl(RouterGemmImpl):
    """CUDA router GEMM with dtype-aware dispatch."""

    def __init__(self, out_dtype: torch.dtype | None = None):
        super().__init__(out_dtype=out_dtype)
        device = torch.cuda.current_device()
        self.allow_cublas_router_gemm = out_dtype == torch.float32 and _is_hopper_or_blackwell(device)

    def forward(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Compute router logits."""
        from lmdeploy.pytorch.nn.glm53_alignment import ALIGN_ROUTER_PROJECTION, aligned_router_linear

        if (ALIGN_ROUTER_PROJECTION and self.out_dtype == torch.float32
                and hidden_states.dtype == torch.bfloat16
                and weight.dtype in (torch.bfloat16, torch.float32)
                and weight.shape == (288, 4096)):
            return aligned_router_linear(hidden_states, weight)

        # Use the cuBLAS output epilogue when BF16 gates require FP32 logits.
        if self.allow_cublas_router_gemm and hidden_states.dtype == weight.dtype == torch.bfloat16:
            if not torch.compiler.is_compiling():
                from lmdeploy.pytorch.kernels.cuda.small_m_bf16_linear import try_small_m_bf16_linear
                output = try_small_m_bf16_linear(hidden_states, weight, out_dtype=torch.float32)
                if output is not None:
                    return output
            return torch.mm(hidden_states, weight.T, out_dtype=torch.float32)

        # Other dtype combinations use the native linear path.
        output = F.linear(hidden_states.to(weight.dtype), weight)

        # Preserve the model-selected router-logit dtype on fallback paths.
        if self.out_dtype is not None:
            output = output.to(self.out_dtype)
        return output


def is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0


class TritonRouterNoauxTCImpl(DefaultRouterNoauxTCImpl):

    def __init__(
        self,
        scoring_func: str,
        top_k: int,
        n_group: int,
        topk_group: int,
        n_routed_experts: int,
        routed_scaling_factor: float,
        renormalize: bool = True,
        router_n_groups: int = -1,
    ):
        super().__init__(
            scoring_func=scoring_func,
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            n_routed_experts=n_routed_experts,
            routed_scaling_factor=routed_scaling_factor,
            renormalize=renormalize,
            router_n_groups=router_n_groups,
        )

        self.enable_custom_kernel = self.should_enable_custom_kernel()
        single_group_eligible = (
            not self.enable_custom_kernel
            and self.router_n_groups <= 0
            and self.scoring_func == 'sigmoid'
            and self.n_group == 1
            and self.topk_group == 1
        )
        self.enable_single_group_fused = (
            _envs.router_single_group_fused
            and single_group_eligible
            and self.n_routed_experts == 192
            and self.top_k == 8
            and self.renormalize
        )

    def should_enable_custom_kernel(self) -> bool:
        if self.router_n_groups > 0:
            return False

        if self.scoring_func != 'sigmoid':
            return False

        if self.n_routed_experts % 32 != 0:
            return False

        if not is_power_of_two(self.n_routed_experts):
            return False

        if not is_power_of_two(self.n_group):
            return False

        return True

    def _forward_single_group_fused(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse top-k routing while preserving PyTorch sigmoid."""
        scores = logits.sigmoid()
        return fused_single_group_topk_router(
            scores,
            bias,
            num_experts=self.n_routed_experts,
            top_k=self.top_k,
            routed_scaling_factor=(
                self.routed_scaling_factor
            ),
        )

    def forward(self, logits: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Router forward."""
        if self.enable_single_group_fused:
            return self._forward_single_group_fused(
                logits,
                bias,
            )
        elif self.enable_custom_kernel:
            return fused_noaux_tc_routing(
                logits,
                bias,
                num_experts=self.n_routed_experts,
                n_group=self.n_group,
                topk_group=self.topk_group,
                top_k=self.top_k,
                renormalize=self.renormalize,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        else:
            return super().forward(logits, bias)
