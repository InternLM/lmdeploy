# Copyright (c) OpenMMLab. All rights reserved.

import torch
import torch.nn.functional as F

import lmdeploy.pytorch.distributed as dist

from ..linear import LinearImpl


class DefaultLinearImpl(LinearImpl):
    """Linear implementation api."""

    supports_batched = True

    def forward_batched(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Batch equal-sized local projections without changing
        accumulation."""
        return torch.bmm(x, weight.transpose(1, 2))

    def forward(self,
                x,
                weight: torch.Tensor,
                bias: torch.Tensor | None = None,
                all_reduce: bool = False,
                group: dist.ProcessGroup = None,
                rank: int = 0,
                scatter_size: list[int] = None):
        """forward."""
        out = None
        if x.is_cuda and x.dtype == weight.dtype == torch.float32:
            from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
            if is_batch_invariant_policy_enabled():
                from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import fixed_fp32_linear
                # Generic FP32 heads need the same fixed reduction as ParallelLMHead.
                out = fixed_fp32_linear(x, weight, bias)
        if out is None and x.is_cuda and bias is None and not torch.compiler.is_compiling():
            from lmdeploy.pytorch.kernels.cuda.small_m_bf16_linear import try_small_m_bf16_linear
            out = try_small_m_bf16_linear(x, weight)
        if out is None:
            out = F.linear(x, weight, bias)
        if all_reduce:
            if scatter_size is not None:
                from lmdeploy.pytorch.distributed import reduce_scatter_by_tp_sizes
                out = reduce_scatter_by_tp_sizes(out, rank, scatter_size, group=group)
            else:
                dist.all_reduce(out, group=group)
        return out
