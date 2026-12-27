# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch
import torch.distributed as dist

from lmdeploy.pytorch.kernels.ascend.linear import linear

from ..linear import LinearImpl


class AscendLinearImpl(LinearImpl):
    """Ascend linear implementation api."""

    def update_weights(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        """Update weights."""
        if os.getenv('DLINFER_LINEAR_USE_NN_LAYOUT', '0') == '1':
            weight = weight.data.t().contiguous()
        return weight, bias

    def get_unquantized_weight(self, weight: torch.Tensor):
        """Return weight in ``[out_features, in_features]`` layout."""
        if os.getenv('DLINFER_LINEAR_USE_NN_LAYOUT', '0') == '1':
            weight = weight.t()
        return weight

    def forward(
        self,
        x,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        all_reduce: bool = False,
        group: dist.ProcessGroup = None,
        rank: int = 0,
        scatter_size: list[int] = None,
    ):
        """forward."""
        out = linear(x, weight, bias, False)
        if all_reduce:
            if scatter_size is not None:
                from lmdeploy.pytorch.distributed import reduce_scatter_by_tp_sizes
                out = reduce_scatter_by_tp_sizes(out, rank, scatter_size, group=group)
            else:
                dist.all_reduce(out, group=group)
        return out
