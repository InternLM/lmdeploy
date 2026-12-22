# Copyright (c) OpenMMLab. All rights reserved.
"""Token-major projections around GLM-5.3 sparse attention."""

import torch


def transpose_bmm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Run the Ascend token-major BMM for supported Prefill operands."""
    if (x.device.type != 'npu' or x.dtype not in (torch.bfloat16, torch.float16)
            or x.ndim != 3 or not 0 < x.size(0) < 65536 or x.stride(-1) != 1
            or weight.dtype != x.dtype or not weight.is_contiguous() or weight.device != x.device
            or weight.ndim != 3 or weight.shape[:2] != x.shape[1:]):
        return None

    import torch_npu

    op = getattr(torch_npu, 'npu_transpose_batchmatmul', None)
    if op is None:
        return None
    return op(x, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
