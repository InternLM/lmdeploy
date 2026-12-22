# Copyright (c) OpenMMLab. All rights reserved.
"""Capture-compatible fused RMSNorm entry for Ascend (aclnnRmsNorm).

Why: the NCP decode path decomposed every RMSNorm into a chain of 6-8 tiny
aclnn kernels (Cast / Pow(x,2) / Mean / Add(eps) / Rsqrt / Mul / Mul /
Cast). In the b1 graph-replay profile (32 steps) that amounted to ~93 Mean
kernels per step, with the Pow/Mean/Rsqrt/Mul/InplaceCopy_Cast families
together costing ~4 ms/step of device time at b1. ``torch.ops.npu.npu_rms_norm``
fuses each whole chain into one kernel, keeps fp32 accumulation internally
and is ACLGraph/NPUGraph capture safe (it is a plain aclnn dispatch with no
host-side data dependent control flow).

Semantics preserved (verified by op-level unit tests against the eager
fp32 reference used by the Default*Impl implementations):
  y = x * rsqrt(mean(x^2, -1, keepdim) + eps) * weight
The weight (effective gain, e.g. ``weight + 1`` for zero-centered norms)
must be passed explicitly, matching the eager reference; no folding.
"""
import torch


def is_npu_tensor(x: torch.Tensor) -> bool:
    return x is not None and x.device.type == 'npu'


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-kernel RMSNorm on NPU; weight dtype must match x dtype.

    Returns a new tensor; inputs are not mutated. ``x.contiguous()`` matches
    the aclnn op's last-dim-contiguous requirement and also matches the
    eager path's behaviour of producing contiguous outputs.
    """
    return torch.ops.npu.npu_rms_norm(x.contiguous(), weight, eps)[0]
