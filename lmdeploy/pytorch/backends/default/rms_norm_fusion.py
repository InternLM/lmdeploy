# Copyright (c) OpenMMLab. All rights reserved.
"""Capture-compatible fused RMSNorm entry for Ascend (aclnnRmsNorm).

Why: the NCP decode path decomposed every RMSNorm into a chain of 6-8 tiny
aclnn kernels (Cast / Pow(x,2) / Mean / Add(eps) / Rsqrt / Mul / Mul /
Cast).  The b1 graph-replay profile (gdn_decode_graph_profile.json,
32 steps) shows ~93 Mean kernels per step, with the Pow/Mean/Rsqrt/Mul/
InplaceCopy_Cast families together costing ~4 ms/step of device time at
b1.  ``torch.ops.npu.npu_rms_norm`` fuses each whole chain into one
kernel, keeps fp32 accumulation internally and is ACLGraph/NPUGraph
capture safe (it is a plain aclnn dispatch with no host-side data
dependent control flow).

Semantics preserved (verified by op-level unit tests against the eager
fp32 reference used by M0 Default*Impl):
  y = x * rsqrt(mean(x^2, -1, keepdim) + eps) * weight
The weight (effective gain, e.g. ``weight + 1`` for zero-centered norms)
must be passed explicitly, matching the eager reference; no folding.
"""
import os

import torch

from lmdeploy.pytorch import envs as _envs

# Host-cut candidate (20261223_112111, default ON since 2026-12-23 card0 gate
# keep): skip the no-op ``x.contiguous()`` dispatcher call when ``x`` is
# already contiguous (bit-exact; gate parity proven).
_HOSTCUT_ENABLED = _envs.ncp_mudd_hostcut


def is_npu_tensor(x: torch.Tensor) -> bool:
    return x is not None and x.device.type == 'npu'


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-kernel RMSNorm on NPU; weight dtype must match x dtype.

    Returns a new tensor; inputs are not mutated.  ``x`` need not be
    contiguous (the aclnn op handles the stride requirement via the
    contiguous copy below, which also matches the eager path's behaviour
    of producing contiguous outputs).
    """
    if not _HOSTCUT_ENABLED or not x.is_contiguous():
        x = x.contiguous()
    return torch.ops.npu.npu_rms_norm(x, weight, eps)[0]
