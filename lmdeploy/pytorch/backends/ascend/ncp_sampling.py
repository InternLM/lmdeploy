# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend NCP V2 sampling: fused top-k/top-p filter + Triton categorical sample.

The default backend implements seeded Gumbel-max noise in pure PyTorch
(~130 ms per decode step at batch 1 with NCP's 248,320-token vocabulary).
On Ascend, replace it with the native fused top-k/top-p operator and the
vllm-ascend Triton categorical sampler (distribution-equivalent to Gumbel-max,
seeded and deterministic per request), mirroring vllm-ascend's own NPU fix.

Contract notes (reviewed):
- Sampling is deterministic on Ascend but uses Philox + ``categorical_sample``
  instead of the CUDA/Default Murmur3 Gumbel-max draw, so fixed-seed token
  vectors intentionally diverge across backends (0/8 token match against
  CUDA/Default fixed-seed vectors). Add an opt-in V2 Murmur3 parity mode if
  exact cross-backend vector tests are required.
- ``torch_npu.npu_top_k_top_p`` expects FP32 logits; passing BF16 shifts the
  top-p mask (e.g. p=0.6 by ~380 tokens). ``filter_top_k_top_p`` therefore
  requires the fp32 path from ``apply_temperature`` / caller.
- On CANN < 9.1, restrict ``k > 1024`` (older ``npu_top_k_top_p`` range).
"""
import torch

from ..default.ncp_sampling import DefaultNCPSamplingImpl


class AscendNCPSamplingImpl(DefaultNCPSamplingImpl):
    """Ascend implementation of the NCP V2 temperature/filter/sampler contract."""

    def filter_top_k_top_p(self, scores: torch.Tensor, k: torch.Tensor | None,
                           p: torch.Tensor | None) -> torch.Tensor:
        if k is None and p is None:
            return scores
        import torch_npu

        k_i32 = None if k is None else k.to(torch.int32).contiguous()
        p_cast = None if p is None else p.to(scores.dtype).contiguous()
        return torch_npu.npu_top_k_top_p(scores, k=k_i32, p=p_cast)

    def sample_gumbel(self, scores: torch.Tensor, seeds: torch.Tensor,
                      offsets: torch.Tensor) -> torch.Tensor:
        try:
            from lmdeploy.pytorch.kernels.ascend.triton_ops.categorical_sample import (
                categorical_sample,
            )
        except Exception:
            return super().sample_gumbel(scores, seeds, offsets)
        rows = scores.size(0)
        if rows == 0:
            return torch.empty(0, dtype=torch.int64, device=scores.device)
        mapping = torch.arange(rows, device=scores.device, dtype=torch.int64)
        # Temperature scaling is applied earlier by apply_temperature(); a
        # non-zero temperature here only selects random (non-greedy) rows.
        temperature = torch.ones(rows, device=scores.device, dtype=torch.float32)
        pos = (offsets.to(device=scores.device, dtype=torch.int64) - 1).contiguous()
        return categorical_sample(
            scores,
            mapping,
            temperature,
            seeds.to(device=scores.device, dtype=torch.int64).contiguous(),
            pos,
            False,
            False,
        )
