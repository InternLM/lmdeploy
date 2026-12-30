# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from .base import BuildSpec


class HCPrePostImpl(ABC):
    """Backend interface for DeepSeek-V4 hyper-connection reductions."""

    shifted_mhc_max_tokens = 48

    @abstractmethod
    def split_sinkhorn(self, mixes, hc_scale, hc_base):
        """Return collapse, expansion and residual mixing coefficients."""
        raise NotImplementedError

    def can_use_shifted_mhc(self, num_tokens, hc_mult, dim, sinkhorn_iters, dtype, device) -> bool:
        return False

    def supports_shifted_mhc_prefill_fusion(self) -> bool:
        return False

    def split_hc_fn_bf16x2(self, fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None

    def presum_hc_fn(self, fn: torch.Tensor, hc_mult: int) -> torch.Tensor | None:
        return None

    def l0_hc_mixes(self, *args, **kwargs):
        return None

    def hc_mixes_prefill(self, *args, **kwargs):
        return None

    def hc_post_expand_rms_norm(self, *args, **kwargs):
        return None

    def hc_post_expand_aux_mean(self, *args, **kwargs):
        return None

    def shifted_post_proj_norm(self, out, residual, prev_pre, prev_post, prev_comb, next_hc_fn, next_hc_scale,
                               next_hc_base, norm_weight, rms_norm_eps, hc_eps=None):
        return None

    def warmup_shifted_mhc_5120(self, device, rms_norm_eps=1e-20) -> None:
        """Prepare optional shifted mHC-5120 decode kernels."""

    def warmup_shifted_mhc(self, device, rms_norm_eps=1e-20, dim=5120) -> None:
        """Prepare optional shifted mHC kernels."""

    def supports_fused_decode(self, x: torch.Tensor, norm_weight: torch.Tensor) -> bool:
        return False

    def supports_fused_prefill(self, x: torch.Tensor) -> bool:
        return False

    def fused_post_pre(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                       fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor,
                       norm_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Consume the previous Post inputs and produce the normalized next
        Pre.

        Return None to materialize a deferred Post separately.
        """
        raise NotImplementedError

    def try_prefill_mixes(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
        """Optionally project and RMS-scale a complete prefill."""
        return None

    def prepare_projection_weight(self, weight: torch.Tensor) -> torch.Tensor | None:
        """Prepare an optional projection layout after loading model
        weights."""
        return None

    def try_project_mixes(self, x_fp32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        """Project with a prepared backend layout, or use the ordinary
        linear."""
        return None

    def try_scale_mixes(self, mixes: torch.Tensor, x_fp32: torch.Tensor, eps: float) -> torch.Tensor | None:
        """Optionally fuse projection scaling; return None for the existing RMS
        path."""
        return None

    @abstractmethod
    def pre(
        self,
        x: torch.Tensor,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        out_dtype: torch.dtype,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run sinkhorn and reduce HC states from ``[..., hc, dim]`` to ``[...,
        dim]``, optionally followed by RMSNorm after the output-dtype cast."""
        raise NotImplementedError

    @abstractmethod
    def pre_reduce(self, x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Reduce HC hidden states from ``[..., hc, dim]`` to ``[...,
        dim]``."""
        raise NotImplementedError

    @abstractmethod
    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        """Expand one hidden state back to ``[..., hc, dim]``."""
        raise NotImplementedError

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Also prepare the rounded output for the next FP32 HC projection."""
        out = self.post_expand(x, residual, post, comb)
        return out, out.float()


@dataclass(frozen=True)
class HCPrePostBuildSpec(BuildSpec[HCPrePostImpl]):
    """Immutable requirements for DeepSeek-V4 hyper-connection kernels."""

    hc_mult: int
    sinkhorn_iters: int
    eps: float
