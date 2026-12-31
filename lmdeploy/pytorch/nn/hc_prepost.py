# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.hc_prepost import HCPrePostBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context

# Between sublayers, keep either a rounded FP32 copy or the inputs of a deferred Post.
DeferredPost = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
HcState = torch.Tensor | DeferredPost | None


@torch.compile(dynamic=True)
def _cast_fp32(x: torch.Tensor) -> torch.Tensor:
    """Vectorize the large HC input conversion without changing reductions."""
    return x.float()


class HcPrePost(nn.Module):
    """Hyper-connection Pre, Post and normalized decode boundaries."""

    def __init__(self, hc_mult: int, sinkhorn_iters: int = 20, eps: float = 1e-6, *, avoid_gemv: bool = False):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self.avoid_gemv = avoid_gemv
        deterministic = get_build_model_context().enable_deterministic
        self.fused_decode = envs.fused_mhc_decode and not deterministic
        self.impl = get_backend().build_op(
            HCPrePostBuildSpec(hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, eps=eps),
            enable_deterministic=deterministic,
        )

    def can_fuse_decode(self, x: torch.Tensor, norm_weight: torch.Tensor, is_decoding: bool) -> bool:
        return self.fused_decode and is_decoding and self.impl.supports_fused_decode(x, norm_weight)

    def can_fuse_prefill(self, x: torch.Tensor) -> bool:
        return self.impl.supports_fused_prefill(x)

    def pre_with_norm(self, x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
                      norm: nn.Module, hc_state: HcState = None, projection_weight: torch.Tensor | None = None,
                      *, separate_norm: bool = False):
        """Consume the preceding Post and return residual, normalized input,
        Post and Comb."""
        if isinstance(hc_state, tuple):
            out = self.impl.fused_post_pre(x, *hc_state, fn, scale, base, norm.weight, norm.eps)
            if out is not None:
                return out
            # A deferred large Post can still fall back for strided inputs.
            x = self.post_expand(x, *hc_state)
            hc_state = None
        out, post, comb = self.pre(x, fn, scale, base, norm.eps, norm_weight=None if separate_norm else norm.weight,
                                   x_fp32=hc_state, projection_weight=projection_weight)
        if separate_norm:
            out = norm(out)
        return x, out, post, comb

    def post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
             prepare_fp32: bool = False, defer: bool = False) -> tuple[torch.Tensor, HcState]:
        if defer:
            return x, (residual, post, comb)
        if prepare_fp32:
            return self.post_expand_with_fp32(x, residual, post, comb)
        return self.post_expand(x, residual, post, comb), None

    def prepare_projection_weight(self, weight: torch.Tensor) -> torch.Tensor | None:
        return self.impl.prepare_projection_weight(weight)

    def pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_eps: float,
        norm_weight: torch.Tensor | None = None,
        x_fp32: torch.Tensor | None = None,
        projection_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from lmdeploy.pytorch.nn.norm import rms_scale
        hidden_states, dtype = x, x.dtype
        if x_fp32 is not None:
            assert x_fp32.shape == x.shape and x_fp32.dtype == torch.float32
        x = x.flatten(2)
        if x_fp32 is None and x.device.type == 'cuda' and x.size(1) >= 8192:
            mixes = self.impl.try_prefill_mixes(x, hc_fn, norm_eps)
            if mixes is not None:
                return self.impl.pre(hidden_states, mixes, hc_scale, hc_base, dtype,
                                     norm_weight=norm_weight, norm_eps=norm_eps)
        # Long prefills amortize the additional compiled-call overhead.
        if x_fp32 is not None:
            x = x_fp32.flatten(2)
        else:
            use_compiled = x.device.type == 'cuda' and x.is_contiguous() and x.size(0) * x.size(1) >= 8192
            x = _cast_fp32(x) if use_compiled else x.float()
        single_token = x.size(0) == 1 and x.size(1) == 1
        mixes = None
        if projection_weight is not None and (not single_token or self.avoid_gemv):
            mixes = self.impl.try_project_mixes(x, projection_weight)
        if mixes is None:
            if self.avoid_gemv and single_token:
                # Single-token decode otherwise selects GEMV, whose reduction
                # order can differ from multi-token speculative verification.
                mixes = F.linear(F.pad(x, (0, 0, 0, 1)), hc_fn)[:, :1].contiguous()
            else:
                mixes = F.linear(x, hc_fn)
        scaled_mixes = self.impl.try_scale_mixes(mixes, x, norm_eps)
        if scaled_mixes is not None:
            mixes = scaled_mixes
        else:
            mixes = rms_scale(mixes, x, eps=norm_eps)
        return self.impl.pre(hidden_states, mixes, hc_scale, hc_base, dtype,
                             norm_weight=norm_weight, norm_eps=norm_eps)

    def hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute shifted hyper-connection ``(pre, post, comb)`` mixes."""
        from lmdeploy.pytorch.nn.norm import rms_scale

        x_flat = x.flatten(2)
        if x_flat.is_contiguous() and x_flat.size(0) * x_flat.size(1) >= 8192:
            x_flat = _cast_fp32(x_flat)
        else:
            x_flat = x_flat.float()
        mixes = F.linear(x_flat, hc_fn)
        scaled_mixes = self.impl.try_scale_mixes(mixes, x_flat, norm_eps)
        mixes = scaled_mixes if scaled_mixes is not None else rms_scale(mixes, x_flat, eps=norm_eps)
        return self.impl.split_sinkhorn(mixes, hc_scale, hc_base)

    def pre_reduce(self, x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return self.impl.pre_reduce(x, pre, out_dtype)

    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        return self.impl.post_expand(x, residual, post, comb)

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.impl.post_expand_with_fp32(x, residual, post, comb)
