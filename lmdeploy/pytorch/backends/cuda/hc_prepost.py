# Copyright (c) OpenMMLab. All rights reserved.
import torch
from packaging.version import InvalidVersion, Version

from lmdeploy.pytorch.backends.hc_prepost import HCPrePostImpl
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce, hc_pre_reduce_norm


class TritonHCPrePostImpl(HCPrePostImpl):
    """CUDA pre- and post-mixing operators for hyper-connected residual
    streams."""
    def __init__(self, hc_mult: int, sinkhorn_iters: int, eps: float):
        from .batch_invariant import is_batch_invariant_policy_enabled
        self.batch_invariant = is_batch_invariant_policy_enabled()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        import triton
        try:
            self._gluon = Version('3.6.0') <= Version(triton.__version__) < Version('3.8.0')
        except InvalidVersion:
            self._gluon = False

    def supports_fused_decode(self, x: torch.Tensor, norm_weight: torch.Tensor) -> bool:
        if not (x.is_cuda and torch.version.cuda is not None and x.ndim == 4 and self.hc_mult == x.size(2) == 4):
            return False
        rows = x.size(0) * x.size(1)
        # GLM verifies six positions per request with five MTP drafts.
        supported = ((0 < rows <= 32 and x.size(3) in (4096, 7168))
                     or (32 < rows <= 96 and x.size(3) == 4096 and x.is_contiguous()))
        return (supported
                and norm_weight.shape == (x.size(3),) and x.dtype == norm_weight.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(x.device)[0] == 9)

    def fused_post_pre(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                       fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor,
                       norm_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse the previous post-mix with the following normalized pre-mix."""
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_pre import hc_post_pre

        return hc_post_pre(x, residual, post, comb, fn, scale, base, norm_weight, self.sinkhorn_iters,
                           self.eps, norm_eps)

    def prepare_projection_weight(self, weight: torch.Tensor) -> torch.Tensor | None:
        """Transpose a supported FP32 projection weight once, outside the token
        loop."""
        if (self.hc_mult == 4 and weight.is_cuda
                and weight.shape == (24, 16384) and weight.dtype == torch.float32):
            return weight.t().contiguous()
        return None

    def try_project_mixes(self, x_fp32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        # Do not switch the projection reduction tree at 33 rows in invariant mode.
        """Project mixing coefficients, or return None when the specialized
        layout does not apply."""
        input_dtype_supported = (x_fp32.dtype == torch.float32 or
                                 (self.batch_invariant and self._gluon and x_fp32.dtype == torch.bfloat16))
        if (self.hc_mult == 4 and x_fp32.is_cuda and x_fp32.ndim == 3
                and x_fp32.shape[0] == 1 and x_fp32.shape[1] > 0
                and (self.batch_invariant or x_fp32.shape[1] <= 32)
                and x_fp32.shape[2] == 16384 and weight.shape == (16384, 24)
                and input_dtype_supported and weight.dtype == torch.float32
                and x_fp32.is_contiguous() and weight.is_contiguous()
                and x_fp32.device == weight.device
                and not torch.backends.cuda.matmul.allow_tf32):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_project_mixes

            return hc_project_mixes(x_fp32, weight)
        return None

    def try_scale_mixes(self, mixes: torch.Tensor, x_fp32: torch.Tensor, eps: float) -> torch.Tensor | None:
        """Scale projected coefficients on supported shapes; return None for
        the reference path."""
        input_dtype_supported = (x_fp32.dtype == torch.float32 or
                                 (self.batch_invariant and x_fp32.dtype == torch.bfloat16))
        if (self._gluon and x_fp32.is_cuda and x_fp32.ndim == 3 and x_fp32.shape[0] == 1
                and x_fp32.shape[1] > 0 and (self.batch_invariant or x_fp32.shape[1] <= 64)
                and x_fp32.shape[2] == 16384
                and mixes.shape == (*x_fp32.shape[:-1], 24)
                and mixes.dtype == torch.float32 and input_dtype_supported
                and mixes.is_contiguous() and x_fp32.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_scale_mixes

            return hc_scale_mixes(mixes, x_fp32, eps)
        return None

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
        """Turn projected mixing logits into pre, post and residual-combination
        coefficients."""
        if (self.hc_mult == 4 and x.is_cuda and x.shape[-2:] == (4, 4096)
                and 0 < x.numel() // (4 * 4096) <= 512
                and x.dtype == out_dtype == torch.bfloat16 and x.is_contiguous()
                and mixes.dtype == torch.float32 and mixes.is_contiguous()
                and norm_weight is not None and norm_weight.dtype == torch.bfloat16
                and norm_weight.shape == (4096,) and norm_weight.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_pre_fused

            return hc_pre_fused(x, mixes, hc_scale, hc_base, norm_weight,
                                self.sinkhorn_iters, self.eps, norm_eps)
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
        pre, post, comb = hc_split_sinkhorn(
            mixes, hc_scale, hc_base, self.hc_mult, self.sinkhorn_iters, self.eps)
        if norm_weight is None:
            y = self.pre_reduce(x, pre, out_dtype)
        else:
            y = hc_pre_reduce_norm(x, pre, self.hc_mult, norm_weight, norm_eps, out_dtype)
        return y, post, comb

    def pre_reduce(self, x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Collapse residual streams using the pre-mix coefficients and
        requested output dtype."""
        return hc_pre_reduce(x, pre, self.hc_mult, out_dtype=out_dtype)

    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        """Expand the layer output back into the residual streams."""
        return hc_post_expand(x, residual, post, comb, self.hc_mult)

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expanded residuals together with the FP32 values needed by
        the next projection."""
        fp32 = torch.empty((*x.shape[:-1], self.hc_mult, x.size(-1)), device=x.device, dtype=torch.float32)
        out = hc_post_expand(x, residual, post, comb, self.hc_mult, out_fp32=fp32)
        return out, fp32
