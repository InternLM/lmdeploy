# Copyright (c) OpenMMLab. All rights reserved.
import torch
from packaging.version import InvalidVersion, Version

from lmdeploy.pytorch.backends.hc_prepost import HCPrePostImpl
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce, hc_pre_reduce_norm


@torch.compile(dynamic=True, fullgraph=True)
def _widen_and_mean_square(x: torch.Tensor):
    wide = x.float()
    return wide, wide.square().mean(-1, keepdim=True)


@torch.compile(dynamic=True, fullgraph=True)
def _scale_projection(mixes: torch.Tensor, mean_square: torch.Tensor, eps: float):
    return mixes * torch.rsqrt(mean_square + eps)


class TritonHCPrePostImpl(HCPrePostImpl):

    def __init__(self, hc_mult: int, sinkhorn_iters: int, eps: float):
        from .step_metadata import register_piecewise_graph_impl
        self._graph_execution = None
        register_piecewise_graph_impl(self)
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

    def supports_fused_prefill(self, x: torch.Tensor) -> bool:
        if self._graph_execution is None or x.shape != (1, 8192, 4, 4096) or not x.is_contiguous():
            return False
        # The contraction order of the vectorized Post and the reduction
        # layout of the compiled Pre are specific to this SM90 toolchain.
        import triton
        return (torch.__version__ == '2.12.1+cu130' and triton.__version__ == '3.7.1'
                and self._can_project_prefill(x.flatten(2)))

    def fused_post_pre(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                       fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor,
                       norm_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if x.shape == (1, 8192, 4096):
            if (not self.supports_fused_prefill(residual) or fn.shape != (24, 16384) or fn.dtype != torch.float32
                    or not fn.is_contiguous() or fn.device != x.device):
                return None
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_prefill import hc_post_prefill

            prepared = hc_post_prefill(x, residual, post, comb)
            if prepared is None:
                return None
            state, wide, mean_square = prepared
            mixes = _scale_projection(torch.nn.functional.linear(wide, fn), mean_square, norm_eps)
            y, post, comb = self.pre(state, mixes, scale, base, x.dtype, norm_weight, norm_eps)
            return state, y, post, comb

        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_pre import hc_post_pre

        return hc_post_pre(x, residual, post, comb, fn, scale, base, norm_weight, self.sinkhorn_iters,
                           self.eps, norm_eps)

    def supports_piecewise_cuda_graph(self) -> bool:
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        from lmdeploy.pytorch.distributed import get_dist_manager

        from .graph_runner.piecewise import get_piecewise_graph_execution
        dist = get_dist_manager().current_context().dist_config
        if self.hc_mult == 4 and (dist.dp, dist.attn_tp, dist.ep) == (8, 1, 8):
            self._graph_execution = get_piecewise_graph_execution

    def _can_project_prefill(self, x: torch.Tensor) -> bool:
        # Only the exact large prefill is warmed and captured with this reduction.
        execution = self._graph_execution() if self._graph_execution is not None else None
        if (execution is None or execution.raw_tokens != 8192 or execution.token_bucket != 8192
                or x.shape != (1, 8192, 16384) or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or not x.is_cuda or torch.backends.cuda.matmul.allow_tf32
                or torch.cuda.get_device_capability(x.device) != (9, 0)):
            return False
        from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
        manager = get_step_ctx_manager()
        if (manager is None or manager.build_ctx.moe_backend != 'deepgemm_mega_moe'
                or manager.build_ctx.enable_deterministic):
            return False
        ctx = manager.current_context()
        return ctx is not None and not ctx.is_decoding and ctx.cache_config.dflash2_piecewise

    def try_prefill_mixes(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
        if (not self._can_project_prefill(x) or weight.shape != (24, 16384) or weight.dtype != torch.float32
                or not weight.is_contiguous() or weight.device != x.device):
            return None
        # Keep the rounded post, FP32 GEMM shape and weight layout. The mean
        # square is available before GEMM without rereading the FP32 input.
        wide, mean_square = _widen_and_mean_square(x)
        return _scale_projection(torch.nn.functional.linear(wide, weight), mean_square, eps)

    def prepare_projection_weight(self, weight: torch.Tensor) -> torch.Tensor | None:
        if (self.hc_mult == 4 and weight.is_cuda
                and weight.shape == (24, 16384) and weight.dtype == torch.float32):
            return weight.t().contiguous()
        return None

    def try_project_mixes(self, x_fp32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        if (self.hc_mult == 4 and x_fp32.is_cuda and x_fp32.ndim == 3
                and x_fp32.shape[0] == 1 and 0 < x_fp32.shape[1] <= 32
                and x_fp32.shape[2] == 16384 and weight.shape == (16384, 24)
                and x_fp32.dtype == weight.dtype == torch.float32
                and x_fp32.is_contiguous() and weight.is_contiguous()
                and x_fp32.device == weight.device
                and not torch.backends.cuda.matmul.allow_tf32):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_project_mixes

            return hc_project_mixes(x_fp32, weight)
        return None

    def try_scale_mixes(self, mixes: torch.Tensor, x_fp32: torch.Tensor, eps: float) -> torch.Tensor | None:
        if (self._gluon and x_fp32.is_cuda and x_fp32.ndim == 3 and x_fp32.shape[0] == 1
                and 0 < x_fp32.shape[1] <= 64 and x_fp32.shape[2] == 16384
                and mixes.shape == (*x_fp32.shape[:-1], 24)
                and mixes.dtype == x_fp32.dtype == torch.float32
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
        if (self.hc_mult == 4 and x.is_cuda and x.shape[-2:] == (4, 4096)
                and 0 < x.numel() // (4 * 4096) <= 64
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
        return hc_pre_reduce(x, pre, self.hc_mult, out_dtype=out_dtype)

    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        return hc_post_expand(x, residual, post, comb, self.hc_mult)

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fp32 = torch.empty((*x.shape[:-1], self.hc_mult, x.size(-1)), device=x.device, dtype=torch.float32)
        out = hc_post_expand(x, residual, post, comb, self.hc_mult, out_fp32=fp32)
        return out, fp32
