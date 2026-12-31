# Copyright (c) OpenMMLab. All rights reserved.
import torch
from packaging.version import InvalidVersion, Version

from lmdeploy.pytorch.backends.default.hc_prepost import DefaultHCPrePostImpl
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce, hc_pre_reduce_norm

try:
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as shifted
except ImportError:
    shifted = None

@torch.compile(dynamic=True, fullgraph=True)
def _widen_and_mean_square(x: torch.Tensor):
    wide = x.float()
    return wide, wide.square().mean(-1, keepdim=True)


@torch.compile(dynamic=True, fullgraph=True)
def _scale_projection(mixes: torch.Tensor, mean_square: torch.Tensor, eps: float):
    return mixes * torch.rsqrt(mean_square + eps)


class TritonHCPrePostImpl(DefaultHCPrePostImpl):

    shifted_mhc_max_tokens = getattr(shifted, 'SHIFTED_MHC_5120_MAX_TOKENS', 48)

    def __init__(self, hc_mult: int, sinkhorn_iters: int, eps: float, enable_deterministic: bool = False):
        from .step_metadata import register_piecewise_graph_impl
        super().__init__(hc_mult, sinkhorn_iters, eps)
        self.enable_deterministic = enable_deterministic
        self._graph_execution = None
        register_piecewise_graph_impl(self)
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
                or manager.build_ctx.enable_deterministic or self.enable_deterministic):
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
        if not x.is_cuda:
            return super().pre(x, mixes, hc_scale, hc_base, out_dtype, norm_weight, norm_eps)
        if (self.hc_mult == 4 and x.is_cuda and x.shape[-2:] == (4, 4096)
                and 0 < x.numel() // (4 * 4096) <= 64
                and x.dtype == out_dtype == torch.bfloat16 and x.is_contiguous()
                and mixes.dtype == torch.float32 and mixes.is_contiguous()
                and norm_weight is not None and norm_weight.dtype == torch.bfloat16
                and norm_weight.shape == (4096,) and norm_weight.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_pre_fused

            return hc_pre_fused(x, mixes, hc_scale, hc_base, norm_weight,
                                self.sinkhorn_iters, self.eps, norm_eps)
        pre, post, comb = self.split_sinkhorn(mixes, hc_scale, hc_base)
        if norm_weight is None:
            y = self.pre_reduce(x, pre, out_dtype)
        else:
            y = hc_pre_reduce_norm(x, pre, self.hc_mult, norm_weight, norm_eps, out_dtype)
        return y, post, comb

    def pre_reduce(self, x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        if not x.is_cuda:
            return super().pre_reduce(x, pre, out_dtype)
        return hc_pre_reduce(x, pre, self.hc_mult, out_dtype=out_dtype)

    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            return super().post_expand(x, residual, post, comb)
        return hc_post_expand(x, residual, post, comb, self.hc_mult)

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not x.is_cuda:
            return super().post_expand_with_fp32(x, residual, post, comb)
        fp32 = torch.empty((*x.shape[:-1], self.hc_mult, x.size(-1)), device=x.device, dtype=torch.float32)
        out = hc_post_expand(x, residual, post, comb, self.hc_mult, out_fp32=fp32)
        return out, fp32

    def supports_shifted_mhc_5120(self, x: torch.Tensor, norm_weight: torch.Tensor) -> bool:
        """Return whether fused TileLang shifted mHC-5120 applies to ``x``."""
        if x.ndim < 3 or norm_weight.dtype != torch.bfloat16 or norm_weight.shape != (x.size(-1), ):
            return False
        hc_mult, dim = x.shape[-2:]
        if hc_mult != self.hc_mult:
            return False
        num_tokens = x.numel() // (hc_mult * dim)
        return self.can_use_shifted_mhc(num_tokens, hc_mult, dim, self.sinkhorn_iters, x.dtype, x.device)

    def split_sinkhorn(self, mixes, hc_scale, hc_base):
        if not mixes.is_cuda:
            return super().split_sinkhorn(mixes, hc_scale, hc_base)
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.sinkhorn_iters, self.eps)

    def supports_shifted_mhc_prefill_fusion(self) -> bool:
        return shifted is not None and not self.enable_deterministic

    def can_use_shifted_mhc(self, num_tokens, hc_mult, dim, sinkhorn_iters, dtype, device) -> bool:
        return self.supports_shifted_mhc_prefill_fusion() and shifted.can_use_shifted_mhc_5120(
            num_tokens, hc_mult, dim, sinkhorn_iters, dtype, device)

    def split_hc_fn_bf16x2(self, fn):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.split_hc_fn_bf16x2(fn)

    def presum_hc_fn(self, fn, hc_mult):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.presum_hc_fn(fn, hc_mult)

    def l0_hc_mixes(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.l0_hc_mixes(*args, **kwargs)

    def hc_mixes_prefill(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.hc_mixes_prefill(*args, **kwargs)

    def hc_post_expand_rms_norm(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.hc_post_expand_rms_norm(*args, **kwargs)

    def hc_post_expand_aux_mean(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.hc_post_expand_aux_mean(*args, **kwargs)

    def shifted_post_proj_norm(self, out, residual, prev_pre, prev_post, prev_comb, next_hc_fn, next_hc_scale,
                               next_hc_base, norm_weight, rms_norm_eps, hc_eps=None):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.shifted_mhc_post_proj_norm(
                out, residual, prev_pre, prev_post, prev_comb, next_hc_fn, next_hc_scale, next_hc_base,
                norm_weight, rms_norm_eps=rms_norm_eps, hc_eps=self.eps if hc_eps is None else hc_eps)

    def warmup_shifted_mhc_5120(self, device, rms_norm_eps=1e-20):
        if self.supports_shifted_mhc_prefill_fusion():
            shifted.warmup_shifted_mhc_5120(device, rms_norm_eps=rms_norm_eps, hc_eps=self.eps)

    def warmup_shifted_mhc(self, device, rms_norm_eps=1e-20, dim=5120):
        if dim == 5120 and self.supports_shifted_mhc_prefill_fusion():
            self.warmup_shifted_mhc_5120(device, rms_norm_eps)
            shifted.warmup_mhc_prefill(device)
