# Copyright (c) OpenMMLab. All rights reserved.

import functools
from abc import abstractmethod

import torch
from packaging import version

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.envs import blocked_fp8_gemm_backend
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import blocked_gemm_fp8, deep_gemm_fp8, quant_fp8, quant_fp8_tma
from lmdeploy.utils import get_logger

from ..blockedf8_modules import LinearBlockedF8BuildSpec, LinearBlockedF8Impl
from .warmup_manager import WarmupMeta, get_warmup_manager

logger = get_logger('lmdeploy')

_GLUON_TRITON_MIN_VERSION = version.parse('3.6.0')
_GLUON_TRITON_MAX_EXCLUSIVE = version.parse('3.8.0')


def _is_supported_gluon_triton_version(triton_version: str) -> bool:
    """Whether the installed Triton has the validated experimental API."""
    try:
        parsed_version = version.parse(triton_version)
    except version.InvalidVersion:
        return False
    return _GLUON_TRITON_MIN_VERSION <= parsed_version < _GLUON_TRITON_MAX_EXCLUSIVE


class CudaLinearBlockedF8Impl(LinearBlockedF8Impl):
    """Common CUDA blocked-FP8 linear lifecycle around a provider GEMM."""

    _is_tm_packed = True

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.float16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = out_dtype
        self.fp8_dtype = fp8_dtype
        self.block_size = block_size

    @abstractmethod
    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        raise NotImplementedError

    def forward(self,
                x,
                weight: torch.Tensor,
                scale: torch.Tensor,
                bias: torch.Tensor | None = None,
                all_reduce: bool = False,
                group: dist.ProcessGroup | None = None,
                rank: int = 0,
                scatter_size: list[int] = None):
        """Quantize, run the selected GEMM, and apply linear postprocessing."""
        x_shape = x.shape
        x = x.flatten(0, -2)
        out = self._gemm(x, weight, scale)

        if bias is not None:
            out += bias
        out = out.unflatten(0, x_shape[:-1])

        if all_reduce:
            if scatter_size is not None:
                out = dist.reduce_scatter_by_tp_sizes(out, rank, scatter_size, group=group)
            else:
                dist.all_reduce(out, group=group)
        return out


class TritonLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """Portable Triton blocked-FP8 linear implementation."""

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        input_quant, input_scale = quant_fp8(x,
                                             self.block_size,
                                             dtype=weight.dtype,
                                             trans_scale=True,
                                             scale_fmt=self.scale_fmt)
        return blocked_gemm_fp8(input_quant, input_scale, weight.t(), scale.t(), out_dtype=x.dtype)


class TmLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """Pre-Ada (SM80/SM86) blocked-FP8 linear via TurboMind W8A16 FP8 GEMM.

    Official ``quant_method="fp8"`` (``weight_block_size=[128, 128]``) models
    cannot run Triton's ``fp8e4nv`` W8A8 kernels on SM < 89. This adapter packs
    raw E4M3 weights and 128x128 FP32 inverse scales into the existing
    TurboMind ``ct_fp8`` (``block_out=128``) BF16-activation W8A16 lane.
    """

    _is_tm_packed = True

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__(in_features, out_features, block_size, out_dtype, fp8_dtype)
        from .tm_quant_modules import TurbomindQuantLinearImpl

        self._tm = TurbomindQuantLinearImpl(
            in_features=in_features,
            out_features=out_features,
            lane='ct_fp8',
            fp8_block_out=block_size,
            dynamic_input=False,
            preferred_dtype=out_dtype,
        )

    @property
    def _published(self) -> bool:
        # Read by BaseModelAgent._has_published_tm_weight to trigger one
        # device-wide sync before retiring handles with retire_sync=False.
        return self._tm._published

    def update_weights(self,
                       weight: torch.Tensor,
                       scale: torch.Tensor,
                       bias: torch.Tensor | None = None,
                       shard_outs: list[int] | None = None):
        """Pack raw E4M3 weight/scale into TurboMind and release GPU raw copy."""
        if shard_outs and len(shard_outs) > 1 and any(s % self.block_size != 0 for s in shard_outs):
            scale_sections = [(s + self.block_size - 1) // self.block_size for s in shard_outs]
            weights = list(weight.split(shard_outs, dim=0))
            scales = list(scale.split(scale_sections, dim=0))
        else:
            weights, scales = [weight], [scale]
        self._tm.update_weights(weights, scales)
        if _envs.tm_keep_cpu_weights():
            return weight.cpu(), scale.cpu(), bias
        return torch.empty_like(weight, device='meta'), torch.empty_like(scale, device='meta'), bias

    def tm_tune_targets(self) -> list[dict]:
        return self._tm.tm_tune_targets()

    def clear_exec_plan_cache(self) -> None:
        self._tm.clear_exec_plan_cache()

    def sleep_release(self, retire_sync: bool = True) -> None:
        self._tm.sleep_release(retire_sync=retire_sync)

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        # Consumes the packed handle stored in self._tm; callers must invoke
        # update_weights() after mutating weight/scale (matching other packed impls).
        return self._tm.forward(x).reshape(x.size(0), self.out_features)


class GluonLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """Hopper Gluon blocked-FP8 linear implementation."""

    _is_tm_packed = True

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__(in_features, out_features, block_size, out_dtype, fp8_dtype)
        from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt

        self._fp8_gemm_nt = fp8_gemm_nt

        warmup_mgr = get_warmup_manager()
        key = f'gluon_blockedfp8_gemm_{in_features}_{out_features}_{block_size}_{out_dtype}_{fp8_dtype}'
        if key not in warmup_mgr:
            warmup_mgr[key] = self.warmup

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        input_quant, input_scale = quant_fp8(x,
                                             self.block_size,
                                             dtype=weight.dtype,
                                             trans_scale=True,
                                             scale_fmt=self.scale_fmt)
        out = x.new_empty((x.size(0), weight.size(0)))
        self._fp8_gemm_nt((input_quant, input_scale), (weight, scale), out, None)
        return out

    def warmup(self, warmup_meta: WarmupMeta):
        """Compile one representative from every reachable M schedule."""
        max_num_tokens = warmup_meta.max_num_tokens
        if max_num_tokens <= 0:
            return

        device = 'cuda'
        k, n = self.in_features, self.out_features
        block_size = self.block_size
        weight = torch.empty(n, k, dtype=self.fp8_dtype, device=device)
        scale = torch.empty(
            ((n + block_size - 1) // block_size, (k + block_size - 1) // block_size),
            dtype=torch.float32,
            device=device,
        )

        # M is dynamic inside each schedule. These values compile only the
        # Python-selected tiny, small, mid, and persistent configurations.
        candidates = (1, 16, 128, 256, 257, max_num_tokens)
        for m in sorted({m for m in candidates if m <= max_num_tokens}):
            inputs = torch.empty(m, k, dtype=self.out_dtype, device=device)
            self._gemm(inputs, weight, scale)


class DeepGemmLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """DeepGEMM blocked-FP8 linear implementation."""

    _is_tm_packed = True

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__(in_features, out_features, block_size, out_dtype, fp8_dtype)
        from lmdeploy.pytorch.third_party.deep_gemm import PDL_ENABLED

        self.pdl_enabled = PDL_ENABLED

        warmup_mgr = get_warmup_manager()
        key = f'deepgemm_blockedfp8_gemm_{in_features}_{out_features}_{block_size}_{out_dtype}_{fp8_dtype}'
        if key not in warmup_mgr:
            warmup_mgr[key] = self.warmup

    def warmup(self, warmup_meta: WarmupMeta):
        """Warm up DeepGEMM specializations up to the configured token cap."""
        import random

        from lmdeploy.pytorch.third_party.deep_gemm import get_m_alignment_for_contiguous_layout

        device = 'cuda'
        max_num_tokens = warmup_meta.max_num_tokens
        alignment = get_m_alignment_for_contiguous_layout()
        range_end = max_num_tokens + alignment - 1
        k, n = self.in_features, self.out_features
        block_size = self.block_size
        weight = torch.empty(n, k, dtype=self.fp8_dtype, device=device)
        scale = torch.empty(
            ((n + block_size - 1) // block_size, (k + block_size - 1) // block_size),
            dtype=torch.float32,
            device=device,
        )
        # Shuffle ranges so ranks might compile different kernels concurrently.
        ranges = list(range(alignment, range_end, alignment))
        random.shuffle(ranges)
        for m in ranges:
            inputs = torch.empty(m, k, dtype=self.out_dtype, device=device)
            self._gemm(inputs, weight, scale)

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        input_quant, input_scale = quant_fp8_tma(x,
                                                 self.block_size,
                                                 dtype=weight.dtype,
                                                 scale_fmt=self.scale_fmt,
                                                 launch_pdl=self.pdl_enabled)
        out = deep_gemm_fp8(input_quant, input_scale, weight, scale, out_dtype=x.dtype)
        return out[:x.size(0)]


class HopperSmallMLinearBlockedF8Impl(DeepGemmLinearBlockedF8Impl):
    """Avoid a padded DeepGEMM tile for the validated small dense-MLP shape."""

    _is_tm_packed = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt

        self._fp8_gemm_nt = fp8_gemm_nt
        manager = get_warmup_manager()
        key = f'small_m_gluon_{self.in_features}_{self.out_features}'
        if key not in manager:
            manager[key] = self._warmup_small

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        if 0 < x.size(0) <= 32 and self.scale_fmt is None:
            return GluonLinearBlockedF8Impl._gemm(self, x, weight, scale)
        return super()._gemm(x, weight, scale)

    def _warmup_small(self, meta: WarmupMeta):
        if meta.max_num_tokens <= 0:
            return
        weight = torch.empty(self.out_features, self.in_features, dtype=self.fp8_dtype, device='cuda')
        scale = torch.empty(self.out_features // 128, self.in_features // 128, device='cuda')
        # The normal DeepGEMM registration handles larger prefills. Warm only
        # the reachable small-M Gluon schedules in this extra registration.
        for m in sorted({min(m, meta.max_num_tokens) for m in (1, 16, 32)}):
            x = torch.empty(m, self.in_features, dtype=self.out_dtype, device='cuda')
            self._gemm(x, weight, scale)


@functools.lru_cache
def _has_deep_gemm() -> bool:
    try:
        import deep_gemm  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


@functools.lru_cache
def _has_gluon() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        import triton

        if not _is_supported_gluon_triton_version(triton.__version__):
            return False
        from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt  # noqa: F401
    except (AttributeError, ImportError):
        return False
    return True


def _supports_deep_gemm(block_size: int, dtype: torch.dtype, fp8_dtype: torch.dtype) -> bool:
    return (_has_deep_gemm() and block_size == 128 and dtype == torch.bfloat16
            and fp8_dtype == torch.float8_e4m3fn)


@functools.lru_cache
def _has_tm_blocked_fp8(device_index: int | None = None) -> bool:
    """Whether the TurboMind W8A16 FP8 lane can serve blocked-FP8 on ``device_index``.

    Strictly gated to SM80..SM87 so SM89/SM90+ never passively import
    ``_turbomind``. Also probes ``FP8Format(block_out=128)`` availability so
    builds or sub-architectures without a matching GEMM family fall back cleanly.
    """
    if not torch.cuda.is_available():
        return False
    idx = torch.cuda.current_device() if device_index is None else device_index
    sm = torch.cuda.get_device_capability(idx)
    if sm < (8, 0) or sm >= (8, 9):
        return False
    try:
        from lmdeploy import turbomind

        if not turbomind.is_available():
            return False
        from lmdeploy.turbomind.linear import get_linear
        from lmdeploy.turbomind.weight_format import FP8Format

        with torch.cuda.device(idx):
            get_linear().get_weight_plan(weight_format=FP8Format(block_out=128), dtype=torch.bfloat16)
        return True
    except Exception:
        return False


def _supports_tm_blocked_fp8(in_features: int, out_features: int, block_size: int, dtype: torch.dtype | None,
                             fp8_dtype: torch.dtype, scale_fmt: str | None) -> bool:
    if not torch.cuda.is_available():
        return False
    return (_has_tm_blocked_fp8(torch.cuda.current_device()) and block_size == 128
            and fp8_dtype == torch.float8_e4m3fn and scale_fmt is None
            and dtype in (None, torch.bfloat16) and in_features % 128 == 0 and out_features % 8 == 0)


def _supports_gluon(in_features: int, out_features: int, block_size: int, dtype: torch.dtype,
                    fp8_dtype: torch.dtype) -> bool:
    return (_has_gluon() and block_size == 128 and dtype == torch.bfloat16
            and fp8_dtype == torch.float8_e4m3fn and in_features % block_size == 0 and out_features % 8 == 0)


def _build_linear_blocked_f8(spec: LinearBlockedF8BuildSpec) -> LinearBlockedF8Impl:
    """Build the requested provider or the best compatible provider."""
    provider = blocked_fp8_gemm_backend

    if provider == 'auto':
        if _supports_deep_gemm(spec.block_size, spec.output_dtype, spec.fp8_dtype):
            impl_cls = DeepGemmLinearBlockedF8Impl
            if (spec.in_features == 4096 and spec.out_features == 24576 and spec.scale_fmt is None
                    and _supports_gluon(spec.in_features, spec.out_features, spec.block_size,
                                        spec.output_dtype, spec.fp8_dtype)):
                impl_cls = HopperSmallMLinearBlockedF8Impl
        elif _supports_gluon(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype, spec.fp8_dtype):
            impl_cls = GluonLinearBlockedF8Impl
        elif _supports_tm_blocked_fp8(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype,
                                      spec.fp8_dtype, spec.scale_fmt):
            impl_cls = TmLinearBlockedF8Impl
        else:
            impl_cls = TritonLinearBlockedF8Impl
    elif provider == 'deepgemm':
        if not _supports_deep_gemm(spec.block_size, spec.output_dtype, spec.fp8_dtype):
            raise RuntimeError('DeepGEMM blocked-FP8 linear was requested but is unavailable or incompatible.')
        impl_cls = DeepGemmLinearBlockedF8Impl
    elif provider == 'gluon':
        if not _supports_gluon(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype, spec.fp8_dtype):
            try:
                import triton
                triton_version = triton.__version__
            except ImportError:
                triton_version = 'not installed'
            raise RuntimeError('Gluon blocked-FP8 linear requires Hopper, BF16 output, FP8 E4M3, block size 128, '
                               'K divisible by 128, N divisible by 8, and Triton '
                               f'>={_GLUON_TRITON_MIN_VERSION},<{_GLUON_TRITON_MAX_EXCLUSIVE} '
                               f'(found {triton_version}).')
        impl_cls = GluonLinearBlockedF8Impl
    else:
        impl_cls = TritonLinearBlockedF8Impl

    logger.debug(f'Build LinearBlockedF8 with {impl_cls.__name__}.')
    impl = impl_cls(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype, spec.fp8_dtype)
    impl.set_scale_fmt(spec.scale_fmt)
    return impl
