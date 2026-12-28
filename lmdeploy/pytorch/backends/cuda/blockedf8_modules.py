# Copyright (c) OpenMMLab. All rights reserved.

import functools
import os
from abc import abstractmethod

import torch
from packaging import version

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.envs import blocked_fp8_gemm_backend
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import blocked_gemm_fp8, deep_gemm_fp8, quant_fp8, quant_fp8_tma
from lmdeploy.utils import get_logger

from ..blockedf8_modules import LinearBlockedF8BuildSpec, LinearBlockedF8Impl, V41GroupedWoAImpl
from .warmup_manager import WarmupMeta, get_warmup_manager

logger = get_logger('lmdeploy')

_GLUON_TRITON_MIN_VERSION = version.parse('3.6.0')
_GLUON_TRITON_MAX_VERSION = version.parse('3.8.0')


def _is_supported_gluon_triton_version(triton_version: str) -> bool:
    """Whether the installed Triton has the validated experimental API."""
    try:
        parsed_version = version.parse(triton_version)
    except version.InvalidVersion:
        return False
    return _GLUON_TRITON_MIN_VERSION <= parsed_version <= _GLUON_TRITON_MAX_VERSION


class CudaLinearBlockedF8Impl(LinearBlockedF8Impl):
    """Common CUDA blocked-FP8 linear lifecycle around a provider GEMM."""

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
        if x.size(0) == 0:
            out = x.new_empty((0, weight.size(0)), dtype=self.out_dtype)
        else:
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


class Block32BF16DequantLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """Block-32 FP8 linear that caches a BF16 dequantized weight in update_weights().

    Canonical FP8 weights and float32 scales remain owned by the module so
    online weight updates refresh cleanly without precision loss. The derived
    BF16 weight is non-persistent and released when the module moves off CUDA
    (e.g. during sleep).

    LMDEPLOY_V41_B32_FP8_MIN_TOKENS is experimental and off by default (0).
    Above the configured threshold eager execution can round activations to
    FP8. Graph capture keeps the BF16 path, so numerics and top-k may differ.
    Leave it disabled when comparing eager and captured inference.
    """

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn,
                 enable_deterministic: bool = False):
        super().__init__(in_features, out_features, block_size, out_dtype, fp8_dtype)
        self.enable_deterministic = bool(enable_deterministic)
        self._bf16_weight: torch.Tensor | None = None
        self._packed_w: torch.Tensor | None = None
        self._packed_s: torch.Tensor | None = None
        self._gemv_counters: torch.Tensor | None = None
        self._needs_refresh: bool = False
        self._gemv_mod = None
        self._cute_gemv_mod = None
        # A/B only. Group-32 activation quantization changes rounding, and
        # scaling every K=32 MMA may lose to the cached BF16 cuBLAS path.
        self._fp8_min_tokens = int(os.environ.get('LMDEPLOY_V41_B32_FP8_MIN_TOKENS', '0'))

    def _get_gemv_module(self):
        if self._gemv_mod is None:
            from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8
            self._gemv_mod = blocked_gemv_fp8
        return self._gemv_mod

    def _get_cute_gemv_module(self):
        if self._cute_gemv_mod is None:
            from lmdeploy.pytorch.kernels.cuda import v41_mxfp8_gemv
            self._cute_gemv_mod = v41_mxfp8_gemv
        return self._cute_gemv_mod

    def _dequantize(self, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        out_features, in_features = weight.shape
        scale_rows, scale_cols = scale.shape
        bs = self.block_size
        aligned_out = scale_rows * bs
        aligned_in = scale_cols * bs
        if out_features == aligned_out and in_features == aligned_in:
            w = weight.reshape(scale_rows, bs, scale_cols, bs)
        else:
            w = weight.new_zeros((aligned_out, aligned_in))
            w[:out_features, :in_features].copy_(weight)
            w = w.reshape(scale_rows, bs, scale_cols, bs)
        dequant = (w.float() * scale.float()[:, None, :, None]).reshape(aligned_out, aligned_in)
        if out_features != aligned_out or in_features != aligned_in:
            dequant = dequant[:out_features, :in_features].contiguous()
        target_dtype = self.out_dtype if self.out_dtype is not None else torch.bfloat16
        return dequant.to(target_dtype)

    def _clear_packed_gemv(self):
        self._packed_w = None
        self._packed_s = None
        self._gemv_counters = None

    def update_weights(self, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        if weight.device.type == 'meta':
            self._bf16_weight = None
            self._clear_packed_gemv()
            self._needs_refresh = False
        else:
            # Allocate/update cached buffers outside InferenceMode so later online
            # RL weight updates outside torch.inference_mode() can refresh in-place.
            with torch.inference_mode(False), torch.no_grad():
                dequant = self._dequantize(weight, scale)
                if (self._bf16_weight is not None and not self._bf16_weight.is_inference()
                        and self._bf16_weight.shape == dequant.shape and self._bf16_weight.dtype == dequant.dtype
                        and self._bf16_weight.device == dequant.device):
                    self._bf16_weight.copy_(dequant)
                else:
                    self._bf16_weight = dequant
                self._needs_refresh = False
                if (not self.enable_deterministic and weight.is_cuda and self.block_size == 32
                        and self.out_dtype in (None, torch.bfloat16) and weight.dtype == torch.float8_e4m3fn):
                    cute_mod = self._get_cute_gemv_module()
                    packed = None
                    if cute_mod.is_cute_mxfp8_gemv_enabled() and cute_mod.is_cute_mxfp8_gemv_available(weight.device):
                        packed = cute_mod.pack_mxfp8_weight(weight.data, scale.data)
                    if packed is not None:
                        new_w, new_s = packed
                        if (self._packed_w is not None and self._packed_s is not None
                                and not self._packed_w.is_inference() and not self._packed_s.is_inference()
                                and self._packed_w.shape == new_w.shape and self._packed_w.device == new_w.device
                                and self._packed_s.shape == new_s.shape and self._packed_s.device == new_s.device):
                            # Pointer-stable in-place refresh for captured CUDA graphs.
                            self._packed_w.copy_(new_w)
                            self._packed_s.copy_(new_s)
                            if self._gemv_counters is not None and not self._gemv_counters.is_inference():
                                self._gemv_counters.zero_()
                            else:
                                self._gemv_counters = cute_mod.alloc_gemv_counters(self._packed_w)
                        else:
                            self._packed_w = new_w
                            self._packed_s = new_s
                            self._gemv_counters = cute_mod.alloc_gemv_counters(new_w)
                        n, k = weight.shape
                        cute_mod.warmup_cute_mxfp8_gemv(
                            n, k, weight.device, default_max_m=cute_mod.get_dense_mxfp8_gemv_max_m(n, k),
                        )
                        if scale.dtype == torch.float32:
                            self._get_gemv_module().warmup_fp8_b32_gemv(weight.device)
                    else:
                        self._clear_packed_gemv()
                        if scale.dtype == torch.float32:
                            self._get_gemv_module().warmup_fp8_b32_gemv(weight.device)
                else:
                    self._clear_packed_gemv()
        return weight, scale, bias

    def release_weights(self):
        """Drop cached BF16 and packed GEMV weights (e.g. on sleep offload)."""
        if self._bf16_weight is not None or self._packed_w is not None:
            self._needs_refresh = True
        self._bf16_weight = None
        self._clear_packed_gemv()

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        if not self.enable_deterministic and self.block_size == 32 and self.out_dtype in (None, torch.bfloat16):
            rows = x.size(0)
            if (0 < self._fp8_min_tokens <= rows and x.is_cuda and x.dtype == torch.bfloat16
                    and weight.dtype == torch.float8_e4m3fn and weight.size(1) % 32 == weight.size(0) % 32 == 0
                    and scale.dtype == torch.float32 and scale.shape == (weight.size(0) // 32, weight.size(1) // 32)
                    and not torch.cuda.is_current_stream_capturing()):
                xq, xs = quant_fp8(x, 32, dtype=weight.dtype, trans_scale=True, scale_fmt='ue8m0')
                return blocked_gemm_fp8(xq, xs, weight.t(), scale.t(), out_dtype=x.dtype)
            gemv_mod = self._get_gemv_module()
            # On H200, CUDA fp8_b32_gemv wins at M=1 (15-23% faster than CuTe).
            # The CuTe-to-cuBLAS crossover depends on the local weight size.
            if rows == 1:
                gemv_out = gemv_mod.try_fp8_b32_gemv(x, weight, scale)
                if gemv_out is not None:
                    return gemv_out
            if self._packed_w is not None and self._packed_s is not None:
                cute_mod = self._get_cute_gemv_module()
                gemv_out = cute_mod.try_cute_mxfp8_gemv(
                    x, self._packed_w, self._packed_s, counters=self._gemv_counters,
                    max_m=cute_mod.get_dense_mxfp8_gemv_max_m(*weight.shape),
                )
                if gemv_out is not None:
                    return gemv_out
            if 1 < rows <= gemv_mod.DEFAULT_MAX_M:
                gemv_out = gemv_mod.try_fp8_b32_gemv(x, weight, scale)
                if gemv_out is not None:
                    return gemv_out
        bf16_weight = self._bf16_weight
        if bf16_weight is None or bf16_weight.device != weight.device or bf16_weight.shape != weight.shape:
            bf16_weight = self._dequantize(weight, scale)
        if bf16_weight.dtype != x.dtype:
            bf16_weight = bf16_weight.to(x.dtype)
        return torch.nn.functional.linear(x, bf16_weight)


class GluonLinearBlockedF8Impl(CudaLinearBlockedF8Impl):
    """Hopper Gluon blocked-FP8 linear implementation."""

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

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 block_size: int,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__(in_features, out_features, block_size, out_dtype, fp8_dtype)
        from lmdeploy.pytorch.third_party.deep_gemm import PDL_ENABLED

        self.pdl_enabled = PDL_ENABLED
        self._register_warmup()

    def _register_warmup(self):
        warmup_mgr = get_warmup_manager()
        key = (f'deepgemm_blockedfp8_gemm_{self.in_features}_{self.out_features}_'
               f'{self.block_size}_{self.out_dtype}_{self.fp8_dtype}')
        if key not in warmup_mgr:
            warmup_mgr[key] = self.warmup

    def warmup(self, warmup_meta: WarmupMeta):
        """Warm up DeepGEMM specializations up to the configured token cap."""
        import random

        from lmdeploy.pytorch.third_party.deep_gemm import get_m_alignment_for_contiguous_layout

        device = 'cuda'
        max_num_tokens = warmup_meta.max_num_tokens
        alignment = get_m_alignment_for_contiguous_layout()
        range_end = max_num_tokens + alignment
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


class HopperHybridSmallMLinearBlockedF8Impl(DeepGemmLinearBlockedF8Impl):
    """Use SwapAB in small CUDA graphs and padded DeepGEMM for eager and larger
    inputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

        self._warmup_swapab = False
        self._fp8_gemm_nt_swapab = fp8_gemm_nt_swapab

    def _register_warmup(self):
        manager = get_warmup_manager()
        key = (f'small_m_hybrid_{self.in_features}_{self.out_features}_'
               f'{self.block_size}_{self.out_dtype}_{self.fp8_dtype}')
        if key not in manager:
            manager[key] = self.warmup

    def _use_swapab_for_call(self) -> bool:
        """Graph replay amortizes the host cost of launching SwapAB."""
        return self._warmup_swapab or torch.cuda.is_current_stream_capturing()

    def _use_swapab_bn(self, m: int) -> int:
        if 0 < m <= 8:
            return 8
        # Split-K SwapAB also beats DeepGEMM on narrow-N, long-K layers (e.g., down_proj 5120x17408).
        if 8 < m <= 16 and self.out_features <= 16384 and (self.in_features <= 8192 or self.out_features <= 8192):
            return 16
        return 0

    def _quant_pdl_max_m(self, device_index: int | None = None) -> int:
        """Return the largest M that fits one quantization wave."""
        if not self.pdl_enabled:
            return 0
        from lmdeploy.pytorch.kernels.cuda.utils import get_device_props

        # quant_fp8 launches ceil(K / 512) CTAs per row (2 warps * 2 groups/warp).
        num_sms = get_device_props(device_index)['multi_processor_count']
        ctas_per_row = max(1, (self.in_features + 511) // 512)
        return (num_sms // 2) // ctas_per_row

    def _allow_quant_pdl(self, m: int, device_index: int | None = None) -> bool:
        """Chain quantization and SwapAB for single-wave quantization."""
        return 0 < m <= self._quant_pdl_max_m(device_index)

    def _gemm(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor):
        m = x.size(0)
        block_n = self._use_swapab_bn(m) if self.scale_fmt is None and self._use_swapab_for_call() else 0
        if not block_n:
            return super()._gemm(x, weight, scale)
        use_pdl = self._allow_quant_pdl(m, x.device.index)
        input_quant, input_scale = quant_fp8(
            x.contiguous(),
            self.block_size,
            dtype=weight.dtype,
            trans_scale=True,
            scale_fmt=self.scale_fmt,
            launch_pdl=use_pdl,
        )
        out = input_quant.new_empty((m, weight.size(0)), dtype=self.out_dtype)
        self._fp8_gemm_nt_swapab(
            (input_quant, input_scale),
            (weight, scale),
            out,
            block_n=block_n,
            launch_pdl=use_pdl,
            signal_pdl=False,
            preload_weights_before_pdl=use_pdl,
        )
        return out

    def warmup(self, warmup_meta: WarmupMeta):
        """Warm up DeepGEMM and skip SwapAB in eager mode."""
        max_num_tokens = warmup_meta.max_num_tokens
        if max_num_tokens <= 0:
            return

        if warmup_meta.eager_mode or self.scale_fmt is not None:
            return super().warmup(warmup_meta)

        device = 'cuda'
        k, n = self.in_features, self.out_features
        bs = self.block_size
        weight = torch.empty(n, k, dtype=self.fp8_dtype, device=device)
        scale = torch.empty(((n + bs - 1) // bs, (k + bs - 1) // bs), dtype=torch.float32, device=device)

        # Cover the 4-row scale pitch increments (stride_ask), Triton's M specializations
        # (M == 1, M % 16 == 0, general M), and any SwapAB quant_fp8 PDL cutoff inside a bucket.
        small_ms = [1, 4, 8, 12, 15, 16]
        max_pdl_m = self._quant_pdl_max_m()
        if 1 <= max_pdl_m < 16:
            small_ms.extend((max_pdl_m, max_pdl_m + 1))
        self._warmup_swapab = True
        try:
            for m in sorted({min(m, max_num_tokens) for m in small_ms}):
                if self._use_swapab_bn(m):
                    inputs = torch.empty(m, k, dtype=self.out_dtype, device=device)
                    self._gemm(inputs, weight, scale)
        finally:
            self._warmup_swapab = False

        del weight, scale
        super().warmup(warmup_meta)


@functools.lru_cache
def _has_deep_gemm() -> bool:
    try:
        import deep_gemm  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


@functools.lru_cache
def _uses_legacy_deep_gemm() -> bool:
    """Preserve the legacy dense-MLP Gluon schedule on DeepGEMM v1."""
    import deep_gemm

    return getattr(deep_gemm, 'fp8_gemm_nt', None) is None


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


@functools.lru_cache
def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _supports_block32_bf16_dequant(block_size: int, dtype: torch.dtype | None, fp8_dtype: torch.dtype) -> bool:
    return (_is_sm90() and block_size == 32 and dtype in (None, torch.bfloat16)
            and fp8_dtype == torch.float8_e4m3fn)


def _supports_deep_gemm(block_size: int, dtype: torch.dtype, fp8_dtype: torch.dtype) -> bool:
    return (_has_deep_gemm() and block_size == 128 and dtype == torch.bfloat16
            and fp8_dtype == torch.float8_e4m3fn)


def _supports_gluon(in_features: int, out_features: int, block_size: int, dtype: torch.dtype,
                    fp8_dtype: torch.dtype) -> bool:
    return (_has_gluon() and block_size == 128 and dtype == torch.bfloat16
            and fp8_dtype == torch.float8_e4m3fn and in_features % block_size == 0 and out_features % 8 == 0)


def _build_linear_blocked_f8(
    spec: LinearBlockedF8BuildSpec,
    *,
    enable_deterministic: bool = False,
) -> LinearBlockedF8Impl:
    """Build the requested provider or the best compatible provider."""
    provider = blocked_fp8_gemm_backend

    if provider == 'auto':
        if _supports_deep_gemm(spec.block_size, spec.output_dtype, spec.fp8_dtype):
            impl_cls = DeepGemmLinearBlockedF8Impl
            gluon_ok = _supports_gluon(spec.in_features, spec.out_features, spec.block_size,
                                       spec.output_dtype, spec.fp8_dtype)
            if not enable_deterministic and spec.scale_fmt is None and gluon_ok:
                impl_cls = HopperHybridSmallMLinearBlockedF8Impl
                if spec.in_features == 4096 and spec.out_features == 24576 and _uses_legacy_deep_gemm():
                    impl_cls = HopperSmallMLinearBlockedF8Impl
        elif _supports_gluon(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype, spec.fp8_dtype):
            impl_cls = GluonLinearBlockedF8Impl
        elif _supports_block32_bf16_dequant(spec.block_size, spec.output_dtype, spec.fp8_dtype):
            impl_cls = Block32BF16DequantLinearBlockedF8Impl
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
                               f'>={_GLUON_TRITON_MIN_VERSION},<={_GLUON_TRITON_MAX_VERSION} '
                               f'(found {triton_version}).')
        impl_cls = GluonLinearBlockedF8Impl
    else:
        impl_cls = TritonLinearBlockedF8Impl

    logger.debug(f'Build LinearBlockedF8 with {impl_cls.__name__}.')
    if impl_cls is Block32BF16DequantLinearBlockedF8Impl:
        impl = impl_cls(
            spec.in_features,
            spec.out_features,
            spec.block_size,
            spec.output_dtype,
            spec.fp8_dtype,
            enable_deterministic=enable_deterministic,
        )
    else:
        impl = impl_cls(spec.in_features, spec.out_features, spec.block_size, spec.output_dtype, spec.fp8_dtype)
    impl.set_scale_fmt(spec.scale_fmt)
    return impl


class CudaV41GroupedWoAImpl(V41GroupedWoAImpl):

    def __init__(self, num_groups, enable_deterministic=False):
        self.num_groups = num_groups
        self.enable_deterministic = enable_deterministic
        self._kernel = None

    def is_available(self, device=None):
        if self.enable_deterministic:
            return False
        try:
            from importlib import import_module
            kernel = import_module('lmdeploy.pytorch.kernels.cuda.v41_mxfp8_gemv')
        except ImportError:
            return False
        self._kernel = kernel
        fn = getattr(kernel, 'v41_wo_a_fp8_bmm', None)
        if fn is None:
            return False
        self.supports_counters = getattr(fn, '_supports_counters_kwarg', False)
        return getattr(fn, '_allow_cpu', False) or (
            torch.cuda.is_available() if device is None else torch.device(device).type == 'cuda')

    def pack_weights(self, weight, scale):
        pack = getattr(self._kernel, 'pack_wo_a_mxfp8', None)
        return pack(weight, scale) if pack else (weight, scale)

    def alloc_counters(self, packed_weight):
        if self.supports_counters and hasattr(self._kernel, 'alloc_wo_a_counters'):
            return self._kernel.alloc_wo_a_counters(packed_weight)

    def get_max_tokens(self):
        fn = getattr(self._kernel, 'get_wo_a_fp8_max_tokens', None)
        return fn(self.num_groups) if fn else getattr(self._kernel, 'V41_WO_A_FP8_MAX_TOKENS', 24)

    def forward_bmm(self, x, weight, scale, output, *, counters=None):
        if counters is not None:
            return self._kernel.v41_wo_a_fp8_bmm(x, weight, scale, output, counters=counters)
        return self._kernel.v41_wo_a_fp8_bmm(x, weight, scale, output)
