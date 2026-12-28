# Copyright (c) OpenMMLab. All rights reserved.
"""SM90 MXFP4 MoE backends for DeepSeek-V4.1-Flash.

Provides:
- ``FlashInferV41MXFP4MoEImpl``: FlashInfer 0.7.4+ ``cutlass_fused_moe`` using
  either Humming W4A8 (``use_wfp4afp8_humming=True``) or W4A16
  (``use_w4_group_scaling=True``). Used for ``dp == 1`` with replicated inputs
  (``ep_size == 1`` or ``attn_tp == ep_size``), bypassing DeepEP A2A +
  ``all_gather`` in favor of a single TP ``all_reduce``.
- ``HummingV41EPGemmState``: Optional lazy-imported standalone
  ``humming-kernels`` backend for DeepEP contiguous (prefill) and masked
  (decode) grouped GEMMs when ``dp > 1`` or explicitly selected via
  ``LMDEPLOY_V41_MOE_BACKEND=humming``.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import glob
import importlib
import importlib.util
import json
import os
import shutil
import tempfile
from typing import Any

import torch
import torch.nn.functional as F
from lmdeploy.utils import get_logger

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4Impl
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

logger = get_logger('lmdeploy')

_VALID_BACKENDS = frozenset({
    'auto',
    'flashinfer_humming',
    'flashinfer_w4a16',
    'humming',
    'humming_indexed',
    'mega_moe',
    'triton',
})
_HUMMING_RESIDUAL_SCALE = 64.0
# FlashInfer's _process_humming_mxfp4_w4a8_payload expands packed FP4 + delta to
# int64 (~38x peak scratch). Chunking 1 expert at a time caps transient VRAM at
# ~442 MiB (vs ~41.3 GiB unchunked for E=96, H=5120, I=2304) for <0.5s overhead.
_REPACK_CHUNK_EXPERTS_HUMMING = 1
_REPACK_CHUNK_EXPERTS_W4A16 = 16
_AUTOTUNE_BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

_CU13_ENV_CONFIGURED = False
_NVRTC_LINK_DIR: str | None = None
_PRELOADED_LIBS: list[Any] = []
_AUTOTUNE_LOADED_PATHS: set[str] = set()
_AUTOTUNED_SHAPES: set[tuple[Any, ...]] = set()


def _is_unmaterialized_warmup_allowed(
    w1: torch.Tensor,
    w2: torch.Tensor,
    target_device: torch.device,
) -> bool:
    """Allow unmaterialized sleep(2)/empty_init zeros only for dummy warmup or
    standalone tests."""
    if (target_device.type == 'cuda' or w1.is_cuda or w2.is_cuda) and torch.cuda.is_current_stream_capturing():
        return False
    manager = get_step_ctx_manager()
    step_ctx = manager.current_context() if manager is not None else None
    if step_ctx is not None and not getattr(step_ctx, 'is_dummy', False):
        return False
    return True


def _cleanup_nvrtc_link_dir() -> None:
    """Remove the temporary NVRTC symlink directory on process exit."""
    global _NVRTC_LINK_DIR
    if _NVRTC_LINK_DIR is not None:
        shutil.rmtree(_NVRTC_LINK_DIR, ignore_errors=True)
        _NVRTC_LINK_DIR = None


def _prepend_env_path(var: str, path: str) -> None:
    """Prepend a directory to a colon-separated environment path variable if
    absent."""
    cur = os.environ.get(var, '')
    parts = [p for p in cur.split(os.pathsep) if p]
    if path not in parts:
        os.environ[var] = os.pathsep.join([path, *parts]) if parts else path


def _has_linker_libnvrtc() -> bool:
    """Check whether the linker search paths already contain libnvrtc.so."""
    search_dirs = [p for p in os.environ.get('LIBRARY_PATH', '').split(os.pathsep) if p]
    search_dirs.extend(('/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu', '/usr/lib64'))
    return any(os.path.exists(os.path.join(d, 'libnvrtc.so')) for d in search_dirs)


def _ensure_cu13_jit_env() -> None:
    """Populate CUDA 13 include/linker paths if ``nvidia.cu13`` is installed.

    FlashInfer's ``fused_moe_90`` JIT needs ``curand_kernel.h`` and ``-lnvrtc``
    on cold compiles. Runtime containers should still bind-mount the compiled
    cache and pass ``LD_LIBRARY_PATH`` pointing to ``nvidia/cu13/lib``.
    """
    global _CU13_ENV_CONFIGURED, _NVRTC_LINK_DIR
    if _CU13_ENV_CONFIGURED:
        return
    _CU13_ENV_CONFIGURED = True

    try:
        cu13 = importlib.import_module('nvidia.cu13')
    except Exception:
        return

    pkg_roots: list[str] = []
    if getattr(cu13, '__path__', None):
        pkg_roots.extend(cu13.__path__)
    elif getattr(cu13, '__file__', None):
        pkg_roots.append(os.path.dirname(cu13.__file__))

    for root in pkg_roots:
        inc_dir = os.path.join(root, 'include')
        if os.path.isdir(inc_dir):
            _prepend_env_path('CPLUS_INCLUDE_PATH', inc_dir)
        lib_dir = os.path.join(root, 'lib')
        if os.path.isdir(lib_dir):
            preloaded_nvrtc = False
            builtins_candidates = sorted(
                p for p in glob.glob(os.path.join(lib_dir, 'libnvrtc-builtins.so.13*'))
                if '.alt.' not in os.path.basename(p)
            )
            for builtins_so in builtins_candidates:
                try:
                    _PRELOADED_LIBS.append(ctypes.CDLL(builtins_so, mode=ctypes.RTLD_GLOBAL))
                except OSError as exc:
                    logger.debug('Could not preload %s: %s', builtins_so, exc)

            nvrtc_so13 = os.path.join(lib_dir, 'libnvrtc.so.13')
            if os.path.isfile(nvrtc_so13):
                try:
                    _PRELOADED_LIBS.append(ctypes.CDLL(nvrtc_so13, mode=ctypes.RTLD_GLOBAL))
                    preloaded_nvrtc = True
                    logger.debug('Preloaded %s with RTLD_GLOBAL for FlashInfer fused_moe_90.', nvrtc_so13)
                except OSError as exc:
                    logger.debug('Could not preload %s: %s', nvrtc_so13, exc)

            ld_parts = [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep) if p]
            if not preloaded_nvrtc and lib_dir not in ld_parts:
                logger.warning(
                    'nvidia.cu13 lib dir %s is not in LD_LIBRARY_PATH; FlashInfer fused_moe_90 '
                    'may fail to load libnvrtc.so.13 unless LD_LIBRARY_PATH includes it.',
                    lib_dir,
                )
            if os.path.isfile(nvrtc_so13) and not os.path.exists(os.path.join(lib_dir, 'libnvrtc.so')):
                if not _has_linker_libnvrtc():
                    try:
                        link_dir = tempfile.mkdtemp(prefix='lmdeploy_nvrtc_')
                        os.symlink(nvrtc_so13, os.path.join(link_dir, 'libnvrtc.so'))
                        _NVRTC_LINK_DIR = link_dir
                        atexit.register(_cleanup_nvrtc_link_dir)
                        _prepend_env_path('LIBRARY_PATH', link_dir)
                    except OSError as exc:
                        logger.warning('Failed to create temporary libnvrtc.so symlink: %s', exc)
        break


def is_sm90_cuda(device: torch.device | int | None = None) -> bool:
    """Return True when the target CUDA device is Hopper (SM90)."""
    if isinstance(device, torch.device) and device.type != 'cuda':
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major == 9


@functools.lru_cache(maxsize=1)
def is_flashinfer_mxfp4_available() -> bool:
    """Return True if FlashInfer exposes SM90 MXFP4 ``cutlass_fused_moe``."""
    _ensure_cu13_jit_env()
    try:
        if importlib.util.find_spec('flashinfer.fused_moe') is None:
            return False
        fm = importlib.import_module('flashinfer.fused_moe')
    except Exception:
        return False
    required = (
        'cutlass_fused_moe',
        'ActivationType',
        'preprocess_moe_weights_for_sm90_mixed_gemm_humming',
        'interleave_moe_weights_for_sm90_mixed_gemm',
        'interleave_moe_scales_for_sm90_mixed_gemm',
    )
    return all(hasattr(fm, name) for name in required)


@functools.lru_cache(maxsize=1)
def is_humming_kernels_available() -> bool:
    """Return True if standalone ``humming-kernels`` can be imported."""
    try:
        return importlib.util.find_spec('humming') is not None
    except Exception:
        return False


def resolve_v41_moe_backend(
    backend: str,
    *,
    ep_size: int,
    dp_size: int,
    attn_tp: int,
    moe_tp: int,
    hidden_dim: int,
    ffn_dim: int,
    enable_deterministic: bool,
    device: torch.device | int | None = None,
) -> str:
    """Resolve the concrete V4.1 MXFP4 MoE backend."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f'Unsupported LMDEPLOY_V41_MOE_BACKEND={backend!r}; expected one of {sorted(_VALID_BACKENDS)}.'
        )
    if enable_deterministic or backend == 'triton':
        return 'triton'

    sm90 = is_sm90_cuda(device)
    shape_ok = (hidden_dim % 128 == 0) and (ffn_dim % 128 == 0)
    can_replicated_ep = (dp_size == 1) and (ep_size == 1 or (attn_tp == ep_size and moe_tp == 1))

    if backend in ('flashinfer_humming', 'flashinfer_w4a16'):
        if not sm90:
            raise RuntimeError(f'LMDEPLOY_V41_MOE_BACKEND={backend} requires an SM90 (Hopper) CUDA GPU.')
        if not is_flashinfer_mxfp4_available():
            raise RuntimeError(f'LMDEPLOY_V41_MOE_BACKEND={backend} requires FlashInfer SM90 MXFP4 fused_moe.')
        if not shape_ok:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND={backend} requires hidden_dim ({hidden_dim}) and '
                f'local ffn_dim ({ffn_dim}) divisible by 128.'
            )
        if not can_replicated_ep:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND={backend} requires dp==1 and (ep==1 or attn_tp==ep with moe_tp==1); '
                f'got dp={dp_size}, ep={ep_size}, attn_tp={attn_tp}, moe_tp={moe_tp}.'
            )
        return backend

    if backend == 'humming':
        if not sm90:
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=humming requires an SM90 (Hopper) CUDA GPU.')
        if not is_humming_kernels_available():
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=humming requires the humming-kernels package.')
        if ep_size <= 1:
            raise ValueError('LMDEPLOY_V41_MOE_BACKEND=humming is only supported for DeepEP (ep_size > 1).')
        if not shape_ok:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND=humming requires hidden_dim ({hidden_dim}) and '
                f'local ffn_dim ({ffn_dim}) divisible by 128.'
            )
        return 'humming'

    # auto
    if sm90 and shape_ok:
        if can_replicated_ep and is_flashinfer_mxfp4_available():
            return 'flashinfer_humming'
        if dp_size > 1 and ep_size > 1 and is_humming_kernels_available():
            return 'humming'
    return 'triton'


def _get_autotuner():
    """Import and return the FlashInfer autotuner module."""
    import flashinfer

    mod = importlib.import_module(flashinfer.autotune.__module__)
    return flashinfer.autotune, mod.AutoTuner.get()


def _maybe_load_autotune_cache() -> None:
    """Load a persisted FlashInfer V4.1 MoE autotune cache if configured."""
    cache_path = envs.v41_moe_autotune_cache
    if not cache_path:
        return
    abs_path = os.path.abspath(cache_path)
    if abs_path in _AUTOTUNE_LOADED_PATHS:
        return
    if not os.path.isfile(abs_path):
        logger.info('FlashInfer V4.1 MoE autotune cache not found at %s; will skip load.', abs_path)
        return
    _AUTOTUNE_LOADED_PATHS.add(abs_path)
    try:
        _, tuner = _get_autotuner()
        loaded = tuner.load_configs(abs_path)
        logger.info('Loaded FlashInfer V4.1 MoE autotune cache from %s (ok=%s).', abs_path, loaded)
    except Exception as exc:
        logger.warning('Failed to load FlashInfer V4.1 MoE autotune cache %s: %s', abs_path, exc)


def _save_autotune_cache_atomic(tuner: Any, cache_path: str) -> None:
    """Atomically write the FlashInfer autotune cache file to disk."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.v41_moe_autotune_', dir=parent)
    os.close(fd)
    try:
        tuner.save_configs(tmp_path)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _iter_index_chunks(expert_indices: list[int], step: int):
    """Yield contiguous half-open ranges ``(c0, c1)`` covering sorted
    ``expert_indices``."""
    if not expert_indices:
        return
    sorted_ids = sorted(set(int(e) for e in expert_indices))
    run_start = sorted_ids[0]
    run_end = run_start + 1
    for e in sorted_ids[1:]:
        if e == run_end:
            run_end += 1
        else:
            for c0 in range(run_start, run_end, step):
                yield c0, min(run_end, c0 + step)
            run_start = e
            run_end = e + 1
    for c0 in range(run_start, run_end, step):
        yield c0, min(run_end, c0 + step)


def _repack_flashinfer_inplace(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    swap_gate_up: bool,
    uses_humming: bool,
    fm: Any,
    chunk_experts: int | None = None,
    expert_indices: list[int] | None = None,
    existing_residuals: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Repack MXFP4 weight + E8M0 scale in-place in small expert chunks.

    Keeps the exact underlying storage (zero permanent VRAM increase) and bounds
    transient scratch to ``chunk_experts`` experts. Canonical ``[gate; up]`` is
    swapped to FlashInfer's ``[up; gate]`` ordering when ``swap_gate_up=True``.
    When ``expert_indices`` is provided, only those local experts are repacked
    in-place and their slices in ``existing_residuals`` are updated.
    """
    w_data = weight.data
    s_data = scale.data
    if not w_data.is_contiguous():
        w_data = w_data.contiguous()
        weight.data = w_data
    if not s_data.is_contiguous():
        s_data = s_data.contiguous()
        scale.data = s_data

    w_u8 = w_data.view(torch.uint8)
    s_u8 = s_data.view(torch.uint8)
    num_experts, rows, k_half = w_u8.shape
    if num_experts == 0:
        return torch.empty((0,), dtype=torch.float32, device=w_u8.device) if uses_humming else None

    k = k_half * 2
    if rows % 64 != 0 or k % 128 != 0:
        raise ValueError(f'FlashInfer SM90 MXFP4 requires rows%64==0 and K%128==0; got rows={rows}, K={k}.')
    half = rows // 2

    default_chunk = _REPACK_CHUNK_EXPERTS_HUMMING if uses_humming else _REPACK_CHUNK_EXPERTS_W4A16
    step = max(1, int(default_chunk if chunk_experts is None else chunk_experts))

    if expert_indices is not None:
        if len(expert_indices) == 0:
            return existing_residuals if uses_humming else None
        if any(e < 0 or e >= num_experts for e in expert_indices):
            raise ValueError(f'Invalid expert_indices={expert_indices} for num_experts={num_experts}.')
        if uses_humming:
            if existing_residuals is None or existing_residuals.size(0) != num_experts:
                raise RuntimeError('Partial Humming repack requires initialized per-expert residual scales.')
            if existing_residuals.device != w_u8.device:
                existing_residuals = existing_residuals.to(w_u8.device)
        ranges = list(_iter_index_chunks(expert_indices, step))
        partial = True
    else:
        ranges = [(e0, min(num_experts, e0 + step)) for e0 in range(0, num_experts, step)]
        partial = False

    residuals: list[torch.Tensor] = []
    for e0, e1 in ranges:
        if swap_gate_up:
            w_chunk = torch.cat((w_u8[e0:e1, half:], w_u8[e0:e1, :half]), dim=1).contiguous()
            s_chunk = torch.cat((s_u8[e0:e1, half:], s_u8[e0:e1, :half]), dim=1).contiguous()
        else:
            w_chunk = w_u8[e0:e1]
            s_chunk = s_u8[e0:e1]

        if uses_humming:
            w_out, s_out, r_out = fm.preprocess_moe_weights_for_sm90_mixed_gemm_humming(w_chunk, s_chunk)
            if partial:
                existing_residuals[e0:e1].copy_(r_out.float() * _HUMMING_RESIDUAL_SCALE)
            else:
                residuals.append(r_out)
        else:
            w_out = fm.interleave_moe_weights_for_sm90_mixed_gemm(w_chunk, 'fp4')
            s_out = fm.interleave_moe_scales_for_sm90_mixed_gemm(s_chunk)

        w_u8[e0:e1].copy_(w_out)
        s_u8[e0:e1].copy_(s_out.reshape_as(s_u8[e0:e1]))
        del w_chunk, s_chunk, w_out, s_out

    if not uses_humming:
        return None
    if partial:
        return existing_residuals
    return (torch.cat(residuals, dim=0).float() * _HUMMING_RESIDUAL_SCALE).contiguous()


class FlashInferV41MXFP4MoEImpl(FusedMoEV4FP4Impl):
    """FlashInfer SM90 ``cutlass_fused_moe`` MXFP4 implementation."""

    prefers_int32_topk_ids = True
    supports_partial_expert_repack = True
    requires_weight_repack = True

    def __init__(
        self,
        *,
        mode: str,
        top_k: int,
        num_experts: int,
        num_local_experts: int,
        hidden_dim: int,
        ffn_dim: int,
        expert_offset: int,
        ep_size: int = 1,
        ep_rank: int = 0,
        swiglu_limit: float = 0.0,
        scale_fmt: str | None = 'ue8m0',
        act_group_size: int = 128,
    ):
        if mode not in ('flashinfer_humming', 'flashinfer_w4a16'):
            raise ValueError(f'Unsupported FlashInfer V4.1 MoE mode: {mode!r}')
        self.mode = mode
        self.uses_humming = mode == 'flashinfer_humming'
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.expert_offset = expert_offset
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.swiglu_limit = float(swiglu_limit)
        self.scale_fmt = scale_fmt
        self.requires_ep_all_reduce = ep_size > 1
        self.set_act_group_size(act_group_size)

        self._fm: Any = None
        self._r1_scaled: torch.Tensor | None = None
        self._r2_scaled: torch.Tensor | None = None
        self._swiglu_limit_buf: torch.Tensor | None = None
        self._reserved_one: torch.Tensor | None = None
        self._gate_up_repacked = False
        self._down_repacked = False
        self._needs_repack = False
        self._warned_unrepacked = False

    @property
    def _repacked(self) -> bool:
        """Return whether both gate/up and down weights are repacked for
        FlashInfer."""
        return self._gate_up_repacked and self._down_repacked

    def _is_unmaterialized_warmup(
        self,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        target_device: torch.device,
    ) -> bool:
        """Return whether FlashInfer MoE is running an unmaterialized warmup
        pass."""
        if not _is_unmaterialized_warmup_allowed(gate_up_weight, down_weight, target_device):
            return False
        return (
            not self._gate_up_repacked
            and not self._down_repacked
            and not self._needs_repack
            and target_device.type != 'meta'
            and gate_up_weight.device == target_device
            and down_weight.device == target_device
        )

    def set_act_group_size(self, act_group_size: int) -> None:
        """Set the activation quantization group size for FlashInfer MXFP4
        MoE."""
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        self.act_group_size = act_group_size

    def ep_expert_list(self, world_size: int, rank: int) -> list[int]:
        """Return the list of global expert IDs assigned to this EP rank."""
        dist_ctx = get_dist_manager().current_context()
        if getattr(dist_ctx.dist_config, 'enable_eplb', False):
            raise NotImplementedError('DeepSeek-V4 FP4 EP does not support enable_eplb yet.')
        expert_per_rank = (self.num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, self.num_experts)
        return list(range(first_expert, last_expert))

    def _ensure_runtime(self) -> Any:
        """Ensure CUDA JIT environment is configured and import FlashInfer
        fused_moe."""
        if self._fm is None:
            _ensure_cu13_jit_env()
            self._fm = importlib.import_module('flashinfer.fused_moe')
        return self._fm

    def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True) -> None:
        """Invalidate cached repacked weight state for gate/up or down
        projections."""
        if gate_up:
            self._gate_up_repacked = False
            self._r1_scaled = None
        if down:
            self._down_repacked = False
            self._r2_scaled = None
        if gate_up or down:
            self._needs_repack = False
            self._warned_unrepacked = False

    def ensure_buffers(self, device: torch.device) -> None:
        """Allocate reusable FlashInfer MoE device buffers such as SwiGLU
        limits."""
        if device.type != 'cuda':
            return
        if self.swiglu_limit > 0 and (self._swiglu_limit_buf is None or self._swiglu_limit_buf.device != device):
            self._swiglu_limit_buf = torch.full(
                (self.num_local_experts,),
                self.swiglu_limit,
                dtype=torch.float32,
                device=device,
            )
        if self.uses_humming:
            if self._reserved_one is None or self._reserved_one.device != device:
                self._reserved_one = torch.ones((), dtype=torch.float32, device=device)
            if self._r1_scaled is not None and self._r1_scaled.device != device:
                self._r1_scaled = self._r1_scaled.to(device)
            if self._r2_scaled is not None and self._r2_scaled.device != device:
                self._r2_scaled = self._r2_scaled.to(device)

    def offload_residuals(self, device: torch.device) -> None:
        """Move tiny per-expert residual scales off CUDA during sleep(1)."""
        if self._r1_scaled is not None and self._r1_scaled.device != device:
            self._r1_scaled = self._r1_scaled.to(device)
        if self._r2_scaled is not None and self._r2_scaled.device != device:
            self._r2_scaled = self._r2_scaled.to(device)

    def release_weights(self, *, drop_residuals: bool = False) -> None:
        """Release transient GPU buffers (and residuals on sleep(2) / meta)."""
        self._swiglu_limit_buf = None
        self._reserved_one = None
        if drop_residuals:
            self._r1_scaled = None
            self._r2_scaled = None
            self._gate_up_repacked = False
            self._down_repacked = False
            self._needs_repack = False
            self._warned_unrepacked = False

    @torch.inference_mode()
    def _maybe_run_autotune(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Run optional FlashInfer MoE autotuning and persist the resulting
        cache."""
        if not envs.v41_moe_autotune or self.num_local_experts == 0:
            return
        device = gate_up_weight.device
        key = (
            self.mode,
            self.num_local_experts,
            self.hidden_dim,
            self.ffn_dim,
            self.ep_size,
            self.top_k,
            self.swiglu_limit > 0,
            str(dtype),
        )
        if key in _AUTOTUNED_SHAPES:
            return
        _AUTOTUNED_SHAPES.add(key)

        try:
            autotune_ctx, tuner = _get_autotuner()
            logger.info('Autotuning FlashInfer V4.1 MoE (%s, E_local=%d, H=%d, I=%d, ep=%d)...',
                        self.mode, self.num_local_experts, self.hidden_dim, self.ffn_dim, self.ep_size)
            with autotune_ctx(tune_mode=True):
                for num_tokens in _AUTOTUNE_BUCKETS:
                    x = torch.zeros((num_tokens, self.hidden_dim), dtype=dtype, device=device)
                    rows = torch.arange(num_tokens, dtype=torch.int32, device=device)[:, None] * self.top_k
                    cols = torch.arange(self.top_k, dtype=torch.int32, device=device)[None, :]
                    ids = ((rows + cols + self.expert_offset) % self.num_experts).contiguous()
                    weights = torch.full((num_tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=device)
                    self.forward(x, weights, ids, gate_up_weight, gate_up_scale, down_weight, down_scale)
            torch.cuda.synchronize(device)
            cache_path = envs.v41_moe_autotune_cache
            if cache_path and self.ep_rank == 0:
                _save_autotune_cache_atomic(tuner, cache_path)
                logger.info('Saved FlashInfer V4.1 MoE autotune cache to %s.', cache_path)
        except Exception as exc:
            logger.warning('FlashInfer V4.1 MoE autotune failed (continuing with defaults): %s', exc)

    @torch.no_grad()
    def update_weights(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        *,
        gate_up_dirty_experts: list[int] | None = None,
        down_dirty_experts: list[int] | None = None,
    ):
        """Repack MXFP4 weights and scales into FlashInfer kernel layouts."""
        device = gate_up_weight.device
        if device.type != 'cuda':
            if not self._repacked or gate_up_dirty_experts or down_dirty_experts:
                self._needs_repack = True
            return gate_up_weight, gate_up_scale, down_weight, down_scale

        fm = self._ensure_runtime()
        self.ensure_buffers(device)
        if not self._gate_up_repacked:
            self._r1_scaled = _repack_flashinfer_inplace(
                gate_up_weight,
                gate_up_scale,
                swap_gate_up=True,
                uses_humming=self.uses_humming,
                fm=fm,
            )
            self._gate_up_repacked = True
        elif gate_up_dirty_experts:
            self._r1_scaled = _repack_flashinfer_inplace(
                gate_up_weight,
                gate_up_scale,
                swap_gate_up=True,
                uses_humming=self.uses_humming,
                fm=fm,
                expert_indices=gate_up_dirty_experts,
                existing_residuals=self._r1_scaled,
            )

        if not self._down_repacked:
            self._r2_scaled = _repack_flashinfer_inplace(
                down_weight,
                down_scale,
                swap_gate_up=False,
                uses_humming=self.uses_humming,
                fm=fm,
            )
            self._down_repacked = True
        elif down_dirty_experts:
            self._r2_scaled = _repack_flashinfer_inplace(
                down_weight,
                down_scale,
                swap_gate_up=False,
                uses_humming=self.uses_humming,
                fm=fm,
                expert_indices=down_dirty_experts,
                existing_residuals=self._r2_scaled,
            )

        self._needs_repack = False
        self._warned_unrepacked = False
        self.ensure_buffers(device)
        _maybe_load_autotune_cache()
        self._maybe_run_autotune(gate_up_weight, gate_up_scale, down_weight, down_scale)
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] | None = None,
        shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run FlashInfer MXFP4 fused MoE forward pass for routed tokens."""
        del expert_list
        num_tokens = hidden_states.size(0)
        if num_tokens == 0:
            return hidden_states.new_empty((0, self.hidden_dim))
        if not self._repacked:
            if not self._is_unmaterialized_warmup(gate_up_weight, down_weight, hidden_states.device):
                raise RuntimeError('FlashInferV41MXFP4MoEImpl requires update_weights() before forward().')
            if not self._warned_unrepacked:
                logger.warning(
                    'FlashInferV41MXFP4MoEImpl.forward() invoked before update_weights() '
                    '(unmaterialized empty_init/sleep(2) warmup); returning zeros until weights are finalized.'
                )
                self._warned_unrepacked = True
            return hidden_states.new_zeros((num_tokens, self.hidden_dim))

        fm = self._ensure_runtime()
        num_local = self.num_local_experts
        hidden_dim = self.hidden_dim
        ffn_dim = self.ffn_dim

        w1 = gate_up_weight.view(torch.uint8)
        w2 = down_weight.view(torch.uint8)
        s1 = gate_up_scale.view(torch.uint8).view(num_local, (2 * ffn_dim) // 64, hidden_dim // 128, 16, 16)
        s2 = down_scale.view(torch.uint8).view(num_local, hidden_dim // 64, ffn_dim // 128, 16, 16)
        if self.uses_humming:
            quant_scales = [
                s1.view(torch.int32),
                self._r1_scaled,
                self._reserved_one,
                s2.view(torch.int32),
                self._r2_scaled,
            ]
        else:
            quant_scales = [s1.view(torch.int32), s2.view(torch.int32)]

        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        ids = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        weights = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        res = fm.cutlass_fused_moe(
            x,
            ids,
            weights,
            w1,
            w2,
            hidden_states.dtype,
            quant_scales,
            swiglu_limit=self._swiglu_limit_buf,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            use_w4_group_scaling=True,
            use_wfp4afp8_humming=self.uses_humming,
            activation_type=fm.ActivationType.Swiglu,
        )
        return res[0] if isinstance(res, list) else res


class HummingV41EPGemmState:
    """Lazy standalone ``humming-kernels`` state for DeepEP contiguous/masked
    GEMMs."""

    supports_partial_expert_repack = False

    def __init__(self, num_local_experts: int, hidden_dim: int, ffn_dim: int, act_group_size: int = 128):
        self.num_local_experts = num_local_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.act_group_size = act_group_size

        self._mod: tuple[Any, ...] | None = None
        self._cfg1: Any = None
        self._cfg2: Any = None
        self._ws2_1: torch.Tensor | None = None
        self._ws2_2: torch.Tensor | None = None
        self._locks: torch.Tensor | None = None
        self._gate_up_repacked = False
        self._down_repacked = False
        self._needs_repack = False
        self._warned_unrepacked = False

    @property
    def _repacked(self) -> bool:
        """Return whether both gate/up and down weights are repacked for
        Humming EP."""
        return self._gate_up_repacked and self._down_repacked

    def _is_unmaterialized_warmup(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        target_device: torch.device,
    ) -> bool:
        """Return whether Humming EP GEMM is executing an unmaterialized warmup
        pass."""
        if not _is_unmaterialized_warmup_allowed(w1, w2, target_device):
            return False
        return (
            not self._gate_up_repacked
            and not self._down_repacked
            and not self._needs_repack
            and target_device.type != 'meta'
            and w1.device == target_device
            and w2.device == target_device
        )

    def _import_humming(self) -> tuple[Any, ...]:
        """Lazily import Humming kernel modules and dtypes."""
        if self._mod is None:
            from humming import dtypes as hd
            from humming import ops as hops
            from humming.config import InputQuantizationMode
            from humming.forward import humming_forward
            from humming.schema.humming import HummingInputSchema
            from humming.schema.mxfp4 import Mxfp4WeightSchema
            from humming.transform import prepare_layer_config, transform_humming_tensors

            self._mod = (
                hd,
                hops,
                InputQuantizationMode,
                humming_forward,
                HummingInputSchema,
                Mxfp4WeightSchema,
                prepare_layer_config,
                transform_humming_tensors,
            )
        return self._mod

    def set_act_group_size(self, act_group_size: int) -> None:
        """Set the activation quantization group size for Humming EP GEMM."""
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        if act_group_size != self.act_group_size and self._repacked:
            raise RuntimeError('Cannot change act_group_size after HummingV41EPGemmState.update_weights().')
        self.act_group_size = act_group_size

    def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True) -> None:
        """Mark Humming EP gate/up or down weights as requiring repack."""
        if gate_up:
            self._gate_up_repacked = False
            self._cfg1 = None
            self._ws2_1 = None
        if down:
            self._down_repacked = False
            self._cfg2 = None
            self._ws2_2 = None
        if gate_up or down:
            self._needs_repack = False
            self._warned_unrepacked = False

    def ensure_buffers(self, device: torch.device) -> None:
        """Ensure Humming EP lock and workspace buffers exist on the CUDA
        device."""
        if device.type != 'cuda':
            return
        _, hops, *_ = self._import_humming()
        if self._locks is None or self._locks.device != device:
            self._locks = torch.zeros((hops.get_stream_k_locks_numel(device),), dtype=torch.int32, device=device)
        if self._ws2_1 is not None and self._ws2_1.device != device:
            self._ws2_1 = self._ws2_1.to(device)
        if self._ws2_2 is not None and self._ws2_2.device != device:
            self._ws2_2 = self._ws2_2.to(device)
        if not torch.cuda.is_current_stream_capturing():
            from lmdeploy.pytorch.kernels.cuda.v41_router_cuda import warmup_v41_router_cuda

            warmup_v41_router_cuda(device)

    def offload_residuals(self, device: torch.device) -> None:
        """Move residual Humming EP buffers to the requested offload device."""
        if self._ws2_1 is not None and self._ws2_1.device != device:
            self._ws2_1 = self._ws2_1.to(device)
        if self._ws2_2 is not None and self._ws2_2.device != device:
            self._ws2_2 = self._ws2_2.to(device)

    def release_weights(self, *, drop_residuals: bool = False) -> None:
        """Release Humming EP lock buffers and optionally drop residual
        state."""
        self._locks = None
        if drop_residuals:
            self._ws2_1 = None
            self._ws2_2 = None
            self._cfg1 = None
            self._cfg2 = None
            self._gate_up_repacked = False
            self._down_repacked = False
            self._needs_repack = False
            self._warned_unrepacked = False

    def _transform_pair(self, weight: torch.Tensor, scale: torch.Tensor, rows: int, cols: int):
        """Transform raw MXFP4 weight and scale tensors into Humming packed
        format."""
        (
            hd,
            _,
            InputQuantizationMode,
            _,
            HummingInputSchema,
            Mxfp4WeightSchema,
            prepare_layer_config,
            transform_tensors,
        ) = self._import_humming()
        w_u8 = weight.data.contiguous().view(torch.uint8)
        s_u8 = scale.data.contiguous().view(torch.uint8)
        w_schema, conv = Mxfp4WeightSchema()._convert_humming(
            {'weight': w_u8, 'weight_scale': s_u8},
            shape_n_stacks=[rows],
            shape_k_stacks=[cols],
            param_dtype=torch.bfloat16,
            num_experts=self.num_local_experts,
        )
        in_schema = HummingInputSchema(
            a_dtype=hd.float8e4m3,
            input_scale_group_size=self.act_group_size,
            input_scale_dtype=hd.float32,
            input_quant_mode=InputQuantizationMode.DynamicGroup,
        )
        cfg = prepare_layer_config(
            rows,
            cols,
            w_schema,
            in_schema,
            num_experts=self.num_local_experts,
            torch_dtype=torch.bfloat16,
            device=weight.device,
            tensors=conv,
        )
        transformed = transform_tensors(cfg, conv)
        return cfg, transformed['weight'], transformed['weight_scale'], transformed.get('weight_scale_2')

    @torch.no_grad()
    def update_weights(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        """Repack updated MXFP4 expert weights for Humming EP grouped GEMM."""
        device = gate_up_weight.device
        if device.type != 'cuda':
            if not self._repacked:
                self._needs_repack = True
            return gate_up_weight, gate_up_scale, down_weight, down_scale

        self._import_humming()
        if not self._gate_up_repacked:
            self._cfg1, gate_up_weight, gate_up_scale, self._ws2_1 = self._transform_pair(
                gate_up_weight, gate_up_scale, 2 * self.ffn_dim, self.hidden_dim
            )
            self._gate_up_repacked = True
        if not self._down_repacked:
            self._cfg2, down_weight, down_scale, self._ws2_2 = self._transform_pair(
                down_weight, down_scale, self.hidden_dim, self.ffn_dim
            )
            self._down_repacked = True

        self._needs_repack = False
        self._warned_unrepacked = False
        self.ensure_buffers(device)
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward_contiguous(
        self,
        recv_x: torch.Tensor,
        recv_tokens_per_expert: torch.Tensor | list[int] | None,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        *,
        swiglu_limit: float = 0.0,
        group_size: int = 128,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Run Humming MXFP4 grouped GEMM on contiguous EP-dispatched
        tokens."""
        if recv_x.size(0) == 0 or recv_tokens_per_expert is None:
            return recv_x.new_empty((0, self.hidden_dim), dtype=out_dtype)
        if not self._repacked:
            if not self._is_unmaterialized_warmup(w1, w2, recv_x.device):
                raise RuntimeError('HummingV41EPGemmState requires update_weights() before forward().')
            if not self._warned_unrepacked:
                logger.warning(
                    'HummingV41EPGemmState.forward_contiguous() invoked before update_weights() '
                    '(unmaterialized empty_init/sleep(2) warmup); returning zeros until weights are finalized.'
                )
                self._warned_unrepacked = True
            return recv_x.new_zeros((recv_x.size(0), self.hidden_dim), dtype=out_dtype)
        from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
        from lmdeploy.pytorch.kernels.cuda.moe.v4_swiglu_quant import v4_swiglu_and_quant_fp8
        if self._locks is None or self._locks.device != recv_x.device:
            self.ensure_buffers(recv_x.device)

        _, _, _, humming_forward, *_ = self._import_humming()
        if isinstance(recv_tokens_per_expert, torch.Tensor):
            counts = recv_tokens_per_expert.to(device=recv_x.device, dtype=torch.int64)
        else:
            counts = torch.tensor(recv_tokens_per_expert, device=recv_x.device, dtype=torch.int64)
        offsets = F.pad(counts.cumsum(0), (1, 0), value=0)
        x = recv_x if recv_x.is_contiguous() else recv_x.contiguous()
        x_q, x_s = quant_fp8(
            x,
            group_size=self.act_group_size,
            dtype=torch.float8_e4m3fn,
            scale_fmt='ue8m0',
        )
        cfg_str = '{"gemm_type": "grouped_contiguous"}'
        gate_up = humming_forward(
            self._cfg1,
            x_q,
            w1,
            s1,
            weight_scale_2=self._ws2_1,
            input_scale=x_s,
            expert_layout=offsets,
            locks=self._locks,
            compute_config=cfg_str,
        )
        del x_q, x_s
        act_q, act_s = v4_swiglu_and_quant_fp8(
            gate_up,
            swiglu_limit=swiglu_limit,
            group_size=group_size,
            dtype=torch.float8_e4m3fn,
        )
        del gate_up
        out = humming_forward(
            self._cfg2,
            act_q,
            w2,
            s2,
            weight_scale_2=self._ws2_2,
            input_scale=act_s,
            expert_layout=offsets,
            locks=self._locks,
            compute_config=cfg_str,
        )
        return out if out.dtype == out_dtype else out.to(out_dtype)

    def forward_masked(
        self,
        recv_hidden: tuple[torch.Tensor, torch.Tensor],
        masked_m: torch.Tensor,
        expected_m: int,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        *,
        swiglu_limit: float = 0.0,
        group_size: int = 128,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Run Humming MXFP4 grouped GEMM on low-latency masked EP buffers."""
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DisposibleTensor

        from lmdeploy.pytorch.kernels.cuda.moe.v4_swiglu_quant import v4_swiglu_and_quant_fp8

        a_q, a_s = recv_hidden
        a_q = DisposibleTensor.maybe_unwrap(a_q)
        a_s = DisposibleTensor.maybe_unwrap(a_s)
        num_local, max_m = a_q.shape[:2]
        if num_local == 0 or max_m == 0:
            return a_q.new_empty((num_local, max_m, self.hidden_dim), dtype=out_dtype)
        if not self._repacked:
            if not self._is_unmaterialized_warmup(w1, w2, a_q.device):
                raise RuntimeError('HummingV41EPGemmState requires update_weights() before forward().')
            if not self._warned_unrepacked:
                logger.warning(
                    'HummingV41EPGemmState.forward_masked() invoked before update_weights() '
                    '(unmaterialized empty_init/sleep(2) warmup); returning zeros until weights are finalized.'
                )
                self._warned_unrepacked = True
            return a_q.new_zeros((num_local, max_m, self.hidden_dim), dtype=out_dtype)
        if self._locks is None or self._locks.device != a_q.device:
            self.ensure_buffers(a_q.device)

        _, _, _, humming_forward, *_ = self._import_humming()
        total_rows = num_local * max_m
        a_q2d = a_q.reshape(total_rows, a_q.size(-1)).contiguous()
        a_s2d = a_s.reshape(total_rows, a_s.size(-1)).contiguous()
        valid_m = max(1, min(total_rows, int(expected_m) * num_local))
        cfg_str = '{"gemm_type": "grouped_masked"}'
        gate_up = humming_forward(
            self._cfg1,
            a_q2d,
            w1,
            s1,
            weight_scale_2=self._ws2_1,
            input_scale=a_s2d,
            expert_layout=masked_m,
            locks=self._locks,
            valid_shape_m=valid_m,
            compute_config=cfg_str,
        )
        act_q, act_s = v4_swiglu_and_quant_fp8(
            gate_up,
            swiglu_limit=swiglu_limit,
            group_size=group_size,
            dtype=torch.float8_e4m3fn,
        )
        del gate_up
        out = humming_forward(
            self._cfg2,
            act_q,
            w2,
            s2,
            weight_scale_2=self._ws2_2,
            input_scale=act_s,
            expert_layout=masked_m,
            locks=self._locks,
            valid_shape_m=valid_m,
            compute_config=cfg_str,
        )
        out = out.view(num_local, max_m, self.hidden_dim)
        return out if out.dtype == out_dtype else out.to(out_dtype)


def resolve_v41_tp_pad_ffn_dim(ffn_dim: int, tp: int, align: int = 64) -> tuple[int, int] | None:
    """Return ``(valid_local_ffn_dim, padded_local_ffn_dim)`` for uniform TP
    N128 alignment, or None."""
    if tp <= 1 or ffn_dim <= 0 or (ffn_dim % tp) != 0:
        return None
    valid_local = ffn_dim // tp
    if valid_local <= 0 or (valid_local % 32) != 0:
        return None
    padded_local = ((valid_local + align - 1) // align) * align
    return valid_local, padded_local


def humming_w13_pad_align() -> int:
    """Return the configured column padding alignment for Humming W13
    weights."""
    align = int(os.environ.get('LMDEPLOY_V41_HUMMING_W13_PAD_ALIGN', '64'))
    if align not in (64, 128):
        raise ValueError('LMDEPLOY_V41_HUMMING_W13_PAD_ALIGN must be 64 or 128')
    return align


def should_use_v41_humming_indexed(
    backend: str | None = None,
    *,
    ep_size: int,
    tp: int,
    hidden_dim: int,
    ffn_dim: int,
    enable_deterministic: bool,
    device: torch.device | str | int | None = None,
) -> tuple[bool, int | None, int | None]:
    """Return ``(use_indexed, valid_local_ffn, padded_local_ffn)`` for TP-only
    SM90 Humming Indexed MoE."""
    if enable_deterministic or ep_size != 1:
        return False, None, None
    raw = backend if backend is not None else os.environ.get('LMDEPLOY_V41_MOE_BACKEND', envs.v41_moe_backend)
    selected = str(raw).strip().lower()
    if selected not in ('auto', 'humming_indexed'):
        return False, None, None

    explicit = selected == 'humming_indexed'
    cuda_dev = device if (isinstance(device, torch.device) and device.type == 'cuda') else None
    sm90_ok = is_sm90_cuda(cuda_dev)
    hum_ok = is_humming_kernels_available()

    align = humming_w13_pad_align()
    if tp > 1:
        pad_info = resolve_v41_tp_pad_ffn_dim(ffn_dim, tp, align=align)
        valid_local, padded_local = pad_info if pad_info is not None else (None, None)
    else:
        valid_local = ffn_dim if (ffn_dim > 0 and ffn_dim % 32 == 0) else None
        padded_local = ((valid_local + align - 1) // align) * align if valid_local is not None else None

    if explicit:
        if not sm90_ok:
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=humming_indexed requires SM90 (Hopper) CUDA GPUs.')
        if not hum_ok:
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=humming_indexed requires the humming-kernels package.')
        if hidden_dim <= 0 or (hidden_dim % 32) != 0 or valid_local is None or padded_local is None:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND=humming_indexed requires hidden_dim ({hidden_dim}) % 32 == 0 and '
                f'uniform TP ffn_dim ({ffn_dim} / tp={tp}) % 32 == 0.'
            )
        return True, valid_local, padded_local

    # In auto mode: pick Humming Indexed with uniform N128 alignment whenever TP produces a
    # non-128-multiple uniform slice (e.g. TP8 2304/8=288 -> 320, W13 N=640; TP4 2304/4=576 -> 640),
    # avoiding uneven rank splits ([384,384,256,...]) and saving 5.12 GiB/GPU + 16.7% W13 bandwidth!
    if (
        tp > 1
        and valid_local is not None
        and padded_local is not None
        and (valid_local % 128) != 0
        and hidden_dim > 0
        and (hidden_dim % 128) == 0
        and sm90_ok
        and hum_ok
    ):
        return True, valid_local, padded_local
    return False, None, None


def _tune_humming_indexed_w13_intervals(
    tuning: list[Any] | None, *, num_experts: int, is_gate_up: bool,
) -> list[Any] | None:
    """Bring forward the W13 block-M=16 tile on large-expert models."""
    if not is_gate_up or num_experts < 256 or not isinstance(tuning, list) or len(tuning) < 2:
        return tuning
    raw = os.getenv('LMDEPLOY_V41_HUMMING_W13_BM16_MIN_M', '1024')
    try:
        min_m_bm16 = int(raw)
    except ValueError:
        logger.warning('Invalid LMDEPLOY_V41_HUMMING_W13_BM16_MIN_M=%r. Using 1024.', raw)
        min_m_bm16 = 1024
    if min_m_bm16 <= 0:
        return tuning

    first, second = tuning[:2]
    for interval, block_m in ((first, 8), (second, 16)):
        if not isinstance(interval, (list, tuple)) or len(interval) != 3 or not isinstance(interval[2], dict):
            return tuning
        if not all(isinstance(bound, (int, float)) for bound in interval[:2]):
            return tuning
        shape = interval[2].get('block_shape')
        if not isinstance(shape, (list, tuple)) or not shape or shape[0] != block_m:
            return tuning
    if not (first[0] < min_m_bm16 < first[1] == second[0] < second[1]):
        return tuning
    return [[first[0], min_m_bm16, first[2]], [min_m_bm16, second[1], second[2]], *tuning[2:]]


class HummingIndexedV41MXFP4MoEImpl(FusedMoEV4FP4Impl):
    """TP-only (EP=1) SM90 Humming ``INDEXED`` MXFP4 MoE with N128/K128 packing
    & fused routing.

    Supports uniform TP8 ``gate_up N=640`` (``2*320``) and ``down`` valid
    ``K=288`` padded internally via Humming's ``pad_k_to_multiple=128``
    (``shape_k=384, use_packed_k_layout=True``, zero extra HBM vs ``K=320``) so
    both W13 and W2 use SM90 ``wgmma`` warp-specialized kernels with
    ``act_group_size=128``. Fuses dual W13/W2 block-aligned routing tables via
    :func:`v41_dual_route_layouts` and optional ``shared_out`` addition directly
    into :func:`v41_moe_weighted_sum`.
    """

    prefers_int32_topk_ids = True
    supports_partial_expert_repack = True
    supports_fused_shared_out = True
    requires_ep_all_reduce = False
    requires_weight_repack = True

    def __init__(
        self,
        *,
        top_k: int,
        num_experts: int,
        hidden_dim: int,
        ffn_dim: int,
        valid_ffn_dim: int | None = None,
        swiglu_limit: float = 10.0,
        scale_fmt: str | None = 'ue8m0',
        act_group_size: int = 128,
        act_group_size_w13: int | None = None,
        act_group_size_w2: int | None = None,
        use_w4a16: bool | None = None,
    ):
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_local_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.valid_ffn_dim = int(valid_ffn_dim) if valid_ffn_dim is not None else ffn_dim
        self.swiglu_limit = float(swiglu_limit)
        self.scale_fmt = scale_fmt
        if use_w4a16 is None:
            use_w4a16 = os.environ.get('LMDEPLOY_V41_HUMMING_INDEXED_W4A16', '0').strip().lower() in (
                '1', 'true', 'yes', 'on'
            )
        self.use_w4a16 = bool(use_w4a16)
        self.act_group_size_w13 = (
            int(act_group_size_w13)
            if act_group_size_w13 is not None
            else (act_group_size if hidden_dim % act_group_size == 0 else 32)
        )
        if act_group_size_w2 is not None:
            self.act_group_size_w2 = int(act_group_size_w2)
        elif not self.use_w4a16 and act_group_size == 128 and (self.valid_ffn_dim % 32 == 0):
            # Humming pad_k_to_multiple=128 enables packed-K SM90 wgmma with group_size=128
            # even when valid_ffn_dim % 128 != 0 (e.g. TP8 288 -> 384, TP4 576 -> 640).
            self.act_group_size_w2 = 128
        else:
            self.act_group_size_w2 = act_group_size if ffn_dim % act_group_size == 0 else 32
        self.act_group_size = act_group_size

        self._mod: tuple[Any, ...] | None = None
        self._cfg1: Any = None
        self._cfg2: Any = None
        self._ws2_1: torch.Tensor | None = None
        self._ws2_2: torch.Tensor | None = None
        self._locks: torch.Tensor | None = None
        self._w13_tuning: list[Any] | None = None
        self._w2_tuning: list[Any] | None = None
        self._w13_tuning_str: str | None = None
        self._w2_tuning_str: str | None = None
        self._compute_cfg_str = '{"gemm_type": "indexed"}'
        self._gate_up_repacked = False
        self._down_repacked = False
        self._needs_repack = False
        self._warned_unrepacked = False

    @property
    def _repacked(self) -> bool:
        """Return whether both gate/up and down weights are repacked for
        Humming MoE."""
        return self._gate_up_repacked and self._down_repacked

    def _is_unmaterialized_warmup(
        self,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        target_device: torch.device,
    ) -> bool:
        """Return whether Humming indexed MoE is in an unmaterialized warmup
        step."""
        if not _is_unmaterialized_warmup_allowed(gate_up_weight, down_weight, target_device):
            return False
        return (
            not self._gate_up_repacked
            and not self._down_repacked
            and not self._needs_repack
            and target_device.type != 'meta'
            and gate_up_weight.device == target_device
            and down_weight.device == target_device
        )

    def _use_w2_pad_k(self) -> bool:
        """Whether W2 uses Humming ``pad_k_to_multiple=128`` for packed-K SM90
        ``wgmma``."""
        return (
            not self.use_w4a16
            and self.act_group_size_w2 == 128
            and (self.valid_ffn_dim % 128) != 0
            and (self.valid_ffn_dim % 32) == 0
        )

    def set_act_group_size(self, act_group_size: int) -> None:
        """Set the activation quantization group size for Humming indexed
        MoE."""
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        if self._repacked and act_group_size != self.act_group_size:
            raise RuntimeError('Cannot change act_group_size after HummingIndexedV41MXFP4MoEImpl.update_weights().')
        self.act_group_size = act_group_size
        self.act_group_size_w13 = act_group_size if (self.hidden_dim % act_group_size == 0) else 32
        if not self.use_w4a16 and act_group_size == 128 and (self.valid_ffn_dim % 32 == 0):
            self.act_group_size_w2 = 128
        else:
            self.act_group_size_w2 = act_group_size if (self.ffn_dim % act_group_size == 0) else 32

    def _import_humming(self) -> tuple[Any, ...]:
        """Configure JIT paths and lazily import Humming kernel modules."""
        if self._mod is None:
            _ensure_cu13_jit_env()
            from humming import dtypes as hd
            from humming import ops as hops
            from humming.config import InputQuantizationMode
            from humming.forward import humming_forward
            from humming.schema.humming import HummingInputSchema
            from humming.schema.mxfp4 import Mxfp4WeightSchema
            from humming.transform import prepare_layer_config, transform_humming_tensors
            from humming.tune import get_heuristics_config

            self._mod = (
                hd,
                hops,
                InputQuantizationMode,
                humming_forward,
                HummingInputSchema,
                Mxfp4WeightSchema,
                prepare_layer_config,
                transform_humming_tensors,
                get_heuristics_config,
            )
        return self._mod

    def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True) -> None:
        """Invalidate repacked Humming indexed MoE weight state."""
        if gate_up:
            self._gate_up_repacked = False
            self._cfg1 = None
            self._ws2_1 = None
            self._w13_tuning = None
            self._w13_tuning_str = None
        if down:
            self._down_repacked = False
            self._cfg2 = None
            self._ws2_2 = None
            self._w2_tuning = None
            self._w2_tuning_str = None
        if gate_up or down:
            self._needs_repack = False
            self._warned_unrepacked = False

    def ensure_buffers(self, device: torch.device) -> None:
        """Allocate Humming indexed MoE synchronization locks and workspace
        tensors."""
        if device.type != 'cuda':
            return
        _, hops, *_ = self._import_humming()
        if self._locks is None or self._locks.device != device:
            self._locks = torch.zeros((hops.get_stream_k_locks_numel(device),), dtype=torch.int32, device=device)
        if self._ws2_1 is not None and self._ws2_1.device != device:
            self._ws2_1 = self._ws2_1.to(device)
        if self._ws2_2 is not None and self._ws2_2.device != device:
            self._ws2_2 = self._ws2_2.to(device)
        if not torch.cuda.is_current_stream_capturing():
            from lmdeploy.pytorch.kernels.cuda.v41_router_cuda import warmup_v41_router_cuda

            warmup_v41_router_cuda(device)

    def offload_residuals(self, device: torch.device) -> None:
        """Move residual Humming indexed MoE tensors to the requested
        device."""
        if self._ws2_1 is not None and self._ws2_1.device != device:
            self._ws2_1 = self._ws2_1.to(device)
        if self._ws2_2 is not None and self._ws2_2.device != device:
            self._ws2_2 = self._ws2_2.to(device)

    def release_weights(self, *, drop_residuals: bool = False) -> None:
        """Release Humming indexed MoE runtime locks and optional residuals."""
        self._locks = None
        if drop_residuals:
            self._ws2_1 = None
            self._ws2_2 = None
            self._cfg1 = None
            self._cfg2 = None
            self._w13_tuning = None
            self._w2_tuning = None
            self._w13_tuning_str = None
            self._w2_tuning_str = None
            self._gate_up_repacked = False
            self._down_repacked = False
            self._needs_repack = False
            self._warned_unrepacked = False

    def _transform_pair(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        rows: int,
        cols: int,
        act_group_size: int,
        *,
        is_gate_up: bool,
        pad_k_to_multiple: int = 0,
    ):
        """Transform MXFP4 weights and scales into Humming indexed kernel
        layout."""
        (
            hd,
            _,
            InputQuantizationMode,
            _,
            HummingInputSchema,
            Mxfp4WeightSchema,
            prepare_layer_config,
            transform_tensors,
            get_heuristics_config,
        ) = self._import_humming()
        w_u8 = weight.data.contiguous().view(torch.uint8)
        s_u8 = scale.data.contiguous().view(torch.uint8)
        if not is_gate_up and cols < self.ffn_dim:
            # Slice strictly valid W2 K-columns (e.g. 288 out of canonical 320) before Humming K-padding.
            w_u8 = w_u8[:, :, :cols // 2].contiguous()
            s_u8 = s_u8[:, :, :cols // 32].contiguous()
        elif self.valid_ffn_dim < self.ffn_dim:
            # Defense-in-depth: guarantee zero padding tail even after meta->to_empty materialization.
            if is_gate_up:
                w_u8[:, self.valid_ffn_dim:self.ffn_dim].zero_()
                w_u8[:, self.ffn_dim + self.valid_ffn_dim:].zero_()
                s_u8[:, self.valid_ffn_dim:self.ffn_dim].zero_()
                s_u8[:, self.ffn_dim + self.valid_ffn_dim:].zero_()
            else:
                w_u8[:, :, self.valid_ffn_dim // 2:].zero_()
                s_u8[:, :, self.valid_ffn_dim // 32:].zero_()
        w_schema, conv = Mxfp4WeightSchema()._convert_humming(
            {'weight': w_u8, 'weight_scale': s_u8},
            shape_n_stacks=[rows],
            shape_k_stacks=[cols],
            param_dtype=torch.bfloat16,
            num_experts=weight.shape[0],
        )
        if self.use_w4a16:
            in_schema = HummingInputSchema(a_dtype=hd.bfloat16)
        else:
            in_schema = HummingInputSchema(
                a_dtype=hd.float8e4m3,
                input_scale_group_size=act_group_size,
                input_scale_dtype=hd.float32,
                input_quant_mode=InputQuantizationMode.DynamicGroup,
            )
        cfg_kwargs: dict[str, Any] = dict(
            num_experts=weight.shape[0],
            torch_dtype=torch.bfloat16,
            device=weight.device,
            tensors=conv,
        )
        if is_gate_up and rows % 256 == 128:
            if w_u8.shape[1:] != (rows, cols // 2) or s_u8.shape[1:] != (rows, cols // 32):
                raise ValueError(f'Invalid W13 canonical data or scale layout for N={rows}, K={cols}')
            cfg_kwargs['pad_n_to_multiple'] = 128
        if pad_k_to_multiple > 0:
            cfg_kwargs['pad_k_to_multiple'] = pad_k_to_multiple
        cfg = prepare_layer_config(
            rows,
            cols,
            w_schema,
            in_schema,
            **cfg_kwargs,
        )
        if is_gate_up and rows % 256 == 128 and cfg.shape_n != rows:
            raise RuntimeError(f'Humming W13 expected N={rows}, got {cfg.shape_n}')
        transformed = transform_tensors(cfg, conv)
        # Subset configs only describe the transform, never a GEMM launch.
        tuning = None
        if weight.size(0) == self.num_experts:
            tuning = get_heuristics_config(layer_config=cfg, gemm_type='indexed', device=weight.device)
            tuning = _tune_humming_indexed_w13_intervals(tuning, num_experts=self.num_experts, is_gate_up=is_gate_up)
        return cfg, transformed['weight'], transformed['weight_scale'], transformed.get('weight_scale_2'), tuning

    @staticmethod
    def _select_block_m(tuning: list[Any] | None, valid_shape_m: int) -> int:
        """Select the optimal Humming M-tile block size for the active token
        count."""
        if tuning:
            for min_m, max_m, cfg in tuning:
                if min_m < valid_shape_m <= max_m:
                    return int(cfg['block_shape'][0])
            return int(tuning[-1][2]['block_shape'][0])
        return 16

    @torch.no_grad()
    def update_weights(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        gate_up_dirty_experts: list[int] | None = None,
        down_dirty_experts: list[int] | None = None,
        gate_up_staged: tuple[torch.Tensor, torch.Tensor] | None = None,
        down_staged: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Repack full or dirty-expert MXFP4 weights into Humming indexed
        format."""
        device = gate_up_weight.device
        live = (gate_up_weight, gate_up_scale, down_weight, down_scale)
        if self._repacked and not gate_up_dirty_experts and not down_dirty_experts:
            return live
        if device.type != 'cuda':
            self._needs_repack = True
            return live

        # Deferred offload reloads may still have CPU-resident secondary scales.
        self.ensure_buffers(device)
        return self._repack_pairs(live, gate_up_dirty_experts, down_dirty_experts, gate_up_staged, down_staged)

    def _repack_pairs(self, live, gate_up_dirty_experts, down_dirty_experts, gate_up_staged, down_staged):
        """Repack dirty or uninitialized expert weight pairs in place."""
        gate_up_weight, gate_up_scale, down_weight, down_scale = live
        device = gate_up_weight.device
        # Validate both transforms before committing either one. A subset config has
        # num_experts=len(dirty) and must never replace the full runtime config.
        plans = []
        for gate, packed, dirty, staged, weight, scale, cfg, ws2 in (
            (True, self._gate_up_repacked, gate_up_dirty_experts, gate_up_staged,
             gate_up_weight, gate_up_scale, self._cfg1, self._ws2_1),
            (False, self._down_repacked, down_dirty_experts, down_staged,
             down_weight, down_scale, self._cfg2, self._ws2_2),
        ):
            if packed and not dirty:
                continue
            w, s = weight, scale
            if packed:
                if (staged is None or dirty != sorted(set(dirty)) or dirty[0] < 0
                        or dirty[-1] >= self.num_experts or any(t.size(0) != len(dirty) for t in staged)):
                    raise RuntimeError('Expected sorted dirty IDs and matching staged canonical Humming experts.')
                w, s = (t.to(device) for t in staged)
            pad_k = not gate and self._use_w2_pad_k()
            new_cfg, nw, ns, nw2, tuning = self._transform_pair(
                w, s, 2 * self.ffn_dim if gate else self.hidden_dim,
                self.hidden_dim if gate else (self.valid_ffn_dim if pad_k else self.ffn_dim),
                self.act_group_size_w13 if gate else self.act_group_size_w2,
                is_gate_up=gate, pad_k_to_multiple=128 if pad_k else 0,
            )
            del w, s  # Drop this canonical upload before moving the other pair to the GPU.
            pairs = ((weight, nw), (scale, ns), (ws2, nw2))
            compatible = packed and cfg.weight_scale_2_type == new_cfg.weight_scale_2_type and all(
                (dst is None and src is None) or (
                    dst is not None and src is not None and dst.dtype == src.dtype
                    and dst.shape == (self.num_experts, *src.shape[1:]) and src.size(0) == len(dirty)
                ) for dst, src in pairs
            )
            if packed and not compatible and len(dirty) != self.num_experts:
                raise RuntimeError(
                    f'Incompatible Humming weight_scale_2_type ({cfg.weight_scale_2_type} -> '
                    f'{new_cfg.weight_scale_2_type}) or packed shape/dtype change. Reload all experts.'
                )
            plans.append((gate, dirty, compatible, pairs, new_cfg, tuning))

        for gate, dirty, compatible, pairs, new_cfg, tuning in plans:
            if compatible:
                idx = None if len(dirty) == self.num_experts else torch.tensor(dirty, device=device, dtype=torch.long)
                for dst, src in pairs:
                    if dst is not None:
                        # Byte view also supports FP8 scale tensors without index_copy kernels.
                        if idx is None:
                            dst.copy_(src)
                        else:
                            # Preserve dimension zero even for scalar-per-expert FP32 ws2.
                            dst.unsqueeze(-1).view(torch.uint8).index_copy_(
                                0, idx, src.unsqueeze(-1).view(torch.uint8))
            elif gate:
                self._cfg1, self._w13_tuning = new_cfg, tuning
                gate_up_weight, gate_up_scale, self._ws2_1 = (src for _, src in pairs)
                self._w13_tuning_str = json.dumps(tuning)
                self._gate_up_repacked = True
            else:
                self._cfg2, self._w2_tuning = new_cfg, tuning
                down_weight, down_scale, self._ws2_2 = (src for _, src in pairs)
                self._w2_tuning_str = json.dumps(tuning)
                self._down_repacked = True
        self._needs_repack = False
        self._warned_unrepacked = False
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] | None = None,
        shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute Humming indexed MXFP4 MoE forward with dual-block
        routing."""
        del expert_list
        num_tokens = hidden_states.size(0)
        if num_tokens == 0:
            return hidden_states.new_empty((0, self.hidden_dim))
        if not self._repacked:
            if not self._is_unmaterialized_warmup(gate_up_weight, down_weight, hidden_states.device):
                raise RuntimeError('HummingIndexedV41MXFP4MoEImpl requires update_weights() before forward().')
            if not self._warned_unrepacked:
                logger.warning(
                    'HummingIndexedV41MXFP4MoEImpl.forward() invoked before update_weights() '
                    '(unmaterialized empty_init/sleep(2) warmup); returning zeros until weights are finalized.'
                )
                self._warned_unrepacked = True
            out = hidden_states.new_zeros((num_tokens, self.hidden_dim))
            if shared_out is not None:
                if shared_out.dtype != out.dtype:
                    shared_out = shared_out.to(out.dtype)
                out.add_(shared_out)
            return out

        from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
        from lmdeploy.pytorch.kernels.cuda.moe.v4_swiglu_quant import v4_swiglu_and_quant_fp8
        from lmdeploy.pytorch.kernels.cuda.v41_router import (
            v41_dual_route_layouts,
            v41_moe_weighted_sum,
            v41_swiglu_clamp,
        )
        if self._locks is None or self._locks.device != hidden_states.device:
            self.ensure_buffers(hidden_states.device)

        _, _, _, humming_forward, *_ = self._import_humming()
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        ids = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        weights = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )

        valid_shape_m = num_tokens * self.top_k
        block_w13 = self._select_block_m(self._w13_tuning, valid_shape_m)
        block_w2 = self._select_block_m(self._w2_tuning, valid_shape_m)
        (s_ids1, e_ids1, n_pad1), (s_ids2, e_ids2, n_pad2) = v41_dual_route_layouts(
            ids, self.num_experts, block_w13, block_w2
        )

        if self.use_w4a16:
            x_in, x_s = x, None
        else:
            x_in, x_s = quant_fp8(
                x,
                group_size=self.act_group_size_w13,
                dtype=torch.float8_e4m3fn,
                scale_fmt='ue8m0',
            )

        gate_up = humming_forward(
            self._cfg1,
            x_in,
            gate_up_weight,
            gate_up_scale,
            weight_scale_2=self._ws2_1,
            input_scale=x_s,
            sorted_ids=s_ids1,
            expert_ids=e_ids1,
            num_tokens_padded=n_pad1,
            locks=self._locks,
            top_k=self.top_k,
            valid_shape_m=valid_shape_m,
            compute_config=self._compute_cfg_str,
            tuning_config=self._w13_tuning_str,
        )

        if gate_up.size(-1) != 2 * self.ffn_dim or gate_up.stride(-2) != 2 * self.ffn_dim:
            raise RuntimeError('Unexpected Humming gate/up output width or row stride.')
        if self.use_w4a16:
            act_in = v41_swiglu_clamp(gate_up, limit=self.swiglu_limit if self.swiglu_limit > 0 else None)
            act_s = None
        else:
            act_in, act_s = v4_swiglu_and_quant_fp8(
                gate_up,
                swiglu_limit=self.swiglu_limit,
                group_size=self.act_group_size_w2,
                dtype=torch.float8_e4m3fn,
                scale_fmt='ue8m0',
                valid_hidden=self.valid_ffn_dim if self._use_w2_pad_k() else None,
            )
        del gate_up

        down_out = humming_forward(
            self._cfg2,
            act_in,
            down_weight,
            down_scale,
            weight_scale_2=self._ws2_2,
            input_scale=act_s,
            sorted_ids=s_ids2,
            expert_ids=e_ids2,
            num_tokens_padded=n_pad2,
            locks=self._locks,
            top_k=1,
            valid_shape_m=valid_shape_m,
            compute_config=self._compute_cfg_str,
            tuning_config=self._w2_tuning_str,
        )
        return v41_moe_weighted_sum(
            down_out.view(num_tokens, self.top_k, self.hidden_dim),
            weights,
            ids,
            self.num_experts,
            shared_out=shared_out,
        )
