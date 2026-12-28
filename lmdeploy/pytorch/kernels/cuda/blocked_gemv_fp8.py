# Copyright (c) OpenMMLab. All rights reserved.
"""Small-M CUDA W8A16 GEMV for canonical block-32 FP8 (E4M3) weights.

Reads the already-stored contiguous ``float8_e4m3fn`` weight ``[N, K]`` and
``float32`` block scale ``[N // 32, K // 32]`` directly with zero extra weight
memory, zero repacking, and a single deterministic kernel launch (no atomics
and no separate split-K reduction kernel).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import stat
import sys
import tempfile
import threading
from types import ModuleType

import torch
from lmdeploy.utils import get_logger

from lmdeploy.pytorch import envs

logger = get_logger('lmdeploy')

_ENV_ENABLE = 'LMDEPLOY_V41_FP8_B32_GEMV'
_FALSE_VALUES = frozenset(('0', 'false', 'no', 'off', ''))
_BLOCK_SIZE = 32
_MIN_CAPABILITY = (8, 9)
DEFAULT_MAX_M = 4
MAX_M = DEFAULT_MAX_M

_THREAD_LOCK = threading.Lock()
_EXT_CACHE: dict[tuple[int, int], ModuleType] = {}
_EXT_FAILED: set[tuple[int, int]] = set()

# Note: include <c10/cuda/CUDAStream.h> and <c10/cuda/CUDAGuard.h> rather than
# <ATen/cuda/CUDAContext.h>, because CUDAContextLight.h pulls in cusparse.h
# which may be absent in minimal inference containers.
_CUDA_SRC = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

__device__ __forceinline__ __half2 e4m3x2_to_half2(uint16_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return *reinterpret_cast<__half2*>(&out);
}

// Each CTA runs GPC independent row-groups; each row-group uses WPR warps to
// compute RPG output rows across K with 16-byte (16 FP8) coalesced loads per
// lane. Both W and X are unpacked to FP32 exactly once per 4-element chunk,
// keeping register pressure low for M <= 4.
// Requires N % 32 == 0, K % 32 == 0, 1 <= M <= TM, 16-byte aligned X and W,
// and RPG dividing 32 (so all RPG rows in a group share one scale row).
template <int TM, int WPR, int RPG, int GPC>
__global__ void fp8_b32_gemv_u4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
  static_assert(32 % RPG == 0, "RPG must divide block size 32");
  static_assert(WPR == 1 || (32 % (RPG * GPC) == 0),
                "RPG * GPC must divide block size 32 when using __syncthreads");
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group = warp_id / WPR;
  const int warp_in_row = warp_id % WPR;
  const int n_base = (blockIdx.x * GPC + group) * RPG;
  if (n_base >= N) return;

  const int k_blk = K >> 5;
  const int k_wu4 = K >> 4;
  const int k_xu4 = K >> 3;
  const float* s_row = S + static_cast<size_t>(n_base >> 5) * k_blk;
  const uint32_t* s_u32_row = reinterpret_cast<const uint32_t*>(s_row);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(W);

  float acc[RPG][TM];
  #pragma unroll
  for (int r = 0; r < RPG; ++r) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
  }

  for (int k = (warp_in_row * 32 + lane) * 16; k < K; k += WPR * 512) {
    // Load raw FP32 scale bits as uint32 so --use_fast_math (FTZ) cannot flush
    // UE8M0 code 0 (2^-127, bit pattern 0x00400000) to zero before inspection.
    const uint32_t s_bits = __ldg(s_u32_row + (k >> 5));
    const int k_wu = k >> 4;
    const int k_xu = k >> 3;

    uint4 w_regs[RPG];
    #pragma unroll
    for (int r = 0; r < RPG; ++r) {
      w_regs[r] = __ldg(w_u4 + static_cast<size_t>(n_base + r) * k_wu4 + k_wu);
    }

    uint4 x_lo[TM], x_hi[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < M) {
        const uint4* xm = x_u4 + static_cast<size_t>(m) * k_xu4 + k_xu;
        x_lo[m] = __ldg(xm);
        x_hi[m] = __ldg(xm + 1);
      }
    }

    float dot[RPG][TM];
    #pragma unroll
    for (int r = 0; r < RPG; ++r) {
      #pragma unroll
      for (int m = 0; m < TM; ++m) dot[r][m] = 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf0[TM], xf1[TM];
      const int j = (i & 1) << 1;
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < M) {
          const __nv_bfloat162* xp =
              reinterpret_cast<const __nv_bfloat162*>(i < 2 ? &x_lo[m] : &x_hi[m]);
          xf0[m] = __bfloat1622float2(xp[j]);
          xf1[m] = __bfloat1622float2(xp[j + 1]);
        }
      }
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        const uint32_t w4 = reinterpret_cast<const uint32_t*>(&w_regs[r])[i];
        const float2 wf0 = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(w4 & 0xFFFFu)));
        const float2 wf1 = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(w4 >> 16)));
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < M) {
            dot[r][m] = fmaf(wf0.x, xf0[m].x, dot[r][m]);
            dot[r][m] = fmaf(wf0.y, xf0[m].y, dot[r][m]);
            dot[r][m] = fmaf(wf1.x, xf1[m].x, dot[r][m]);
            dot[r][m] = fmaf(wf1.y, xf1[m].y, dot[r][m]);
          }
        }
      }
    }

    if (__builtin_expect(s_bits == 0x00400000u, 0)) {
      // UE8M0 code 0 (2^-127): scale in two normal-FP32 non-FTZ steps (2^-63 * 2^-64).
      constexpr float kTwoPowM63 = 1.0842021724855044e-19f;
      constexpr float kTwoPowM64 = 5.421010862427522e-20f;
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < M) {
            const float scaled = __fmul_rn(__fmul_rn(dot[r][m], kTwoPowM63), kTwoPowM64);
            acc[r][m] = __fadd_rn(acc[r][m], scaled);
          }
        }
      }
    } else if (__builtin_expect(
                   (s_bits & 0x7F800000u) == 0x7F800000u && (s_bits & 0x007FFFFFu) != 0u, 0)) {
      // UE8M0 code 255 / NaN scale: propagate canonical quiet NaN.
      const float qnan = __int_as_float(0x7fc00000);
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < M) acc[r][m] = qnan;
        }
      }
    } else {
      const float s = __uint_as_float(s_bits);
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < M) acc[r][m] = fmaf(dot[r][m], s, acc[r][m]);
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < RPG; ++r) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], off);
      }
    }
  }

  if constexpr (WPR == 1) {
    if (lane == 0) {
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < M) {
          #pragma unroll
          for (int r = 0; r < RPG; ++r) {
            Y[static_cast<size_t>(m) * N + n_base + r] = __float2bfloat16(acc[r][m]);
          }
        }
      }
    }
  } else {
    __shared__ float smem[GPC][RPG][TM][WPR];
    if (lane == 0) {
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) smem[group][r][m][warp_in_row] = acc[r][m];
      }
    }
    __syncthreads();
    if (warp_in_row == 0 && lane < WPR) {
      const unsigned mask = (WPR == 32) ? 0xFFFFFFFFu : ((1u << WPR) - 1u);
      #pragma unroll
      for (int r = 0; r < RPG; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < M) {
            float v = smem[group][r][m][lane];
            #pragma unroll
            for (int off = WPR >> 1; off > 0; off >>= 1) {
              v += __shfl_down_sync(mask, v, off);
            }
            if (lane == 0) {
              Y[static_cast<size_t>(m) * N + n_base + r] = __float2bfloat16(v);
            }
          }
        }
      }
    }
  }
}

static inline int select_cfg(int m, int n, int k) {
  if (m == 1) {
    if (n <= 512 && k >= 4096) return 6;   // WPR=16, RPG=1, GPC=1 (e.g. wkv 512x5120)
    if (n <= 640 && k >= 4096) return 4;   // WPR=8,  RPG=1, GPC=1 (e.g. sh_w13 TP8)
    if (n <= 1280 && k >= 4096) return 5;  // WPR=8,  RPG=2, GPC=1 (e.g. sh_w13 TP4)
    if (n <= 2048 && k >= 4096) return 2;  // WPR=4,  RPG=1, GPC=2 (e.g. fused wq_a_wkv)
    if (n >= 4096 && k >= 4096) return 3;  // WPR=4,  RPG=4, GPC=1 (e.g. engram_wkv)
    if (n <= 5120 && k >= 1280) return 3;  // WPR=4,  RPG=4, GPC=1 (e.g. wq_b TP8, wo_b TP4)
    return 0;                              // WPR=1,  RPG=2, GPC=4 (e.g. wq_b TP4, wo_b TP8, sh_w2)
  }
  if (m == 2) {
    if (n <= 640 && k >= 4096) return 4;   // WPR=8,  RPG=1, GPC=1
    if (n <= 1280 && k >= 4096) return 2;  // WPR=4,  RPG=1, GPC=2
    if (n <= 2048 && k >= 4096) return 3;  // WPR=4,  RPG=4, GPC=1
    if (n >= 8192) return 1;               // WPR=1,  RPG=4, GPC=4
    return 0;                              // WPR=1,  RPG=2, GPC=4
  }
  // m in {3, 4}
  if (n <= 512 && k >= 4096) return 5;     // WPR=8,  RPG=2, GPC=1
  if (n <= 640 && k >= 4096) return 2;     // WPR=4,  RPG=1, GPC=2
  if (n <= 2048 && k >= 4096) return 3;    // WPR=4,  RPG=4, GPC=1
  if (k <= 288) return 0;                  // WPR=1,  RPG=2, GPC=4
  return 1;                                // WPR=1,  RPG=4, GPC=4
}

void fp8_b32_gemv_u4(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor y) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && s.dim() == 2 && y.dim() == 2,
              "fp8_b32_gemv_u4 expects 2D tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kFloat8_e4m3fn &&
              s.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kBFloat16,
              "fp8_b32_gemv_u4 expects (bf16, fp8_e4m3fn, fp32, bf16) tensors");
  const int m = static_cast<int>(x.size(0));
  const int k = static_cast<int>(x.size(1));
  const int n = static_cast<int>(w.size(0));
  TORCH_CHECK(m >= 1 && m <= 4, "fp8_b32_gemv_u4 supports 1 <= M <= 4, got ", m);
  TORCH_CHECK(n > 0 && (n % 32) == 0 && k > 0 && (k % 32) == 0,
              "fp8_b32_gemv_u4 requires positive N, K divisible by 32, got N=", n, " K=", k);
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && s.is_cuda() && y.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.device() == w.device() && x.device() == s.device() && x.device() == y.device(),
              "inputs must be on the same CUDA device");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && s.is_contiguous() && y.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(w.size(1) == k && s.size(0) == (n / 32) && s.size(1) == (k / 32) &&
              y.size(0) == m && y.size(1) == n, "shape mismatch");

  c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* sp = s.data_ptr<float>();
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int cfg = select_cfg(m, n, k);

  #define LAUNCH_U4(TM, WPR, RPG, GPC) do {                                                \
    constexpr int tile_n = (RPG) * (GPC);                                                  \
    const int grid = (n + tile_n - 1) / tile_n;                                            \
    fp8_b32_gemv_u4_kernel<TM, WPR, RPG, GPC><<<grid, (WPR) * (GPC) * 32, 0, stream>>>(   \
        xp, wp, sp, yp, m, n, k);                                                          \
  } while (0)

  #define DISPATCH_COMMON(TM) do {          \
    switch (cfg) {                          \
      case 0: LAUNCH_U4(TM, 1, 2, 4); break; \
      case 1: LAUNCH_U4(TM, 1, 4, 4); break; \
      case 2: LAUNCH_U4(TM, 4, 1, 2); break; \
      case 3: LAUNCH_U4(TM, 4, 4, 1); break; \
      case 4: LAUNCH_U4(TM, 8, 1, 1); break; \
      case 5: LAUNCH_U4(TM, 8, 2, 1); break; \
      default: LAUNCH_U4(TM, 1, 2, 4); break; \
    }                                       \
  } while (0)

  if (m == 1) {
    if (cfg == 6) {
      LAUNCH_U4(1, 16, 1, 1);
    } else {
      DISPATCH_COMMON(1);
    }
  } else if (m == 2) {
    DISPATCH_COMMON(2);
  } else {
    DISPATCH_COMMON(4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  #undef LAUNCH_U4
  #undef DISPATCH_COMMON
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_b32_gemv_u4", &fp8_b32_gemv_u4, "Block-32 FP8 W8A16 CUDA GEMV");
}
"""


def _source_hash() -> str:
    """Compute a content hash of the CUDA source and PyTorch/CUDA toolchain."""
    h = hashlib.sha256()
    h.update(_CUDA_SRC.encode('utf-8'))
    h.update(f'|torch={torch.__version__}|cuda={torch.version.cuda}|py={sys.version_info[0]}.{sys.version_info[1]}'
             .encode())
    return h.hexdigest()[:8]


def _get_cache_root() -> str:
    """Return the per-user JIT extension cache root for FP8 block-32 GEMV."""
    uid = os.getuid() if hasattr(os, 'getuid') else 0
    ext_dir = os.environ.get('TORCH_EXTENSIONS_DIR', '').strip()
    if ext_dir:
        return os.path.join(ext_dir, f'lmdeploy_{uid}')
    xdg_cache = os.environ.get('XDG_CACHE_HOME', '').strip()
    if xdg_cache:
        return os.path.join(xdg_cache, 'lmdeploy')
    return os.path.join(tempfile.gettempdir(), f'lmdeploy_{uid}')


def _verify_owned_dir(path: str) -> None:
    """Verify that a cache directory is a real directory owned by the current
    user."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f'Cache directory is not a regular directory: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache directory {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f'Cache directory {path} is group/world-writable (mode={oct(st.st_mode)})')


def _verify_owned_file(path: str) -> None:
    """Verify that a compiled shared library is a regular file owned by the
    user."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f'Cache file is not a regular file: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache file {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f'Cache file {path} is group/world-writable (mode={oct(st.st_mode)})')


def _ensure_private_dir(path: str) -> None:
    """Create a cache directory tree with private owner-only permissions."""
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    # Verify via lstat BEFORE any permission change, then harden via O_NOFOLLOW fd.
    _verify_owned_dir(path)
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f'Cache directory is not a regular directory: {path}')
        if hasattr(os, 'getuid') and st.st_uid != os.getuid():
            raise PermissionError(f'Cache directory {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
        if (st.st_mode & 0o022) != 0:
            raise PermissionError(f'Cache directory {path} is group/world-writable (mode={oct(st.st_mode)})')
        if (st.st_mode & 0o777) != 0o700 and hasattr(os, 'fchmod'):
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _harden_new_file(path: str, mode: int) -> None:
    """Verify ownership and apply restrictive permissions to a newly written
    file."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f'Cache file is not a regular file: {path}')
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
        raise PermissionError(f'Cache file {path} is owned by uid {st.st_uid}, expected {os.getuid()}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise PermissionError(f'Cache file is not a regular file: {path}')
        if hasattr(os, 'getuid') and fst.st_uid != os.getuid():
            raise PermissionError(f'Cache file {path} is owned by uid {fst.st_uid}, expected {os.getuid()}')
        if hasattr(os, 'fchmod'):
            os.fchmod(fd, mode)
    finally:
        os.close(fd)
    _verify_owned_file(path)


def _get_build_dir_and_name(arch: tuple[int, int]) -> tuple[str, str]:
    """Build the architecture-tagged build directory and module name for
    JIT."""
    major, minor = arch
    sha8 = _source_hash()
    tag = f'sm{major}{minor}_{sha8}'
    return os.path.join(_get_cache_root(), f'lmdeploy_fp8_b32_gemv_{tag}'), f'_lmdeploy_fp8_b32_gemv_{tag}'


def _import_so(ext_name: str, so_path: str) -> ModuleType:
    """Load a verified compiled extension shared library as a Python module."""
    _verify_owned_file(so_path)
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to create module spec for {so_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _try_load_ready(cache_root: str, build_dir: str, ext_name: str) -> ModuleType | None:
    """Attempt to load a previously compiled extension without invoking
    ninja."""
    if not os.path.lexists(cache_root):
        return None
    _verify_owned_dir(cache_root)
    if not os.path.lexists(build_dir):
        return None
    _verify_owned_dir(build_dir)
    ready_path = os.path.join(build_dir, '.ready')
    if not os.path.lexists(ready_path):
        return None
    _verify_owned_file(ready_path)
    try:
        with open(ready_path, encoding='utf-8') as f:
            so_name = f.read().strip()
        if not so_name or os.path.basename(so_name) != so_name:
            return None
        so_path = os.path.join(build_dir, so_name)
        if not os.path.lexists(so_path):
            return None
        return _import_so(ext_name, so_path)
    except FileNotFoundError:
        return None


def _resolve_arch(device: torch.device | str | int | None = None) -> tuple[int, int] | None:
    """Resolve the CUDA SM compute capability tuple for the target device."""
    if not torch.cuda.is_available():
        return None
    if device is None:
        cap = torch.cuda.get_device_capability()
    else:
        dev = torch.device(device)
        if dev.type != 'cuda':
            return None
        cap = torch.cuda.get_device_capability(dev)
    return (int(cap[0]), int(cap[1]))


def is_fp8_b32_gemv_enabled() -> bool:
    """Return whether the block-32 FP8 CUDA GEMV fast path is enabled."""
    raw = os.environ.get(_ENV_ENABLE)
    if raw is not None:
        return raw.strip().lower() not in _FALSE_VALUES
    return bool(getattr(envs, 'v41_fp8_b32_gemv', True))


def _load_extension(device: torch.device | str | int | None = None, *, allow_build: bool = True) -> ModuleType | None:
    """Load or JIT-compile the FP8 block-32 GEMV CUDA extension for the
    device."""
    if not is_fp8_b32_gemv_enabled():
        return None
    arch = _resolve_arch(device)
    if arch is None or arch < _MIN_CAPABILITY:
        return None
    cached = _EXT_CACHE.get(arch)
    if cached is not None:
        return cached
    if arch in _EXT_FAILED or not allow_build:
        return None

    with _THREAD_LOCK:
        cached = _EXT_CACHE.get(arch)
        if cached is not None:
            return cached
        if arch in _EXT_FAILED:
            return None

        cache_root = _get_cache_root()
        build_dir, ext_name = _get_build_dir_and_name(arch)
        try:
            mod = _try_load_ready(cache_root, build_dir, ext_name)
            if mod is not None:
                _EXT_CACHE[arch] = mod
                return mod

            try:
                import fcntl
            except ImportError:
                fcntl = None

            _ensure_private_dir(cache_root)
            _ensure_private_dir(build_dir)

            lock_path = os.path.join(build_dir, '.lock')
            lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
            lock_fd = os.open(lock_path, lock_flags, 0o600)
            try:
                _verify_owned_file(lock_path)
                if fcntl is not None:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)

                mod = _try_load_ready(cache_root, build_dir, ext_name)
                if mod is None:
                    from torch.utils.cpp_extension import load_inline

                    major, minor = arch
                    mod = load_inline(
                        name=ext_name,
                        cpp_sources='',
                        cuda_sources=_CUDA_SRC,
                        extra_cuda_cflags=[
                            '-O3',
                            '--use_fast_math',
                            f'-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}',
                        ],
                        build_directory=build_dir,
                        verbose=False,
                        with_cuda=True,
                    )
                    so_file = getattr(mod, '__file__', None)
                    if not so_file or not os.path.lexists(so_file):
                        raise RuntimeError(f'load_inline did not produce a shared library for {ext_name}')
                    _harden_new_file(so_file, 0o700)
                    ready_path = os.path.join(build_dir, '.ready')
                    tmp_path = f'{ready_path}.tmp.{os.getpid()}.{threading.get_ident()}'
                    tmp_flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
                    fd = os.open(tmp_path, tmp_flags, 0o600)
                    if hasattr(os, 'fchmod'):
                        os.fchmod(fd, 0o600)
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        f.write(os.path.basename(so_file))
                    os.replace(tmp_path, ready_path)
            finally:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

            _EXT_CACHE[arch] = mod
            return mod
        except Exception as exc:
            _EXT_FAILED.add(arch)
            logger.warning(
                'Failed to build/load block-32 FP8 CUDA GEMV for sm_%d%d; falling back to BF16 cuBLAS: %s',
                arch[0],
                arch[1],
                exc,
            )
            return None


def warmup_fp8_b32_gemv(device: torch.device | str | int | None = None) -> bool:
    """Compile or load the block-32 FP8 CUDA GEMV extension ahead of
    capture."""
    if not is_fp8_b32_gemv_enabled():
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return _load_extension(device, allow_build=False) is not None
    return _load_extension(device, allow_build=True) is not None


def can_use_fp8_b32_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    max_m: int = DEFAULT_MAX_M,
) -> bool:
    """Check whether ``(x, weight, scale)`` can run on the CUDA GEMV kernel."""
    if not is_fp8_b32_gemv_enabled():
        return False
    if x.dim() != 2 or weight.dim() != 2 or scale.dim() != 2:
        return False
    m, k = x.shape
    if m < 1 or m > max_m or m > DEFAULT_MAX_M:
        return False
    n, wk = weight.shape
    if wk != k or n <= 0 or k <= 0 or (n % _BLOCK_SIZE) != 0 or (k % _BLOCK_SIZE) != 0:
        return False
    if scale.shape != (n // _BLOCK_SIZE, k // _BLOCK_SIZE):
        return False
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32):
        return False
    if not (x.is_cuda and weight.is_cuda and scale.is_cuda):
        return False
    if x.device != weight.device or x.device != scale.device:
        return False
    if not (x.is_contiguous() and weight.is_contiguous() and scale.is_contiguous()):
        return False
    if (x.data_ptr() & 15) != 0 or (weight.data_ptr() & 15) != 0:
        return False
    return True


def try_fp8_b32_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor | None = None,
    max_m: int = DEFAULT_MAX_M,
) -> torch.Tensor | None:
    """Run block-32 FP8 CUDA GEMV if eligible and available; else return
    None."""
    if not can_use_fp8_b32_gemv(x, weight, scale, max_m=max_m):
        return None
    allow_build = not torch.cuda.is_current_stream_capturing()
    ext = _load_extension(x.device, allow_build=allow_build)
    if ext is None:
        return None
    if out is None:
        out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
    elif not (out.is_cuda and out.is_contiguous() and out.dtype == torch.bfloat16
              and out.device == x.device and out.shape == (x.size(0), weight.size(0))):
        return None
    ext.fp8_b32_gemv_u4(x, weight, scale, out)
    return out


def fp8_b32_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x @ dequant(weight, scale).T`` for ``1 <= M <= 4`` BF16
    ``x``."""
    if not can_use_fp8_b32_gemv(x, weight, scale, max_m=DEFAULT_MAX_M):
        raise ValueError(
            f'Unsupported inputs for fp8_b32_gemv: x={tuple(x.shape)}/{x.dtype}, '
            f'weight={tuple(weight.shape)}/{weight.dtype}, scale={tuple(scale.shape)}/{scale.dtype}'
        )
    allow_build = not torch.cuda.is_current_stream_capturing()
    ext = _load_extension(x.device, allow_build=allow_build)
    if ext is None:
        raise RuntimeError('Block-32 FP8 CUDA GEMV extension is unavailable on this device.')
    if out is None:
        out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
    elif not (out.dim() == 2 and out.is_cuda and out.is_contiguous() and out.dtype == torch.bfloat16
              and out.device == x.device and out.shape == (x.size(0), weight.size(0))):
        raise ValueError(f'Unsupported out tensor for fp8_b32_gemv: {tuple(out.shape)}/{out.dtype}/{out.device}')
    ext.fp8_b32_gemv_u4(x, weight, scale, out)
    return out
