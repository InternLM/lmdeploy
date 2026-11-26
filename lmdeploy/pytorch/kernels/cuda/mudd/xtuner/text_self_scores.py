# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper controller for the eight BF16 scores of a two-source text Self
route."""
from ctypes import c_void_p
from functools import cache, lru_cache
from pathlib import Path
from threading import Lock

import torch

from lmdeploy.utils import get_logger

from .source_pair import self2_gelu

# Shared storage for one BF16 input row and an [8, 4096] projection.
_SHARED_BYTES = (1 + 8) * 4096 * 2
_KERNEL_NAME = b'text_self_scores'
_POINTER_TYPES = (c_void_p,) * 8
_init_lock = Lock()


def _result(result):
    status, *values = result
    if status.value:
        raise RuntimeError(f'{status.name} ({status.value})')
    return values[0] if values else None


@lru_cache(maxsize=1)
def _compile():
    from cuda.bindings import nvrtc

    source = Path(__file__).with_suffix('.cu').read_bytes()
    program = _result(nvrtc.nvrtcCreateProgram(source, b'text_self_scores.cu', 0, [], []))
    try:
        options = [b'--gpu-architecture=sm_90a', b'--std=c++17', b'--fmad=true']
        status, = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status.value:
            log = bytearray(_result(nvrtc.nvrtcGetProgramLogSize(program)))
            _result(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors='replace').rstrip('\0'))
        binary = bytearray(_result(nvrtc.nvrtcGetCUBINSize(program)))
        _result(nvrtc.nvrtcGetCUBIN(program, binary))
        return bytes(binary)
    finally:
        _result(nvrtc.nvrtcDestroyProgram(program))


def _aligned(tensor, alignment):
    # Contiguous views can begin partway through an allocation. Allocate an
    # aligned copy only when a vector load would otherwise be misaligned.
    if tensor.is_contiguous() and tensor.data_ptr() % alignment == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


class _TextSelfScores:
    def __init__(self, device, driver, module, function):
        self.device = device
        self.driver = driver
        self.module = module
        self.function = function
        # Index the exact BF16 GELU from the reference by its input bit pattern.
        self.gelu = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        self2_gelu[(256,)](self.gelu, 65536, XBLOCK=256, num_warps=4, enable_fp_fusion=True)
        # The table is shared across subsequently loaded models and streams.
        torch.cuda.current_stream(device).synchronize()

    def __call__(self, x, gain, packed_w1, w2, bias):
        with torch.cuda.device(self.device):
            x = _aligned(x, 8)
            gain = _aligned(gain, 8)
            packed_w1 = _aligned(packed_w1, 16)
            w2 = _aligned(w2, 4)
            bias = bias.contiguous()
            rows = x.size(0)
            sums = x.new_empty(rows, dtype=torch.float32)
            probs = x.new_empty((rows, 8))
            pointers = tuple(t.data_ptr() for t in (x, gain, packed_w1, w2, bias, self.gelu, sums, probs))
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _result(self.driver.cuLaunchKernel(self.function, rows, 1, 1, 512, 1, 1, _SHARED_BYTES, stream,
                                               (pointers, _POINTER_TYPES), 0))
        return sums, probs


@cache
def _runtime(device):
    try:
        from cuda.bindings import driver

        module = _result(driver.cuModuleLoadData(_compile()))
        try:
            function = _result(driver.cuModuleGetFunction(module, _KERNEL_NAME))
            attribute = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _result(driver.cuFuncSetAttribute(function, attribute, _SHARED_BYTES))
        except Exception:
            _result(driver.cuModuleUnload(module))
            raise
    except (ImportError, OSError, RuntimeError) as exc:
        get_logger('lmdeploy').warning('Hopper text Self-MUDD kernel unavailable on %s: %s', device, exc)
        return None
    return _TextSelfScores(device, driver, module, function)


def prepare_text_self_scores(w1):
    """Prepare a shared device controller and layer-owned W1 at weight-load
    time."""
    if w1.device.type != 'cuda' or w1.dtype != torch.bfloat16 or w1.shape != (8, 4096):
        return None
    with torch.cuda.device(w1.device):
        if torch.cuda.get_device_capability(w1.device) != (9, 0):
            return None
        with _init_lock:
            controller = _runtime(w1.device)
        if controller is None:
            return None
        packed_w1 = w1.detach().reshape(8, 256, 2, 8).permute(1, 2, 0, 3).contiguous()
        return controller, packed_w1
