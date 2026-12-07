# Copyright (c) OpenMMLab. All rights reserved.
"""Lazy access to the prebuilt Hopper Qwen4 selector."""

import ctypes
from pathlib import Path

import torch

_ABI_VERSION = 1


def load_qwen4_sampled_topk():
    """Return the optional launcher when the CUDA package provides its ABI."""
    library = Path(__file__).resolve().parents[3] / 'turbomind/lib/liblmdeploy_qwen4_sampled_topk.so'
    if not library.is_file():
        return None

    module = ctypes.CDLL(str(library))
    abi = getattr(module, 'lmdeploy_qwen4_sampled_topk_abi', None)
    if abi is None:
        return None
    abi.restype, abi.argtypes = ctypes.c_int, ()
    if abi() != _ABI_VERSION:
        return None

    launch = module.lmdeploy_qwen4_sampled_topk
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    launch.argtypes = (ptr, ptr, ptr, ptr, i32, i32, ctypes.c_int64, i32, ptr)
    launch.restype = i32

    def run(scores: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (scores.ndim != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1
                or scores.stride(0) < scores.size(1) or not scores.is_cuda or scores.numel() == 0
                or scores.size(0) >= 2**31 or scores.size(1) > 262144 or visible.shape != (scores.size(0), )
                or visible.dtype != torch.int32 or visible.device != scores.device or not visible.is_contiguous()
                or torch.cuda.get_device_capability(scores.device) != (9, 0)):
            raise ValueError('Expected Hopper FP32 score rows and corresponding contiguous CUDA int32 lengths.')

        rows, width = scores.shape
        with torch.cuda.device(scores.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('The sampled Qwen4 prefill selector requires an eager stream.')
            groups = torch.empty((rows, 512), dtype=torch.int32, device=scores.device)
            flags = torch.empty(rows, dtype=torch.uint8, device=scores.device)
            stream = torch.cuda.current_stream(scores.device)
            status = launch(scores.data_ptr(), visible.data_ptr(), groups.data_ptr(), flags.data_ptr(),
                            rows, width, scores.stride(0), scores.device.index, stream.cuda_stream)
            if status:
                raise RuntimeError(f'Qwen4 sampled top-k launch returned CUDA error {status}.')
            scores.record_stream(stream)
            visible.record_stream(stream)
        return groups, flags

    return run
