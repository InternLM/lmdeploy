# Copyright (c) OpenMMLab. All rights reserved.
"""Direct launch for GLM's full-vocabulary filter on Ascend 910C."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch

_VOCAB = 154880


@lru_cache(None)
def _launcher(device: torch.device):
    if not torch.npu.get_device_name(device.index).startswith('Ascend910_93'):
        return None
    path = Path(__file__).with_name('libvocab_restore.so')
    if not path.is_file():
        return None
    launch = ctypes.CDLL(str(path)).launch_restore
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int]
    launch.restype = None
    return launch


def try_restore(logits, indices, scores):
    """Internal only.

    Indices must be an unmodified full sort of logits.
    """
    if (logits.device.type != 'npu' or logits.ndim != 2 or logits.size(1) != _VOCAB
            or not 0 < logits.numel() < 2**31 or logits.dtype != torch.float32
            or scores.dtype != torch.float32 or indices.dtype != torch.int64):
        return None
    if any(t.shape != logits.shape or t.device != logits.device or not t.is_contiguous()
           or t.data_ptr() % 32 for t in (logits, indices, scores)):
        return None
    launch = _launcher(logits.device)
    if launch is None:
        return None
    output = torch.empty_like(logits)
    stream = torch.npu.current_stream(device=logits.device)
    launch(stream.npu_stream, logits.data_ptr(), scores.data_ptr(), indices.data_ptr(), output.data_ptr(),
           logits.size(0))
    return output
