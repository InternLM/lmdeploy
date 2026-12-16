# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""910C rejection recovery for GLM-5.3-Flash using the no-draft-probs policy."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _launch(device):
    if not torch.npu.get_device_name(device.index).startswith('Ascend910_93'):
        return None
    library = Path(__file__).with_name('librecover.so')
    if not library.is_file():
        raise RuntimeError(f'Missing {library}. Run build.sh or disable LMDEPLOY_ASCEND_FUSED_RECOVERY.')
    launch = ctypes.CDLL(str(library)).launch_recover
    launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4
    launch.restype = None
    return launch


def try_recover(probs, draft, rejected, seeds, offsets, output):
    """Write only the first rejected position of each row, on the current stream.

    Called after Triton acceptance. The probabilities are flattened FP32
    softmax rows. The caller must not pass a draft probability distribution.
    """
    device = probs.device
    if device.type != 'npu' or rejected.ndim != 1:
        return False
    rows = rejected.numel()
    if not 1 <= rows <= 48 or output.shape != (rows, 4):
        return False
    if probs.shape != (3 * rows, 154880) or draft.shape != (3 * rows,):
        return False
    if probs.dtype != torch.float32 or any(t.dtype != torch.int32 for t in (draft, rejected, output)):
        return False
    if any(t.device != device or not t.is_contiguous() for t in (probs, draft, rejected, output)):
        return False
    if probs.data_ptr() % 32:
        return False
    for t in (seeds, offsets):
        if (t is None or t.device != device or t.dtype != torch.int64 or t.shape != (rows,)
                or not 0 <= t.stride(0) <= 2**20):
            return False
    launch = _launch(device)
    if launch is None:
        return False
    # Up to 144 partial (score, token_id) pairs across all rows.
    scratch = torch.empty(288, dtype=torch.int32, device=device) if rows <= 36 else None
    stream = torch.npu.current_stream(device)
    launch(stream.npu_stream, probs.data_ptr(), draft.data_ptr(), rejected.data_ptr(), seeds.data_ptr(),
           offsets.data_ptr(), output.data_ptr(), scratch.data_ptr() if scratch is not None else None,
           rows, 3, seeds.stride(0), offsets.stride(0))
    return True
