# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe down projection and SiLU for the Qwen4 SM90 small-token geometry."""

from functools import cache

import cutlass.cute as cute
import torch
from cutlass import BFloat16
from cutlass.cute.runtime import make_fake_tensor

# Keep the reduction geometry of the Qwen4 release. Each tuple specifies the
# split-K cluster size, pipeline stages and output tile width.
MAX_TOKENS = 48
_RANK = 256
_STREAMS = 4
_WIDTH = 8192
_OUTPUTS = _RANK + _STREAMS
_OUTPUT_STRIDE = 272


@cache
def _compile(device: torch.device, tokens: int):
    from ._qwen4_hc_down_fma import HcDownSiluFma
    from ._qwen4_hc_down_mma import HcDownSiluMma

    fma = tokens <= 4
    if fma:
        rows, width = tokens, _WIDTH
        gemm = HcDownSiluFma(k=width, prefetch_weights=tokens == 1, rank=_RANK, hc=_STREAMS)
        args = (tokens, _WIDTH, 1)  # Runtime output width placeholder.
        options = '--enable-tvm-ffi --ptxas-options -maxrregcount=64'
    else:
        rows, width = cute.sym_int(), cute.sym_int()
        tile_n = 8 if tokens <= 16 else 16
        stages = 5 if tokens <= 32 else 4
        gemm = HcDownSiluMma(tile_n=tile_n, num_stages=stages, split_k=6, rank=_RANK, hc=_STREAMS)
        args = ()
        options = '--enable-tvm-ffi'

    with torch.cuda.device(device):
        x = make_fake_tensor(BFloat16, (rows, width), (cute.sym_int64(divisibility=8), 1), assumed_align=16)
        w = make_fake_tensor(BFloat16, (cute.sym_int(), width), (cute.sym_int64(divisibility=8), 1), assumed_align=16)
        y = make_fake_tensor(BFloat16, (rows, cute.sym_int()), (cute.sym_int64(), 1), assumed_align=2)
        return cute.compile(gemm, x, w, y, *args,
                            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options=options)


def hc_down_silu(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project BF16 ``[tokens, 8192]`` rows with ``[260, 8192]`` weights.

    Round the FP32 projection to BF16 before applying SiLU to the first 256 columns scaled by ``1/4``. The four
    remaining columns hold the injection logits. The two returned BF16 views share a row stride of 272.
    """
    tokens = x.size(0)
    # The MMA specializations accept a symbolic token count. Reuse one
    # compiled kernel for all token counts in each launch geometry.
    key = tokens if tokens <= 4 else (16 if tokens <= 16 else 32 if tokens <= 32 else MAX_TOKENS)
    launch = _compile(x.device, key)
    out = x.new_empty((tokens, _OUTPUT_STRIDE))[:, :_OUTPUTS]
    if tokens <= 4:
        launch(x, weight, out, _OUTPUTS)
    else:
        launch(x, weight, out)
    return out[:, :_RANK], out[:, _RANK:]
