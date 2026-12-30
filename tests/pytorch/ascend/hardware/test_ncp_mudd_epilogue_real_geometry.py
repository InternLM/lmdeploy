# Copyright (c) OpenMMLab. All rights reserved.
"""Real 9B D=4096 smoke tests for fused MUDD epilogues on Ascend.

Covers the reviewed SIGSEGV on triton_ascend 3.2.2 (runtime pointer merge) and
the stale-stride / 2D-R=1 layout bugs.
"""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.ncp_mudd_epilogue import (  # noqa: E402
    fused_cross_mudd_epilogue,
    fused_self_mudd_epilogue,
)

D = 4096


def test_fused_self_mudd_epilogue_real_d4096():
    rows, R = 8, 4
    base = torch.randn((rows, D), dtype=torch.bfloat16, device='npu')
    mixed = torch.randn((rows, R, D), dtype=torch.float32, device='npu')
    gain = torch.randn((R, D), dtype=torch.float32, device='npu')
    inv = torch.rand((rows, R), dtype=torch.float32, device='npu')
    out = fused_self_mudd_epilogue(mixed, base, gain, inv)
    assert out is not None and len(out) == R
    for r in range(R):
        ref = (base.float() + (mixed[:, r] * inv[:, r:r + 1]) * gain[r]).to(torch.bfloat16)
        assert out[r].shape == (rows, D)
        torch.testing.assert_close(out[r].float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_fused_self_mudd_epilogue_2d_r1_noncontiguous():
    rows = 8
    mixed = torch.randn((D, rows), dtype=torch.float32, device='npu').t()  # non-contiguous 2D
    base = torch.randn((rows, D), dtype=torch.bfloat16, device='npu')
    gain = torch.randn((1, D), dtype=torch.float32, device='npu')
    out = fused_self_mudd_epilogue(mixed, base, gain)
    assert out is not None and len(out) == 1
    ref = (base.float() + mixed * gain[0]).to(torch.bfloat16)
    torch.testing.assert_close(out[0].float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_fused_cross_mudd_epilogue_real_d4096():
    rows, R = 8, 4
    mixed = torch.randn((rows, R, D), dtype=torch.float32, device='npu')
    bases = [torch.randn((rows, D), dtype=torch.bfloat16, device='npu') for _ in range(R)]
    gain = torch.randn((R, D), dtype=torch.float32, device='npu')
    gate = torch.randn((R, ), dtype=torch.float32, device='npu')
    out = fused_cross_mudd_epilogue(mixed, bases, gain, gate)
    assert out is not None and len(out) == R
    for r in range(R):
        ref = (bases[r].float() + gate[r] * (mixed[:, r] * gain[r])).to(torch.bfloat16)
        assert out[r].shape == (rows, D)
        torch.testing.assert_close(out[r].float(), ref.float(), rtol=2e-2, atol=2e-2)
