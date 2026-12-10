# Copyright (c) OpenMMLab. All rights reserved.
"""Scale-block boundaries in both Triton GEMMs (also runnable in the
interpreter)."""

import os

import pytest
import torch
import triton

from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import _gemm_fp8_kernel, _gemm_fp8_tma_kernel

INTERPRET = os.environ.get('TRITON_INTERPRET') == '1'
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason='CUDA or Triton interpreter')


@pytest.mark.parametrize('group', [32, 64, 128])
@pytest.mark.parametrize('block_n', [64, 128])
@pytest.mark.parametrize('tma', [False, True])
@pytest.mark.parametrize('activation_group_factor', [1, 2])
def test_scale_boundaries(group, block_n, tma, activation_group_factor):
    if tma and not INTERPRET and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip('TMA requires SM90')
    device = 'cpu' if INTERPRET else 'cuda'
    m, n, k = 17, 160, group * 4
    block_m = 128 if tma or block_n == 64 else 64
    num_warps = 8 if tma and block_n == 128 else 4
    # Exactly representable FP8 operands isolate scale indexing from quantization.
    a = torch.ones(m, k, device=device).to(torch.float8_e4m3fn)
    b = torch.ones(n, k, device=device).to(torch.float8_e4m3fn).T
    group_ak = group * activation_group_factor
    a_scale = torch.arange(1, m * (k // group_ak) + 1, device=device).float().reshape(m, -1)
    b_scale = torch.arange(1, (k // group) * triton.cdiv(n, group) + 1, device=device).float().reshape(k // group, -1)
    out = torch.empty(m, n, device=device)
    kwargs = dict(M=m, N=n, K=k, group_ak=group_ak, group_bk=group, group_bn=group,
                  stride_asm=a_scale.stride(0), stride_ask=a_scale.stride(1),
                  stride_bsk=b_scale.stride(0), stride_bsn=b_scale.stride(1),
                  stride_cm=out.stride(0), stride_cn=out.stride(1),
                  BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=group, GROUP_M=8,
                  num_stages=3, num_warps=num_warps)
    grid = (triton.cdiv(n, block_n),)
    if tma:
        from triton.tools.tensor_descriptor import TensorDescriptor

        da = TensorDescriptor.from_tensor(a, block_shape=(block_m, group))
        db = TensorDescriptor.from_tensor(b.T, block_shape=(block_n, group))
        _gemm_fp8_tma_kernel.fn[grid](da, a_scale, db, b_scale, out, **kwargs)
    else:
        _gemm_fp8_kernel.fn[grid](a, a_scale, b, b_scale, out,
                                 stride_am=a.stride(0), stride_ak=a.stride(1),
                                 stride_bk=b.stride(0), stride_bn=b.stride(1), **kwargs)
    expected_a = a.float() * a_scale.repeat_interleave(group_ak, dim=1)
    expected_b = b.float() * b_scale.repeat_interleave(group, dim=0).repeat_interleave(group, dim=1)[:, :n]
    torch.testing.assert_close(out, expected_a @ expected_b, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize('group_a,group_b', [(128, 32), (32, 128)])
def test_launcher_splits_k_at_both_operands_scale_boundaries(monkeypatch, group_a, group_b):
    import importlib

    module = importlib.import_module('lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8')
    utils = importlib.import_module('lmdeploy.pytorch.kernels.cuda.utils')
    monkeypatch.setattr(utils, 'supports_tma', lambda device: False)
    kernel = module._gemm_fp8_kernel.fn

    class FixedTile:
        """Bypass autotuning only; execute the actual launcher-selected K
        tile."""

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                meta = dict(BLOCK_M=16, BLOCK_N=128)
                return kernel[grid(meta)](*args, **kwargs, **meta)
            return launch

    monkeypatch.setattr(module, '_gemm_fp8_kernel', FixedTile())
    device = 'cpu' if INTERPRET else 'cuda'
    a = torch.ones(16, 128, device=device).to(torch.float8_e4m3fn)
    b = torch.ones(128, 128, device=device).to(torch.float8_e4m3fn).T
    sa = torch.arange(1, 128 // group_a + 1, device=device).float()[None].expand(16, -1).contiguous()
    sb = torch.arange(1, (128 // group_b)**2 + 1, device=device).float().reshape(128 // group_b, -1)
    out = module.blocked_gemm_fp8(a, sa, b, sb, out_dtype=torch.float32)
    expected_a = a.float() * sa.repeat_interleave(group_a, dim=1)
    expected_b = b.float() * sb.repeat_interleave(group_b, dim=0).repeat_interleave(group_b, dim=1)
    torch.testing.assert_close(out, expected_a @ expected_b)
