# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('width', [12, 20])
def test_concept_router_projection_independent_of_row_count(width):
    from lmdeploy.pytorch.kernels.cuda.mudd.router import project_concept_router

    gen = torch.Generator(device='cuda').manual_seed(91)
    x = torch.randn(513, 4096, dtype=torch.bfloat16, device='cuda', generator=gen)
    weight = torch.randn(width, 4096, dtype=x.dtype, device=x.device, generator=gen)
    full = project_concept_router(x, weight)
    for rows in (0, 1, 23, 129, 511):
        actual = project_concept_router(x[:rows], weight)
        torch.testing.assert_close(actual, full[:rows], rtol=0, atol=0)
    expected = x.double() @ weight.double().T
    torch.testing.assert_close(full.double(), expected, rtol=0.005, atol=0.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_packed_projection_adds_bias_before_rounding():
    from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear

    x = torch.ones(7, 128, dtype=torch.bfloat16, device='cuda')
    weight = x.new_zeros((80, 128))
    weight[:, 0] = 1
    weight[:, 1] = 1 / 256
    bias = x.new_full((80,), 1 / 256)
    expected = x.new_full((7, 80), 1 + 1 / 128)
    torch.testing.assert_close(packed_linear(x, weight, bias), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_residual_mlp_down_projection_across_prefill_splits():
    from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import _down_project

    gen = torch.Generator(device='cuda').manual_seed(113)
    x = torch.randn(1024, 12288, dtype=torch.bfloat16, device='cuda', generator=gen)
    weight = torch.randn(4096, 12288, dtype=x.dtype, device=x.device, generator=gen)
    full = _down_project(x, weight)
    for start, rows in ((2, 1), (27, 16), (17, 64), (12, 128), (37, 255), (3, 256), (31, 288), (13, 336),
                        (1, 511), (63, 576), (0, 1023)):
        actual = _down_project(x[start:start + rows], weight)
        torch.testing.assert_close(actual, full[start:start + rows], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_gate_up_swiglu_matches_materialized_projection():
    from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
    from lmdeploy.pytorch.kernels.cuda.packed_swiglu import gate_up_swiglu, swiglu

    generator = torch.Generator(device='cuda').manual_seed(439)
    hidden = torch.randn(193, 4096, device='cuda', dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(24576, 4096, device=hidden.device, dtype=hidden.dtype, generator=generator)
    for rows in (hidden[:1], hidden[:8], hidden[:17], hidden[:32], hidden[:33], hidden[:40],
                 hidden[:64], hidden[:65], hidden[:96], hidden[:128], hidden[:192], hidden[::2]):
        ref = swiglu(packed_linear(rows, weight))
        torch.testing.assert_close(gate_up_swiglu(rows, weight), ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_concept_gate_up_dispatch(monkeypatch):
    from torch.nn import functional as F

    from lmdeploy.pytorch.kernels.cuda.packed_swiglu import gate_up_swiglu, swiglu

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Hopper BF16 dispatch')

    x = torch.randn(256, 4096, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(24576, 4096, device='cuda', dtype=x.dtype)
    linear = F.linear
    calls = []

    def track(rows, *args, **kwargs):
        calls.append(len(rows))
        return linear(rows, *args, **kwargs)

    monkeypatch.setattr(F, 'linear', track)
    for count in (32, 33, 40, 64, 65, 128, 255, 256):
        rows = x[:count]
        for concept_clock in (False, True):
            calls.clear()
            actual = gate_up_swiglu(rows, weight, concept_clock=concept_clock)
            uses_linear = count > 32
            assert calls == ([count] if uses_linear else [])
            if uses_linear:
                torch.testing.assert_close(actual, swiglu(linear(rows, weight)), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(('width', 'features'), [(4096, 4096), (4096, 6144), (2048, 4096), (576, 4096), (8192, 512)])
def test_hopper_packed_linear_bmm_matches_full_linear(width, features):
    from torch.nn import functional as F

    from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Hopper BF16 dispatch')

    gen = torch.Generator(device='cuda').manual_seed(701 + width + features)
    x = torch.randn(256, features, dtype=torch.bfloat16, device='cuda', generator=gen)
    weight = torch.randn(width, features, dtype=x.dtype, device=x.device, generator=gen)
    ref = F.linear(x, weight)
    for count in (1, 7, 16, 32, 33, 48, 56, 64, 65, 96, 128, 192, 255):
        actual = packed_linear(x[:count], weight)
        torch.testing.assert_close(actual, ref[:count], rtol=0, atol=0)
    # Non-contiguous slice must also match bit-for-bit.
    torch.testing.assert_close(packed_linear(x[::3], weight), ref[::3], rtol=0, atol=0)
