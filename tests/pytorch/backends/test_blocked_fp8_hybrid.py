# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import ModuleType

import pytest
import torch


def _calc_diff(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    actual = actual.double()
    expected = expected.double()
    return 1 - 2 * (actual * expected).sum() / (actual.square() + expected.square()).sum()


def _has_hopper_hybrid_deps() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _has_gluon, _supports_deep_gemm_unpadded_m

        return _has_gluon() and _supports_deep_gemm_unpadded_m()
    except Exception:
        return False


def test_hybrid_dispatch_selection(monkeypatch):
    from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    class DummyImpl:
        def __init__(self, in_features, out_features, block_size, out_dtype, fp8_dtype):
            self.in_features = in_features
            self.out_features = out_features
            self.block_size = block_size
            self.out_dtype = out_dtype
            self.fp8_dtype = fp8_dtype
            self.scale_fmt = None

        def set_scale_fmt(self, scale_fmt):
            self.scale_fmt = scale_fmt

    class FakeDeepGemm(DummyImpl):
        pass

    class FakeSmallM(FakeDeepGemm):
        pass

    class FakeHybrid(FakeDeepGemm):
        pass

    monkeypatch.setattr(blockedf8_modules, 'DeepGemmLinearBlockedF8Impl', FakeDeepGemm)
    monkeypatch.setattr(blockedf8_modules, 'HopperSmallMLinearBlockedF8Impl', FakeSmallM)
    monkeypatch.setattr(blockedf8_modules, 'HopperHybridSmallMLinearBlockedF8Impl', FakeHybrid)
    monkeypatch.setattr(blockedf8_modules, '_has_deep_gemm', lambda: True)
    monkeypatch.setattr(blockedf8_modules, '_has_gluon', lambda: True)
    monkeypatch.setattr(blockedf8_modules, 'blocked_fp8_gemm_backend', 'auto')

    spec = LinearBlockedF8BuildSpec(
        in_features=5120,
        out_features=4096,
        block_size=128,
        bias=False,
        output_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
        scale_fmt=None,
    )

    monkeypatch.setattr(blockedf8_modules, '_supports_deep_gemm_unpadded_m', lambda: True)
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeHybrid
    assert type(blockedf8_modules._build_linear_blocked_f8(spec, enable_deterministic=True)) is FakeDeepGemm

    ue8m0_spec = LinearBlockedF8BuildSpec(5120, 4096, 128, False, torch.bfloat16, torch.float8_e4m3fn, 'ue8m0')
    assert type(blockedf8_modules._build_linear_blocked_f8(ue8m0_spec)) is FakeDeepGemm

    monkeypatch.setattr(blockedf8_modules, 'blocked_fp8_gemm_backend', 'deepgemm')
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeDeepGemm

    monkeypatch.setattr(blockedf8_modules, 'blocked_fp8_gemm_backend', 'auto')
    monkeypatch.setattr(blockedf8_modules, '_supports_deep_gemm_unpadded_m', lambda: False)
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeDeepGemm
    dense_mlp_spec = LinearBlockedF8BuildSpec(4096, 24576, 128, False, torch.bfloat16, torch.float8_e4m3fn, None)
    assert type(blockedf8_modules._build_linear_blocked_f8(dense_mlp_spec)) is FakeSmallM


def test_hybrid_registers_single_warmup_callback(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    mgr = {}
    monkeypatch.setattr(blockedf8_modules, 'get_warmup_manager', lambda: mgr)
    fake_deep_gemm = ModuleType('lmdeploy.pytorch.third_party.deep_gemm')
    fake_deep_gemm.PDL_ENABLED = False
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.third_party.deep_gemm', fake_deep_gemm)
    fake_gluon = ModuleType('lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon')
    fake_gluon.fp8_gemm_nt_swapab = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon', fake_gluon)

    impl = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(
        in_features=5120,
        out_features=4096,
        block_size=128,
        out_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
    )
    keys = list(mgr.keys())
    assert len(keys) == 1
    assert keys[0].startswith('small_m_hybrid_5120_4096_')
    assert mgr[keys[0]] == impl.warmup


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM v2')
@pytest.mark.parametrize(('in_features', 'out_features'), [(5120, 4096), (8192, 24576)])
@pytest.mark.parametrize('m', [0, 1, 8, 9, 16, 17, 24, 32, 128, 129])
@torch.inference_mode()
def test_hopper_hybrid_small_m_matches_deepgemm_and_zero_m(in_features: int, out_features: int, m: int):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import (
        DeepGemmLinearBlockedF8Impl,
        HopperHybridSmallMLinearBlockedF8Impl,
    )
    from lmdeploy.pytorch.nn.quant_utils import quant_blocked_fp8

    torch.manual_seed(19)
    weight_bf16 = torch.randn(out_features, in_features, device='cuda', dtype=torch.bfloat16) * 0.25
    weight_q, weight_s = quant_blocked_fp8(weight_bf16, torch.float8_e4m3fn, 128, scale_fmt=None)

    hybrid = HopperHybridSmallMLinearBlockedF8Impl(in_features, out_features, 128, torch.bfloat16, torch.float8_e4m3fn)
    baseline = DeepGemmLinearBlockedF8Impl(in_features, out_features, 128, torch.bfloat16, torch.float8_e4m3fn)

    x = torch.randn(m, in_features, device='cuda', dtype=torch.bfloat16)
    out_hybrid = hybrid.forward(x, weight_q, weight_s)
    out_base = baseline.forward(x, weight_q, weight_s)

    assert out_hybrid.shape == (m, out_features)
    assert out_hybrid.dtype == torch.bfloat16
    assert torch.isfinite(out_hybrid).all()
    if m > 0:
        assert _calc_diff(out_hybrid, out_base) < 1e-3


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM v2')
@torch.inference_mode()
def test_hopper_hybrid_ue8m0_fallback_and_cudagraph():
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import (
        DeepGemmLinearBlockedF8Impl,
        HopperHybridSmallMLinearBlockedF8Impl,
    )
    from lmdeploy.pytorch.nn.quant_utils import quant_blocked_fp8

    torch.manual_seed(23)
    in_features, out_features = 5120, 4096
    weight_bf16 = torch.randn(out_features, in_features, device='cuda', dtype=torch.bfloat16) * 0.25
    weight_q, weight_s = quant_blocked_fp8(weight_bf16, torch.float8_e4m3fn, 128, scale_fmt='ue8m0')

    hybrid_ue8m0 = HopperHybridSmallMLinearBlockedF8Impl(
        in_features, out_features, 128, torch.bfloat16, torch.float8_e4m3fn)
    hybrid_ue8m0.set_scale_fmt('ue8m0')
    base_ue8m0 = DeepGemmLinearBlockedF8Impl(in_features, out_features, 128, torch.bfloat16, torch.float8_e4m3fn)
    base_ue8m0.set_scale_fmt('ue8m0')

    x_small = torch.randn(4, in_features, device='cuda', dtype=torch.bfloat16)
    out_hybrid_ue8m0 = hybrid_ue8m0.forward(x_small, weight_q, weight_s)
    out_base_ue8m0 = base_ue8m0.forward(x_small, weight_q, weight_s)
    assert torch.isfinite(out_hybrid_ue8m0).all()
    assert _calc_diff(out_hybrid_ue8m0, out_base_ue8m0) < 1e-3

    # CUDA Graph capture/replay across SwapAB (M=4) and DeepGEMM (M=24).
    weight_q0, weight_s0 = quant_blocked_fp8(weight_bf16, torch.float8_e4m3fn, 128, scale_fmt=None)
    hybrid = HopperHybridSmallMLinearBlockedF8Impl(in_features, out_features, 128, torch.bfloat16, torch.float8_e4m3fn)
    for m in (4, 24):
        x_in = torch.randn(m, in_features, device='cuda', dtype=torch.bfloat16)
        eager = hybrid.forward(x_in, weight_q0, weight_s0)
        static_x = x_in.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = hybrid.forward(static_x, weight_q0, weight_s0)
        static_x.copy_(x_in)
        graph.replay()
        torch.testing.assert_close(static_out, eager, rtol=0, atol=0)


def test_zero_row_forward_skips_gemm_and_keeps_collective(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    ar_calls = []
    monkeypatch.setattr(
        blockedf8_modules.dist,
        'all_reduce',
        lambda out, group=None: ar_calls.append((tuple(out.shape), group)),
    )

    class GuardedImpl(blockedf8_modules.CudaLinearBlockedF8Impl):

        def _gemm(self, x, weight, scale):
            raise AssertionError('_gemm must not be called for zero-row inputs')

    impl = GuardedImpl(128, 64, 128, out_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn)
    weight = torch.empty(64, 128, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, 1, dtype=torch.float32)
    bias = torch.zeros(64, dtype=torch.bfloat16)

    for shape in ((0, 128), (2, 0, 128)):
        out = impl.forward(
            torch.empty(shape, dtype=torch.bfloat16),
            weight,
            scale,
            bias=bias,
            all_reduce=True,
            group='grp',
        )
        assert out.shape == (*shape[:-1], 64)
        assert out.dtype == torch.bfloat16

    assert ar_calls == [((0, 64), 'grp'), ((2, 0, 64), 'grp')]
