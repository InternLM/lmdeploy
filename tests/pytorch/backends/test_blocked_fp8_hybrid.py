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
        from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _has_deep_gemm, _has_gluon

        return _has_gluon() and _has_deep_gemm()
    except Exception:
        return False


@pytest.mark.parametrize('triton_version, supported', [
    ('3.5.1', False),
    ('3.6.0', True),
    ('3.7.1', True),
    ('3.8.0', True),
    ('3.8.1', False),
])
def test_gluon_triton_version(triton_version, supported):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _is_supported_gluon_triton_version

    assert _is_supported_gluon_triton_version(triton_version) is supported


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason='Requires Hopper')
@torch.inference_mode()
def test_forced_gluon_on_triton_380(monkeypatch):
    # Do not gate this test on _has_gluon(), which includes the version check under test.
    if pytest.importorskip('triton').__version__ != '3.8.0':
        pytest.skip('Requires Triton 3.8.0')

    from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as backend

    monkeypatch.setattr(backend, 'blocked_fp8_gemm_backend', 'gluon')
    spec = LinearBlockedF8BuildSpec(128, 128, 128, False, torch.bfloat16, torch.float8_e4m3fn, None)
    impl = backend._build_linear_blocked_f8(spec)
    assert isinstance(impl, backend.GluonLinearBlockedF8Impl)

    x = torch.ones((1, 128), dtype=torch.bfloat16, device='cuda')
    weight = torch.ones((128, 128), device='cuda').to(torch.float8_e4m3fn)
    scale = torch.ones((1, 1), device='cuda')
    torch.testing.assert_close(impl.forward(x, weight, scale), torch.full_like(x, 128))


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

    monkeypatch.setattr(blockedf8_modules, '_uses_legacy_deep_gemm', lambda: False)
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeHybrid
    assert type(blockedf8_modules._build_linear_blocked_f8(spec, enable_deterministic=True)) is FakeDeepGemm

    ue8m0_spec = LinearBlockedF8BuildSpec(5120, 4096, 128, False, torch.bfloat16, torch.float8_e4m3fn, 'ue8m0')
    assert type(blockedf8_modules._build_linear_blocked_f8(ue8m0_spec)) is FakeDeepGemm

    monkeypatch.setattr(blockedf8_modules, 'blocked_fp8_gemm_backend', 'deepgemm')
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeDeepGemm

    monkeypatch.setattr(blockedf8_modules, 'blocked_fp8_gemm_backend', 'auto')
    monkeypatch.setattr(blockedf8_modules, '_uses_legacy_deep_gemm', lambda: True)
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeHybrid
    dense_mlp_spec = LinearBlockedF8BuildSpec(4096, 24576, 128, False, torch.bfloat16, torch.float8_e4m3fn, None)
    assert type(blockedf8_modules._build_linear_blocked_f8(dense_mlp_spec)) is FakeSmallM
    assert type(blockedf8_modules._build_linear_blocked_f8(dense_mlp_spec, enable_deterministic=True)) is FakeDeepGemm

    from lmdeploy.pytorch.backends.cuda import batch_invariant
    monkeypatch.setattr(batch_invariant, 'is_batch_invariant_policy_enabled', lambda: True)
    assert type(blockedf8_modules._build_linear_blocked_f8(spec)) is FakeDeepGemm
    assert type(blockedf8_modules._build_linear_blocked_f8(dense_mlp_spec)) is FakeDeepGemm


@pytest.fixture
def hybrid_warmup_manager(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    mgr = {}
    monkeypatch.setattr(blockedf8_modules, 'get_warmup_manager', lambda: mgr)
    fake_deep_gemm = ModuleType('lmdeploy.pytorch.third_party.deep_gemm')
    fake_deep_gemm.PDL_ENABLED = False
    fake_deep_gemm.get_m_alignment_for_contiguous_layout = lambda: 128
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.third_party.deep_gemm', fake_deep_gemm)
    fake_gluon = ModuleType('lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon')
    fake_gluon.fp8_gemm_nt_swapab = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon', fake_gluon)
    return mgr


def test_hybrid_registers_single_warmup_callback(hybrid_warmup_manager):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    impl = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(
        in_features=5120,
        out_features=4096,
        block_size=128,
        out_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
    )
    keys = list(hybrid_warmup_manager)
    assert len(keys) == 1
    assert keys[0].startswith('small_m_hybrid_5120_4096_')
    assert hybrid_warmup_manager[keys[0]] == impl.warmup


@pytest.mark.usefixtures('hybrid_warmup_manager')
@pytest.mark.parametrize(('m', 'bn'), [(1, 8), (8, 8), (9, 16), (16, 16)])
def test_hybrid_forward_quantizes_contiguous_input(monkeypatch, m, bn):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    quant_inputs = []

    def mock_quant_fp8(x, block_size, *, dtype, **kwargs):
        quant_inputs.append(x)
        return torch.empty_like(x, dtype=dtype), None

    monkeypatch.setattr(blockedf8_modules, 'quant_fp8', mock_quant_fp8)
    k, n = 128, 128
    impl = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(k, n, 128)
    weight = torch.empty(n, k, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, 1, dtype=torch.float32)
    transposed = torch.randn(k, m + 1, dtype=torch.bfloat16).t()[:m]
    assert not transposed.is_contiguous()

    blocks = []
    monkeypatch.setattr(impl, '_fp8_gemm_nt_swapab', lambda *args, **kw: blocks.append(kw['block_n']))
    impl.forward(transposed, weight, scale)
    assert blocks == [bn]
    received, = quant_inputs
    assert received.is_contiguous()
    assert received.stride(-1) == 1

    x = transposed.contiguous()
    impl.forward(x, weight, scale)
    assert quant_inputs[-1] is x


@pytest.mark.usefixtures('hybrid_warmup_manager')
def test_hybrid_eager_uses_padded_deepgemm(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as modules

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    impl = modules.HopperHybridSmallMLinearBlockedF8Impl(17408, 5120, 128)
    monkeypatch.setattr(modules.DeepGemmLinearBlockedF8Impl, '_gemm', lambda self, x, w, s: x)
    for m in (*range(1, 33), 129):
        x = torch.empty(m, 17408)
        assert impl._gemm(x, None, None) is x


@pytest.fixture
def cpu_warmup_tensors(monkeypatch):
    empty = torch.empty

    def cpu_empty(*args, device, **kwargs):
        return empty(*args, device='cpu', **kwargs)

    monkeypatch.setattr(torch, 'empty', cpu_empty)


@pytest.mark.usefixtures('hybrid_warmup_manager', 'cpu_warmup_tensors')
def test_hybrid_warmup_resets_on_error(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as modules
    from lmdeploy.pytorch.backends.cuda.warmup_manager import WarmupMeta

    impl = modules.HopperHybridSmallMLinearBlockedF8Impl(128, 128, 128)

    def fail(*args):
        assert impl._warmup_swapab
        raise RuntimeError('warmup failed')

    monkeypatch.setattr(impl, '_gemm', fail)
    with pytest.raises(RuntimeError, match='warmup failed'):
        impl.warmup(WarmupMeta(max_num_tokens=16, max_batch_size=1, dtype=torch.bfloat16))
    assert not impl._warmup_swapab


@pytest.mark.usefixtures('hybrid_warmup_manager', 'cpu_warmup_tensors')
@pytest.mark.parametrize('eager_mode', [False, True])
@pytest.mark.parametrize(('max_num_tokens', 'small_m', 'aligned_m'), [
    (8192, [1, 4, 8, 12, 15, 16], list(range(128, 8193, 128))),
    (10, [1, 4, 8, 10], [128]),
    (129, [1, 4, 8, 12, 15, 16], [128, 256]),
])
def test_hybrid_warmup_token_counts(monkeypatch, eager_mode, max_num_tokens, small_m, aligned_m):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules
    from lmdeploy.pytorch.backends.cuda.warmup_manager import WarmupMeta

    impl = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(128, 128, 128)
    calls = []
    monkeypatch.setattr(impl, '_gemm', lambda x, weight, scale: calls.append((x.size(0), impl._warmup_swapab)))

    meta = WarmupMeta(max_num_tokens=max_num_tokens, max_batch_size=1, dtype=torch.bfloat16, eager_mode=eager_mode)
    impl.warmup(meta)

    if eager_mode:
        small_m = []
    assert calls[:len(small_m)] == [(m, True) for m in small_m]
    assert sorted(calls[len(small_m):]) == [(m, False) for m in aligned_m]


@pytest.mark.usefixtures('hybrid_warmup_manager')
def test_hybrid_narrow_n_bn16_pdl_gating_and_warmup_cutoff(monkeypatch):
    import importlib

    from lmdeploy.pytorch.backends.cuda import blockedf8_modules
    from lmdeploy.pytorch.backends.cuda.warmup_manager import WarmupMeta

    cuda_utils = importlib.import_module('lmdeploy.pytorch.kernels.cuda.utils')
    monkeypatch.setattr(cuda_utils, 'get_device_props', lambda dev=None: {'multi_processor_count': 132})

    # Narrow-N long-K (e.g. down_proj 17408->5120) enables BN16 for M=9..16; wide-N long-K stays DeepGEMM.
    narrow_long_k = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(17408, 5120, 128)
    wide_long_k = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(17408, 12288, 128)
    assert narrow_long_k._use_swapab_bn(8) == 8
    assert narrow_long_k._use_swapab_bn(16) == 16
    assert narrow_long_k._use_swapab_bn(17) == 0
    assert wide_long_k._use_swapab_bn(8) == 8
    assert wide_long_k._use_swapab_bn(9) == 0

    # Single-wave quant_fp8 PDL gating: K=5120 -> 10 CTAs/row -> cutoff M=6 on 132-SM H200.
    impl = blockedf8_modules.HopperHybridSmallMLinearBlockedF8Impl(5120, 4096, 128)
    impl.pdl_enabled = True
    assert impl._quant_pdl_max_m() == 6
    assert impl._allow_quant_pdl(6) is True
    assert impl._allow_quant_pdl(7) is False

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    narrow_long_k.pdl_enabled = True
    assert narrow_long_k._quant_pdl_max_m() == 1
    launches = []
    monkeypatch.setattr(narrow_long_k, '_fp8_gemm_nt_swapab', lambda *args, **kw: launches.append(kw))
    monkeypatch.setattr(blockedf8_modules, 'quant_fp8', lambda x, *args, **kw: (x, None))
    for m in range(12, 17):
        narrow_long_k._gemm(torch.empty(m, 17408), torch.empty(5120, 1), None)
    assert launches == [dict(block_n=16, launch_pdl=False, signal_pdl=False, preload_weights_before_pdl=False)] * 5

    quant_pdl_flags = []
    swapab_kwargs = []

    def mock_quant_fp8(x, block_size, *, dtype, trans_scale, launch_pdl=False, **kwargs):
        assert trans_scale is True
        quant_pdl_flags.append((x.size(0), launch_pdl))
        return torch.empty_like(x, dtype=dtype), None

    monkeypatch.setattr(blockedf8_modules, 'quant_fp8', mock_quant_fp8)
    monkeypatch.setattr(impl, '_fp8_gemm_nt_swapab', lambda a, b, out, **kw: swapab_kwargs.append(dict(kw)))
    weight = torch.empty(4096, 5120, dtype=torch.float8_e4m3fn)
    scale = torch.empty(32, 40, dtype=torch.float32)

    for m in (6, 7):
        impl.forward(torch.empty(m, 5120, dtype=torch.bfloat16), weight, scale)
    assert quant_pdl_flags == [(6, True), (7, False)]
    assert swapab_kwargs == [
        {'block_n': 8, 'launch_pdl': True, 'signal_pdl': False, 'preload_weights_before_pdl': True},
        {'block_n': 8, 'launch_pdl': False, 'signal_pdl': False, 'preload_weights_before_pdl': False},
    ]

    # Warmup includes M=6 (PDL cutoff inside the stride_ask=8 bucket) when PDL is enabled.
    empty = torch.empty
    monkeypatch.setattr(torch, 'empty', lambda *args, device, **kwargs: empty(*args, device='cpu', **kwargs))
    warmed = []
    monkeypatch.setattr(impl, '_gemm', lambda x, w, s: warmed.append(x.size(0)))
    impl.warmup(WarmupMeta(max_num_tokens=128, max_batch_size=1, dtype=torch.bfloat16))
    assert warmed == [1, 4, 6, 7, 8, 12, 15, 16, 128]


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM')
@pytest.mark.parametrize(('in_features', 'out_features'), [(5120, 4096), (17408, 5120), (8192, 24576)])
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
    swapab_calls: list[int] = []
    orig_swapab = hybrid._fp8_gemm_nt_swapab

    def spy_swapab(*args, **kwargs):
        swapab_calls.append(kwargs['block_n'])
        return orig_swapab(*args, **kwargs)

    hybrid._fp8_gemm_nt_swapab = spy_swapab

    x = torch.randn(m, in_features, device='cuda', dtype=torch.bfloat16)
    out_hybrid = hybrid.forward(x, weight_q, weight_s)
    out_base = baseline.forward(x, weight_q, weight_s)

    assert swapab_calls == []
    assert out_hybrid.shape == (m, out_features)
    assert out_hybrid.dtype == torch.bfloat16
    assert torch.isfinite(out_hybrid).all()
    if m > 0:
        assert _calc_diff(out_hybrid, out_base) < 1e-3

        expected_bn = 8 if m <= 8 else (
            16 if m <= 16 and out_features <= 16384 and (in_features <= 8192 or out_features <= 8192) else 0)
        if expected_bn:
            hybrid._warmup_swapab = True
            try:
                hybrid.forward(x, weight_q, weight_s)
            finally:
                hybrid._warmup_swapab = False
            swapab_calls.clear()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = hybrid.forward(x, weight_q, weight_s)
        graph.replay()

        assert swapab_calls == ([expected_bn] if expected_bn else [])
        assert out_graph.shape == (m, out_features)
        assert out_graph.dtype == torch.bfloat16
        assert torch.isfinite(out_graph).all()
        assert _calc_diff(out_graph, out_base) < 1e-3


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM')
@pytest.mark.parametrize('m', [4, 12, 24], ids=['swapab-bn8', 'swapab-bn16', 'padded-deepgemm'])
@torch.inference_mode()
def test_hopper_hybrid_transposed_input_matches_deepgemm(m: int):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import (
        DeepGemmLinearBlockedF8Impl,
        HopperHybridSmallMLinearBlockedF8Impl,
    )
    from lmdeploy.pytorch.nn.quant_utils import quant_blocked_fp8

    torch.manual_seed(19)
    in_features, out_features = 5120, 4096
    weight_bf16 = torch.randn(out_features, in_features, device='cuda', dtype=torch.bfloat16) * 0.25
    weight_q, weight_s = quant_blocked_fp8(weight_bf16, torch.float8_e4m3fn, 128, scale_fmt=None)
    hybrid = HopperHybridSmallMLinearBlockedF8Impl(in_features, out_features, 128)
    baseline = DeepGemmLinearBlockedF8Impl(in_features, out_features, 128)

    x = torch.randn(in_features, m, device='cuda', dtype=torch.bfloat16).t()
    assert not x.is_contiguous()
    out_hybrid = hybrid.forward(x, weight_q, weight_s)
    out_base = baseline.forward(x.contiguous(), weight_q, weight_s)
    assert _calc_diff(out_hybrid, out_base) < 1e-3
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_hybrid = hybrid.forward(x, weight_q, weight_s)
    graph.replay()

    assert out_hybrid.shape == (m, out_features)
    assert out_hybrid.dtype == torch.bfloat16
    assert torch.isfinite(out_hybrid).all()
    assert _calc_diff(out_hybrid, out_base) < 1e-3


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM')
@pytest.mark.parametrize(('in_features', 'out_features'), [(5120, 4096), (17408, 5120)])
@torch.inference_mode()
def test_hopper_hybrid_transposed_single_row_cudagraph(in_features: int, out_features: int):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import (
        DeepGemmLinearBlockedF8Impl,
        HopperHybridSmallMLinearBlockedF8Impl,
    )
    from lmdeploy.pytorch.backends.cuda.warmup_manager import WarmupMeta
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.nn.quant_utils import quant_blocked_fp8

    torch.manual_seed(19)
    weight_bf16 = torch.randn(out_features, in_features, device='cuda', dtype=torch.bfloat16) * 0.25
    weight_q, weight_s = quant_blocked_fp8(weight_bf16, torch.float8_e4m3fn, 128, scale_fmt=None)
    hybrid = HopperHybridSmallMLinearBlockedF8Impl(in_features, out_features, 128)
    baseline = DeepGemmLinearBlockedF8Impl(in_features, out_features, 128)

    x = torch.randn(in_features, 1, device='cuda', dtype=torch.bfloat16).t()
    assert x.is_contiguous() and x.stride() == (1, 1)
    x_std = x.clone(memory_format=torch.contiguous_format)
    assert x_std.stride() == (in_features, 1)

    q, _ = quant_fp8(x, 128, dtype=torch.float8_e4m3fn, trans_scale=True)
    assert q.stride() == (in_features, 1)

    hybrid.warmup(WarmupMeta(max_num_tokens=1, max_batch_size=1, dtype=torch.bfloat16))
    graph_t = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_t):
        out_t = hybrid.forward(x, weight_q, weight_s)
    graph_t.replay()

    graph_std = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_std):
        out_std = hybrid.forward(x_std, weight_q, weight_s)
    graph_std.replay()

    assert out_t.shape == (1, out_features)
    assert out_t.dtype == torch.bfloat16
    assert torch.isfinite(out_t).all()
    assert _calc_diff(out_t, baseline.forward(x_std, weight_q, weight_s)) < 1e-3
    torch.testing.assert_close(out_t, out_std, rtol=0, atol=0)


@pytest.mark.skipif(not _has_hopper_hybrid_deps(), reason='Requires Hopper GPU with Gluon and DeepGEMM')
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
        assert _calc_diff(static_out, eager) < 1e-3
        first = static_out.clone()
        static_out.zero_()
        graph.replay()
        torch.testing.assert_close(static_out, first, rtol=0, atol=0)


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
