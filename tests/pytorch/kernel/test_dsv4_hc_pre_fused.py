# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
ROWS = [1, 2, 32, 33, 64, 65]


@pytest.mark.parametrize('rows', [127, 128, 129, 255, 256, 257, 384, 2048])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_grouped_prefetch_matches_fallback_and_replays(rows, dtype, monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels

    if kernels._get_grouped_project_kernel(torch.cuda.current_device()) is None:
        pytest.skip('grouped prefetch requires supported Gluon on SM90')
    x = torch.randn(1, rows, 16384, device='cuda', dtype=dtype)
    weight = torch.randn(16384, 24, device='cuda') * .01

    def reference():
        with monkeypatch.context() as patch:
            patch.setattr(kernels, '_get_grouped_project_kernel', lambda _: None)
            return kernels.hc_project_mixes(x, weight)

    for pattern in ('random', 'cancellation', 'nonfinite'):
        if pattern == 'cancellation':
            x[..., ::4], x[..., 1::4], x[..., 2::4], x[..., 3::4] = 65536., 1., -65536., -.5
        elif pattern == 'nonfinite':
            x[0, 0, 0], x[0, 0, 1] = float('nan'), float('inf')
        expected = reference()
        actual = kernels.hc_project_mixes(x, weight)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        a = kernels.hc_scale_mixes(actual, x, 1e-5)
        b = kernels.hc_scale_mixes(expected, x, 1e-5)
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    x.normal_()
    for _ in range(3):
        kernels.hc_project_mixes(x, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernels.hc_project_mixes(x, weight)
    for _ in range(3):
        x.mul_(.5).add_(.125)
        weight.mul_(-.5).add_(.001)
        graph.replay()
        assert torch.equal(captured.view(torch.uint8), reference().view(torch.uint8))
    graph.reset()


@pytest.mark.parametrize('version', ['3.5.0', '3.8.0', 'invalid'])
def test_grouped_prefetch_version_fallback(version, monkeypatch):
    import triton

    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels

    kernels._get_grouped_project_kernel.cache_clear()
    monkeypatch.setattr(triton, '__version__', version)
    try:
        assert kernels._get_grouped_project_kernel(0) is None
    finally:
        kernels._get_grouped_project_kernel.cache_clear()


def test_grouped_prefetch_architecture_fallback(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels

    kernels._get_grouped_project_kernel.cache_clear()
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (8, 0))
    try:
        assert kernels._get_grouped_project_kernel(0) is None
    finally:
        kernels._get_grouped_project_kernel.cache_clear()


@pytest.fixture(autouse=True)
def seed_and_disable_tf32():
    torch.manual_seed(5027)
    # This backend flag is a dynamic property, not a deletable Python attribute.
    original = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original


def _unfused_pre(x, mixes, scale, base, weight, sinkhorn_iters, norm_eps):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_pre_reduce_norm
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn

    pre, post, comb = hc_split_sinkhorn(mixes, scale, base, 4, sinkhorn_iters, 1e-6)
    out = hc_pre_reduce_norm(x, pre, 4, weight, norm_eps, x.dtype)
    return out, post, comb


def _assert_exact(actual, expected):
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=0, rtol=0)


@pytest.mark.parametrize('rows', ROWS)
@pytest.mark.parametrize('sinkhorn_iters', [3, 20])
@torch.inference_mode()
def test_pre_norm_matches_unfused_and_replays(rows, sinkhorn_iters, monkeypatch):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels

    x = torch.randn(1, rows, 4, 4096, device='cuda', dtype=torch.bfloat16)
    mixes = torch.randn(1, rows, 24, device='cuda')
    scale = torch.randn(3, device='cuda')
    base = torch.randn(24, device='cuda')
    weight = torch.randn(4096, device='cuda', dtype=torch.bfloat16)
    impl = TritonHCPrePostImpl(4, sinkhorn_iters, 1e-6)
    fused = kernels.hc_pre_fused
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return fused(*args, **kwargs)

    monkeypatch.setattr(kernels, 'hc_pre_fused', counted)

    def run():
        return impl.pre(x, mixes, scale, base, x.dtype, weight, 1e-5)

    def reference():
        return _unfused_pre(x, mixes, scale, base, weight, sinkhorn_iters, 1e-5)

    _assert_exact(run(), reference())
    assert bool(calls) == (rows <= 512)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for _ in range(3):
        x.normal_()
        mixes.normal_()
        scale.normal_()
        base.normal_()
        weight.normal_()
        graph.replay()
        _assert_exact(outputs, reference())


@pytest.mark.parametrize('rows', ROWS)
@pytest.mark.parametrize('eps', [1e-6, 1e-5])
@torch.inference_mode()
def test_scale_mixes_boundary_and_graph_updates(rows, eps):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.nn.norm import rms_scale

    impl = TritonHCPrePostImpl(4, 20, 1e-6)
    x = torch.randn(1, rows, 16384, device='cuda')
    mixes = torch.randn(1, rows, 24, device='cuda')

    def run():
        out = impl.try_scale_mixes(mixes, x, eps)
        assert (out is not None) == (rows <= 64 and impl._gluon)
        return rms_scale(mixes, x, eps=eps) if out is None else out

    torch.testing.assert_close(run(), rms_scale(mixes, x, eps=eps), atol=0, rtol=0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for magnitude in (1e-3, 1.0, 1e3):
        x.normal_(std=magnitude)
        mixes.normal_()
        graph.replay()
        torch.testing.assert_close(out, rms_scale(mixes, x, eps=eps), atol=0, rtol=0)


@pytest.mark.parametrize('rows', ROWS)
@pytest.mark.parametrize('cached_fp32', [False, True])
@torch.inference_mode()
def test_prepared_projection_reload_preserves_graph(rows, cached_fp32):
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels
    from lmdeploy.pytorch.models.glm5_next import Glm5NextDecoderLayer
    from lmdeploy.pytorch.nn import HcPrePost, rms_scale

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('ordered projection reference uses Hopper FP32 GEMM')

    # Exercise the real reload hook without allocating attention/expert weights.
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.hc_prepost = HcPrePost(4, avoid_gemv=True)
    for kind in ('attn', 'ffn'):
        fn = torch.randn(24, 16384, device='cuda') * 0.03
        layer.register_parameter(f'hc_{kind}_fn', torch.nn.Parameter(fn, requires_grad=False))
        layer.register_buffer(f'hc_{kind}_projection', None, persistent=False)
    layer.update_weights()
    pointers = [getattr(layer, f'hc_{kind}_projection').data_ptr() for kind in ('attn', 'ffn')]
    assert not any('projection' in key for key in layer.state_dict())

    x = torch.randn(1, rows, 4, 4096, device='cuda', dtype=torch.bfloat16)
    x_fp32 = x.float() if cached_fp32 else None
    scale = torch.randn(3, device='cuda')
    base = torch.randn(24, device='cuda')
    weight = torch.randn(4096, device='cuda', dtype=torch.bfloat16)

    def run():
        return tuple(layer.hc_prepost.pre(
            x, getattr(layer, f'hc_{kind}_fn'), scale, base, 1e-6,
            norm_weight=weight, x_fp32=x_fp32,
            projection_weight=getattr(layer, f'hc_{kind}_projection')) for kind in ('attn', 'ffn'))

    def check(outputs):
        flat = x.flatten(2).float()
        for kind, actual in zip(('attn', 'ffn'), outputs):
            fn = getattr(layer, f'hc_{kind}_fn')
            # Match the existing avoid_gemv path for single-token decode.
            mixes = (F.linear(F.pad(flat, (0, 0, 0, 1)), fn)[:, :1].contiguous()
                     if rows == 1 else F.linear(flat, fn))
            projected = layer.hc_prepost.impl.try_project_mixes(flat, getattr(layer, f'hc_{kind}_projection'))
            assert (projected is not None) == (rows <= 32)
            if projected is not None:
                # cuBLAS changes its tree with workspace settings. Use the
                # canonical ordered tree and fresh source weights for reload.
                partials = torch.empty((rows, 128, 32), device=flat.device)
                mixes = torch.empty_like(projected)
                kernels._hc_project_partial_kernel[(rows, 128)](
                    flat, fn.t().contiguous(), partials, num_warps=1)
                kernels._hc_project_reduce_kernel[(rows,)](
                    partials, mixes, num_warps=1, enable_fp_fusion=False)
                assert torch.equal(projected.view(torch.uint8), mixes.view(torch.uint8))
            scaled = layer.hc_prepost.impl.try_scale_mixes(mixes, flat, 1e-6)
            mixes = scaled if scaled is not None else rms_scale(mixes, flat, eps=1e-6)
            _assert_exact(actual, _unfused_pre(x, mixes, scale, base, weight, 20, 1e-6))

    check(run())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for magnitude in (0.1, 1.0, 10.0):
        x.normal_(std=magnitude)
        if x_fp32 is not None:
            x_fp32.copy_(x)
        for kind in ('attn', 'ffn'):
            getattr(layer, f'hc_{kind}_fn').normal_(std=0.03)
        layer.update_weights()
        assert pointers == [getattr(layer, f'hc_{kind}_projection').data_ptr() for kind in ('attn', 'ffn')]
        assert not any('projection' in key for key in layer.state_dict())
        graph.replay()
        check(outputs)


@pytest.mark.parametrize('rows, hidden', [(1, 4096), (16, 4096), (32, 4096), (1, 7168), (32, 7168)])
@torch.inference_mode()
def test_post_pre_bf16_boundaries_and_graph(rows, hidden):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 decode kernel')
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_pre import hc_post_pre

    # Stream 0 gains 2^-10 in Post. It rounds back to 1 in BF16. A
    # projection across hidden features amplifies any use of the unrounded value.
    x = torch.ones(1, rows, hidden, dtype=torch.bfloat16, device='cuda')
    residual = torch.ones(1, rows, 4, hidden, dtype=x.dtype, device=x.device)
    post = torch.zeros(1, rows, 4, device=x.device)
    post[..., 0] = 2**-10
    comb = torch.eye(4, device=x.device).expand(1, rows, 4, 4).contiguous()
    fn = torch.zeros(24, 4, hidden, device=x.device)
    fn[4, 0].fill_(1)
    fn[4, 1].fill_(-1)
    scale = torch.ones(3, device=x.device)
    base = torch.zeros(24, device=x.device)
    # Collapse is slightly above 2 and rounds to 2. RMSNorm must use
    # the rounded value for its squared norm as well as its numerator.
    base[:4] = 0.0072
    weight = torch.ones_like(x[0, 0])

    def run():
        return hc_post_pre(x, residual, post, comb, fn.view(24, -1), scale, base, weight, 20, 1e-6, 1e-5)

    result = run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for sign in (1, -1):
        residual.fill_(sign)
        graph.replay()
        updated, out, next_post, next_comb = result
        torch.testing.assert_close(updated, residual, atol=0, rtol=0)
        torch.testing.assert_close(out, torch.full_like(out, sign), atol=0, rtol=0)
        torch.testing.assert_close(next_post, torch.ones_like(next_post), atol=0, rtol=0)
        torch.testing.assert_close(next_comb, torch.full_like(next_comb, .25), atol=1e-6, rtol=0)

    # Concentrate all RMS energy in the tail. A 4096-specific register
    # permutation can silently skip these features at width 7168.
    x.zero_()
    residual.zero_()
    residual[..., hidden // 2:] = 1
    graph.replay()
    _, out, _, _ = result
    expected = torch.zeros_like(out)
    # Four equally weighted streams collapse to BF16 2 in the active half.
    expected[..., hidden // 2:] = 2 / (2 + 1e-5)**0.5
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_post_pre_crosses_decoder_layers(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_post_pre as kernels
    from lmdeploy.pytorch.models import glm5_next as model

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 decode kernel')

    class IdentityAttention(torch.nn.Module):
        def forward(self, x, **kwargs):
            return x

    monkeypatch.setattr(model, 'Glm5NextLinearAttention', lambda *a, **kw: IdentityAttention())
    monkeypatch.setattr(model, 'Glm5NextSparseAttention', lambda *a, **kw: IdentityAttention())
    monkeypatch.setattr(model, 'Glm5NextMLP', lambda *a, **kw: torch.nn.Identity())
    config = SimpleNamespace(hidden_size=4096, num_hidden_layers=2, linear_layer_ids=[0],
                             mlp_layer_types=['dense', 'dense'], hc_mult=4, hc_sinkhorn_iters=20,
                             hc_eps=1e-6, rms_norm_eps=1e-5)
    layers = [model.Glm5NextDecoderLayer(config, i, dtype=torch.bfloat16, device='cuda') for i in range(2)]
    for layer in layers:
        for p in layer.parameters():
            p.normal_(std=0.02)
        layer.update_weights()
    x = torch.randn(1, 2, 4, 4096, dtype=torch.bfloat16, device='cuda')

    def run(fuse):
        output, state = x, None
        for layer in layers:
            output, state = layer(output, (), None, None, hc_state=state, prepare_hc_fp32=not fuse, fuse_mhc=fuse)
            if fuse:
                assert isinstance(state, tuple) == (layer.layer_idx == 0)
        return output

    reference = run(False)
    weights = []
    fused = kernels.hc_post_pre

    def counted(x, residual, post, comb, fn, *args):
        weights.append(fn.data_ptr())
        return fused(x, residual, post, comb, fn, *args)

    monkeypatch.setattr(kernels, 'hc_post_pre', counted)
    actual = run(True)
    assert weights == [layers[0].hc_ffn_fn.data_ptr(), layers[1].hc_attn_fn.data_ptr(),
                       layers[1].hc_ffn_fn.data_ptr()]
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=1e-5)


@torch.inference_mode()
def test_deepseek_v4_shared_mhc_dispatch(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.models import deepseek_v4 as model
    from lmdeploy.pytorch.models.patch import get_build_model_context

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 decode kernel')

    class IdentitySublayer(torch.nn.Module):
        def forward(self, x, *args, **kwargs):
            return x

    monkeypatch.setattr(model, 'Attention', lambda *a, **kw: IdentitySublayer())
    monkeypatch.setattr(model, 'MoE', lambda *a, **kw: IdentitySublayer())
    args = SimpleNamespace(dim=7168, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6, n_layers=2)
    x = torch.randn(1, 2, 4, args.dim, device='cuda', dtype=torch.bfloat16)
    monkeypatch.setattr(envs, 'fused_mhc_decode', True)
    blocks = [model.Block(None, i, args, x.dtype, x.device) for i in range(2)]
    for block in blocks:
        for weight in block.parameters():
            weight.normal_(std=0.02)
    hc = blocks[0].hc_prepost_impl
    norm_weight = blocks[0].attn_norm.weight
    assert hc.can_fuse_decode(x, norm_weight, True)
    assert not hc.can_fuse_decode(x, norm_weight, False)
    assert not hc.can_fuse_decode(x[:, :1].expand(1, 33, 4, args.dim), norm_weight, True)
    assert not hc.can_fuse_decode(x, norm_weight.float(), True)
    assert not hc.can_fuse_decode(x[..., :2048], norm_weight[:2048], True)
    monkeypatch.setattr(get_build_model_context(), 'enable_deterministic', True)
    assert not model.HcPrePost(4).can_fuse_decode(x, norm_weight, True)
    monkeypatch.setattr(get_build_model_context(), 'enable_deterministic', False)
    monkeypatch.setattr(envs, 'fused_mhc_decode', False)
    assert not model.HcPrePost(4).can_fuse_decode(x, norm_weight, True)

    def run(fuse):
        value = x
        for i, block in enumerate(blocks):
            value = block(value, None, None, None, None, None, None, fuse_mhc=fuse)
            assert isinstance(value, tuple) == (fuse and i == 0)
        return value

    torch.testing.assert_close(run(True), run(False), rtol=0.016, atol=2e-5)


@pytest.mark.parametrize('rows', [1, 32, 33, 64, 65, 128, 384, 2048])
@pytest.mark.parametrize('cached_fp32', [False, True])
@torch.inference_mode()
def test_bi_native_input_preserves_fp32_contract(rows, cached_fp32, monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_pre_fused as kernels
    from lmdeploy.pytorch.nn import HcPrePost

    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    layer = HcPrePost(4, avoid_gemv=True)
    if not layer.impl._gluon:
        pytest.skip('native projection and scaling require supported Gluon')
    x = torch.randn(1, rows, 4, 4096, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(16384, 24, device='cuda') * .01
    fn = weight.t().contiguous()
    scale = torch.full((3,), .2, device='cuda')
    base = torch.zeros(24, device='cuda')
    norm = torch.ones(4096, device='cuda', dtype=torch.bfloat16)
    hint = x.float() if cached_fp32 else None
    calls = []
    original = layer.impl.try_project_mixes

    def record(value, projection):
        calls.append(value.dtype)
        return original(value, projection)

    monkeypatch.setattr(layer.impl, 'try_project_mixes', record)

    def run():
        return layer.pre(x, fn, scale, base, 1e-6, norm_weight=norm,
                         x_fp32=hint, projection_weight=weight)

    def reference():
        flat = x.flatten(2).float()
        mixes = kernels.hc_project_mixes(flat, weight)
        scaled = kernels.hc_scale_mixes(mixes, flat, 1e-6)
        native = kernels.hc_project_mixes(x.flatten(2), weight)
        assert torch.equal(mixes.view(torch.uint8), native.view(torch.uint8))
        assert torch.equal(scaled.view(torch.uint8),
                           kernels.hc_scale_mixes(native, x.flatten(2), 1e-6).view(torch.uint8))
        return layer.impl.pre(x, scaled, scale, base, x.dtype, norm_weight=norm)

    for pattern in ['random', 'cancellation']:
        if pattern == 'cancellation':
            x[..., ::4] = 256
            x[..., 1::4] = 1
            x[..., 2::4] = -256
            x[..., 3::4] = -.5
            if hint is not None:
                hint.copy_(x)
        calls.clear()
        actual = run()
        assert calls == [torch.float32 if cached_fp32 else torch.bfloat16]
        for value, expected in zip(actual, reference()):
            assert torch.equal(value.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for _ in range(2):
        x.normal_()
        weight.normal_(std=.01)
        if hint is not None:
            hint.copy_(x)
        graph.replay()
        for value, expected in zip(outputs, reference()):
            assert torch.equal(value.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_native_input_is_bi_and_gluon_only(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl

    x = torch.randn(1, 33, 16384, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(16384, 24, device='cuda')
    mixes = torch.randn(1, 33, 24, device='cuda')
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', False)
    off = TritonHCPrePostImpl(4, 20, 1e-6)
    assert off.try_project_mixes(x, w) is None
    assert off.try_scale_mixes(mixes, x, 1e-6) is None
    monkeypatch.setattr(batch_invariant, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    no_gluon = TritonHCPrePostImpl(4, 20, 1e-6)
    no_gluon._gluon = False
    assert no_gluon.try_project_mixes(x, w) is None
    assert no_gluon.try_scale_mixes(mixes, x, 1e-6) is None
    assert off.try_project_mixes(x[..., ::2], w) is None


@pytest.mark.parametrize('rows', [33, 36, 60, 65, 96])
@torch.inference_mode()
def test_glm_split_gemm_replays_updated_inputs(rows, monkeypatch):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_post_pre as kernels
    from lmdeploy.pytorch.nn.norm import rms_scale

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 decode kernel')
    gemm = kernels._get_prenorm_gemm()
    if gemm is None:
        pytest.skip('DeepGEMM HC projection unavailable')
    impl = TritonHCPrePostImpl(4, 20, 1e-6)
    x = torch.randn(1, rows, 4096, device='cuda', dtype=torch.bfloat16)
    residual = torch.randn(1, rows, 4, 4096, device=x.device, dtype=x.dtype)
    post = torch.rand(1, rows, 4, device=x.device)
    comb = torch.rand(1, rows, 4, 4, device=x.device)
    fn = torch.empty(24, 16384, device=x.device)
    scale = torch.tensor([0.4, 0.3, 0.5], device=x.device)
    base = torch.randn(24, device=x.device)
    weight = torch.ones(4096, device=x.device, dtype=x.dtype)
    assert impl.supports_fused_decode(residual, weight)
    assert not impl.supports_fused_decode(residual[:, :1].expand(1, 97, 4, 4096).contiguous(), weight)
    assert not impl.supports_fused_decode(residual[:, :1].expand_as(residual), weight)

    def fused():
        return kernels.hc_post_pre(x, residual, post, comb, fn, scale, base, weight, 20, 1e-6, 1e-5)

    calls = []

    def project(*args):
        calls.append(args[0].shape)
        return gemm(*args)

    monkeypatch.setattr(kernels, '_get_prenorm_gemm', lambda: project)
    fn.normal_(std=0.02)
    fused()
    assert not calls  # Unknown or FP32 checkpoint weights use the FP32 path.
    fn.hc_from_bf16 = True
    fn.copy_(fn.bfloat16())
    fused()
    assert calls == [(rows, 16384)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused()
    for _ in range(3):
        x.normal_()
        residual.normal_()
        fn.copy_(torch.randn_like(fn).mul_(0.02).bfloat16())
        graph.replay()
        updated = impl.post_expand(x, residual, post, comb)
        expanded = updated.flatten(2).float()
        mixes = rms_scale(F.linear(expanded, fn), expanded, eps=1e-5)
        expected = impl.pre(updated, mixes, scale, base, x.dtype, weight, 1e-5)
        torch.testing.assert_close(actual[0], updated, atol=0, rtol=0)
        # The split reduction changes FP32 accumulation order. Check the
        # BF16 activation separately from the two FP32 gate outputs.
        for value, reference, tol in zip(actual[1:], expected, (5e-4, 5e-6, 5e-6)):
            relative = (value.float() - reference.float()).norm() / reference.float().norm()
            assert relative < tol
