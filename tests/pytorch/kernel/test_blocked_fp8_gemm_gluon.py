import pytest
import torch

GROUP_SIZE = 128
FP8_DTYPE = torch.float8_e4m3fn


def _has_gluon() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _has_gluon as has_gluon
    except (AttributeError, ImportError):
        return False
    return has_gluon()


pytestmark = pytest.mark.skipif(not _has_gluon(), reason='Gluon WGMMA kernel requires supported Triton on Hopper')


def _quantize_a(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize A with one scale per row and 128-wide K block."""
    m, k = a.shape
    assert k % GROUP_SIZE == 0

    blocks = a.float().view(m, k // GROUP_SIZE, GROUP_SIZE)
    fp8_info = torch.finfo(FP8_DTYPE)
    scale = blocks.abs().amax(dim=-1).clamp_min(1e-6) / fp8_info.max
    quant = (blocks / scale[..., None]).clamp(fp8_info.min, fp8_info.max).to(FP8_DTYPE)

    # Exercise the column-major logical [M, K / 128] scale layout used by the
    # DeepGEMM-facing LMDeploy quantization path. TMA requires the physical
    # stride between K-block columns to be 16-byte aligned.
    scale_alignment = 16 // scale.element_size()
    aligned_m = (m + scale_alignment - 1) // scale_alignment * scale_alignment
    aligned_scale = torch.empty_strided(scale.shape, (1, aligned_m), dtype=scale.dtype, device=scale.device)
    aligned_scale.copy_(scale)
    scale = aligned_scale
    return quant.view(m, k), scale


def _quantize_b_nt(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize B[N, K] with one scale per 128x128 (N, K) block."""
    n, k = b.shape
    assert k % GROUP_SIZE == 0

    padded_n = (n + GROUP_SIZE - 1) // GROUP_SIZE * GROUP_SIZE
    padded = torch.zeros((padded_n, k), dtype=torch.float32, device=b.device)
    padded[:n] = b

    blocks = padded.view(padded_n // GROUP_SIZE, GROUP_SIZE, k // GROUP_SIZE, GROUP_SIZE)
    fp8_info = torch.finfo(FP8_DTYPE)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6) / fp8_info.max
    quant = (blocks / scale[:, None, :, None]).clamp(fp8_info.min, fp8_info.max).to(FP8_DTYPE)
    return quant.view(padded_n, k)[:n].contiguous(), scale


def _dequantized_reference(a: tuple[torch.Tensor, torch.Tensor],
                           b: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    a_quant, a_scale = a
    b_quant, b_scale = b
    m, k = a_quant.shape
    n = b_quant.size(0)
    k_blocks = k // GROUP_SIZE

    a_dequant = a_quant.float().view(m, k_blocks, GROUP_SIZE) * a_scale.float()[..., None]
    b_scale_per_row = b_scale.float().repeat_interleave(GROUP_SIZE, dim=0)[:n]
    b_dequant = b_quant.float().view(n, k_blocks, GROUP_SIZE) * b_scale_per_row[..., None]
    return (a_dequant.view(m, k) @ b_dequant.view(n, k).T).to(torch.bfloat16)


def _make_inputs(m: int, n: int, k: int, seed: int = 42):
    torch.manual_seed(seed)
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)

    # Make scale products clearly different across K and N blocks. This catches
    # kernels that accumulate all raw WGMMA partials and apply only one scale.
    num_k_blocks = k // GROUP_SIZE
    num_n_blocks = (n + GROUP_SIZE - 1) // GROUP_SIZE
    k_factors = torch.logspace(-1, 1, num_k_blocks, device='cuda')
    n_factors = torch.logspace(-0.5, 0.5, num_n_blocks, device='cuda')
    k_factors = k_factors.repeat_interleave(GROUP_SIZE)
    n_factors = n_factors.repeat_interleave(GROUP_SIZE)[:n]
    a = (a.float() * k_factors[None, :]).to(torch.bfloat16)
    b = (b.float() * n_factors[:, None] * k_factors[None, :]).to(torch.bfloat16)

    return _quantize_a(a), _quantize_b_nt(b)


def _calc_diff(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    actual = actual.double()
    expected = expected.double()
    return 1 - 2 * (actual * expected).sum() / (actual.square() + expected.square()).sum()


@torch.inference_mode()
def _run_case(m: int, n: int, k: int, repeats: int = 1, num_sms: int | None = None):
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt

    a, b = _make_inputs(m, n, k)
    expected = _dequantized_reference(a, b)
    output = torch.full((m, n), torch.nan, device='cuda', dtype=torch.bfloat16)

    fp8_gemm_nt(a, b, output, None, num_sms=num_sms)
    if repeats > 1:
        first_output = output.clone()
    for repeat in range(1, repeats):
        fp8_gemm_nt(a, b, output, None, num_sms=num_sms)
        assert torch.equal(output, first_output), f'output changed on repeat {repeat + 1}'

    assert torch.isfinite(output).all()
    assert _calc_diff(output, expected) < 1e-3


def test_fp8_gemm_nt_one_tile_one_k_block():
    """Milestone 1: cover exactly one output tile and one scale block."""
    _run_case(m=64, n=32, k=128)


def test_fp8_gemm_nt_multiple_k_scale_blocks():
    """Milestone 2: promote every K partial with the correct A/B scales."""
    _run_case(m=64, n=128, k=384)


def test_fp8_gemm_nt_ragged_output_tiles():
    """Milestone 3: zero-pad loads and bound the M/N output edges."""
    _run_case(m=37, n=200, k=256)


def test_fp8_gemm_nt_multiple_mn_tiles():
    """Milestone 4: cover nonzero M/N program ids and ragged final tiles."""
    _run_case(m=137, n=320, k=384)


@pytest.mark.parametrize('m', [128, 129, 256, 257])
def test_fp8_gemm_nt_dispatch_boundaries(m):
    """Keep all three schedule families correct at their boundaries."""
    _run_case(m=m, n=192, k=384, repeats=3)


@pytest.mark.parametrize(
    ('m', 'n', 'expected'),
    [
        (128, 2048, True),
        (129, 2048, True),
        (256, 2048, True),
        (160, 4096, False),
        (192, 4096, True),
        (224, 4096, False),
        (256, 4096, True),
        (256, 8192, False),
        (257, 2048, False),
    ],
)
def test_fp8_gemm_nt_single_partition_policy(m, n, expected):
    """Use the single-partition schedule within its measured wave budget."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import _prefer_single_partition

    assert _prefer_single_partition(m, n, num_sms=132) is expected


@pytest.mark.parametrize(
    ('m', 'k'),
    [
        (37, 1152),
        (128, 2176),
        (256, 640),
        (256, 1152),
    ],
)
def test_fp8_gemm_nt_reuses_pipeline_stages_and_phases(m, k):
    """Exercise stage reuse and phase changes in the small and mid paths."""
    _run_case(m=m, n=192, k=k, repeats=5)


def test_fp8_gemm_nt_mid_m_compiles_at_one_pipeline_turn():
    """Compile the four-block scale queue at one pipeline turn."""
    _run_case(m=256, n=192, k=512, repeats=5)


def test_fp8_gemm_nt_persistent_grid_is_correct_and_deterministic():
    """Exercise persistent tile reuse and detect CTA-concurrency races."""
    num_sms = torch.cuda.get_device_properties('cuda').multi_processor_count
    n = 4096
    num_tiles_n = n // GROUP_SIZE
    num_tiles_m = max(2, num_sms // num_tiles_n + 1)
    m = num_tiles_m * 256
    _run_case(m=m, n=n, k=1152, repeats=10)


def test_fp8_gemm_nt_persistent_grid_honors_sm_budget():
    """Redistribute every logical tile across a deliberately smaller grid."""
    device_num_sms = torch.cuda.get_device_properties('cuda').multi_processor_count
    n = 4096
    num_tiles_n = n // GROUP_SIZE
    num_tiles_m = max(2, device_num_sms // num_tiles_n + 1)
    m = num_tiles_m * 256
    _run_case(m=m, n=n, k=1152, repeats=3, num_sms=max(1, device_num_sms - 8))


def test_fp8_gemm_nt_tiny_m_reuses_eight_pipeline_stages():
    """Exercise reuse and a full phase wrap in the tuned M<=64 path."""
    _run_case(m=4, n=192, k=2176, repeats=5)


@pytest.mark.parametrize(('m', 'k'), [(1, 4096), (32, 4096), (24, 6144), (8, 8192), (16, 8192)])
def test_fp8_gemm_nt_transposed_tiny_m(m, k):
    """Cover the K-dependent transposed schedule and both stage depths."""
    _run_case(m=m, n=192, k=k, repeats=5)


@pytest.mark.parametrize(('k', 'expected'), [(4096, 32), (5120, 32), (6144, 24), (8192, 16), (15360, 16),
                                              (16384, 8), (17408, 8)])
def test_fp8_gemm_nt_transpose_m_limit(k, expected):
    """Keep long-K B-reload regressions outside the transposed schedule."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import _get_transpose_m_limit

    assert _get_transpose_m_limit(k) == expected


def test_fp8_gemm_nt_rejects_invalid_dtype_and_layout():
    """Reject invalid contracts during specialization or descriptor setup."""
    from triton.compiler.errors import CompileTimeAssertionFailure

    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt

    a, b = _make_inputs(m=64, n=128, k=256)
    output = torch.empty((64, 128), device='cuda', dtype=torch.bfloat16)

    # Triton 3.7 validates the descriptor element width before Gluon reaches
    # the equivalent compile-time dtype assertion used by Triton 3.6.
    with pytest.raises((CompileTimeAssertionFailure, AssertionError)):
        fp8_gemm_nt((a[0].to(torch.float16), a[1]), b, output, None)
    with pytest.raises(CompileTimeAssertionFailure, match='A scales must be column-major'):
        fp8_gemm_nt((a[0], a[1].contiguous()), b, output, None)
    with pytest.raises(CompileTimeAssertionFailure, match='B scales must use FP32'):
        fp8_gemm_nt(a, (b[0], b[1].to(torch.float16)), output, None)
    with pytest.raises(CompileTimeAssertionFailure, match='output must use BF16'):
        fp8_gemm_nt(a, b, output.to(torch.float16), None)

    ragged_a, ragged_b = _make_inputs(m=64, n=129, k=256)
    misaligned_output = torch.empty((64, 129), device='cuda', dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match='strides must be 16-byte aligned'):
        fp8_gemm_nt(ragged_a, ragged_b, misaligned_output, None)

    device_num_sms = torch.cuda.get_device_properties('cuda').multi_processor_count
    with pytest.raises(TypeError, match='num_sms must be an integer or None'):
        fp8_gemm_nt(a, b, output, None, num_sms=1.5)
    with pytest.raises(ValueError, match='num_sms must be between 1 and'):
        fp8_gemm_nt(a, b, output, None, num_sms=0)
    with pytest.raises(ValueError, match='num_sms must be between 1 and'):
        fp8_gemm_nt(a, b, output, None, num_sms=device_num_sms + 1)


@pytest.mark.parametrize(
    ('m', 'n', 'k', 'block_n'),
    [
        (1, 200, 256, 8),
        (8, 4096, 5120, 8),
        (9, 4096, 5120, 16),
        (16, 12288, 5120, 16),
        (4, 5120, 17408, 8),
    ],
)
@torch.inference_mode()
def test_fp8_gemm_nt_swapab_matches_reference(m: int, n: int, k: int, block_n: int):
    """Cover SwapAB small-M schedules for BN=8 and BN=16."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    a, b = _make_inputs(m, n, k)
    expected = _dequantized_reference(a, b)
    output = torch.full((m, n), torch.nan, device='cuda', dtype=torch.bfloat16)

    fp8_gemm_nt_swapab(a, b, output, block_n=block_n, num_buffers=8)
    first_output = output.clone()
    for _ in range(2):
        fp8_gemm_nt_swapab(a, b, output, block_n=block_n, num_buffers=8)
        assert torch.equal(output, first_output)

    assert torch.isfinite(output).all()
    assert _calc_diff(output, expected) < 1e-3


@pytest.mark.parametrize(('m', 'n'), [(0, 129), (4, 0)])
def test_fp8_gemm_nt_swapab_empty_output(monkeypatch, m, n):
    from lmdeploy.pytorch.kernels.cuda import blocked_fp8_gemm_gluon as gemm

    monkeypatch.setattr(gemm, '_select_swapab_schedule', lambda *args: pytest.fail('scheduled an empty GEMM'))
    a, b = _make_inputs(4, 129, 256)
    a = a[0][:m], a[1][:m]
    b = b[0][:n], b[1][:(n + 127) // 128]
    out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    assert gemm.fp8_gemm_nt_swapab(a, b, out, block_n=8) is out
    for name, value in [('block_n', 8.0), ('block_m', 64.0), ('split_k', True), ('num_buffers', True)]:
        with pytest.raises(TypeError, match=name):
            gemm.fp8_gemm_nt_swapab(a, b, out, **{'block_n': 8, name: value})
    with pytest.raises(ValueError, match='block_n must be 8 or 16'):
        gemm.fp8_gemm_nt_swapab(a, b, out, block_n=32)
    with pytest.raises(ValueError, match='split_k must be between'):
        gemm.fp8_gemm_nt_swapab(a, b, out, block_n=8, split_k=3)
    with pytest.raises(ValueError, match='a_scale'):
        gemm.fp8_gemm_nt_swapab((a[0], a[1][:, :1]), b, out, block_n=8)


def test_fp8_gemm_nt_swapab_operand_contract():
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    a, b = _make_inputs(4, 256, 256)
    aq, sa = a
    bq, sb = b
    out = torch.empty((4, 256), device='cuda', dtype=torch.bfloat16)
    for lhs, rhs, dst, error in [
        ((aq[0], sa), b, out, '2D'),
        (a, (bq[0], sb), out, '2D'),
        ((aq[:3], sa), b, out, 'matching dimensions'),
        (a, (bq[:, :128], sb), out, 'matching dimensions'),
        (a, b, out[:, :-1], 'matching dimensions'),
        ((aq, sa[:3]), b, out, 'a_scale'),
        ((aq, sa[:, 0]), b, out, 'a_scale'),
        ((aq, sa.contiguous()), b, out, 'A scales must be column-major'),
        ((aq, sa[:, :1].expand(4, 2)), b, out, 'A scales must be column-major'),
        (a, (bq, sb[:1]), out, 'b_scale'),
        (a, (bq, sb[:, :1]), out, 'b_scale'),
        ((aq.cpu(), sa), b, out, 'same CUDA device'),
        (a, (bq.float(), sb), out, 'FP8 E4M3'),
        ((aq, sa.half()), b, out, 'FP32'),
    ]:
        with pytest.raises(ValueError, match=error):
            fp8_gemm_nt_swapab(lhs, rhs, dst, block_n=8)
    for k in (0, 127):
        with pytest.raises(ValueError, match='positive multiple'):
            fp8_gemm_nt_swapab((aq[:, :k], sa), (bq[:, :k], sb), out, block_n=8)


@pytest.mark.parametrize(
    ('m', 'n', 'k', 'block_n', 'expected'),
    [
        (4, 5120, 17408, 8, (64, 6, 3)),
        (16, 5120, 17408, 16, (64, 6, 3)),
        (8, 5120, 6144, 8, (64, 6, 3)),
        (4, 4096, 5120, 8, (64, 6, 4)),
        (4, 2560, 17408, 8, (64, 6, 6)),
        (4, 2048, 8192, 8, (64, 6, 6)),
        (4, 1024, 8192, 8, (64, 6, 8)),
        (4, 14336, 5120, 8, (64, 6, 1)),
        (16, 16384, 5120, 16, (64, 8, 1)),
        (8, 34816, 5120, 8, (64, 8, 1)),
        (1, 200, 256, 8, (64, 6, 1)),
    ],
)
def test_swapab_schedule_policy(m, n, k, block_n, expected):
    """Verify adaptive SwapAB Split-K and stage-depth selection on Hopper."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import _select_swapab_schedule

    assert _select_swapab_schedule(m, n, k, block_n, num_sms=132) == expected
    # Explicit block_m=128 halves N tiles (96 < 132) and triggers Split-K.
    assert _select_swapab_schedule(8, 12288, 8192, 8, num_sms=132, block_m=128) == (128, 6, 2)


def _launch_serial_swapab(a, b, out, block_n, split_k):
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import _launch_swapab_splitk, fp8_gemm_nt_swapab

    if split_k == 1:
        fp8_gemm_nt_swapab(a, b, out, block_n=block_n, split_k=1, launch_pdl=False)
    else:
        _launch_swapab_splitk(*a, *b, out, block_m=64, block_n=block_n, split_k=split_k, num_buffers=6,
                              launch_pdl=False, internal_pdl=False)


@pytest.mark.parametrize(
    ('m', 'n', 'k', 'block_n', 'split_k'),
    [
        (1, 200, 512, 8, 2),
        (4, 14336, 5120, 8, 1),
        (4, 5120, 17408, 8, 3),
        (16, 5120, 17408, 16, 3),
        (8, 5120, 6144, 8, 3),
        (4, 2048, 8192, 8, 6),
    ],
)
@torch.inference_mode()
def test_fp8_gemm_nt_swapab_splitk_and_pdl_deterministic(m, n, k, block_n, split_k):
    """Compare PDL graph replays against serial launches."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8

    a, b = _make_inputs(m, n, k)
    expected = _dequantized_reference(a, b)
    out = torch.full((m, n), torch.nan, device='cuda', dtype=torch.bfloat16)
    fp8_gemm_nt_swapab(
        a, b, out, block_n=block_n, split_k=split_k, launch_pdl=True, preload_weights_before_pdl=True)
    first = out.clone()
    for _ in range(3):
        out.fill_(torch.nan)
        fp8_gemm_nt_swapab(
            a, b, out, block_n=block_n, split_k=split_k, launch_pdl=True, preload_weights_before_pdl=True)
        assert torch.equal(out, first)
    assert torch.isfinite(out).all()
    assert _calc_diff(out, expected) < 1e-3

    # Producer quant_fp8 + SwapAB PDL chain (with production weight preloading before gdc_wait)
    # under CUDA Graph with changing activations so stale-read races cannot hide behind identical inputs.
    xs = [torch.randn((m, k), device='cuda', dtype=torch.bfloat16) * (i + 1) for i in range(3)]
    ref_outs = []
    for xi in xs:
        q_ref, s_ref = quant_fp8(xi, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=False)
        ref_out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
        _launch_serial_swapab((q_ref, s_ref), b, ref_out, block_n, split_k)
        ref_outs.append(ref_out)
    assert not torch.equal(ref_outs[0], ref_outs[1])

    sx = xs[0].clone()
    go = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    gq, gs = quant_fp8(sx, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=True)
    fp8_gemm_nt_swapab(
        (gq, gs), b, go, block_n=block_n, split_k=split_k, launch_pdl=True, preload_weights_before_pdl=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gq, gs = quant_fp8(sx, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=True)
        fp8_gemm_nt_swapab(
            (gq, gs), b, go, block_n=block_n, split_k=split_k, launch_pdl=True, preload_weights_before_pdl=True)
    for xi, ref_out in zip(xs, ref_outs):
        sx.copy_(xi)
        go.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(go, ref_out)


@torch.inference_mode()
def test_fp8_gemm_nt_swapab_splitk_rejects_invalid_output_contract():
    """Check Split-K output dtype and strides."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    a, b = _make_inputs(m=4, n=256, k=512)
    backing = torch.full((4, 512), 7.0, device='cuda', dtype=torch.bfloat16)
    strided_out = backing[:, ::2]
    with pytest.raises(AssertionError, match='unit column stride'):
        fp8_gemm_nt_swapab(a, b, strided_out, block_n=8, split_k=2)
    assert torch.equal(backing[:, 1::2], torch.full((4, 256), 7.0, device='cuda', dtype=torch.bfloat16))

    fp16_out = torch.empty((4, 256), device='cuda', dtype=torch.float16)
    with pytest.raises(AssertionError, match='output must use BF16'):
        fp8_gemm_nt_swapab(a, b, fp16_out, block_n=8, split_k=2)

    overlapping_out = torch.empty((4, 256), device='cuda', dtype=torch.bfloat16).as_strided((4, 256), (128, 1))
    with pytest.raises(AssertionError, match='output rows must not overlap'):
        fp8_gemm_nt_swapab(a, b, overlapping_out, block_n=8, split_k=2)


@torch.inference_mode()
def test_fp8_gemm_nt_swapab_splitk_without_wait_pdl_after_signaling_producer():
    """Check a serial consumer after a signaling producer."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8

    m, n, k = 4, 5120, 6144
    _, b = _make_inputs(m, n, k)
    xs = [torch.randn((m, k), device='cuda', dtype=torch.bfloat16) * (i + 1) for i in range(3)]
    ref_outs = []
    for xi in xs:
        q_ref, s_ref = quant_fp8(xi, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=False)
        ref_out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
        _launch_serial_swapab((q_ref, s_ref), b, ref_out, 8, 3)
        ref_outs.append(ref_out)
    assert not torch.equal(ref_outs[0], ref_outs[1])

    sx = xs[0].clone()
    go = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    gq, gs = quant_fp8(sx, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=True)
    fp8_gemm_nt_swapab((gq, gs), b, go, block_n=8, split_k=3, launch_pdl=False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gq, gs = quant_fp8(sx, 128, dtype=FP8_DTYPE, trans_scale=True, launch_pdl=True)
        fp8_gemm_nt_swapab((gq, gs), b, go, block_n=8, split_k=3, launch_pdl=False)
    for xi, ref_out in zip(xs, ref_outs):
        sx.copy_(xi)
        go.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(go, ref_out)


def test_pdl_launch_kwargs_separate_wait_from_signal_and_omit_when_disabled(monkeypatch):
    """Enable early launch only when waiting on a PDL producer."""
    import importlib

    blocked_fp8_gemm_gluon = importlib.import_module('lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon')

    calls: list[tuple[str, dict]] = []

    def make_spy(name: str):
        class _Spy:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    calls.append((name, dict(kwargs)))
                return _call
        return _Spy()

    monkeypatch.setattr(
        blocked_fp8_gemm_gluon,
        '_make_transposed_small_descriptors',
        lambda *a, **kw: (None, None, None),
    )
    monkeypatch.setattr(blocked_fp8_gemm_gluon, '_fp8_gemm_nt_single_partition_kernel', make_spy('single'))
    monkeypatch.setattr(blocked_fp8_gemm_gluon, '_fp8_gemm_nt_swapab_splitk_kernel', make_spy('splitk_main'))
    monkeypatch.setattr(blocked_fp8_gemm_gluon, '_splitk_reduce_bf16_kernel', make_spy('splitk_reduce'))

    aq = torch.empty((4, 512), device='cuda', dtype=FP8_DTYPE)
    as_ = torch.empty_strided((4, 4), (1, 4), device='cuda', dtype=torch.float32)
    bq = torch.empty((256, 512), device='cuda', dtype=FP8_DTYPE)
    bs = torch.empty((2, 4), device='cuda', dtype=torch.float32)
    out = torch.empty((4, 256), device='cuda', dtype=torch.bfloat16)

    # Case 1: Hopper PDL hardware available, signal-only must NOT opt into early launch.
    monkeypatch.setattr(blocked_fp8_gemm_gluon, 'supports_pdl', lambda: True)
    calls.clear()
    blocked_fp8_gemm_gluon._launch_single_partition_kernel(
        aq, as_, bq, bs, out, transpose_output=True, block_m=64, block_n=8, num_buffers=8,
        launch_pdl=False, signal_pdl=True)
    assert calls[-1][0] == 'single'
    assert calls[-1][1]['use_pdl'] is False
    assert calls[-1][1]['signal_pdl'] is True
    assert 'launch_pdl' not in calls[-1][1]

    calls.clear()
    blocked_fp8_gemm_gluon._launch_swapab_splitk(
        aq, as_, bq, bs, out, block_m=64, block_n=8, split_k=2, num_buffers=6,
        launch_pdl=False, signal_pdl=False, internal_pdl=True)
    assert [c[0] for c in calls] == ['splitk_main', 'splitk_reduce']
    assert calls[0][1]['wait_pdl'] is False and calls[0][1]['signal_pdl'] is True
    assert 'launch_pdl' not in calls[0][1]
    assert calls[1][1]['WAIT_PDL'] is True and calls[1][1]['SIGNAL_PDL'] is False
    assert calls[1][1].get('launch_pdl') is True

    calls.clear()
    blocked_fp8_gemm_gluon._launch_swapab_splitk(
        aq, as_, bq, bs, out, block_m=64, block_n=8, split_k=2, num_buffers=6,
        launch_pdl=False, signal_pdl=True, internal_pdl=False)
    assert 'launch_pdl' not in calls[0][1]
    assert 'launch_pdl' not in calls[1][1]

    # Case 2: Public wrapper defaults preload_weights_before_pdl to False on launch_pdl=True.
    calls.clear()
    blocked_fp8_gemm_gluon.fp8_gemm_nt_swapab((aq, as_), (bq, bs), out, block_n=16, split_k=2, launch_pdl=True)
    assert calls[0][1]['num_buffers'] == 6
    assert calls[0][0] == 'splitk_main'
    assert calls[0][1]['wait_pdl'] is True
    assert calls[0][1]['preload_weights_before_pdl'] is False
    assert calls[0][1].get('launch_pdl') is True

    calls.clear()
    blocked_fp8_gemm_gluon.fp8_gemm_nt_swapab(
        (aq, as_), (bq, bs), out, block_n=8, split_k=2, launch_pdl=True, preload_weights_before_pdl=True)
    assert calls[0][1]['preload_weights_before_pdl'] is True

    # Case 3: Non-PDL backend (e.g., ROCm/pre-SM90) must omit launch_pdl completely.
    monkeypatch.setattr(blocked_fp8_gemm_gluon, 'supports_pdl', lambda: False)
    calls.clear()
    blocked_fp8_gemm_gluon._launch_single_partition_kernel(
        aq, as_, bq, bs, out, transpose_output=True, block_m=64, block_n=8, num_buffers=8, launch_pdl=True)
    blocked_fp8_gemm_gluon._launch_swapab_splitk(
        aq, as_, bq, bs, out, block_m=64, block_n=8, split_k=2, num_buffers=6, launch_pdl=True)
    assert len(calls) == 3
    assert all('launch_pdl' not in kw for _, kw in calls)


@torch.inference_mode()
def test_fp8_gemm_nt_swapab_ragged_n_splitk_and_two_buffer_fallback():
    """Check ragged Split-K stores and the two-buffer fallback."""
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    # Ragged N=129 with 16-byte-aligned padded BF16 row pitch (136 elems = 272 bytes) under Split-K.
    a_rag, b_rag = _make_inputs(m=4, n=129, k=4096)
    expected_rag = _dequantized_reference(a_rag, b_rag)
    backing = torch.full((4, 136), 3.25, device='cuda', dtype=torch.bfloat16)
    out_rag = backing[:, :129]
    fp8_gemm_nt_swapab(a_rag, b_rag, out_rag, block_n=8)
    assert torch.isfinite(out_rag).all()
    assert _calc_diff(out_rag, expected_rag) < 1e-3
    assert torch.equal(backing[:, 129:], torch.full((4, 7), 3.25, device='cuda', dtype=torch.bfloat16))

    # Explicit num_buffers=2 with automatic split_k falls back to single-partition; explicit split_k>1 raises.
    a2, b2 = _make_inputs(m=4, n=4096, k=5120)
    expected2 = _dequantized_reference(a2, b2)
    out2 = torch.full((4, 4096), torch.nan, device='cuda', dtype=torch.bfloat16)
    fp8_gemm_nt_swapab(a2, b2, out2, block_n=8, num_buffers=2)
    assert torch.isfinite(out2).all()
    assert _calc_diff(out2, expected2) < 1e-3

    with pytest.raises(ValueError, match='num_buffers >= 3'):
        fp8_gemm_nt_swapab(a2, b2, out2, block_n=8, num_buffers=2, split_k=2)

    with pytest.raises(ValueError, match='split_k must be between 1 and'):
        fp8_gemm_nt_swapab(a_rag, b_rag, out_rag, block_n=8, split_k=4096 // 128 + 1)


@pytest.mark.parametrize(('pitch', 'offset'), [(136, 1), (131, 0)])
def test_swapab_ragged_output_alignment(pitch, offset):
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    torch.manual_seed(42)
    a = _quantize_a(torch.randn((4, 640), device='cuda', dtype=torch.bfloat16))
    b = _quantize_b_nt(torch.randn((129, 640), device='cuda', dtype=torch.bfloat16))
    backing = torch.full((4, pitch), torch.nan, device='cuda', dtype=torch.bfloat16)
    out = backing[:, offset:offset + 129]
    with pytest.raises(ValueError, match='16-byte-aligned'):
        fp8_gemm_nt_swapab(a, b, out, block_n=8, split_k=1)

    # Five K blocks across two partitions exercise the three-buffer remainder path.
    fp8_gemm_nt_swapab(a, b, out, block_n=8, split_k=2, num_buffers=3)
    assert _calc_diff(out, _dequantized_reference(a, b)) < 1e-3
    assert backing[:, :offset].isnan().all()
    assert backing[:, offset + 129:].isnan().all()


def test_swapab_block_m_128_two_buffers():
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    a, b = _make_inputs(7, 256, 128)
    out = torch.empty((7, 256), device='cuda', dtype=torch.bfloat16)
    fp8_gemm_nt_swapab(a, b, out, block_n=8, block_m=128, num_buffers=2)
    assert _calc_diff(out, _dequantized_reference(a, b)) < 1e-3


def test_swapab_splitk_interleaved_streams():
    from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import fp8_gemm_nt_swapab

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs = [_make_inputs(4, 512, 4096, seed=i) for i in range(2)]
    expected = [_dequantized_reference(a, b) for a, b in inputs]
    outputs = [[torch.empty_like(ref) for ref in expected] for _ in range(3)]
    current = torch.cuda.current_stream()
    for stream in streams:
        stream.wait_stream(current)
    for batch in outputs:
        for stream, (a, b), out in zip(streams, inputs, batch):
            with torch.cuda.stream(stream):
                fp8_gemm_nt_swapab(a, b, out, block_n=8, split_k=4)
    for stream in streams:
        current.wait_stream(stream)
    for batch in outputs:
        for out, ref in zip(batch, expected):
            assert _calc_diff(out, ref) < 1e-3
