import math
import sys
from pathlib import Path

import pytest
import torch

from lmdeploy import turbomind

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[2] / 'turbomind'))
from nvfp4_reference import _E2M1_VALUES, _dequant_nvfp4_core, _quantize_nvfp4_core  # noqa: E402

from lmdeploy.turbomind.weight_format import NVFP4Format


def _quantize_nvfp4(w_dense: torch.Tensor):
    """Quantize a [N, K] dense weight to NVFP4 (raw checkpoint layout)."""
    return _quantize_nvfp4_core(w_dense)


def _dequant_nvfp4(bits: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """First-principles fp32 reconstruction: codes * scales / global_scale -> [K, N]."""
    return _dequant_nvfp4_core(bits, scale, global_scale).t().contiguous()


def _supported_plan_dtype() -> torch.dtype:
    """Plan dtype the local registry actually serves for NVFP4.

    The SM80/SM86 lanes ship an fp16 family; SM90+ only a bf16 one (review of #5173). Hardcoding fp16 aborted the whole
    suite on Hopper with `no GEMM family accepts` before any assertion ran.
    """
    from lmdeploy.turbomind.linear import get_linear

    linear = get_linear()
    with linear._activate():
        for dtype in (torch.float16, torch.bfloat16):
            try:
                linear.get_weight_plan(weight_format=NVFP4Format(), dtype=dtype)
            except NotImplementedError:
                continue
            return dtype
    pytest.fail('no GEMM family accepts the NVFP4 format on this device')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_fp16_plan_rejection_is_loud():
    """fp16 is not a portable NVFP4 plan dtype: where the local registry
    ships no fp16 family (e.g. SM90), the query must fail loudly instead of
    silently substituting another lane (review of #5173)."""
    from lmdeploy.turbomind.linear import get_linear

    linear = get_linear()
    with linear._activate():
        try:
            linear.get_weight_plan(weight_format=NVFP4Format(), dtype=torch.float16)
            pytest.skip('this device ships an fp16 NVFP4 family')
        except NotImplementedError as exc:
            assert 'no GEMM family accepts' in str(exc)
            assert 'torch.float16' in str(exc)


def test_split_qkv_passes_global_scale_through():
    """Per-tensor global_scale bypasses output-dim transforms (split/fuse)
    and lands in every output Linear: the fold path used to pop the tensor,
    the native bundle keeps it, so the fused GDN pipeline must carry it."""
    from lmdeploy.turbomind.builders.deltanet import split_qkv
    from lmdeploy.turbomind.builders.linear import Linear

    fmt = NVFP4Format()
    tensors = fmt.finalize({
        'weight': torch.zeros((64, 8), dtype=torch.uint8),
        'scales': torch.full((64 // 16, 8), 1.0, dtype=torch.float8_e4m3fn),
        'global_scale': torch.tensor([2.0], dtype=torch.float32),
    })
    linear = Linear(tensors=tensors, weight_format=fmt)

    q, k, v = split_qkv(linear, num_k_heads=2, num_v_heads=4)
    assert q.tensors['weight'].shape == (64, 2)
    for part in (q, k, v):
        assert 'global_scale' in part.tensors
        assert torch.equal(part.tensors['global_scale'], tensors['global_scale'])



def test_qkv_mismatched_global_scales_dequantize_before_fusion():
    """A fused QKV tensor cannot represent three distinct epilogue scales."""
    from lmdeploy.turbomind.builders.attention import fuse_qkv
    from lmdeploy.turbomind.builders.linear import Linear, dequant_mixed

    def make_linear(global_scale):
        fmt = NVFP4Format()
        tensors = fmt.finalize({
            'weight': torch.ones((16, 8), dtype=torch.uint8),
            'scales': torch.ones((1, 8), dtype=torch.float8_e4m3fn),
            'global_scale': torch.tensor([global_scale], dtype=torch.float32),
        })
        return Linear(tensors=tensors, weight_format=fmt)

    linears = (make_linear(2.0), make_linear(4.0), make_linear(8.0))
    expected = torch.cat(
        [linear.weight_format.dequant(linear.tensors, torch.float16)['weight'] for linear in linears], dim=-1)

    q, k, v = dequant_mixed(*linears, dtype=torch.float16)
    fused = fuse_qkv(q, k, v, tp=1)

    assert 'global_scale' not in fused.tensors
    torch.testing.assert_close(fused.tensors['weight'], expected)

def test_w1w3_merge_rejects_mismatched_global_scales():
    """The merged w1w3 layout has one global-scale slot and the merge keeps
    only the first input's per-tensor tensors: separately-quantized gate/up
    with differing global scales must raise loudly instead of silently applying
    the gate's scale to the whole fused output."""
    from lmdeploy.turbomind.builders.ffn import _block_pack_w1w3, _check_w1w3_global_scales
    from lmdeploy.turbomind.builders.linear import Linear

    def mk(gs):
        fmt = NVFP4Format()
        tensors = fmt.finalize({
            'weight': torch.zeros((64, 8), dtype=torch.uint8),
            'scales': torch.full((64 // 16, 8), 1.0, dtype=torch.float8_e4m3fn),
            'global_scale': torch.tensor([gs], dtype=torch.float32),
        })
        return Linear(tensors=tensors, weight_format=fmt)

    with pytest.raises(ValueError, match='global scale'):
        _check_w1w3_global_scales(mk(2.0), mk(100.0))

    # Equal scales (fused checkpoints like QUASAR share one gs) still merge.
    gate, up = mk(2.0), mk(2.0)
    _check_w1w3_global_scales(gate, up)
    fused = _block_pack_w1w3(gate, up, groups=1)
    assert 'global_scale' in fused.tensors
    assert torch.equal(fused.tensors['global_scale'], gate.tensors['global_scale'])

    # Mixed presence (exactly one side carries gs) rejects loudly: the merged
    # layout has one gs slot, so the bare half would silently lose or gain the
    # scalar — the same all-or-none convention LinkLinearExperts enforces.
    one_sided = mk(3.0)
    bare = Linear(tensors={k: v for k, v in one_sided.tensors.items() if k != 'global_scale'},
                  weight_format=one_sided.weight_format)
    with pytest.raises(ValueError, match='exactly one of gate/up'):
        _check_w1w3_global_scales(one_sided, bare)
    with pytest.raises(ValueError, match='exactly one of gate/up'):
        _check_w1w3_global_scales(bare, one_sided)

    # Both absent: nothing to conflict, plain merge.
    _check_w1w3_global_scales(bare, Linear(tensors={}, weight_format=one_sided.weight_format))


def test_fuse_qkv_requires_consistent_global_scales():
    from lmdeploy.turbomind.builders.attention import fuse_qkv
    from lmdeploy.turbomind.builders.linear import Linear, dequant_mixed

    fmt = NVFP4Format()

    def projection(scale):
        tensors = {
            'weight': torch.ones(16, 8, dtype=torch.uint8),
            'scales': torch.ones(1, 8, dtype=torch.float8_e4m3fn),
        }
        if scale is not None:
            tensors['global_scale'] = torch.tensor([scale])
            tensors = fmt.finalize(tensors)
        return Linear(tensors, weight_format=fmt)

    q, k, bare = projection(2.0), projection(2.0 * (1 + 1e-6)), projection(None)
    with pytest.raises(ValueError, match='inconsistent per-tensor.*global_scale'):
        fuse_qkv(bare, k, q, tp=1)
    with pytest.raises(ValueError, match='inconsistent per-tensor.*global_scale'):
        fuse_qkv(q, k, bare, tp=1)
    with pytest.raises(ValueError, match='mismatched per-tensor.*global_scale'):
        fuse_qkv(q, k, q, gate=projection(4.0), tp=1)

    # The tolerance for keeping a quantized bundle must agree with fusion.
    q, k, v = dequant_mixed(q, k, q, dtype=torch.float16)
    fused = fuse_qkv(q, k, v, tp=1)
    assert fused.tensors['weight'].shape == (16, 24)
    torch.testing.assert_close(fused.tensors['global_scale'], torch.tensor([0.5]))


def test_output_transform_preserves_scalar_only_bundle():
    from lmdeploy.turbomind.builders.linear import Linear, pad_output_groups

    scale = torch.tensor([0.25])
    linear = Linear({'global_scale': scale}, weight_format=NVFP4Format())
    result = pad_output_groups(linear, src_groups=1, dst_groups=2)
    assert result.tensors['global_scale'] is scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_nvfp4_native_forward_matches_reference():
    """End-to-end: raw NVFP4 checkpoint -> native GEMM vs first-principles
    reference.

    This is the load-bearing proof that the kernel consumes the per-tensor
    global scale on the SM80/SM86 lane: the raw scales stay e4m3, the global
    scale rides through LinearWeight and the epilogue multiplies the output
    by it. A kernel that ignored the scale would be off by `global_scale`
    (a large divisor) and fail hard.
    """
    from lmdeploy.turbomind.linear import get_linear

    plan_dtype = _supported_plan_dtype()
    torch.manual_seed(0)
    fmt = NVFP4Format()
    for K, N, M in ((512, 128, 64), (2048, 256, 8)):
        w_dense = torch.randn(N, K) * (0.1 / math.sqrt(K))
        bits, scale, global_scale = _quantize_nvfp4(w_dense)

        finalized = fmt.finalize({
            'weight': bits,
            'scales': scale.to(torch.float8_e4m3fn),
            'global_scale': global_scale.reshape(1),
        })
        assert torch.equal(finalized['scales'].view(torch.uint8), scale.to(torch.float8_e4m3fn).view(torch.uint8))
        epilogue_scale = finalized['global_scale']
        assert torch.allclose(epilogue_scale, torch.reciprocal(global_scale.reshape(1).float()), rtol=0, atol=0)

        linear = get_linear()
        with linear._activate():
            plan = linear.get_weight_plan(weight_format=fmt, dtype=plan_dtype)
            # prepare_weight finalizes internally: the raw checkpoint
            # global scale (a divisor) goes in as-is.
            weight = linear.prepare_weight(
                bits.cuda(),
                plan=plan,
                scales=scale.to(torch.float8_e4m3fn).cuda(),
                global_scale=global_scale.reshape(1).cuda(),
            )
            x = torch.randn(M, K, device='cuda', dtype=plan_dtype)
            exec_plan, out, _ = linear.tune(x, weight)

        assert out.dtype == plan_dtype

        # Reference 1: exact fp32 reconstruction of the raw bundle.
        w_ref = _dequant_nvfp4(bits, scale, global_scale)  # [K, N]
        ref = x.float() @ w_ref.cuda().float()
        err = (out.float() - ref).abs().max().item()
        assert err < 1e-2, f'K={K} N={N} M={M}: max abs err {err}'

        # Reference 2: the retired fold emulation (fp16 scales/gs, no
        # epilogue multiply) must agree with the native path up to the fp16
        # subnormal noise the fold suffered -- the superseded fd4d1cb0 math.
        folded_scales = (scale / global_scale).to(torch.float16).float()
        codes = torch.stack(((bits & 0xF).long(), (bits >> 4).long()), dim=-1).view(N, K)
        grid = torch.tensor(_E2M1_VALUES)
        values_fold = grid[codes & 0x7] * torch.where((codes & 0x8) != 0, -1.0, 1.0)
        w_fold = (values_fold * folded_scales.repeat_interleave(16, dim=-1)).t().contiguous()
        ref_fold = x.float() @ w_fold.cuda().float()
        err_fold = (out.float() - ref_fold).abs().max().item()
        assert err_fold < 1e-2, f'K={K} N={N} M={M}: fold-emulation abs err {err_fold}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_nvfp4_grouped_forward_matches_reference():
    """Grouped (MoE) proof: per-expert NVFP4 weights with DISTINCT per-tensor
    global scales routed through an uneven offsets layout must reconstruct each
    expert exactly.

    Constant/shared-scale kernel bugs are detectable only because the amplitudes (and hence gs) differ pairwise by 10x.
    """
    from lmdeploy.turbomind.linear import get_linear

    torch.manual_seed(0)
    E, K, N, T = 3, 512, 128, 24
    offsets = torch.tensor([0, 8, 18, 24], dtype=torch.int32, device='cuda')
    amplitudes = [0.02, 0.2, 2.0]

    fmt = NVFP4Format()
    bits_l, scales_l, gs_l, refs_l = [], [], [], []
    for amp in amplitudes:
        w = torch.randn(N, K) * (amp / math.sqrt(K))
        bits, scale, gs = _quantize_nvfp4(w)
        assert torch.isfinite(gs) and gs > 0
        bits_l.append(bits.cuda())
        scales_l.append(scale.to(torch.float8_e4m3fn).cuda())
        gs_l.append(gs.reshape(1).cuda())
        refs_l.append(_dequant_nvfp4(bits, scale, gs))  # [K, N] fp32
    for i in range(E):
        for j in range(i + 1, E):
            assert not torch.allclose(gs_l[i].cpu(), gs_l[j].cpu()), \
                f'global scales must be pairwise distinct (experts {i},{j})'

    plan_dtype = _supported_plan_dtype()
    linear = get_linear()
    with linear._activate():
        plan = linear.get_weight_plan(weight_format=fmt, dtype=plan_dtype, grouped=True)
        weight = linear.prepare_weight(bits_l, plan=plan, scales=scales_l, global_scale=gs_l)

        x = torch.randn(T, K, device='cuda', dtype=plan_dtype)
        exec_plan, out, _ = linear.tune(x, weight, offsets=offsets)
        assert out.dtype == plan_dtype

    # Reference: each expert's segment against its own dequantized weight.
    # The kernel writes the output dtype; on bf16 lanes rounding the FP32
    # reference alone exceeds the fixed 1e-2 bound, so compare against the
    # reference rounded to the output dtype (review of #5173).
    for e in range(E):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        if lo == hi:
            continue
        ref = (x[lo:hi].float() @ refs_l[e].cuda().float()).to(out.dtype).float()
        err = (out[lo:hi].float() - ref).abs().max().item()
        assert err < 1e-2, f'expert {e}: max abs err {err}'

    # Sensitivity control: with a shared (expert-0) scale the error must be
    # large -- otherwise the test cannot detect constant-scale bugs.
    wrong = [
        _dequant_nvfp4(
            bits_l[e].cpu(),
            scales_l[e].cpu().float(),
            gs_l[0].cpu().reshape(1),
        )
        for e in range(E)
    ]
    wrong_err = max(
        (x[int(offsets[e]):int(offsets[e + 1])].float() @ wrong[e].cuda().float()
         - out[int(offsets[e]):int(offsets[e + 1])].float()).abs().max().item()
        for e in range(E)
        if int(offsets[e]) < int(offsets[e + 1])
    )
    assert wrong_err > 1.0, f'wrong-scale control error too small: {wrong_err}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_fuse_weight_rejects_global_scale():
    """Insurance: the fused-SiLU lane has a single per-tensor scale slot;
    a global-scale bundle must be rejected loudly instead of silently
    serving two differently-scaled projections with one scalar."""
    from lmdeploy.turbomind.linear import get_linear

    linear = get_linear()
    with linear._activate():
        plan = linear.get_weight_plan(weight_format=NVFP4Format(), dtype=_supported_plan_dtype())
        w = torch.zeros(16, 64, dtype=torch.uint8)
        with pytest.raises(ValueError, match='global scale'):
            linear.fuse_weight((w, w), plan=plan, global_scale=torch.tensor([2.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cpu_source_packing_parity():
    """B6 prerequisite gate: the nvfp4 dense lane packed from HOST-resident
    raw-e4m3 codes plus the reciprocal global-scale bridge must match the
    device-source pack byte for byte (the prior round's documented gap)."""
    from lmdeploy.turbomind.linear import get_linear

    torch.manual_seed(0)
    fmt = NVFP4Format()
    K, N, M = 512, 128, 32
    w_dense = torch.randn(N, K) * (0.1 / math.sqrt(K))
    bits, scale, global_scale = _quantize_nvfp4(w_dense)

    plan_dtype = _supported_plan_dtype()
    linear = get_linear()
    with linear._activate():
        plan = linear.get_weight_plan(weight_format=fmt, dtype=plan_dtype)
        weight_cpu = linear.prepare_weight(
            bits,
            plan=plan,
            scales=scale.to(torch.float8_e4m3fn),
            global_scale=global_scale.reshape(1),
        )
        weight_gpu = linear.prepare_weight(
            bits.cuda(),
            plan=plan,
            scales=scale.to(torch.float8_e4m3fn).cuda(),
            global_scale=global_scale.reshape(1).cuda(),
        )
        x = torch.randn(M, K, device='cuda', dtype=plan_dtype)
        _, out_cpu, _ = linear.tune(x, weight_cpu)
        _, out_gpu, _ = linear.tune(x, weight_gpu)

    assert torch.equal(out_cpu, out_gpu), 'nvfp4 CPU-source packing diverged'
    # and the CPU-source pack is still numerically correct
    ref = x.float() @ _dequant_nvfp4(bits, scale, global_scale).cuda().float()
    assert (out_cpu.float() - ref).abs().max().item() < 1e-2
