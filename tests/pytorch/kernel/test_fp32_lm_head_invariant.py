"""Real CUDA FP32 head/primitive invariance.

CPU run must report skips, not passes.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA numerical test')


@pytest.mark.parametrize('rows', [2, 8, 17, 32, 64])
@pytest.mark.parametrize('transposed', [False, True])
def test_fixed_fp32_projection_rows_and_weight_stride(rows, transposed):
    from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import fixed_fp32_linear

    torch.manual_seed(43)
    x = torch.randn(1, 129, device='cuda')
    w = torch.randn((129, 137) if transposed else (137, 129), device='cuda')
    if transposed:
        w = w.T
    bias = torch.randn(137, device='cuda')
    reference = fixed_fp32_linear(x, w, bias)
    other = torch.randn(rows, 129, device='cuda')
    other[rows // 2] = x[0]
    actual = fixed_fp32_linear(other, w, bias)
    assert torch.equal(actual[rows // 2], reference[0])
    expected = torch.nn.functional.linear(other.double(), w.double(), bias.double()).float()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_lm_head_owner_uses_fixed_path_with_fp32_weights():
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.nn.embedding import ParallelLMHead

    torch.manual_seed(51)
    with build_model_context(BuildModelContext(enable_batch_invariant=True, fp32_lm_head=True)):
        head = ParallelLMHead(256, 128, dtype=torch.bfloat16, device='cuda', is_tp=False)
    with torch.no_grad():
        head.weight.normal_(std=0.02)
    x = torch.randn(1, 128, device='cuda', dtype=torch.bfloat16)
    assert head.weight.dtype == torch.float32
    reference = head(x)
    for rows in (2, 8, 17, 32):
        actual = head(x.expand(rows, -1).contiguous())
        assert torch.equal(actual[0], reference[0])


def test_fixed_projection_offsets_beyond_signed_int32():
    from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import fixed_fp32_linear

    if torch.cuda.mem_get_info()[0] < 12 * (1 << 30):
        pytest.skip('8GiB sparse-stride address test requires 12GiB free')
    # Only three weight values are read; their valid storage offsets straddle 2**31.
    weight = torch.empty_strided((3, 1), (1 << 30, 1), device='cuda', dtype=torch.float32)
    for i in range(3):
        weight[i, 0] = i + 1
    x = torch.tensor([[1.0], [2.0]], device='cuda')
    actual = fixed_fp32_linear(x, weight)
    expected = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], device='cuda')
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('rows', [1, 6, 8, 9, 12, 16, 17, 48, 63, 64, 65, 129, 383, 384, 385])
def test_large_fp32_projection_matches_original_k32_schedule(rows):
    import triton

    from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import _fixed_fp32_linear, fixed_fp32_linear

    torch.manual_seed(123)
    x = torch.randn(rows, 4096, device='cuda')
    weight = torch.randn(1025, 4096, device='cuda') * 0.02
    bias = torch.randn(1025, device='cuda')
    reference = torch.empty(rows, 1025, device='cuda')
    _fixed_fp32_linear[(triton.cdiv(rows, 16), triton.cdiv(1025, 64))](
        x, weight, bias, reference, rows, 1025, 4096, *weight.stride(), True,
        64, num_warps=4, num_stages=2)
    actual = fixed_fp32_linear(x, weight, bias)
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))


@pytest.mark.parametrize('rows', [63, 64, 65, 384])
def test_large_projection_is_bitexact_across_dispatch_boundary(rows):
    from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import fixed_fp32_linear

    torch.manual_seed(73)
    weight = torch.randn(1025, 4096, device='cuda') * 0.02
    bias = torch.randn(1025, device='cuda')
    x = torch.randn(1, 4096, device='cuda')
    reference = fixed_fp32_linear(x, weight, bias)
    other = torch.randn(rows, 4096, device='cuda')
    other[rows // 2] = x[0]
    actual = fixed_fp32_linear(other, weight, bias)
    assert torch.equal(actual[rows // 2].view(torch.int32), reference[0].view(torch.int32))
