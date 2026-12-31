import pytest
import torch
import torch.nn.functional as F


def _reference_pre_reduce(x, pre, out_dtype):
    return torch.sum(pre.unsqueeze(-1) * x, dim=-2).to(out_dtype)


def _reference_post_expand(x, residual, post, comb):
    # comb is [..., src, out]; the post-expand mixes residuals as
    # matmul(comb.T, residual) == sum_src comb[src, out] * residual[src].
    y = post.unsqueeze(-1) * x.float().unsqueeze(-2)
    y += torch.matmul(comb.float().transpose(-1, -2), residual.float())
    return y.to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
class TestHcPrePost:

    @pytest.fixture(autouse=True)
    def _seed(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize('lead_shape, dim', [
        ((2, 3), 128),
        ((5,), 257),
    ])
    def test_pre_reduce(self, lead_shape, dim):
        from lmdeploy.pytorch.nn import HcPrePost
        hc_mult = 4
        x = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.float32)
        pre = torch.randn(*lead_shape, hc_mult, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult)
        out = op.pre_reduce(x, pre, torch.bfloat16)
        ref = _reference_pre_reduce(x, pre, torch.bfloat16)

        assert out.shape == (*lead_shape, dim)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    def test_pre(self):
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
        from lmdeploy.pytorch.nn import HcPrePost, rms_scale
        hc_mult = 4
        sinkhorn_iters = 3
        sinkhorn_eps = 1e-6
        norm_eps = 1e-6
        lead_shape = (2, 3)
        dim = 128
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * dim

        x = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
        hc_fn = torch.randn(mix_hc, hc_dim, device='cuda', dtype=torch.float32)
        hc_scale = torch.randn(3, device='cuda', dtype=torch.float32)
        hc_base = torch.randn(mix_hc, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult, sinkhorn_iters, sinkhorn_eps)
        out, post, comb = op.pre(x, hc_fn, hc_scale, hc_base, norm_eps)

        x_flat = x.flatten(2).float()
        mixes = rms_scale(F.linear(x_flat, hc_fn), x_flat, eps=norm_eps)
        pre_ref, post_ref, comb_ref = hc_split_sinkhorn(
            mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, sinkhorn_eps)
        out_ref = _reference_pre_reduce(x_flat.view_as(x), pre_ref, x.dtype)

        assert out.shape == (*lead_shape, dim)
        assert post.shape == (*lead_shape, hc_mult)
        assert comb.shape == (*lead_shape, hc_mult, hc_mult)
        torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(post, post_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(comb, comb_ref, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize('lead_shape, dim', [
        ((2, 3), 128),
        ((5,), 257),
    ])
    def test_post_expand(self, lead_shape, dim):
        from lmdeploy.pytorch.nn import HcPrePost
        hc_mult = 4
        x = torch.randn(*lead_shape, dim, device='cuda', dtype=torch.bfloat16)
        residual = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
        post = torch.randn(*lead_shape, hc_mult, device='cuda', dtype=torch.float32)
        comb = torch.randn(*lead_shape, hc_mult, hc_mult, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult)
        out = op.post_expand(x, residual, post, comb)
        ref = _reference_post_expand(x, residual, post, comb)

        assert out.shape == (*lead_shape, hc_mult, dim)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)



def _cuda_has_memory(num_bytes: int) -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.mem_get_info()[0] >= num_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dim', [128, 257])
def test_pre_reduce_and_norm_match_reference(dim):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_pre_reduce, hc_pre_reduce_norm

    torch.manual_seed(0)
    rows, hc_mult = 5, 4
    x = torch.randn(rows, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
    pre = torch.randn(rows, hc_mult, device='cuda', dtype=torch.float32)

    out = hc_pre_reduce(x, pre, hc_mult)
    reduced = (pre[:, :, None] * x.float()).sum(dim=1)
    torch.testing.assert_close(out, reduced.to(torch.bfloat16), atol=2e-2, rtol=2e-2)

    weight = torch.randn(dim, device='cuda', dtype=torch.bfloat16)
    eps = 1e-6
    norm = hc_pre_reduce_norm(x, pre, hc_mult, weight, eps, torch.bfloat16)
    reduced_cast = reduced.to(torch.bfloat16).float()
    var = (reduced_cast * reduced_cast).mean(dim=-1, keepdim=True)
    expected = (weight.float() * (reduced_cast * torch.rsqrt(var + eps))).to(torch.bfloat16)
    torch.testing.assert_close(norm, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('store_fp32', [False, True])
def test_post_expand_matches_reference(store_fp32):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand

    torch.manual_seed(1)
    rows, hc_mult, dim = 5, 4, 257
    x = torch.randn(rows, dim, device='cuda', dtype=torch.bfloat16)
    residual = torch.randn(rows, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
    post = torch.randn(rows, hc_mult, device='cuda', dtype=torch.float32)
    comb = torch.randn(rows, hc_mult, hc_mult, device='cuda', dtype=torch.float32)
    out_fp32 = torch.empty(rows, hc_mult, dim, device='cuda', dtype=torch.float32) if store_fp32 else None

    out = hc_post_expand(x, residual, post, comb, hc_mult, out_fp32=out_fp32)
    ref = post[:, :, None] * x.float()[:, None, :] + torch.matmul(comb.float().transpose(-1, -2), residual.float())
    torch.testing.assert_close(out, ref.to(x.dtype), atol=2e-2, rtol=2e-2)
    if out_fp32 is not None:
        torch.testing.assert_close(out_fp32, ref.to(x.dtype).float(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('kernel', ['pre', 'pre_norm'])
def test_hc_pre_kernels_large_int64_row_offsets(kernel):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_pre_reduce, hc_pre_reduce_norm

    n_rows, hc_mult, dim = 74900, 4, 7168
    required = n_rows * hc_mult * dim + n_rows * dim * 2 + 1024**3
    if not _cuda_has_memory(required):
        pytest.skip('not enough free GPU memory for int64 row-offset regression')

    # uint8 x keeps the regression near ~3.2 GiB while row_id * x_stride_n
    # still exceeds 2^31 - 1 at the tail row (74900 * 4 * 7168 > 2^31).
    x = torch.ones((n_rows, hc_mult, dim), device='cuda', dtype=torch.uint8)
    pre = torch.ones((n_rows, hc_mult), device='cuda', dtype=torch.float32)
    if kernel == 'pre':
        out = hc_pre_reduce(x, pre, hc_mult, torch.bfloat16)
        torch.cuda.synchronize()
        assert out.shape == (n_rows, dim)
        assert out[0, 0].item() == 4.0
        assert out[-1, -1].item() == 4.0
        sampled = out[::4096].float()
        assert sampled.min().item() == 4.0 and sampled.max().item() == 4.0
    else:
        weight = torch.ones((dim, ), device='cuda', dtype=torch.float32)
        out = hc_pre_reduce_norm(x, pre, hc_mult, weight, 1e-6, torch.bfloat16)
        torch.cuda.synchronize()
        assert out.shape == (n_rows, dim)
        assert abs(out[0, 0].item() - 1.0) < 2e-2
        assert abs(out[-1, -1].item() - 1.0) < 2e-2
        sampled = out[::4096].float()
        assert abs(sampled.min().item() - 1.0) < 2e-2
        assert abs(sampled.max().item() - 1.0) < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_hc_post_expand_large_int64_row_offsets():
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand

    n_rows, hc_mult, dim = 74900, 4, 7168
    required = 2 * n_rows * hc_mult * dim + n_rows * dim + 1024**3
    if not _cuda_has_memory(required):
        pytest.skip('not enough free GPU memory for int64 row-offset regression')

    # uint8 keeps the regression near ~4.8 GiB; row_id * residual/out stride
    # and (row_id * hc_mult + out_h) * dim exceed 2^31 - 1 at the tail row.
    x = torch.ones((n_rows, dim), device='cuda', dtype=torch.uint8)
    residual = torch.ones((n_rows, hc_mult, dim), device='cuda', dtype=torch.uint8)
    post = torch.ones((n_rows, hc_mult), device='cuda', dtype=torch.float32)
    comb = torch.full((n_rows, hc_mult, hc_mult), 0.25, device='cuda', dtype=torch.float32)
    out = hc_post_expand(x, residual, post, comb, hc_mult)
    torch.cuda.synchronize()
    assert out.shape == (n_rows, hc_mult, dim)
    assert out.dtype == torch.uint8
    assert out[0, 0, 0].item() == 2
    assert out[-1, -1, -1].item() == 2
    sampled = out[::4096]
    assert sampled.amin().item() == 2 and sampled.amax().item() == 2
