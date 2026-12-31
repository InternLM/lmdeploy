import pytest
import torch

from lmdeploy.utils import is_bf16_supported


def _bf16_mark():
    return pytest.mark.skipif(not is_bf16_supported(), reason='bf16 not supported.')


class TestRMSNorm:

    @pytest.fixture(autouse=True, scope='class')
    def initialize(self):
        seed = 42
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        yield

    @pytest.fixture(scope='class')
    def dtype(self, request):
        yield request.param

    @pytest.fixture(scope='class')
    def input_shape(self, request):
        yield request.param

    @pytest.fixture(scope='class')
    def hidden_size(self, input_shape):
        yield input_shape[-1]

    @pytest.fixture(scope='class')
    def input(self, dtype, input_shape):
        yield torch.randn(input_shape, dtype=dtype, device='cuda')

    @pytest.fixture(scope='class')
    def weight(self, dtype, hidden_size):
        yield torch.randn(hidden_size, dtype=dtype, device='cuda')

    @pytest.fixture(scope='class')
    def eps(self):
        yield 1e-6

    @pytest.fixture(scope='class')
    def gt(self, input, weight, eps):
        input_dtype = input.dtype
        input = input.to(torch.float32)
        variance = (input * input).mean(-1, keepdim=True)
        input = input * torch.rsqrt(variance + eps)
        return weight * input.to(input_dtype)

    @pytest.mark.parametrize('input_shape', [(2, 4, 4096), (4, 4096), (4096, )], indirect=True)
    @pytest.mark.parametrize('dtype', [pytest.param(torch.bfloat16, marks=_bf16_mark()), torch.float16], indirect=True)
    def test_rms_norm(self, input, weight, eps, gt):
        from lmdeploy.pytorch.kernels.cuda import rms_norm

        out = rms_norm(input, weight, eps)
        torch.testing.assert_close(out, gt)

    @pytest.fixture(scope='class')
    def residual(self, dtype, input_shape):
        yield torch.randn(input_shape, dtype=dtype, device='cuda')

    @pytest.fixture(scope='class')
    def gt_residual(self, input, residual, weight, eps):

        input = input + residual
        out_res = input
        input_dtype = input.dtype
        input = input.to(torch.float32)
        variance = (input * input).mean(-1, keepdim=True)
        input = input * torch.rsqrt(variance + eps)
        return weight * input.to(input_dtype), out_res

    @pytest.mark.parametrize('input_shape', [(2, 4, 4096), (4, 4096), (4096, )], indirect=True)
    @pytest.mark.parametrize('dtype', [pytest.param(torch.bfloat16, marks=_bf16_mark()), torch.float16], indirect=True)
    def test_rms_norm_residual(self, input, residual, weight, eps, gt_residual):
        from lmdeploy.pytorch.kernels.cuda import rms_norm

        out, out_res = rms_norm(input, weight, eps, residual=residual)
        gt, gt_res = gt_residual
        torch.testing.assert_close(out, gt)
        torch.testing.assert_close(out_res, gt_res)


class TestRMSNormDynamicQuant:

    @pytest.fixture(autouse=True)
    def initialize(self):
        seed = 42
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        yield

    @staticmethod
    def _ref(x, weight, eps, residual=None, quant_dtype=torch.int8):
        if residual is not None:
            new_x = x + residual
        else:
            new_x = x
        xf = new_x.to(torch.float32)
        variance = (xf * xf).mean(-1, keepdim=True)
        normed = (weight * (xf * torch.rsqrt(variance + eps))).to(x.dtype)
        qinfo = torch.finfo(quant_dtype) if quant_dtype.is_floating_point else torch.iinfo(quant_dtype)
        scale = normed.abs().amax(dim=-1, keepdim=True).to(torch.float32) / qinfo.max
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = normed.to(torch.float32) / safe_scale
        if not quant_dtype.is_floating_point:
            q = torch.round(q)
        q = q.clamp(qinfo.min, qinfo.max).to(quant_dtype)
        if residual is None:
            return q, scale
        return q, scale, new_x

    @pytest.mark.parametrize('hidden_size', [16, 24, 300])
    @pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
    def test_strided_2d_slice(self, hidden_size, dtype):
        from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import rms_norm_dynamic_quant

        buf = torch.randn((8, 2 * hidden_size), dtype=dtype, device='cuda')
        x = buf[:, :hidden_size]
        w = torch.randn(hidden_size, dtype=dtype, device='cuda')

        y_ref, s_ref = rms_norm_dynamic_quant(x.contiguous(), w, eps=1e-5, quant_dtype=torch.int8)
        y, s = rms_norm_dynamic_quant(x, w, eps=1e-5, quant_dtype=torch.int8)
        assert y.is_contiguous()
        assert torch.equal(y, y_ref)
        assert torch.equal(s, s_ref)

        res_buf = torch.randn((8, 2 * hidden_size), dtype=dtype, device='cuda')
        res = res_buf[:, :hidden_size]
        for x_in, res_in in [(x, res), (x.contiguous(), res), (x, res.contiguous())]:
            yr_ref, sr_ref, out_r_ref = rms_norm_dynamic_quant(
                x_in.contiguous(), w, eps=1e-5, residual=res_in.contiguous(), quant_dtype=torch.int8)
            yr, sr, out_r = rms_norm_dynamic_quant(x_in, w, eps=1e-5, residual=res_in, quant_dtype=torch.int8)
            assert yr.is_contiguous() and out_r.is_contiguous()
            assert torch.equal(yr, yr_ref)
            assert torch.equal(sr, sr_ref)
            assert torch.equal(out_r, out_r_ref)

    @pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
    def test_strided_3d_and_transposed(self, dtype):
        from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import rms_norm_dynamic_quant

        hidden_size = 24
        w = torch.randn(hidden_size, dtype=dtype, device='cuda')

        buf3 = torch.randn((2, 3, hidden_size), dtype=dtype, device='cuda')
        x3 = buf3[:, :-1, :]
        res3 = torch.randn((2, 3, hidden_size), dtype=dtype, device='cuda')[:, :-1, :]

        y_ref, s_ref = rms_norm_dynamic_quant(x3.contiguous(), w, eps=1e-5, quant_dtype=torch.int8)
        y, s = rms_norm_dynamic_quant(x3, w, eps=1e-5, quant_dtype=torch.int8)
        assert y.is_contiguous()
        assert torch.equal(y, y_ref)
        assert torch.equal(s, s_ref)

        yr_ref, sr_ref, out_r_ref = rms_norm_dynamic_quant(
            x3.contiguous(), w, eps=1e-5, residual=res3.contiguous(), quant_dtype=torch.int8)
        yr, sr, out_r = rms_norm_dynamic_quant(x3, w, eps=1e-5, residual=res3, quant_dtype=torch.int8)
        assert yr.is_contiguous() and out_r.is_contiguous()
        assert torch.equal(yr, yr_ref)
        assert torch.equal(sr, sr_ref)
        assert torch.equal(out_r, out_r_ref)

        x_t = torch.randn((hidden_size, 6), dtype=dtype, device='cuda').transpose(0, 1)
        yt_ref, st_ref = rms_norm_dynamic_quant(x_t.contiguous(), w, eps=1e-5, quant_dtype=torch.int8)
        yt, st = rms_norm_dynamic_quant(x_t, w, eps=1e-5, quant_dtype=torch.int8)
        assert yt.is_contiguous()
        assert torch.equal(yt, yt_ref)
        assert torch.equal(st, st_ref)

        x_1d = torch.randn((hidden_size, ), dtype=dtype, device='cuda')
        y1_ref, s1_ref = rms_norm_dynamic_quant(x_1d.unsqueeze(0), w, eps=1e-5, quant_dtype=torch.int8)
        y1, s1 = rms_norm_dynamic_quant(x_1d, w, eps=1e-5, quant_dtype=torch.int8)
        assert y1.shape == (hidden_size, ) and s1.shape == (1, )
        assert torch.equal(y1, y1_ref.squeeze(0))
        assert torch.equal(s1, s1_ref.squeeze(0))

        x_empty = torch.empty((0, hidden_size), dtype=dtype, device='cuda')
        ye, se = rms_norm_dynamic_quant(x_empty, w, eps=1e-5, quant_dtype=torch.int8)
        assert ye.shape == (0, hidden_size) and se.shape == (0, 1)
        ye_r, se_r, out_re = rms_norm_dynamic_quant(x_empty, w, eps=1e-5, residual=x_empty, quant_dtype=torch.int8)
        assert ye_r.shape == (0, hidden_size) and se_r.shape == (0, 1) and out_re.shape == (0, hidden_size)

    @pytest.mark.parametrize('hidden_size', [16, 24])
    @pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
    def test_zero_rows(self, hidden_size, dtype):
        from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import rms_norm_dynamic_quant

        w = torch.randn(hidden_size, dtype=dtype, device='cuda')
        x = torch.zeros((3, hidden_size), dtype=dtype, device='cuda')
        x[1] = torch.randn(hidden_size, dtype=dtype, device='cuda')

        y, s = rms_norm_dynamic_quant(x, w, eps=1e-5, quant_dtype=torch.int8)
        assert s[0].item() == 0.0 and s[2].item() == 0.0
        assert torch.all(y[0] == 0) and torch.all(y[2] == 0)
        assert torch.all(y[0].float() * s[0] == 0.0)

        x_res = torch.randn((3, hidden_size), dtype=dtype, device='cuda')
        res = torch.randn((3, hidden_size), dtype=dtype, device='cuda')
        res[0] = -x_res[0]
        yr, sr, out_r = rms_norm_dynamic_quant(x_res, w, eps=1e-5, residual=res, quant_dtype=torch.int8)
        assert torch.all(out_r[0] == 0)
        assert sr[0].item() == 0.0
        assert torch.all(yr[0] == 0)

    @pytest.mark.parametrize('hidden_size', [16, 24, 300, 1024])
    @pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
    def test_non_power_of_two_cols(self, hidden_size, dtype):
        from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import rms_norm_dynamic_quant

        x = torch.randn((4, hidden_size), dtype=dtype, device='cuda')
        res = torch.randn((4, hidden_size), dtype=dtype, device='cuda')
        w = torch.randn(hidden_size, dtype=dtype, device='cuda')

        y, s = rms_norm_dynamic_quant(x, w, eps=1e-5, quant_dtype=torch.int8)
        y_ref, s_ref = self._ref(x, w, eps=1e-5, quant_dtype=torch.int8)
        torch.testing.assert_close(s, s_ref, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(y.float() * s, y_ref.float() * s_ref, atol=5e-2, rtol=5e-2)

        yr, sr, out_r = rms_norm_dynamic_quant(x, w, eps=1e-5, residual=res, quant_dtype=torch.int8)
        yr_ref, sr_ref, out_r_ref = self._ref(x, w, eps=1e-5, residual=res, quant_dtype=torch.int8)
        torch.testing.assert_close(out_r, out_r_ref)
        torch.testing.assert_close(sr, sr_ref, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(yr.float() * sr, yr_ref.float() * sr_ref, atol=5e-2, rtol=5e-2)
