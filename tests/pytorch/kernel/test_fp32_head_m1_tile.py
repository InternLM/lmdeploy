import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')

@pytest.mark.parametrize('n', [1024, 19360, 38720])
def test_m1_new_tile_keeps_legacy_k32_bits_and_graph(n):
    import triton

    from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import _fixed_fp32_linear, fixed_fp32_linear
    x = torch.randn(1, 4096, device='cuda')
    w = torch.randn(n, 4096, device='cuda') / 64
    bias = torch.randn(n, device='cuda')
    def legacy():
        out = torch.empty(1, n, device='cuda')
        _fixed_fp32_linear[(1, triton.cdiv(n, 256))](
            x, w, bias, out, 1, n, 4096, *w.stride(), True, 256, 8, num_warps=2, num_stages=2)
        return out
    expected = legacy()
    assert torch.equal(fixed_fp32_linear(x, w, bias).view(torch.int32), expected.view(torch.int32))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fixed_fp32_linear(x, w, bias)
    x.mul_(.75)
    w[0].add_(.001)
    bias.add_(.001)
    graph.replay()
    assert torch.equal(out.view(torch.int32), legacy().view(torch.int32))
    # A one-row value must remain the same in the unchanged multi-row path.
    batch = x.expand(6, -1).contiguous()
    assert torch.equal(out.view(torch.int32), fixed_fp32_linear(batch, w, bias)[:1].view(torch.int32))
