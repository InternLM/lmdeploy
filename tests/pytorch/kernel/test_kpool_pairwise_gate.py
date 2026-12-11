import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')

def bits(x, y):
    assert torch.equal(x.view(torch.int32), y.view(torch.int32))

@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('rows', [1, 3, 6, 8, 32, 64, 129, 384, 2048])
def test_pairwise_rows_alignment_and_fp64(dtype, rows):
    from lmdeploy.pytorch.kernels.cuda.kpool import project_kpool_head_gate
    torch.manual_seed(61202)
    w = torch.randn(32, 4096, device='cuda') / 64
    x = torch.randn(rows, 4096, device='cuda', dtype=dtype)
    ref = project_kpool_head_gate(x, w)
    padded = torch.cat([torch.zeros_like(x[:1]), x, torch.ones_like(x[:1])])
    bits(ref, project_kpool_head_gate(padded, w)[1:-1])
    off = torch.empty(rows, 4097, device='cuda', dtype=dtype)
    off[:, 1:] = x
    bits(ref, project_kpool_head_gate(off[:, 1:], w))
    wb = torch.empty(32, 4097, device='cuda')
    wb[:, 1:] = w
    bits(ref, project_kpool_head_gate(x, wb[:, 1:]))
    single = project_kpool_head_gate(x[:1], w)
    bits(ref[:1], single)
    gold = x.double() @ w.double().T
    norm = x.double().abs() @ w.double().abs().T
    assert ((ref.double() - gold).abs() <= 8 * torch.finfo(torch.float32).eps * norm + 1e-7).all()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = project_kpool_head_gate(x, w)
    x.mul_(.75)
    w[0].add_(.001)
    graph.replay()
    bits(out, project_kpool_head_gate(x, w))

@pytest.mark.parametrize('width,heads', [(2048, 32), (4096, 16)])
def test_other_geometry_retains_legacy_bits(width, heads):
    import triton

    from lmdeploy.pytorch.kernels.cuda.kpool import _project_kpool_head_gate_kernel, project_kpool_head_gate
    x = torch.randn(7, width, device='cuda')
    w = torch.randn(heads, width, device='cuda')
    ref = torch.empty(7, heads, device='cuda')
    _project_kpool_head_gate_kernel[(triton.cdiv(7, 16), triton.cdiv(heads, 32))](
        x, w, ref, 7, heads, width, 16, 32, num_warps=4, num_stages=1)
    bits(project_kpool_head_gate(x, w), ref)
