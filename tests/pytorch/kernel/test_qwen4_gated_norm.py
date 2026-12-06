# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None,
                                reason='NVIDIA CUDA required')


@pytest.mark.parametrize('rows', [1, 32, 263, 1025])
@torch.inference_mode()
def test_qwen4_gated_norm(rows):
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm

    # Preserve the row stride of the packed QKVZ projection on the reference path.
    generator = torch.Generator(device='cuda').manual_seed(17)
    options = dict(device='cuda', dtype=torch.bfloat16)
    x = torch.randn((rows, 128), generator=generator, **options)
    gate = torch.randn((rows, 256), generator=generator, **options)[:, :128]
    weight = torch.randn(128, generator=generator, **options)
    norm = sigmoid_rms_norm(x, weight, gate, 1e-6)
    inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    expected = ((x.float() * inv_rms) * weight.float() * gate.float().sigmoid()).bfloat16()
    torch.testing.assert_close(norm, expected, rtol=0.008, atol=1e-6)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sigmoid_rms_norm(x, weight, gate, 1e-6)
    x.neg_()
    graph.replay()
    torch.testing.assert_close(out, -norm, rtol=0, atol=0)
