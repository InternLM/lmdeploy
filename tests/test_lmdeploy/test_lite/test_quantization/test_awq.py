# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.lite.quantization.awq import smooth_ln_fcs


@pytest.mark.parametrize('dtype,activations,expected', [
    (torch.float16, [256, 4096, 1], [0.5, 2, 1]),
    (torch.float16, [0, 0, 1], [1, 1, 1]),
    (torch.float64, [1e80, 1.6e81, 1], [0.5, 2, 1]),
])
@torch.no_grad()
def test_smooth_ln_fcs_normalization(dtype, activations, expected):
    ln = torch.nn.LayerNorm(3, dtype=dtype)
    ln.weight[-1] = 0
    fc = torch.nn.Linear(3, 1, bias=False, dtype=dtype)
    fc.weight.copy_(torch.tensor([[1 / 1024, 1 / 1024, 1]]))
    x = torch.tensor([[1, 3, 4]], dtype=dtype)
    reference = fc(ln(x))

    scales = smooth_ln_fcs(ln, [fc], torch.tensor(activations, dtype=dtype))

    torch.testing.assert_close(scales, torch.tensor(expected, dtype=dtype))
    torch.testing.assert_close(fc(ln(x)), reference)
