# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Sleep lifecycle tests for host-resident TurboMind packing buffers."""

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.backends.cuda.tm_gemm_modules import TurbomindGemmW4A16Impl
from lmdeploy.pytorch.nn.linear.tm_gemm import TmGemmLinear


def _host_resident_linear():
    module = TmGemmLinear.__new__(TmGemmLinear)
    nn.Module.__init__(module)
    module.cpu_resident_requested = True
    module.impl = TurbomindGemmW4A16Impl(128, 64, 128)
    module.register_parameter('qweight', nn.Parameter(torch.empty(128, 8, dtype=torch.int32), requires_grad=False))
    module.register_parameter('scales', nn.Parameter(torch.empty(1, 64), requires_grad=False))
    module.register_parameter('qzeros', nn.Parameter(torch.empty(1, 8, dtype=torch.int32), requires_grad=False))
    module.register_parameter('bias', None)
    return module


@pytest.mark.parametrize(('level', 'expected_device'), [(1, 'cpu'), (2, 'meta')])
def test_sleep_releases_host_packing_buffers_only_at_level_two(level, expected_device):
    module = _host_resident_linear()
    shapes = {name: parameter.shape for name, parameter in module.named_parameters()}

    module.sleep_release(level)

    assert {parameter.device.type for parameter in module.parameters()} == {expected_device}
    assert {name: parameter.shape for name, parameter in module.named_parameters()} == shapes
