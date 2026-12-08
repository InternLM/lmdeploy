# Copyright (c) OpenMMLab. All rights reserved.
"""Public optimized wrapper versus the original IEEE K32 launch schedule."""
import os
import subprocess
import sys

import pytest
import torch
import triton

from lmdeploy.pytorch.backends.cuda.batch_invariant import apply_batch_invariant_policy
from lmdeploy.pytorch.config import BackendConfig
from lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear import _fixed_fp32_linear, fixed_fp32_linear


def old_projection(x, weight, bias=None):
    values = x.reshape(-1, x.shape[-1]).contiguous()
    n, k = weight.shape
    out = x.new_empty((*x.shape[:-1], n))
    _fixed_fp32_linear[(triton.cdiv(values.shape[0], 16), triton.cdiv(n, 64))](
        values, weight, bias, out, values.shape[0], n, k, *weight.stride(), bias is not None,
        64, 16, num_warps=4, num_stages=2)
    return out


def bits_equal(a, b):
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def run_isolated(*args):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    # Set cuBLAS policy before the child imports torch, never in the pytest parent.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
               CUBLAS_WORKSPACE_CONFIG=':16:8', CUBLASLT_WORKSPACE_SIZE='1')
    proc = subprocess.run([sys.executable, __file__, *map(str, args)], env=env, timeout=180)
    if proc.returncode == 77:
        pytest.skip('BI requires a Hopper GPU')
    proc.check_returncode()


@pytest.mark.parametrize('n,m', [(24575, 4), (24576, 16), (24577, 129),
                                (62080, 4), (62080, 32), (62080, 129)])
def test_public_k2048_wrapper_preserves_ieee_bits(n, m):
    run_isolated(n, m)


@torch.inference_mode()
def check_projection(n, m):
    torch.manual_seed(20261202)
    # Genuine FP32 weights also cover live updates, not only BF16-promoted checkpoint values.
    weight = torch.randn(n, 2048, dtype=torch.float32, device='cuda') / 32
    for family in ('fp32', 'bf16-promoted'):
        x = torch.randn(m, 2048, device='cuda')
        if family == 'bf16-promoted':
            x = x.bfloat16().float()
        bits_equal(old_projection(x, weight), fixed_fp32_linear(x, weight))
        bits_equal(fixed_fp32_linear(x[-1:], weight)[0], fixed_fp32_linear(x, weight)[-1])


def test_k2048_graph_layout_bias_and_live_update():
    run_isolated('graph')


@torch.inference_mode()
def check_graph():
    torch.manual_seed(20261202)
    weight = torch.randn(24577, 2048, dtype=torch.float32, device='cuda') / 32
    bias = torch.randn(24577, device='cuda')
    x = torch.randn(2, 2, 2048, device='cuda')
    bits_equal(old_projection(x, weight, bias), fixed_fp32_linear(x, weight, bias))
    x = torch.randn(6, 4096, device='cuda')[1:5, ::2]
    bits_equal(old_projection(x, weight), fixed_fp32_linear(x, weight))
    transposed = weight.T.contiguous().T
    bits_equal(old_projection(x, transposed), fixed_fp32_linear(x, transposed))
    x = torch.randn(4, 2048, device='cuda')
    fixed_fp32_linear(x, weight, bias)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fixed_fp32_linear(x, weight, bias)
    x.mul_(0.5)
    weight[0].add_(0.00001)
    bias.add_(0.00001)
    graph.replay()
    bits_equal(old_projection(x, weight, bias), result)


if __name__ == '__main__':
    if torch.cuda.get_device_capability()[0] != 9:
        sys.exit(77)
    apply_batch_invariant_policy(BackendConfig(enable_batch_invariant=True), validate_device=True)
    if sys.argv[1:] == ['graph']:
        check_graph()
    else:
        check_projection(*map(int, sys.argv[1:]))
