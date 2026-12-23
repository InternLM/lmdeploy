# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.backends.cuda import gated_delta_rule
from lmdeploy.pytorch.kernels.cuda import w8a8_triton_kernels
from lmdeploy.pytorch.kernels.cuda.moe import ep


class _FailOnLaunchKernel:

    def __getitem__(self, grid):
        raise AssertionError(f'Unexpected kernel launch with grid={grid}')


def test_state_select_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(gated_delta_rule, '_state_select_kernel', _FailOnLaunchKernel())

    # Empty batch (B == 0)
    out = gated_delta_rule._state_select(
        torch.empty((2, 3, 4), dtype=torch.float32),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
    )
    assert out.shape == (0, 4)

    # Empty inner dimensions (inner_size == 0)
    out = gated_delta_rule._state_select(
        torch.empty((2, 3, 0, 4), dtype=torch.float32),
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([0, 0], dtype=torch.long),
    )
    assert out.shape == (2, 0, 4)

    # Non-empty output request with empty state cache -> zero output
    out = gated_delta_rule._state_select(
        torch.empty((0, 3, 4), dtype=torch.float32),
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([0, 0], dtype=torch.long),
    )
    assert out.shape == (2, 4)
    assert torch.equal(out, torch.zeros((2, 4), dtype=torch.float32))


def test_state_scatter_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(gated_delta_rule, '_state_scatter_kernel', _FailOnLaunchKernel())

    # Empty batch (B == 0)
    state = torch.ones((2, 3, 4), dtype=torch.float32)
    gated_delta_rule._state_scatter(
        state,
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, 4), dtype=torch.float16),
    )
    assert torch.equal(state, torch.ones((2, 3, 4), dtype=torch.float32))

    # Empty inner dimensions
    gated_delta_rule._state_scatter(
        torch.empty((2, 3, 0), dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.empty((1, 0), dtype=torch.float32),
    )

    # Empty state pool
    gated_delta_rule._state_scatter(
        torch.empty((0, 3, 4), dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.ones((1, 4), dtype=torch.float32),
    )


def test_matmul_kernel_dynamic_quant_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(w8a8_triton_kernels, '_linear', _FailOnLaunchKernel())
    monkeypatch.setattr(w8a8_triton_kernels, '_linear_add', _FailOnLaunchKernel())

    # Empty M (0 tokens)
    out = w8a8_triton_kernels.matmul_kernel_dynamic_quant(
        torch.empty((0, 16), dtype=torch.int8),
        torch.empty((8, 16), dtype=torch.int8),
        torch.empty((0, ), dtype=torch.float32),
        torch.ones((8, ), dtype=torch.float32),
        output_dtype=torch.float16,
    )
    assert out.shape == (0, 8)
    assert out.dtype == torch.float16

    # Empty N (0 output features)
    out = w8a8_triton_kernels.matmul_kernel_dynamic_quant(
        torch.empty((4, 16), dtype=torch.int8),
        torch.empty((0, 16), dtype=torch.int8),
        torch.ones((4, ), dtype=torch.float32),
        torch.empty((0, ), dtype=torch.float32),
        output_dtype=torch.float16,
    )
    assert out.shape == (4, 0)

    # Empty K (0 reduction dimension): no ZeroDivisionError and preserves residual + bias
    residual = torch.full((2, 3), 1.5, dtype=torch.float32)
    bias = torch.tensor([0.5, -0.5, 2.0], dtype=torch.float32)
    out = w8a8_triton_kernels.matmul_kernel_dynamic_quant(
        torch.empty((2, 0), dtype=torch.int8),
        torch.empty((3, 0), dtype=torch.int8),
        torch.ones((2, ), dtype=torch.float32),
        torch.ones((3, ), dtype=torch.float32),
        residual=residual,
        bias=bias,
        output_dtype=torch.float32,
    )
    expected = residual + bias
    torch.testing.assert_close(out, expected)


def test_ep_gather_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(ep, '_fwd_kernel_ep_gather', _FailOnLaunchKernel())

    # Empty num_tokens (0 output tokens)
    out_empty_tokens = torch.empty((0, 1024), dtype=torch.float16)
    ep.ep_gather(
        torch.empty((0, 1024), dtype=torch.float16),
        torch.empty((0, 2), dtype=torch.int64),
        torch.empty((0, 2), dtype=torch.float32),
        torch.empty((0, 2), dtype=torch.int64),
        out_empty_tokens,
    )

    # Empty input_tensor / topk while output_tensor is non-empty -> zeroed output
    out_non_empty = torch.ones((4, 1024), dtype=torch.float16)
    ep.ep_gather(
        torch.empty((0, 1024), dtype=torch.float16),
        torch.full((4, 2), -1, dtype=torch.int64),
        torch.zeros((4, 2), dtype=torch.float32),
        torch.zeros((4, 2), dtype=torch.int64),
        out_non_empty,
    )
    assert torch.equal(out_non_empty, torch.zeros((4, 1024), dtype=torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_empty_tensor_guards_cuda():
    device = torch.device('cuda')

    out_sel = gated_delta_rule._state_select(
        torch.empty((0, 2, 8), dtype=torch.float16, device=device),
        torch.tensor([0, 1], dtype=torch.long, device=device),
        torch.tensor([0, 0], dtype=torch.long, device=device),
    )
    assert out_sel.shape == (2, 8)
    assert torch.count_nonzero(out_sel) == 0

    gated_delta_rule._state_scatter(
        torch.empty((2, 2, 8), dtype=torch.float16, device=device),
        torch.empty((0, ), dtype=torch.long, device=device),
        torch.empty((0, ), dtype=torch.long, device=device),
        torch.empty((0, 8), dtype=torch.float16, device=device),
    )

    out_mm = w8a8_triton_kernels.matmul_kernel_dynamic_quant(
        torch.empty((0, 16), dtype=torch.int8, device=device),
        torch.empty((8, 16), dtype=torch.int8, device=device),
        torch.empty((0, ), dtype=torch.float32, device=device),
        torch.ones((8, ), dtype=torch.float32, device=device),
    )
    assert out_mm.shape == (0, 8)

    out_ep = torch.ones((2, 1024), dtype=torch.float16, device=device)
    ep.ep_gather(
        torch.empty((0, 1024), dtype=torch.float16, device=device),
        torch.full((2, 2), -1, dtype=torch.int64, device=device),
        torch.zeros((2, 2), dtype=torch.float32, device=device),
        torch.zeros((2, 2), dtype=torch.int64, device=device),
        out_ep,
    )
    assert torch.count_nonzero(out_ep) == 0
