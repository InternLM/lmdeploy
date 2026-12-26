# Copyright (c) OpenMMLab. All rights reserved.
import importlib

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import (
    activation,
    blocked_gemm_fp8,
    rejection_sampling,
)

apply_rotary_pos_emb = importlib.import_module('lmdeploy.pytorch.kernels.cuda.apply_rotary_pos_emb')


class _FailOnLaunchKernel:

    def __getitem__(self, grid):
        raise AssertionError(f'Unexpected kernel launch with grid={grid}')


def test_silu_and_mul_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(activation, '_silu_and_mul_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(activation, '_silu_and_mul_moe_ep_kernel', _FailOnLaunchKernel())

    out = activation.silu_and_mul(torch.empty((0, 128), dtype=torch.float16))
    assert out.shape == (0, 64)
    assert out.dtype == torch.float16

    out = activation.silu_and_mul(torch.empty((4, 0), dtype=torch.float16))
    assert out.shape == (4, 0)

    empty_out = torch.empty((0, 64), dtype=torch.float16)
    out = activation.silu_and_mul(torch.ones((4, 128), dtype=torch.float16), out=empty_out)
    assert out is empty_out

    moe_out = activation.silu_and_mul_moe_ep(
        torch.empty((0, 8, 128), dtype=torch.float16),
        torch.empty((0, ), dtype=torch.int32),
    )
    assert moe_out.shape == (0, 8, 64)

    moe_out = activation.silu_and_mul_moe_ep(
        torch.ones((2, 8, 128), dtype=torch.float16),
        torch.empty((0, ), dtype=torch.int32),
    )
    assert moe_out.shape == (2, 8, 64)


def test_apply_rotary_pos_emb_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(apply_rotary_pos_emb, 'apply_rotary_pos_emb_qk_kernel', _FailOnLaunchKernel())

    q = torch.ones((4, 8, 128), dtype=torch.float16)
    k = torch.ones((4, 4, 128), dtype=torch.float16)
    cos = torch.ones((4, 128), dtype=torch.float16)
    sin = torch.ones((4, 128), dtype=torch.float16)

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        torch.empty((0, 8, 128), dtype=torch.float16), k, cos, sin)
    assert qe.shape == (0, 8, 128)
    assert ke.shape == (4, 4, 128)

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        q, torch.empty((0, 4, 128), dtype=torch.float16), cos, sin)
    assert qe.shape == (4, 8, 128)
    assert ke.shape == (0, 4, 128)

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        q, k, torch.empty((4, 0), dtype=torch.float16), sin)
    assert qe.shape == (4, 8, 128)
    assert ke.shape == (4, 4, 128)

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        q, k, cos, torch.empty((0, 128), dtype=torch.float16))
    assert qe.shape == (4, 8, 128)
    assert ke.shape == (4, 4, 128)

    empty_qe = torch.empty((0, 8, 128), dtype=torch.float16)
    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, cos, sin, q_embed=empty_qe)
    assert qe is empty_qe


def test_blocked_gemm_fp8_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(blocked_gemm_fp8, '_gemm_fp8_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(blocked_gemm_fp8, '_gemm_fp8_tma_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(blocked_gemm_fp8, '_quant_fp8_kernel', _FailOnLaunchKernel())

    out = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.empty((0, 256), dtype=torch.float8_e4m3fn),
        torch.empty((0, 2), dtype=torch.float32),
        torch.zeros((256, 128), dtype=torch.float8_e4m3fn),
        torch.ones((2, 1), dtype=torch.float32),
    )
    assert out.shape == (0, 128)
    assert out.dtype == torch.float16

    out = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.zeros((16, 256), dtype=torch.float8_e4m3fn),
        torch.ones((16, 2), dtype=torch.float32),
        torch.empty((256, 0), dtype=torch.float8_e4m3fn),
        torch.empty((2, 0), dtype=torch.float32),
    )
    assert out.shape == (16, 0)

    out = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.empty((4, 0), dtype=torch.float8_e4m3fn),
        torch.empty((4, 0), dtype=torch.float32),
        torch.empty((0, 8), dtype=torch.float8_e4m3fn),
        torch.empty((0, 1), dtype=torch.float32),
        out_dtype=torch.float32,
    )
    assert torch.equal(out, torch.zeros((4, 8), dtype=torch.float32))

    out = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.zeros((4, 256), dtype=torch.float8_e4m3fn),
        torch.empty((0, 2), dtype=torch.float32),
        torch.zeros((256, 8), dtype=torch.float8_e4m3fn),
        torch.ones((2, 1), dtype=torch.float32),
        out_dtype=torch.float32,
    )
    assert torch.equal(out, torch.zeros((4, 8), dtype=torch.float32))

    q_out, q_scale = blocked_gemm_fp8.quant_fp8(
        torch.empty((0, 128), dtype=torch.float16),
        group_size=128,
    )
    assert q_out.shape == (0, 128)
    assert q_scale.shape == (0, 1)


def test_rejection_sampling_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(rejection_sampling, '_rejection_greedy_sample_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(rejection_sampling, '_rejection_random_sample_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(rejection_sampling, '_sample_recovered_tokens_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(rejection_sampling, '_store_recovered_tokens_kernel', _FailOnLaunchKernel())

    b, s, v = 4, 3, 32
    out = torch.zeros((b, s + 1), dtype=torch.long)
    rej = torch.zeros((b, ), dtype=torch.long)
    last = torch.zeros((b, ), dtype=torch.long)
    draft = torch.zeros((b, s), dtype=torch.long)
    dprobs = torch.ones((b, s, v), dtype=torch.float32) / v
    tprobs = torch.ones((b, s, v), dtype=torch.float32) / v
    bonus = torch.zeros((b, ), dtype=torch.long)
    seeds = torch.zeros((b, ), dtype=torch.long)
    offs = torch.zeros((b, ), dtype=torch.long)
    greedy = torch.zeros((b, ), dtype=torch.bool)

    base = [out, rej, last, draft, dprobs, tprobs, bonus, seeds, offs, greedy]
    empty_replacements = [
        torch.empty((0, s + 1), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, s), dtype=torch.long),
        torch.empty((0, s, v), dtype=torch.float32),
        torch.empty((0, s, v), dtype=torch.float32),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.long),
        torch.empty((0, ), dtype=torch.bool),
    ]
    for idx, empty_tensor in enumerate(empty_replacements):
        args = list(base)
        args[idx] = empty_tensor
        rejection_sampling.random_rejection_sample(*args)

    rejection_sampling.greedy_rejection_sample(
        torch.empty((0, s + 1), dtype=torch.long),
        rej,
        last,
        draft,
        draft,
        bonus,
        None,
    )
    rejection_sampling.sample_recovered_tokens(
        out,
        rej,
        last,
        draft,
        None,
        torch.empty((0, s, v), dtype=torch.float32),
        seeds,
        offs,
        None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_core_kernels_empty_inputs_cuda_smoke():
    g = torch.randn(8, 128, device='cuda', dtype=torch.float16)
    empty_out = torch.empty((0, 64), device='cuda', dtype=torch.float16)
    assert activation.silu_and_mul(g, out=empty_out).shape == (0, 64)

    q = torch.empty((0, 8, 128), device='cuda', dtype=torch.float16)
    k = torch.randn(8, 4, 128, device='cuda', dtype=torch.float16)
    cos = torch.randn(8, 128, device='cuda', dtype=torch.float16)
    sin = torch.randn(8, 128, device='cuda', dtype=torch.float16)
    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, cos, sin)
    assert qe.shape == (0, 8, 128)
    assert ke.shape == (8, 4, 128)

    c = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.zeros((16, 256), device='cuda', dtype=torch.float8_e4m3fn),
        torch.empty((0, 2), device='cuda', dtype=torch.float32),
        torch.zeros((256, 64), device='cuda', dtype=torch.float8_e4m3fn),
        torch.ones((2, 1), device='cuda', dtype=torch.float32),
    )
    assert torch.equal(c, torch.zeros((16, 64), device='cuda', dtype=torch.float16))

    b, s, v = 4, 3, 32
    rejection_sampling.random_rejection_sample(
        torch.empty((b, s + 1), device='cuda', dtype=torch.long),
        torch.empty((b, ), device='cuda', dtype=torch.long),
        torch.empty((b, ), device='cuda', dtype=torch.long),
        torch.zeros((b, s), device='cuda', dtype=torch.long),
        None,
        torch.empty((0, s, v), device='cuda', dtype=torch.float32),
        torch.zeros((b, ), device='cuda', dtype=torch.long),
        torch.zeros((b, ), device='cuda', dtype=torch.long),
        torch.zeros((b, ), device='cuda', dtype=torch.long),
        None,
    )
    torch.cuda.synchronize()
