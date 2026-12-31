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


class _RecordLaunchKernel:

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def _runner(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return _runner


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

    moe_zero_m = activation.silu_and_mul_moe_ep(
        torch.empty((2, 0, 128), dtype=torch.float16),
        torch.zeros((2, ), dtype=torch.int32),
    )
    assert moe_zero_m.shape == (2, 0, 64)

    with pytest.raises(AssertionError):
        activation.silu_and_mul_moe_ep(
            torch.ones((2, 8, 128), dtype=torch.float16),
            torch.empty((0, ), dtype=torch.int32),
        )

    with pytest.raises(AssertionError):
        activation.silu_and_mul_masked_post_quant_fwd(
            torch.ones((2, 8, 256), dtype=torch.float16),
            torch.empty((2, 8, 128), dtype=torch.float8_e4m3fn),
            torch.empty((2, 8, 1), dtype=torch.float32),
            128,
            torch.empty((0, ), dtype=torch.int32),
        )


def test_apply_rotary_pos_emb_empty_and_zero_head_inputs(monkeypatch):
    monkeypatch.setattr(apply_rotary_pos_emb, 'apply_rotary_pos_emb_qk_kernel', _FailOnLaunchKernel())

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        torch.empty((0, 8, 128), dtype=torch.float16),
        torch.empty((0, 4, 128), dtype=torch.float16),
        torch.empty((0, 128), dtype=torch.float16),
        torch.empty((0, 128), dtype=torch.float16),
    )
    assert qe.shape == (0, 8, 128)
    assert ke.shape == (0, 4, 128)

    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        torch.empty((2, 0, 128), dtype=torch.float16),
        torch.empty((2, 0, 128), dtype=torch.float16),
        torch.ones((2, 128), dtype=torch.float16),
        torch.zeros((2, 128), dtype=torch.float16),
    )
    assert qe.shape == (2, 0, 128)
    assert ke.shape == (2, 0, 128)

    q = torch.ones((4, 8, 128), dtype=torch.float16)
    k = torch.ones((4, 4, 128), dtype=torch.float16)
    cos = torch.ones((4, 128), dtype=torch.float16)
    sin = torch.zeros((4, 128), dtype=torch.float16)

    with pytest.raises(ValueError):
        apply_rotary_pos_emb.apply_rotary_pos_emb(torch.empty((0, 8, 128), dtype=torch.float16), k, cos, sin)
    with pytest.raises(ValueError):
        apply_rotary_pos_emb.apply_rotary_pos_emb(q, torch.empty((0, 4, 128), dtype=torch.float16), cos, sin)
    with pytest.raises(ValueError):
        apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, torch.empty((4, 0), dtype=torch.float16), sin)
    with pytest.raises(ValueError):
        apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, cos, torch.empty((0, 128), dtype=torch.float16))
    with pytest.raises(ValueError):
        apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, cos, sin, q_embed=torch.empty((0, 8, 128), dtype=torch.float16))

    recorder = _RecordLaunchKernel()
    monkeypatch.setattr(apply_rotary_pos_emb, 'apply_rotary_pos_emb_qk_kernel', recorder)
    q_only = torch.ones((2, 1, 128), dtype=torch.float16)
    k_zero_heads = torch.empty((2, 0, 128), dtype=torch.float16)
    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        q_only,
        k_zero_heads,
        torch.ones((2, 128), dtype=torch.float16),
        torch.zeros((2, 128), dtype=torch.float16),
    )
    assert qe.shape == (2, 1, 128)
    assert ke.shape == (2, 0, 128)
    assert len(recorder.calls) == 1
    assert recorder.calls[0][0][0] == 1
    assert recorder.calls[0][2]['BLOCK_QH'] == 1

    recorder.calls.clear()
    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(
        k_zero_heads,
        q_only,
        torch.ones((2, 128), dtype=torch.float16),
        torch.zeros((2, 128), dtype=torch.float16),
    )
    assert qe.shape == (2, 0, 128)
    assert ke.shape == (2, 1, 128)
    assert len(recorder.calls) == 1
    assert recorder.calls[0][0][0] == 1
    assert recorder.calls[0][2]['BLOCK_QH'] == 0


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


def test_rejection_sampling_empty_and_zero_draft_width_inputs(monkeypatch):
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

    # Zero draft width ([B, 0]) still writes bonus-only outputs for all B requests.
    bonus_ids = torch.tensor([7, 9], dtype=torch.long)
    out_g = torch.full((2, 1), -99, dtype=torch.long)
    rej_g = torch.full((2, ), -99, dtype=torch.long)
    last_g = torch.full((2, ), -99, dtype=torch.long)
    rejection_sampling.greedy_rejection_sample(
        out_g,
        rej_g,
        last_g,
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((2, 0), dtype=torch.long),
        bonus_ids,
        None,
    )
    assert torch.equal(out_g, torch.tensor([[7], [9]], dtype=torch.long))
    assert torch.equal(rej_g, torch.tensor([0, 0], dtype=torch.long))
    assert torch.equal(last_g, torch.tensor([7, 9], dtype=torch.long))

    out_r = torch.full((2, 1), -99, dtype=torch.long)
    rej_r = torch.full((2, ), -99, dtype=torch.long)
    last_r = torch.full((2, ), -99, dtype=torch.long)
    rejection_sampling.random_rejection_sample(
        out_r,
        rej_r,
        last_r,
        torch.empty((2, 0), dtype=torch.long),
        None,
        torch.empty((2, 0, v), dtype=torch.float32),
        bonus_ids,
        torch.zeros((2, ), dtype=torch.long),
        torch.zeros((2, ), dtype=torch.long),
        None,
    )
    assert torch.equal(out_r, torch.tensor([[7], [9]], dtype=torch.long))
    assert torch.equal(rej_r, torch.tensor([0, 0], dtype=torch.long))
    assert torch.equal(last_r, torch.tensor([7, 9], dtype=torch.long))

    # Mixed greedy + random batch with zero draft width.
    out_m = torch.full((2, 1), -99, dtype=torch.long)
    rej_m = torch.full((2, ), -99, dtype=torch.long)
    last_m = torch.full((2, ), -99, dtype=torch.long)
    mixed_mask = torch.tensor([True, False])
    rejection_sampling.greedy_rejection_sample(
        out_m,
        rej_m,
        last_m,
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((2, 0), dtype=torch.long),
        bonus_ids,
        mixed_mask,
    )
    assert out_m[0, 0].item() == 7 and out_m[1, 0].item() == -99
    rejection_sampling.random_rejection_sample(
        out_m,
        rej_m,
        last_m,
        torch.empty((2, 0), dtype=torch.long),
        None,
        torch.empty((2, 0, v), dtype=torch.float32),
        bonus_ids,
        torch.zeros((2, ), dtype=torch.long),
        torch.zeros((2, ), dtype=torch.long),
        mixed_mask,
    )
    assert torch.equal(out_m, torch.tensor([[7], [9]], dtype=torch.long))
    assert torch.equal(rej_m, torch.tensor([0, 0], dtype=torch.long))
    assert torch.equal(last_m, torch.tensor([7, 9], dtype=torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_core_kernels_empty_inputs_cuda_smoke():
    g = torch.randn(8, 128, device='cuda', dtype=torch.float16)
    empty_out = torch.empty((0, 64), device='cuda', dtype=torch.float16)
    assert activation.silu_and_mul(g, out=empty_out).shape == (0, 64)

    q = torch.ones((2, 1, 128), device='cuda', dtype=torch.float16)
    k = torch.empty((2, 0, 128), device='cuda', dtype=torch.float16)
    cos = torch.ones((2, 128), device='cuda', dtype=torch.float16)
    sin = torch.zeros((2, 128), device='cuda', dtype=torch.float16)
    qe, ke = apply_rotary_pos_emb.apply_rotary_pos_emb(q, k, cos, sin)
    assert torch.equal(qe, q)
    assert ke.shape == (2, 0, 128)

    c = blocked_gemm_fp8.blocked_gemm_fp8(
        torch.zeros((16, 256), device='cuda', dtype=torch.float8_e4m3fn),
        torch.empty((0, 2), device='cuda', dtype=torch.float32),
        torch.zeros((256, 64), device='cuda', dtype=torch.float8_e4m3fn),
        torch.ones((2, 1), device='cuda', dtype=torch.float32),
    )
    assert torch.equal(c, torch.zeros((16, 64), device='cuda', dtype=torch.float16))

    bonus_ids = torch.tensor([7, 9], device='cuda', dtype=torch.long)
    out_r = torch.full((2, 1), -1, device='cuda', dtype=torch.long)
    rej_r = torch.full((2, ), -1, device='cuda', dtype=torch.long)
    last_r = torch.full((2, ), -1, device='cuda', dtype=torch.long)
    rejection_sampling.random_rejection_sample(
        out_r,
        rej_r,
        last_r,
        torch.empty((2, 0), device='cuda', dtype=torch.long),
        None,
        torch.empty((2, 0, 32), device='cuda', dtype=torch.float32),
        bonus_ids,
        torch.zeros((2, ), device='cuda', dtype=torch.long),
        torch.zeros((2, ), device='cuda', dtype=torch.long),
        None,
    )
    assert torch.equal(out_r.cpu(), torch.tensor([[7], [9]], dtype=torch.long))
    assert torch.equal(rej_r.cpu(), torch.tensor([0, 0], dtype=torch.long))
    assert torch.equal(last_r.cpu(), torch.tensor([7, 9], dtype=torch.long))
    torch.cuda.synchronize()
