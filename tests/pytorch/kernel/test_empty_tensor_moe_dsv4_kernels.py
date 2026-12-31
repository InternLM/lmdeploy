# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import ds_index, v4_sparse_indices
from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_prepost
from lmdeploy.pytorch.kernels.cuda.moe import route_mask


class _FailOnLaunchKernel:

    def __getitem__(self, grid):
        raise AssertionError(f'Unexpected kernel launch with grid={grid}')


def test_mask_invalid_routes_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(route_mask, '_mask_invalid_routes_kernel', _FailOnLaunchKernel())

    routes = torch.arange(32, dtype=torch.int64).view(4, 8)
    expected = routes.clone()
    route_mask.mask_invalid_routes(routes, torch.empty((0, ), dtype=torch.int32))
    assert torch.equal(routes, expected)

    empty_routes = torch.empty((0, 8), dtype=torch.int64)
    route_mask.mask_invalid_routes(empty_routes, torch.tensor(0, dtype=torch.int32))
    assert empty_routes.shape == (0, 8)


def test_hc_prepost_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(hc_prepost, '_hc_pre_reduce_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(hc_prepost, '_hc_pre_reduce_norm_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(hc_prepost, '_hc_post_expand_kernel', _FailOnLaunchKernel())

    x = torch.ones((2, 3, 4, 16), dtype=torch.float32)
    out = hc_prepost.hc_pre_reduce(
        x,
        torch.empty((0, 3, 4), dtype=torch.float32),
        hc_mult=4,
        out_dtype=torch.float16,
    )
    assert out.shape == (2, 3, 16)
    assert out.dtype == torch.float16
    assert torch.equal(out, torch.zeros((2, 3, 16), dtype=torch.float16))

    norm_out = hc_prepost.hc_pre_reduce_norm(
        x,
        torch.empty((0, 3, 4), dtype=torch.float32),
        hc_mult=4,
        weight=torch.ones((16, ), dtype=torch.float32),
        eps=1e-6,
        out_dtype=torch.float16,
    )
    assert torch.equal(norm_out, torch.zeros((2, 3, 16), dtype=torch.float16))

    out_fp32 = torch.ones((2, 3, 4, 16), dtype=torch.float32)
    exp_out = hc_prepost.hc_post_expand(
        torch.ones((2, 3, 16), dtype=torch.float16),
        torch.empty((0, 3, 4, 16), dtype=torch.float16),
        torch.ones((2, 3, 4), dtype=torch.float32),
        torch.ones((2, 3, 4, 4), dtype=torch.float32),
        hc_mult=4,
        out_fp32=out_fp32,
    )
    assert torch.equal(exp_out, torch.zeros((2, 3, 4, 16), dtype=torch.float16))
    assert torch.equal(out_fp32, torch.zeros((2, 3, 4, 16), dtype=torch.float32))


def test_fp8_index_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(ds_index, '_fp8_index_kernel', _FailOnLaunchKernel())

    q = torch.zeros((8, 64, 128), dtype=torch.float8_e4m3fn)
    qs = torch.ones((8, 64), dtype=torch.float32)
    kc = torch.zeros((4, 64, 128), dtype=torch.float8_e4m3fn)
    ksc = torch.ones((4, 64), dtype=torch.float32)
    cu_q = torch.tensor([0, 4, 8], dtype=torch.int32)
    ks = torch.tensor([64, 64], dtype=torch.int32)
    boff = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)

    base = [q, qs, kc, ksc, cu_q, ks, boff]
    empty_variants = [
        torch.empty((0, 64, 128), dtype=torch.float8_e4m3fn),
        torch.empty((0, 64), dtype=torch.float32),
        torch.empty((0, 64, 128), dtype=torch.float8_e4m3fn),
        torch.empty((0, 64), dtype=torch.float32),
        torch.empty((0, ), dtype=torch.int32),
        torch.empty((0, ), dtype=torch.int32),
        torch.empty((0, 2), dtype=torch.int32),
    ]
    for idx, empty_t in enumerate(empty_variants):
        args = list(base)
        args[idx] = empty_t
        scores, row_k = ds_index.fp8_index(*args, return_row_k_seqlens=True)
        assert scores.dtype == torch.float32
        assert row_k.dtype == torch.int32


def test_v4_sparse_indices_empty_inputs_skip_launch(monkeypatch):
    monkeypatch.setattr(v4_sparse_indices, '_build_decode_window_sparse_indices_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(v4_sparse_indices, '_build_decode_compressed_sparse_indices_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(
        v4_sparse_indices, '_build_decode_prefix_compressed_sparse_indices_kernel', _FailOnLaunchKernel())
    monkeypatch.setattr(v4_sparse_indices, '_build_prefill_sparse_indices_kernel', _FailOnLaunchKernel())

    start_pos = torch.tensor([0, 5], dtype=torch.int64)
    total_lens = torch.tensor([3, 7], dtype=torch.int64)
    token_seq = torch.zeros((5, ), dtype=torch.int64)
    token_pos = torch.arange(5, dtype=torch.int64)
    cu_k = torch.tensor([0, 3, 10], dtype=torch.int32)
    uncomp = torch.tensor([3, 7], dtype=torch.int64)

    base = [start_pos, total_lens, token_seq, token_pos, cu_k, uncomp]
    for idx in range(len(base)):
        args = list(base)
        args[idx] = torch.empty((0, ), dtype=base[idx].dtype)
        out, topk_len = v4_sparse_indices.build_prefill_sparse_indices(*args, window_size=5, block=4)
        expected_rows = 0 if idx == 2 else 5
        assert out.shape == (expected_rows, 1, 8)
        assert topk_len.shape == (expected_rows, )
        if expected_rows > 0:
            assert (out == -1).all()
            assert (topk_len == 0).all()

    out, topk_len = v4_sparse_indices.build_prefill_sparse_indices(
        *base,
        window_size=5,
        compress_ratio=4,
        compress_topk=torch.empty((0, 3), dtype=torch.int32),
        block=4,
    )
    assert out.shape == (5, 1, 8)
    assert (out == -1).all()
    assert (topk_len == 0).all()

    dec_out = v4_sparse_indices.build_decode_compressed_sparse_indices(
        torch.zeros((2, 1, 5), dtype=torch.int32),
        torch.empty((0, 3), dtype=torch.int64),
        block_size=16,
        compress_ratio=4,
        block=4,
    )
    assert dec_out.shape == (2, 1, 8)
    assert (dec_out == -1).all()

    pref_out = v4_sparse_indices.build_decode_prefix_compressed_sparse_indices(
        torch.tensor([3, 5], dtype=torch.int32),
        torch.empty((0, 3), dtype=torch.int64),
        block_size=16,
        compress_ratio=4,
        max_topk=6,
        block=4,
    )
    assert pref_out.shape == (2, 1, 8)
    assert (pref_out == -1).all()

    launches = []

    class _RecordPrefillKernel:

        def __getitem__(self, grid):
            def _runner(*args, **kwargs):
                launches.append((grid, args, kwargs))

            return _runner

    monkeypatch.setattr(v4_sparse_indices, '_build_prefill_sparse_indices_kernel', _RecordPrefillKernel())
    t0_seq = torch.zeros((3, ), dtype=torch.int64)
    out, topk_len = v4_sparse_indices.build_prefill_sparse_indices(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int64),
        t0_seq,
        torch.arange(3, dtype=torch.int64),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int64),
        window_size=4,
        compress_ratio=4,
        compress_topk=torch.empty((3, 0), dtype=torch.int32),
        block=4,
    )
    assert out.shape == (3, 1, 4)
    assert topk_len.shape == (3, )
    assert len(launches) == 1
    assert launches[0][0] == (3, 1)
    assert launches[0][1][6] is t0_seq
    assert launches[0][2]['HAS_COMPRESS'] is True
    assert launches[0][2]['HAS_COMPRESS_TOPK'] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_moe_dsv4_index_empty_inputs_cuda_smoke():
    routes = torch.zeros((8, 4), device='cuda', dtype=torch.int64)
    route_mask.mask_invalid_routes(routes, torch.empty((0, ), device='cuda', dtype=torch.int32))

    hc_out = hc_prepost.hc_pre_reduce(
        torch.randn(8, 4, 64, device='cuda', dtype=torch.float32),
        torch.empty((0, 4), device='cuda', dtype=torch.float32),
        hc_mult=4,
    )
    assert torch.equal(hc_out, torch.zeros((8, 64), device='cuda', dtype=torch.float32))

    idx_out = ds_index.fp8_index(
        torch.zeros((8, 64, 128), device='cuda', dtype=torch.float8_e4m3fn),
        torch.empty((0, 64), device='cuda', dtype=torch.float32),
        torch.zeros((2, 64, 128), device='cuda', dtype=torch.float8_e4m3fn),
        torch.ones((2, 64), device='cuda', dtype=torch.float32),
        torch.tensor([0, 4, 8], device='cuda', dtype=torch.int32),
        torch.tensor([64, 64], device='cuda', dtype=torch.int32),
        torch.tensor([[0], [1]], device='cuda', dtype=torch.int32),
    )
    assert idx_out.shape == (8, 128)

    sp_out, sp_len = v4_sparse_indices.build_prefill_sparse_indices(
        torch.empty((0, ), device='cuda', dtype=torch.int64),
        torch.tensor([3, 7], device='cuda', dtype=torch.int64),
        torch.zeros((8, ), device='cuda', dtype=torch.int64),
        torch.arange(8, device='cuda', dtype=torch.int64),
        torch.tensor([0, 3, 10], device='cuda', dtype=torch.int32),
        torch.tensor([3, 7], device='cuda', dtype=torch.int64),
        window_size=5,
        block=4,
    )
    assert sp_out.shape == (8, 1, 8)
    assert (sp_out == -1).all()
    assert (sp_len == 0).all()

    win_out, win_len = v4_sparse_indices.build_prefill_sparse_indices(
        torch.tensor([0], device='cuda', dtype=torch.int64),
        torch.tensor([3], device='cuda', dtype=torch.int64),
        torch.zeros((3, ), device='cuda', dtype=torch.int64),
        torch.arange(3, device='cuda', dtype=torch.int64),
        torch.tensor([0, 3], device='cuda', dtype=torch.int32),
        torch.tensor([3], device='cuda', dtype=torch.int64),
        window_size=4,
        compress_ratio=4,
        compress_topk=torch.empty((3, 0), device='cuda', dtype=torch.int32),
        block=4,
    )
    assert win_out.shape == (3, 1, 4)
    assert win_out[-1, 0].cpu().tolist() == [0, 1, 2, -1]
    assert win_len.cpu().tolist() == [4, 4, 4]
    torch.cuda.synchronize()
