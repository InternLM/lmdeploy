# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contract tests; the FlashMLA kernel itself is deliberately mocked."""
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl


@pytest.mark.parametrize('index_width', [512, 517, 640])
@pytest.mark.parametrize('return_lse', [False, True])
@pytest.mark.parametrize('lse_trailing_dim', [False, True])
def test_sparse_forward_preserves_live_tail_and_dcp_contract(index_width, return_lse, lse_trailing_dim):
    impl = object.__new__(FlashMLASparseImpl)
    impl.scale = 0.25
    query = torch.randn(2, 40, 8)
    kv = torch.randn(1024, 1, 8)
    indices = torch.arange(index_width, dtype=torch.int32).repeat(2, 1)
    # DCP compacted rows can include an empty partition. Padding must not
    # change the effective lengths or drop the GLM live tail beyond top-k.
    counts = torch.tensor([0, index_width], dtype=torch.int32) if return_lse else None
    output = torch.randn(2, 64, 8)
    lse = torch.randn(2, 64)
    kernel_lse = lse.unsqueeze(-1) if lse_trailing_dim else lse
    impl.flash_mla_sparse_fwd = Mock(return_value=(output, None, kernel_lse))

    result = impl._flash_mla_sparse_forward(query, kv, indices, return_lse=return_lse, topk_length=counts)

    args, kwargs = impl.flash_mla_sparse_fwd.call_args
    padded_query, actual_kv, padded_indices = args
    assert actual_kv is kv
    assert padded_query.shape == (2, 64, 8)
    torch.testing.assert_close(padded_query[:, :40], query)
    assert torch.count_nonzero(padded_query[:, 40:]) == 0
    assert padded_indices.shape[-1] == (index_width + 127) // 128 * 128
    torch.testing.assert_close(padded_indices[:, :index_width], indices)
    assert torch.all(padded_indices[:, index_width:] == -1)
    assert kwargs['sm_scale'] == impl.scale
    if return_lse:
        assert kwargs['topk_length'] is counts
        torch.testing.assert_close(result[0], output[:, :40])
        torch.testing.assert_close(result[1], lse[:, :40])
    else:
        assert 'topk_length' not in kwargs
        torch.testing.assert_close(result, output[:, :40])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA sparse index mapping')
def test_sparse_prefix_replay_with_holes_and_strided_page_table():
    from lmdeploy.pytorch.kernels.cuda.sparse_mla_indices import map_sparse_prefix

    ids = torch.full((4, 258), -1, device='cuda', dtype=torch.int32)[:, ::2]
    table = torch.tensor([[7, 0, 2, 0], [3, 0, 1, 0]], device='cuda', dtype=torch.int32)[:, ::2]
    ids[0, 128], ids[2, 3] = 65, 0
    args = (ids, table, 64, 64 * 576 + 128, 576, 64, 128)
    map_sparse_prefix(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mapped, bound = map_sparse_prefix(*args)
    for last in (128, 87, 0):
        ids[0].fill_(-1)
        ids[0, last] = 65
        graph.replay()
        expected = torch.full((4, 1, 256), -1, device='cuda', dtype=torch.int32)
        expected[0, 0, last] = (2 * (64 * 576 + 128) + 576) // 64
        expected[2, 0, 3] = 3 * (64 * 576 + 128) // 64
        torch.testing.assert_close(mapped, expected)
        assert bound.tolist() == [last + 1, 0, 4, 0]


def test_sm90_prefix_bound_matches_fixed_width_sparse_attention():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 sparse FlashMLA')
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import _supports_topk_length

    flash_mla = pytest.importorskip('flash_mla')
    if not _supports_topk_length(flash_mla.flash_mla_sparse_fwd):
        pytest.skip('installed FlashMLA exposes only fixed-width sparse forward')
    impl = object.__new__(FlashMLASparseImpl)
    impl.scale = 512**-0.5
    impl.flash_mla_sparse_fwd = None
    q = torch.randn(3, 64, 512, dtype=torch.bfloat16, device='cuda')
    kv = torch.randn(257, 1, 512, dtype=q.dtype, device=q.device)
    ids = torch.full((3, 1, 384), -1, dtype=torch.int32, device=q.device)
    ids[1, 0, :128] = torch.arange(128, device=q.device)
    ids[2, 0, 256] = 256
    bounds = torch.tensor([0, 128, 257], dtype=torch.int32, device=q.device)
    actual = impl._flash_mla_sparse_forward(q, kv, ids, topk_length=bounds)
    expected = impl._flash_mla_sparse_forward(q, kv, ids)
    torch.testing.assert_close(actual, expected)
