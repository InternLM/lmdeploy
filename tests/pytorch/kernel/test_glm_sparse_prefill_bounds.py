# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize('has_abi,annotated,dcp', [(True, True, 1), (False, True, 1), (True, False, 1),
                                                    (True, True, 2)])
def test_only_forward_row_bound_to_supported_sparse_kernel(has_abi, annotated, dcp):
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl
    impl = object.__new__(FlashMLASparseImpl)
    impl.dcp_world_size = dcp
    impl.flash_mla_sparse_fwd = (lambda topk_length=None: None) if has_abi else (lambda: None)
    mapped = torch.empty(2, 1, 128, dtype=torch.int32)
    impl.index_mapper = Mock()
    impl.index_mapper.map_flat_prefill.return_value = mapped
    impl._flash_mla_sparse_forward = Mock()
    query = torch.empty(2, 16, 512)
    kv = torch.empty(7, 1, 512)
    bounds = torch.tensor([3, 7, 0], dtype=torch.int32)
    meta = SimpleNamespace(q_seqlens=None, cu_seqlens_k=None)
    if annotated:
        meta.sparse_valid_lengths = bounds
    impl._prefill_sparse(query, kv, torch.empty(2, 10, dtype=torch.int32), meta)
    args, kw = impl._flash_mla_sparse_forward.call_args
    assert args[0] is query and args[1] is kv and args[2] is mapped
    if has_abi and annotated and dcp == 1:
        assert torch.equal(kw['topk_length'], bounds[:2])
    else:
        assert 'topk_length' not in kw


def test_ordered_causal_tail_is_bit_exact_and_wrong_cut_is_observable():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 sparse FlashMLA')
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl, _supports_topk_length
    flash_mla = pytest.importorskip('flash_mla')
    if not _supports_topk_length(flash_mla.flash_mla_sparse_fwd):
        pytest.skip('legacy fixed-width ABI')
    impl = object.__new__(FlashMLASparseImpl)
    impl.flash_mla_sparse_fwd = flash_mla.flash_mla_sparse_fwd
    impl.scale = 512**-.5
    torch.manual_seed(23)
    lengths = torch.tensor([1, 3, 127, 128, 129, 2047, 2048], dtype=torch.int32, device='cuda')
    q = torch.randn(len(lengths), 16, 512, dtype=torch.bfloat16, device='cuda')
    kv = torch.randn(2048, 1, 512, dtype=q.dtype, device=q.device)
    cols = torch.arange(2051, dtype=lengths.dtype, device=q.device)
    ids = torch.where(cols < lengths[:, None], cols, -1)[:, None]
    old = impl._flash_mla_sparse_forward(q, kv, ids)
    new = impl._flash_mla_sparse_forward(q, kv, ids, topk_length=lengths)
    wrong = impl._flash_mla_sparse_forward(q, kv, ids, topk_length=lengths.clamp(max=1))
    assert torch.equal(new.view(torch.int16), old.view(torch.int16))
    assert not torch.equal(wrong[-1].view(torch.int16), old[-1].view(torch.int16))
