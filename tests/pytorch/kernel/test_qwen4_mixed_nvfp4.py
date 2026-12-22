# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import qwen4_mixed_nvfp4 as reader


@pytest.mark.parametrize('rows,tile,expected', [
    (496, 62, (496, 2, 2)),
    (460, 36, (460, 3, 4)),
    (460, 31, (434, 4, 4)),  # Exclude the tail that would exceed the scratch cap.
    (265, 33, (264, 4, 4)),  # Exclude the single query's 33-split merge.
    (400, 67, None),  # The original one-split path can already join full tiles.
    (56, 31, None),  # There is only one full tile.
])
def test_mixed_split_plan_preserves_tile_and_tail(rows, tile, expected):
    assert reader._mixed_split_plan(rows, tile, 2051, 132) == expected


def test_unsupported_reader_shape_skips_compilation(monkeypatch):
    def fail(device):
        pytest.fail('An unsupported reader reached the compiler')

    monkeypatch.setattr(reader, '_prepare_mixed_reader', fail)
    q = torch.empty((10, 16, 256), dtype=torch.bfloat16)
    cache = torch.empty((1, 32, 2, 144), dtype=torch.uint8)
    indices = torch.empty((10, 2052), dtype=torch.int32)
    table = torch.empty((1, 1), dtype=torch.int32)
    requests = torch.zeros((10,), dtype=torch.int32)
    out = torch.empty_like(q)
    assert reader.read_qwen4_nvfp4_window(q, cache, cache, indices, table, requests, q, out, 31) == 0


@pytest.mark.parametrize('invalid', ['device', 'dtype', 'out_alias', 'out_stride', 'cache_stride',
                                     'index_stride', 'table_stride', 'gate_shape', 'empty_table'])
def test_mixed_reader_rejects_unsupported_layout(invalid):
    q = torch.empty((6, 16, 256), dtype=torch.bfloat16)
    cache = torch.empty((2, 64, 2, 144), dtype=torch.uint8)
    data = dict(q=q, k_cache=cache, v_cache=cache.clone(), indices=torch.empty((6, 7), dtype=torch.int32),
                table=torch.empty((3, 5), dtype=torch.int32), request=torch.zeros(6, dtype=torch.int32),
                gate=torch.empty_like(q), out=torch.empty_like(q))
    assert reader._reader_layout_supported(**data)
    if invalid == 'device':
        data['gate'] = torch.empty_like(q, device='meta')
    elif invalid == 'dtype':
        data['v_cache'] = torch.empty_like(cache, dtype=torch.int8)
    elif invalid == 'out_alias':
        data['out'] = q
    elif invalid == 'out_stride':
        data['out'] = q.new_empty((1, 16, 256)).expand_as(q)
    elif invalid == 'cache_stride':
        data['v_cache'] = cache[:1].expand_as(cache)
    elif invalid == 'index_stride':
        data['indices'] = data['indices'][:1].expand_as(data['indices'])
    elif invalid == 'table_stride':
        data['table'] = data['table'][:1].expand_as(data['table'])
    elif invalid == 'gate_shape':
        data['gate'] = q[:1].clone()
    elif invalid == 'empty_table':
        data['table'] = data['table'][:, :0]
    assert not reader._reader_layout_supported(**data)


def test_incompatible_flashinfer_header_is_not_compiled():
    assert reader._reader_source(b'unsupported QSA header') is None
