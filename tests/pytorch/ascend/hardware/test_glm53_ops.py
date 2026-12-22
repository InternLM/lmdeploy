# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GLM-5.3 inference kernels against the unfused reference paths."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch import envs

torch_npu = pytest.importorskip('torch_npu')


@pytest.mark.parametrize('n', [1, 4, 33])
def test_glm_mhc(n, monkeypatch):
    from lmdeploy.pytorch.backends.ascend.hc_prepost import AscendHCPrePostImpl

    torch.manual_seed(42)
    op = AscendHCPrePostImpl(4, 20, 1e-6)
    x = torch.randn(1, n, 4, 4096, device='npu', dtype=torch.bfloat16)
    mixes = torch.randn(1, n, 24, device='npu')
    scale = torch.tensor([0.7, 0.3, 0.13], device='npu')
    base = torch.randn(24, device='npu')
    monkeypatch.setattr(envs, 'ascend_fused_mhc', False)
    expected = op.pre(x, mixes, scale, base, x.dtype)
    monkeypatch.setattr(envs, 'ascend_fused_mhc', True)
    actual = op.pre(x, mixes, scale, base, x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('width', [2, 4])
def test_glm_kda_window(width, monkeypatch):
    pytest.importorskip('fla_npu.ops.ascendc')
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl, _flat_state
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

    torch.manual_seed(43)
    impl = AscendKdaImpl()
    # Compare the recurrent paths on identical inputs after convolution.
    impl.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x)
    ids = torch.tensor([2, 1], device='npu')
    history = torch.tensor([3, 6], device='npu', dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=True, cache_seqlens=history,
                           state_ids=ids, cu_seqlens=torch.arange(3, device='npu', dtype=torch.int32) * width)
    initial = torch.randn(3, 2, width, 8, 128, 128, device='npu')
    flat, stride = _flat_state(initial[:, 1])
    rows = ids * stride + history.remainder(width)
    dense = initial.new_empty((2, 8, 128, 128))
    copy_state_rows(flat, dense, src_ids=rows)
    torch.testing.assert_close(dense, flat[rows], atol=0, rtol=0)
    scratch = torch.zeros_like(flat)
    copy_state_rows(dense, scratch, dst_ids=rows)
    torch.testing.assert_close(scratch[rows], dense, atol=0, rtol=0)

    def inputs(channels):
        return torch.randn(1, 2 * width, channels, device='npu', dtype=torch.bfloat16)

    args = (inputs(3 * 1024), inputs(1024), inputs(8), None, None, torch.zeros(8, device='npu'),
            torch.zeros(1024, device='npu'), None)

    def run(enabled):
        monkeypatch.setattr(envs, 'ascend_kda_window', enabled)
        pool = initial.clone()
        out = impl.forward(*args, pool[:, 1], meta, 8, 128, -5.0)
        return out, pool

    expected = run(False)
    actual = run(True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('width', [1, 2, 4])
def test_glm_kpool_decode_updates(width, monkeypatch):
    from lmdeploy.pytorch.backends.ascend.kpool import update_cache
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import update_pools

    torch.manual_seed(45)
    ids = torch.tensor([2, 1], device='npu')
    history = torch.tensor([63, 66], device='npu', dtype=torch.int32)
    table = torch.tensor([[2, 3], [1, 4]], device='npu', dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=True, kv_seqlens=history + width, block_offsets=table,
                           q_seqlens=torch.full_like(history, width))

    def rand(*shape):
        return torch.randn(*shape, device='npu', dtype=torch.bfloat16)

    key, score = rand(2 * width, 128), rand(2 * width, 128)
    ape = rand(4, 128)
    cache = rand(5, 16, 1, 128)
    expected = cache.clone()
    indexer = SimpleNamespace(index_kpool=4, index_kpool_compress_ape=ape, get_block_cache=lambda: expected)
    shape = (3, 2, width, 4, 128) if width > 1 else (3, 2, 4, 128)
    tails = (rand(*shape), rand(*shape))
    reference = tuple(t.clone() for t in tails)
    monkeypatch.setattr(envs, 'ascend_kpool_update', False)
    update_cache(indexer, (key, score), tuple(t[:, 1] for t in reference), ids, meta)
    assert update_pools(key, score, tails[0][:, 1], tails[1][:, 1], ids, history, cache, table, ape, width)
    torch.testing.assert_close(cache, expected)
    torch.testing.assert_close(tails, reference, rtol=0, atol=0)


def test_glm_kpool_expand():
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import expand_indices
    from lmdeploy.pytorch.nn.kpool import kpool_expand_selected_groups

    lengths = torch.tensor([0, 1, 4, 7, 2047, 2048, 2051, 2052, 2055, 8193])
    ranks = torch.arange(512).expand(lengths.numel(), -1)
    picked = ranks.flip(1).contiguous() + 1
    selected = torch.where(lengths[:, None] // 4 > 512, picked, ranks)
    expected = kpool_expand_selected_groups(selected, lengths // 4, 4, 2048, seq_lens=lengths)
    actual = expand_indices(picked.npu(), lengths.npu(), 2048, 4)
    torch.testing.assert_close(actual.cpu(), expected)
    dense = expand_indices(None, lengths[:7].npu(), 2048, 4)
    torch.testing.assert_close(dense.cpu(), expected[:7])


@pytest.mark.parametrize('drafts', [0, 3])
def test_glm_kda_packed_prefill_conv(monkeypatch, drafts):
    from lmdeploy.pytorch.backends.ascend.causal_conv1d import AscendCausalConv1dImpl

    torch.manual_seed(17)
    channels = 3 * 128
    x = torch.randn(1, 21, channels, device='npu', dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, 4, device='npu')
    # One- and two-token continuations need the previous state for the write as well.
    state = torch.randn(5, 2, 4 + drafts, channels, device='npu', dtype=x.dtype)
    cu = torch.tensor([0, 1, 3, 6, 21], device='npu', dtype=torch.int32)
    history = torch.tensor([6, 13, 0, 8], device='npu')
    offsets = None
    if drafts:
        end = history + cu[1:] - cu[:-1]
        slots = torch.arange(-4, 0, device='npu')
        offsets = ((history[:, None] + slots[1:]) % 7, (end[:, None] + slots) % 7)
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=False, cu_seqlens=cu,
                           conv_state_indices=torch.tensor([3, 2, 4, 1], device='npu', dtype=torch.int32),
                           has_initial_state=history > 0, spec_conv_offsets=offsets)
    conv = AscendCausalConv1dImpl(use_kda=True)

    def run(enabled):
        monkeypatch.setattr(envs, 'ascend_kda_prefill_conv', enabled)
        pool = state.clone()
        return conv.forward(x, weight, None, pool[:, 1], meta, 'silu'), pool

    expected, states = run(False)
    actual, updated = run(True)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(updated, states, rtol=0, atol=0)


@pytest.mark.parametrize('rows', [257, 1024])
def test_glm_kda_tiled_norm(monkeypatch, rows):
    from lmdeploy.pytorch.kernels.ascend.triton_ops.rms_norm_gated import rmsnorm_fn

    torch.manual_seed(19)
    x, gate = torch.randn(rows, 256, device='npu', dtype=torch.bfloat16).chunk(2, dim=1)
    weight = torch.randn(128, device='npu', dtype=torch.bfloat16)
    monkeypatch.setattr(envs, 'ascend_kda_tiled_norm', False)
    reference = rmsnorm_fn(x, weight, None, z=gate, activation='sigmoid')
    monkeypatch.setattr(envs, 'ascend_kda_tiled_norm', True)
    tiled = rmsnorm_fn(x, weight, None, z=gate, activation='sigmoid')
    torch.testing.assert_close(tiled, reference, rtol=1e-2, atol=1e-3)


def test_glm_pool_key_indexer(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import _get_indexer, build_pool_key_metadata, select_pool_keys
    from lmdeploy.pytorch.kernels.ascend.utils import SocVersion

    if not SocVersion.is_A3() or _get_indexer() is None:
        pytest.skip('Requires A3 and CANN PoolKeyIndexer')
    monkeypatch.setattr(envs, 'ascend_kpool_indexer', True)
    table = torch.arange(1, 34, dtype=torch.int32, device='npu').expand(2, -1).contiguous()
    meta = SimpleNamespace(block_size=64, is_decoding=True, is_multi_token_decoding=True,
                           kv_seqlens=torch.tensor([2063, 0], device='npu'), block_offsets=table)
    selection = build_pool_key_metadata(meta, 8, 4, 2048)
    assert selection is not None
    cache = torch.full((34, 16, 1, 128), -1., device='npu', dtype=torch.bfloat16)
    cache[1:33] = 1
    query = torch.ones((8, 32, 128), device='npu', dtype=torch.bfloat16)
    gates = torch.ones((8, 32), device='npu', dtype=torch.bfloat16)
    actual = select_pool_keys(query, gates, cache, selection, 2048, 4, 128**-0.5).cpu()
    # The first 512 pools win regardless of tie ordering. The incomplete
    # pool may contribute only tokens visible at this position.
    history = torch.arange(2048, dtype=torch.int32).expand(4, -1)
    torch.testing.assert_close(actual[:4, :2048].sort(dim=-1).values, history)
    for row in range(4):
        assert actual[row, 2048:].tolist() == list(range(2060, 2060 + row)) + [-1] * (3 - row)
    assert (actual[4:] == -1).all()
