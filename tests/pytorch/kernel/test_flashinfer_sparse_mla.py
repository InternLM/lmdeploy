# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda.attention import flashinfer_sparse, sparse_mla


def test_fa3_workspace_size():
    from lmdeploy.pytorch.kernels.cuda.flashinfer_sparse_mla import _fa3_workspace_bytes

    assert _fa3_workspace_bytes(132) == 17 * 1024 * 1024
    for sms in (1, 64, 114, 131, 132, 144):
        size = _fa3_workspace_bytes(sms)
        for cluster in (1, 2):
            rows = 2 * (sms // cluster) * cluster * 64
            assert size >= rows * (512 * 2 + 4)


def test_select_flashinfer(monkeypatch):
    backend = Mock()
    monkeypatch.setattr(envs, 'sparse_mla_backend', 'flashinfer')
    monkeypatch.setattr(flashinfer_sparse, 'FlashInferSparseMLAImpl', backend)
    assert sparse_mla.build_sparse_decode_impl(mla_index_topk=2048) is backend.return_value
    backend.assert_called_once_with(mla_index_topk=2048)


@pytest.mark.parametrize('dim', [512, 576])
@torch.inference_mode()
def test_flashinfer_sparse_replay_updates_counts(dim):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('FlashInfer FA3 requires SM90')
    fi = pytest.importorskip('flashinfer')
    if fi.__version__.split('+')[0] != '0.7.4':
        pytest.skip('requires the FlashInfer 0.7.4 FA3 plan')
    impl = object.__new__(flashinfer_sparse.FlashInferSparseMLAImpl)
    impl.scale = dim**-0.5
    impl.dcp_world_size = 1
    impl.bind_step_meta_group(0)
    device = 'cuda'
    rows, heads, width, page_size = 4, 16, 128, 64
    query = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device=device)
    kv = torch.randn(4, page_size + 4, 1, dim, dtype=torch.bfloat16, device=device)[:, :page_size]
    indices = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    table = torch.tensor([[2, 0], [1, 3]], device=device, dtype=torch.int32)
    meta = SimpleNamespace(kernel_metadata=(flashinfer_sparse.FlashInferSparseMetadata(graph_owned=True),),
                           block_offsets=table)
    impl._decoding_sparse_bf16(query, kv, indices, meta)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = impl._decoding_sparse_bf16(query, kv, indices, meta)
    for count in (64, 4, 63):
        indices.fill_(-1)
        ids = torch.arange(2 * count, device=device, dtype=torch.int32)[::2]
        indices[1:, 1:2 * count:2] = ids
        graph.replay()
        torch.testing.assert_close(result[0], torch.zeros_like(result[0]))
        for row in range(1, rows):
            keys = kv[table[row // 2, ids // page_size].long(), ids % page_size, 0].float()
            expected = ((query[row].float() @ keys.T * impl.scale).softmax(-1) @ keys[:, :512]).bfloat16()
            torch.testing.assert_close(result[row], expected, rtol=0.016, atol=0.016)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA sparse slot packing')
def test_pack_sparse_slots_reuses_kernel_across_page_table_widths():
    from lmdeploy.pytorch.kernels.cuda.flashinfer_sparse_mla import _pack_sparse_slots

    # Four verification queries share each request's page table (MTP3).
    query_width, page_size, block_rows = 4, 64, 65
    tokens = [3, -1, 16 * page_size + 1, 32 * page_size + 2, 48 * page_size + 3]
    ids = torch.tensor(tokens, dtype=torch.int32, device='cuda').repeat(2 * query_width, 1)
    ids[0].fill_(-1)
    slots = torch.empty_like(ids)
    counts = ids.new_empty(ids.size(0))

    def run(pages):
        table = torch.arange(2 * pages, dtype=torch.int32, device='cuda').view(2, pages)
        _pack_sparse_slots[(ids.size(0),)](ids, table, slots, counts, ids.size(1), query_width,
                                           *ids.stride(), *table.stride(), pages, page_size, block_rows, 8,
                                           num_warps=8)
        live = [token for token in tokens if 0 <= token < pages * page_size]
        assert counts.tolist() == [0] + [len(live)] * (ids.size(0) - 1)
        for row in range(1, ids.size(0)):
            first_block = (row // query_width) * pages
            expected = [(first_block + token // page_size) * block_rows + token % page_size for token in live]
            assert slots[row, :len(live)].tolist() == expected

    # Warm both Triton scalar alignment classes, then grow and shrink the table.
    run(16)
    run(17)
    cache = _pack_sparse_slots.device_caches[torch.cuda.current_device()][0]
    warmed_variants = len(cache)
    for pages in (32, 33, 48, 49, 64, 65, 17):
        run(pages)
    assert len(cache) == warmed_variants


@torch.inference_mode()
def test_eager_plans_reuse_recurring_shapes_and_isolate_streams(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('FlashInfer FA3 requires SM90')
    from lmdeploy.pytorch.kernels.cuda import flashinfer_sparse_mla

    # Count plan construction independently of FA3 compilation. The actual
    # backend entry receives fresh eager metadata on every simulated step.
    factory = Mock()
    factory.side_effect = lambda *args: Mock()
    monkeypatch.setattr(flashinfer_sparse_mla, 'FlashInferSparsePlan', factory)
    impl = object.__new__(flashinfer_sparse.FlashInferSparseMLAImpl)
    impl.scale = 512**-0.5
    impl.dcp_world_size = 1
    impl.bind_step_meta_group(0)
    q = torch.empty(32, 64, 512, device='cuda', dtype=torch.bfloat16)
    kv = q.view(32, 64, 1, 512)
    ids = torch.zeros(32, 2051, device='cuda', dtype=torch.int32)
    table = ids[:, :1]

    def step(rows, metadata=None):
        if metadata is None:
            metadata = flashinfer_sparse.FlashInferSparseMetadata()
        meta = SimpleNamespace(kernel_metadata=(metadata,), block_offsets=table[:rows])
        return impl._decoding_sparse_bf16(q[:rows], kv, ids[:rows], meta)

    first, second = step(16), step(32)
    for _ in range(15):
        assert step(16) is first
        assert step(32) is second
    assert factory.call_count == 2

    # The graph-owned plan must survive eager eviction and keep its own buffers.
    graph = flashinfer_sparse.FlashInferSparseMetadata(graph_owned=True)
    captured = step(16, graph)
    assert captured is not first
    shared_step = flashinfer_sparse.FlashInferSparseMetadata()
    assert step(16, shared_step) is first  # 32 is now the least recently used shape.
    with torch.cuda.stream(torch.cuda.Stream()):
        assert step(16, shared_step) is not first
    assert step(16) is first
    assert step(32) is not second
    assert step(16, graph) is captured
    assert factory.call_count == 5
