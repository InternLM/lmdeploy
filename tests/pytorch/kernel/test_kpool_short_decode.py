# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.kpool import kpool_decode_metadata_cuda
from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration


@pytest.mark.parametrize('local,global_bound,expected', [(2047, 2051, True), (2051, 2052, False), (1, None, False)])
def test_short_graph_selection_uses_all_dp_ranks(local, global_bound, expected):
    model = SimpleNamespace(config=SimpleNamespace(index_kpool=4, index_topk=2048))
    ctx = SimpleNamespace(is_decoding=True, input_ids=SimpleNamespace(device=torch.device('cuda')), max_kv_seqlen=local,
                          dp_meta=SimpleNamespace(dp_is_decoding=True, max_kv_seqlen=global_bound))
    selected = Glm5NextForConditionalGeneration._kpool_all_fit(model, ctx)
    assert Glm5NextForConditionalGeneration.get_cudagraph_extra_key(model, selected) == (expected,)
    ctx.dp_meta.dp_is_decoding = False
    assert not Glm5NextForConditionalGeneration._kpool_all_fit(model, ctx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA KPool')
def test_short_indices_replay_mixed_lengths_and_verification():
    meta = SimpleNamespace(q_seqlens=torch.tensor([3, 3], device='cuda', dtype=torch.int32),
                           kv_seqlens=torch.tensor([5, 2051], device='cuda', dtype=torch.int32),
                           block_offsets=torch.zeros((2, 33), device='cuda', dtype=torch.int32))

    def indices():
        return kpool_decode_metadata_cuda(meta, 6, 4, False, dense_topk=2048).dense_indices

    indices()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = indices()
    for lengths in ([5, 2051], [2048, 2049], [2050, 3]):
        meta.kv_seqlens.copy_(torch.tensor(lengths, device='cuda'))
        graph.replay()
        row_lengths = (meta.kv_seqlens[:, None] - 2 + torch.arange(3, device='cuda')).flatten()
        columns = torch.arange(2051, device='cuda', dtype=torch.int32)
        torch.testing.assert_close(selected, torch.where(columns < row_lengths[:, None], columns, -1))
