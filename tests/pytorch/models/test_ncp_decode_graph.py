# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import torch

from lmdeploy.pytorch.model_inputs import SequenceInfo
from lmdeploy.pytorch.models.ncp.decode_graph import NCPDecodeStageGraph, prepare_decode
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata


def test_stages_select_independent_resident_row_and_page_capacities(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'graph_pool_handle', lambda: None)
    info = SequenceInfo((2112, 7, 10), (1, 1, 1), (2100, 7, 10), (3, 2, 1))
    metadata = NCPMetadata.build(info)
    table = torch.zeros(3, 64, dtype=torch.int32)

    def prepare_metadata(stage, pages, page_size, rotary, *, decode_padding):
        return pages.size(1), decode_padding

    attention = SimpleNamespace(prepare_metadata=prepare_metadata)
    stack = SimpleNamespace(layers=[SimpleNamespace(attention=attention)] * 4)
    model = SimpleNamespace(model=SimpleNamespace(encoder=stack, predictor=stack), rotary=None)
    stages = tuple(NCPDecodeStageGraph(stack, (1, 2, 4, 8)) for _ in range(3))
    stages[0].plans[4, 64] = object()
    stages[1].plans[2, 32] = object()
    inputs = dict(ncp_metadata=metadata, block_offsets=table, kernel_block_size=64)

    _, _, gdn, mla = prepare_decode(model, inputs, stages)
    assert mla == ((64, 1), (32, 1), (64, 0))
    assert [plan.slots.tolist() for plan in gdn] == [[3, 2, 1, 0], [2, 0], [3, 2, 1]]
    stages[2].plans[4, 64] = object()
    _, _, gdn, mla = prepare_decode(model, inputs, stages)
    assert gdn[0] is gdn[2] and mla[0] is mla[2]
