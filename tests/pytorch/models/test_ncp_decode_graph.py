# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import torch

from lmdeploy.pytorch.model_inputs import SequenceInfo
from lmdeploy.pytorch.models.ncp.decode_graph import (
    decode_key,
    prepare_decode,
    text_capture_sizes,
    warmup_decode_samples,
)
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata


def test_whole_decode_binds_real_slots_and_separate_page_widths():
    info = SequenceInfo((2112, 7, 10), (1, 1, 1), (2100, 7, 10), (3, 2, 1))
    metadata = NCPMetadata.build(info)
    table = torch.zeros(3, 64, dtype=torch.int32)

    def prepare_metadata(stage, pages, page_size, rotary, *, decode_padding):
        return pages.size(1), decode_padding

    attention = SimpleNamespace(prepare_metadata=prepare_metadata)
    stack = SimpleNamespace(layers=[SimpleNamespace(attention=attention)] * 4)
    model = SimpleNamespace(model=SimpleNamespace(encoder=stack, predictor=stack), rotary=None)
    inputs = dict(ncp_metadata=metadata, block_offsets=table, kernel_block_size=64)
    assert decode_key(metadata, 64) == (1, 64, 32)
    layouts, routing, gdn, mla = prepare_decode(model, inputs, 4)
    assert [layout.num_rows for layout in layouts] == [4, 1, 4]
    assert mla == ((64, 1), (32, 0), (64, 1))
    assert gdn[0].slots.tolist() == [3, 2, 1, 0]
    assert routing.carry_slots.tolist() == [3, 2, 1, 0]
    assert gdn[0] is gdn[2] and mla[0] is mla[2]
    layouts, _, _, _ = prepare_decode(model, inputs)
    assert [layout.num_rows for layout in layouts] == [3, 1, 3]


def test_decode_warmup_covers_both_clocks_and_respects_capacity():
    sizes = text_capture_sizes(23)
    assert sizes == [1, 2, 4, 8, 16, 23]
    assert text_capture_sizes(64)[-3:] == [48, 56, 64]
    samples = list(warmup_decode_samples([23]))
    assert [sum(h % 4 == 3 for h in hist) for hist, _, _ in samples] == [0, 1, 2, 4, 8, 16, 23]
    for hist, lengths, decoding in samples:
        assert len(hist) == 23 and lengths == (1,) * 23 and decoding
    assert len(list(warmup_decode_samples(text_capture_sizes(1024)))) == 66
