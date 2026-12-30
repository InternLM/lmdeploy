# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.nn.linear.blocked_fp8 import MergedBlockedF8Linear


def layout(tp, rank, widths, replicated):
    op = SimpleNamespace(get_tp_world_rank=lambda: (tp, rank), block_size=128, out_names_map={0: 0, 1: 1},
                         fp8_dtype=torch.float8_e4m3fn, replicate=replicated)
    op.all_out_features = MergedBlockedF8Linear._update_all_out_features(op, widths, replicated)
    return op


@pytest.mark.parametrize('tp', [1, 2, 4])
def test_merged_scale_loading(tp):
    src = torch.arange(64, dtype=torch.float32).reshape(4, 16)
    for rank in range(tp):
        op = layout(tp, rank, [512, 512], [False, False])
        param = torch.empty(8 // tp, 16)
        for i in range(2):
            MergedBlockedF8Linear.weight_loader(op, param, src + i, i)
        expected = src.chunk(tp)[rank]
        assert torch.equal(param, torch.cat([expected, expected + 1]))


def test_invalid_tp_cut_is_rejected_on_all_ranks():
    for rank in range(8):
        with pytest.raises(ValueError, match='512 output rows across TP8 on 128-row scale-block boundaries'):
            layout(8, rank, [512, 512], [False, False])


def test_partial_final_block_and_replication():
    assert layout(2, 1, [128, 255], [True, False]).all_out_features == [128, 127]
    with pytest.raises(ValueError, match='before the next projection'):
        layout(1, 0, [64, 64], [False, False])
