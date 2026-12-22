# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import torch


def test_mega_kda_rejects_incompatible_layout_before_launch():
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl
    impl = AscendKdaImpl.__new__(AscendKdaImpl)
    meta = SimpleNamespace(is_multi_token_decoding=True)
    x = torch.empty(1, 4, 3 * 128 * 8, dtype=torch.bfloat16)
    assert impl._ascendc_conv_mtp(x, x, x, x, None, x, x, x, x, meta, 8, 128, -5.) is None


def test_mega_kda_ring_keeps_accepted_prefix():
    from lmdeploy.pytorch.backends.ascend.kda import _window_slots
    table, reads, _ = _window_slots(torch.tensor([1, 2]), torch.tensor([4, 6], dtype=torch.int32), 16, 5, 4)
    assert table.tolist() == [[16, 17, 18, 19], [34, 35, 36, 32]]
    assert reads.tolist() == [20, 33]
    assert not (table == reads[:, None]).any()
