# Copyright (c) OpenMMLab. All rights reserved.
"""Per-request Engram lookback from scheduler token history."""

from types import SimpleNamespace

import numpy as np

from lmdeploy.pytorch.engine.inputs_maker import _build_engram_history_ids


def test_history_is_right_aligned_and_request_local():
    messages = [SimpleNamespace(history_ids=np.array([], dtype=np.int64)),
                SimpleNamespace(history_ids=np.array([7], dtype=np.int64)),
                SimpleNamespace(history_ids=np.array([10, 11, 12, 13], dtype=np.int64))]
    result = _build_engram_history_ids(messages)
    assert result.tolist() == [[-1, -1, -1], [-1, -1, 7], [11, 12, 13]]
