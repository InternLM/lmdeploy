# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.engine.model_agent.dp_utils import DistGatherScalar


@pytest.mark.parametrize('size,width', [(1, 0), (8, 0), (1, 1), (8, 5), (8, 1024)])
def test_gather_constructs_one_send_row_and_receives_before_read(monkeypatch, size, width):
    val = list(range(width)) if width else 42
    tensor = torch.tensor
    conversions = []
    worker = Mock()
    worker.is_completed.return_value = True
    group = object()

    def construct(data, **kwargs):
        conversions.append(data)
        return tensor(data, **kwargs)

    def gather(output, send, **kwargs):
        assert kwargs == dict(group=group, async_op=True)
        assert send.shape == ((1, width) if width else (1,))
        assert output.shape == ((size, width) if width else (size,))
        assert output.dtype == send.dtype and output.device == send.device
        assert output.data_ptr() != send.data_ptr()
        output.copy_(send + (torch.arange(size)[:, None] if width else torch.arange(size)))
        return worker

    monkeypatch.setattr(torch, 'tensor', construct)
    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', gather)
    obj = DistGatherScalar(val, size, group=group)
    assert conversions == [[val]]
    result = asyncio.run(obj.async_wait())
    assert torch.equal(result, tensor([val]) + (torch.arange(size)[:, None] if width else torch.arange(size)))
    worker.wait.assert_called_once_with()
