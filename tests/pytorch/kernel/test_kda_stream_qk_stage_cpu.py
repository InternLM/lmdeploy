# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('major,capacity,key_dim,expected', [
    (9, 227328, 128, 64), (9, 98560, 128, 64), (9, 98559, 128, 16),
    (8, 163840, 128, 16), (10, 227328, 128, 16), (9, 98560, 256, 16),
])
def test_qk_stage_is_device_metadata_only(monkeypatch, major, capacity, key_dim, expected):
    from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import _streamed_qk_stage
    initialized = torch.cuda.is_initialized()
    calls = []
    def properties(device):
        calls.append(device)
        return SimpleNamespace(major=major, shared_memory_per_block=49152,
                               shared_memory_per_block_optin=capacity)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', properties)
    assert _streamed_qk_stage('cuda:0', key_dim) == expected
    assert calls == ['cuda:0']
    assert torch.cuda.is_initialized() == initialized


def test_qk_stage_legacy_properties_fall_back(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import _streamed_qk_stage
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device:
                        SimpleNamespace(major=9, shared_memory_per_block=49152))
    assert _streamed_qk_stage('cuda:0', 128) == 16
