# Copyright (c) OpenMMLab. All rights reserved.
"""Pytest configuration for opt-in MetaX MACA hardware operator tests."""

import os
from pathlib import Path

import pytest
import torch

_MACA_HARDWARE_DIR = Path(__file__).resolve().parent


def _is_maca_hardware_enabled() -> bool:
    if os.getenv('LMDEPLOY_RUN_MACA_HARDWARE_TESTS', '0') != '1':
        return False
    if not torch.cuda.is_available():
        return False
    from lmdeploy.pytorch.backends.maca.version import is_maca_pytorch_build

    if not is_maca_pytorch_build():
        return False
    device_name = torch.cuda.get_device_name(0)
    return 'metax' in device_name.lower() or 'maca' in device_name.lower()


def pytest_collection_modifyitems(config, items):
    del config
    if _is_maca_hardware_enabled():
        return
    skip_marker = pytest.mark.skip(
        reason='Set LMDEPLOY_RUN_MACA_HARDWARE_TESTS=1 on a MetaX MACA GPU node to run hardware tests.'
    )
    for item in items:
        item_path = Path(str(item.fspath)).resolve()
        if _MACA_HARDWARE_DIR in item_path.parents:
            item.add_marker(skip_marker)
