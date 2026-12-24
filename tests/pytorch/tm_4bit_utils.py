# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Hardware marker for tests that require TurboMind W4A16 or MXFP4."""

import pytest
import torch

_capability = (torch.cuda.get_device_capability()
               if torch.cuda.is_available() and getattr(torch.version, 'hip', None) is None else None)
IS_HOPPER = _capability is not None and _capability[0] == 9
skip_on_hopper = pytest.mark.skipif(IS_HOPPER, reason='TurboMind W4A16 and MXFP4 are unsupported on Hopper (SM90)')
