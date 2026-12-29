# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin Qwen4 PLE model re-exports delegating to ``lmdeploy.pytorch.nn.ple``."""

from lmdeploy.pytorch.nn.ple import PLE as Qwen4PLE
from lmdeploy.pytorch.nn.ple import (
    PLE_CONV_STATE,
    PLE_TOKEN_STATE,
    ple_layer_indices,
    ple_state_cache_specs,
)

__all__ = ['PLE_CONV_STATE', 'PLE_TOKEN_STATE', 'Qwen4PLE', 'ple_layer_indices', 'ple_state_cache_specs']
