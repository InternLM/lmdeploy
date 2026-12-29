# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin Qwen4 gated residual model wrapper delegating to ``lmdeploy.pytorch.nn.gated_residual``."""

import torch

from lmdeploy.pytorch.nn.gated_residual import GatedResidual, GroupedGemmaRMSNorm, set_hc_medium_small_m


class Qwen4GatedResidual(GatedResidual):
    """Config-constructed ``GatedResidual`` for Qwen4 decoder layers."""

    def __init__(self, config, dtype: torch.dtype, device=None, *, use_combine: bool = True,
                 tiled_norm: bool | None = None):
        super().__init__(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            eps=config.rms_norm_eps,
            dtype=dtype,
            device=device,
            use_combine=use_combine,
            tiled_norm=tiled_norm,
        )


__all__ = ['GatedResidual', 'GroupedGemmaRMSNorm', 'Qwen4GatedResidual', 'set_hc_medium_small_m']
