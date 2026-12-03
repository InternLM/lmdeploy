# Copyright (c) OpenMMLab. All rights reserved.
"""Shared block-diffusion draft weight tree (ModelWeight.spec).

The common context projection ``fc`` and ``hidden_norm`` live here. The
method-specific selector (DFlash2) or code bridge (DSpine) is attached as an
optional child by the concrete draft model.
"""

import _turbomind as _tm

from ._base import Builder

BlockDraftWeightConfig = _tm.BlockDraftWeightConfig


class BlockDraftWeightBuilder(Builder):
    """Shared ``fc`` + ``hidden_norm``; optional ``selector``/``dspine`` children."""

    def add_fc(self, linear):
        self._add_linear('fc', linear, split_side=None)
