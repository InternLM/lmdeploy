# Copyright (c) OpenMMLab. All rights reserved.
"""MACA linear operator implementation."""

from ..default.linear import DefaultLinearImpl


class MacaLinearImpl(DefaultLinearImpl):
    """Native MACA linear layer delegating to mcBLAS via
    torch.nn.functional.linear."""
