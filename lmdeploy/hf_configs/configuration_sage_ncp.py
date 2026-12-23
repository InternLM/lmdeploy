# Copyright (c) OpenMMLab. All rights reserved.
from .configuration_ncp import NCPQwen35Config


class SageNCPConfig(NCPQwen35Config):
    """Use the native NCP backend for SageNCP checkpoints."""

    model_type = 'sage_ncp'

    def __init__(self, **kwargs):
        # Transformers can generate a new initializer for subclasses without one.
        super().__init__(**kwargs)
