# Copyright (c) OpenMMLab. All rights reserved.
from transformers import PretrainedConfig


class NCPQwen35Config(PretrainedConfig):
    """Configuration of the three-stage NCP raw-logit model."""

    model_type = 'ncp_qwen35_v3'
    numerical_reference = 'xtuner'

    def __init__(self, max_position_embeddings=8192, rope_parameters=None, rope_scaling=None, **kwargs):
        # Transformers validates YaRN during base-class initialization.
        self.max_position_embeddings = max_position_embeddings
        if rope_parameters and rope_scaling and rope_parameters != rope_scaling:
            raise ValueError('NCP rope_parameters and rope_scaling disagree.')
        if rope_parameters or rope_scaling:
            self.rope_parameters = dict(rope_parameters or rope_scaling)
        super().__init__(**kwargs)
