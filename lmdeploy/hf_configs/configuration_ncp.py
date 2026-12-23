# Copyright (c) OpenMMLab. All rights reserved.
from transformers import PretrainedConfig


class NCPQwen35Config(PretrainedConfig):
    """Configuration of the three-stage NCP raw-logit model."""

    model_type = 'ncp_qwen35_v3'

    def __init__(self, max_position_embeddings=8192, rope_parameters=None, rope_scaling=None, **kwargs):
        # Transformers validates YaRN during base-class initialization.
        self.max_position_embeddings = max_position_embeddings
        if rope_parameters and rope_scaling and rope_parameters != rope_scaling:
            raise ValueError('NCP rope_parameters and rope_scaling disagree.')
        params = rope_parameters or rope_scaling or {}
        if not isinstance(params, dict):
            raise ValueError('NCP rotary parameters must be a dictionary.')
        self.rope_parameters = dict(params)
        if params.get('rope_type', params.get('type', 'default')) == 'default':
            # Transformers otherwise inserts its own theta before reading the NCP fields.
            if kwargs.get('rope_theta') is None and 'rotary_base' in kwargs:
                kwargs['rope_theta'] = kwargs['rotary_base']
        super().__init__(**kwargs)


class NCPQwen35V4Config(NCPQwen35Config):
    """Long-context NCP configuration with explicit YaRN scaling."""

    model_type = 'ncp_qwen35_v4'


NCP_CONFIG_CLASSES = {cls.model_type: cls for cls in (NCPQwen35Config, NCPQwen35V4Config)}
