# Copyright (c) OpenMMLab. All rights reserved.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import DeepseekV41ForCausalLM

__all__ = ['DeepseekV41ForCausalLM']


def __getattr__(name: str):
    if name == 'DeepseekV41ForCausalLM':
        from .model import DeepseekV41ForCausalLM

        return DeepseekV41ForCausalLM
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
