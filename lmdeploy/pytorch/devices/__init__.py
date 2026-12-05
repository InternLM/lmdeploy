# Copyright (c) OpenMMLab. All rights reserved.
from .device_manager import DefaultContext, DeviceContext, get_device_manager

__all__ = [
    'DeviceContext', 'DefaultContext', 'get_device_manager', 'get_device_module', 'get_torch_device_type', 'is_ascend'
]


def is_ascend() -> bool:
    """Whether the active engine uses Ascend (without importing torch_npu)."""
    return get_device_manager().current_context().device_type == 'ascend'


def get_torch_device_type(device_type: str | None = None) -> str:
    """Get the torch device type that runs ``device_type``.

    ``device_type`` defaults to the active device context. Ascend, MACA and CAMB run through the ``cuda`` device, which
    their backends route to their own runtime, so only XPU maps to a different torch device.
    """
    if device_type is None:
        device_type = get_device_manager().current_context().device_type
    return 'xpu' if device_type == 'xpu' else 'cuda'


def get_device_module(device_type: str | None = None):
    """Get the torch device module that runs ``device_type``.

    ``torch.xpu`` for XPU and ``torch.cuda`` for every other device.
    """
    import torch
    return getattr(torch, get_torch_device_type(device_type))
