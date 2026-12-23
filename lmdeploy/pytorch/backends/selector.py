# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.config import BackendConfig
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager

from .base import OpsBackend


def _get_backend() -> type[OpsBackend]:
    """Get device backend implement."""
    device_mgr = get_device_manager()
    device_ctx = device_mgr.current_context()

    device_type = device_ctx.device_type

    if device_type == 'cuda':
        from .cuda import CudaOpsBackend
        return CudaOpsBackend
    if device_type == 'ascend':
        from .ascend import AscendOpsBackend
        return AscendOpsBackend
    if device_type == 'maca':
        from .dlinfer.maca import MacaOpsBackend
        return MacaOpsBackend
    if device_type == 'camb':
        from .dlinfer.camb import CambOpsBackend
        return CambOpsBackend
    else:
        raise RuntimeError(f'Unsupported device type: {device_type}')


def get_backend(device_type: str | None = None) -> type[OpsBackend]:
    """Get device backend."""
    if device_type is None:
        return _get_backend()
    else:
        device_ctx = DeviceContext(device_type)
        device_mgr = get_device_manager()
        with device_mgr.context(device_ctx):
            return _get_backend()


def init_backend(device_type: str):
    """Init device backend."""
    backend = get_backend(device_type)
    backend.init()


def apply_backend_policy(backend_type: str, backend_config: BackendConfig, validate_device: bool = False):
    """Apply backend-specific runtime policy."""
    backend = get_backend(backend_type)
    backend.apply_backend_policy(backend_config, validate_device=validate_device)
