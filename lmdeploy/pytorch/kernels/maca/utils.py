# Copyright (c) OpenMMLab. All rights reserved.
"""Device property and optional library helpers for native MACA kernels."""

import functools

import torch


@functools.lru_cache(maxsize=16)
def get_maca_device_props(device: int | torch.device | None = None) -> dict:
    """Query MACA GPU properties with conservative defaults for Triton
    launch."""
    if device is None:
        device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    warp_size = getattr(props, 'warp_size', 64) or 64
    return {
        'multi_processor_count': props.multi_processor_count,
        'compute_capability': (props.major, props.minor),
        'warp_size': warp_size,
        'warps_per_sm': 32 if warp_size >= 64 else 64,
        'blocks_per_sm': 16,
    }


@functools.lru_cache(maxsize=1)
def has_mcoplib() -> bool:
    """Return True when MetaX mcoplib C++ operator extensions are
    importable."""
    try:
        import mcoplib._C  # noqa: F401
        import mcoplib._moe_C  # noqa: F401
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def has_mcoplib_lmdeploy() -> bool:
    """Return True when mcoplib.lmdeploy extension is importable."""
    try:
        from mcoplib import lmdeploy  # noqa: F401
        return True
    except Exception:
        return False
