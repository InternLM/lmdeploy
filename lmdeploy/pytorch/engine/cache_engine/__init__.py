# Copyright (c) OpenMMLab. All rights reserved.
"""PyTorch cache allocation and runtime lifecycle."""

from .engine import CacheEngine
from .schema import CacheDesc
from .state import StateCacheEngine


class CacheWakeupError(RuntimeError):
    """Cache wakeup failed and all workers discarded their allocations."""


__all__ = [
    'CacheDesc',
    'CacheEngine',
    'CacheWakeupError',
    'StateCacheEngine',
]
