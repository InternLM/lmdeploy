# Copyright (c) OpenMMLab. All rights reserved.
from ..blockedf8_modules import V41GroupedWoAImpl


class DefaultV41GroupedWoAImpl(V41GroupedWoAImpl):
    """Default fallback implementation for V4.1 grouped FP8 wo_a projection."""
    def is_available(self, device=None) -> bool:
        """Return False because fused FP8 grouped wo_a is unavailable on
        default backend."""
        return False
