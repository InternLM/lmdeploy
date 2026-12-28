# Copyright (c) OpenMMLab. All rights reserved.
from ..blockedf8_modules import V41GroupedWoAImpl


class DefaultV41GroupedWoAImpl(V41GroupedWoAImpl):

    def is_available(self, device=None) -> bool:
        return False
