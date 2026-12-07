# Copyright (c) OpenMMLab. All rights reserved.

import json
import os
import platform
import sysconfig
from importlib.metadata import version

print(
    json.dumps(
        dict(
            machine=platform.machine(),
            python=sysconfig.get_config_var('SOABI'),
            cuda=os.environ['CUDA_VERSION'],
            torch=version('torch'),
            nccl=version('nvidia-nccl-cu13'),
        ),
        sort_keys=True,
    ))
