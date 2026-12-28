# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA graph runner built on LMDeploy's CUDAGraphRunner."""

from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner


class MacaGraphRunner(CUDAGraphRunner):
    """Decode CUDA graph runner for MetaX MACA devices.

    Inherits full-graph capture/replay directly from ``CUDAGraphRunner``.
    Piecewise prefill graphs and CUDA-specific Inductor decode compilation are
    disabled automatically because ``backend_config.device_type == 'maca'``.
    """
