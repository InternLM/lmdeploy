# Copyright (c) OpenMMLab. All rights reserved.

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.utils import is_deep_ep_installed, is_deep_gemm_installed

from .base import BaseChecker


class DistChecker(BaseChecker):
    """Check dist environment."""

    def __init__(self, dist_config: DistConfig, distributed_executor_backend: str, device_type: str, logger=None):
        super().__init__(logger)
        self.dist_config = dist_config
        self.distributed_executor_backend = distributed_executor_backend
        self.device_type = device_type

    def check(self):
        """check."""
        config = self.dist_config
        distributed_executor_backend = self.distributed_executor_backend

        allow_mp_hint = (distributed_executor_backend is None and self.device_type == 'cuda' and config.dp == 1
                         and config.ep == 1 and config.dcp == 1 and 1 < config.world_size <= 8
                         and not config.enable_microbatch)
        if distributed_executor_backend is None:
            from lmdeploy.pytorch.engine.executor import get_distributed_executor_backend
            distributed_executor_backend = get_distributed_executor_backend(config.world_size,
                                                                            config.dp,
                                                                            self.device_type,
                                                                            allow_mp=allow_mp_hint)

        if distributed_executor_backend not in [None, 'uni', 'mp', 'ray']:
            self.log_and_exit(mod_name='Dist',
                              message=f'Unsupported distributed_executor_backend: {distributed_executor_backend}')

        if distributed_executor_backend == 'uni' and config.world_size > 1:
            self.log_and_exit(mod_name='Dist',
                              message='Does not support distributed_executor_backend="uni" and world_size!=1.')

        if config.dp > 1 and distributed_executor_backend != 'ray':
            self.log_and_exit(mod_name='Dist',
                              message='dp>1 requires distributed_executor_backend="ray". '
                              f'Get distributed_executor_backend={distributed_executor_backend}.')

        if config.ep > 1:
            if self.device_type == 'cuda' and (not is_deep_ep_installed() or not is_deep_gemm_installed()):
                self.log_and_exit(mod_name='Dist',
                                  message='ep>1 requires install DeepEP(https://github.com/deepseek-ai/DeepEP) '
                                  'and DeepGEMM(https://github.com/deepseek-ai/DeepGEMM).')
        elif config.enable_eplb:
            self.log_and_exit(mod_name='Dist', message=f'Enable eplb requires ep > 1. Get ep={config.ep}.')

        if distributed_executor_backend == 'ray':
            try:
                import ray  # noqa: F401
            except BaseException:
                self.log_and_exit(mod_name='Dist', message='Multi-nodes support requires `ray`.')

            from lmdeploy.pytorch.backends import get_backend
            backend = get_backend(self.device_type)
            if not backend.support_ray():
                self.log_and_exit(mod_name='Dist', message=f'device={self.device_type} does not support ray.')
