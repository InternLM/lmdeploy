# Copyright (c) OpenMMLab. All rights reserved.
"""TorchInductor and Dynamo runtime safety helpers for distributed serving."""

from __future__ import annotations

import os
import sys
from typing import Any

import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_LOGGED_COMPILE_THREADS = False
_EAGER_ON_RECOMPILE_ACTIVE = False


def _needs_dp_ep_compile_guard(dist_config: Any, device_type: str) -> bool:
    """Return True for CUDA DP/EP execution where late compiles stall peers."""
    if device_type != 'cuda' or dist_config is None:
        return False
    dp = getattr(dist_config, 'dp', 1)
    ep = getattr(dist_config, 'ep', 1)
    return (isinstance(dp, int) and dp > 1) or (isinstance(ep, int) and ep > 1)


def get_distributed_inductor_runtime_envs(
    dist_config: Any,
    device_type: str = 'cuda',
) -> dict[str, str]:
    """Return worker launch env overrides for single-threaded TorchInductor.

    Setting these in a worker's launch environment (e.g. Ray ``runtime_env``)
    ensures ``TORCHINDUCTOR_COMPILE_THREADS=1`` takes effect before ``torch``
    is imported, avoiding PyTorch 2.12+ ``ConfigModule`` per-``ContextVar``
    scoping across async actor RPC tasks.
    """
    if not _needs_dp_ep_compile_guard(dist_config, device_type):
        return {}
    if os.environ.get('TORCHINDUCTOR_COMPILE_THREADS'):
        return {}
    if not _envs.env_to_bool('LMDEPLOY_DP_INDUCTOR_SINGLE_THREAD', True):
        return {}
    return {
        'TORCHINDUCTOR_COMPILE_THREADS': '1',
        'TORCH_WARM_POOL': os.environ.get('TORCH_WARM_POOL', '0'),
    }


def _set_inductor_compile_threads_process_wide(inductor_config: Any, value: int) -> None:
    """Set ``torch._inductor.config.compile_threads`` across all contexts.

    In PyTorch 2.12+, ``ConfigModule.__setattr__`` writes to a ``ContextVar``
    (``user_override``), which does not propagate to sibling ``asyncio.Task``
    contexts (such as Ray async actor RPCs) or newly spawned threads. Updating
    the underlying entry default keeps the setting process-wide when
    ``torch._inductor.config`` was already imported before worker init.
    """
    inductor_config.compile_threads = value
    config_map = getattr(inductor_config, '_config', None)
    if isinstance(config_map, dict):
        entry = config_map.get('compile_threads')
        if entry is not None and hasattr(entry, 'default'):
            entry.default = value


def configure_distributed_inductor_compile_threads(
    dist_config: Any,
    device_type: str = 'cuda',
) -> bool:
    """Default TorchInductor to single-threaded in-process compilation on CUDA
    DP/EP workers.

    In multi-rank CUDA DP/EP serving (e.g. Ray workers with active NCCL/DeepEP
    and RDMA threads), TorchInductor's default ``SubprocPool``
    (``compile_threads <= 32``, ``--kind=fork``) can deadlock permanently when
    re-forking compile workers after pool quiesce while peer ranks spin in
    collectives.

    Respects an explicit ``TORCHINDUCTOR_COMPILE_THREADS`` override as well as
    ``LMDEPLOY_DP_INDUCTOR_SINGLE_THREAD=0``.
    """
    global _LOGGED_COMPILE_THREADS
    env_overrides = get_distributed_inductor_runtime_envs(dist_config, device_type)
    if not env_overrides:
        return False

    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = env_overrides['TORCHINDUCTOR_COMPILE_THREADS']
    os.environ.setdefault('TORCH_WARM_POOL', env_overrides['TORCH_WARM_POOL'])
    inductor_config = sys.modules.get('torch._inductor.config')
    if inductor_config is not None:
        _set_inductor_compile_threads_process_wide(inductor_config, 1)
    if not _LOGGED_COMPILE_THREADS:
        _LOGGED_COMPILE_THREADS = True
        logger.info(
            'Using single-threaded TorchInductor compilation '
            '(TORCHINDUCTOR_COMPILE_THREADS=1) for distributed CUDA execution '
            '(dp=%s, ep=%s). Set TORCHINDUCTOR_COMPILE_THREADS or '
            'LMDEPLOY_DP_INDUCTOR_SINGLE_THREAD=0 to override.',
            getattr(dist_config, 'dp', 1),
            getattr(dist_config, 'ep', 1),
        )
    return True


def set_post_warmup_compile_stance(
    dist_config: Any,
    device_type: str = 'cuda',
) -> bool:
    """Optionally freeze runtime TorchDynamo compilations after warmup.

    When ``LMDEPLOY_DP_EAGER_ON_RECOMPILE=1`` is set on CUDA DP/EP workers,
    calls ``torch.compiler.set_stance("eager_on_recompile")`` after engine
    warmup. Cached compiled graphs continue to run while both guard misses and
    any compiled functions first invoked after warmup run eagerly without
    triggering compilation (note: ``TORCH_LOGS=recompiles`` will also stay
    silent while this stance is active, and non-PCG weight updates that skip
    ``warmup()`` lazily re-capture graphs under this stance).
    """
    global _EAGER_ON_RECOMPILE_ACTIVE
    if not _needs_dp_ep_compile_guard(dist_config, device_type):
        return False
    if not _envs.env_to_bool('LMDEPLOY_DP_EAGER_ON_RECOMPILE', False):
        return False
    set_stance = getattr(getattr(torch, 'compiler', None), 'set_stance', None)
    if set_stance is None:
        logger.warning(
            'LMDEPLOY_DP_EAGER_ON_RECOMPILE is enabled, but torch.compiler.set_stance '
            'is unavailable in PyTorch %s.',
            torch.__version__,
        )
        return False
    set_stance('eager_on_recompile')
    _EAGER_ON_RECOMPILE_ACTIVE = True
    logger.info(
        'Enabled torch.compiler.set_stance("eager_on_recompile") after warmup '
        'for distributed CUDA execution (dp=%s, ep=%s).',
        getattr(dist_config, 'dp', 1),
        getattr(dist_config, 'ep', 1),
    )
    return True


def reset_compile_stance() -> bool:
    """Restore default TorchDynamo compile stance if previously frozen."""
    global _EAGER_ON_RECOMPILE_ACTIVE
    if not _EAGER_ON_RECOMPILE_ACTIVE:
        return False
    set_stance = getattr(getattr(torch, 'compiler', None), 'set_stance', None)
    _EAGER_ON_RECOMPILE_ACTIVE = False
    if set_stance is None:
        return False
    set_stance('default')
    return True
