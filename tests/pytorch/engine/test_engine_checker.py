# Copyright (c) OpenMMLab. All rights reserved.
import pytest

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.check_env.dist import DistChecker
from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine import Engine
from lmdeploy.pytorch.engine.engine_checker import EngineChecker


def _build_checker(engine_config: PytorchEngineConfig):
    checker = object.__new__(EngineChecker)
    checker.engine_config = engine_config

    def log_and_raise(*args, **kwargs):
        raise RuntimeError(kwargs.get('message'))

    checker.log_and_exit = log_and_raise
    return checker


def test_triton_version_warning(monkeypatch):
    from unittest.mock import Mock

    from lmdeploy.pytorch.check_env.triton import TritonChecker

    triton = pytest.importorskip('triton')
    logger = Mock()
    checker = TritonChecker(logger=logger)
    monkeypatch.setattr(triton, '__version__', '3.8.0')
    checker.check_version()
    logger.warning.assert_not_called()

    monkeypatch.setattr(triton, '__version__', '3.8.1')
    checker.check_version()
    logger.warning.assert_called_once()


def test_engine_checker_rejects_split_kernel_blocks_for_pd_migration():
    engine_config = PytorchEngineConfig(max_batch_size=1,
                                        role=EngineRole.Prefill,
                                        block_size=64,
                                        kernel_block_size=32)
    checker = _build_checker(engine_config)

    with pytest.raises(RuntimeError, match='PD migration does not support block_size != kernel_block_size'):
        checker.check()


def test_engine_checker_allows_split_kernel_blocks_for_hybrid_engine():
    engine_config = PytorchEngineConfig(max_batch_size=1,
                                        role=EngineRole.Hybrid,
                                        block_size=64,
                                        kernel_block_size=32)
    checker = _build_checker(engine_config)

    checker.check()


def test_engine_checker_uses_the_worker_layout():
    engine_config = PytorchEngineConfig(tp=8, dp=2, mlp_tp_size=4, max_batch_size=8)
    dist_config = DistConfig.from_engine_config(engine_config)
    checker = EngineChecker('.', engine_config, dist_config=dist_config)
    dist_checker, = [item for item in checker._required_checker if isinstance(item, DistChecker)]
    assert dist_checker.dist_config is dist_config
    assert (dist_config.world_size, dist_config.attn_tp, dist_config.mlp_tp, dist_config.moe_tp) == (4, 2, 4, 4)


def test_mp_engine_applies_dp_fallback_before_worker_allocation(monkeypatch):
    from unittest.mock import Mock

    build = Mock()
    monkeypatch.setattr('lmdeploy.pytorch.engine.mp_engine.build_mp_engine', build)
    config = PytorchEngineConfig(dp=2, dp_rank=1, enable_mp_engine=True)
    assert Engine.from_pretrained('.', engine_config=config) is build.return_value
    worker_config = build.call_args.kwargs['engine_config']
    assert (worker_config.dp, worker_config.dp_rank) == (1, 0)
    assert (config.dp, config.dp_rank) == (2, 1)


@pytest.mark.parametrize('enable_mp_engine', [False, True])
def test_engine_rejects_invalid_layout_before_model_loading_or_process_start(monkeypatch, enable_mp_engine):
    def unexpected(*args, **kwargs):
        pytest.fail('Invalid topology reached model loading or process startup')

    monkeypatch.setattr('lmdeploy.pytorch.engine.engine.get_model', unexpected)
    monkeypatch.setattr('lmdeploy.pytorch.engine.mp_engine.build_mp_engine', unexpected)
    config = PytorchEngineConfig(tp=8, dp=2, attn_tp_size=2, max_batch_size=8, enable_mp_engine=enable_mp_engine)
    with pytest.raises(ValueError, match='attn_tp_size'):
        Engine.from_pretrained('.', engine_config=config)
