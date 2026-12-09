# Copyright (c) OpenMMLab. All rights reserved.
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.serve.core import async_engine
from lmdeploy.serve.core.async_engine import AsyncEngine, _derive_request_seed


@pytest.fixture
def engine():
    engine = object.__new__(AsyncEngine)
    engine.tokenizer = SimpleNamespace(eos_token_id=2)
    engine.stop_words = []
    engine.hf_gen_cfg = {}
    engine.session_len = 4096
    return engine


@pytest.mark.parametrize('ids,expected', [([], 1865969671), ([0], 2093801601),
                                          ([1, 256, 65536, 0xffffffff], 1432355203)])
def test_v1_seed_vectors(ids, expected):
    assert _derive_request_seed(ids) == expected


@pytest.mark.parametrize('bi', [False, True])
@pytest.mark.parametrize('auto', [False, True])
def test_server_seed_policy(monkeypatch, engine, bi, auto):
    from lmdeploy.serve.openai import api_server

    class StartupComplete(Exception):
        pass

    def observe(ctx, *args):
        assert ctx.async_engine is engine
        raise StartupComplete

    if auto:
        monkeypatch.setenv('LMDEPLOY_AUTO_SEED', '1')
    else:
        monkeypatch.delenv('LMDEPLOY_AUTO_SEED', raising=False)
    monkeypatch.setattr(api_server, 'get_task', lambda *a, **kw: (None, lambda **kw: engine))
    monkeypatch.setattr(api_server, 'handle_torchrun', lambda: None)
    monkeypatch.setattr(api_server, 'set_parsers', observe)
    with pytest.raises(StartupComplete):
        api_server.serve('unused', backend='pytorch', generation_config='lmdeploy',
                         backend_config=PytorchEngineConfig(enable_batch_invariant=bi))
    # Changing the process environment after startup cannot change this server.
    monkeypatch.setenv('LMDEPLOY_AUTO_SEED', '0' if auto else '1')
    rng = Mock(side_effect=[2**40, 2**40 + 1])
    monkeypatch.setattr(async_engine.random, 'getrandbits', rng)
    cfg = GenerationConfig(do_sample=True)
    assert [engine._determine_gen_config([0], cfg).random_seed for _ in range(2)] == (
        [2093801601] * 2 if auto else [2**40, 2**40 + 1])
    assert cfg.random_seed is None
    if auto:
        rng.assert_not_called()
    else:
        assert [call.args for call in rng.call_args_list] == [(64,), (64,)]


@pytest.mark.parametrize('kwargs,expected', [({'random_seed': 0}, 0), ({'random_seed': 123}, 123),
                                             ({'do_sample': False}, None), ({'temperature': 0}, None),
                                             ({'top_k': 1}, None)])
def test_explicit_and_greedy_do_not_hash(monkeypatch, engine, kwargs, expected):
    engine._auto_seed = True
    hash_seed = Mock(side_effect=AssertionError('unexpected seed hash'))
    monkeypatch.setattr(async_engine, '_derive_request_seed', hash_seed)
    cfg = GenerationConfig(**({'do_sample': True} | kwargs))
    assert engine._determine_gen_config([0], cfg).random_seed == expected
    hash_seed.assert_not_called()


def test_python_pipeline_ignores_server_env(monkeypatch, tmp_path, engine):
    pipeline = importlib.import_module('lmdeploy.pipeline')
    cfg = PytorchEngineConfig()
    monkeypatch.setenv('LMDEPLOY_AUTO_SEED', '1')
    monkeypatch.setattr(pipeline, 'autoget_backend_config', lambda *a, **kw: ('pytorch', cfg))
    monkeypatch.setattr(pipeline, 'get_task', lambda *a, **kw: (None, lambda *a, **kw: engine))
    monkeypatch.setattr(pipeline, '_EventLoopThread', Mock())
    engine.start_loop = Mock()
    engine.session_mgr = Mock()
    engine.backend_config = cfg
    pipe = pipeline.Pipeline(str(tmp_path), backend_config=cfg)
    monkeypatch.setattr(async_engine.random, 'getrandbits', lambda bits: 1234)
    assert pipe.async_engine._determine_gen_config([0], GenerationConfig(do_sample=True)).random_seed == 1234
