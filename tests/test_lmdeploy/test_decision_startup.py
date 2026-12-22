# Copyright (c) OpenMMLab. All rights reserved.
"""Server task selection and initialization without loading GPU weights."""
import argparse
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lmdeploy.intern_decision_encoding import ANSWER_SYMBOLS
from lmdeploy.messages import PytorchEngineConfig, TurbomindEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole


@pytest.mark.parametrize('task', ['intern-decision', 'Intern-Decision-4B', 'unknown'])
def test_cli_task_values(monkeypatch, task):
    from lmdeploy.cli.serve import SubCliServe

    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    args = ['api_server', '/models/checkpoint', '--task', task]
    if task == 'intern-decision':
        assert parser.parse_args(args).task == task
    else:
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(args)
        assert exc.value.code == 2


@pytest.fixture
def server_startup(monkeypatch):
    from test_decision_service import FakeEngine

    from lmdeploy.model import BaseChatTemplate
    from lmdeploy.serve.openai import api_server

    tokenizer = SimpleNamespace(
        chat_template='checkpoint template',
        get_added_vocab=lambda: {'<decision>': 900},
        get_vocab=lambda: {},
        convert_tokens_to_ids=lambda token: {'<decision>': 900}[token],
        encode=lambda text, **kwargs: [900 if text == '<decision>' else 32 + ANSWER_SYMBOLS.index(text)],
    )
    engine = FakeEngine()
    engine.chat_template = BaseChatTemplate()
    engine.backend = 'pytorch'
    engine.backend_config = PytorchEngineConfig()
    engine.speculative_config = None
    engine.tokenizer.model = SimpleNamespace(model=tokenizer)
    engine.hf_cfg = SimpleNamespace(vocab_size=1000)
    engine.close = Mock()
    engine.is_sleeping = False
    build, run = Mock(return_value=engine), Mock()
    monkeypatch.setattr(api_server, 'get_task', Mock(return_value=('llm', build)))
    monkeypatch.setattr(api_server, 'set_parsers', lambda *args: None)
    monkeypatch.setattr(api_server, 'create_lifespan_handler', lambda *args, **kwargs: None)
    monkeypatch.setattr(api_server, 'APIServer', lambda config, draining: SimpleNamespace(
        started=True, run=lambda: run(app=config.app)))
    return api_server, build, run


@pytest.mark.parametrize('key', ['sage_decision_attention', 'intern_decision_attention'])
def test_decision_noncausal_cache_and_prefill(server_startup, key):
    from lmdeploy.serve.core.exceptions import RequestError
    from lmdeploy.serve.parsers.decision_parser import DecisionParser, create_decision_context

    _, build, _ = server_startup
    engine = build.return_value
    engine.backend_config.enable_prefix_caching = True
    assert create_decision_context(engine, '/unused', temperature=1).max_noncausal_tokens is None
    setattr(engine.hf_cfg, key, dict(mode='noncausal_full_attention'))
    with pytest.raises(ValueError, match='enable_prefix_caching'):
        create_decision_context(engine, '/unused', temperature=1)
    engine.backend_config.enable_prefix_caching = False
    engine.backend_config.max_prefill_token_num = 4
    context = create_decision_context(engine, '/unused', temperature=1)
    parser = DecisionParser(dict(model='test', input='test',
                                 questions=[dict(type='predicate', instructions='Check')]), context)
    inputs = parser.prepare_input(tokenizer=engine.tokenizer)
    prepared = SimpleNamespace(inputs={'input_ids': [1, 2, 900, 3]}, gen_config=inputs.gen_config)
    parser.finalize_input(prepared)
    prepared.inputs['input_ids'].insert(0, 1)
    with pytest.raises(RequestError, match='single prefill'):
        parser.finalize_input(prepared)


def test_decision_policy_conflicts_and_overrides(server_startup):
    from lmdeploy.intern_decision_encoding import noncausal_attention_policy
    from lmdeploy.serve.parsers.decision_parser import create_decision_context

    policy = dict(mode='noncausal_full_attention')
    config = SimpleNamespace(sage_decision_attention=policy, intern_decision_attention=policy)
    assert noncausal_attention_policy(config) == policy
    config.intern_decision_attention = dict(mode='causal')
    with pytest.raises(ValueError, match='Conflicting'):
        noncausal_attention_policy(config)
    config.sage_decision_attention = dict(mode='unknown')
    with pytest.raises(ValueError, match='unsupported'):
        noncausal_attention_policy(config)
    _, build, _ = server_startup
    engine = build.return_value
    engine.backend_config.enable_prefix_caching = True
    engine.engine = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(
        sage_decision_attention=policy)))
    with pytest.raises(ValueError, match='enable_prefix_caching'):
        create_decision_context(engine, '/unused', temperature=1)


@pytest.mark.parametrize('limit', [62, 63, 256, 1203])
def test_decision_extended_codebook(limit):
    from lmdeploy.intern_decision_encoding import build_answer_symbols, compile_row

    # Skip the first CJK character to exercise the single-token filter.
    tokenizer = SimpleNamespace(encode=lambda s, **kwargs: [1, 2] if s == '一' else [ord(s)])
    symbols = build_answer_symbols(tokenizer, limit)
    assert ''.join(symbols[:62]) == ANSWER_SYMBOLS
    assert len(symbols) == limit
    if limit > 62:
        assert symbols[62] == chr(0x4E01)
    row = dict(state='s', questions={'q': dict(type='score', criteria=list(range(limit)))})
    assert compile_row(row, answer_symbols=symbols).symbols['q'] == symbols
    if limit == 62:
        assert compile_row(row) == compile_row(row, answer_symbols=symbols)
    else:
        with pytest.raises(ValueError, match='At most 62'):
            compile_row(row)


def test_decision_protocol_choice_boundaries():
    from pydantic import ValidationError

    from lmdeploy.serve.openai.decision_protocol import (
        MAX_CHOICES,
        DecisionChoiceQuestion,
        SystemoneChoiceQuestion,
    )

    values = [str(i) for i in range(MAX_CHOICES)]
    choices = [dict(value=value) for value in values]
    criteria = dict.fromkeys(values, '')
    DecisionChoiceQuestion(type='choice', instructions='Pick', choices=choices)
    SystemoneChoiceQuestion(type='choice', criteria=criteria)
    with pytest.raises(ValidationError):
        DecisionChoiceQuestion(type='choice', instructions='Pick', choices=[*choices, dict(value='extra')])
    with pytest.raises(ValidationError):
        SystemoneChoiceQuestion(type='choice', criteria={**criteria, 'extra': ''})


def test_decision_choice_limit_alias(monkeypatch):
    from lmdeploy.serve.parsers.decision_limits import _choice_limit

    monkeypatch.delenv('INTERN_DECISION_CAPACITY', raising=False)
    monkeypatch.delenv('INTERN_DECISION_MAX_CHOICES', raising=False)
    assert _choice_limit() == 62
    monkeypatch.setenv('INTERN_DECISION_CAPACITY', '256')
    assert _choice_limit() == 256
    monkeypatch.setenv('INTERN_DECISION_MAX_CHOICES', '63')
    assert _choice_limit() == 63
    monkeypatch.setenv('INTERN_DECISION_CAPACITY', '62')
    with pytest.raises(ValueError, match='cannot exceed'):
        _choice_limit()
    monkeypatch.delenv('INTERN_DECISION_CAPACITY')
    assert _choice_limit() == 63


@pytest.mark.parametrize('task', ['Intern-Decision-4B', 'unknown'])
def test_python_rejects_unknown_task_before_building_engine(server_startup, task):
    api_server, build, run = server_startup
    with pytest.raises(ValueError, match='Unknown task'):
        api_server.serve('/unused', task=task)
    build.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('logprobs_mode', [None, 'raw_logits'])
def test_startup_publishes_context_only_when_enabled(
        server_startup, monkeypatch, tmp_path, enabled, logprobs_mode):
    api_server, build, run = server_startup
    context = api_server.ServerContext()
    monkeypatch.setattr(api_server, 'ServerContext', lambda: context)
    (tmp_path / 'inference.py').write_text('DEFAULT_TEMPERATURE = 2.1')
    api_server.serve(str(tmp_path), backend='pytorch', task='intern-decision' if enabled else None,
                     backend_config=PytorchEngineConfig(logprobs_mode=logprobs_mode),
                     generation_config='lmdeploy')
    with TestClient(run.call_args.kwargs['app']) as client:
        response = client.post('/v1/systemone', json={
            'state': 'test', 'questions': {'q': {'type': 'noul', 'instructions': 'Check the state.'}},
        })
        openai_response = client.post('/v1/decisions', json={
            'model': build.return_value.model_name, 'input': 'test',
            'questions': [{'type': 'predicate', 'instructions': 'Check the state.'}],
        })
    assert response.status_code == (200 if enabled else 503)
    assert openai_response.status_code == (200 if enabled else 503)
    if enabled:
        assert context.decision_context.temperature == 2.1
    build.assert_called_once()


def test_invalid_checkpoint_closes_engine(server_startup, tmp_path):
    api_server, build, run = server_startup
    engine = build.return_value
    engine.hf_cfg.vocab_size = 10
    (tmp_path / 'inference.py').write_text('DEFAULT_TEMPERATURE = 2.1')
    with pytest.raises(ValueError, match='exceed the model vocabulary'):
        api_server.serve(str(tmp_path), task='intern-decision', generation_config='lmdeploy')
    engine.close.assert_called_once()
    run.assert_not_called()


@pytest.mark.parametrize('size, temperature', [
    ('0.8B', 2.747760550703), ('2B', 2.100509348278), ('4B', 1.99241824),
])
@pytest.mark.parametrize('model_name', [None, 'custom-name'])
@pytest.mark.parametrize('has_metadata', [False, True])
def test_remote_checkpoint_uses_resolved_calibration(
        server_startup, monkeypatch, tmp_path, size, temperature, model_name, has_metadata):
    api_server, build, run = server_startup
    context = api_server.ServerContext()
    monkeypatch.setattr(api_server, 'ServerContext', lambda: context)
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / 'cached-snapshot'
    checkpoint.mkdir()
    if has_metadata:
        (checkpoint / 'inference.py').write_text('DEFAULT_TEMPERATURE = 0.75')
    download = Mock(return_value=str(checkpoint))
    monkeypatch.setattr(api_server, 'get_model', download)
    model_id = f'internlm/Intern-Decision-{size}'
    backend_config = PytorchEngineConfig(download_dir=str(tmp_path / 'cache'), revision='pinned-revision')

    api_server.serve(model_id, model_name=model_name, backend_config=backend_config,
                     task='intern-decision', generation_config='lmdeploy')

    download.assert_called_once_with(model_id, backend_config.download_dir, 'pinned-revision')
    assert build.call_args.kwargs['model_path'] == str(checkpoint)
    assert build.call_args.kwargs['model_name'] == (model_name or model_id)
    assert context.decision_context.temperature == (0.75 if has_metadata else temperature)
    run.assert_called_once()


def test_missing_calibration_fails_before_building_engine(server_startup, monkeypatch, tmp_path):
    api_server, build, run = server_startup
    download = Mock(side_effect=AssertionError('Local checkpoints must not be downloaded'))
    monkeypatch.setattr(api_server, 'get_model', download)
    with pytest.raises(ValueError, match='Cannot read decision temperature'):
        api_server.serve(str(tmp_path), model_name='Intern-Decision-4B',
                         task='intern-decision', generation_config='lmdeploy')
    download.assert_not_called()
    build.assert_not_called()
    api_server.get_task.assert_not_called()
    build.return_value.close.assert_not_called()
    run.assert_not_called()


@pytest.fixture(params=['turbomind', 'speculative', 'prefill', 'decode', 'raw_logprobs'])
def unsupported_decision_config(request):
    if request.param == 'turbomind':
        return TurbomindEngineConfig(), None, 'requires the PyTorch backend'
    if request.param == 'speculative':
        return PytorchEngineConfig(), SimpleNamespace(), 'does not support speculative decoding'
    if request.param == 'raw_logprobs':
        return PytorchEngineConfig(logprobs_mode='raw_logprobs'), None, 'requires logprobs_mode'
    role = EngineRole.Prefill if request.param == 'prefill' else EngineRole.Decode
    return PytorchEngineConfig(role=role), None, 'requires the hybrid engine role'


def test_unsupported_config_fails_before_loading_resources(
        server_startup, monkeypatch, unsupported_decision_config):
    api_server, build, run = server_startup
    config, speculative, message = unsupported_decision_config
    download, generation_config = Mock(), Mock()
    monkeypatch.setattr(api_server, 'get_model', download)
    monkeypatch.setattr(api_server, 'resolve_default_gen_config', generation_config)
    with pytest.raises(ValueError, match=message):
        api_server.serve('remote/checkpoint', backend_config=config, task='intern-decision',
                         speculative_config=speculative)
    download.assert_not_called()
    generation_config.assert_not_called()
    api_server.get_task.assert_not_called()
    build.assert_not_called()
    run.assert_not_called()


def test_dp_unsupported_config_fails_before_starting_workers(monkeypatch, unsupported_decision_config):
    import importlib

    launcher = importlib.import_module('lmdeploy.serve.openai.launch_server')
    config, speculative, message = unsupported_decision_config
    process, start_method, host_ip = Mock(), Mock(), Mock()
    monkeypatch.setattr(launcher.mp, 'Process', process)
    monkeypatch.setattr(launcher.mp, 'set_start_method', start_method)
    monkeypatch.setattr(launcher, 'get_host_ip', host_ip)
    with pytest.raises(ValueError, match=message):
        launcher.launch_server(1, 0, 'remote/checkpoint', config,
                               task='intern-decision', speculative_config=speculative)
    process.assert_not_called()
    start_method.assert_not_called()
    host_ip.assert_not_called()


def test_raw_logprobs_is_rejected_by_direct_context_creation():
    from lmdeploy.serve.parsers.decision_parser import create_decision_context

    engine = SimpleNamespace(backend='pytorch', backend_config=PytorchEngineConfig(logprobs_mode='raw_logprobs'),
                             speculative_config=None)
    with pytest.raises(ValueError, match='requires logprobs_mode'):
        create_decision_context(engine, '/unused', temperature=1.0)


def test_ordinary_server_keeps_raw_logprobs(server_startup, tmp_path):
    api_server, build, run = server_startup
    config = PytorchEngineConfig(logprobs_mode='raw_logprobs')
    api_server.serve(str(tmp_path), backend='pytorch', backend_config=config, generation_config='lmdeploy')
    assert build.call_args.kwargs['backend_config'] is config
    assert build.call_args.kwargs['backend_config'].logprobs_mode == 'raw_logprobs'
    run.assert_called_once()


def test_task_selects_specialized_model_without_mutating_user_config(server_startup, tmp_path):
    api_server, build, _ = server_startup
    overrides = {'text_config': {'rms_norm_eps': 1e-5}}
    config = PytorchEngineConfig(hf_overrides=overrides)
    api_server.serve(str(tmp_path), backend_config=config, task='intern-decision',
                     decision_temperature=1.0, generation_config='lmdeploy')
    selected = build.call_args.kwargs['backend_config']
    assert selected.hf_overrides == {**overrides, '_lmdeploy_task': 'intern-decision'}
    assert config.hf_overrides is overrides
    assert overrides == {'text_config': {'rms_norm_eps': 1e-5}}

    api_server.serve(str(tmp_path), backend_config=config, generation_config='lmdeploy')
    assert build.call_args.kwargs['backend_config'] is config
    assert '_lmdeploy_task' not in config.hf_overrides


@pytest.mark.parametrize('temperature', [0, -1, float('nan'), float('inf'), True])
def test_dp_invalid_temperature_fails_before_starting_workers(monkeypatch, temperature):
    import importlib

    launcher = importlib.import_module('lmdeploy.serve.openai.launch_server')
    process = Mock()
    monkeypatch.setattr(launcher.mp, 'Process', process)
    monkeypatch.setattr(launcher.mp, 'set_start_method', Mock())
    with pytest.raises(ValueError, match='temperature|Temperature'):
        launcher.launch_server(1, 0, 'remote/checkpoint', PytorchEngineConfig(),
                               task='intern-decision', decision_temperature=temperature)
    process.assert_not_called()


def test_calibration_is_resolved_before_engine_initialization(server_startup, monkeypatch, tmp_path):
    api_server, build, run = server_startup
    context = api_server.ServerContext()
    monkeypatch.setattr(api_server, 'ServerContext', lambda: context)
    metadata = tmp_path / 'inference.py'
    metadata.write_text('DEFAULT_TEMPERATURE = 0.75')
    engine = build.return_value

    def build_engine(**kwargs):
        metadata.write_text('DEFAULT_TEMPERATURE = 99')
        return engine

    build.side_effect = build_engine
    api_server.serve(str(tmp_path), task='intern-decision', generation_config='lmdeploy')
    assert context.decision_context.temperature == 0.75
    run.assert_called_once()


def test_startup_explicit_calibration_without_metadata(server_startup, monkeypatch, tmp_path):
    api_server, build, run = server_startup
    context = api_server.ServerContext()
    monkeypatch.setattr(api_server, 'ServerContext', lambda: context)
    api_server.serve(str(tmp_path), task='intern-decision', decision_temperature=0.75,
                     generation_config='lmdeploy')
    assert context.decision_context.temperature == 0.75
    assert 'decision_temperature' not in build.call_args.kwargs
    run.assert_called_once()


@pytest.mark.parametrize('temperature', [0, -1, float('nan'), float('inf'), True])
def test_invalid_explicit_calibration_fails_before_engine(server_startup, temperature):
    api_server, build, run = server_startup
    with pytest.raises(ValueError, match='temperature|Temperature'):
        api_server.serve('/unused', task='intern-decision', decision_temperature=temperature)
    build.assert_not_called()
    run.assert_not_called()


def test_calibration_override_requires_decision_task(server_startup):
    api_server, build, run = server_startup
    with pytest.raises(ValueError, match='requires task'):
        api_server.serve('/unused', decision_temperature=1.0)
    build.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize('dp', [1, 2])
def test_cli_forwards_decision_temperature(monkeypatch, dp):
    import importlib

    from lmdeploy.cli.serve import SubCliServe

    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    args = parser.parse_args(['api_server', '/models/checkpoint', '--task', 'intern-decision',
                              '--decision-temperature', '0.75', '--dp', str(dp), '--max-batch-size', '2'])
    target = 'api_server' if dp == 1 else 'launch_server'
    module = importlib.import_module(f'lmdeploy.serve.openai.{target}')
    launch = Mock()
    monkeypatch.setattr(module, 'serve' if dp == 1 else 'launch_server', launch)
    SubCliServe.api_server(args)
    assert launch.call_args.kwargs['decision_temperature'] == 0.75
    assert launch.call_args.kwargs['task'] == 'intern-decision'


@pytest.mark.parametrize('dp', [1, 8])
def test_cli_forwards_monitoring_port(monkeypatch, dp):
    import importlib

    from lmdeploy.cli.serve import SubCliServe

    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    args = parser.parse_args(['api_server', '/models/checkpoint', '--backend', 'pytorch',
                              '--monitoring-port', '9300', '--dp', str(dp), '--max-batch-size', '2'])
    module = importlib.import_module('lmdeploy.serve.openai.api_server' if dp == 1
                                     else 'lmdeploy.serve.openai.launch_server')
    launch = Mock()
    monkeypatch.setattr(module, 'serve' if dp == 1 else 'launch_server', launch)
    SubCliServe.api_server(args)
    assert launch.call_args.kwargs['monitoring_port'] == 9300


@pytest.mark.parametrize('port', [0, -1, 65536, 9200])
def test_invalid_monitoring_port_fails_before_loading_model(server_startup, port):
    api, build, run = server_startup
    with pytest.raises(ValueError, match='monitoring_port'):
        api.serve('/unused', server_port=9200, monitoring_port=port)
    build.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize('monitoring_port', [None, 9300])
def test_multiple_web_workers_are_rejected(server_startup, monkeypatch, monitoring_port):
    api, build, run = server_startup
    monkeypatch.setenv('WEB_CONCURRENCY', '2')
    with pytest.raises(SystemExit) as exc:
        api.serve('/unused', generation_config='lmdeploy', monitoring_port=monitoring_port)
    assert exc.value.code != 0
    run.assert_not_called()
    build.return_value.close.assert_called_once()


def test_monitoring_configuration_preserves_api_security(server_startup, monkeypatch):
    api, _, _ = server_startup
    lifespan = Mock()
    monkeypatch.setattr(api, 'create_lifespan_handler', lifespan)
    monkeypatch.setenv('SSL_KEYFILE', '/test/key.pem')
    monkeypatch.setenv('SSL_CERTFILE', '/test/cert.pem')
    api.serve('/unused', generation_config='lmdeploy', server_name='127.0.0.1',
              server_port=9200, monitoring_port=9300, api_keys='secret', ssl=True)
    assert lifespan.call_args.kwargs['monitoring_config'] == dict(
        host='127.0.0.1', port=9300, api_keys=['secret'],
        ssl_keyfile='/test/key.pem', ssl_certfile='/test/cert.pem')


@pytest.mark.parametrize('bad', [dict(version=2), dict(version=True), dict(full_attention_layers=True),
                                 dict(full_attention_layers=0), dict(full_attention_layers='8')])
def test_decision_policy_metadata(bad):
    from lmdeploy.intern_decision_encoding import noncausal_attention_policy

    entry = dict(mode='noncausal_full_attention', full_attention_layers=None)
    config = SimpleNamespace(sage_decision_attention=entry)
    assert noncausal_attention_policy(config) == dict(mode=entry['mode'])
    entry.update(bad)
    with pytest.raises(ValueError):
        noncausal_attention_policy(config)


@pytest.mark.parametrize('key,value', [('CAPACITY', '1'), ('CAPACITY', '2000'), ('MAX_IMAGE_BYTES', '0'),
                                       ('MAX_QUESTIONS', 'invalid'), ('MIN_PIXELS', '1023')])
def test_decision_limits_defer_invalid_environment(monkeypatch, key, value):
    import runpy

    from lmdeploy.serve.parsers import decision_limits

    monkeypatch.setenv('INTERN_DECISION_MAX_CHOICES', '256')
    monkeypatch.setenv('INTERN_DECISION_' + key, value)
    snapshot = runpy.run_path(decision_limits.__file__)
    with pytest.raises(ValueError, match='INTERN_DECISION_' + key):
        snapshot['validate_limits']()
    monkeypatch.setenv('INTERN_DECISION_' + key, ' ')
    monkeypatch.setenv('INTERN_DECISION_MAX_CHOICES', '')
    assert decision_limits.DecisionLimits.from_env() == decision_limits.DecisionLimits()


def test_decision_pixel_alignment(monkeypatch):
    from lmdeploy.serve.parsers import decision_assets as assets

    monkeypatch.setattr(assets, 'MAX_PIXELS_PER_IMAGE', 65536)
    monkeypatch.setattr(assets, 'MAX_PIXELS_PER_REQUEST', 524288)
    with pytest.raises(assets.AssetError, match='pixel budgets'):
        assets.resized_size(96, 64, 8)
    assert assets.resized_size(64, 64, 8) == (256, 256)


def test_decision_runtime_budget(server_startup, monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.serve.core.exceptions import RequestError
    from lmdeploy.serve.parsers.decision_parser import DecisionParser, create_decision_context

    _, build, _ = server_startup
    engine = build.return_value
    engine.hf_cfg.sage_decision_attention = dict(mode='noncausal_full_attention')
    monkeypatch.setattr(envs, 'interleaved_prefill_tokens', 4096)
    backend = engine.backend_config
    backend.enable_prefix_caching = False
    backend.max_prefill_token_num = 32768
    request = dict(model='test', input='test', questions=[dict(type='predicate', instructions='Check')])
    for limit in (32768, 8192):
        if limit == 8192:
            engine.engine = SimpleNamespace(cache_config=SimpleNamespace(max_prefill_token_num=limit))
        context = create_decision_context(engine, '/unused', temperature=1)
        assert context.max_noncausal_tokens == limit
        parser = DecisionParser(request, context)
        inputs = parser.prepare_input(tokenizer=engine.tokenizer)
        ids = [1] * 19179 + [context.marker_id, 3]
        prepared = SimpleNamespace(inputs={'input_ids': ids}, gen_config=inputs.gen_config)
        if len(ids) <= limit:
            parser.finalize_input(prepared)
        else:
            with pytest.raises(RequestError, match='single prefill'):
                parser.finalize_input(prepared)
    for backend.device_type, backend.dcp in [('ascend', 1), ('cuda', 2)]:
        with pytest.raises(ValueError, match='CUDA and dcp=1'):
            create_decision_context(engine, '/unused', temperature=1)


@pytest.mark.parametrize('length,history,decode', [(5, False, 0), (2, True, 0), (2, False, 1)])
def test_decision_direct_engine_rejects_partial_scoring(length, history, decode):
    from lmdeploy.messages import ResponseType
    from lmdeploy.pytorch.engine.engine import Engine

    engine = Mock(cache_config=SimpleNamespace(requires_single_prefill=True, max_prefill_token_num=4))
    engine.scheduler.get_session.return_value = SimpleNamespace(sequences={1: object()} if history else {})
    data = dict(session_id=1, token_ids=[1] * length, sampling_param=SimpleNamespace(max_new_tokens=decode))
    req = SimpleNamespace(data=data, resp=object())
    Engine._add_message(engine, [req])
    assert engine._response.call_args.args == (req.resp, ResponseType.NOT_SUPPORTED)


@pytest.mark.parametrize('chunk,history', [(None, 1), (8, 0)])
def test_decision_scheduler_rejects_partial_prefill(chunk, history):
    from lmdeploy.pytorch.engine.inputs_maker import _ForwardInputsTask

    task = Mock(budget_args={})
    task.maker.config.requires_single_prefill = True
    task.scheduler.schedule.return_value.running = [SimpleNamespace(kv_token_limit=chunk, num_history_ids=history)]
    with pytest.raises(RuntimeError, match='chunks or reuse history'):
        _ForwardInputsTask._schedule_prefill(task)
