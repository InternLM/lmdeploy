# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import sys
from types import ModuleType

import pytest

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.cli.utils import ArgumentHelper, FlexibleArgumentParser


def _build_api_server_parser(monkeypatch):
    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers()
    monkeypatch.setattr(SubCliServe, 'subparsers', subparsers)
    SubCliServe.add_parser_api_server()
    return parser, subparsers.choices['api_server']


def test_enable_deterministic_argument_helper():
    parser = argparse.ArgumentParser()
    ArgumentHelper.enable_deterministic(parser)
    assert parser.parse_args([]).enable_deterministic is False
    assert parser.parse_args(['--enable-deterministic']).enable_deterministic is True


def test_swa_recovery_policy_default_and_help():
    parser = argparse.ArgumentParser()
    ArgumentHelper.swa_recovery(parser)
    assert parser.parse_args([]).swa_recovery_policy is None
    help_text = parser.format_help()
    assert '--swa-recovery-policy' in help_text
    assert 'exact' in help_text


@pytest.mark.parametrize('flag,expected', [
    ([], False),
    (['--enable-deterministic'], True),
])
def test_api_server_enable_deterministic_reaches_pytorch_engine_config(monkeypatch, flag, expected):
    parser, api_parser = _build_api_server_parser(monkeypatch)
    help_text = api_parser.format_help()
    assert '--enable-deterministic' in help_text
    assert '--swa-recovery-policy' in help_text

    captured = {}
    api_server_module = ModuleType('lmdeploy.serve.openai.api_server')

    def fake_serve(*args, **kwargs):
        captured.update(kwargs)

    api_server_module.serve = fake_serve
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.api_server', api_server_module)
    monkeypatch.setattr('lmdeploy.cli.serve.get_chat_template', lambda *args, **kwargs: None)
    monkeypatch.setattr('lmdeploy.cli.serve.get_speculative_config', lambda *args, **kwargs: None)

    args = parser.parse_args([
        'api_server',
        'test-model',
        '--backend',
        'pytorch',
        '--max-batch-size',
        '1',
        *flag,
    ])
    SubCliServe.api_server(args)

    backend_config = captured['backend_config']
    assert backend_config.enable_deterministic is expected
    assert backend_config.swa_recovery_policy is None
