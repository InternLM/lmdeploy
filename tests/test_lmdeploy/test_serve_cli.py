# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import sys
from unittest.mock import Mock

import pytest

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.messages import PytorchEngineConfig


@pytest.fixture
def parser(monkeypatch):
    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    return parser


@pytest.mark.parametrize('dp', [1, 2])
@pytest.mark.parametrize('options,expected', [
    ([], PytorchEngineConfig.prefill_interval),
    (['--prefill-interval', '3'], 3),
])
def test_prefill_interval(monkeypatch, parser, dp, options, expected):
    module = Mock()
    target = 'api_server' if dp == 1 else 'launch_server'
    monkeypatch.setitem(sys.modules, f'lmdeploy.serve.openai.{target}', module)
    args = parser.parse_args(['api_server', 'test-model', '--backend', 'pytorch', '--max-batch-size', '2',
                              '--dp', str(dp), *options])
    SubCliServe.api_server(args)
    launch = module.serve if dp == 1 else module.launch_server
    assert launch.call_args.kwargs['backend_config'].prefill_interval == expected


@pytest.mark.parametrize('value', ['0', '-1'])
def test_invalid_prefill_interval(parser, value):
    args = parser.parse_args(['api_server', 'test-model', '--backend', 'pytorch', '--max-batch-size', '2',
                              '--prefill-interval', value])
    with pytest.raises(ValueError, match='--prefill-interval must be a positive integer'):
        SubCliServe.api_server(args)


def test_prefill_interval_rejects_turbomind(monkeypatch, parser):
    monkeypatch.setattr('lmdeploy.archs.autoget_backend', lambda *args, **kwargs: 'turbomind')
    args = parser.parse_args(['api_server', 'test-model', '--backend', 'turbomind', '--max-batch-size', '2',
                              '--prefill-interval', '1'])
    with pytest.raises(ValueError, match='--prefill-interval is supported only by the PyTorch engine'):
        SubCliServe.api_server(args)
