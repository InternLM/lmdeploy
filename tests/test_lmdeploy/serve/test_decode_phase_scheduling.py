# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.cli.utils import FlexibleArgumentParser
from lmdeploy.messages import PytorchEngineConfig


def test_decode_phase_scheduling_reaches_served_engine(monkeypatch):
    parser = FlexibleArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    serve = Mock()
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.api_server', SimpleNamespace(serve=serve))
    base_args = ['api_server', 'test-model', '--backend', 'pytorch', '--max-batch-size', '1']
    for mode in (None, 'off', 'admission', 'align'):
        args = parser.parse_args(base_args + (['--decode-phase-scheduling', mode] if mode else []))
        args.run(args)
        assert serve.call_args.kwargs['backend_config'].decode_phase_scheduling == (
            mode or PytorchEngineConfig.decode_phase_scheduling)
    with pytest.raises(SystemExit):
        parser.parse_args([*base_args, '--decode-phase-scheduling', 'invalid'])
