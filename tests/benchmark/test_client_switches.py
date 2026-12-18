import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize('key', ['disable_stream', 'disable_tqdm', 'disable_ignore_eos', 'multi', 'trust_remote_code', 'disable_warmup'])
def test_client_switches(key):
    script = Path(__file__).resolve().parents[2] / 'benchmark' / 'benchmark_serving.py'
    build = runpy.run_path(str(script))['get_client_cmd']
    base = build('pytorch', 'localhost', 23333, {})
    assert build('pytorch', 'localhost', 23333, {key: True}) == base + ['--' + key.replace('_', '-')]
    assert build('pytorch', 'localhost', 23333, {key: False}) == base
