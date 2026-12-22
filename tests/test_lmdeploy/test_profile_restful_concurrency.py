# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import asyncio
import csv
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('aiohttp')
pytest.importorskip('pybase64')

SCRIPT = Path(__file__).parents[2] / 'benchmark' / 'profile_restful_api.py'
NUM_REQUESTS = 12


class _Tokenizer:

    def encode(self, text, **kwargs):
        return text.split()


@pytest.fixture
def bench(tmp_path):
    spec = importlib.util.spec_from_file_location('profile_restful_api', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.args = argparse.Namespace(backend='fake',
                                     dataset_name='random',
                                     sharegpt_output_len=None,
                                     random_input_len=8,
                                     random_output_len=2,
                                     random_range_ratio=1.0,
                                     disable_warmup=True,
                                     output_file=str(tmp_path / 'result.csv'))
    return module


def _run(bench, max_concurrency):
    """Run the benchmark with a fake backend and return the peak number of
    requests in flight."""
    in_flight = peak = 0

    async def request_func(request_func_input, pbar=None):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return bench.RequestFuncOutput(generated_text='a b', success=True, latency=0.01, ttft=0.005, output_len=2)

    bench.ASYNC_REQUEST_FUNCS['fake'] = request_func
    requests = [
        bench.DatasetRow(prompt='hello', prompt_len=8, output_len=2, text_prompt_len=8, vision_prompt_len=0)
        for _ in range(NUM_REQUESTS)
    ]
    result = asyncio.run(
        bench.benchmark(backend='fake',
                        api_url='',
                        model_id='fake',
                        tokenizer=_Tokenizer(),
                        input_requests=requests,
                        request_rate=float('inf'),
                        disable_tqdm=True,
                        extra_request_body={},
                        max_concurrency=max_concurrency))
    assert result['completed'] == NUM_REQUESTS
    return peak


def _read_csv(bench):
    with open(bench.args.output_file, newline='') as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize('max_concurrency, expected_peak', [(1, 1), (4, 4), (100, NUM_REQUESTS), (None, NUM_REQUESTS)])
def test_max_concurrency_limits_requests_in_flight(bench, max_concurrency, expected_peak):
    assert _run(bench, max_concurrency) == expected_peak


def test_max_concurrency_is_saved_to_csv(bench):
    _run(bench, None)
    _run(bench, 4)
    assert [row['max_concurrency'] for row in _read_csv(bench)] == ['', '4']


def test_append_keeps_columns_of_existing_csv(bench):
    Path(bench.args.output_file).write_text('completed,backend,extra\n1,old,x\n')
    _run(bench, 4)
    assert _read_csv(bench) == [
        dict(completed='1', backend='old', extra='x'),
        dict(completed=str(NUM_REQUESTS), backend='fake', extra=''),
    ]


@pytest.mark.parametrize('value', ['0', '-1'])
def test_max_concurrency_must_be_positive(bench, value):
    with pytest.raises(argparse.ArgumentTypeError):
        bench.positive_int(value)
