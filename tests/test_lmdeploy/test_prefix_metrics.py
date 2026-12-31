# Copyright (c) OpenMMLab. All rights reserved.
"""Test token attribution without a live inference server."""

from types import SimpleNamespace

import pytest

from lmdeploy.messages import EngineOutput, RequestMetrics, ResponseType
from lmdeploy.metrics.loggers import PrometheusStatLogger
from lmdeploy.metrics.stats import IterationStats, RequestStats
from lmdeploy.pytorch.trace import PrefillTrace

prometheus_client = pytest.importorskip('prometheus_client')


def sample(metric, **extra):
    labels = dict(model_name='test-model', engine='0', **extra)
    return prometheus_client.REGISTRY.get_sample_value('lmdeploy:' + metric, labels)


@pytest.mark.parametrize('pd_import', [False, True])
def test_completed_prompt_sources_and_replay(pd_import):
    logger = PrometheusStatLogger('test-model', max_model_len=1024)
    trace = PrefillTrace(external_start=600, external_end=800)
    seq = SimpleNamespace(input_start_pos=0, input_end_pos=1000, cached_tokens=0,
                          remote_prefill_cached_tokens=800 if pd_import else None)
    record = trace.dispatch(seq, 800, 100, now=1)
    trace.complete(*record[1:], now=2)
    trace.preempt(now=3)
    record = trace.dispatch(seq, 850, 150, now=4)
    trace.complete(*record[1:], now=5)
    trace.accept(pd_import=pd_import)
    # A later Decode preemption must not change initial prompt attribution or work.
    trace.preempt(now=6)
    assert trace.dispatch(seq, 0, 1000, now=7) is None

    # The summary is attached to the first API read, not to the final response.
    req = RequestStats(arrival_time=1, prompt_tokens=1000)
    req.queued_time = 2
    req.scheduled_time = 3
    assert seq.cached_tokens == (0 if pd_import else 800)
    req.cached_tokens = seq.remote_prefill_cached_tokens if pd_import else seq.cached_tokens
    metrics = RequestMetrics(token_timestamp=6)
    metrics.prefill = trace.summary
    first = EngineOutput(ResponseType.SUCCESS, [1], req_metrics=metrics)
    last = EngineOutput(ResponseType.FINISH, [], req_metrics=RequestMetrics(token_timestamp=7))
    IterationStats().update_from_output(first, req)
    IterationStats().update_from_output(last, req)
    logger.record_finish(req)
    assert sample('request_cached_tokens_sum') == sample('cached_tokens_total') == 800
    assert sample('request_cache_hit_ratio_sum') == pytest.approx(0.8)
    for source, count in [('local', 600), ('external', 200), ('uncached', 200)]:
        assert sample('prompt_tokens_by_source_total', source=source) == (0 if pd_import else count)
    assert sample('prefill_computed_tokens_total') == (0 if pd_import else 250)
    assert sample('prefill_recomputed_tokens_total') == (0 if pd_import else 50)


@pytest.mark.parametrize('start, matched, expected', [(8, 0, 4), (12, 4, 8), (8, 4, 4), (4, 0, 0), (0, 0, 0)])
def test_reuse_is_clipped_to_current_input_on_retry(start, matched, expected):
    trace = PrefillTrace()
    seq = SimpleNamespace(input_start_pos=4, input_end_pos=13, cached_tokens=matched)
    record = trace.dispatch(seq, start, 13 - start, now=1)
    trace.complete(*record[1:], now=2)
    trace.accept()
    assert seq.cached_tokens == trace.summary.local_cached_tokens == expected
    assert trace.summary.external_cached_tokens == 0
    assert trace.summary.computed_input_tokens == 9 - expected


def test_missing_summary_does_not_invent_misses():
    logger = PrometheusStatLogger('test-model', max_model_len=1024)
    stats = RequestStats(arrival_time=1, prompt_tokens=1000)
    stats.finish_reason = ResponseType.FINISH
    stats.finish_time = 2
    logger.record_finish(stats)
    assert sample('request_prompt_tokens_sum') == 1000
    assert sample('prompt_tokens_by_source_total', source='uncached') == 0


def test_missing_terminal_metrics_preserves_prefill():
    stats = RequestStats(arrival_time=1, prompt_tokens=16)
    trace = PrefillTrace(tokens=16, chunks=1)
    trace.accept()
    first = RequestMetrics(token_timestamp=2)
    first.prefill = trace.summary
    IterationStats().update_from_output(EngineOutput(ResponseType.SUCCESS, [1], req_metrics=first), stats)
    IterationStats().update_from_output(EngineOutput(ResponseType.FINISH, []), stats)
    assert stats.prefill is trace.summary is not None
